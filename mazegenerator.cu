#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
// #include <pthread.h>
#include <curand_kernel.h>
#include <time.h>

// Configurations of our maze
#define DIM 32
#define SIZE (2 * DIM * (DIM - 1))
#define THREADS_NUM 1024
#define BLOCK_NUM 128

typedef struct maze {
    uint16_t nodes[DIM * DIM]; // Contains all vertices of graph
    uint16_t ids[DIM * DIM]; // Contains ids of all verticies; id corresponds to node of same index
    uint16_t edges[SIZE]; // Contains all edges of graph
    int added[SIZE]; // Checks whether an edge of a given index is added already or not
} maze_t;

typedef struct pair {
    uint16_t node1;
    uint16_t node2;
} pair_t;

// Used for pseudo random number generator
__device__ uint32_t xorshift(uint32_t& state){
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
// Creates weighted edges
// We looked up pseudorandom generator in cuda which doesn't require using __host__ functions
__device__ void initGraph(maze_t* maze, unsigned long long seed) {
    // Instead of generating random numbers, we should have an array of length SIZE and have
    // values 1 to SIZE in them, and when we pull out a value, we need to remove that value from the array
    // and decrement our local SIZE
    // --> This ensures all edge weights are unique, helping us to prevent having any cycles in boruvka
    if (threadIdx.x != 0) {
        return; // Only run this if threadIdx.x is 0. This part cannot be parallizable.
    }

    uint32_t state = seed ^ ((blockIdx.x + threadIdx.x + 1) * 0x9E3779B9u);
    if (state == 0) {
        state = 1;
    }
    for (int i = 0; i < SIZE; i++) {
        maze->edges[i] = i + 1;
    }

    for (int i = 0; i < SIZE; i++) {
        uint16_t idx = xorshift(state) % SIZE;
        uint16_t temp = maze->edges[i];
        maze->edges[i] = maze->edges[idx];
        maze->edges[idx] = temp;
    }
    // AFTER WE RETURN TO CALLER FOR THIS FUNCTION, HAVE OTHER THREADS WAIT TO SYNC UP
}

// Takes index of vertex, and returns the index of the right edge
// If edge does not exist to the right, return -1
__device__ __host__ int rightEdge(uint16_t index) {
    uint16_t row = index / DIM;
    uint16_t col = index % DIM;
    // Check if vertex is not in the right most column
    if (col < DIM - 1) {
        return index - row;
    } else {
        return -1;
    }
}

// Takes index of vertex, and returns the index of the left edge
// If edge does not exist to the left, return -1
__device__ int leftEdge(uint16_t index) {
    uint16_t row = index / DIM;
    uint16_t col = index % DIM;
    // Check if we are not on left most column.
    // If we are not, then call rightEdge on vertex to the left.
    // Otherwise, return -1.
    if (col > 0) {
        return index - row - 1;
    } else {
        return -1;
    }
}

// Takes index of the vertex, and returns the index of the bottom edge
// If edge does not exist below, return -1.
__device__ __host__ int bottomEdge(uint16_t index) {
    uint16_t row = index / DIM;
    // Check if vertex is not in the bottom most row
    if (row < DIM - 1) {
        return index + DIM * (DIM - 1);
    } else {
        return -1;
    }
}

// Takes index of the vertex, and returns the index of the top edge
// If edge does not exist above, return -1.
__device__ int topEdge(uint16_t index) {
    uint16_t row = index / DIM;
    // Check if we are not on the top most row.
    // If we are not, then call bottomEdge on the vertex above this.
    // Otherwise, return -1.
    if (row > 0) {
        return index + DIM * (DIM - 1) - DIM;
    } else {
        return -1;
    }
}

// Return the vertex of smaller index, (aka left or top vertex) incident to the edge
// Precondition: Must be a valid index of an edge. Otherwise, things may break since we don't have checks.
__device__ void edgeToVertex(uint16_t index, pair_t* res) {
    // Check if it is a horizontal edge
    if (index < (DIM * (DIM -1 ))) {
        uint16_t row = index / (DIM - 1);
        res->node1 = index + row;
        res->node2 = index + row + 1;
    } else {
        res->node1 = index - (DIM * (DIM - 1));
        res->node2 = index - (DIM * (DIM - 1)) + DIM;
    }
}


// The kernel invoked by the CPU to be ran on the GPU
// This kernel is what actually runs our MST algorithm
__global__ void kernel(maze_t* mazes, unsigned long long seed) {
    // Do the actual maze generation using the algorithm
    // The pointer to THE maze we are creating
    maze_t* maze = &mazes[blockIdx.x];
    // Initialize the edges and ids of the graph
    initGraph(maze, seed);
    maze->ids[threadIdx.x] = threadIdx.x; // Initialize IDs of the vertices
    int right = rightEdge(threadIdx.x);
    int left = leftEdge(threadIdx.x);
    int bottom = bottomEdge(threadIdx.x);
    int top = topEdge(threadIdx.x);
    // None of the edges are not added at this point
    if (right >= 0) {
        maze->added[right] = 0;
    }
    if (bottom >= 0) {
        maze->added[bottom] = 0;
    }
    // Wait for all threads to sync up
    __syncthreads();

    // Boolean that helps keep track of termination condition
    bool finished = false;
    // For each ID (aka connected component), stores the WEIGHT of its lowest-weight edge.
    __shared__ uint32_t minWeightEdge[DIM * DIM];
    minWeightEdge[threadIdx.x] = UINT32_MAX;
    // For each ID (aka connected component), stores the INDEX of its lowest-weight edge.
    // UINT16_MAX means no candidate edge was found
    __shared__ uint16_t minEdgeIdx[DIM * DIM];
    minEdgeIdx[threadIdx.x] = UINT16_MAX;
    __shared__ pair_t majorToMinor[SIZE]; // Pairs of minor-major pairs where majorid needs to be replaced by the minorid in the same pair
    __shared__ int pairCount; // Keeps track of how many entries of majorToMinor we are considering for this iteration.
    __shared__ uint32_t label[DIM * DIM]; // label[c] = the ID that old component ID c ends up with after this round's merges
    pairCount = 0;
    __syncthreads();
    
    // Use a do while loop which checks if all IDs are 0 at the end, and if not, run the loop again
    // If all IDs are 0, then that means we have one connected component, so our tree is constructed.
    // Hence, we can terminate.
    do {
        pairCount = 0;
        minWeightEdge[threadIdx.x] = UINT32_MAX;
        minEdgeIdx[threadIdx.x] = UINT16_MAX;
        __syncthreads();

        uint16_t minIdx = UINT16_MAX; // UINT16_MAX is used when we don't have a valid minIdx yet
        uint16_t myId = maze->ids[threadIdx.x];
        
        // Look for the weights of the edges to the right, left, bottom, and top of the vertex this thread is responsible for.
        // Check if an edge exists, and if so, check if the ID is different from this vertex's ID, so we don't make a cycle.
        // Then, check if this edge has a lower cost than the edge found in minIdx. If it is lower, update minIdx.
        if (right >= 0 && maze->ids[threadIdx.x + 1] != myId && 
            !maze->added[right] && minIdx == UINT16_MAX) {
            minIdx = right;
        }
        if (left >= 0 && maze->ids[threadIdx.x - 1] != myId && 
            !(maze->added[left]) && (minIdx == UINT16_MAX || maze->edges[left] < maze->edges[minIdx])) {
            minIdx = left;
        }
        if (bottom >= 0 && maze->ids[threadIdx.x + DIM] != myId && 
            !(maze->added[bottom]) && (minIdx == UINT16_MAX || maze->edges[bottom] < maze->edges[minIdx])) {
            minIdx = bottom;
        }
        if (top >= 0 && maze->ids[threadIdx.x - DIM] != myId && 
            !(maze->added[top]) && (minIdx == UINT16_MAX || maze->edges[top] < maze->edges[minIdx])) {
            minIdx = top;
        }
        // At this point we should have lowest weight edge from this specific vertex stored in min
        // So then we need to compare with other vertices with same ID as us to find lowest weight edge in our connected component
        // Wherever we had a lock, replace with a conditional to be performed by the last extra thread we created
        // Unfortunately it was very difficult to do this part concurrently

        uint16_t id = maze->ids[threadIdx.x];
        // find the smallest weight in each component.
        if (minIdx != UINT16_MAX) {
            atomicMin(&minWeightEdge[id], (uint32_t)maze->edges[minIdx]);
        }
        __syncthreads();

        // the thread whose edge has that smallest weight records the edge's index
        if (minIdx != UINT16_MAX && maze->edges[minIdx] == minWeightEdge[id]) {
            minEdgeIdx[id] = minIdx;
        }

        // have the threads sync up
        __syncthreads();

        // Actually add the edge we found from the locked code chunk above, then merge IDs of connected components together
        
        // Used atomicExch to deal with concurrency here
        // Look up the index of this component's lightest edge.
        // If it is still UINT16_MAX, this component found no candidate edge this round.
        uint16_t edgeIdx = minEdgeIdx[id];
        bool flag = (edgeIdx != UINT16_MAX) && (atomicExch(&maze->added[edgeIdx], 1) == 0);
        __syncthreads();

        if (flag) {
            // Here is where we try to add the edge.
            // Multiple different threads will try to add this edge, so only the first thread that makes it here will need to do the adding.
            // So we will check if the edge is already added, and if not, we will add the edge and merge IDs of the connected components.
            // Otherwise, do nothing in this restricted part of code.
            
            // we create a function where we pass in an index of the edge, which returns the two verticies. 
            // Then check their IDs, and find which one is the smaller of the two.
            // The smaller one will be the "destination ID" we want to change to, and the bigger one will be our "target ID" that we will need to check to be replaced.
            // This target ID and destination ID wil need to be stored in some shared variable, and we can have all threads check for targetID and update to destinationID.

            pair_t majorMinor;
            edgeToVertex(edgeIdx, &majorMinor);
            uint16_t minorVertex = majorMinor.node1;
            uint16_t majorVertex = majorMinor.node2;
            
            uint16_t minorId = maze->ids[minorVertex];
            uint16_t majorId = maze->ids[majorVertex];

            // If minorId is currently bigger than majorId, swap accordingly so minorId is the smaller of the two IDs
            if (minorId > majorId) {
                uint16_t temp = minorId;
                minorId = majorId;
                majorId = temp;
            }
            majorMinor.node1 = minorId;
            majorMinor.node2 = majorId;

            // I WILL NEED TO MAKE A dyanmically allocated array (__shared__) THAT ADDS THE PAIR OF minorId and majorId, so that all threads can simultaneously
            // pthread_mutex_lock(&lock);
            int oldIdx = atomicAdd(&pairCount, 1); // Increment atomically
            majorToMinor[oldIdx] = majorMinor; // Set our majorId to minorId with our old index
            // pthread_mutex_unlock(&lock);
        }
        __syncthreads();
        // Then, we sync the threads, and go through the pairs of minorId and majorId in the array to update the majorIds to minorIds.
        // NOTE TO SELF: WE WILL NEED A PAIR STRUCT SO WE COULD UPDATE THE CODE SO THE FUNCTION WHER WE PASS IN THE EDGE CAN RETURN THE STRUCT.
        
        // Work out which ID each old component ID ends up with after this round's merges.
        label[threadIdx.x] = threadIdx.x;
        __syncthreads();
        int changed;
        do {
            bool mine = false;
            if (threadIdx.x < pairCount) { // One thread per pair
                pair_t p = majorToMinor[threadIdx.x];
                uint32_t m = min(label[p.node1], label[p.node2]);
                if (atomicMin(&label[p.node1], m) > m) {
                    mine = true; // This means m was smaller
                }
                if (atomicMin(&label[p.node2], m) > m) {
                    mine = true; // This means m was smaller
                }
            }
            changed = __syncthreads_count(mine);
        } while (changed > 0);

        // Each vertex replaces old ID with the new ID after merging has been done.
        maze->ids[threadIdx.x] = label[maze->ids[threadIdx.x]];

        // Once every thread finishes updating their IDs, aka we've connected the components together, we sync threads.
        __syncthreads();

        finished = false;
        if (maze->ids[threadIdx.x] == 0) {
            finished = true;
        }
    } while (__syncthreads_count(finished) != DIM * DIM);

}

// The function ran by the CPU which invokes the kernel
void makeMazes(maze_t* mazes, unsigned long long seed) {
    maze_t* gpu_mazes;

    // Allocate space for array in the GPU
    if (cudaMalloc(&gpu_mazes, sizeof(maze_t) * BLOCK_NUM) != cudaSuccess) {
        fprintf(stderr, "Failed to allocate array on GPU\n");
        exit(2);
    }

    // Copy cpu's array to gpu's array with cudaMemcpy
    if (cudaMemcpy(gpu_mazes, mazes, sizeof(maze_t) * BLOCK_NUM, cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "Failed to copy CPU arr to the GPU\n");
    }

    // Invoke kernel
    kernel<<<BLOCK_NUM, DIM * DIM>>>(gpu_mazes, seed);

    // Wait for kernel to finish
    if (cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(cudaPeekAtLastError()));
    }

    // Copy the GPU array back to the CPU
    if (cudaMemcpy(mazes, gpu_mazes, sizeof(maze_t) * BLOCK_NUM, cudaMemcpyDeviceToHost) != cudaSuccess) {
        fprintf(stderr, "Failed to copy GPU arr to the CPU\n");
    }

    // Free the GPU array
    cudaFree(gpu_mazes);
}

// Prints the maze specified by the idx.
void printMaze(maze_t* mazes, FILE* f, uint16_t idx) {
    // If idx we pass is greater than BLOCK_NUM, we can access parts of memory that we shouldn't be accessing.
    // So, do a modulo operator with BLOCK_NUM so that idx will never access parts of memory that we shouldn't be accessing.
    idx = idx % BLOCK_NUM;
    // Select which maze we are printing
    maze_t* maze = &mazes[idx];
    // Top border
    for (int i = 0; i < (2 * DIM + 1); i++) {
        fprintf(f, "X");
    }
    fprintf(f, "\n");
    for (int r = 0; r < (2 * DIM - 1); r++) {
        fprintf(f, r == 0 ? "S" : "X"); // Left border; print S indicating start for top left
        // Print vertex, horizontal edge, vertex, etc.
        if (r % 2 == 0) {
            for (int c = 0; c < DIM; c++) {
                // Print vertex
                fprintf(f, " ");
                // Print horizontal edge (the last column has none; the right border closes the row)
                if (c < DIM - 1) {
                    int edge = rightEdge(r/2 * DIM + c);
                    fprintf(f, maze->added[edge] ? " " : "X");
                }
            }
            fprintf(f, (r == (2*DIM-2)) ? "E\n" : "X\n");
        } else { // Print vertical edge, wall corner, vertical edge, etc.
            for (int c = 0; c < DIM; c++) {
                int edge = bottomEdge(r/2 * DIM + c);
                fprintf(f, maze->added[edge] ? " " : "X");
                // Corner between two vertical edges is always a wall
                if (c < DIM - 1) {
                    fprintf(f, "X");
                }
            }
            fprintf(f, "X\n");
        }
    }
    // Bottom border
    for (int i = 0; i < (2 * DIM + 1); i++) {
        fprintf(f, "X");
    }
    fprintf(f, "\n");
}

// Prints out all the mazes into one file.
void printAllMazes(maze_t* mazes, FILE* f) {
    for (int i = 0; i < BLOCK_NUM - 1; i++) {
        printMaze(mazes, f, i);
        fprintf(f, "\n\n");
    }
    printMaze(mazes, f, BLOCK_NUM - 1);
    fprintf(f, "\n");
}


// We can pass in different arguments for different behavior.
// No args: print first maze
// ./mazegenerator NUM: pick the NUM'th maze in the array of mazes to print
// ./mazegenerator all: print all of the mazes :)
int main(int argc, char** argv) {
    if (argc > 2) {
        perror("TOO MANY ARGUMENTS!");
        return EXIT_FAILURE;
    }
    // Make an array of mazes
    maze_t mazes[BLOCK_NUM];
    makeMazes(mazes, time(NULL));
    FILE *f;
    f = fopen("exampleMaze.txt", "w");
    if (f == NULL) {
        perror("Error opening file\n");
    }
    if (argc == 1) {
        printMaze(mazes, f, 0);
    }
    else if (strcmp(argv[1], "all") == 0) {
        printAllMazes(mazes, f);
    }
    else {
        // Take our input and make it an int
        uint16_t idx = atoi(argv[1]);
        if (idx > BLOCK_NUM) {
            idx = 0;
        }
        printMaze(mazes, f, idx);
    }
    fclose(f);
    
    return 0;
}