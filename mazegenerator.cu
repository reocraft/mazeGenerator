#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Configurations of our maze
#define DIM 32
#define SIZE 2 * DIM * (DIM - 1)
#define THREADS_NUM 1024
#define BLOCK_NUM 128

typedef struct maze {
    uint16_t nodes[DIM * DIM]; // Contains all vertices of graph
    uint16_t ids[DIM * DIM]; // Contains ids of all verticies; id corresponds to node of same index
    uint16_t edges[SIZE]; // Contains all edges of graph
    bool added[SIZE]; // Checks whether an edge of a given index is added already or not
} maze_t;

// Creates weighted edges
__global__ void initGraph(maze_t* maze) {
    // Instead of generating random numbers, we should have an array of length SIZE and have
    // values 1 to SIZE in them, and when we pull out a value, we need to remove that value from the array
    // and decrement our local SIZE
    // --> This ensures all edge weights are unique, helping us to prevent having any cycles in boruvka
    if (threadIdx.x != 0) {
        return; // Only run this if threadIdx.x is 0. This part cannot be parallizable.
    }
    int random;
    int* sequence = (int*)malloc(sizeof(int) * SIZE); // Create array to store our sequence of values
    for (int i = 0; i < SIZE; i++) {
        sequence[i] = i+1; // Set the values to be 1, 2, 3, ... SIZE
    }
    int localSize = SIZE; // Initialize our local size
    for (int i = 0; i < SIZE; i++) {
        srand(time(NULL));
        random = rand() % localSize; // Get a number between 0 and localSize - 1
        maze->edges[i] = sequence[random]; // Assign the value from the sequence onto the maze
        // Now we have to remove this value from the sequence
        for (int j = random; j < localSize - 1; j++) {
            sequence[j] = sequence[j+1];
        }
    }
    free(sequence); // Free our sequence
    // AFTER WE RETURN TO CALLER FOR THIS FUNCTION, HAVE OTHER THREADS WAIT TO SYNC UP
}

// Takes index of vertex, and returns the index of the right edge
// If edge does not exist to the right, return -1
__global__ uint16_t rightEdge(uint16_t index) {
    uint16_t row = index / DIM;
    uint16_t col = index % DIM;
    // Check if vertex is not in the right most column
    if (col < DIM - 1) {
        return index - row;
    } else {
        return -1;
    }
}

__global__ uint16_t leftEdge(uint16_t index) {
    uint16_t col = index % DIM;
    // Check if we are not on left most column.
    // If we are not, then call rightEdge on vertex to the left.
    // Otherwise, return -1.
    if (col > 0) {
        return rightEdge(index - 1);
    } else {
        return -1;
    }
}

// Takes index of the vertex, and returns the index of the bottom edge
// If edge does not exist below, return -1.
__global__ uint16_t bottomEdge(uint16_t index) {
    uint16_t row = index / DIM;
    // Check if vertex is not in the bottom most row
    if (row < DIM - 1) {
        return index + DIM * (DIM - 1);
    } else {
        return -1;
    }
}

__global__ uint16_t topEdge(uint16_t index) {
    uint16_t row = index / DIM;
    // Check if we are not on the top most row.
    // If we are not, then call bottomEdge on the vertex above this.
    // Otherwise, return -1.
    if (row > 0) {
        return bottomEdge(index - DIM);
    } else {
        return -1;
    }
}

__global__ void kernel(maze_t* mazes) {
    // Do the actual maze generation using the algorithm
    // The pointer to THE maze we are creating
    maze_t* maze = &mazes[blockIdx.x];
    // Initialize the edges and ids of the graph
    initGraph(maze);
    maze->ids[threadIdx.x] = threadIdx.x; // Initialize IDs of the vertices
    uint16_t right = rightEdge(threadIdx.x);
    uint16_t left = leftEdge(threadIdx.x);
    uint16_t bottom = bottomEdge(threadIdx.x);
    uint16_t top = topEdge(threadIdx.x);
    // None of the edges are not added at this point
    maze->added[right] = false;
    maze->added[bottom] = false;
    // Wait for all threads to sync up
    __syncthreads();

    // Start looking for lowest weight edge from here
    // DO THIS STUFF IN A LOOP
    // NOTE TO SELF: THINK OF A GOOD CONDITION FOR TERMINATION: MAYBE HAVE RANKS?
    // CONSIDER USING __synthreads_count(), so that we tally up how many vertices have ID == 0, so then when
    // every single vertex has id == 0, then count should go up to DIM * DIM, and when that holds true, we can terminate
    int min = -1;
    if (!maze->added[right]) {
        min = maze->edges[right];
    }
    if (!(maze->added[left]) && (maze->edges[left] < min)) {
        min = maze->edges[left];
    }
    if (!(maze->added[bottom]) && (maze->edges[bottom] < min)) {
        min = maze->edges[bottom];
    }
    if (!(maze->added[top]) && (maze->edges[top] < min)) {
        min = maze->edges[top];
    }
    // At this point we should have lowest weight edge from this specific vertex stored in min
    // So then we need to compare with other vertices with same ID as us to find lowest weight edge in our connected component
}

void makeMazes(maze_t* mazes) {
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
    kernel<<<BLOCK_NUM, DIM * DIM>>>(gpu_mazes);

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

int main(int argc, char** argv) {
    // Make an array of mazes
    maze_t mazes[BLOCK_NUM];
    return 0;
}