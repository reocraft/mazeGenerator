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
    uint16_t nodes[DIM]; // Contains all vertices of graph
    uint16_t edges[SIZE]; // Contains all edges of graph
} maze_t;

// Creates weighted edges
__global__ void initGraph(maze_t* maze) {
    int random;
    for (int i = 0; i < SIZE; i++) {
        srand(time(NULL));
        random = rand() % 128 + 1; // Generate a random number between 1 and 128
        maze->edges[i] = random; // Set the random weight onto this edge
    }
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

// Takes index of the vertex, and returns the index of the bottom edge
// If edge does not exist below, return -1
__global__ uint16_t bottomEdge(uint16_t index) {
    uint16_t row = index / DIM;
    // Check if vertex is not in the bottom most row
    if (row < DIM - 1) {
        return index + DIM * (DIM - 1);
    } else {
        return -1;
    }
}

__global__ void kernel(maze_t* mazes) {
    // Do the actual maze generation using the algorithm
    // The pointer to THE maze we are creating
    maze_t* maze = &mazes[blockIdx.x];
    // Initialize the graph by creating random weight edges
    initGraph(maze);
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