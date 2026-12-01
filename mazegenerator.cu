#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Configurations of our maze
#define DIM 32
#define SIZE 2 * DIM * (DIM - 1)
#define THREADS_PER_BLOCK 1024

typedef struct maze {
    uint16_t nodes[DIM]; // Contains all vertices of graph
    uint16_t edges[SIZE]; // Contains all edges of graph
} maze_t;

// Creates weighted edges
__global__ void initGraph(maze_t* maze) {
    int rand;
    for (int i = 0; i < SIZE; i++) {
        srand(time(NULL));
        rand = rand() % 128; // Generate a random number between 0 and 127
        maze->edges[i] = rand; // Set the random weight onto this edge
    }
}

__global__ void makeMaze(maze_t* maze) {

}

int main(int argc, char** argv) {
    return 0;
}