#pragma once
#include <cuda_runtime.h>

__global__ void integrateAndWalls(
    float* x, float* y, float* vx, float* vy, const float* m, unsigned n,
    float boxW, float boxH,
    float radius, float gravity,
    float restitution, float damping, float dt);

__global__ void buildGrid(
    const float* x, const float* y, unsigned n,
    int gridW, int gridH, float cellSize,
    int* cellCount, int* cellSlots, int maxPerCell);

__global__ void solveCollisions(
    float* x, float* y, float* vx, float* vy, const float* m, unsigned n,
    int gridW, int gridH, float cellSize,
    const int* cellCount, const int* cellSlots, int maxPerCell,
    float radius);
