#include "SimulationKernels.cuh"
#include <device_launch_parameters.h>
#include <math_constants.h>

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ int cellIndex(float px, float py, int gridW, int gridH, float cellSize) {
    int cx = (int)(px / cellSize);
    int cy = (int)(py / cellSize);
    cx = clampi(cx, 0, gridW - 1);
    cy = clampi(cy, 0, gridH - 1);
    return cy * gridW + cx;
}

__global__ void integrateAndWalls(
    float* x, float* y, float* vx, float* vy, const float* /*m*/, unsigned n,
    float boxW, float boxH,
    float radius, float gravity,
    float restitution, float damping, float dt)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // gravity
    vy[i] += gravity * dt;

    // integrate
    x[i] += vx[i] * dt;
    y[i] += vy[i] * dt;

    // walls (keep inside [radius, box-radius])
    float minX = radius;
    float minY = radius;
    float maxX = boxW - radius;
    float maxY = boxH - radius;

    if (x[i] < minX) { x[i] = minX; vx[i] = -vx[i] * restitution; }
    if (x[i] > maxX) { x[i] = maxX; vx[i] = -vx[i] * restitution; }
    if (y[i] < minY) { y[i] = minY; vy[i] = -vy[i] * restitution; }
    if (y[i] > maxY) { y[i] = maxY; vy[i] = -vy[i] * restitution; }

    vx[i] *= damping;
    vy[i] *= damping;
}

__global__ void buildGrid(
    const float* x, const float* y, unsigned n,
    int gridW, int gridH, float cellSize,
    int* cellCount, int* cellSlots, int maxPerCell)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int c = cellIndex(x[i], y[i], gridW, gridH, cellSize);
    int slot = atomicAdd(&cellCount[c], 1);
    if (slot < maxPerCell) {
        cellSlots[c * maxPerCell + slot] = (int)i;
    }
}

// Simple position correction + velocity nudge.
// Not “perfect physics”, but fast and stable enough for a starter (100k).
__global__ void solveCollisions(
    float* x, float* y, float* vx, float* vy, const float* m, unsigned n,
    int gridW, int gridH, float cellSize,
    const int* cellCount, const int* cellSlots, int maxPerCell,
    float radius)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float xi = x[i], yi = y[i];
    int ci = cellIndex(xi, yi, gridW, gridH, cellSize);
    int cix = ci % gridW;
    int ciy = ci / gridW;

    float r = radius;
    float minDist = 2.0f * r;
    float minDist2 = minDist * minDist;

    // check 3x3 neighbor cells
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            int nx = cix + ox;
            int ny = ciy + oy;
            if (nx < 0 || nx >= gridW || ny < 0 || ny >= gridH) continue;

            int c = ny * gridW + nx;
            int count = cellCount[c];
            if (count > maxPerCell) count = maxPerCell;

            for (int s = 0; s < count; ++s) {
                int j = cellSlots[c * maxPerCell + s];
                if (j <= (int)i) continue; // avoid double pairs

                float xj = x[j], yj = y[j];
                float dx = xj - xi;
                float dy = yj - yi;
                float d2 = dx * dx + dy * dy;

                if (d2 >= minDist2 || d2 < 1e-12f) continue;

                float d = sqrtf(d2);
                float overlap = (minDist - d);

                // normal
                float nxn = dx / d;
                float nyn = dy / d;

                // mass-weighted correction
                float mi = m[i];
                float mj = m[j];
                float wi = 1.0f / mi;
                float wj = 1.0f / mj;
                float wsum = wi + wj;

                float pushI = (overlap * (wi / wsum)) * 0.5f;
                float pushJ = (overlap * (wj / wsum)) * 0.5f;

                // atomic position corrections (pairwise)
                atomicAdd(&x[i], -nxn * pushI);
                atomicAdd(&y[i], -nyn * pushI);
                atomicAdd(&x[j], nxn * pushJ);
                atomicAdd(&y[j], nyn * pushJ);

                // small velocity separation along normal (prevents sticking)
                float vrel = (vx[j] - vx[i]) * nxn + (vy[j] - vy[i]) * nyn;
                if (vrel < 0.0f) {
                    float impulse = -0.35f * vrel; // small “bounce”
                    atomicAdd(&vx[i], -impulse * nxn);
                    atomicAdd(&vy[i], -impulse * nyn);
                    atomicAdd(&vx[j], impulse * nxn);
                    atomicAdd(&vy[j], impulse * nyn);
                }
            }
        }
    }
}
