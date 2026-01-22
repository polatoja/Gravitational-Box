#pragma once
#include <cstddef>

enum class SpawnShape : int {
    Circle = 0,
    Rect,
    Ring,
    Line,
    DiskSpiral,
    TwoBlobs,
    GridJitter,
    Heart,
    COUNT
};


struct SimParams {
    float radius = 1.5f;
    float gravity = 900.0f;
    float restitution = 0.6f;
    float damping = 0.999f;
    int solverIters = 2;

    float boxW = 1280.f;
    float boxH = 720.f;
};

class Simulation {
public:

    float* m_d_x = nullptr;
    float* m_d_y = nullptr;
    float* m_d_vx = nullptr;
    float* m_d_vy = nullptr;
    float* m_d_m = nullptr;

    Simulation();
    ~Simulation();

    bool init(unsigned particleCount, const SimParams& params);
    void setBox(float w, float h);

    void randomizeInCircle(float cx, float cy, float R);
    void randomizeInRect(float x, float y, float w, float h);

    void step(float dt);

    unsigned count() const { return m_count; }

    // returns pinned host buffer containing interleaved XY: [x0,y0,x1,y1,...]
    const float* hostPositionsXY() const { return m_h_xy; }

    void seed(SpawnShape shape);              // reset using current box size
    void setSeedParams(float cx, float cy);   // optional, if you want custom center
    SpawnShape currentShape() const { return m_shape; }

private:
    void freeAll();
    void downloadPositions(); // device->host

private:
    unsigned m_count = 0;
    SimParams m_params{};

    // device arrays
    

    // grid (uniform spatial hash)
    int m_gridW = 0;
    int m_gridH = 0;
    float m_cellSize = 0.f;

    int* m_d_cellCount = nullptr;     // [gridW*gridH]
    int* m_d_cellSlots = nullptr;     // [gridW*gridH * MAX_PER_CELL]
    static constexpr int MAX_PER_CELL = 64;

    // pinned host buffer for rendering
    float* m_h_xy = nullptr;          // [2*m_count]

    SpawnShape m_shape = SpawnShape::Circle;
    float m_seedCx = 0.f;
    float m_seedCy = 0.f;

};
