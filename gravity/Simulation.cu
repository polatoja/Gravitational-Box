#include "Simulation.cuh"
#include "SimulationKernels.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <algorithm>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdlib>

static void checkCuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::printf("CUDA error: %s: %s\n", msg, cudaGetErrorString(e));
        std::abort();
    }
}

static std::mt19937& rng() {
    static std::mt19937 g(123);
    return g;
}

static void uploadAll(Simulation& s,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& vx,
    const std::vector<float>& vy,
    const std::vector<float>& m) {
    checkCuda(cudaMemcpy(s.m_d_x, x.data(), s.count() * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
    checkCuda(cudaMemcpy(s.m_d_y, y.data(), s.count() * sizeof(float), cudaMemcpyHostToDevice), "cpy y");
    checkCuda(cudaMemcpy(s.m_d_vx, vx.data(), s.count() * sizeof(float), cudaMemcpyHostToDevice), "cpy vx");
    checkCuda(cudaMemcpy(s.m_d_vy, vy.data(), s.count() * sizeof(float), cudaMemcpyHostToDevice), "cpy vy");
    checkCuda(cudaMemcpy(s.m_d_m, m.data(), s.count() * sizeof(float), cudaMemcpyHostToDevice), "cpy m");
}

Simulation::Simulation() {}
Simulation::~Simulation() { freeAll(); }

void Simulation::freeAll() {
    if (m_d_x) cudaFree(m_d_x);
    if (m_d_y) cudaFree(m_d_y);
    if (m_d_vx) cudaFree(m_d_vx);
    if (m_d_vy) cudaFree(m_d_vy);
    if (m_d_m) cudaFree(m_d_m);

    if (m_d_cellCount) cudaFree(m_d_cellCount);
    if (m_d_cellSlots) cudaFree(m_d_cellSlots);

    if (m_h_xy) cudaFreeHost(m_h_xy);

    m_d_x = m_d_y = m_d_vx = m_d_vy = m_d_m = nullptr;
    m_d_cellCount = m_d_cellSlots = nullptr;
    m_h_xy = nullptr;
    m_count = 0;
}

bool Simulation::init(unsigned particleCount, const SimParams& params) {
    freeAll();

    m_count = particleCount;
    m_params = params;

    checkCuda(cudaMalloc(&m_d_x, m_count * sizeof(float)), "malloc x");
    checkCuda(cudaMalloc(&m_d_y, m_count * sizeof(float)), "malloc y");
    checkCuda(cudaMalloc(&m_d_vx, m_count * sizeof(float)), "malloc vx");
    checkCuda(cudaMalloc(&m_d_vy, m_count * sizeof(float)), "malloc vy");
    checkCuda(cudaMalloc(&m_d_m, m_count * sizeof(float)), "malloc m");

    checkCuda(cudaMallocHost(&m_h_xy, 2 * m_count * sizeof(float)), "mallocHost xy");

    setBox(m_params.boxW, m_params.boxH);
    return true;
}

void Simulation::setBox(float w, float h) {
    m_params.boxW = w;
    m_params.boxH = h;

    // cell size ~ 2R (a bit bigger helps)
    m_cellSize = std::max(2.5f * m_params.radius, 4.0f);

    m_gridW = std::max(1, (int)(m_params.boxW / m_cellSize) + 1);
    m_gridH = std::max(1, (int)(m_params.boxH / m_cellSize) + 1);

    int cells = m_gridW * m_gridH;

    if (m_d_cellCount) cudaFree(m_d_cellCount);
    if (m_d_cellSlots) cudaFree(m_d_cellSlots);

    checkCuda(cudaMalloc(&m_d_cellCount, cells * sizeof(int)), "malloc cellCount");
    checkCuda(cudaMalloc(&m_d_cellSlots, cells * MAX_PER_CELL * sizeof(int)), "malloc cellSlots");
}

void Simulation::randomizeInCircle(float cx, float cy, float R) {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> ang(0.f, 6.2831853f);
    std::uniform_real_distribution<float> rad(0.f, 1.f);
    std::uniform_real_distribution<float> vel(-60.f, 60.f);
    std::uniform_real_distribution<float> mass(0.5f, 3.0f);

    std::vector<float> x(m_count), y(m_count), vx(m_count), vy(m_count), m(m_count);

    for (unsigned i = 0; i < m_count; ++i) {
        float a = ang(rng);
        float rr = std::sqrt(rad(rng)) * R;
        x[i] = cx + rr * std::cos(a);
        y[i] = cy + rr * std::sin(a);

        vx[i] = vel(rng);
        vy[i] = vel(rng);

        m[i] = mass(rng);
    }

    checkCuda(cudaMemcpy(m_d_x, x.data(), m_count * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
    checkCuda(cudaMemcpy(m_d_y, y.data(), m_count * sizeof(float), cudaMemcpyHostToDevice), "cpy y");
    checkCuda(cudaMemcpy(m_d_vx, vx.data(), m_count * sizeof(float), cudaMemcpyHostToDevice), "cpy vx");
    checkCuda(cudaMemcpy(m_d_vy, vy.data(), m_count * sizeof(float), cudaMemcpyHostToDevice), "cpy vy");
    checkCuda(cudaMemcpy(m_d_m, m.data(), m_count * sizeof(float), cudaMemcpyHostToDevice), "cpy m");
}

void Simulation::randomizeInRect(float x0, float y0, float w, float h) {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> rx(x0, x0 + w);
    std::uniform_real_distribution<float> ry(y0, y0 + h);
    std::uniform_real_distribution<float> vel(-60.f, 60.f);
    std::uniform_real_distribution<float> mass(0.5f, 3.0f);

    std::vector<float> x(m_count), y(m_count), vx(m_count), vy(m_count), m(m_count);

    for (unsigned i = 0; i < m_count; ++i) {
        x[i] = rx(rng);
        y[i] = ry(rng);
        vx[i] = vel(rng);
        vy[i] = vel(rng);
        m[i] = mass(rng);
    }

    checkCuda(cudaMemcpy(m_d_x, x.data(), m_count * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
    checkCuda(cudaMemcpy(m_d_y, y.data(), m_count * sizeof(float), cudaMemcpyHostToDevice), "cpy y");
    checkCuda(cudaMemcpy(m_d_vx, vx.data(), m_count * sizeof(float), cudaMemcpyHostToDevice), "cpy vx");
    checkCuda(cudaMemcpy(m_d_vy, vy.data(), m_count * sizeof(float), cudaMemcpyHostToDevice), "cpy vy");
    checkCuda(cudaMemcpy(m_d_m, m.data(), m_count * sizeof(float), cudaMemcpyHostToDevice), "cpy m");
}

void Simulation::downloadPositions() {
    // copy x,y to pinned interleaved host buffer (two copies, simple starter)
    checkCuda(cudaMemcpy(m_h_xy + 0, m_d_x, m_count * sizeof(float), cudaMemcpyDeviceToHost), "dl x");
    checkCuda(cudaMemcpy(m_h_xy + m_count, m_d_y, m_count * sizeof(float), cudaMemcpyDeviceToHost), "dl y");

    // interleave in-place into [x0,y0,x1,y1,...]
    // currently buffer holds [x...][y...], so do a small CPU shuffle:
    // (cost is fine for 100k; if you want faster, do a kernel)
    static std::vector<float> tmp;
    tmp.resize(2 * m_count);
    for (unsigned i = 0; i < m_count; ++i) {
        tmp[2 * i + 0] = m_h_xy[i];
        tmp[2 * i + 1] = m_h_xy[m_count + i];
    }
    std::memcpy(m_h_xy, tmp.data(), 2 * m_count * sizeof(float));
}

void Simulation::step(float dt) {
    const int block = 256;
    const int grid = (int)((m_count + block - 1) / block);

    const int cells = m_gridW * m_gridH;

    // 1) integrate + wall collisions
    integrateAndWalls << <grid, block >> > (
        m_d_x, m_d_y, m_d_vx, m_d_vy, m_d_m, m_count,
        m_params.boxW, m_params.boxH,
        m_params.radius, m_params.gravity,
        m_params.restitution, m_params.damping, dt
        );

    // 2) rebuild grid
    cudaMemset(m_d_cellCount, 0, cells * sizeof(int));
    buildGrid << <grid, block >> > (
        m_d_x, m_d_y, m_count,
        m_gridW, m_gridH, m_cellSize,
        m_d_cellCount, m_d_cellSlots, MAX_PER_CELL
        );

    // 3) collisions (a few solver iterations is usually enough)
    for (int it = 0; it < m_params.solverIters; ++it) {
        solveCollisions << <grid, block >> > (
            m_d_x, m_d_y, m_d_vx, m_d_vy, m_d_m, m_count,
            m_gridW, m_gridH, m_cellSize,
            m_d_cellCount, m_d_cellSlots, MAX_PER_CELL,
            m_params.radius
            );
    }

    checkCuda(cudaDeviceSynchronize(), "sync step");
    downloadPositions();
}

void Simulation::setSeedParams(float cx, float cy) {
    m_seedCx = cx;
    m_seedCy = cy;
}

static const char* shapeName(SpawnShape s) {
    switch (s) {
    case SpawnShape::Circle:     return "Circle";
    case SpawnShape::Rect:       return "Rect";
    case SpawnShape::Ring:       return "Ring";
    case SpawnShape::Line:       return "Line";
    case SpawnShape::DiskSpiral: return "Spiral";
    case SpawnShape::TwoBlobs:   return "Two blobs";
    case SpawnShape::GridJitter: return "Grid jitter";
    case SpawnShape::Heart:      return "Heart";
    default: return "?";
    }
}

void Simulation::seed(SpawnShape shape) {
    m_shape = shape;

    // center defaults
    float cx = (m_seedCx != 0.f || m_seedCy != 0.f) ? m_seedCx : (m_params.boxW * 0.5f);
    float cy = (m_seedCx != 0.f || m_seedCy != 0.f) ? m_seedCy : (m_params.boxH * 0.5f);

    std::uniform_real_distribution<float> vel(-60.f, 60.f);
    std::uniform_real_distribution<float> mass(0.5f, 3.0f);
    std::uniform_real_distribution<float> u01(0.f, 1.f);

    std::vector<float> x(m_count), y(m_count), vx(m_count), vy(m_count), m(m_count);

    auto& gen = rng();

    auto fillCommon = [&] {
        for (unsigned i = 0; i < m_count; ++i) {
            vx[i] = vel(gen);
            vy[i] = vel(gen);
            m[i] = mass(gen);
        }
        };

    // keep particles away from walls a bit
    float pad = std::max(4.f * m_params.radius, 6.f);

    if (shape == SpawnShape::Circle) {
        std::uniform_real_distribution<float> ang(0.f, 6.2831853f);
        float R = std::min(m_params.boxW, m_params.boxH) * 0.22f;
        for (unsigned i = 0; i < m_count; ++i) {
            float a = ang(gen);
            float rr = std::sqrt(u01(gen)) * R;
            x[i] = cx + rr * std::cos(a);
            y[i] = cy + rr * std::sin(a);
        }
        fillCommon();
    }
    else if (shape == SpawnShape::Rect) {
        float w = m_params.boxW - 2 * pad;
        float h = m_params.boxH - 2 * pad;
        std::uniform_real_distribution<float> rx(pad, pad + w);
        std::uniform_real_distribution<float> ry(pad, pad + h);
        for (unsigned i = 0; i < m_count; ++i) { x[i] = rx(gen); y[i] = ry(gen); }
        fillCommon();
    }
    else if (shape == SpawnShape::Ring) {
        std::uniform_real_distribution<float> ang(0.f, 6.2831853f);
        float R0 = std::min(m_params.boxW, m_params.boxH) * 0.15f;
        float R1 = std::min(m_params.boxW, m_params.boxH) * 0.25f;
        for (unsigned i = 0; i < m_count; ++i) {
            float a = ang(gen);
            float rr = std::sqrt(u01(gen));
            float r = R0 + (R1 - R0) * rr;
            x[i] = cx + r * std::cos(a);
            y[i] = cy + r * std::sin(a);
        }
        fillCommon();
    }
    else if (shape == SpawnShape::Line) {
        float x0 = pad;
        float x1 = m_params.boxW - pad;
        std::uniform_real_distribution<float> rx(x0, x1);
        std::normal_distribution<float> ny(0.f, 12.f);
        for (unsigned i = 0; i < m_count; ++i) {
            x[i] = rx(gen);
            y[i] = cy + ny(gen);
        }
        fillCommon();
    }
    else if (shape == SpawnShape::DiskSpiral) {
        std::uniform_real_distribution<float> ang(0.f, 6.2831853f);
        float R = std::min(m_params.boxW, m_params.boxH) * 0.28f;
        for (unsigned i = 0; i < m_count; ++i) {
            float t = (float)i / (float)m_count;          // 0..1
            float a = 20.f * 6.2831853f * t;              // many turns
            float r = R * t;
            x[i] = cx + r * std::cos(a) + (u01(gen) - 0.5f) * 4.f;
            y[i] = cy + r * std::sin(a) + (u01(gen) - 0.5f) * 4.f;
        }
        fillCommon();
    }
    else if (shape == SpawnShape::TwoBlobs) {
        std::normal_distribution<float> n(0.f, 40.f);
        float dx = std::min(m_params.boxW, m_params.boxH) * 0.18f;
        for (unsigned i = 0; i < m_count; ++i) {
            float side = (i < m_count / 2) ? -1.f : 1.f;
            x[i] = cx + side * dx + n(gen);
            y[i] = cy + n(gen);
        }
        fillCommon();
    }
    else if (shape == SpawnShape::GridJitter) {
        // approximate square grid
        unsigned cols = (unsigned)std::sqrt((double)m_count);
        if (cols < 1) cols = 1;
        unsigned rows = (m_count + cols - 1) / cols;

        float w = m_params.boxW - 2 * pad;
        float h = m_params.boxH - 2 * pad;
        float sx = w / (float)cols;
        float sy = h / (float)rows;

        std::uniform_real_distribution<float> j(-0.35f, 0.35f);

        for (unsigned i = 0; i < m_count; ++i) {
            unsigned r = i / cols;
            unsigned c = i % cols;
            x[i] = pad + (c + 0.5f + j(gen)) * sx;
            y[i] = pad + (r + 0.5f + j(gen)) * sy;
        }
        fillCommon();
    }
    else if (shape == SpawnShape::Heart) {
        // param heart curve, then jitter points around it
        // x = 16 sin^3 t, y = 13 cos t - 5 cos 2t - 2 cos 3t - cos 4t
        std::uniform_real_distribution<float> tdist(0.f, 6.2831853f);
        std::normal_distribution<float> jitter(0.f, 10.f);

        float scale = std::min(m_params.boxW, m_params.boxH) * 0.015f; // tweak
        for (unsigned i = 0; i < m_count; ++i) {
            float t = tdist(gen);
            float xs = 16.f * std::pow(std::sin(t), 3.f);
            float ys = 13.f * std::cos(t) - 5.f * std::cos(2.f * t) - 2.f * std::cos(3.f * t) - std::cos(4.f * t);
            x[i] = cx + xs * scale + jitter(gen);
            y[i] = cy - ys * scale + jitter(gen); // minus to flip upright
        }
        fillCommon();
    }

    // clamp into the box (avoids spawning outside after jitter)
    float minX = m_params.radius;
    float minY = m_params.radius;
    float maxX = m_params.boxW - m_params.radius;
    float maxY = m_params.boxH - m_params.radius;
    for (unsigned i = 0; i < m_count; ++i) {
        x[i] = std::min(maxX, std::max(minX, x[i]));
        y[i] = std::min(maxY, std::max(minY, y[i]));
    }

    uploadAll(*this, x, y, vx, vy, m);
}
