#include "Renderer.hpp"
#include "Simulation.cuh"

#include <vector>
#include <cstdio>

void Renderer::init(unsigned particleCount, float radiusPx) {
    m_count = particleCount;
    m_radius = radiusPx;

    m_points.setPrimitiveType(sf::Points);
    m_points.resize(m_count);

    // init vertices
    for (unsigned i = 0; i < m_count; ++i) {
        m_points[i].position = sf::Vector2f(0.f, 0.f);
        m_points[i].color = sf::Color::White;
    }
}

void Renderer::updateFromSimulation(const Simulation& sim) {
    const float* xy = sim.hostPositionsXY(); // pinned host buffer (x0,y0,x1,y1,...)

    // If you want “bigger dots”: SFML points are 1px.
    // You can fake radius by drawing to a texture or shader; keep this starter simple.
    for (unsigned i = 0; i < m_count; ++i) {
        float x = xy[2 * i + 0];
        float y = xy[2 * i + 1];
        m_points[i].position = sf::Vector2f(x, y);
    }
}

void Renderer::draw(sf::RenderWindow& window) {
    window.draw(m_points);
}
