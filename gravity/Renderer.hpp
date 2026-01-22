#pragma once
#include <SFML/Graphics.hpp>

class Simulation;

class Renderer {
public:
    void init(unsigned particleCount, float radiusPx);

    // downloads positions from Simulation (device->host) and updates vertex buffer
    void updateFromSimulation(const Simulation& sim);

    void draw(sf::RenderWindow& window);

private:
    unsigned m_count = 0;
    float m_radius = 1.0f;

    // We render as points (fast). If you want true circles, it’s much slower for 100k.
    sf::VertexArray m_points; // sf::Points
};
