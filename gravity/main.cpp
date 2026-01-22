#include "Renderer.hpp"
#include "Simulation.cuh"

#include <SFML/Graphics.hpp>
#include <cuda_runtime.h>
#include <cstdio>

int main() {
    // kick CUDA early (nice for timing / error surfacing)
    cudaFree(0);

    const unsigned N = 100000;         // >= 100k
    const float radiusPx = 1.5f;       // stays constant even when window resizes
    const float gravity = 900.0f;      // px/s^2 downward
    const float dtClamp = 1.0f / 30.0f;

    sf::RenderWindow window(sf::VideoMode(1920, 1080), "Gravitation Box (CUDA)", sf::Style::Default);
    window.setVerticalSyncEnabled(false);
    window.setFramerateLimit(0);

    // world is in pixel units (so radius is naturally constant in pixels)
    SimParams params{};
    params.radius = radiusPx;
    params.gravity = gravity;
    params.restitution = 0.6f;         // wall bounce
    params.damping = 0.999f;           // tiny global damping
    params.solverIters = 2;            // collision solver iterations per frame

    // init simulation with current window size as box bounds
    params.boxW = (float)window.getSize().x;
    params.boxH = (float)window.getSize().y;

    Simulation sim;
    if (!sim.init(N, params)) {
        std::puts("Failed to init simulation.");
        return 1;
    }

    SpawnShape shape = SpawnShape::Circle;
    sim.seed(shape);

    auto applyTitle = [&] {
        const char* name = nullptr;
        switch (shape) {
        case SpawnShape::Circle: name = "Circle"; break;
        case SpawnShape::Rect: name = "Rect"; break;
        case SpawnShape::Ring: name = "Ring"; break;
        case SpawnShape::Line: name = "Line"; break;
        case SpawnShape::DiskSpiral: name = "Spiral"; break;
        case SpawnShape::TwoBlobs: name = "Two blobs"; break;
        case SpawnShape::GridJitter: name = "Grid jitter"; break;
        case SpawnShape::Heart: name = "Heart"; break;
        default: name = "?"; break;
        }
        window.setTitle(std::string("Gravitation Box (CUDA) - ") + name + "   [Left/Right] shape, [R] reset");
        };
    applyTitle();


    Renderer renderer;
    renderer.init(N, radiusPx);

    sf::Clock clock;
    while (window.isOpen()) {
        sf::Event e;
        while (window.pollEvent(e)) {
            if (e.type == sf::Event::Closed) window.close();

            if (e.type == sf::Event::Resized) {
                // keep 1:1 pixel mapping (so radius stays constant)
                sf::View v(sf::FloatRect(0.f, 0.f, (float)e.size.width, (float)e.size.height));
                window.setView(v);

                params.boxW = (float)e.size.width;
                params.boxH = (float)e.size.height;
                sim.setBox(params.boxW, params.boxH);
            }

            if (e.type == sf::Event::KeyPressed) {
                if (e.key.code == sf::Keyboard::Right) {
                    int s = (int)shape;
                    s = (s + 1) % (int)SpawnShape::COUNT;
                    shape = (SpawnShape)s;
                    sim.seed(shape);
                    applyTitle();
                }
                else if (e.key.code == sf::Keyboard::Left) {
                    int s = (int)shape;
                    s = (s - 1);
                    if (s < 0) s = (int)SpawnShape::COUNT - 1;
                    shape = (SpawnShape)s;
                    sim.seed(shape);
                    applyTitle();
                }
                else if (e.key.code == sf::Keyboard::R) {
                    sim.seed(shape);
                }
            }

        }

        float dt = clock.restart().asSeconds();
        if (dt > dtClamp) dt = dtClamp;

        sim.step(dt);

        // pull positions for rendering
        renderer.updateFromSimulation(sim);

        window.clear(sf::Color(10, 10, 14));
        renderer.draw(window);
        window.display();
    }

    return 0;
}
