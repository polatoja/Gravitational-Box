cmake_minimum_required(VERSION 3.24)
project(gravitation_box CUDA CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(SFML 2.5 COMPONENTS graphics window system REQUIRED)

add_executable(gravbox
    main.cpp
    Renderer.cpp
    Simulation.cpp
    SimulationKernels.cu
)

target_include_directories(gravbox PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gravbox PRIVATE sfml-graphics sfml-window sfml-system)

set_target_properties(gravbox PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Optional: better atomics perf on newer cards
# set(CMAKE_CUDA_ARCHITECTURES 75 86)
