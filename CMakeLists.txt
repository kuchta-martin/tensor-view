cmake_minimum_required(VERSION 3.16)
project(tensor-view VERSION 1.0 LANGUAGES CXX)

# ── Language standard ────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Compiler warnings ────────────────────────────────────────────────────────
add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wshadow
)

# ── Main executable ──────────────────────────────────────────────────────────
add_executable(tensor-view
    src/main.cpp
)

target_include_directories(tensor-view PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
