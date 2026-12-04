#pragma once

#include <random>

inline std::random_device rd;
inline std::mt19937 gen(rd());
inline std::uniform_real_distribution<float> dist(0.0f, 1.0f);