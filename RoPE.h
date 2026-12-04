#pragma once

#include <vector>
#include <cmath>
#include <stdexcept>

struct RoPE {

    int head_size;
    float base = 10000.0f;

    RoPE(int headSize) : head_size(headSize) {

        if (head_size <= 0 || head_size % 2 != 0)
            throw std::invalid_argument("Head size must be positive and even.");
    }

    std::vector<std::vector<float>> apply(
        const std::vector<std::vector<float>>& matrix
    ) {

        int tokens_len = static_cast<int>(matrix.size());

        if (tokens_len > 0 && matrix[0].size() != head_size)
            throw std::invalid_argument("RoPE head size mismatch.");

        std::vector<std::vector<float>> result(
            tokens_len,
            std::vector<float>(head_size, 0.0f)
        );

        for (int i = 0; i < tokens_len; i++) {

            for (int j = 0; j < head_size; j += 2) {

                int pair_index = j / 2;

                float frequency = 1.0f / std::pow(
                    base,
                    (2.0f * pair_index) / head_size
                );

                float angle = i * frequency;

                float cos_angle = std::cos(angle);
                float sin_angle = std::sin(angle);

                float x0 = matrix[i][j];
                float x1 = matrix[i][j + 1];

                result[i][j] =
                    x0 * cos_angle - x1 * sin_angle;

                result[i][j + 1] =
                    x0 * sin_angle + x1 * cos_angle;
            }
        }

        return result;
    }
};