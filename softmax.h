#pragma once

#include <iostream>
#include <vector>
#include <cmath>

struct softmax {
public:
	void create_softmax() {}

    std::vector<std::vector<float>> forward(const std::vector<std::vector<float>>& logits) {

        if (logits.empty() || logits[0].empty()) {
            throw std::invalid_argument("Logits cannot be empty.");
        }

        int tokens_len = static_cast<int>(logits.size());
        int vocab_size = static_cast<int>(logits[0].size());

        std::vector<std::vector<float>> probabilities(
            tokens_len,
            std::vector<float>(vocab_size, 0.0f)
        );

        for (int i = 0; i < tokens_len; i++) {
            float max = *std::max_element(
                logits[i].begin(),
                logits[i].end()
            );

            float sum = 0.0f;

            for (int j = 0; j < vocab_size; j++) {
                probabilities[i][j] =
                    std::exp(logits[i][j] - max);

                sum += probabilities[i][j];
            }

            for (int j = 0; j < vocab_size; j++) {
                probabilities[i][j] /= sum;
            }
        }

        return probabilities;
    }
};