
#pragma once

#include <iostream>
#include <vector>
#include <random>
#include <limits>
#include <cmath>
#include <numbers>
#include <iomanip>
#include <stdexcept>
#include <memory>

#include "RoPE.h"

inline std::random_device rd;
inline std::mt19937 gen(rd());
inline std::uniform_real_distribution<float> dist(0.0f, 1.0f);

struct head {
public:

    std::vector<std::vector<float>> Q, K, V, wQ, wK, wV;
    std::vector<float> bQ, bK, bV;

    std::unique_ptr<RoPE> rope = nullptr;

    int heads_count, head_size, embedding_size, tokens_length = 0;

    static int validate_head_size(int HC, int ES) {
        if (HC <= 0 || ES <= 0 || ES % HC != 0) {
            throw std::invalid_argument("Invalid head configuration.");
        }

        int size = ES / HC;

        if (size % 2 != 0) {
            throw std::invalid_argument("RoPE requires an even head size.");
        }

        return size;
    }

    head() = default;

    head(int HC, int ES) {
        create_head(HC, ES);
    }

    void create_head(int HC, int ES) {

        if (HC <= 0 || ES <= 0 || ES % HC != 0) {
            throw std::invalid_argument("Invalid head configuration.");
        }

        heads_count = HC;
        embedding_size = ES;
        head_size = embedding_size / heads_count;

        if (head_size % 2 != 0) {
            throw std::invalid_argument("RoPE requires an even head size.");
        }

        rope = std::make_unique<RoPE>(head_size);

        wQ.assign(embedding_size, std::vector<float>(head_size));
        wK.assign(embedding_size, std::vector<float>(head_size));
        wV.assign(embedding_size, std::vector<float>(head_size));

        bQ.resize(head_size);
        bK.resize(head_size);
        bV.resize(head_size);

        for (int i = 0; i < embedding_size; i++) {
            for (int j = 0; j < head_size; j++) {

                wQ[i][j] = dist(gen) * 2.0f - 1.0f;
                wK[i][j] = dist(gen) * 2.0f - 1.0f;
                wV[i][j] = dist(gen) * 2.0f - 1.0f;

                bQ[j] = dist(gen) * 2.0f - 1.0f;
                bK[j] = dist(gen) * 2.0f - 1.0f;
                bV[j] = dist(gen) * 2.0f - 1.0f;
            }
        }
    }

    void initiate_QKV(const std::vector<std::vector<float>>& inputs) {

        int tokens_len = static_cast<int>(inputs.size());

        if (tokens_len == 0) {
            throw std::invalid_argument("Input cannot be empty.");
        }

        for (const auto& token : inputs) {
            if (token.size() != static_cast<size_t>(embedding_size)) {
                throw std::invalid_argument("Input embedding size mismatch.");
            }
        }

        tokens_length = tokens_len;

        Q.assign(tokens_length, std::vector<float>(head_size));
        K.assign(tokens_length, std::vector<float>(head_size));
        V.assign(tokens_length, std::vector<float>(head_size));

        for (int i = 0; i < tokens_len; i++) {
            for (int j = 0; j < head_size; j++) {

                float Qsum = bQ[j];
                float Ksum = bK[j];
                float Vsum = bV[j];

                for (int k = 0; k < embedding_size; k++) {

                    Qsum += inputs[i][k] * wQ[k][j];
                    Ksum += inputs[i][k] * wK[k][j];
                    Vsum += inputs[i][k] * wV[k][j];
                }

                Q[i][j] = Qsum;
                K[i][j] = Ksum;
                V[i][j] = Vsum;
            }
        }

        Q = rope->apply(Q);
        K = rope->apply(K);
    }

    std::vector<std::vector<float>> get_attention() {

        if (tokens_length == 0) {
            throw std::runtime_error("Call initiate_QKV() first.");
        }

        // transpose k

        std::vector<std::vector<float>> TK(
            head_size,
            std::vector<float>(tokens_length, 0.0f)
        );

        for (int i = 0; i < tokens_length; i++) {
            for (int j = 0; j < head_size; j++) {
                TK[j][i] = K[i][j];
            }
        }

        // calculating scores

        std::vector<std::vector<float>> scores(
            tokens_length,
            std::vector<float>(tokens_length, 0.0f)
        );

        for (int i = 0; i < tokens_length; i++) {
            for (int j = 0; j < tokens_length; j++) {

                for (int k = 0; k < head_size; k++) {
                    scores[i][j] += Q[i][k] * TK[k][j];
                }

                scores[i][j] /= std::sqrt(static_cast<float>(head_size));
            }
        }

        // Causal mask

        for (int i = 0; i < tokens_length; i++) {
            for (int j = 0; j < tokens_length; j++) {

                if (j > i) {
                    scores[i][j] = -std::numeric_limits<float>::infinity();
                }
            }
        }

        // Softmax (numerically stable)

        for (int i = 0; i < tokens_length; i++) {

            float max_score = *std::max_element(
                scores[i].begin(),
                scores[i].end()
            );

            float sum = 0.0f;

            for (int j = 0; j < tokens_length; j++) {
                scores[i][j] = std::exp(scores[i][j] - max_score);
                sum += scores[i][j];
            }

            for (int j = 0; j < tokens_length; j++) {
                scores[i][j] /= sum;
            }
        }

        // Attention output: Softmax(QK^T) * V

        std::vector<std::vector<float>> output(
            tokens_length,
            std::vector<float>(head_size, 0.0f)
        );

        for (int i = 0; i < tokens_length; i++) {
            for (int j = 0; j < tokens_length; j++) {
                for (int k = 0; k < head_size; k++) {

                    output[i][k] += scores[i][j] * V[j][k];
                }
            }
        }

        return output;
    }
};
