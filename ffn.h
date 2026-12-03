#pragma once;

#include <iostream>
#include <vector>
#include <random>

inline std::random_device rd;
inline std::mt19937 gen(rd());
inline std::uniform_real_distribution<float> dist(0.0f, 1.0f);

struct ffn {
	std::vector<std::vector<float>> w1, w2;
	std::vector<float> b1, b2;

	int ffn_size, embedding_size, tokens_len;

	void generate_ffn(int ffn_s, int ES) {
		ffn_size = ffn_s;
		embedding_size = ES;

		w1.assign(embedding_size, std::vector<float>(ffn_size, 0.0f));
		w2.assign(ffn_size, std::vector<float>(embedding_size, 0.0f));

		b1.resize(embedding_size);
		b2.resize(ffn_size);

		for (int i = 0; i < embedding_size; i++) {
			for (int j = 0; j < ffn_size; j++) {
				w1[i][j] = dist(gen) * 2.0f - 1.0f;
				w2[j][i] = dist(gen) * 2.0f - 1.0f;

				b2[j] = dist(gen) * 2.0f - 1.0f;
			}

			b1[i] = dist(gen) * 2.0f - 1.0f;
		}
	}

	float RELU(float x) {
		return std::max(0.0f, x);
	}

	std::vector<std::vector<float>> forward(std::vector<std::vector<float>>& inputs) {
		tokens_len = static_cast<int>(inputs.size());

		std::vector<std::vector<float>> hidden;
		std::vector<std::vector<float>> output;

		hidden.assign(tokens_len, std::vector<float>(embedding_size, 0.0f));
		output.assign(tokens_len, std::vector<float>(ffn_size, 0.0f));

		for (int i = 0; i < tokens_len; i++) {
			for (int j = 0; j < embedding_size; j++) {
				float sum = b1[j];

				for (int k = 0; k < ffn_size; k++) {
					sum += inputs[i][j] * w1[j][k];
				}

				hidden[i][j] = RELU(sum);
			}
		}

		for (int i = 0; i < tokens_len; i++) {
			for (int j = 0; j < ffn_size; j++) {
				float sum = b2[j];

				for (int k = 0; k < embedding_size; k++) {
					sum += hidden[i][j] * w2[j][k];
				}

				output[i][j] = RELU(sum);
			}
		}

		return output;
	}
};