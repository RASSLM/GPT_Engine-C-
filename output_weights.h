#pragma once;

#include <iostream>
#include <vector>
#include <random>

inline std::random_device rd;
inline std::mt19937 gen(rd());
inline std::uniform_real_distribution<float> dist(0.0f, 1.0f);

struct ouput_weights {
public:
	std::vector<std::vector<float>> wO;

	int embedding_size, tokens_len;

	void create_output_weights(int ES) {
		embedding_size = ES;

		wO.assign(embedding_size, std::vector<float>(embedding_size, 0.0f));

		for (int i = 0; i < embedding_size; i++) {
			for (int j = 0; j < embedding_size; j++) {
				wO[i][j] = dist(gen) * 2.0f - 1.0f;
			}
		}
	}

	std::vector<std::vector<float>> forward(std::vector<std::vector<float>>& inputs) {
		tokens_len = static_cast<int>(inputs.size());

		std::vector<std::vector<float>> output;

		output.assign(tokens_len, std::vector<float>(embedding_size, 0.0f));

		for (int i = 0; i < tokens_len; i++) {
			for (int j = 0; j < embedding_size; j++) {
				for (int k = 0; k < embedding_size; k++) {
					output[i][j] += inputs[i][j] * wO[j][k];
				}
			}
		}

		return output;
	}
};