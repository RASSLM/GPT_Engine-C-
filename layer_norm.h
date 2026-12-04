#pragma once

#include <iostream>
#include <vector>

struct layer_norm {
public:
	std::vector<float> gamma;
	std::vector<float> beta;

	float epsilon = 0.000001f;

	int embedding_size, tokens_len;

	void create_layer_norm(int ES) {
		embedding_size = ES;

		gamma.resize(embedding_size);
		beta.resize(embedding_size);

		for (int i = 0; i < embedding_size; i++) {
			gamma[i] = 1.0f;
			beta[i] = 0.0f;
		}
	}

	std::vector<std::vector<float>> normalize(std::vector<std::vector<float>>& inputs) {
		tokens_len = static_cast<int>(inputs.size());

		std::vector<std::vector<float>> output;

		output.assign(tokens_len, std::vector<float>(embedding_size, 0.0f));

		for (int i = 0; i < tokens_len; i++) {
			// calculating mean

			float mean = 0.0f;

			for (int j = 0; j < embedding_size; j++) {
				mean += inputs[i][j];
			}

			mean /= embedding_size;

			// calculating variance
			float variance = 0.0f;

			for (int j = 0; j < embedding_size; j++) {
				float difference = inputs[i][j] - mean;

				variance += difference * difference;
			}

			variance /= embedding_size;

			// normalizing
			float normalized = 0.0f;

			for (int j = 0; j < embedding_size; j++) {
				normalized = inputs[i][j] - mean / std::sqrt((variance + epsilon));
			}

			float inv_std = 1.0f / std::sqrt(variance + epsilon);
			for (int j = 0; j < embedding_size; j++) {
				output[i][j] = gamma[j] * (inputs[i][j] - mean) * inv_std + beta[j];
			}
		}

		return output;
	}
};