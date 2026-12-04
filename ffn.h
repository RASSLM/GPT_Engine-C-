#pragma once

#include <iostream>
#include <vector>
#include <random>

#include "Random.h"

struct ffn {
	std::vector<std::vector<float>> w1, w2;
	std::vector<float> b1, b2;

	int ffn_size, embedding_size, tokens_len;

	void generate_ffn(int ffn_s, int ES) {
		ffn_size = ffn_s;
		embedding_size = ES;

		float s1 = 1.0f / std::sqrt((float)embedding_size);
		float s2 = 1.0f / std::sqrt((float)ffn_size);

		w1.assign(embedding_size, std::vector<float>(ffn_size));
		w2.assign(ffn_size, std::vector<float>(embedding_size));
		b1.assign(ffn_size, 0.0f);
		b2.assign(embedding_size, 0.0f);

		for (auto& row : w1) for (auto& v : row) v = (dist(gen) * 2.0f - 1.0f) * s1;
		for (auto& row : w2) for (auto& v : row) v = (dist(gen) * 2.0f - 1.0f) * s2;
	}

	std::vector<std::vector<float>> forward(std::vector<std::vector<float>>& inputs) {
		tokens_len = (int)inputs.size();
		std::vector<std::vector<float>> hidden(tokens_len, std::vector<float>(ffn_size, 0.0f));
		std::vector<std::vector<float>> output(tokens_len, std::vector<float>(embedding_size, 0.0f));

		for (int i = 0; i < tokens_len; i++) {
			for (int j = 0; j < ffn_size; j++) {
				float sum = b1[j];
				for (int k = 0; k < embedding_size; k++) sum += inputs[i][k] * w1[k][j];
				hidden[i][j] = RELU(sum);
			}
			for (int j = 0; j < embedding_size; j++) {
				float sum = b2[j];
				for (int k = 0; k < ffn_size; k++) sum += hidden[i][k] * w2[k][j];
				output[i][j] = sum;       
			}
		}
		return output;
	}

	float RELU(float x) {
		return std::max(0.0f, x);
	}

};