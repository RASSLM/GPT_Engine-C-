#pragma once

#include <iostream>
#include <vector>

#include "random.h"

struct lm_head {
public:
	std::vector<std::vector<float>> W;
	std::vector<float> B;

	int embedding_size, heads_count, tokens_len, vocab_size;

	void create_lm_head(int ES, int HC, int VS) {
		embedding_size = ES;
		heads_count = HC;
		vocab_size = VS;

		W.assign(ES, std::vector<float>(VS, 0.0f));
		B.resize(VS);

		for (int i = 0; i < embedding_size; i++) {
			for (int j = 0; j < vocab_size; j++) {
				W[i][j] = dist(gen) * 2.0f - 1.0f;
			}
		}

		for (int i = 0; i < vocab_size; i++) {
			B[i] = dist(gen) * 2.0f - 1.0f;
		}
	}

	std::vector<std::vector<float>> forward(std::vector<std::vector<float>>& inputs) {
		tokens_len = static_cast<int>(inputs.size());

		std::vector<std::vector<float>> logits(
			tokens_len,
			std::vector<float>(vocab_size, 0.0f)
		);

		for (int i = 0; i < tokens_len; i++) {
			for (int j = 0; j < vocab_size; j++) {
				float sum = B[j];

				for (int k = 0; k < embedding_size; k++) {
					sum += inputs[i][k] * W[k][j];
				}

				logits[i][j] = sum;
			}
		}

		return logits;
	}
};