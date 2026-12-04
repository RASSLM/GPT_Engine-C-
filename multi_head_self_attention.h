#pragma once

#include <iostream>
#include <vector>

#include "head.h"
#include "output_weights.h"

struct multi_head_self_attention {
public:
	std::vector<head> heads;
	std::vector<std::vector<std::vector<float>>> outputs;
	std::vector<std::vector<float>> concat_matrix;

	ouput_weights wO;

	int embedding_size, heads_count, tokens_len;

	void create_multi_head_self_attention(int ES, int HC) {
		embedding_size = ES;
		heads_count = HC;

		for (int i = 0; i < heads_count; i++) {
			heads.emplace_back(heads_count, embedding_size);   // uses head(int HC, int ES)
		}

		wO.create_output_weights(embedding_size);
	}

	void get_attention() {
		outputs.clear();

		for (int i = 0; i < heads_count; i++) {
			outputs.push_back(heads[i].get_attention());
		}
	}

	void generate_concat_matrix() {
		concat_matrix.assign(tokens_len, std::vector<float>(embedding_size, 0.0f));

		for (int i = 0; i < heads_count; i++) {
			for (int j = 0; j < tokens_len; j++) {
				for (int k = 0; k < heads[i].head_size; k++) {
					concat_matrix[j][i * heads[i].head_size + k] = outputs[i][j][k];
				}
			}
		}
	}

	std::vector<std::vector<float>> forward(std::vector<std::vector<float>>& inputs) {
		tokens_len = static_cast<int>(inputs.size());

		for (auto &head : heads) {
			head.initiate_QKV(inputs);
		}

		get_attention();

		generate_concat_matrix();

		if (concat_matrix.empty()) {
			std::cout << "concat matrix is empty";
		}

		return wO.forward(concat_matrix);
	}
};