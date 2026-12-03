#pragma once;

#include <iostream>
#include <vector>

#include "multi_head_self_attention.h"
#include "layer_norm.h"
#include "ffn.h"

struct transformer {
public:
	multi_head_self_attention self_attention;

	layer_norm norm1, norm2;

	ffn ffn;

	int embedding_size, ffn_size, heads_count, tokens_len;

	void create_transformer(int ES, int FFN_S, int HC) {
		embedding_size = ES;
		ffn_size = FFN_S;
		heads_count = HC;

		self_attention.create_attention(embedding_size, heads_count);

		norm1.create_layer_norm(embedding_size);
		norm2.create_layer_norm(embedding_size);

		ffn.generate_ffn(ffn_size, embedding_size);
	}

	std::vector<std::vector<float>> ffn_output(std::vector<std::vector<float>>& inputs) {
		return ffn.forward(inputs);
	}

	std::vector<std::vector<float>> self_attention_output(std::vector<std::vector<float>>& inputs) {
		return self_attention.forward(inputs);
	}

	std::vector<std::vector<float>> residual_connection(
		std::vector<std::vector<float>>& inputs,
		std::vector<std::vector<float>>& attention_outputs
	) {
		std::vector<std::vector<float>> outputs;

		outputs.assign(tokens_len, std::vector<float>(embedding_size, 0.0f));

		for (int i = 0; i < tokens_len; i++) {
			for (int j = 0; j < embedding_size; j++) {
				outputs[i][j] = inputs[i][j] + attention_outputs[i][j];
			}
		}

		return outputs;
	}

	std::vector<std::vector<float>> get_transformer_output(
		std::vector<std::vector<float>>& inputs
	) {
		tokens_len = static_cast<int>(inputs.size());

		std::vector<std::vector<float>> normalized1 
			= norm1.normalize(inputs);

		std::vector<std::vector<float>> self_attention_output 
			= self_attention.forward(inputs);

		std::vector<std::vector<float>> residual_connection_output
			= residual_connection(inputs, self_attention_output);

		std::vector<std::vector<float>> normalized2
			= norm2.normalize(residual_connection_output);

		std::vector<std::vector<float>> ffn_output 
			= ffn.forward(normalized2);

		return residual_connection(ffn_output, self_attention_output);
	}
};