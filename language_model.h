#pragma once

#include <iostream>
#include <vector>

#include "transformer.h"
#include "layer_norm.h"
#include "embedding_lookup.h"
#include "tokenizer.h"

struct language_model {
public:
	std::vector<transformer> transformer_blocks;

	tokenizer tokenizer;
	layer_norm final_norm;
	embedding_lookup embedding;

	int transformers_count, embedding_size, ffn_size, heads_count;

	void create_language_model(int TC, int ES, int FFN_S, int HC) {
		transformers_count = TC;
		embedding_size = ES;
		ffn_size = FFN_S;
		heads_count = HC;

		final_norm.create_layer_norm(embedding_size);
		tokenizer.create_tokenizer();

		int vocab_size = tokenizer.get_vocabulary_size();
		embedding.create_embedding_lookup(embedding_size, vocab_size);

		transformer_blocks.resize(transformers_count);

		for (int i = 0; i < transformers_count; i++) {
			transformer transformer;
			transformer.create_transformer(embedding_size, ffn_size, heads_count);
			transformer_blocks.push_back(transformer);
		}
	}

	std::vector<std::vector<float>> forward(std::vector<int>& input_tokens) {
		auto current = embedding.vector_lookup_sequence(input_tokens);

		for (int i = 0; i < transformers_count; i++) {
			current = transformers.
		}
	}
};