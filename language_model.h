#pragma once

#include <iostream>
#include <vector>

#include "transformer.h"
#include "layer_norm.h"
#include "embedding_lookup.h"
#include "tokenizer.h"
#include "lm_head.h"
#include "softmax.h"

struct language_model {
public:
	std::vector<transformer> transformer_blocks;

	lm_head lm_head;
	tokenizer tokenizer;
	layer_norm final_norm;
	embedding_lookup embedding;
	softmax softmax;

	int transformers_count, embedding_size, ffn_size, heads_count, vocab_size;

	void create_language_model(int TC, int ES, int FFN_S, int HC) {
		transformers_count = TC;
		embedding_size = ES;
		ffn_size = FFN_S;
		heads_count = HC;

		final_norm.create_layer_norm(embedding_size);
		tokenizer.create_tokenizer();
		
		vocab_size = tokenizer.get_vocabulary_size();
		embedding.create_embedding_lookup(embedding_size, vocab_size);
		lm_head.create_lm_head(embedding_size, heads_count, vocab_size);
		softmax.create_softmax();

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
			current = transformer_blocks[i].get_transformer_output(current);
		}

		auto normalized_out = final_norm.normalize(current);

		auto logits = lm_head.forward(normalized_out);

		return softmax.forward(logits);
	}
};