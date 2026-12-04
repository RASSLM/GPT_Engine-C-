#pragma once

#include <iostream>
#include <vector>
#include <random>


inline std::random_device rd;
inline std::mt19937 gen(rd());
inline std::uniform_real_distribution<float> dist(0.0f, 1.0f);

struct embedding_lookup {
public:
	std::vector<std::vector<float>> embedding_matrix;

	int embedding_size, vocab_size;

	void create_embedding_lookup(int ES, int VS) {
		embedding_size = ES;
		vocab_size = VS;

		embedding_matrix.assign(vocab_size, std::vector<float>(embedding_size, 0.0f));

		for (int i = 0; i < vocab_size; i++) {
			for (int j = 0; j < embedding_size; j++) {
				embedding_matrix[i][j] = dist(gen) * 2.0f - 1.0f;
			}
		}
	}

	std::vector<std::vector<float>> vector_lookup_sequence(std::vector<int>& tokens_ids) {
		std::vector<std::vector<float>> result(
			tokens_ids.size(),
			std::vector<float>(embedding_size, 0.0f)
		);

		for (int i = 0; i < static_cast<int>(tokens_ids.size()); i++) {
			int tokenId = tokens_ids[i];

			if (tokenId < 0 || tokenId >= vocab_size) {
				throw std::out_of_range("Invalid token ID.");
			}

			for (int j = 0; j < embedding_size; j++) {
				result[i][j] = embedding_matrix[tokenId][j];
			}
		}

		return result;
	}

	std::vector<std::vector<float>> get_embedding_matrix() {
		return embedding_matrix;
	}
};