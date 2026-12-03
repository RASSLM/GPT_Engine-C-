

#include <iostream>
#include <vector>
#include <random>
#include <limits>
#include <cmath>
#include <numbers>
#include <iomanip>

#include "RoPE.h"

std::random_device rd;
std::mt19937 gen(rd());

std::uniform_real_distribution<float> dist(0.0f, 1.0f);

struct head {
public:
	std::vector<std::vector<float>> Q, K, V, wQ, wK, wV;
	std::vector<float> bQ, bK, bV;

	RoPE rope;

	int heads_count, head_size, embedding_size, tokens_length;

	void create_head(int HC, int ES) {
		if (ES % HC != 0) {
			std::cout << "ES % HC != 0";
			return;
		}

		heads_count = HC;
		embedding_size = ES;
		head_size = embedding_size / heads_count;

		wQ.assign(embedding_size, std::vector<float>(head_size));
		wK.assign(embedding_size, std::vector<float>(head_size));
		wV.assign(embedding_size, std::vector<float>(head_size));

		bQ.resize(head_size);
		bK.resize(head_size);
		bV.resize(head_size);

		for (int i = 0; i < embedding_size; i++) {
			for (int j = 0; j < head_size; j++) {
				wQ[i][j] = dist(gen) * 2.0f - 1.0f;
				wK[i][j] = dist(gen) * 2.0f - 1.0f;
				wV[i][j] = dist(gen) * 2.0f - 1.0f;

				bQ[j] = dist(gen) * 2.0f - 1.0f;
				bK[j] = dist(gen) * 2.0f - 1.0f;
				bV[j] = dist(gen) * 2.0f - 1.0f;
			}
		}
	}

	void initiate_QKV(std::vector<std::vector<float>>& inputs) {
		int tokens_len = inputs.size();

		tokens_length = tokens_len;

		Q.assign(tokens_length, std::vector<float>(head_size));
		K.assign(tokens_length, std::vector<float>(head_size));
		V.assign(tokens_length, std::vector<float>(head_size));

		for (int i = 0; i < tokens_len; i++) {
			for (int j = 0; j < head_size; j++) {
				float Qsum = bQ[j];
				float Ksum = bK[j];
				float Vsum = bV[j];

				for (int k = 0; k < embedding_size; k++) {
					Qsum += inputs[i][k] * wQ[k][j];
					Ksum += inputs[i][k] * wK[k][j];
					Vsum += inputs[i][k] * wV[k][j];
				}

				Q[i][j] = Qsum;
				K[i][j] = Ksum;
				V[i][j] = Vsum;
			}
		}

		rope.head_size = head_size;

		Q = rope.apply(Q);
		K = rope.apply(K);
	}

	std::vector<std::vector<float>> get_attention() {
		std::vector<std::vector<float>> TK(
			head_size,
			std::vector<float>(tokens_length, 0.0f)
		);

		// transposing k
		for (int i = 0; i < tokens_length; i++) {
			for (int j = 0; j < head_size; j++) {
				TK[j][i] = K[i][j];
			}
		}

		std::vector<std::vector<float>> scores(
			tokens_length,
			std::vector<float>(tokens_length, 0.0f)
		);

		// calculating scores
		for (int i = 0; i < tokens_length; i++) {
			for (int j = 0; j < tokens_length; j++) {
				for (int k = 0; k < head_size; k++) {
					scores[i][j] += Q[i][k] * TK[k][i];
				}

				scores[i][j] /= std::sqrt(head_size);
			}
		}

		// casual mask
		for (int i = 0; i < tokens_length; i++) {
			for (int j = 0; j < tokens_length; j++) {
				if (j > i) {
					scores[i][j] = -std::numeric_limits<float>::infinity();
				}
			}
		}

		// softmax

		float sum;

		for (int i = 0; i < tokens_length; i++) {
			sum = 0.0f;

			for (int j = 0; j < tokens_length; j++) {
				scores[i][j] = std::exp(scores[i][j]);
				sum += scores[i][j];
			}

			// normalization
			for (int j = 0; j < tokens_length; j++) {
				scores[i][j] /= sum;
			}
		}

		// calculating attention probabilities
		std::vector<std::vector<float>> output(
			tokens_length,
			std::vector<float>(head_size, 0.0f)
		);

		for (int i = 0; i < tokens_length; i++) {
			for (int j = 0; j < tokens_length; j++) {
				for (int k = 0; k < head_size; k++) {
					output[i][k] += scores[i][j] * V[i][k];
				}
			}
		}

		return scores;
	}
};