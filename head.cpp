#include <iostream>
#include <vector>
#include <random>

#include "RoPE.h"

std::random_device rd;
std::mt19937 gen(rd());

std::uniform_real_distribution<float> dist(0.0f, 1.0f);

RoPE rope;

struct head {
public:
	std::vector<std::vector<float>> Q, K, V, wQ, wK, wV;
	std::vector<float> bQ, bK, bV;

	int heads_count, head_size, embedding_size;

	void create_head(int HC, int ES) {
		if (ES % HC != 0) {
			std::cout << "ES % HC != 0";
			return;
		}

		heads_count = HC;
		embedding_size = ES;
		head_size = embedding_size / heads_count;

		for (int i = 0; i < embedding_size; i++) {
			for (int j = 0; j < head_size; j++) {
				wQ[i][j] = dist(gen) * 2.0f - 1.0f;
				wK[i][j] = dist(gen) * 2.0f - 1.0f;
				wV[i][j] = dist(gen) * 2.0f - 1.0f;
			}

			bQ[i] = dist(gen) * 2.0f - 1.0f;
			bK[i] = dist(gen) * 2.0f - 1.0f;
			bV[i] = dist(gen) * 2.0f - 1.0f;
		}
	}

	void initiate_QKV(std::vector<std::vector<float>>& inputs) {
		int tokens_len = inputs.size();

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

			rope.head_size = head_size;

			Q = rope.apply(Q);
			K = rope.apply(K);
		}
	}
};