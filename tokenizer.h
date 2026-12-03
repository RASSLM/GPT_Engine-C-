#pragma once

#include <iostream>
#include <vector>

#include "encoding.h"

auto encoder = GptEncoding::get_encoding(
	LanguageModel::CL100K_BASE
);

const int VOCABULAR_SIZE = 100277;

struct tokenizer {
public:
	std::vector<int> encode(std::string text) {
		return encoder->encode(text);
	}

	std::string decode(std::vector<int>& tokens) {
		return encoder->decode(tokens);
	}

	int get_vocabulary_size() {
		return VOCABULAR_SIZE;
	}
};