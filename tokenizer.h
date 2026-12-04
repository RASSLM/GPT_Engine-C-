#pragma once

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "encoding.h"

const int VOCABULAR_SIZE = 100277;

struct tokenizer {
public:
	std::shared_ptr<GptEncoding> encoder;

	void create_tokenizer() {
		encoder = GptEncoding::get_encoding(LanguageModel::CL100K_BASE);
	}

	std::vector<int> encode(const std::string& text) {
		return encoder->encode(text);
	}

	std::string decode(std::vector<int>& tokens) {
		return encoder->decode(tokens);
	}

	int get_vocabulary_size() {
		return VOCABULAR_SIZE;
	}
};