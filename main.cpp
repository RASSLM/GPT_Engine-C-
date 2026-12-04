#include <iostream>
#include <string>
#include <vector>
#include <exception>

#include "separator.h"
#include "encoding.h"
#include "transformer.h"
#include "embedding_lookup.h"
#include "tokenizer.h"

const int embedding_size = 128, heads_count = 4, ffn_size = 128;

int main()
{
    std::string text = "hi<|SEP|>how are you?<|EOS|>";

    separator separator;
    transformer transformer;
    transformer.create_transformer(embedding_size, ffn_size, heads_count);

    std::vector<std::string> result = separator.separate(text);

    try
    {
        tokenizer tokenizer;
        tokenizer.create_tokenizer();

        int vocab_size = tokenizer.get_vocabulary_size();

        embedding_lookup embedding;
        embedding.create_embedding_lookup(embedding_size, vocab_size);

        auto input_tokens = tokenizer.encode(result[0]);
        auto output_tokens = tokenizer.encode(result[1]);

        auto inputs_lookup = embedding.vector_lookup_sequence(input_tokens);
        auto outputs_lookup = embedding.vector_lookup_sequence(output_tokens);

        auto inputs_out = transformer.get_transformer_output(inputs_lookup);
        auto outputs_out = transformer.get_transformer_output(outputs_lookup);

        std::cout << "inputs_out" << std::endl;

        for (int i = 0; i < static_cast<int>(input_tokens.size()); i++) {
            for (int j = 0; j < embedding_size; j++) {
                std::cout << inputs_out[i][j] << ", ";
            }

            std::cout << std::endl;
            std::cout << "=======================";
            std::cout << std::endl;
        }

        std::cout << "outputs_out" << std::endl;

        for (int i = 0; i < static_cast<int>(outputs_out.size()); i++) {
            for (int j = 0; j < embedding_size; j++) {
                std::cout << outputs_out[i][j] << ", ";
            }

            std::cout << std::endl;
            std::cout << "=======================";
            std::cout << std::endl;
        }
    }
    catch (const std::exception& e)
    {
        std::cout << "Tokenizer error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}