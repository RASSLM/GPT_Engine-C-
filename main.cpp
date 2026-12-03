#include <iostream>
#include <string>
#include <vector>
#include <exception>

#include "separator.h"
#include "encoding.h"
#include "transformer.h"

int main()
{
    std::string text = "hi<|SEP|>how are you?<|EOS|>";

    separator separator;

    std::vector<std::string> result = separator.separate(text);

    if (result.size() < 2)
    {
        std::cout << "Invalid input format\n";
        return 1;
    }

    std::cout << "====== Separator ======\n";

    std::cout << "Input: " << result[0] << '\n';
    std::cout << "Output: " << result[1] << '\n';

    std::cout << "\n====== Tokenizer ======\n";

    try
    {
        auto encoder = GptEncoding::get_encoding(
            LanguageModel::CL100K_BASE
        );

        std::cout << "Tokenizer loaded successfully!\n";

        auto tokens1 = encoder->encode(result[0]);
        auto tokens2 = encoder->encode(result[1]);

        std::cout << "\nInput Tokens:\n";

        for (int token : tokens1)
        {
            std::cout << token << ", ";
        }

        std::cout << "\nOutput Tokens:\n";

        for (int token : tokens2)
        {
            std::cout << token << ", ";
        }

        std::cout << "\n\n====== Decoding ======\n";

        std::string decodedIn = encoder->decode(tokens1);
        std::string decodedOut = encoder->decode(tokens2);

        std::cout << "Decoded Input: " << decodedIn << '\n';
        std::cout << "Decoded Output: " << decodedOut << '\n';
    }
    catch (const std::exception& e)
    {
        std::cout << "Tokenizer error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}