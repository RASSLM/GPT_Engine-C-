#include <iostream>
#include "separator.h"

int main() {
	std::string text = "hi<|SEP|>how are you?<|EOS|>";

	separator separator;

	std::vector<std::string> result = separator.separate(text);

	std::cout << result[0] << " " << result[1];
}