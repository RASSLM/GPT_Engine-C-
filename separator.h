#pragma once

#include <iostream>
#include <vector>

struct separator {
public:
	std::vector<std::string> separate(std::string line) {
        std::string delimiter = "<|SEP|>";

        size_t pos = line.find(delimiter);

        if (pos == std::string::npos) {
            return { line, "" };
        }

        std::string input = line.substr(0, pos);
        std::string output = line.substr(pos + delimiter.length());

        return { input, output };
	}
};