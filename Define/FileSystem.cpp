#include "WB.h"
#include <fstream>

void Mini_AI::fileLoadKnowledge(const std::string& filename,
                                std::map<std::string, WordEntry>& dictionary) {
    std::ifstream input(filename);
    if (!input) {
        lastErrorValue = "Error opening file for reading: " + filename;
        return;
    }
    std::string line;
    int count = 0;
    while (std::getline(input, line)) {
        std::size_t equals = line.find('=');
        if (equals == std::string::npos) continue;
        std::size_t first = line.find("||", equals + 1);
        if (first == std::string::npos) continue;
        std::size_t second = line.find("||", first + 2);
        if (second == std::string::npos) continue;
        dictionary[line.substr(0, equals)] = {
            line.substr(equals + 1, first - equals - 1),
            line.substr(first + 2, second - first - 2),
            line.substr(second + 2)
        };
        ++count;
    }
    vocabularySize = count;
}

void Mini_AI::fileSaveKnowledge(const std::string& filename,
                                const std::map<std::string, WordEntry>& dictionary) {
    std::ofstream output(filename, std::ios::out | std::ios::trunc);
    if (!output) {
        lastErrorValue = "Error opening file for writing: " + filename;
        return;
    }
    for (const auto& [word, entry] : dictionary) {
        output << word << '=' << entry.definition << "||"
               << entry.partOfSpeech << "||" << entry.sentence << '\n';
    }
}
