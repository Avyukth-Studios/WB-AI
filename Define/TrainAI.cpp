#include "WB.h"
#include <fstream>
#include <iostream>
#include <random>

void Mini_AI::aiTrain(int epochs, double rate) {
    learningRate = rate;
    epochsRun = 0;
    is_trained = false;
    dictionary.clear();

    fileLoadKnowledge("Define/Examplewords.txt", dictionary);

    numericInputs.clear();
    numericOutputs.clear();
    for (const auto& [word, meaning] : dictionary) {
        if (word.empty()) continue;
        std::vector<double> features;
        features.push_back(static_cast<double>(word.size()));
        double sumAscii = 0.0;
        int vowels = 0;
        for (unsigned char c : word) {
            sumAscii += c;
            if (std::string("aeiouAEIOU").find(static_cast<char>(c)) != std::string::npos)
                ++vowels;
        }
        features.push_back(sumAscii / static_cast<double>(word.size()));
        features.push_back(static_cast<double>(vowels));
        numericInputs.push_back(features);
        numericOutputs.push_back(meaning.definition.empty() ? 0.0 : 1.0);
    }

    exampleCount = static_cast<int>(numericInputs.size());
    vocabularySize = static_cast<int>(dictionary.size());
    if (numericInputs.empty()) {
        lastErrorValue = "No training examples were loaded.";
        return;
    }
    if (epochs < 0) {
        lastErrorValue = "Epoch count cannot be negative.";
        return;
    }

    std::mt19937 generator(seed == 0 ? std::random_device{}() : seed);
    std::uniform_real_distribution<double> distribution(-0.01, 0.01);
    weights.assign(numericInputs.front().size(), 0.0);
    for (double& weight : weights) weight = distribution(generator);
    bias = distribution(generator);

    for (int epoch = 0; epoch < epochs; ++epoch) {
        double totalLoss = 0.0;
        for (std::size_t i = 0; i < numericInputs.size(); ++i) {
            double prediction = mathForward(numericInputs[i]);
            totalLoss += mathComputeLoss(prediction, numericOutputs[i]);
            auto gradient = mathComputeGradient(numericInputs[i], prediction, numericOutputs[i]);
            mathUpdateWeights(gradient, learningRate);
        }
        ++epochsRun;
        if (verbose)
            std::cout << "Epoch " << epoch + 1 << '/' << epochs
                      << " | Avg Loss: " << totalLoss / numericInputs.size()
                      << " | Vocab: " << vocabularySize
                      << " | Examples: " << exampleCount << '\n';
    }

    is_trained = true;
    std::ofstream output("trained_model.txt", std::ios::trunc);
    if (!output) {
        lastErrorValue = "Could not write trained_model.txt.";
        is_trained = false;
        return;
    }
    for (double weight : weights) output << weight << ' ';
    output << '\n' << bias << '\n';
}
