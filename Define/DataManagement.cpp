#include "WB.h"
#include <cmath>

Mini_AI::Mini_AI()
    : bias(0.0), learningRate(0.0), epochsRun(0), is_trained(false),
      lastConfidence(0.0), threshold(0.5), fallback("I don't know."),
      exampleCount(0), responseCount(0), vocabularySize(0), verbose(false), seed(0) {}

void Mini_AI::aiReply(const std::vector<double>& input) {
    lastConfidence = mathForward(input);
}

void Mini_AI::aiReply(const std::string& input) {
    ++responseCount;
    if (!is_trained) {
        lastErrorValue = "The model is not trained.";
        lastConfidence = 0.0;
        return;
    }
    double score = bias;
    if (!weights.empty()) {
        std::vector<double> features = {
            static_cast<double>(input.size()),
            static_cast<double>(input.size() ? 0 : 1),
            static_cast<double>(0)
        };
        for (std::size_t i = 0; i < weights.size() && i < features.size(); ++i)
            score += weights[i] * features[i];
    }
    lastConfidence = 1.0 / (1.0 + std::exp(-score));
}

void Mini_AI::aiReply(const int& input) {
    aiReply(std::vector<double>{static_cast<double>(input)});
}

void Mini_AI::aiAccuracy(const std::vector<double>& expectedOutputs) {
    if (numericOutputs.empty() || expectedOutputs.empty()) {
        lastErrorValue = "No outputs available for accuracy calculation.";
        return;
    }
    std::size_t count = std::min(numericOutputs.size(), expectedOutputs.size());
    std::size_t matches = 0;
    for (std::size_t i = 0; i < count; ++i)
        if (numericOutputs[i] == expectedOutputs[i]) ++matches;
    lastConfidence = static_cast<double>(matches) / static_cast<double>(count);
}

double Mini_AI::mathForward(const std::vector<double>& input) {
    double result = bias;
    for (std::size_t i = 0; i < weights.size() && i < input.size(); ++i)
        result += weights[i] * input[i];
    return 1.0 / (1.0 + std::exp(-result));
}

double Mini_AI::mathComputeLoss(double prediction, double expected) {
    const double epsilon = 1e-12;
    return -(expected * std::log(prediction + epsilon)
             + (1.0 - expected) * std::log1p(-prediction + epsilon));
}

std::vector<double> Mini_AI::mathComputeGradient(const std::vector<double>& input,
                                                 double prediction,
                                                 double expected) {
    std::vector<double> gradient(input.size(), 0.0);
    double error = prediction - expected;
    for (std::size_t i = 0; i < gradient.size(); ++i)
        gradient[i] = error * input[i];
    return gradient;
}

void Mini_AI::mathUpdateWeights(const std::vector<double>& gradient, double rate) {
    for (std::size_t i = 0; i < weights.size() && i < gradient.size(); ++i)
        weights[i] -= rate * gradient[i];
}
