#ifndef AI_CORE_H
#define AI_CORE_H

#include <map>
#include <string>
#include <vector>

struct WordEntry {
    std::string definition;
    std::string partOfSpeech;
    std::string sentence;
};

class Mini_AI {
public:
    Mini_AI();

    void aiTrain(int epochs, double learningRate);

    void fileSaveKnowledge(const std::string& filename,
                           const std::map<std::string, WordEntry>& dictionary);
    void fileLoadKnowledge(const std::string& filename,
                           std::map<std::string, WordEntry>& dictionary);

    void aiReply(const std::vector<double>& input);
    void aiReply(const std::string& input);
    void aiReply(const int& input);

    void aiReplyString(const std::string& input) { aiReply(input); }
    void aiReplyNumeric(const int& input) { aiReply(input); }

    double aiLastConfidence();
    void aiAccuracy(const std::vector<double>& expectedOutputs);

    void setThreshold(double threshold);
    void setFallBack(const std::string& fallback);
    void setVerbose(bool verbose);
    void setSeed(int seed);

    int numExamples();
    int numResponses();
    int vocabSize();
    bool isTrained();
    std::string lastError();

    double mathForward(const std::vector<double>& input);
    double mathComputeLoss(double prediction, double expected);
    std::vector<double> mathComputeGradient(const std::vector<double>& input,
                                            double prediction,
                                            double expected);
    void mathUpdateWeights(const std::vector<double>& gradient, double learningRate);

private:
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<double> weights;
    std::vector<std::vector<double>> numericInputs;
    std::vector<double> numericOutputs;
    double bias;
    std::map<std::string, WordEntry> dictionary;

    double learningRate;
    int epochsRun;

    bool is_trained;
    double lastConfidence;
    double threshold;
    std::string fallback;

    int exampleCount;
    int responseCount;
    int vocabularySize;

    bool verbose;
    int seed;
    std::string lastErrorValue;
};

#endif
