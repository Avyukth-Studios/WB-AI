#include "WB.h"

bool Mini_AI::isTrained() { return is_trained; }
int Mini_AI::numExamples() { return exampleCount; }
int Mini_AI::numResponses() { return responseCount; }
int Mini_AI::vocabSize() { return vocabularySize; }
double Mini_AI::aiLastConfidence() { return lastConfidence; }
std::string Mini_AI::lastError() { return lastErrorValue; }
