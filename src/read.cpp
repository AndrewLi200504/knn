#include <fstream>
#include <string>
#include <iostream>
#include <ios>
#include <sstream>
#include <algorithm>
#include <random>
#include <stdexcept>
#include "knn.h"

std::vector<std::vector<std::string>> read_dataset() {
    std::ifstream fin("KNNAlgorithmDataset.csv");
    if (!fin) throw std::runtime_error("cannot open KNNAlgorithmDataset.csv"); 

    std::vector<std::vector<std::string>> rows;
    std::string line, word;

    std::getline(fin, line);  

    while (std::getline(fin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        std::vector<std::string> row;
        std::stringstream s(line);
        while (std::getline(s, word, ',')) row.push_back(word);
        rows.push_back(std::move(row));
    }
    return rows;
}
struct ShuffleResult {
    std::vector<std::vector<std::string>> train;
    std::vector<std::vector<std::string>> test;
};
ShuffleResult shuffle(std::vector<std::vector<std::string>> data) {
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(data.begin(), data.end(), g);
    size_t train_size = static_cast<size_t>(data.size() * 0.8);
    return {
        std::vector<std::vector<std::string>>(data.begin(), data.begin() + train_size),
        std::vector<std::vector<std::string>>(data.begin() + train_size, data.end())
    };
}

std::vector<FeatureLabel> preprocess(std::vector<std::vector<std::string>> data) {
    std::vector<FeatureLabel> featurelabels;
    for (const std::vector<std::string>& row : data) {
        
        int i = 0;
        int label = 0;
        std::vector<double> features;
        for (const std::string& word: row) {
            if (word.empty()) continue;
            if (i == 1) {
                if (word[0] == 'M') {
                    label = 1;
                }
            } else if (i > 1) {
                features.push_back(stod(word));
            }
            i++;
        }
        featurelabels.push_back({features, label});
        
    }
    return featurelabels;
}
double evaluate_acc(KNN knn, const std::vector<FeatureLabel>& featurelabels_test) {
    int correct = 0;
    for (const FeatureLabel& fl_test : featurelabels_test) {
        int pred_label = knn.predict(fl_test);
        if (pred_label == fl_test.label) correct++;
    }
    return static_cast<double>(correct) / featurelabels_test.size();
}
int main() {
    std::vector<std::vector<std::string>> data = read_dataset();
    ShuffleResult res = shuffle(data);
    std::vector<FeatureLabel> featurelabels_train = preprocess(res.train);
    KNN knn = KNN(3, featurelabels_train);
    std::vector<FeatureLabel> featurelabels_test = preprocess(res.test);
    std::cout << evaluate_acc(knn, featurelabels_test) << std::endl;
}