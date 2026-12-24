#include "knn.h"
#include <vector>
#include <algorithm>
#include <cmath>
KNN::KNN(int neighbors, std::vector<FeatureLabel> featurelabels) {
    k = neighbors;
    knn = featurelabels;
}
FeatureLabel diff(FeatureLabel fl1, FeatureLabel fl2) {
    std::vector<double> features;
    for (int i = 0; i < fl1.features.size(); i++) {
        features.push_back(fl1.features[i] - fl2.features[i]);
    }
    return {features, fl1.label};
}
static double squared_distance(const FeatureLabel& a, const FeatureLabel& b) {
    double total = 0.0;
    for (std::size_t i = 0; i < a.features.size(); i++) {
        double d = a.features[i] - b.features[i];
        total += d * d;
    }
    return total;
}
int KNN::predict(const FeatureLabel& query) {
    std::partial_sort(knn.begin(), knn.begin() + k, knn.end(),
        [&query](const FeatureLabel& a, const FeatureLabel& b) {
            return squared_distance(a, query) < squared_distance(b, query);
        });
    int malignants = 0;
    int benigns = 0;
    for (int i = 0; i < k; i++) {
        if (knn[i].label == 0) {
            benigns++;
        } else {
            malignants++;
        }
    }
    if (benigns > malignants) {
        return 0;
    } else {
        return 1;
    }
}