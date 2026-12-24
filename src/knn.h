#include <vector>
struct FeatureLabel {
    std::vector<double> features;
    int label;
};
class KNN {
    public:
    KNN(int k, std::vector<FeatureLabel> knn);
    int predict(const FeatureLabel& query);
    FeatureLabel diff(FeatureLabel fl1, FeatureLabel fl2);
    private:
    int k; 
    std::vector<FeatureLabel> knn; 
    

};
