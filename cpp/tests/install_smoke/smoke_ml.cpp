// ==================================================================================
// smoke_ml.cpp
// ==================================================================================
/**
 * @file smoke_ml.cpp
 * @brief A consumer of TRexSelector::trex_ml_methods alone: a PCA fit, whose products run through the BLAS of
 *        the build, links with the usage requirements of that one target.
 */
// ==================================================================================

#include <Eigen/Dense>
#include <cstdio>

#include <ml_methods/pca/pca.hpp>

int main() {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(60, 12);
    trex::ml_methods::pca::PCA pca;
    const trex::ml_methods::pca::PCAResult result = pca.fit(X, 3);
    std::printf("install smoke (ML methods alone): first explained variance %.6f\n",
                result.explained_variance(0));
    return result.explained_variance.size() == 3 ? 0 : 1;
}
