#ifndef RCPP_TREX_SPCA_H
#define RCPP_TREX_SPCA_H

#include <memory>

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>

using namespace trex::trex_selector_methods::ad::trex_spca;

/**
 * @brief Rcpp wrapper class for TRexSPCASelector: it owns the map of the design, which the selector
 *        holds by reference, so the selector lives from the construction in R to its finalizer.
 */
class RTRexSPCASelector {
private:
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> X_map_;
    std::unique_ptr<TRexSPCASelector> selector_;

public:
    /** @brief Constructor
     *
     * @param X Design matrix (n x p).
     * @param spca_control Control parameters, the number of components, the target, the seed and the
     *        output included.
     */
    RTRexSPCASelector(
        Eigen::Map<Eigen::MatrixXd> X, // NOLINT (performance-unnecessary-value-param)
        const TRexSPCAControl& spca_control
    ) {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X);
        selector_ = std::make_unique<TRexSPCASelector>(*X_map_, spca_control);
    }

    /** @brief Get the underlying TRexSPCASelector instance. */
    TRexSPCASelector* get() const { return selector_.get(); }
};

#endif // RCPP_TREX_SPCA_H
