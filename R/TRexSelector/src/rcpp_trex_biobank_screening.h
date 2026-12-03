// ==============================================================================
// rcpp_trex_biobank_screening.h
// ==============================================================================
#ifndef RCPP_TREX_BIOBANK_SCREENING_H
#define RCPP_TREX_BIOBANK_SCREENING_H
// ==============================================================================

#include <memory>

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>

#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>

// ==============================================================================

using namespace trex::trex_selector_methods::ad::trex_core;
using namespace trex::trex_selector_methods::ad::trex_screening;
using namespace trex::trex_selector_methods::ad::trex_biobank_screening;

// ==============================================================================

/**
 * @brief Rcpp wrapper class for TRexBiobankScreeningSelector leveraging zero-copy references.
 */
class RTRexBiobankScreeningSelector {
private:
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> X_map_;
    std::unique_ptr<Eigen::Map<Eigen::VectorXd>> y_map_1d_;
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> Y_map_2d_;
    std::unique_ptr<TRexBiobankScreeningSelector> selector_;

public:
    // 1D Constructor (single phenotype)
    RTRexBiobankScreeningSelector(
        Eigen::Map<Eigen::MatrixXd> X,
        Eigen::Map<Eigen::VectorXd> y,
        double tFDR,
        const TRexBiobankScreeningControl& bio_ctrl,
        int seed,
        bool verbose
    ) {
        this->X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X);
        this->y_map_1d_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(y);

        this->selector_ = std::make_unique<TRexBiobankScreeningSelector>(
            *(this->X_map_), *(this->y_map_1d_), tFDR, bio_ctrl, seed, verbose
        );
    }

    // 2D Constructor (multiple phenotypes)
    RTRexBiobankScreeningSelector(
        Eigen::Map<Eigen::MatrixXd> X,
        Eigen::Map<Eigen::MatrixXd> Y,
        double tFDR,
        const TRexBiobankScreeningControl& bio_ctrl,
        int seed,
        bool verbose
    ) {
        this->X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X);
        this->Y_map_2d_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(Y);

        this->selector_ = std::make_unique<TRexBiobankScreeningSelector>(
            *(this->X_map_), *(this->Y_map_2d_), tFDR, bio_ctrl, seed, verbose
        );
    }

    TRexBiobankScreeningSelector* get() const { return this->selector_.get(); }
};

// ==============================================================================
#endif /* End of RCPP_TREX_BIOBANK_SCREENING_H */
