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
 * @brief The controls of a biobank screening run as the binding carries them: the control of the
 *        biobank screening, the target FDR of the fallback selector, the screening control and
 *        the base control. The library takes one control and the target as an argument.
 */
struct BiobankRunControl : TRexBiobankScreeningControl {
    /** @brief Target FDR level of the fallback T-Rex selector. */
    double target_FDR_trex = 0.1;

    /** @brief Control of the T-Rex+Screening runs, with the base control as `trex_ctrl`. */
    struct ScreeningRunControl : TRexScreeningControl {
        /** @brief The base control. */
        TRexControl trex_ctrl;
    } trex_screen_ctrl;

    /** @brief The control that the library takes: the screening fields and the base part
     *  from trex_screen_ctrl, the two FDR bounds from the control itself. */
    TRexBiobankScreeningControl flat() const {
        TRexBiobankScreeningControl out = *this;
        static_cast<TRexScreeningControl&>(out) = trex_screen_ctrl;
        static_cast<TRexControl&>(out) = trex_screen_ctrl.trex_ctrl;
        return out;
    }
};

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
        const BiobankRunControl& bio_ctrl,
        int seed,
        bool verbose
    ) {
        this->X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X);
        this->y_map_1d_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(y);

        this->selector_ = std::make_unique<TRexBiobankScreeningSelector>(
            *(this->X_map_), *(this->y_map_1d_), bio_ctrl.target_FDR_trex, bio_ctrl.flat(), seed, verbose
        );
    }

    // 2D Constructor (multiple phenotypes)
    RTRexBiobankScreeningSelector(
        Eigen::Map<Eigen::MatrixXd> X,
        Eigen::Map<Eigen::MatrixXd> Y,
        const BiobankRunControl& bio_ctrl,
        int seed,
        bool verbose
    ) {
        this->X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X);
        this->Y_map_2d_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(Y);

        this->selector_ = std::make_unique<TRexBiobankScreeningSelector>(
            *(this->X_map_), *(this->Y_map_2d_), bio_ctrl.target_FDR_trex, bio_ctrl.flat(), seed, verbose
        );
    }

    TRexBiobankScreeningSelector* get() const { return this->selector_.get(); }
};

// ==============================================================================
#endif /* End of RCPP_TREX_BIOBANK_SCREENING_H */
