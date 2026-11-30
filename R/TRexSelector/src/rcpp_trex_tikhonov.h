// ==============================================================================
#ifndef RCPP_TREX_TIKHONOV_H
#define RCPP_TREX_TIKHONOV_H
// ==============================================================================

// std includes
#include <memory>
#include <optional>

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>

// TRex includes
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include "rcpp_trex_selector.h"

// ==============================================================================

using namespace trex::trex_selector_methods::ad::trex_tikhonov;
using namespace trex::trex_selector_methods::ad::trex_core;

// ==============================================================================

/**
 * @brief The two controls of a run as the binding carries them: the Tikhonov
 *        control, and the base control as `trex_ctrl`. The library takes one
 *        control, see with_base_control().
 */
struct TikhonovRunControl : TRexTikhonovControl {
    /** @brief The base control, by default the base part of a fresh Tikhonov control (TIKNET). */
    tc::TRexControl trex_ctrl = TRexTikhonovControl();
};

/**
 * @brief The control of a run. Without a base control the default of the
 *        selector applies, whose solver is TIKNET. A base control that is
 *        passed replaces it as it is, and the C++ constructor refuses a
 *        solver other than TIKNET.
 */
inline TikhonovRunControl merge_tikhonov_control(
    const TRexTikhonovControl& tik_control,
    const std::optional<tc::TRexControl>& trex_control) {
    TikhonovRunControl tik_ctrl;
    static_cast<TRexTikhonovControl&>(tik_ctrl) = tik_control;
    if (trex_control) {
        tik_ctrl.trex_ctrl = *trex_control;
    }
    return tik_ctrl;
}


/**
 * @brief Rcpp wrapper class for TRexTikhonovSelector (general-Tikhonov T-Rex).
 *
 * Holds the maps of the design and the response and the selector that works
 * on them. The control is the one of the run, see merge_tikhonov_control().
 */
class RTRexTikhonovSelector : public RTRexSelector {
public:
    RTRexTikhonovSelector(
        Eigen::Map<Eigen::MatrixXd> X,
        Eigen::Map<Eigen::VectorXd> y,
        double tFDR,
        const TikhonovRunControl& tik_ctrl,
        int seed,
        bool verbose
    ) {
        this->X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X);
        this->y_map_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(y);
        this->selector_ = std::make_unique<TRexTikhonovSelector>(
            *(this->X_map_), *(this->y_map_), tFDR,
            with_base_control<TRexTikhonovControl>(tik_ctrl, tik_ctrl.trex_ctrl), seed, verbose
        );
    }

    TRexTikhonovSelector* get() const {
        return static_cast<TRexTikhonovSelector*>(this->selector_.get());
    }
};

#endif // RCPP_TREX_TIKHONOV_H
