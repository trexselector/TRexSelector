// ===================================================================================
// refused_control.cpp
// ===================================================================================
/**
 * @file refused_control.cpp
 *
 * @brief Calls that must not compile: a derived control at a selector or at the GVS
 *        rule, in the form with the control and in the released form. CMake builds
 *        this file once per case (TREX_REFUSAL_CASE 1 to 8) outside the default build,
 *        and the test of a case expects the text of its guard. Case 0 holds the calls
 *        that compile and belongs to the default build.
 */
// ===================================================================================

#include <Eigen/Dense>

#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>
#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/tik_lambda2_power_rule.hpp>

namespace tc  = trex::trex_selector_methods::ad::trex_core;
namespace tg  = trex::trex_selector_methods::ad::trex_gvs;
namespace tt  = trex::trex_selector_methods::ad::trex_tikhonov;
namespace ts  = trex::trex_selector_methods::ad::trex_screening;
namespace tb  = trex::trex_selector_methods::ad::trex_biobank_screening;
namespace tsp = trex::trex_selector_methods::ad::trex_spca;

#ifndef TREX_REFUSAL_CASE
    #error "TREX_REFUSAL_CASE is not set"
#endif

int main()
{
    Eigen::MatrixXd X_data = Eigen::MatrixXd::Zero(10, 4);
    Eigen::VectorXd y_data = Eigen::VectorXd::Zero(10);
    Eigen::Map<Eigen::MatrixXd> X(X_data.data(), X_data.rows(), X_data.cols());
    Eigen::Map<Eigen::VectorXd> y(y_data.data(), y_data.size());
    const tg::TRexGVSControl gvs_control;
    const tsp::TRexSPCAControl spca_control;
    const tb::TRexBiobankScreeningControl biobank_control;

#if TREX_REFUSAL_CASE == 0
    // The control of the class and the cast base part compile
    const tc::TRexSelector base(X, y, static_cast<const tc::TRexControl&>(gvs_control));
    const tg::TRexGVSSelector gvs(X, y, static_cast<const tg::TRexGVSControl&>(spca_control));
    const ts::TRexScreeningSelector screening(X, y, static_cast<const ts::TRexScreeningControl&>(biobank_control));
    static_cast<void>(sizeof(tt::gvs_lambda2_power_rule(X, y, static_cast<const tg::TRexGVSControl&>(spca_control))));
#elif TREX_REFUSAL_CASE == 1
    const tc::TRexSelector refused(X, y, gvs_control);
#elif TREX_REFUSAL_CASE == 2
    const tc::TRexSelector refused(X, y, 0.1, gvs_control);
#elif TREX_REFUSAL_CASE == 3
    const tg::TRexGVSSelector refused(X, y, spca_control);
#elif TREX_REFUSAL_CASE == 4
    const tg::TRexGVSSelector refused(X, y, 0.1, spca_control);
#elif TREX_REFUSAL_CASE == 5
    const ts::TRexScreeningSelector refused(X, y, biobank_control);
#elif TREX_REFUSAL_CASE == 6
    const ts::TRexScreeningSelector refused(X, y, biobank_control, 7);
#elif TREX_REFUSAL_CASE == 7
    static_cast<void>(tt::gvs_lambda2_power_rule(X, y, spca_control));
#elif TREX_REFUSAL_CASE == 8
    static_cast<void>(tt::gvs_lambda2_power_rule(X, y, 0.2, spca_control, 3, tt::Lambda2PowerRuleControl()));
#else
    #error "TREX_REFUSAL_CASE names no case"
#endif
    return 0;
}
