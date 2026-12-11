// ========================================================================================
/**
 * @file test_trex_restore.cpp
 *
 * @brief TRexSelector::restore(): give X back before select().
 *
 * @details The selector normalizes X in place at construction and restores
 *          it when select() returns (and in the destructor). restore() hands
 *          X back right away for a selector that will not run; it is
 *          idempotent, a no-op after select(), and a restored selector
 *          refuses to run. The screening selector, which overrides select(),
 *          honours the same rule.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <stdexcept>
#include <string>
#include <vector>

// project includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>
#include <tsolvers/ad/solver_utils/buffer_registry.hpp>
#include <utils/datageneration/utils_datagen.hpp>

// Eigen includes
#include <Eigen/Dense>

// ========================================================================================

namespace trex::test::trex_selector_methods::restore {

namespace datagen = trex::utils::datageneration::datagen;
namespace bufreg = trex::tsolvers::ad::solver_utils::buffer_registry;
using trex::trex_selector_methods::ad::trex_core::TRexSelector;
using trex::trex_selector_methods::ad::trex_core::TRexControl;
using trex::trex_selector_methods::ad::trex_screening::TRexScreeningSelector;
using trex::trex_selector_methods::ad::trex_screening::TRexScreeningControl;
using trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType;

namespace {

struct Data {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    Data() {
        const Eigen::Index n = 50, p = 40;
        std::vector<std::size_t> sup = {2, 9, 17};
        std::vector<double> coefs(sup.size(), 2.0);
        datagen::SyntheticData data(n, p, sup, coefs, /*snr=*/3.0, /*seed=*/4242,
                                    datagen::predictor_policy::Normal(),
                                    datagen::noisegen::noise_policy::Normal());
        X = data.get_X();
        y = data.get_y();
    }
};

TRexControl smallControl() {
    TRexControl ctrl;
    ctrl.K = 5;
    ctrl.max_dummy_multiplier = 2;
    ctrl.solver_type = TSolverType::TLARS;
    return ctrl;
}

} // namespace

// ========================================================================================

/** @brief restore() before select() gives X back and releases the claim;
 *         it is idempotent; select() afterwards throws. */
TEST(TRexRestore, RestoreBeforeSelectGivesXBack) {
    Data d;
    const Eigen::MatrixXd X0 = d.X;
    Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
    Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());

    auto sel_control = smallControl();
    sel_control.tFDR = 0.2;
    sel_control.seed = 3;
    sel_control.verbose = false;
    TRexSelector sel(Xm, ym, sel_control);
    EXPECT_FALSE(d.X.isApprox(X0, 1e-12));           // normalized in place
    EXPECT_TRUE(bufreg::is_claimed(d.X.data()));

    sel.restore();
    EXPECT_TRUE(d.X.isApprox(X0, 1e-12));
    EXPECT_FALSE(bufreg::is_claimed(d.X.data()));

    sel.restore();                                    // idempotent
    EXPECT_TRUE(d.X.isApprox(X0, 1e-12));

    EXPECT_THROW(sel.select(), std::runtime_error);   // a restored selector refuses to run
    EXPECT_TRUE(d.X.isApprox(X0, 1e-12));             // and left X alone

    // The buffer is free for a new selector, which runs normally
    auto fresh_control = smallControl();
    fresh_control.tFDR = 0.2;
    fresh_control.seed = 3;
    fresh_control.verbose = false;
    TRexSelector fresh(Xm, ym, fresh_control);
    EXPECT_NO_THROW(fresh.select());
    EXPECT_TRUE(d.X.isApprox(X0, 1e-12));
}


/** @brief After select() the selector has restored X itself; restore() is
 *         a no-op and does not move the data. */
TEST(TRexRestore, RestoreAfterSelectIsNoOp) {
    Data d;
    const Eigen::MatrixXd X0 = d.X;
    Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
    Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());

    auto sel_control = smallControl();
    sel_control.tFDR = 0.2;
    sel_control.seed = 3;
    sel_control.verbose = false;
    TRexSelector sel(Xm, ym, sel_control);
    sel.select();
    EXPECT_TRUE(d.X.isApprox(X0, 1e-12));
    const Eigen::MatrixXd X_after = d.X;
    sel.restore();
    EXPECT_EQ((d.X - X_after).cwiseAbs().maxCoeff(), 0.0);
}


/** @brief The screening selector overrides select() and honours the rule. */
TEST(TRexRestore, ScreeningSelectorHonoursRestore) {
    Data d;
    const Eigen::MatrixXd X0 = d.X;
    Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
    Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());

    TRexScreeningControl sctrl;
    sctrl.seed = 7;
    TRexScreeningSelector sel(Xm, ym, sctrl);
    sel.restore();
    EXPECT_TRUE(d.X.isApprox(X0, 1e-12));
    EXPECT_THROW(sel.select(), std::runtime_error);
}



/** @brief A selector runs once. select() gives X back when it ends, so a
 *         second call throws instead of running on a design that is no
 *         longer standardized. The results of the run stay readable. */
TEST(TRexRestore, SecondSelectThrows) {
    Data d;
    const Eigen::MatrixXd X0 = d.X;
    Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
    Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());

    auto sel_control = smallControl();
    sel_control.tFDR = 0.2;
    sel_control.seed = 3;
    sel_control.verbose = false;
    TRexSelector sel(Xm, ym, sel_control);
    sel.select();
    const std::vector<std::size_t> first = sel.get_selected_indices();
    const Eigen::MatrixXd X_after = d.X;

    EXPECT_THROW(sel.select(), std::runtime_error);
    EXPECT_THROW(sel.select(), std::runtime_error);            // and every later call
    EXPECT_EQ(sel.get_selected_indices(), first);                // the results stay
    EXPECT_EQ((d.X - X_after).cwiseAbs().maxCoeff(), 0.0);     // X is left alone
    EXPECT_TRUE(d.X.isApprox(X0, 1e-12));

    // A new selector on the same matrix repeats the run.
    auto again_control = smallControl();
    again_control.tFDR = 0.2;
    again_control.seed = 3;
    again_control.verbose = false;
    TRexSelector again(Xm, ym, again_control);
    again.select();
    EXPECT_EQ(again.get_selected_indices(), first);
}


/** @brief The rule holds under ScalingMode::NONE as well, where the selector
 *         writes nothing into X. */
TEST(TRexRestore, SecondSelectThrowsUnderScalingNone) {
    Data d;
    // A design the user standardized: centered columns of unit L2 norm.
    d.X.rowwise() -= d.X.colwise().mean();
    d.X.colwise().normalize();
    Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
    Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());

    TRexControl ctrl = smallControl();
    ctrl.scaling_mode = trex::trex_selector_methods::ad::utils::data_normalizer::ScalingMode::NONE;
    ctrl.tFDR = 0.2;
    ctrl.seed = 3;
    ctrl.verbose = false;
    TRexSelector sel(Xm, ym, ctrl);
    EXPECT_NO_THROW(sel.select());
    EXPECT_THROW(sel.select(), std::runtime_error);
}


/** @brief The screening selector has its own select() and follows the rule. */
TEST(TRexRestore, ScreeningSelectorRunsOnce) {
    Data d;
    const Eigen::MatrixXd X0 = d.X;
    Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
    Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());

    TRexScreeningControl sctrl;
    sctrl.seed = 7;
    TRexScreeningSelector sel(Xm, ym, sctrl);
    EXPECT_NO_THROW(sel.select());
    EXPECT_THROW(sel.select(), std::runtime_error);
    EXPECT_TRUE(d.X.isApprox(X0, 1e-12));
}



/** @brief A select() that ends with an error gives X back at once and
 *         retires the selector. The error arises inside the random
 *         experiments: T-AFS refuses a step of 0, which the selector
 *         admits in [0, 1]. */
TEST(TRexRestore, SelectEndingWithAnErrorGivesXBack) {
    Data d;
    const Eigen::MatrixXd X0 = d.X;
    Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
    Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());

    TRexControl ctrl = smallControl();
    ctrl.solver_type = TSolverType::TAFS;
    ctrl.solver_params.rho_afs = 0.0;
    ctrl.tFDR = 0.2;
    ctrl.seed = 3;
    ctrl.verbose = false;
    TRexSelector sel(Xm, ym, ctrl);
    EXPECT_FALSE(d.X.isApprox(X0, 1e-12));                   // normalized in place

    try {
        sel.select();
        FAIL() << "select() returned although the solver was refused";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("rho must be in the range"), std::string::npos)
            << e.what();
    }
    EXPECT_TRUE(d.X.isApprox(X0, 1e-12));                    // given back
    EXPECT_FALSE(bufreg::is_claimed(d.X.data()));
    EXPECT_THROW(sel.select(), std::runtime_error);          // retired
}

} // namespace trex::test::trex_selector_methods::restore
