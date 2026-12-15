// ===================================================================================
// test_trex_construction_checks.cpp
// ===================================================================================
/**
 * @file test_trex_construction_checks.cpp
 *
 * @brief The selectors check at construction: a refusal of a derived selector leaves X
 *        untouched, T-Rex+SPCA and the biobank screening refuse what their inner
 *        selectors would refuse inside select(), a solver of another selector is
 *        refused by every selector that cannot run it, the grid of T-Rex+DA has its
 *        bound, the two composite selectors run once, a check of the base names the
 *        selector that was built, and a selector does not check the lambda2 of the
 *        solver parameters that it does not read.
 */
// ===================================================================================

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>
#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include <tsolvers/ad/solver_utils/buffer_registry.hpp>
#include <utils/datageneration/utils_datagen.hpp>
#include <utils/logging/logger.hpp>

namespace trex::test::trex_selector_methods::ad::construction_checks {

namespace tc   = trex::trex_selector_methods::ad::trex_core;
namespace tda  = trex::trex_selector_methods::ad::trex_da;
namespace tg   = trex::trex_selector_methods::ad::trex_gvs;
namespace tt   = trex::trex_selector_methods::ad::trex_tikhonov;
namespace ts   = trex::trex_selector_methods::ad::trex_screening;
namespace tb   = trex::trex_selector_methods::ad::trex_biobank_screening;
namespace tsp  = trex::trex_selector_methods::ad::trex_spca;
namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;
namespace bufreg = trex::tsolvers::ad::solver_utils::buffer_registry;
using trex::utils::datageneration::datagen::SyntheticData;

namespace {

constexpr Eigen::Index kN = 100;
constexpr Eigen::Index kP = 20;
const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

/** @brief Data of the tests: n = 100, p = 20, six active variables at SNR 10. */
struct Data {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    Data() {
        SyntheticData data(kN, kP, {1, 2, 3, 4, 5, 6}, {5.0, -3.0, 2.0, 4.0, -5.0, 3.0}, 10.0, 42);
        X = data.get_X();
        y = data.get_y();
    }
};

/** @brief A copy of the data with its maps, and the design as it was. */
struct Copy {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    Eigen::MatrixXd X0;
    Eigen::Map<Eigen::MatrixXd> X_map;
    Eigen::Map<Eigen::VectorXd> y_map;
    explicit Copy(const Data& d)
        : X(d.X), y(d.y), X0(d.X), X_map(X.data(), X.rows(), X.cols()), y_map(y.data(), y.size()) {}

    /** @brief X holds the bits it had, and no selector holds its buffer. */
    bool untouched() const { return X == X0 && !bufreg::is_claimed(X.data()); }
};

/** @brief The text of the std::invalid_argument that @p build throws, or a text that says what came. */
template <class Build>
std::string refusal(Build&& build)
{
    try {
        build();
    } catch (const std::invalid_argument& e) {
        return e.what();
    } catch (const std::exception& e) {
        return std::string("another class of exception: ") + e.what();
    }
    return "no exception";
}

bool contains(const std::string& text, const std::string& part)
{
    return text.find(part) != std::string::npos;
}

/** @brief Contiguous groups of two over the p = 20 variables. */
std::vector<Eigen::Index> pairs()
{
    std::vector<Eigen::Index> groups(static_cast<std::size_t>(kP));
    for (Eigen::Index j = 0; j < kP; ++j) { groups[static_cast<std::size_t>(j)] = j / 2; }
    return groups;
}

template <class Control>
Control quiet()
{
    Control control;
    control.K = 4;
    control.seed = 7;
    control.verbose = false;
    return control;
}

tg::TRexGVSControl gvsControl()
{
    auto control = quiet<tg::TRexGVSControl>();
    control.lambda2 = 1.0;
    return control;
}

tt::TRexTikhonovControl tikhonovControl()
{
    auto control = quiet<tt::TRexTikhonovControl>();
    control.penalty_structure = tt::TikhonovPenaltyStructure::GROUP_CENTERING;
    control.prior_groups = pairs();
    control.lambda2 = 1.0;
    return control;
}

tsp::TRexSPCAControl spcaControl()
{
    auto control = quiet<tsp::TRexSPCAControl>();
    control.M = 2;
    control.lambda2 = 1.0;
    return control;
}

const char* name(disp::TSolverType solver)
{
    switch (solver) {
        case disp::TSolverType::TIENET:     return "TIENET";
        case disp::TSolverType::TIENET_AUG: return "TIENET_AUG";
        default:                            return "TIKNET";
    }
}

} // namespace


// ===================================================================================
// A solver of another selector
// ===================================================================================

/** @brief TIENET, TIENET_AUG and TIKNET need the data of T-Rex+GVS and T-Rex+Tikhonov. The base
 *  selector, T-Rex+DA, T-Rex+Screening and the biobank screening refuse them at construction with
 *  one text, where the dispatch refused them inside the first random experiment. */
TEST(ConstructionChecks, ASolverOfAnotherSelectorIsRefusedAtConstruction) {
    const Data d;
    const disp::TSolverType foreign[] = {disp::TSolverType::TIENET, disp::TSolverType::TIENET_AUG,
                                         disp::TSolverType::TIKNET};
    for (const auto solver : foreign) {
        const std::string tail = solver == disp::TSolverType::TIKNET
            ? std::string(": solver_type = TIKNET needs a Tikhonov penalty matrix. Use TRexTikhonovSelector.")
            : std::string(": solver_type = ") + name(solver)
                  + " needs a group assignment. Use TRexGVSSelector with gvs_type = IEN.";
        {
            Copy c(d);
            auto control = quiet<tc::TRexControl>();
            control.solver_type = solver;
            EXPECT_EQ(refusal([&] { tc::TRexSelector selector(c.X_map, c.y_map, control); }),
                      "TRexSelector" + tail);
            EXPECT_TRUE(c.untouched());
        }
        {
            Copy c(d);
            auto control = quiet<tda::TRexDAControl>();
            control.solver_type = solver;
            EXPECT_EQ(refusal([&] { tda::TRexDASelector selector(c.X_map, c.y_map, control); }),
                      "TRexDASelector" + tail);
            EXPECT_TRUE(c.untouched());
        }
        {
            Copy c(d);
            auto control = quiet<ts::TRexScreeningControl>();
            control.solver_type = solver;
            EXPECT_EQ(refusal([&] { ts::TRexScreeningSelector selector(c.X_map, c.y_map, control); }),
                      "TRexScreeningSelector" + tail);
            EXPECT_TRUE(c.untouched());
        }
        {
            Copy c(d);
            auto control = quiet<tb::TRexBiobankScreeningControl>();
            control.solver_type = solver;
            EXPECT_EQ(refusal([&] { tb::TRexBiobankScreeningSelector selector(c.X_map, c.y_map, control); }),
                      "TRexBiobankScreeningSelector" + tail);
            EXPECT_TRUE(c.untouched());
        }
    }
}


// ===================================================================================
// The derived selectors
// ===================================================================================

/** @brief An option of a derived selector is refused before X is claimed and standardized. Before, the
 *  base constructor had standardized X in place, and its destructor wrote X back up to rounding. */
TEST(ConstructionChecks, ADerivedSelectorRefusesItsOptionsBeforeXIsTouched) {
    const Data d;
    {
        Copy c(d);
        auto control = quiet<tda::TRexDAControl>();
        control.rho_thresh_da = 2.0;
        EXPECT_TRUE(contains(refusal([&] { tda::TRexDASelector selector(c.X_map, c.y_map, control); }),
                             "rho_thresh_da must be in [0, 1]"));
        EXPECT_TRUE(c.untouched());
    }
    {
        Copy c(d);
        auto control = gvsControl();
        control.corr_max = 2.0;
        EXPECT_TRUE(contains(refusal([&] { tg::TRexGVSSelector selector(c.X_map, c.y_map, control); }),
                             "TRexGVSSelector: corr_max must be in [0, 1]"));
        EXPECT_TRUE(c.untouched());
    }
    {
        Copy c(d);
        auto control = gvsControl();
        control.lloop_strategy = tc::LLoopStrategy::PERMUTATION;
        EXPECT_EQ(refusal([&] { tg::TRexGVSSelector selector(c.X_map, c.y_map, control); }),
                  "TRexGVSSelector: lloop_strategy must be STANDARD, HCONCAT, SKIPL or SEEDED. Row permutations of "
                  "one base dummy matrix cannot carry the covariance of the cluster dummies. Got: PERMUTATION");
        EXPECT_TRUE(c.untouched());
    }
    {
        Copy c(d);
        auto control = quiet<ts::TRexScreeningControl>();
        control.R_boot = 1;
        EXPECT_TRUE(contains(refusal([&] { ts::TRexScreeningSelector selector(c.X_map, c.y_map, control); }),
                             "TRexScreeningSelector: R_boot must be >= 2"));
        EXPECT_TRUE(c.untouched());
    }
    {
        Copy c(d);
        auto control = quiet<ts::TRexScreeningControl>();
        control.lloop_strategy = tc::LLoopStrategy::HCONCAT;
        EXPECT_EQ(refusal([&] { ts::TRexScreeningSelector selector(c.X_map, c.y_map, control); }),
                  "TRexScreeningSelector: lloop_strategy must be STANDARD, SEEDED, PERMUTATION or "
                  "PERMUTATION_SEEDED. Screening runs a single pass at L = p and T = 1, and HCONCAT and SKIPL "
                  "describe the growth of the L-loop. Got: HCONCAT");
        EXPECT_TRUE(c.untouched());
    }
    {
        Copy c(d);
        auto control = tikhonovControl();
        control.cv_dfmax_ratio = kInf;
        EXPECT_TRUE(contains(refusal([&] { tt::TRexTikhonovSelector selector(c.X_map, c.y_map, control); }),
                             "TRexTikhonovSelector: cv_dfmax_ratio must be finite"));
        EXPECT_TRUE(c.untouched());
    }
    {
        Copy c(d);
        auto control = tikhonovControl();
        control.solver_type = disp::TSolverType::TLARS;
        EXPECT_TRUE(contains(refusal([&] { tt::TRexTikhonovSelector selector(c.X_map, c.y_map, control); }),
                             "TRexTikhonovSelector: solver_type must be TIKNET"));
        EXPECT_TRUE(c.untouched());
    }
}


/** @brief The checks of the base come first, as before the checks moved: a control with a wrong base
 *  field and a wrong field of its own stops at the base field. */
TEST(ConstructionChecks, TheBaseCheckComesBeforeTheCheckOfTheDerivedSelector) {
    const Data d;
    Copy c(d);
    auto da = quiet<tda::TRexDAControl>();
    da.K = 1;
    da.rho_thresh_da = 2.0;
    EXPECT_TRUE(contains(refusal([&] { tda::TRexDASelector selector(c.X_map, c.y_map, da); }),
                         "TRexDASelector: K must be >= 2"));

    auto gvs = gvsControl();
    gvs.max_inner_threads = 0;
    gvs.corr_max = 2.0;
    EXPECT_TRUE(contains(refusal([&] { tg::TRexGVSSelector selector(c.X_map, c.y_map, gvs); }),
                         "max_inner_threads must be >= 1. Got: 0"));
    EXPECT_TRUE(c.untouched());
}


/** @brief A selector that was built still resolves its control as before: the grid length of T-Rex+DA,
 *  and on the IEN track the solver and the rule of T-Rex+GVS. */
TEST(ConstructionChecks, ADerivedSelectorStillResolvesItsControl) {
    const Data d;
    {
        Copy c(d);
        auto control = quiet<tda::TRexDAControl>();
        control.da_method = tda::DAMethod::BT;
        tda::TRexDASelector selector(c.X_map, c.y_map, control);
        selector.select();
        EXPECT_EQ(selector.get_result().rho_grid.size(), 20);        // 0 stands for min(20, p)
    }
    {
        Copy c(d);
        auto control = gvsControl();
        control.gvs_type = tg::GVSType::IEN;
        control.lambda2 = -1.0;
        tg::TRexGVSSelector selector(c.X_map, c.y_map, control);
        selector.select();
        EXPECT_TRUE(selector.get_lambda2_cv_diagnostics().ran);     // the rule of the IEN track chose lambda2
    }
}


// ===================================================================================
// The grid of T-Rex+DA
// ===================================================================================

/** @brief hc_grid_length is between 1 and p for the methods that use the grid, and 0 stands for
 *  min(20, p). The full grid of BT and of prior groups has p thresholds, so a longer grid repeats
 *  thresholds. Before, the library had no upper bound. */
TEST(ConstructionChecks, TheGridOfTRexDAHoldsAtMostPThresholds) {
    const Data d;
    const tda::DAMethod with_grid[] = {tda::DAMethod::BT, tda::DAMethod::NN};
    for (const auto method : with_grid) {
        Copy c(d);
        auto control = quiet<tda::TRexDAControl>();
        control.da_method = method;
        control.hc_grid_length = static_cast<std::size_t>(kP) + 1;
        EXPECT_EQ(refusal([&] { tda::TRexDASelector selector(c.X_map, c.y_map, control); }),
                  "TRexDASelector: hc_grid_length must be in [1, p], or 0 for min(20, p). Got: "
                  "hc_grid_length = 21, p = 20");
        EXPECT_TRUE(c.untouched());

        control.hc_grid_length = 1000000;
        EXPECT_EQ(refusal([&] { tda::TRexDASelector selector(c.X_map, c.y_map, control); }),
                  "TRexDASelector: hc_grid_length must be in [1, p], or 0 for min(20, p). Got: "
                  "hc_grid_length = 1000000, p = 20");

        for (const std::size_t length : {std::size_t{0}, std::size_t{1}, static_cast<std::size_t>(kP)}) {
            Copy ok(d);
            control.hc_grid_length = length;
            EXPECT_NO_THROW({ tda::TRexDASelector selector(ok.X_map, ok.y_map, control); });
        }
    }

    // Prior groups set the method, and the bound holds for them as well
    {
        Copy c(d);
        auto control = quiet<tda::TRexDAControl>();
        control.prior_groups = {pairs()};
        control.hc_grid_length = static_cast<std::size_t>(kP) + 1;
        EXPECT_EQ(refusal([&] { tda::TRexDASelector selector(c.X_map, c.y_map, control); }),
                  "TRexDASelector: hc_grid_length must be in [1, p], or 0 for min(20, p). Got: "
                  "hc_grid_length = 21, p = 20");
        control.hc_grid_length = static_cast<std::size_t>(kP);
        EXPECT_NO_THROW({ tda::TRexDASelector selector(c.X_map, c.y_map, control); });
    }

    // AR1 and EQUI do not read the grid, so its length is not checked for them
    for (const auto method : {tda::DAMethod::AR1, tda::DAMethod::EQUI}) {
        Copy c(d);
        auto control = quiet<tda::TRexDAControl>();
        control.da_method = method;
        control.hc_grid_length = 1000000;
        EXPECT_NO_THROW({ tda::TRexDASelector selector(c.X_map, c.y_map, control); });
    }
}


// ===================================================================================
// T-Rex+GVS as T-Rex+Tikhonov
// ===================================================================================

/** @brief T-Rex+GVS refuses a lambda2 that is not finite and checks the sizes of a cross-validation
 *  that will run, at construction, as T-Rex+Tikhonov does. Before, NaN counted as "not supplied",
 *  infinity ran as a fixed value, and a wrong size was refused by the tuner inside select(). */
TEST(ConstructionChecks, GvsChecksLambda2AndTheSizesOfItsCrossValidation) {
    const Data d;
    auto refused = [&](const tg::TRexGVSControl& control) {
        Copy c(d);
        const std::string text = refusal([&] { tg::TRexGVSSelector selector(c.X_map, c.y_map, control); });
        EXPECT_TRUE(c.untouched()) << text;
        return text;
    };
    const std::string finite = "TRexGVSSelector: lambda2 must be finite. A value >= 0 is used as it is, a "
                               "negative value lets lambda2_method choose it. Got: ";

    for (const double bad : {kNaN, kInf, -kInf}) {
        auto control = gvsControl();
        control.lambda2 = bad;
        EXPECT_TRUE(contains(refused(control), finite)) << bad;
    }

    auto cv = gvsControl();
    cv.lambda2 = -1.0;                       // a rule chooses lambda2
    for (const int folds : {1, static_cast<int>(kN) + 1}) {
        auto control = cv;
        control.cv_n_folds = folds;
        EXPECT_EQ(refused(control), "TRexGVSSelector: cv_n_folds must be in [2, n]. Got: cv_n_folds = " +
                                        std::to_string(folds) + ", n = 100");
    }
    {
        auto control = cv;
        control.cv_n_lambda = 0;
        EXPECT_EQ(refused(control),
                  "TRexGVSSelector: cv_n_lambda must be >= 1 for the rule of lambda2_method. Got: 0");
    }
    {
        auto control = cv;                    // the IEN track reads its two grids, not cv_n_lambda
        control.gvs_type = tg::GVSType::IEN;
        control.cv_n_lambda2 = 0;
        EXPECT_EQ(refused(control),
                  "TRexGVSSelector: cv_n_lambda2 and cv_n_lambda1 must be >= 1 for the rules CV_1SE_IEN_CCD and "
                  "CV_MIN_IEN_CCD. Got: cv_n_lambda2 = 0, cv_n_lambda1 = 40");
        control.cv_n_lambda2 = 100;
        control.cv_n_lambda = 0;
        Copy c(d);
        EXPECT_NO_THROW({ tg::TRexGVSSelector selector(c.X_map, c.y_map, control); });
    }
    {
        auto control = gvsControl();          // a fixed lambda2 runs no cross-validation
        control.cv_n_folds = 1;
        control.cv_n_lambda = 0;
        Copy c(d);
        EXPECT_NO_THROW({ tg::TRexGVSSelector selector(c.X_map, c.y_map, control); });
    }
}


// ===================================================================================
// The two composite selectors
// ===================================================================================

/** @brief T-Rex+SPCA refuses at construction what its T-Rex+GVS runs refused inside select(), after X
 *  was centered and the PCA had run: the base part and the GVS part of the control and the design. A
 *  thread count below 1 has the text of the family. */
TEST(ConstructionChecks, SpcaChecksItsControlAndTheDesignAtConstruction) {
    const Data d;
    auto refused = [&](const tsp::TRexSPCAControl& control) {
        Copy c(d);
        const std::string text = refusal([&] { tsp::TRexSPCASelector selector(c.X_map, control); });
        EXPECT_TRUE(c.X == c.X0) << text;
        return text;
    };
    {
        auto control = spcaControl();
        control.K = 1;
        EXPECT_EQ(refused(control), "TRexSPCASelector: K must be >= 2. Got: 1");
    }
    {
        auto control = spcaControl();
        control.max_inner_threads = 0;
        EXPECT_EQ(refused(control), "TRexSPCASelector: max_inner_threads must be >= 1. Got: 0");
        control.max_inner_threads = 1;
        control.max_outer_threads = 0;
        EXPECT_EQ(refused(control), "TRexSPCASelector: max_outer_threads must be >= 1. Got: 0");
    }
    {
        auto control = spcaControl();
        control.opt_thresh = kNaN;
        EXPECT_EQ(refused(control), "TRexSPCASelector: opt_thresh must be in [0, 1]. Got: NaN");
    }
    {
        auto control = spcaControl();
        control.corr_max = kNaN;
        EXPECT_TRUE(contains(refused(control), "TRexSPCASelector: corr_max must be in [0, 1]"));
    }
    {
        auto control = spcaControl();
        control.lambda2 = kNaN;
        EXPECT_TRUE(contains(refused(control), "TRexSPCASelector: lambda2 must be finite"));
    }
    {
        auto control = spcaControl();
        control.lambda2 = -1.0;
        control.cv_n_folds = 1;
        EXPECT_EQ(refused(control), "TRexSPCASelector: cv_n_folds must be in [2, n]. Got: cv_n_folds = 1, n = 100");
    }
    {
        auto control = spcaControl();
        control.prior_groups = {0, 1, 2};
        EXPECT_EQ(refused(control), "TRexSPCASelector: prior_groups must have one entry per predictor. Got: 3 "
                                    "entries and 20 predictors.");
    }

    // The design: a non-finite entry and a constant column, in every scaling mode
    namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
    for (const auto mode : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE, dn::ScalingMode::NONE}) {
        auto control = spcaControl();
        control.scaling_mode = mode;
        {
            Copy c(d);
            c.X(3, 5) = kNaN;
            EXPECT_TRUE(contains(refusal([&] { tsp::TRexSPCASelector selector(c.X_map, control); }),
                                 "TRexSPCASelector: X(3, 5) is not finite"));
        }
        {
            Copy c(d);
            c.X.col(4).setConstant(2.5);
            const Eigen::MatrixXd before = c.X;
            // The selector centers X in every mode, so the text never points to ScalingMode::NONE
            const std::string text = refusal([&] { tsp::TRexSPCASelector selector(c.X_map, control); });
            EXPECT_TRUE(contains(text, "TRexSPCASelector: column 4 (0-based) of X is constant")) << text;
            EXPECT_TRUE(contains(text, "remove it from X (T-Rex+SPCA centers X in every scaling mode).")) << text;
            EXPECT_FALSE(contains(text, "ScalingMode::NONE")) << text;
            EXPECT_TRUE(c.X == before);
        }
    }

    // A control that is in range builds and runs
    Copy c(d);
    tsp::TRexSPCASelector selector(c.X_map, spcaControl());
    EXPECT_TRUE(c.X == c.X0);                       // the constructor reads X and writes nothing
    EXPECT_NO_THROW(selector.select());
}


/** @brief The biobank screening refuses at construction what its T-Rex+Screening runs refused at the
 *  first phenotype and what its fallback run refused for a phenotype outside the bounds: the target,
 *  the base part and the screening part of the control, the responses and the design. The two FDR
 *  bounds, which no code checked, must satisfy 0 <= lower <= upper <= 1. */
TEST(ConstructionChecks, BiobankChecksItsControlAndTheDataAtConstruction) {
    const Data d;
    using Control = tb::TRexBiobankScreeningControl;
    auto refused = [&](const Control& control) {
        Copy c(d);
        const std::string text =
            refusal([&] { tb::TRexBiobankScreeningSelector selector(c.X_map, c.y_map, control); });
        EXPECT_TRUE(c.untouched()) << text;
        return text;
    };
    {
        auto control = quiet<Control>();
        control.tFDR = 1.5;                  // read by the fallback run alone
        EXPECT_EQ(refused(control), "TRexBiobankScreeningSelector: tFDR must be in [0, 1]. Got: 1.5");
        control.tFDR = kNaN;
        EXPECT_EQ(refused(control), "TRexBiobankScreeningSelector: tFDR must be in [0, 1]. Got: NaN");
    }
    {
        const std::string bounds = "TRexBiobankScreeningSelector: the FDR bounds must satisfy 0 <= lower_bound_FDR "
                                   "<= upper_bound_FDR <= 1. Got: ";
        const std::pair<double, double> bad[] = {
            {0.2, 0.1}, {-0.1, 0.1}, {0.1, 1.5}, {kNaN, 0.1}, {0.1, kNaN}, {0.99, 0.0}};
        for (const auto& [lower, upper] : bad) {
            auto control = quiet<Control>();
            control.lower_bound_FDR = lower;
            control.upper_bound_FDR = upper;
            EXPECT_TRUE(contains(refused(control), bounds)) << lower << ", " << upper;
        }
        const std::pair<double, double> good[] = {{0.0, 1.0}, {0.1, 0.1}, {0.0, 0.0}, {1.0, 1.0}};
        for (const auto& [lower, upper] : good) {
            auto control = quiet<Control>();
            control.lower_bound_FDR = lower;
            control.upper_bound_FDR = upper;
            Copy c(d);
            EXPECT_NO_THROW({ tb::TRexBiobankScreeningSelector selector(c.X_map, c.y_map, control); })
                << lower << ", " << upper;
        }
    }
    {
        auto control = quiet<Control>();
        control.K = 1;
        EXPECT_EQ(refused(control), "TRexBiobankScreeningSelector: K must be >= 2. Got: 1");
    }
    {
        auto control = quiet<Control>();
        control.max_inner_threads = 0;
        EXPECT_EQ(refused(control), "TRexBiobankScreeningSelector: max_inner_threads must be >= 1. Got: 0");
    }
    {
        auto control = quiet<Control>();
        control.max_dummy_multiplier = 0;    // pinned to 1 for the screening runs, read by the fallback
        EXPECT_EQ(refused(control), "TRexBiobankScreeningSelector: max_dummy_multiplier must be >= 1. Got: 0");
    }
    {
        auto control = quiet<Control>();
        control.R_boot = 1;
        EXPECT_EQ(refused(control), "TRexBiobankScreeningSelector: R_boot must be >= 2. Got: 1");
    }
    {
        auto control = quiet<Control>();
        control.rho_thresh_da = kNaN;
        EXPECT_TRUE(contains(refused(control), "TRexBiobankScreeningSelector: rho_thresh_da must be in [0, 1]"));
    }

    // The responses
    const auto control = quiet<Control>();
    {
        Copy c(d);
        Eigen::VectorXd y_short = c.y.head(kN - 1);
        Eigen::Map<Eigen::VectorXd> y_map(y_short.data(), y_short.size());
        EXPECT_EQ(refusal([&] { tb::TRexBiobankScreeningSelector selector(c.X_map, y_map, control); }),
                  "TRexBiobankScreeningSelector: y must have one entry per row of X. Got: 99 entries and 100 rows.");
        EXPECT_TRUE(c.untouched());
    }
    {
        Copy c(d);
        c.y(2) = kNaN;
        EXPECT_EQ(refusal([&] { tb::TRexBiobankScreeningSelector selector(c.X_map, c.y_map, control); }),
                  "TRexBiobankScreeningSelector: y(2) is not finite (NaN or Inf; 0-based index).");
    }
    {
        Copy c(d);
        Eigen::MatrixXd Y = Eigen::MatrixXd::Ones(kN - 1, 2);
        Eigen::Map<Eigen::MatrixXd> Y_map(Y.data(), Y.rows(), Y.cols());
        EXPECT_EQ(refusal([&] { tb::TRexBiobankScreeningSelector selector(c.X_map, Y_map, control); }),
                  "TRexBiobankScreeningSelector: Y must have the rows of X. Got: 99 rows of Y and 100 rows of X.");
    }
    {
        Copy c(d);
        Eigen::MatrixXd Y(kN, 2);
        Y.col(0) = c.y;
        Y.col(1) = c.y;
        Y(7, 1) = kInf;
        Eigen::Map<Eigen::MatrixXd> Y_map(Y.data(), Y.rows(), Y.cols());
        EXPECT_EQ(refusal([&] { tb::TRexBiobankScreeningSelector selector(c.X_map, Y_map, control); }),
                  "TRexBiobankScreeningSelector: Y(7, 1) is not finite (NaN or Inf; 0-based indices).");
    }

    // The design
    {
        Copy c(d);
        c.X(3, 5) = kInf;
        EXPECT_TRUE(contains(refusal([&] { tb::TRexBiobankScreeningSelector selector(c.X_map, c.y_map, control); }),
                             "TRexBiobankScreeningSelector: X(3, 5) is not finite"));
    }
    {
        Copy c(d);
        c.X.col(4).setConstant(2.5);
        const Eigen::MatrixXd before = c.X;
        EXPECT_TRUE(contains(refusal([&] { tb::TRexBiobankScreeningSelector selector(c.X_map, c.y_map, control); }),
                             "TRexBiobankScreeningSelector: column 4 (0-based) of X is constant"));
        EXPECT_TRUE(c.X == before);
    }
}


// ===================================================================================
// One run
// ===================================================================================

/** @brief T-Rex+SPCA runs once, as the five selectors of the T-Rex family. Before, a second select() ran
 *  again, with another result under a negative seed. The result of the run stays. */
TEST(ConstructionChecks, SpcaRunsOnce) {
    const Data d;
    Copy c(d);
    tsp::TRexSPCASelector selector(c.X_map, spcaControl());
    const Eigen::MatrixXd V = selector.select().V;
    try {
        selector.select();
        FAIL() << "the second select() returned";
    } catch (const std::logic_error& e) {
        EXPECT_STREQ(e.what(),
                     "TRexSPCASelector: this selector has run already and can no longer run. Construct a new one.");
    }
    EXPECT_TRUE(selector.get_result().V == V);
    EXPECT_TRUE(c.X.isApprox(c.X0, 1e-12));
}


/** @brief The biobank screening runs once, through each of its three entries. A call of the entry of
 *  the other form is refused as before and does not count as the run. */
TEST(ConstructionChecks, TheBiobankScreeningRunsOnce) {
    const Data d;
    const std::string once = "TRexBiobankScreeningSelector: this selector has run already and can no longer run. "
                             "Construct a new one.";
    auto text_of = [](auto&& run) -> std::string {
        try {
            run();
        } catch (const std::logic_error& e) {
            return e.what();
        } catch (const std::exception& e) {
            return std::string("another class of exception: ") + e.what();
        }
        return "no exception";
    };
    const auto control = quiet<tb::TRexBiobankScreeningControl>();
    {
        Copy c(d);
        tb::TRexBiobankScreeningSelector selector(c.X_map, c.y_map, control);
        EXPECT_THROW(selector.screen_phenotypes(), std::logic_error);     // the entry of the other form
        EXPECT_NO_THROW(selector.screen_phenotype());
        EXPECT_EQ(text_of([&] { selector.screen_phenotype(); }), once);
        EXPECT_EQ(text_of([&] { selector.select(); }), once);
    }
    {
        Copy c(d);
        Eigen::MatrixXd Y(kN, 2);
        Y.col(0) = c.y;
        Y.col(1) = -c.y;
        Eigen::Map<Eigen::MatrixXd> Y_map(Y.data(), Y.rows(), Y.cols());
        tb::TRexBiobankScreeningSelector selector(c.X_map, Y_map, control);
        EXPECT_THROW(selector.screen_phenotype(), std::logic_error);      // the entry of the other form
        EXPECT_EQ(selector.select().size(), 2u);
        EXPECT_EQ(text_of([&] { selector.select(); }), once);
        EXPECT_EQ(text_of([&] { selector.screen_phenotypes(); }), once);
    }
}

// ===================================================================================
// The name in front of a base check
// ===================================================================================

/** @brief A check of the base names the selector that was built: the base control, a thread option, the
 *  sizes, the response, the design and the claim on X read alike under the names of the five selectors
 *  that share the base constructor. A warning of the control and the warning of the design carry the name as well. */
TEST(ConstructionChecks, ABaseCheckNamesTheSelectorThatWasBuilt) {
    const Data d;
    // The checks of one selector: build(copy, y, control) constructs it
    const auto check = [&](const std::string& who, const auto& control, const auto& build) {
        SCOPED_TRACE(who);
        const auto refused = [&](const auto& changed) {
            Copy c(d);
            const std::string text = refusal([&] { build(c, c.y_map, changed); });
            EXPECT_TRUE(c.untouched()) << text;
            return text;
        };
        {
            auto changed = control;
            changed.K = 1;
            EXPECT_EQ(refused(changed), who + ": K must be >= 2. Got: 1");
        }
        {
            auto changed = control;
            changed.K = std::size_t{2147483648};   // 2^31: the cap of the outer threads cast it to int before
            EXPECT_EQ(refused(changed), who + ": K must be <= 2147483647. Got: 2147483648");
        }
        {
            auto changed = control;
            changed.max_outer_threads = 0;
            EXPECT_EQ(refused(changed), who + ": max_outer_threads must be >= 1. Got: 0");
        }
        {
            auto changed = control;
            changed.solver_params.rho_afs = 2.0;   // a field that no selector of the five resolves itself
            EXPECT_EQ(refused(changed), who + ": rho_afs must be in [0, 1]. Got: 2");
        }
        {
            auto changed = control;
            changed.solver_params.tol = 0.0;
            EXPECT_EQ(refused(changed), who + ": tol must be positive and finite. Got: 0");
        }
        {
            Copy c(d);
            Eigen::VectorXd y_short = c.y.head(kN - 1);
            Eigen::Map<Eigen::VectorXd> y_map(y_short.data(), y_short.size());
            EXPECT_EQ(refusal([&] { build(c, y_map, control); }),
                      who + ": y must have one entry per row of X. Got: 99 entries and 100 rows.");
            EXPECT_TRUE(c.untouched());
        }
        {
            Copy c(d);
            c.y(2) = kNaN;
            EXPECT_EQ(refusal([&] { build(c, c.y_map, control); }),
                      who + ": y(2) is not finite (NaN or Inf; 0-based index).");
            EXPECT_TRUE(c.untouched());
        }
        {
            Copy c(d);
            c.X(3, 5) = kInf;
            const std::string text = refusal([&] { build(c, c.y_map, control); });
            EXPECT_EQ(text.rfind(who + ": X(3, 5) is not finite (NaN or Inf; 0-based indices).", 0), 0u) << text;
            EXPECT_FALSE(bufreg::is_claimed(c.X.data()));
        }
        {
            Copy c(d);
            c.X.col(4).setConstant(2.5);
            const std::string text = refusal([&] { build(c, c.y_map, control); });
            EXPECT_EQ(text.rfind(who + ": column 4 (0-based) of X is constant", 0), 0u) << text;
            EXPECT_FALSE(bufreg::is_claimed(c.X.data()));
        }
        {
            // The claim on X, with the buffer held as a live selector or solver holds it
            Copy c(d);
            bufreg::claim_or_throw(c.X.data(), "held by the test");
            std::string text = "no exception";
            try {
                build(c, c.y_map, control);
            } catch (const std::logic_error& e) {
                text = e.what();
            }
            bufreg::release(c.X.data());
            EXPECT_EQ(text.rfind(who + ": the input matrix X is already held by another live T-Rex selector or "
                                       "T-solver", 0), 0u) << text;
            EXPECT_TRUE(c.X == c.X0);
        }
    };
    check("TRexSelector", quiet<tc::TRexControl>(), [](Copy& c, auto& y, const tc::TRexControl& control) {
        tc::TRexSelector selector(c.X_map, y, control);
    });
    check("TRexDASelector", quiet<tda::TRexDAControl>(), [](Copy& c, auto& y, const tda::TRexDAControl& control) {
        tda::TRexDASelector selector(c.X_map, y, control);
    });
    check("TRexGVSSelector", gvsControl(), [](Copy& c, auto& y, const tg::TRexGVSControl& control) {
        tg::TRexGVSSelector selector(c.X_map, y, control);
    });
    check("TRexScreeningSelector", quiet<ts::TRexScreeningControl>(),
          [](Copy& c, auto& y, const ts::TRexScreeningControl& control) {
              ts::TRexScreeningSelector selector(c.X_map, y, control);
          });
    check("TRexTikhonovSelector", tikhonovControl(), [](Copy& c, auto& y, const tt::TRexTikhonovControl& control) {
        tt::TRexTikhonovSelector selector(c.X_map, y, control);
    });

    // The warnings: the number of them that start with the name of the selector and the piece
    const auto warned = [&](const std::string& head, const auto& build) {
        Copy c(d);
        trex::utils::logging::ScopedWarningCollector collector;
        build(c);
        const std::vector<std::string> texts = collector.take();
        return std::count_if(texts.begin(), texts.end(), [&](const std::string& text) {
            return text.rfind(head, 0) == 0;
        });
    };
    // A warning of the control: the stagnation stop switched off for a greedy solver
    const std::string greedy = ": tloop_stagnation_stop is disabled for a greedy solver.";
    EXPECT_EQ(warned("TRexSelector" + greedy, [](Copy& c) {
        auto control = quiet<tc::TRexControl>();
        control.solver_type = disp::TSolverType::TOMP;
        control.tloop_stagnation_stop = false;
        tc::TRexSelector selector(c.X_map, c.y_map, control);
    }), 1);
    EXPECT_EQ(warned("TRexDASelector" + greedy, [](Copy& c) {
        auto control = quiet<tda::TRexDAControl>();
        control.solver_type = disp::TSolverType::TOMP;
        control.tloop_stagnation_stop = false;
        tda::TRexDASelector selector(c.X_map, c.y_map, control);
    }), 1);
    // A warning of the design: under NONE the raw columns are far off the unit L2 norm of the dummies
    const std::string off_scale = ": under ScalingMode::NONE, 20 of 20 design columns have an L2 norm outside [";
    namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
    EXPECT_EQ(warned("TRexSelector" + off_scale, [](Copy& c) {
        auto control = quiet<tc::TRexControl>();
        control.scaling_mode = dn::ScalingMode::NONE;
        tc::TRexSelector selector(c.X_map, c.y_map, control);
    }), 1);
    EXPECT_EQ(warned("TRexGVSSelector" + off_scale, [](Copy& c) {
        auto control = gvsControl();
        control.scaling_mode = dn::ScalingMode::NONE;
        tg::TRexGVSSelector selector(c.X_map, c.y_map, control);
    }), 1);
}

// ===================================================================================
// A field that a selector does not read
// ===================================================================================

/** @brief T-Rex+GVS, T-Rex+SPCA and T-Rex+Tikhonov read the lambda2 of their own control, so they do not
 *  check the one of the solver parameters: a negative value or a NaN there builds and changes no result.
 *  The four selectors whose elastic-net solvers read the field refuse it under their name. */
TEST(ConstructionChecks, TheLambda2OfTheSolverParametersIsCheckedWhereItIsRead) {
    const Data d;
    // The same run under two controls: the selection, the stop and the relative occurrences
    const auto same_run = [](const tc::TRexResult& a, const tc::TRexResult& b) {
        return a.selected_indices == b.selected_indices && a.T_stop == b.T_stop &&
               a.Phi_prime.size() == b.Phi_prime.size() && (a.Phi_prime.array() == b.Phi_prime.array()).all();
    };
    for (const double unread : {-1.0, kNaN}) {
        SCOPED_TRACE(::testing::Message() << "solver_params.lambda2 = " << unread);
        {
            const auto control = gvsControl();
            auto changed = control;
            changed.solver_params.lambda2 = unread;
            Copy a(d), b(d);
            tg::TRexGVSSelector plain(a.X_map, a.y_map, control);
            tg::TRexGVSSelector other(b.X_map, b.y_map, changed);
            EXPECT_TRUE(same_run(other.select(), plain.select()));
        }
        {
            const auto control = tikhonovControl();
            auto changed = control;
            changed.solver_params.lambda2 = unread;
            Copy a(d), b(d);
            tt::TRexTikhonovSelector plain(a.X_map, a.y_map, control);
            tt::TRexTikhonovSelector other(b.X_map, b.y_map, changed);
            EXPECT_TRUE(same_run(other.select(), plain.select()));
        }
        {
            const auto control = spcaControl();
            auto changed = control;
            changed.solver_params.lambda2 = unread;
            Copy a(d), b(d);
            tsp::TRexSPCASelector plain(a.X_map, control);
            tsp::TRexSPCASelector other(b.X_map, changed);
            const Eigen::MatrixXd V = plain.select().V;
            EXPECT_TRUE(other.select().V == V);
        }
    }

    // The selectors whose solvers read the field
    const std::string refused = ": lambda2 must be >= 0. Got: -1";
    {
        Copy c(d);
        auto control = quiet<tc::TRexControl>();
        control.solver_params.lambda2 = -1.0;
        EXPECT_EQ(refusal([&] { tc::TRexSelector selector(c.X_map, c.y_map, control); }), "TRexSelector" + refused);
        EXPECT_TRUE(c.untouched());
    }
    {
        Copy c(d);
        auto control = quiet<tda::TRexDAControl>();
        control.solver_params.lambda2 = -1.0;
        EXPECT_EQ(refusal([&] { tda::TRexDASelector selector(c.X_map, c.y_map, control); }),
                  "TRexDASelector" + refused);
    }
    {
        Copy c(d);
        auto control = quiet<ts::TRexScreeningControl>();
        control.solver_params.lambda2 = -1.0;
        EXPECT_EQ(refusal([&] { ts::TRexScreeningSelector selector(c.X_map, c.y_map, control); }),
                  "TRexScreeningSelector" + refused);
    }
    {
        Copy c(d);
        auto control = quiet<tb::TRexBiobankScreeningControl>();
        control.solver_params.lambda2 = -1.0;
        EXPECT_EQ(refusal([&] { tb::TRexBiobankScreeningSelector selector(c.X_map, c.y_map, control); }),
                  "TRexBiobankScreeningSelector" + refused);
    }
}

} // namespace trex::test::trex_selector_methods::ad::construction_checks
