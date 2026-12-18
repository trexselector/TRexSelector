// ===================================================================================
// test_trex_selector_shape.cpp
// ===================================================================================
/**
 * @file test_trex_selector_shape.cpp
 *
 * @brief The shape of the selectors: data and one control, the target, the seed and
 *        the output as fields of the control. The defaults per class, the released
 *        forms that stay one release, the output of the power rules, and the target
 *        that T-Rex+Screening does not use.
 */
// ===================================================================================

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <regex>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>
#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/tik_lambda2_power_rule.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include <utils/datageneration/utils_datagen.hpp>

namespace trex::test::trex_selector_methods::ad::selector_shape {

namespace tc  = trex::trex_selector_methods::ad::trex_core;
namespace tda = trex::trex_selector_methods::ad::trex_da;
namespace tg  = trex::trex_selector_methods::ad::trex_gvs;
namespace tt  = trex::trex_selector_methods::ad::trex_tikhonov;
namespace ts  = trex::trex_selector_methods::ad::trex_screening;
namespace tb  = trex::trex_selector_methods::ad::trex_biobank_screening;
namespace tsp = trex::trex_selector_methods::ad::trex_spca;
using trex::utils::datageneration::datagen::SyntheticData;

namespace {

/** @brief Data of the tests: n = 100, p = 20, six active variables at SNR 10. */
struct Data {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    Data() {
        SyntheticData data(100, 20, {1, 2, 3, 4, 5, 6}, {5.0, -3.0, 2.0, 4.0, -5.0, 3.0}, 10.0, 42);
        X = data.get_X();
        y = data.get_y();
    }
};

/** @brief A run on its own copy of the data, so two runs never share a buffer. */
struct Copy {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    Eigen::Map<Eigen::MatrixXd> X_map;
    Eigen::Map<Eigen::VectorXd> y_map;
    explicit Copy(const Data& d)
        : X(d.X), y(d.y), X_map(X.data(), X.rows(), X.cols()), y_map(y.data(), y.size()) {}
};

/** @brief Contiguous groups of two over p = 20 variables. */
std::vector<Eigen::Index> pairs()
{
    std::vector<Eigen::Index> groups(20);
    for (Eigen::Index j = 0; j < 20; ++j) { groups[static_cast<std::size_t>(j)] = j / 2; }
    return groups;
}

/** @brief Equal size and equal entries, without reading past a matrix of another size. */
bool same(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols() && a == b;
}

/** @brief A small number of random experiments for every control of the tests. */
void small(tc::TRexControl& control)
{
    control.K = 10;
}

tg::TRexGVSControl gvsControl()
{
    tg::TRexGVSControl control;
    small(control);
    control.lambda2 = 1.0;
    return control;
}

tt::TRexTikhonovControl tikhonovControl()
{
    tt::TRexTikhonovControl control;
    small(control);
    control.penalty_structure = tt::TikhonovPenaltyStructure::GROUP_CENTERING;
    control.prior_groups = pairs();
    control.lambda2 = 1.0;
    return control;
}

/** @brief The lines that a run writes to std::cout. */
template <class Run>
std::vector<std::string> linesOf(Run&& run)
{
    testing::internal::CaptureStdout();
    try {
        run();
    } catch (...) {
        testing::internal::GetCapturedStdout();
        throw;
    }
    std::istringstream in(testing::internal::GetCapturedStdout());
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) lines.push_back(line);
    return lines;
}

/** @brief True when every byte of the line is ASCII, so a console of any encoding shows it. */
bool isAscii(const std::string& line)
{
    return std::all_of(line.begin(), line.end(), [](unsigned char c) { return c < 128; });
}

} // namespace


// ========================================================================================
// The defaults per class
// ========================================================================================

/** @brief tFDR 0.1 and seed -1 in every control. verbose is true but for the biobank
 *  screening and T-Rex+SPCA, and T-Rex+SPCA runs two components by default. */
TEST(SelectorShape, DefaultsPerClass) {
    const auto check = [](const tc::TRexControl& control, bool verbose, const char* name) {
        EXPECT_EQ(control.tFDR, 0.1) << name;
        EXPECT_EQ(control.seed, -1) << name;
        EXPECT_EQ(control.verbose, verbose) << name;
    };
    check(tc::TRexControl{}, true, "TRexControl");
    check(tda::TRexDAControl{}, true, "TRexDAControl");
    check(tg::TRexGVSControl{}, true, "TRexGVSControl");
    check(tt::TRexTikhonovControl{}, true, "TRexTikhonovControl");
    check(ts::TRexScreeningControl{}, true, "TRexScreeningControl");
    check(tb::TRexBiobankScreeningControl{}, false, "TRexBiobankScreeningControl");
    check(tsp::TRexSPCAControl{}, false, "TRexSPCAControl");
    EXPECT_EQ(tsp::TRexSPCAControl{}.M, 2);
}

/** @brief The selector reads the target from its control. */
TEST(SelectorShape, TheSelectorReadsTheTargetFromItsControl) {
    const Data d;
    Copy c(d);
    tc::TRexControl control;
    small(control);
    control.tFDR = 0.25;
    control.verbose = false;
    tc::TRexSelector selector(c.X_map, c.y_map, control);
    EXPECT_EQ(selector.get_tFDR(), 0.25);
}


/** @brief {} names the form with the control: the default target, and no warning of the released form. */
TEST(SelectorShape, BracesNameTheFormWithTheControl) {
    const Data d;
    {
        Copy c(d);
        tc::TRexSelector selector(c.X_map, c.y_map, {});
        EXPECT_EQ(selector.get_tFDR(), 0.1) << "TRexSelector";
    }
    {
        Copy c(d);
        tda::TRexDASelector selector(c.X_map, c.y_map, {});
        EXPECT_EQ(selector.get_tFDR(), 0.1) << "TRexDASelector";
    }
    {
        Copy c(d);
        tg::TRexGVSSelector selector(c.X_map, c.y_map, {});
        EXPECT_EQ(selector.get_tFDR(), 0.1) << "TRexGVSSelector";
    }
}

// A derived control belongs to its own selector. The base selector, the GVS selector, the screening and the
// GVS rule refuse it when the program compiles, also in their released forms. The trait below decides, the
// cases of compile_refusals/refused_control.cpp pin each guard with its text, and a selector that derives
// passes the base part with a cast.
static_assert(tc::is_derived_control_v<tg::TRexGVSControl, tc::TRexControl>);
static_assert(tc::is_derived_control_v<tda::TRexDAControl, tc::TRexControl>);
static_assert(tc::is_derived_control_v<tsp::TRexSPCAControl, tg::TRexGVSControl>);
static_assert(tc::is_derived_control_v<const tb::TRexBiobankScreeningControl&, ts::TRexScreeningControl>);
static_assert(!tc::is_derived_control_v<tc::TRexControl, tc::TRexControl>);
static_assert(!tc::is_derived_control_v<const tg::TRexGVSControl&, tg::TRexGVSControl>);

/** @brief The base part of a derived control, passed with a cast, runs the base selector with its fields. */
TEST(SelectorShape, TheBasePartOfADerivedControlRunsTheBaseSelector) {
    const Data d;
    Copy c(d);
    auto gvs_control = gvsControl();
    gvs_control.tFDR = 0.3;
    gvs_control.verbose = false;
    tc::TRexSelector selector(c.X_map, c.y_map, static_cast<const tc::TRexControl&>(gvs_control));
    EXPECT_EQ(selector.get_tFDR(), 0.3);
}

// ========================================================================================
// A NaN and the tolerance
// ========================================================================================

/** @brief A NaN is refused where a range is checked, and the tolerance is positive and finite. The base
 *  selector refuses before it touches the design. */
TEST(SelectorShape, ANaNAndAToleranceOutsideItsRangeAreRefused) {
    const Data d;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto refused = [&](const tc::TRexControl& control, const char* name) {
        Copy c(d);
        EXPECT_THROW(tc::TRexSelector(c.X_map, c.y_map, control), std::invalid_argument) << name;
        EXPECT_TRUE(same(c.X, d.X)) << name;
    };
    tc::TRexControl base;
    small(base);
    base.verbose = false;
    {
        auto control = base;
        control.opt_thresh = nan;
        refused(control, "opt_thresh = NaN");
    }
    {
        auto control = base;
        control.solver_params.lambda2 = nan;
        refused(control, "lambda2 = NaN");
    }
    {
        auto control = base;
        control.solver_params.rho_afs = nan;
        refused(control, "rho_afs = NaN");
    }
    for (const double tol : {0.0, -1e-6, nan, std::numeric_limits<double>::infinity()}) {
        auto control = base;
        control.solver_params.tol = tol;
        refused(control, "tol");
    }
    {
        Copy c(d);
        auto control = base;
        control.solver_params.tol = 0.0;
        try {
            tc::TRexSelector selector(c.X_map, c.y_map, control);
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument& e) {
            EXPECT_STREQ(e.what(), "TRexSelector: tol must be positive and finite. Got: 0");
        }
    }
    {
        Copy c(d);
        auto control = gvsControl();
        control.verbose = false;
        control.corr_max = nan;
        EXPECT_THROW(tg::TRexGVSSelector(c.X_map, c.y_map, control), std::invalid_argument);
    }
}

// ========================================================================================
// The result before select()
// ========================================================================================

namespace {

/** @brief Builds a selector in memory that holds the pattern 0xAA and checks the numbers of its result. A
 *  field that neither an initializer nor a constructor writes would show the pattern. */
template <class Selector, class Control>
void expectAnEmptyResultBeforeSelect(const Data& d, Control control, const char* name)
{
    Copy c(d);
    control.verbose = false;
    void* memory = ::operator new(sizeof(Selector), std::align_val_t(alignof(Selector)));
    std::memset(memory, 0xAA, sizeof(Selector));
    Selector* selector = new (memory) Selector(c.X_map, c.y_map, control);
    const auto& result = selector->get_result();
    EXPECT_EQ(result.T_stop, 0u) << name;
    EXPECT_EQ(result.T_star, 0u) << name;
    EXPECT_EQ(result.v_thresh, 0.0) << name;
    EXPECT_EQ(result.num_dummies, 0u) << name;
    EXPECT_EQ(result.dummy_multiplier_L, 0u) << name;
    EXPECT_EQ(result.selected_var.size(), 0) << name;
    EXPECT_TRUE(result.selected_indices.empty()) << name;
    // The mean and the standard error of the FDP estimate are "not computed" before a run
    EXPECT_TRUE(std::isnan(result.mean_FDP_hat)) << name;
    EXPECT_TRUE(std::isnan(result.sd_FDP_hat)) << name;
    selector->~Selector();
    ::operator delete(memory, std::align_val_t(alignof(Selector)));
}

} // namespace

/** @brief Before select() the result of every selector holds 0 in its numbers and no selection, whatever the
 *  memory of the selector held before. */
TEST(SelectorShape, TheResultBeforeSelectHoldsZeros) {
    const Data d;
    tc::TRexControl base;
    small(base);
    expectAnEmptyResultBeforeSelect<tc::TRexSelector>(d, base, "TRexSelector");
    tda::TRexDAControl da;
    small(da);
    expectAnEmptyResultBeforeSelect<tda::TRexDASelector>(d, da, "TRexDASelector");
    expectAnEmptyResultBeforeSelect<tg::TRexGVSSelector>(d, gvsControl(), "TRexGVSSelector");
    ts::TRexScreeningControl screening;
    small(screening);
    expectAnEmptyResultBeforeSelect<ts::TRexScreeningSelector>(d, screening, "TRexScreeningSelector");
    expectAnEmptyResultBeforeSelect<tt::TRexTikhonovSelector>(d, tikhonovControl(), "TRexTikhonovSelector");
}

/** @brief A field that a run does not set or does not use has one value in the sibling results: lambda2_used is
 *  -1 before a run, and corr_coef_used is 0 before a run and for a method without a coefficient. */
TEST(SelectorShape, AFieldThatIsNotSetHasOneValueInTheSiblingResults) {
    const Data d;
    {
        Copy c(d);
        const tg::TRexGVSSelector gvs(c.X_map, c.y_map, gvsControl());
        EXPECT_EQ(gvs.get_result().lambda2_used, -1.0);
        EXPECT_EQ(gvs.get_lambda2_used(), -1.0);
    }
    {
        Copy c(d);
        const tt::TRexTikhonovSelector tikhonov(c.X_map, c.y_map, tikhonovControl());
        EXPECT_EQ(tikhonov.get_result().lambda2_used, -1.0);
    }
    const auto daCoefficient = [&](tda::DAMethod method, bool run) {
        Copy c(d);
        tda::TRexDAControl control;
        small(control);
        control.seed = 7;
        control.verbose = false;
        control.da_method = method;
        control.corr_coef = 0.4;
        tda::TRexDASelector selector(c.X_map, c.y_map, control);
        if (run) selector.select();
        EXPECT_EQ(selector.get_corr_coef_used(), selector.get_result().corr_coef_used);
        return selector.get_result().corr_coef_used;
    };
    for (const auto method : {tda::DAMethod::BT, tda::DAMethod::NN, tda::DAMethod::AR1, tda::DAMethod::EQUI}) {
        EXPECT_EQ(daCoefficient(method, false), 0.0);
    }
    // BT and NN use no coefficient and report 0, also when the control holds one. AR1 and EQUI report theirs
    EXPECT_EQ(daCoefficient(tda::DAMethod::BT, true), 0.0);
    EXPECT_EQ(daCoefficient(tda::DAMethod::NN, true), 0.0);
    EXPECT_EQ(daCoefficient(tda::DAMethod::AR1, true), 0.4);
    EXPECT_EQ(daCoefficient(tda::DAMethod::EQUI, true), 0.4);
    {
        Copy c(d);
        ts::TRexScreeningControl control;
        small(control);
        control.verbose = false;
        const ts::TRexScreeningSelector screening(c.X_map, c.y_map, control);
        EXPECT_EQ(screening.get_result().corr_coef_used, 0.0);
    }
}

// ========================================================================================
// The index list of a result
// ========================================================================================

namespace {

/** @brief Runs a selector and checks that the result of select(), get_result() and the selector hold the
 *  index list of the selection: the positions of the ones of selected_var, in rising order. */
template <class Selector, class Control>
void expectTheIndicesOfTheSelection(const Data& d, Control control, const char* name)
{
    Copy c(d);
    control.seed = 7;
    control.verbose = false;
    Selector selector(c.X_map, c.y_map, control);
    const tc::TRexResult returned = selector.select();
    const auto stored = selector.get_result();
    const std::vector<std::size_t> expected = tc::selected_indices_of(stored.selected_var);
    EXPECT_GT(expected.size(), 0u) << name << ": the test data should give a selection";
    EXPECT_EQ(returned.selected_var, stored.selected_var) << name;
    EXPECT_EQ(returned.selected_indices, expected) << name;
    EXPECT_EQ(stored.selected_indices, expected) << name;
    EXPECT_EQ(selector.get_selected_indices(), expected) << name;
}

} // namespace

/** @brief Every result of the family holds selected_indices beside selected_var, on each path that sets a
 *  selection: the base rule, the rule of BT and the adopted base rule of T-Rex+DA, T-Rex+GVS, both rules of
 *  T-Rex+Screening and T-Rex+Tikhonov. */
TEST(SelectorShape, AResultHoldsTheIndicesOfItsSelection) {
    const Data d;
    EXPECT_EQ(tc::selected_indices_of((Eigen::VectorXi(5) << 0, 1, 1, 0, 1).finished()),
              (std::vector<std::size_t>{1, 2, 4}));
    EXPECT_TRUE(tc::selected_indices_of(Eigen::VectorXi::Zero(4)).empty());
    EXPECT_TRUE(tc::selected_indices_of(Eigen::VectorXi()).empty());

    tc::TRexControl base;
    small(base);
    expectTheIndicesOfTheSelection<tc::TRexSelector>(d, base, "TRexSelector");
    for (const auto method : {tda::DAMethod::BT, tda::DAMethod::EQUI}) {
        tda::TRexDAControl da;
        small(da);
        da.da_method = method;
        da.corr_coef = 0.01;   // below rho_thresh_da: EQUI corrects nothing, so its selection is not empty
        expectTheIndicesOfTheSelection<tda::TRexDASelector>(
            d, da, method == tda::DAMethod::BT ? "TRexDASelector BT" : "TRexDASelector EQUI");
    }
    expectTheIndicesOfTheSelection<tg::TRexGVSSelector>(d, gvsControl(), "TRexGVSSelector");
    for (const bool bootstrap : {false, true}) {
        ts::TRexScreeningControl screening;
        small(screening);
        screening.use_bootstrap_ci = bootstrap;
        expectTheIndicesOfTheSelection<ts::TRexScreeningSelector>(
            d, screening, bootstrap ? "TRexScreeningSelector bootstrap" : "TRexScreeningSelector");
    }
    expectTheIndicesOfTheSelection<tt::TRexTikhonovSelector>(d, tikhonovControl(), "TRexTikhonovSelector");
}

// ========================================================================================
// T-Rex+Screening and the target
// ========================================================================================

/** @brief T-Rex+Screening estimates the FDR, so its target has no effect. */
TEST(SelectorShape, ScreeningIgnoresTheTarget) {
    const Data d;
    const auto run = [&](double tFDR) {
        Copy c(d);
        ts::TRexScreeningControl control;
        small(control);
        control.tFDR = tFDR;
        control.seed = 7;
        control.verbose = false;
        ts::TRexScreeningSelector selector(c.X_map, c.y_map, control);
        selector.select();
        return selector.get_result();
    };
    const auto a = run(0.1);
    const auto b = run(0.5);
    EXPECT_EQ(a.selected_var, b.selected_var);
    EXPECT_EQ(a.estimated_FDR, b.estimated_FDR);
}


// ========================================================================================
// The power rules print one line per grid point
// ========================================================================================

/** @brief Under verbose the rule prints one line per grid point, and the probes stay quiet. */
TEST(SelectorShape, PowerRulePrintsOneLinePerGridPoint) {
    const Data d;
    tt::Lambda2PowerRuleControl rule_control;
    rule_control.grid = {0.0, 1.0, 10.0};
    const auto lines_of = [](const std::string& text) {
        std::vector<std::string> lines;
        std::istringstream in(text);
        for (std::string line; std::getline(in, line);) {
            if (!line.empty()) { lines.push_back(line); }
        }
        return lines;
    };

    auto tikhonov_control = tikhonovControl();
    tikhonov_control.seed = 3;
    tikhonov_control.verbose = true;
    testing::internal::CaptureStdout();
    tt::tikhonov_lambda2_power_rule(d.X, d.y, tikhonov_control, rule_control);
    auto lines = lines_of(testing::internal::GetCapturedStdout());
    ASSERT_EQ(lines.size(), 3u);
    for (const auto& line : lines) { EXPECT_EQ(line.rfind("[lambda2 power rule] grid point ", 0), 0u) << line; }

    auto gvs_control = gvsControl();
    gvs_control.seed = 3;
    gvs_control.verbose = true;
    testing::internal::CaptureStdout();
    tt::gvs_lambda2_power_rule(d.X, d.y, gvs_control, rule_control);
    lines = lines_of(testing::internal::GetCapturedStdout());
    ASSERT_EQ(lines.size(), 3u);
    for (const auto& line : lines) { EXPECT_EQ(line.rfind("[lambda2 power rule] grid point ", 0), 0u) << line; }

    tikhonov_control.verbose = false;
    testing::internal::CaptureStdout();
    tt::tikhonov_lambda2_power_rule(d.X, d.y, tikhonov_control, rule_control);
    EXPECT_TRUE(lines_of(testing::internal::GetCapturedStdout()).empty());
}


/** @brief A progress line of a selector stands on its own line. An empty line follows only the end of a phase
 *  (the L-loop, the T-loop and the last line of the base selector), as a separator of the blocks. This holds for
 *  the base selector and for the selectors that derive from it, and every line is ASCII. */
TEST(SelectorShape, TheProgressLinesHaveNoEmptyLineBetweenThem) {
    const Data d;
    const auto check = [](const std::vector<std::string>& lines, const char* name) {
        ASSERT_GT(lines.size(), 2u) << name;
        for (std::size_t k = 0; k < lines.size(); ++k) {
            EXPECT_TRUE(isAscii(lines[k])) << name << ": " << lines[k];
            if (k == 0 || !lines[k].empty()) continue;
            const std::string& before = lines[k - 1];
            EXPECT_TRUE(before.find("converged") != std::string::npos ||
                        before.find("Denormalizing") != std::string::npos)
                << name << ", an empty line behind: " << before;
        }
    };
    check(linesOf([&] {
        Copy c(d);
        tc::TRexControl control;
        small(control);
        control.seed = 3;
        tc::TRexSelector selector(c.X_map, c.y_map, control);
        selector.select();
    }), "TRexSelector");
    check(linesOf([&] {
        Copy c(d);
        auto control = gvsControl();
        control.seed = 3;
        tg::TRexGVSSelector selector(c.X_map, c.y_map, control);
        selector.select();
    }), "TRexGVSSelector");
    check(linesOf([&] {
        Copy c(d);
        tda::TRexDAControl control;
        small(control);
        control.seed = 3;
        tda::TRexDASelector selector(c.X_map, c.y_map, control);
        selector.select();
    }), "TRexDASelector");
    check(linesOf([&] {
        Copy c(d);
        auto control = tikhonovControl();
        control.seed = 3;
        tt::TRexTikhonovSelector selector(c.X_map, c.y_map, control);
        selector.select();
    }), "TRexTikhonovSelector");
}

/** @brief The progress lines of T-Rex+Screening are ASCII for every screening method, and none of them has an
 *  empty line behind it. */
TEST(SelectorShape, TheScreeningLinesAreAsciiForEveryMethod) {
    const Data d;
    for (const auto method : {ts::ScreeningMethod::TREX, ts::ScreeningMethod::TREX_DA_AR1,
                              ts::ScreeningMethod::TREX_DA_EQUI, ts::ScreeningMethod::TREX_DA_BLOCK_EQUI,
                              ts::ScreeningMethod::TREX_DA_NN}) {
        const auto lines = linesOf([&] {
            Copy c(d);
            ts::TRexScreeningControl control;
            small(control);
            control.seed = 7;
            control.screening_method = method;
            ts::TRexScreeningSelector selector(c.X_map, c.y_map, control);
            selector.select();
        });
        ASSERT_GE(lines.size(), 2u) << static_cast<int>(method);
        for (const std::string& line : lines) {
            EXPECT_FALSE(line.empty()) << static_cast<int>(method);
            EXPECT_TRUE(isAscii(line)) << static_cast<int>(method) << ": " << line;
        }
    }
}

/** @brief The block of a phenotype of the biobank screening: the estimated FDR and the two estimates
 *  alpha_hat and alpha_hat_C with four fixed digits, in ASCII. */
TEST(SelectorShape, TheBiobankBlockPrintsItsEstimatesWithFourDigits) {
    const Data d;
    Eigen::MatrixXd Y(d.y.size(), 2);
    Y.col(0) = d.y;
    Y.col(1) = -d.y;
    const auto lines = linesOf([&] {
        Copy c(d);
        Eigen::Map<Eigen::MatrixXd> Y_map(Y.data(), Y.rows(), Y.cols());
        tb::TRexBiobankScreeningControl control;
        small(control);
        control.R_boot = 100;
        control.seed = 11;
        control.verbose = true;
        tb::TRexBiobankScreeningSelector selector(c.X_map, Y_map, control);
        selector.screen_phenotypes();
    });
    const std::regex number("[0-9]+\\.[0-9]{4}");
    const auto count = [&](const std::string& start) {
        int found = 0;
        for (const std::string& line : lines) {
            if (line.rfind(start, 0) != 0) continue;
            EXPECT_TRUE(std::regex_match(line.substr(start.size()), number)) << line;
            ++found;
        }
        return found;
    };
    EXPECT_EQ(count(" Est. FDR: "), 2);
    EXPECT_EQ(count("  alpha_hat (ordinary): "), 2);
    EXPECT_EQ(count("  alpha_hat_C (bootstrap): "), 2);
    for (const std::string& line : lines) EXPECT_TRUE(isAscii(line)) << line;
}

// ========================================================================================
// The released forms: one release with a warning of the compiler
// ========================================================================================

// The released forms warn on purpose. This part of the file calls them.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif

static_assert(std::is_same_v<tt::Lambda2PowerRuleConfig, tt::Lambda2PowerRuleControl>);

/** @brief Each released form selects as the new form with the same target, seed and output.
 *  The arguments overwrite the fields of the control they come with. */
TEST(SelectorShape, ReleasedFormsSelectAsTheNewForm) {
    const Data d;

    {
        tc::TRexControl control;
        small(control);
        Copy a(d);
        control.tFDR = 0.2;
        control.seed = 11;
        control.verbose = false;
        tc::TRexSelector by_control(a.X_map, a.y_map, control);
        Copy b(d);
        control.tFDR = 0.9;
        control.seed = 1;
        tc::TRexSelector released(b.X_map, b.y_map, 0.2, control, 11, false);
        const Eigen::VectorXi selected = by_control.select().selected_var;
        EXPECT_GT(selected.sum(), 0) << "an empty selection would make the comparison void";
        EXPECT_EQ(selected, released.select().selected_var) << "TRexSelector";
        EXPECT_EQ(released.get_tFDR(), 0.2);
    }
    {
        tda::TRexDAControl control;
        small(control);
        Copy a(d);
        control.tFDR = 0.2;
        control.seed = 11;
        control.verbose = false;
        tda::TRexDASelector by_control(a.X_map, a.y_map, control);
        Copy b(d);
        control.tFDR = 0.9;
        control.seed = 1;
        tda::TRexDASelector released(b.X_map, b.y_map, 0.2, control, 11, false);
        const Eigen::VectorXi selected = by_control.select().selected_var;
        EXPECT_GT(selected.sum(), 0) << "TRexDASelector";
        EXPECT_EQ(selected, released.select().selected_var) << "TRexDASelector";
    }
    {
        auto control = gvsControl();
        Copy a(d);
        control.tFDR = 0.2;
        control.seed = 11;
        control.verbose = false;
        tg::TRexGVSSelector by_control(a.X_map, a.y_map, control);
        Copy b(d);
        control.tFDR = 0.9;
        control.seed = 1;
        tg::TRexGVSSelector released(b.X_map, b.y_map, 0.2, control, 11, false);
        const Eigen::VectorXi selected = by_control.select().selected_var;
        EXPECT_GT(selected.sum(), 0) << "TRexGVSSelector";
        EXPECT_EQ(selected, released.select().selected_var) << "TRexGVSSelector";
    }
    {
        auto control = tikhonovControl();
        Copy a(d);
        control.tFDR = 0.2;
        control.seed = 11;
        control.verbose = false;
        tt::TRexTikhonovSelector by_control(a.X_map, a.y_map, control);
        Copy b(d);
        control.tFDR = 0.9;
        control.seed = 1;
        tt::TRexTikhonovSelector released(b.X_map, b.y_map, 0.2, control, 11, false);
        const Eigen::VectorXi selected = by_control.select().selected_var;
        EXPECT_GT(selected.sum(), 0) << "TRexTikhonovSelector";
        EXPECT_EQ(selected, released.select().selected_var) << "TRexTikhonovSelector";
    }
    {
        ts::TRexScreeningControl control;
        small(control);
        Copy a(d);
        control.seed = 11;
        control.verbose = false;
        ts::TRexScreeningSelector by_control(a.X_map, a.y_map, control);
        Copy b(d);
        control.seed = 1;
        ts::TRexScreeningSelector released(b.X_map, b.y_map, control, 11, false);
        by_control.select();
        released.select();
        const auto x = by_control.get_result();
        const auto y = released.get_result();
        EXPECT_GT(x.selected_var.sum(), 0) << "TRexScreeningSelector";
        EXPECT_EQ(x.selected_var, y.selected_var) << "TRexScreeningSelector";
        EXPECT_EQ(x.estimated_FDR, y.estimated_FDR);
    }
    {
        tb::TRexBiobankScreeningControl control;
        small(control);
        control.R_boot = 100;
        Copy a(d);
        control.seed = 11;
        tb::TRexBiobankScreeningSelector by_control(a.X_map, a.y_map, control);
        Copy b(d);
        control.seed = 1;
        tb::TRexBiobankScreeningSelector released(b.X_map, b.y_map, control, 11, false);
        const auto x = by_control.screen_phenotype();
        const auto y = released.screen_phenotype();
        EXPECT_FALSE(x.selected_indices.empty()) << "TRexBiobankScreeningSelector";
        EXPECT_EQ(x.selected_indices, y.selected_indices) << "TRexBiobankScreeningSelector";
        EXPECT_EQ(x.estimated_FDR, y.estimated_FDR);
    }
    {
        tsp::TRexSPCAControl control;
        small(control);
        Copy a(d);
        control.M = 2;
        control.tFDR = 0.2;
        control.seed = 11;
        tsp::TRexSPCASelector by_control(a.X_map, control);
        Copy b(d);
        control.M = 1;
        control.tFDR = 0.9;
        control.seed = 1;
        tsp::TRexSPCASelector released(b.X_map, 2, 0.2, control, 11, false);
        const auto& x = by_control.select();
        const auto& y = released.select();
        EXPECT_FALSE(x.active_sets[0].empty()) << "TRexSPCASelector";
        EXPECT_EQ(x.active_sets, y.active_sets) << "TRexSPCASelector";
        EXPECT_TRUE(x.V.isApprox(y.V));
    }
}

/** @brief The released forms of the two power rules give the profile of the new form. */
TEST(SelectorShape, ReleasedPowerRulesGiveTheProfileOfTheNewForm) {
    const Data d;
    tt::Lambda2PowerRuleConfig rule_control;
    rule_control.grid = {0.0, 1.0, 10.0};
    const auto same_profile = [](const tt::Lambda2PowerRuleResult& a, const tt::Lambda2PowerRuleResult& b) {
        ASSERT_EQ(a.probes.size(), b.probes.size());
        for (std::size_t k = 0; k < a.probes.size(); ++k) {
            EXPECT_EQ(a.probes[k].selected_indices, b.probes[k].selected_indices) << "grid point " << k;
        }
        EXPECT_EQ(a.index, b.index);
        EXPECT_EQ(a.seed, b.seed);
        EXPECT_FALSE(a.selection().empty());
    };

    auto tikhonov_control = tikhonovControl();
    tikhonov_control.tFDR = 0.2;
    tikhonov_control.seed = 5;
    tikhonov_control.verbose = false;
    const auto tikhonov_new = tt::tikhonov_lambda2_power_rule(d.X, d.y, tikhonov_control, rule_control);
    tikhonov_control.tFDR = 0.9;
    tikhonov_control.seed = 1;
    const auto tikhonov_released = tt::tikhonov_lambda2_power_rule(d.X, d.y, 0.2, tikhonov_control, 5, rule_control);
    same_profile(tikhonov_new, tikhonov_released);

    auto gvs_control = gvsControl();
    gvs_control.tFDR = 0.2;
    gvs_control.seed = 5;
    gvs_control.verbose = false;
    const auto gvs_new = tt::gvs_lambda2_power_rule(d.X, d.y, gvs_control, rule_control);
    gvs_control.tFDR = 0.9;
    gvs_control.seed = 1;
    const auto gvs_released = tt::gvs_lambda2_power_rule(d.X, d.y, 0.2, gvs_control, 5, rule_control);
    same_profile(gvs_new, gvs_released);
}

/** @brief A released form keeps the seed and the output of its control where the call leaves them out. */
TEST(SelectorShape, ReleasedFormsKeepWhatTheCallLeavesOut) {
    const Data d;

    // The seed: the relative occurrences depend on it, so they show which seed ran
    tc::TRexControl control;
    small(control);
    control.tFDR = 0.2;
    control.seed = 11;
    control.verbose = false;
    const auto phi_at = [&](int seed) {
        Copy c(d);
        tc::TRexControl run = control;
        run.seed = seed;
        tc::TRexSelector selector(c.X_map, c.y_map, run);
        return Eigen::MatrixXd(selector.select().Phi_mat);
    };
    const Eigen::MatrixXd at_11 = phi_at(11);
    ASSERT_FALSE(same(at_11, phi_at(12))) << "the relative occurrences must depend on the seed";
    {
        Copy c(d);
        testing::internal::CaptureStdout();
        tc::TRexSelector released(c.X_map, c.y_map, 0.2, control);
        const Eigen::MatrixXd phi = released.select().Phi_mat;
        EXPECT_TRUE(testing::internal::GetCapturedStdout().empty()) << "verbose = false of the control";
        EXPECT_TRUE(same(at_11, phi)) << "seed = 11 of the control";
    }

    // The output of T-Rex+Screening, true by default, stays off
    {
        ts::TRexScreeningControl screening_control;
        small(screening_control);
        screening_control.verbose = false;
        Copy c(d);
        testing::internal::CaptureStdout();
        ts::TRexScreeningSelector released(c.X_map, c.y_map, screening_control, 11);
        released.select();
        EXPECT_TRUE(testing::internal::GetCapturedStdout().empty()) << "TRexScreeningSelector";
    }

    // The output of the biobank screening and of T-Rex+SPCA, false by default, stays on
    {
        tb::TRexBiobankScreeningControl biobank_control;
        small(biobank_control);
        biobank_control.R_boot = 100;
        biobank_control.verbose = true;
        Copy c(d);
        testing::internal::CaptureStdout();
        tb::TRexBiobankScreeningSelector released(c.X_map, c.y_map, biobank_control, 11);
        released.screen_phenotype();
        EXPECT_FALSE(testing::internal::GetCapturedStdout().empty()) << "TRexBiobankScreeningSelector";
    }
    {
        tsp::TRexSPCAControl spca_control;
        small(spca_control);
        spca_control.verbose = true;
        Copy c(d);
        testing::internal::CaptureStdout();
        tsp::TRexSPCASelector released(c.X_map, 1, 0.2, spca_control, 11);
        released.select();
        EXPECT_NE(testing::internal::GetCapturedStdout().find("[TRexSPCASelector] Processing PC 1 / 1"),
                  std::string::npos);
    }
}

/** @brief The released form of the biobank screening with a response matrix screens as the new form. */
TEST(SelectorShape, ReleasedBiobankFormWithAResponseMatrix) {
    const Data d;
    Eigen::MatrixXd Y(d.y.size(), 2);
    Y.col(0) = d.y;
    Y.col(1) = -d.y;
    tb::TRexBiobankScreeningControl control;
    small(control);
    control.R_boot = 100;
    control.seed = 11;
    const auto run = [&](bool released) {
        Copy c(d);
        Eigen::MatrixXd Y_copy = Y;
        Eigen::Map<Eigen::MatrixXd> Y_map(Y_copy.data(), Y_copy.rows(), Y_copy.cols());
        if (released) {
            tb::TRexBiobankScreeningControl other = control;
            other.seed = 1;
            tb::TRexBiobankScreeningSelector selector(c.X_map, Y_map, other, 11, false);
            return selector.screen_phenotypes();
        }
        tb::TRexBiobankScreeningSelector selector(c.X_map, Y_map, control);
        return selector.screen_phenotypes();
    };
    const auto x = run(false);
    const auto y = run(true);
    ASSERT_EQ(x.size(), 2u);
    ASSERT_EQ(y.size(), 2u);
    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_FALSE(x[i].selected_indices.empty()) << "phenotype " << i;
        EXPECT_EQ(x[i].selected_indices, y[i].selected_indices) << "phenotype " << i;
        EXPECT_EQ(x[i].estimated_FDR, y[i].estimated_FDR) << "phenotype " << i;
    }
}

/** @brief The released power rules on an Eigen::Map give the profile of the new form, and they are quiet
 *  by default, also with a control whose output is on. */
TEST(SelectorShape, ReleasedPowerRulesOnAMapAndQuietByDefault) {
    const Data d;
    tt::Lambda2PowerRuleControl rule_control;
    rule_control.grid = {0.0, 1.0, 10.0};
    auto gvs_control = gvsControl();
    gvs_control.tFDR = 0.2;
    gvs_control.seed = 5;
    gvs_control.verbose = false;
    Copy a(d);
    const auto by_control = tt::gvs_lambda2_power_rule(a.X_map, a.y_map, gvs_control, rule_control);
    gvs_control.verbose = true;
    Copy b(d);
    testing::internal::CaptureStdout();
    const auto released = tt::gvs_lambda2_power_rule(b.X_map, b.y_map, 0.2, gvs_control, 5, rule_control);
    EXPECT_TRUE(testing::internal::GetCapturedStdout().empty()) << "the released rule is quiet by default";
    ASSERT_EQ(by_control.probes.size(), released.probes.size());
    for (std::size_t k = 0; k < released.probes.size(); ++k) {
        EXPECT_EQ(by_control.probes[k].selected_indices, released.probes[k].selected_indices) << "grid point " << k;
    }
    EXPECT_EQ(by_control.index, released.index);

    auto tikhonov_control = tikhonovControl();
    tikhonov_control.tFDR = 0.2;
    tikhonov_control.seed = 5;
    tikhonov_control.verbose = false;
    Copy e(d);
    const auto tik_by_control = tt::tikhonov_lambda2_power_rule(e.X_map, e.y_map, tikhonov_control, rule_control);
    tikhonov_control.verbose = true;
    Copy f(d);
    testing::internal::CaptureStdout();
    const auto tik_released = tt::tikhonov_lambda2_power_rule(f.X_map, f.y_map, 0.2, tikhonov_control, 5,
                                                              rule_control);
    EXPECT_TRUE(testing::internal::GetCapturedStdout().empty()) << "the released rule is quiet by default";
    ASSERT_EQ(tik_by_control.probes.size(), tik_released.probes.size());
    for (std::size_t k = 0; k < tik_released.probes.size(); ++k) {
        EXPECT_EQ(tik_by_control.probes[k].selected_indices, tik_released.probes[k].selected_indices)
            << "grid point " << k;
    }
    EXPECT_EQ(tik_by_control.index, tik_released.index);
}

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

} // namespace trex::test::trex_selector_methods::ad::selector_shape
