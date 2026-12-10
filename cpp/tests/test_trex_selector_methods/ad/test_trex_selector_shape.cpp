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

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

} // namespace trex::test::trex_selector_methods::ad::selector_shape
