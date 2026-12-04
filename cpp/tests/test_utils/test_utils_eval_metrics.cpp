// ========================================================================================
/**
 * @file test_utils_eval_metrics.cpp
 *
 * @brief Unit tests for the metrics of metrics/metrics.hpp and for the console diagnostics.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <stdexcept>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// project includes
#include <metrics/metrics.hpp>
#include <utils/eval_metrics/utils_eval_cdiagnostics.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::utils::eval {

// Namespace aliases for convenience
namespace metrics = trex::metrics;
namespace cdiagnostics = trex::utils::eval::cdiagnostics;

// ========================================================================================

/** @brief Test for the number of true positives. */
TEST(EvalMetricsTest, TruePositives) {
    std::vector<std::size_t> truth = {1, 3, 5};
    std::vector<std::size_t> pred = {1, 2, 5};

    EXPECT_EQ(metrics::true_positives(pred, truth), 2);
    EXPECT_EQ(metrics::true_positives({}, truth), 0);
    EXPECT_EQ(metrics::true_positives(pred, {}), 0);
}


/** @brief Test for the number of false positives. */
TEST(EvalMetricsTest, FalsePositives) {
    std::vector<std::size_t> truth = {1, 3, 5};
    std::vector<std::size_t> pred = {1, 2, 5};

    EXPECT_EQ(metrics::false_positives(pred, truth), 1);
    EXPECT_EQ(metrics::false_positives({}, truth), 0);
    EXPECT_EQ(metrics::false_positives(pred, {}), 3);
}


/** @brief Test for the number of false negatives. */
TEST(EvalMetricsTest, FalseNegatives) {
    std::vector<std::size_t> truth = {1, 3, 5};
    std::vector<std::size_t> pred = {1, 2, 5};

    EXPECT_EQ(metrics::false_negatives(pred, truth), 1);
    EXPECT_EQ(metrics::false_negatives({}, truth), 3);
    EXPECT_EQ(metrics::false_negatives(pred, {}), 0);
}


/** @brief Test for the false discovery proportion (FDP) of index sets. */
TEST(EvalMetricsTest, FDP) {
    std::vector<std::size_t> truth = {1, 3, 5};
    std::vector<std::size_t> pred = {1, 2, 5};

    // FDP = FP / max(|selected|, 1) => 1 / 3
    EXPECT_DOUBLE_EQ(metrics::fdp(pred, truth), 1.0 / 3.0);

    // Empty selections should have 0 FDP
    EXPECT_DOUBLE_EQ(metrics::fdp({}, truth), 0.0);

    // Null model: with no true actives, every selection is a false positive
    EXPECT_DOUBLE_EQ(metrics::fdp(pred, {}), 1.0);

    // Null model with no selections: FDP defined as 0
    EXPECT_DOUBLE_EQ(metrics::fdp({}, {}), 0.0);
}


/** @brief Test for the true positive proportion (TPP) of index sets. */
TEST(EvalMetricsTest, TPP) {
    std::vector<std::size_t> truth = {1, 3, 5};
    std::vector<std::size_t> pred = {1, 2, 5};

    // TPP = TP / max(|truth|, 1) => 2 / 3
    EXPECT_DOUBLE_EQ(metrics::tpp(pred, truth), 2.0 / 3.0);

    // Empty prediction gives 0 TPP
    EXPECT_DOUBLE_EQ(metrics::tpp({}, truth), 0.0);
}


/** @brief The convention 0/0 = 0: a measure with nothing to count in its denominator is 0. */
TEST(EvalMetricsTest, ZeroOverZeroIsZero) {
    const std::vector<std::size_t> none;
    const std::vector<std::size_t> some = {1, 2, 5};

    // Nothing is selected
    EXPECT_DOUBLE_EQ(metrics::fdp(none, some), 0.0);
    EXPECT_DOUBLE_EQ(metrics::fdp(none, none), 0.0);
    EXPECT_DOUBLE_EQ(metrics::precision(none, some), 0.0);
    EXPECT_DOUBLE_EQ(metrics::precision(none, none), 0.0);

    // The true support is empty
    EXPECT_DOUBLE_EQ(metrics::tpp(some, none), 0.0);
    EXPECT_DOUBLE_EQ(metrics::tpp(none, none), 0.0);
    EXPECT_DOUBLE_EQ(metrics::recall(some, none), 0.0);
    EXPECT_DOUBLE_EQ(metrics::recall(none, none), 0.0);

    // Coefficient vectors without a non-zero entry
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(4);
    Eigen::VectorXd beta(4);
    beta << 1.0, -2.0, 0.0, 0.0;
    EXPECT_DOUBLE_EQ(metrics::fdp_dense(zero, beta), 0.0);
    EXPECT_DOUBLE_EQ(metrics::fdp_dense(zero, zero), 0.0);
    EXPECT_DOUBLE_EQ(metrics::tpp_dense(beta, zero), 0.0);
    EXPECT_DOUBLE_EQ(metrics::tpp_dense(zero, zero), 0.0);

    // The F1 score of two zeros, and the summary of two empty sets
    EXPECT_DOUBLE_EQ(metrics::f1_score(0.0, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(metrics::f1(none, none), 0.0);
    const metrics::MetricsSummary s = metrics::summary(none, none);
    EXPECT_DOUBLE_EQ(s.fdp, 0.0);
    EXPECT_DOUBLE_EQ(s.tpp, 0.0);
    EXPECT_DOUBLE_EQ(s.precision, 0.0);
    EXPECT_DOUBLE_EQ(s.f1, 0.0);

    // No 0/0: under an empty true support every selected variable is a false positive
    EXPECT_DOUBLE_EQ(metrics::fdp(some, none), 1.0);
    EXPECT_DOUBLE_EQ(metrics::fdp_dense(beta, zero), 1.0);
}


/** @brief Test for precision and recall. */
TEST(EvalMetricsTest, PrecisionAndRecall) {
    std::vector<std::size_t> truth = {1, 3, 5, 7};
    std::vector<std::size_t> pred = {1, 2, 5};

    // precision = TP / |selected| => 2 / 3, recall = TP / |truth| => 2 / 4
    EXPECT_DOUBLE_EQ(metrics::precision(pred, truth), 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(metrics::recall(pred, truth), 0.5);

    // An empty selection has precision 0, and an empty support has recall 0
    EXPECT_DOUBLE_EQ(metrics::precision({}, truth), 0.0);
    EXPECT_DOUBLE_EQ(metrics::recall(pred, {}), 0.0);
}


/** @brief FDP and TPP of coefficient vectors agree with the index sets of their supports. */
TEST(EvalMetricsTest, DenseFDPAndTPP) {
    Eigen::VectorXd beta(6), beta_hat(6);
    beta     << 0.0, 1.5, 0.0, -2.0, 0.0, 0.7;   // support {1, 3, 5}
    beta_hat << 0.3, 1.1, 0.0,  0.0, 0.0, 0.5;   // support {0, 1, 5}

    EXPECT_DOUBLE_EQ(metrics::fdp_dense(beta_hat, beta), 1.0 / 3.0);
    EXPECT_DOUBLE_EQ(metrics::tpp_dense(beta_hat, beta), 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(metrics::fdp_dense(beta_hat, beta), metrics::fdp({0, 1, 5}, {1, 3, 5}));
    EXPECT_DOUBLE_EQ(metrics::tpp_dense(beta_hat, beta), metrics::tpp({0, 1, 5}, {1, 3, 5}));

    // A coefficient with a magnitude up to eps counts as zero: 0.3 leaves the selection
    EXPECT_DOUBLE_EQ(metrics::fdp_dense(beta_hat, beta, 0.4), 0.0);

    // No selection and no active variable give 0
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(6);
    EXPECT_DOUBLE_EQ(metrics::fdp_dense(zero, beta), 0.0);
    EXPECT_DOUBLE_EQ(metrics::tpp_dense(zero, beta), 0.0);
    EXPECT_DOUBLE_EQ(metrics::tpp_dense(beta_hat, zero), 0.0);

    // The two vectors have one length
    const Eigen::VectorXd shorter = Eigen::VectorXd::Zero(5);
    EXPECT_THROW(metrics::fdp_dense(shorter, beta), std::invalid_argument);
    EXPECT_THROW(metrics::tpp_dense(shorter, beta), std::invalid_argument);
}


/** @brief Test for F1 score. */
TEST(EvalMetricsTest, F1Score) {
    // Formula: 2 * (precision * recall) / (precision + recall)
    EXPECT_DOUBLE_EQ(metrics::f1_score(1.0, 1.0), 1.0);
    EXPECT_DOUBLE_EQ(metrics::f1_score(0.0, 1.0), 0.0);
    EXPECT_DOUBLE_EQ(metrics::f1_score(1.0, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(metrics::f1_score(0.5, 0.5), 0.5);
}


/** @brief F1 of index sets is the harmonic mean of their precision and recall. */
TEST(EvalMetricsTest, F1OfIndexSets) {
    std::vector<std::size_t> truth = {1, 3, 5, 7};
    std::vector<std::size_t> pred = {1, 2, 5};

    // precision 2 / 3 and recall 2 / 4 give 2 * TP / (|selected| + |truth|) = 4 / 7
    EXPECT_DOUBLE_EQ(metrics::f1(pred, truth), 4.0 / 7.0);
    EXPECT_DOUBLE_EQ(metrics::f1(pred, truth),
                     metrics::f1_score(metrics::precision(pred, truth), metrics::recall(pred, truth)));
    EXPECT_DOUBLE_EQ(metrics::f1(truth, truth), 1.0);

    // No true positive, an empty selection and an empty support give 0
    EXPECT_DOUBLE_EQ(metrics::f1({0, 2}, truth), 0.0);
    EXPECT_DOUBLE_EQ(metrics::f1({}, truth), 0.0);
    EXPECT_DOUBLE_EQ(metrics::f1(pred, {}), 0.0);
    EXPECT_DOUBLE_EQ(metrics::f1({}, {}), 0.0);
}


/** @brief summary() holds the value of every metric function under the name of that function. */
TEST(EvalMetricsTest, SummaryHoldsEveryMetric) {
    const std::vector<std::size_t> truth = {1, 3, 5, 7};
    const std::vector<std::size_t> pred = {1, 2, 5};

    const metrics::MetricsSummary m = metrics::summary(pred, truth);
    EXPECT_EQ(m.true_positives, 2u);
    EXPECT_EQ(m.false_positives, 1u);
    EXPECT_EQ(m.false_negatives, 2u);
    EXPECT_DOUBLE_EQ(m.fdp, 1.0 / 3.0);
    EXPECT_DOUBLE_EQ(m.tpp, 0.5);
    EXPECT_DOUBLE_EQ(m.precision, 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(m.f1, 4.0 / 7.0);

    // The conventions of the single functions hold, also for empty sets
    const std::vector<std::size_t> none;
    for (const auto& [sel, sup] : {std::pair{pred, truth}, std::pair{none, truth}, std::pair{pred, none},
                                   std::pair{none, none}, std::pair{truth, truth}}) {
        const metrics::MetricsSummary s = metrics::summary(sel, sup);
        EXPECT_EQ(s.true_positives, metrics::true_positives(sel, sup));
        EXPECT_EQ(s.false_positives, metrics::false_positives(sel, sup));
        EXPECT_EQ(s.false_negatives, metrics::false_negatives(sel, sup));
        EXPECT_DOUBLE_EQ(s.fdp, metrics::fdp(sel, sup));
        EXPECT_DOUBLE_EQ(s.tpp, metrics::tpp(sel, sup));
        EXPECT_DOUBLE_EQ(s.precision, metrics::precision(sel, sup));
        EXPECT_DOUBLE_EQ(s.f1, metrics::f1(sel, sup));
    }

    // A default summary is all zero
    const metrics::MetricsSummary zero;
    EXPECT_EQ(zero.true_positives, 0u);
    EXPECT_DOUBLE_EQ(zero.fdp, 0.0);
    EXPECT_DOUBLE_EQ(zero.f1, 0.0);
}

/** @brief Minimal solver surface for cdiagnostics::selected_variables(): a
 *  last recorded step, an active set and the dummy start index. */
struct SelectionProbe {
    struct Step { std::vector<std::size_t> idx; std::vector<double> val; };
    struct Path { std::vector<Step> steps; };
    Path path;
    std::vector<std::size_t> actives;
    std::size_t dummy_start = 10;
    Path get_beta_path() const { return path; }
    const std::vector<std::size_t>& get_actives() const { return actives; }
    std::size_t get_dummy_start_index() const { return dummy_start; }
};

/** @brief The selection is the support of the last recorded step
 *  (|beta_j| > machine epsilon): active variables in active-set order, then
 *  the frozen ones (a coefficient outside the active set) in ascending order;
 *  active variables without a coefficient are not selected. */
TEST(EvalMetricsTest, SelectedVariablesReadTheCoefficientPath) {
    SelectionProbe s;
    s.path.steps.push_back({{}, {}});  // step 0
    // 7 and 12 frozen (outside the active set), 4 below machine epsilon
    s.path.steps.push_back({{3, 12, 1, 7, 4, 11}, {0.5, -0.2, 1.5, 0.3, 1e-20, 0.1}});
    s.actives = {11, 3, 1, 4, 5};
    const auto sel = cdiagnostics::selected_variables(s);
    EXPECT_EQ(sel.predictors, (std::vector<std::size_t>{3, 1, 7}));
    EXPECT_EQ(sel.dummies, (std::vector<std::size_t>{11, 12}));
    EXPECT_EQ(sel.frozen, (std::vector<std::size_t>{7, 12}));

    SelectionProbe empty;
    const auto none = cdiagnostics::selected_variables(empty);
    EXPECT_TRUE(none.predictors.empty() && none.dummies.empty() && none.frozen.empty());
}

// ========================================================================================
} /* End ofnamespace trex::test::utils::eval */
