// ========================================================================================
// test_trex_fdp_jackknife.cpp
// ========================================================================================
/**
 * @file test_trex_fdp_jackknife.cpp
 *
 * @brief Tests of the jackknife of the FDP estimate over the K random experiments:
 *        the helper on hand-computed examples, its agreement with the estimator of the
 *        selector, and the numbers mean_FDP_hat and sd_FDP_hat per selector.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>
#include <Eigen/Sparse>

// std includes
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <optional>
#include <vector>

// project trex includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include <trex_selector_methods/trex_utils/trex_fdp_jackknife.hpp>

// project utils includes
#include <utils/datageneration/utils_datagen.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::trex_selector_methods::ad::fdp_jackknife {

// Namespace aliases for convenience
using namespace trex::trex_selector_methods::ad::trex_core;
using trex::utils::datageneration::datagen::SyntheticData;
namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;
namespace fj   = trex::trex_selector_methods::utils::fdp_jackknife;
namespace da   = trex::trex_selector_methods::ad::trex_da;
namespace gvs  = trex::trex_selector_methods::ad::trex_gvs;
namespace scr  = trex::trex_selector_methods::ad::trex_screening;
namespace tik  = trex::trex_selector_methods::ad::trex_tikhonov;

namespace {

/** @brief Records of four experiments at one stopping time: variable 0 in three, variable 1 in two. */
fj::ExperimentRecords four_experiments() {
    return {{{0, 1}}, {{0, 1}}, {{0}}, {{}}};
}

/** @brief Data with three active variables. At the signal-to-noise ratio 100 they enter before the
 *  first dummy in every experiment on every platform, whatever the dummy draws are. */
struct Data {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;

    Data(Eigen::Index n, Eigen::Index p, int seed, double snr = 1.0,
         const std::vector<std::size_t>& support = {1, 2, 3}) {
        const std::vector<double> all_coefs = {5.0, -3.0, 2.0};
        const std::vector<double> coefs(all_coefs.begin(),
                                        all_coefs.begin() + static_cast<std::ptrdiff_t>(support.size()));
        SyntheticData data(n, p, support, coefs, snr, seed);
        X = data.get_X();
        y = data.get_y();
    }
};

/** @brief Pure-noise response on a standard normal design: no variable is active. */
struct NullData {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;

    NullData(Eigen::Index n, Eigen::Index p, int seed) {
        const std::vector<std::size_t> support = {1};
        const std::vector<double> coefs = {0.0};
        SyntheticData data(n, p, support, coefs, 1.0, seed);
        X = data.get_X();
        SyntheticData noise(n, 2, support, coefs, 1.0, seed + 1000);
        y = noise.get_X().col(0);
    }
};

/** @brief The core selector with a look at the records and at the estimator, for the tests. */
class ProbeSelector : public TRexSelector {
public:
    using TRexSelector::TRexSelector;

    /** @brief The records the jackknife of the run read. */
    fj::ExperimentRecords records;

    /** @brief The estimates over the voting grid at the stopping time T = phi_T_mat.cols(), for a history
     *  and with the occurrences of the run at T held. */
    Eigen::VectorXd estimates(const Eigen::MatrixXd& phi_T_mat) const {
        const Eigen::VectorXd Phi_held = get_Phi_mat().row(phi_T_mat.cols() - 1).transpose();
        const Eigen::VectorXd Phi_prime = compute_Phi_prime(phi_T_mat, Phi_held, get_num_dummies());
        return compute_FDP_hat(get_voting_grid(), Phi_held, Phi_prime);
    }

    /** @brief Column of v_thresh in the voting grid. */
    Eigen::Index v_index() const {
        for (Eigen::Index i = 0; i < get_voting_grid().size(); ++i) {
            if (get_voting_grid()(i) == get_v_thresh()) { return i; }
        }
        return -1;
    }

protected:
    fj::ExperimentRecords take_experiment_records() override {
        records = TRexSelector::take_experiment_records();
        return records;
    }
};

/** @brief The dependency-aware selector with a look at the records and at its deflated estimator. */
class DAProbeSelector : public da::TRexDASelector {
public:
    using da::TRexDASelector::TRexDASelector;

    /** @brief The records the jackknife of the run read. */
    fj::ExperimentRecords records;

    /** @brief Column of v_thresh in the voting grid. */
    Eigen::Index v_index() const {
        for (Eigen::Index i = 0; i < get_voting_grid().size(); ++i) {
            if (get_voting_grid()(i) == get_v_thresh()) { return i; }
        }
        return -1;
    }

    /** @brief Number of rho levels, 1 for the methods without a rho grid. */
    std::size_t levels() const { return da_setup_.use_bt_style ? da_setup_.rho_grid_len : 1; }

    /** @brief Index of the rho level of the selection, 0 for the methods without a rho grid. */
    Eigen::Index rho_index() const {
        if (!da_setup_.use_bt_style) { return 0; }
        for (Eigen::Index i = 0; i < da_setup_.rho_grid.size(); ++i) {
            if (da_setup_.rho_grid(i) == get_rho_thresh()) { return i; }
        }
        return -1;
    }

    /** @brief The stored estimates over the voting grid at the stopping time T and the rho level r. */
    Eigen::VectorXd stored(std::size_t T, std::size_t r) const {
        const auto row = static_cast<Eigen::Index>(T) - 1;
        return da_setup_.use_bt_style ? Eigen::VectorXd(fdp_acc_bt_[r].row(row).transpose())
                                      : Eigen::VectorXd(get_FDP_hat_mat().row(row).transpose());
    }

    /** @brief The deflated estimates over the voting grid at T = phi_T_mat.cols() and the rho level r, for a
     *  raw history: its own deflation factors, and the deflated occurrences of the run at T held. */
    Eigen::VectorXd estimates(const Eigen::MatrixXd& phi_T_mat, std::size_t r) const {
        const bool bt = da_setup_.use_bt_style;
        const Eigen::Index row = phi_T_mat.cols() - 1;
        const Eigen::VectorXd Phi_held = bt ? Eigen::VectorXd(phi_acc_bt_[r].row(row).transpose())
                                            : Eigen::VectorXd(get_Phi_mat().row(row).transpose());
        const Eigen::VectorXd Phi_last = phi_T_mat.col(row);
        const da::DACorrectionResult corr = da_correct(
            phi_T_mat, Phi_last, static_cast<std::size_t>(phi_T_mat.cols()),
            bt ? std::optional<std::size_t>(r) : std::nullopt);
        const Eigen::MatrixXd& deflated = bt ? corr.phi_T_array_bt[r] : corr.phi_T_mat;
        const Eigen::VectorXd Phi_prime = compute_Phi_prime(deflated, Phi_held, get_num_dummies());
        return compute_FDP_hat(get_voting_grid(), Phi_held, Phi_prime);
    }

protected:
    fj::ExperimentRecords take_experiment_records() override {
        records = da::TRexDASelector::take_experiment_records();
        return records;
    }
};

/** @brief Relative occurrences of the first T stopping times from the counts of K experiments. */
Eigen::MatrixXd occurrences(const Eigen::MatrixXd& counts, std::size_t T, std::size_t K) {
    Eigen::MatrixXd phi = counts.leftCols(static_cast<Eigen::Index>(T));
    phi /= static_cast<double>(K);
    return phi;
}

/**
 * @brief Jackknife by a plain recomputation: every leave-one-out history is built from scratch.
 *
 * @return The mean of the pseudo-values cut to [0, 1], and the standard error.
 */
template <typename Estimate>
std::pair<double, double> plain_jackknife(const fj::ExperimentRecords& records, std::size_t p, std::size_t T,
                                          Estimate&& estimate) {
    const std::size_t K = records.size();
    const Eigen::MatrixXd counts = fj::occurrence_counts(records, p, T);
    const double theta = estimate(occurrences(counts, T, K));
    std::vector<double> pseudo(K);
    double sum = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        Eigen::MatrixXd less = counts;
        for (std::size_t t = 0; t < T; ++t) {
            for (const std::size_t j : records[k][t]) {
                less(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(t)) -= 1.0;
            }
        }
        less /= static_cast<double>(K - 1);
        pseudo[k] = static_cast<double>(K) * theta - static_cast<double>(K - 1) * estimate(less);
        sum += pseudo[k];
    }
    const double mean = sum / static_cast<double>(K);
    double ssq = 0.0;
    for (const double f : pseudo) { ssq += (f - mean) * (f - mean); }
    return {std::max(0.0, std::min(1.0, mean)),
            std::sqrt(ssq / static_cast<double>(K - 1) / static_cast<double>(K))};
}

/** @brief Control of the selector tests: K experiments, a seeded run, no output. */
TRexControl make_control(disp::TSolverType solver, LLoopStrategy strategy, std::size_t K = 8) {
    TRexControl ctrl;
    ctrl.K = K;
    ctrl.max_dummy_multiplier = 5;   // below 10, the cap from which SKIPL warns
    ctrl.solver_type = solver;
    ctrl.lloop_strategy = strategy;
    ctrl.tFDR = 0.2;
    ctrl.seed = 42;
    ctrl.verbose = false;
    return ctrl;
}

}  // namespace

// ========================================================================================
// The helper
// ========================================================================================

/** @brief For an estimate that is a mean over the experiments, the pseudo-values are the values of the
 *  single experiments: 1, 1, 1 and 0 for an occurrence of 3 / 4. */
TEST(FdpJackknifeHelperTest, LinearEstimateGivesTheValuesOfTheExperiments) {
    const auto estimate = [](const Eigen::MatrixXd& phi) { return phi(0, 0); };
    const fj::JackknifeResult jack = fj::jackknife_over_experiments(four_experiments(), 2, 1, estimate);
    EXPECT_EQ(jack.estimate, 0.75);
    EXPECT_DOUBLE_EQ(jack.mean, 0.75);
    EXPECT_DOUBLE_EQ(jack.standard_error, 0.25);  // sd 0.5 of (1, 1, 1, 0) over sqrt(4)
}

/** @brief A product of two occurrences by hand: the pseudo-values are 5/6, 5/6, 1/6 and -1/2, their mean
 *  is 1/3 and the standard error sqrt(11 / 108). */
TEST(FdpJackknifeHelperTest, ProductEstimateByHand) {
    const auto estimate = [](const Eigen::MatrixXd& phi) { return phi(0, 0) * phi(1, 0); };
    const fj::JackknifeResult jack = fj::jackknife_over_experiments(four_experiments(), 2, 1, estimate);
    EXPECT_EQ(jack.estimate, 0.375);
    EXPECT_NEAR(jack.mean, 1.0 / 3.0, 1e-15);
    EXPECT_NEAR(jack.standard_error, std::sqrt(11.0 / 108.0), 1e-15);
}

/** @brief Every occurrence the estimate sees is one division of an exact count. */
TEST(FdpJackknifeHelperTest, OccurrencesAreQuotientsOfCounts) {
    std::vector<Eigen::MatrixXd> seen;
    const auto estimate = [&seen](const Eigen::MatrixXd& phi) { seen.push_back(phi); return 0.0; };
    fj::jackknife_over_experiments(four_experiments(), 2, 1, estimate);

    ASSERT_EQ(seen.size(), 5U);  // all four, then one left out at a time
    EXPECT_EQ(seen[0](0, 0), 3.0 / 4.0);
    EXPECT_EQ(seen[0](1, 0), 2.0 / 4.0);
    EXPECT_EQ(seen[1](0, 0), 2.0 / 3.0);  // without experiment 0
    EXPECT_EQ(seen[1](1, 0), 1.0 / 3.0);
    EXPECT_EQ(seen[3](0, 0), 2.0 / 3.0);  // without experiment 2
    EXPECT_EQ(seen[3](1, 0), 2.0 / 3.0);
    EXPECT_EQ(seen[4](0, 0), 3.0 / 3.0);  // without experiment 3
    EXPECT_EQ(seen[4](1, 0), 2.0 / 3.0);
}

/** @brief Stopping times beyond T are not read, and fewer than two experiments give NaN. */
TEST(FdpJackknifeHelperTest, LaterStepsAreIgnoredAndOneExperimentGivesNaN) {
    const fj::ExperimentRecords records = {{{0}, {0, 1}}, {{}, {1}}, {{0}, {0}}};
    const Eigen::MatrixXd counts = fj::occurrence_counts(records, 2, 1);
    ASSERT_EQ(counts.cols(), 1);
    EXPECT_EQ(counts(0, 0), 2.0);
    EXPECT_EQ(counts(1, 0), 0.0);

    const auto estimate = [](const Eigen::MatrixXd& phi) { return phi(0, 0); };
    const fj::JackknifeResult one = fj::jackknife_over_experiments({{{0}}}, 2, 1, estimate);
    EXPECT_TRUE(std::isnan(one.estimate));
    EXPECT_TRUE(std::isnan(one.mean));
    EXPECT_TRUE(std::isnan(one.standard_error));
    const fj::JackknifeResult no_step = fj::jackknife_over_experiments(records, 2, 0, estimate);
    EXPECT_TRUE(std::isnan(no_step.mean));
}

// ========================================================================================
// The core selector
// ========================================================================================

/** @brief Before select() the two numbers are NaN, in the getters and in the result. */
TEST(FdpJackknifeSelectorTest, NaNBeforeSelect) {
    Data data(60, 40, 42);
    Eigen::Map<Eigen::MatrixXd> X_map(data.X.data(), data.X.rows(), data.X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(data.y.data(), data.y.size());
    TRexSelector selector(X_map, y_map, make_control(disp::TSolverType::TLARS, LLoopStrategy::STANDARD));

    EXPECT_TRUE(std::isnan(selector.get_mean_FDP_hat()));
    EXPECT_TRUE(std::isnan(selector.get_sd_FDP_hat()));
    const TRexResult before = selector.get_result();
    EXPECT_TRUE(std::isnan(before.mean_FDP_hat));
    EXPECT_TRUE(std::isnan(before.sd_FDP_hat));
    EXPECT_TRUE(std::isnan(TRexResult().mean_FDP_hat));
    EXPECT_TRUE(std::isnan(TRexResult().sd_FDP_hat));
}

/**
 * @brief The jackknife of the selector against the estimator and against a plain recomputation.
 *
 * For every stopping time and voting level of the run the estimator applied to the records gives the
 * stored entry of FDP_hat_mat bit for bit, and the two numbers equal a recomputation that builds every
 * leave-one-out history from scratch. The three strong variables are in every cell, so the compared
 * estimates are positive.
 */
TEST(FdpJackknifeSelectorTest, AgreesWithTheEstimatorAndWithAPlainRecomputation) {
    const std::vector<disp::TSolverType> solvers = {disp::TSolverType::TLARS, disp::TSolverType::TOMP};
    const std::vector<LLoopStrategy> strategies = {
        LLoopStrategy::STANDARD, LLoopStrategy::HCONCAT, LLoopStrategy::SEEDED,
        LLoopStrategy::PERMUTATION, LLoopStrategy::PERMUTATION_SEEDED, LLoopStrategy::SKIPL};
    int cells_compared = 0;

    for (const auto solver : solvers) {
        for (const auto strategy : strategies) {
            SCOPED_TRACE(testing::Message() << "solver " << static_cast<int>(solver)
                                            << ", strategy " << static_cast<int>(strategy));
            Data data(80, 60, 7, 100.0);
            Eigen::Map<Eigen::MatrixXd> X_map(data.X.data(), data.X.rows(), data.X.cols());
            Eigen::Map<Eigen::VectorXd> y_map(data.y.data(), data.y.size());
            ProbeSelector selector(X_map, y_map, make_control(solver, strategy));
            const TRexResult result = selector.select();

            const std::size_t K = selector.records.size();
            ASSERT_EQ(K, 8U);
            const std::size_t p = static_cast<std::size_t>(data.X.cols());
            const Eigen::MatrixXd counts = fj::occurrence_counts(selector.records, p, result.T_stop);

            // Every cell of the run: the estimator on the records is the stored estimate
            int positive_cells = 0;
            for (std::size_t T = 1; T <= result.T_stop; ++T) {
                const Eigen::VectorXd estimates = selector.estimates(occurrences(counts, T, K));
                const auto row = static_cast<Eigen::Index>(T) - 1;
                for (Eigen::Index v = 0; v < estimates.size(); ++v) {
                    ASSERT_EQ(estimates(v), result.FDP_hat_mat(row, v)) << "T " << T << ", level " << v;
                    if (estimates(v) > 0.0) { ++positive_cells; }
                }
            }
            EXPECT_GT(positive_cells, 0);
            cells_compared += positive_cells;

            // The two numbers at the selected cell, or 0 and 0 for an empty selection
            if (result.T_star == 0 || result.selected_indices.empty()) {
                EXPECT_EQ(result.mean_FDP_hat, 0.0);
                EXPECT_EQ(result.sd_FDP_hat, 0.0);
                continue;
            }
            const Eigen::Index v_idx = selector.v_index();
            ASSERT_GE(v_idx, 0);
            const auto [mean, se] = plain_jackknife(
                selector.records, p, result.T_star,
                [&](const Eigen::MatrixXd& phi_T_mat) { return selector.estimates(phi_T_mat)(v_idx); });
            EXPECT_DOUBLE_EQ(result.mean_FDP_hat, mean);
            EXPECT_DOUBLE_EQ(result.sd_FDP_hat, se);
        }
    }
    RecordProperty("positive_cells_compared", cells_compared);
}

/** @brief A run without a feasible cell: at the target 0 every cell holds the three strong variables
 *  with a positive estimate, so the selection is empty, T_star is 0 and both numbers are 0. */
TEST(FdpJackknifeSelectorTest, NoFeasibleCellGivesZero) {
    Data data(80, 60, 42, 100.0);
    Eigen::Map<Eigen::MatrixXd> X_map(data.X.data(), data.X.rows(), data.X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(data.y.data(), data.y.size());
    TRexControl ctrl = make_control(disp::TSolverType::TLARS, LLoopStrategy::STANDARD);
    ctrl.tFDR = 0.0;
    ctrl.max_dummy_multiplier = 2;
    TRexSelector selector(X_map, y_map, ctrl);
    const TRexResult result = selector.select();

    ASSERT_EQ(result.T_star, 0U);
    EXPECT_TRUE(result.selected_indices.empty());
    EXPECT_EQ(result.mean_FDP_hat, 0.0);
    EXPECT_EQ(result.sd_FDP_hat, 0.0);
}

/** @brief The result of select(), get_result() and the getters carry the same two numbers, the mean lies
 *  in [0, 1] and the standard error is finite and not negative. */
TEST(FdpJackknifeSelectorTest, ResultAndGettersCarryTheSameNumbers) {
    Data data(80, 60, 7);
    Eigen::Map<Eigen::MatrixXd> X_map(data.X.data(), data.X.rows(), data.X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(data.y.data(), data.y.size());
    TRexSelector selector(X_map, y_map, make_control(disp::TSolverType::TLARS, LLoopStrategy::STANDARD, 20));
    const TRexResult result = selector.select();

    EXPECT_TRUE(std::isfinite(result.mean_FDP_hat));
    EXPECT_TRUE(std::isfinite(result.sd_FDP_hat));
    EXPECT_GE(result.mean_FDP_hat, 0.0);
    EXPECT_LE(result.mean_FDP_hat, 1.0);
    EXPECT_GE(result.sd_FDP_hat, 0.0);
    EXPECT_EQ(result.mean_FDP_hat, selector.get_mean_FDP_hat());
    EXPECT_EQ(result.sd_FDP_hat, selector.get_sd_FDP_hat());
    const TRexResult again = selector.get_result();
    EXPECT_EQ(again.mean_FDP_hat, result.mean_FDP_hat);
    EXPECT_EQ(again.sd_FDP_hat, result.sd_FDP_hat);
}

/** @brief An empty selection has the estimate 0, so the mean and the standard error are 0. Five
 *  pure-noise responses at the target 0.01: every empty run is checked, and at least one is empty. */
TEST(FdpJackknifeSelectorTest, EmptySelectionGivesZero) {
    int empty_runs = 0;
    for (const int seed : {11, 12, 13, 14, 15}) {
        NullData data(100, 80, seed);
        Eigen::Map<Eigen::MatrixXd> X_map(data.X.data(), data.X.rows(), data.X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(data.y.data(), data.y.size());
        TRexControl ctrl = make_control(disp::TSolverType::TLARS, LLoopStrategy::STANDARD, 20);
        ctrl.tFDR = 0.01;
        TRexSelector selector(X_map, y_map, ctrl);
        const TRexResult result = selector.select();
        if (!result.selected_indices.empty()) { continue; }
        EXPECT_EQ(result.mean_FDP_hat, 0.0) << "data seed " << seed;
        EXPECT_EQ(result.sd_FDP_hat, 0.0) << "data seed " << seed;
        ++empty_runs;
    }
    EXPECT_GE(empty_runs, 1);
}

/** @brief The two numbers do not depend on the number of threads of the experiments. */
TEST(FdpJackknifeSelectorTest, SameNumbersWithParallelExperiments) {
    double mean[2] = {0.0, 0.0};
    double se[2] = {0.0, 0.0};
    for (int run = 0; run < 2; ++run) {
        Data data(80, 60, 42);
        Eigen::Map<Eigen::MatrixXd> X_map(data.X.data(), data.X.rows(), data.X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(data.y.data(), data.y.size());
        TRexControl ctrl = make_control(disp::TSolverType::TLARS, LLoopStrategy::STANDARD, 12);
        ctrl.parallel_rnd_experiments = (run == 1);
        ctrl.max_outer_threads = (run == 1) ? 4 : 1;
        TRexSelector selector(X_map, y_map, ctrl);
        const TRexResult result = selector.select();
        mean[run] = result.mean_FDP_hat;
        se[run] = result.sd_FDP_hat;
    }
    EXPECT_TRUE(std::isfinite(mean[0]));
    EXPECT_EQ(mean[0], mean[1]);
    EXPECT_EQ(se[0], se[1]);
}

// ========================================================================================
// The derived selectors
// ========================================================================================

/** @brief T-Rex+GVS computes the two numbers from the outcomes of its own K-loop. */
TEST(FdpJackknifeDerivedTest, GVSComputesTheNumbers) {
    Data data(80, 60, 42);
    Eigen::Map<Eigen::MatrixXd> X_map(data.X.data(), data.X.rows(), data.X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(data.y.data(), data.y.size());
    gvs::TRexGVSControl ctrl;
    ctrl.K = 8;
    ctrl.lambda2 = 0.5;
    ctrl.tFDR = 0.2;
    ctrl.seed = 1;
    ctrl.verbose = false;
    gvs::TRexGVSSelector selector(X_map, y_map, ctrl);
    selector.select();

    EXPECT_TRUE(std::isfinite(selector.get_mean_FDP_hat()));
    EXPECT_TRUE(std::isfinite(selector.get_sd_FDP_hat()));
    EXPECT_GE(selector.get_mean_FDP_hat(), 0.0);
    EXPECT_LE(selector.get_mean_FDP_hat(), 1.0);
    EXPECT_GE(selector.get_sd_FDP_hat(), 0.0);
    EXPECT_EQ(selector.get_result().mean_FDP_hat, selector.get_mean_FDP_hat());
    EXPECT_EQ(selector.get_result().sd_FDP_hat, selector.get_sd_FDP_hat());
}

/** @brief T-Rex+Tikhonov computes the two numbers through the base class. */
TEST(FdpJackknifeDerivedTest, TikhonovComputesTheNumbers) {
    Data data(80, 30, 42);
    Eigen::Map<Eigen::MatrixXd> X_map(data.X.data(), data.X.rows(), data.X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(data.y.data(), data.y.size());
    tik::TRexTikhonovControl ctrl;
    Eigen::SparseMatrix<double> identity(30, 30);
    identity.setIdentity();
    ctrl.tikhonov_K = identity;
    ctrl.lambda2 = 1.0;
    ctrl.K = 8;
    ctrl.tFDR = 0.2;
    ctrl.seed = 1;
    ctrl.verbose = false;
    tik::TRexTikhonovSelector selector(X_map, y_map, ctrl);
    selector.select();

    EXPECT_TRUE(std::isfinite(selector.get_mean_FDP_hat()));
    EXPECT_TRUE(std::isfinite(selector.get_sd_FDP_hat()));
    EXPECT_EQ(selector.get_result().mean_FDP_hat, selector.get_mean_FDP_hat());
    EXPECT_EQ(selector.get_result().sd_FDP_hat, selector.get_sd_FDP_hat());
}

/**
 * @brief T-Rex+DA runs the jackknife at its own cell with the deflation formed anew.
 *
 * For every method (AR1, EQUI, BT, NN and prior groups), every stopping time, voting level and rho level
 * of the run, the deflated estimator applied to the records gives the stored estimate bit for bit, and the
 * two numbers equal a recomputation that deflates every leave-one-out history from scratch. Active
 * variables that are compared with each other deflate each other to an empty selection, so the support is
 * spread over the windows and groups, and EQUI, which compares every variable with all others, gets one
 * active variable. Cells with a positive estimate are demanded per method over its designs and not per
 * run: under EQUI one null variable that sits in every experiment deflates the active one to 0.5, which
 * leaves a run without a positive estimate in about one draw of ten, so EQUI runs on ten designs.
 */
TEST(FdpJackknifeDerivedTest, DAComputesTheNumbersAtItsCell) {
    // PRIOR_GROUPS stands for a run with user-supplied groups of four neighbours
    const std::vector<da::DAMethod> methods = {
        da::DAMethod::AR1, da::DAMethod::EQUI, da::DAMethod::BT, da::DAMethod::NN,
        da::DAMethod::PRIOR_GROUPS};
    int cells_compared = 0;
    int runs_with_selection = 0;

    for (const auto method : methods) {
        const std::vector<int> seeds = (method == da::DAMethod::EQUI)
            ? std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10} : std::vector<int>{7, 42, 3};
        int positive_cells_of_method = 0;
        for (const int seed : seeds) {
            SCOPED_TRACE(testing::Message() << "method " << static_cast<int>(method) << ", data seed " << seed);
            const std::vector<std::size_t> support =
                (method == da::DAMethod::EQUI) ? std::vector<std::size_t>{5}
                                               : std::vector<std::size_t>{5, 25, 45};
            Data data(80, 60, seed, 100.0, support);
            Eigen::Map<Eigen::MatrixXd> X_map(data.X.data(), data.X.rows(), data.X.cols());
            Eigen::Map<Eigen::VectorXd> y_map(data.y.data(), data.y.size());
            da::TRexDAControl ctrl;
            if (method == da::DAMethod::PRIOR_GROUPS) {
                ctrl.prior_groups.resize(1);
                for (Eigen::Index j = 0; j < data.X.cols(); ++j) { ctrl.prior_groups[0].push_back(j / 4); }
            } else {
                ctrl.da_method = method;
            }
            ctrl.corr_coef = 0.5;   // AR1 and EQUI: a coefficient above rho_thresh_da, so the deflation acts
            ctrl.K = 8;
            ctrl.tFDR = 0.5;
            ctrl.seed = 42;
            ctrl.verbose = false;
            DAProbeSelector selector(X_map, y_map, ctrl);
            selector.select();
            const da::TRexDAResult& result = selector.get_result();

            EXPECT_EQ(result.mean_FDP_hat, selector.get_mean_FDP_hat());
            EXPECT_EQ(result.sd_FDP_hat, selector.get_sd_FDP_hat());

            const std::size_t K = selector.records.size();
            ASSERT_EQ(K, 8U);
            const std::size_t p = static_cast<std::size_t>(data.X.cols());
            const Eigen::MatrixXd counts = fj::occurrence_counts(selector.records, p, result.T_stop);

            // Every cell of the run: the deflated estimator on the records is the stored estimate
            int positive_cells = 0;
            for (std::size_t r = 0; r < selector.levels(); ++r) {
                for (std::size_t T = 1; T <= result.T_stop; ++T) {
                    const Eigen::VectorXd estimates = selector.estimates(occurrences(counts, T, K), r);
                    const Eigen::VectorXd stored = selector.stored(T, r);
                    for (Eigen::Index v = 0; v < estimates.size(); ++v) {
                        ASSERT_EQ(estimates(v), stored(v)) << "level " << r << ", T " << T << ", v " << v;
                        if (estimates(v) > 0.0) { ++positive_cells; }
                    }
                }
            }
            positive_cells_of_method += positive_cells;
            cells_compared += positive_cells;

            // The two numbers at the selected cell, or 0 and 0 for an empty selection
            if (result.T_star == 0 || result.selected_indices.empty()) {
                EXPECT_EQ(result.mean_FDP_hat, 0.0);
                EXPECT_EQ(result.sd_FDP_hat, 0.0);
                continue;
            }
            const Eigen::Index v_idx = selector.v_index();
            ASSERT_GE(v_idx, 0);
            ASSERT_GE(selector.rho_index(), 0);
            const auto r_star = static_cast<std::size_t>(selector.rho_index());
            const auto [mean, se] = plain_jackknife(
                selector.records, p, result.T_star,
                [&](const Eigen::MatrixXd& phi_T_mat) { return selector.estimates(phi_T_mat, r_star)(v_idx); });
            EXPECT_DOUBLE_EQ(result.mean_FDP_hat, mean);
            EXPECT_DOUBLE_EQ(result.sd_FDP_hat, se);
            if (!result.selected_indices.empty()) { ++runs_with_selection; }
        }
        EXPECT_GT(positive_cells_of_method, 0) << "method " << static_cast<int>(method);
    }
    RecordProperty("positive_cells_compared", cells_compared);
    RecordProperty("runs_with_selection", runs_with_selection);
}

/** @brief T-Rex+Screening estimates 1 / R at one stopping time and reports NaN for the two numbers. */
TEST(FdpJackknifeDerivedTest, ScreeningReportsNaN) {
    Data data(80, 60, 42);
    Eigen::Map<Eigen::MatrixXd> X_map(data.X.data(), data.X.rows(), data.X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(data.y.data(), data.y.size());
    scr::TRexScreeningControl ctrl;
    ctrl.K = 8;
    ctrl.seed = 1;
    ctrl.verbose = false;
    scr::TRexScreeningSelector selector(X_map, y_map, ctrl);
    selector.select();

    EXPECT_TRUE(std::isnan(selector.get_mean_FDP_hat()));
    EXPECT_TRUE(std::isnan(selector.get_sd_FDP_hat()));
    EXPECT_TRUE(std::isnan(selector.get_result().mean_FDP_hat));
    EXPECT_TRUE(std::isnan(selector.get_result().sd_FDP_hat));
}

// ========================================================================================
}  // namespace trex::test::trex_selector_methods::ad::fdp_jackknife
// ========================================================================================
