// ========================================================================================
// test_sd_tsolvers.cpp
// ========================================================================================
/**
 * @file test_sd_tsolvers.cpp
 *
 * @brief Invariant tests for the SD (sparse-dummy) solver family. All
 *        invariants are two runs on identical fixed-seed data inside one
 *        binary, so they hold exactly (no tolerances on selections):
 *
 *        1. Twin equivalence: at k = 1 (rho_d = 2/n) the general solvers
 *           replicate the SD2 pair solvers' RNG draw pattern — same seed
 *           gives the identical selection path (LARS / OMP / AFS).
 *        2. AFS(rho = 1) == OMP: a full refit zeroes active correlations,
 *           so re-selection never fires (general and pair families).
 *        3. Resumability: execute_step(T1) then execute_step(T2) equals a
 *           fresh execute_step(T2) under the same seed.
 *        4. TRexSD determinism: same options + seed => same selection.
 *        5. TRexSD voting grid: the grid of the T-Rex paper on the 1/K
 *           lattice, v_thresh = 1 without a feasible cell, K below 2 refused.
 *        6. Calibration: stopped at its first feasible level it gives the
 *           recommendation and the table rows of the full grid.
 *        7. TRexSD jackknife of the FDP estimate: on every execution path
 *           the estimator on the kept outcomes of the K experiments gives
 *           the stored estimate of the selected cell, and mean_FDP_hat and
 *           sd_FDP_hat equal a plain recomputation.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// SD solver includes (umbrella)
#include <tsolvers/sd.hpp>

// TRexSD include
#include <trex_selector_methods/sd/trex_sd/trex_sd.hpp>

// ========================================================================================

namespace trex::test::tsolvers::sd {

using namespace trex::tsolvers::sd;
namespace tsd  = trex::trex_selector_methods::sd::trex_sd;

// ----------------------------------------------------------------------------------------
// Fixed-seed data on the SD solver contract: X centered with unit-L2 columns,
// y centered. Deterministic across runs (mt19937_64 is a portable generator).
// ----------------------------------------------------------------------------------------
struct SDData {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;

    SDData(int n, int p, unsigned long long seed) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> N(0.0, 1.0);

        X.resize(n, p);
        for (int j = 0; j < p; ++j)
            for (int i = 0; i < n; ++i) X(i, j) = N(rng);
        for (int j = 0; j < p; ++j) {
            X.col(j).array() -= X.col(j).mean();
            X.col(j) /= X.col(j).norm();
        }

        // y = sum of the first three predictors + mild noise, centered
        y = X.col(0) + X.col(1) + X.col(2);
        for (int i = 0; i < n; ++i) y(i) += 0.3 * N(rng);
        y.array() -= y.mean();
    }

    Eigen::Map<Eigen::MatrixXd> Xmap() {
        return Eigen::Map<Eigen::MatrixXd>(X.data(), X.rows(), X.cols());
    }
    Eigen::Map<Eigen::VectorXd> ymap() {
        return Eigen::Map<Eigen::VectorXd>(y.data(), y.size());
    }
};

// ----------------------------------------------------------------------------------------
// The same model from the raw output of the generator alone (uniform entries), so the
// numbers do not depend on the standard library's normal distribution.
// ----------------------------------------------------------------------------------------
struct SDRawData {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;

    SDRawData(int n, int p, unsigned long long seed) {
        std::mt19937_64 rng(seed);
        // 53 random bits scaled to [-1, 1)
        const auto u = [&] { return static_cast<double>(rng() >> 11) * (2.0 / 9007199254740992.0) - 1.0; };

        X.resize(n, p);
        for (int j = 0; j < p; ++j)
            for (int i = 0; i < n; ++i) X(i, j) = u();
        for (int j = 0; j < p; ++j) {
            X.col(j).array() -= X.col(j).mean();
            X.col(j) /= X.col(j).norm();
        }

        y = X.col(0) + X.col(1) + X.col(2);
        for (int i = 0; i < n; ++i) y(i) += 0.3 * u();
        y.array() -= y.mean();
    }
};

constexpr int          kN    = 120;
constexpr int          kP    = 60;
constexpr std::size_t  kLMax = 120;   // 2p
constexpr std::size_t  kT    = 3;
constexpr uint64_t     kSeed = 20260714ULL;

// rho_d giving exactly k = 1 (one +1/-1 pair): 2k = 2*floor(n*rho_d/2) = 2.
inline double pairRho() { return 2.0 / static_cast<double>(kN); }

// ========================================================================================
// 1. Twin equivalence: general solver at k = 1 == SD2 pair solver (OnDemand)
// ========================================================================================

TEST(SDTwinEquivalence, LarsPairTwinIdenticalSelectionPath) {
    SDData data(kN, kP, 1);
    auto Xm1 = data.Xmap(); auto ym1 = data.ymap();
    auto Xm2 = data.Xmap(); auto ym2 = data.ymap();

    SD_TLARS_Solver general(Xm1, ym1, pairRho(), kLMax, kT, true, kSeed);
    SD2_TLARS_Solver pair(Xm2, ym2, kLMax, kT, true, kSeed,
                                SD2GenPolicy::OnDemand);

    general.execute_step(kT, true);
    pair.execute_step(kT, true);

    EXPECT_EQ(general.sparsity_K(), 1u);
    EXPECT_EQ(general.get_actives(), pair.get_actives());
    EXPECT_EQ(general.get_num_steps(), pair.get_num_steps());
    EXPECT_EQ(general.get_num_active_dummies(), pair.get_num_active_dummies());
}

TEST(SDTwinEquivalence, OmpPairTwinIdenticalSelectionPath) {
    SDData data(kN, kP, 2);
    auto Xm1 = data.Xmap(); auto ym1 = data.ymap();
    auto Xm2 = data.Xmap(); auto ym2 = data.ymap();

    SD_TOMP_Solver general(Xm1, ym1, pairRho(), kLMax, kT, true, kSeed);
    SD2_TOMP_Solver pair(Xm2, ym2, kLMax, kT, true, kSeed,
                              SD2GenPolicy::OnDemand);

    general.execute_step(kT, true);
    pair.execute_step(kT, true);

    EXPECT_EQ(general.get_actives(), pair.get_actives());
    EXPECT_EQ(general.get_num_active_dummies(), pair.get_num_active_dummies());
}

TEST(SDTwinEquivalence, AfsPairTwinIdenticalSelectionPath) {
    SDData data(kN, kP, 3);
    auto Xm1 = data.Xmap(); auto ym1 = data.ymap();
    auto Xm2 = data.Xmap(); auto ym2 = data.ymap();

    SD_TAFS_Solver general(Xm1, ym1, pairRho(), kLMax, kT, true, kSeed, 0.3);
    SD2_TAFS_Solver pair(Xm2, ym2, kLMax, kT, true, kSeed,
                              SD2GenPolicy::OnDemand, 0.3);

    general.execute_step(kT, true);
    pair.execute_step(kT, true);

    EXPECT_EQ(general.get_actives(), pair.get_actives());
    EXPECT_EQ(general.get_num_active_dummies(), pair.get_num_active_dummies());
}

// ========================================================================================
// 2. AFS(rho = 1) reduces to OMP exactly
// ========================================================================================

TEST(SDAfsOmpReduction, GeneralFamilyRhoOneEqualsOmp) {
    SDData data(kN, kP, 4);
    auto Xm1 = data.Xmap(); auto ym1 = data.ymap();
    auto Xm2 = data.Xmap(); auto ym2 = data.ymap();

    const double rho_d = 0.1;
    SD_TAFS_Solver afs_solver(Xm1, ym1, rho_d, kLMax, kT, true, kSeed,
                                   /*rho=*/1.0);
    SD_TOMP_Solver omp_solver(Xm2, ym2, rho_d, kLMax, kT, true, kSeed);

    afs_solver.execute_step(kT, true);
    omp_solver.execute_step(kT, true);

    EXPECT_EQ(afs_solver.get_actives(), omp_solver.get_actives());
    EXPECT_EQ(afs_solver.get_num_active_dummies(),
              omp_solver.get_num_active_dummies());
}

TEST(SDAfsOmpReduction, PairFamilyRhoOneEqualsOmp) {
    SDData data(kN, kP, 5);

    for (SD2GenPolicy policy : {SD2GenPolicy::OnDemand, SD2GenPolicy::Geometric}) {
        auto Xm1 = data.Xmap(); auto ym1 = data.ymap();
        auto Xm2 = data.Xmap(); auto ym2 = data.ymap();

        SD2_TAFS_Solver afs_solver(Xm1, ym1, kLMax, kT, true, kSeed,
                                        policy, /*rho=*/1.0);
        SD2_TOMP_Solver omp_solver(Xm2, ym2, kLMax, kT, true, kSeed,
                                        policy);

        afs_solver.execute_step(kT, true);
        omp_solver.execute_step(kT, true);

        EXPECT_EQ(afs_solver.get_actives(), omp_solver.get_actives())
            << "policy=" << static_cast<int>(policy);
    }
}

// ========================================================================================
// 3. Resumability: incremental T equals fresh full run
// ========================================================================================

TEST(SDResumability, LarsIncrementalEqualsFresh) {
    SDData data(kN, kP, 6);
    auto Xm1 = data.Xmap(); auto ym1 = data.ymap();
    auto Xm2 = data.Xmap(); auto ym2 = data.ymap();

    const double rho_d = 0.1;
    SD_TLARS_Solver fresh(Xm1, ym1, rho_d, kLMax, kT, true, kSeed);
    fresh.execute_step(kT, true);

    SD_TLARS_Solver resumed(Xm2, ym2, rho_d, kLMax, kT, true, kSeed);
    resumed.execute_step(1, true);
    resumed.execute_step(kT, true);

    EXPECT_EQ(fresh.get_actives(), resumed.get_actives());
    EXPECT_EQ(fresh.get_num_steps(), resumed.get_num_steps());
    EXPECT_EQ(fresh.get_num_active_dummies(), resumed.get_num_active_dummies());
}

TEST(SDResumability, OmpIncrementalEqualsFresh) {
    SDData data(kN, kP, 7);
    auto Xm1 = data.Xmap(); auto ym1 = data.ymap();
    auto Xm2 = data.Xmap(); auto ym2 = data.ymap();

    const double rho_d = 0.1;
    SD_TOMP_Solver fresh(Xm1, ym1, rho_d, kLMax, kT, true, kSeed);
    fresh.execute_step(kT, true);

    SD_TOMP_Solver resumed(Xm2, ym2, rho_d, kLMax, kT, true, kSeed);
    resumed.execute_step(1, true);
    resumed.execute_step(kT, true);

    EXPECT_EQ(fresh.get_actives(), resumed.get_actives());
    EXPECT_EQ(fresh.get_num_active_dummies(), resumed.get_num_active_dummies());
}

// ========================================================================================
// 4. Signal recovery sanity + TRexSD determinism
// ========================================================================================

TEST(SDSelection, LarsRecoversPlantedSupportBeforeDummies) {
    SDData data(kN, kP, 8);
    auto Xm = data.Xmap(); auto ym = data.ymap();

    SD_TLARS_Solver solver(Xm, ym, 0.1, kLMax, kT, true, kSeed);
    solver.execute_step(kT, true);

    // The three planted predictors carry equal strong signal: they must all
    // be selected (dummies race the same argmax, so this also guards the
    // fair-race scaling).
    std::vector<std::size_t> selected = solver.get_selected_originals();
    for (std::size_t j : {0u, 1u, 2u}) {
        EXPECT_TRUE(std::find(selected.begin(), selected.end(), j)
                    != selected.end())
            << "planted predictor " << j << " not selected";
    }
}

/** @brief execute_step() stops at T included dummies, so its default T = 0 takes no step in all six solvers.
 *  SD draws its dummies on demand and has no full path over a fixed dummy set, as the solvers of the
 *  augmented design have. */
TEST(SDSelection, TheDefaultOfExecuteStepTakesNoStep) {
    const auto check = [](auto make, const char* name) {
        SDData data(kN, kP, 8);
        auto Xm = data.Xmap();
        auto ym = data.ymap();
        auto solver = make(Xm, ym);
        solver.execute_step();
        EXPECT_EQ(solver.get_num_steps(), 0u) << name;
        EXPECT_EQ(solver.get_num_active_dummies(), 0u) << name;
        solver.execute_step(kT);
        EXPECT_EQ(solver.get_num_active_dummies(), kT) << name;
    };
    using M = Eigen::Map<Eigen::MatrixXd>;
    using V = Eigen::Map<Eigen::VectorXd>;
    check([](M& X, V& y) { return SD_TLARS_Solver(X, y, 0.1, kLMax, kT, true, kSeed); }, "SD_TLARS");
    check([](M& X, V& y) { return SD_TOMP_Solver(X, y, 0.1, kLMax, kT, true, kSeed); }, "SD_TOMP");
    check([](M& X, V& y) { return SD_TAFS_Solver(X, y, 0.1, kLMax, kT, true, kSeed); }, "SD_TAFS");
    check([](M& X, V& y) { return SD2_TLARS_Solver(X, y, kLMax, kT, true, kSeed); }, "SD2_TLARS");
    check([](M& X, V& y) { return SD2_TOMP_Solver(X, y, kLMax, kT, true, kSeed); }, "SD2_TOMP");
    check([](M& X, V& y) { return SD2_TAFS_Solver(X, y, kLMax, kT, true, kSeed); }, "SD2_TAFS");
}

TEST(SDSelection, TRexSDDeterministicUnderSeed) {
    SDData data(kN, kP, 9);

    tsd::TRexSDOptions opts;
    opts.tFDR      = 0.2;
    opts.K         = 5;
    opts.rho_d     = 0.1;          // explicit: skip the calibration MC
    opts.calib     = tsd::CalibMode::CalibrateT;
    opts.L_factor  = 1;
    opts.verbose   = false;
    opts.seed      = kSeed;
    opts.n_threads = 1;

    tsd::TRexSD selector1(opts);
    tsd::TRexSD selector2(opts);
    tsd::TRexSDResult r1 = selector1.run(data.X, data.y);
    tsd::TRexSDResult r2 = selector2.run(data.X, data.y);

    ASSERT_EQ(r1.selected_var.size(), r2.selected_var.size());
    for (Eigen::Index i = 0; i < r1.selected_var.size(); ++i) {
        EXPECT_EQ(r1.selected_var(i), r2.selected_var(i));
    }
    EXPECT_EQ(r1.T_stop, r2.T_stop);
    EXPECT_DOUBLE_EQ(r1.v_thresh, r2.v_thresh);
}

// ========================================================================================
// 5. TRexSD: voting grid, the run without a feasible cell, the check of K
// ========================================================================================

/** @brief The voting grid of the T-Rex paper: each level is the one division (K + 2i) / (2K), up to
 *         the last level below 1. A tie Phi = m / K with a level is not above it (K = 24 has such
 *         ties that the sum 0.5 + i / K misses by one unit in the last place).
 */
TEST(SDSelection, TRexSDVotingGridEndsAtTheLastLevelBelowOne) {
    SDData data(kN, kP, 9);

    for (int K : {20, 5, 2, 24}) {
        tsd::TRexSDOptions opts;
        opts.tFDR      = 0.2;
        opts.K         = K;
        opts.rho_d     = 0.1;
        opts.calib     = tsd::CalibMode::CalibrateT;
        opts.L_factor  = 1;
        opts.verbose   = false;
        opts.seed      = kSeed;
        opts.n_threads = 1;

        tsd::TRexSD selector(opts);
        const tsd::TRexSDResult result = selector.run(data.X, data.y);

        const Eigen::VectorXd& V = result.V;
        ASSERT_EQ(V.size(), (K + 1) / 2) << "K = " << K;
        for (Eigen::Index i = 0; i < V.size(); ++i) {
            EXPECT_EQ(V(i), double(K + 2 * i) / double(2 * K)) << "K = " << K << ", level " << i;
            if (K % 2 == 0) {
                const Eigen::Index m = K / 2 + i;   // the count whose share m / K equals the level
                EXPECT_FALSE(double(m) / double(K) > V(i)) << "K = " << K << ", tie at level " << i;
            }
        }
        EXPECT_LT(V(V.size() - 1), 1.0) << "K = " << K;
        EXPECT_EQ(result.FDP_hat_mat.cols(), V.size()) << "K = " << K;

        const bool on_grid = (V.array() == result.v_thresh).any();
        EXPECT_TRUE(on_grid || (result.v_thresh == 1.0 && result.selected_var.size() == 0))
            << "K = " << K << ", v_thresh " << result.v_thresh;
    }
}

/** @brief Without a feasible cell the selection is empty and v_thresh is exactly 1. A target of 0
 *         admits the empty cells alone, and the planted support fills every level in every row.
 */
TEST(SDSelection, TRexSDNoFeasibleCellGivesVThreshOne) {
    SDData data(kN, kP, 9);

    struct Mode { tsd::CalibMode calib; bool posthoc; int T_stop; };
    for (const Mode& mode : {Mode{tsd::CalibMode::CalibrateT, false, -1}, Mode{tsd::CalibMode::CalibrateT, true, 3},
                             Mode{tsd::CalibMode::FixedTL, false, 1}}) {
        tsd::TRexSDOptions opts;
        opts.tFDR         = 0.0;
        opts.K            = 10;
        opts.rho_d        = 0.1;
        opts.calib        = mode.calib;
        opts.posthoc_mode = mode.posthoc;
        opts.T_stop       = mode.T_stop;
        opts.L_factor     = 1;
        opts.verbose      = false;
        opts.seed         = kSeed;
        opts.n_threads    = 1;

        tsd::TRexSD selector(opts);
        const tsd::TRexSDResult result = selector.run(data.X, data.y);

        // Some variable is in all K experiments in every row, so no level is empty
        ASSERT_GT(result.Phi_mat.rows(), 0);
        ASSERT_EQ(result.Phi_mat.rowwise().maxCoeff().minCoeff(), 1.0);
        ASSERT_GT(result.FDP_hat_mat.minCoeff(), 0.0);

        EXPECT_EQ(result.selected_var.size(), 0);
        EXPECT_EQ(result.v_thresh, 1.0);
    }
}

/** @brief K below 2 is refused, as in the AD selector. */
TEST(SDSelection, TRexSDRefusesFewerThanTwoExperiments) {
    SDData data(kN, kP, 9);

    for (int K : {1, 0}) {
        tsd::TRexSDOptions opts;
        opts.K         = K;
        opts.rho_d     = 0.1;
        opts.L_factor  = 1;
        opts.verbose   = false;
        opts.seed      = kSeed;
        opts.n_threads = 1;

        tsd::TRexSD selector(opts);
        EXPECT_THROW(selector.run(data.X, data.y), std::invalid_argument) << "K = " << K;
    }
}

// ========================================================================================
// 6. Calibration: stop at the first feasible level
// ========================================================================================

// Two calls of calibrate() draw the same indices, but the pilot residual depends in its last bits on the
// addresses of its temporaries. The counts are compared exactly, the values within a relative 1e-10.
void expect_same_row(const calibration::Row& a, const calibration::Row& b, const std::string& where) {
    EXPECT_EQ(a.k, b.k) << where;
    EXPECT_EQ(a.m_entry, b.m_entry) << where;
    EXPECT_NEAR(a.ceiling, b.ceiling, 1e-10 * std::abs(a.ceiling)) << where;
    EXPECT_NEAR(a.q_L, b.q_L, 1e-10 * std::abs(a.q_L)) << where;
}

/** @brief With stop_at_first_feasible the calibration gives the recommendation of the full grid from the
 *         same draws, and its table is the full table up to the recommended level. Without a feasible
 *         level nothing is skipped.
 */
TEST(SDCalibration, StopAtFirstFeasibleKeepsTheRecommendation) {
    SDData data(kN, kP, 9);

    // L = 2p is the budget of a selector run. A small L shortens the reach, so the first levels can fail,
    // and L = 1 puts the reach at the smallest draw, below the null bars: no level is feasible.
    for (std::size_t L : {std::size_t{2 * kP}, std::size_t{24}, std::size_t{12}, std::size_t{8}, std::size_t{6},
                          std::size_t{4}, std::size_t{2}, std::size_t{1}}) {
        for (std::size_t m_tol : {std::size_t{1}, std::size_t{0}}) {
            calibration::Options full;
            full.L        = L;
            full.m_tol    = m_tol;
            full.mc_draws = 5'000;
            calibration::Options stopped = full;
            stopped.stop_at_first_feasible = true;

            const calibration::Result a = calibration::calibrate(data.X, data.y, full);
            const calibration::Result b = calibration::calibrate(data.X, data.y, stopped);

            EXPECT_EQ(a.feasible, b.feasible) << "L = " << L << ", m_tol = " << m_tol;
            EXPECT_EQ(a.k, b.k) << "L = " << L << ", m_tol = " << m_tol;
            EXPECT_EQ(a.rho_d, b.rho_d) << "L = " << L << ", m_tol = " << m_tol;
            EXPECT_EQ(a.L, b.L);
            EXPECT_NEAR(a.sigma_hat, b.sigma_hat, 1e-10 * a.sigma_hat);
            EXPECT_NEAR(a.bar, b.bar, 1e-10 * a.bar);

            ASSERT_FALSE(b.table.empty());
            ASSERT_LE(b.table.size(), a.table.size());
            for (std::size_t i = 0; i < b.table.size(); ++i) {
                expect_same_row(a.table[i], b.table[i],
                                "L = " + std::to_string(L) + ", m_tol = " + std::to_string(m_tol)
                                + ", level " + std::to_string(i));
            }
            if (a.feasible) {
                EXPECT_EQ(b.table.back().k, a.k) << "the table ends at the recommended level";
            } else {
                EXPECT_EQ(b.table.size(), a.table.size()) << "no feasible level, nothing to skip";
            }

            if (L == std::size_t{2 * kP}) {
                // The reach of k = 1 lies far above the null bars that the pilot screen leaves
                ASSERT_TRUE(a.feasible);
                EXPECT_EQ(a.k, std::size_t{1});
                EXPECT_EQ(b.table.size(), std::size_t{1});
                EXPECT_GT(a.table.size(), b.table.size());
            }
            if (L == std::size_t{1}) {
                EXPECT_FALSE(a.feasible);
            }
        }
    }
}

/** @brief A calibration that recommends a level after the first one: the stopped table is the full table up
 *         to that level, more than one row and fewer than all. At the budget L = 12 about every second seed
 *         of the draws gives such a case on these data, so the search over the seeds is bounded.
 */
TEST(SDCalibration, StopAtALaterLevelGivesTheRowsOfTheFullGrid) {
    SDRawData data(kN, kP, 9);

    calibration::Options full;
    full.L        = 12;
    full.mc_draws = 5'000;
    calibration::Result a;
    bool found = false;
    for (uint64_t seed = 1; seed <= 200 && !found; ++seed) {
        full.seed = seed;
        a = calibration::calibrate(data.X, data.y, full);
        found = a.feasible && a.k != full.k_grid.front();
    }
    ASSERT_TRUE(found) << "no seed up to 200 recommends a level after the first one";

    calibration::Options stopped = full;
    stopped.stop_at_first_feasible = true;
    const calibration::Result b = calibration::calibrate(data.X, data.y, stopped);

    EXPECT_TRUE(b.feasible);
    EXPECT_EQ(a.k, b.k);
    EXPECT_EQ(a.rho_d, b.rho_d);
    ASSERT_GT(b.table.size(), std::size_t{1});
    ASSERT_LT(b.table.size(), a.table.size());
    EXPECT_EQ(b.table.back().k, a.k);
    for (std::size_t i = 0; i < b.table.size(); ++i) {
        expect_same_row(a.table[i], b.table[i], "level " + std::to_string(i));
    }
    // Every level before the recommended one is infeasible
    for (std::size_t i = 0; i + 1 < b.table.size(); ++i) {
        EXPECT_GT(b.table[i].m_entry, full.m_tol) << "level " << i;
    }
}

/** @brief TRexSD with rho_d = 0 and a solver built with rho_d = 0 take the stopped calibration: the sparsity
 *         of a direct call with stop_at_first_feasible, and a table that ends at the recommended level.
 */
TEST(SDCalibration, SelectorAndSolverUseTheStoppedCalibration) {
    SDData data(kN, kP, 9);

    // The selector: L = L_factor * p
    tsd::TRexSDOptions opts;
    opts.tFDR      = 0.2;
    opts.K         = 5;
    opts.rho_d     = 0.0;
    opts.calib     = tsd::CalibMode::CalibrateT;
    opts.L_factor  = 1;
    opts.verbose   = false;
    opts.seed      = kSeed;
    opts.n_threads = 1;
    tsd::TRexSD selector(opts);
    const tsd::TRexSDResult result = selector.run(data.X, data.y);

    calibration::Options copt;
    copt.L = static_cast<std::size_t>(kP);
    copt.stop_at_first_feasible = true;
    const calibration::Result direct = calibration::calibrate(data.X, data.y, copt);
    ASSERT_GT(direct.k, std::size_t{0});
    EXPECT_EQ(result.k_used, direct.k);
    EXPECT_EQ(result.rho_d_used, direct.rho_d);

    // The solver: L = L_max
    auto Xm = data.Xmap(); auto ym = data.ymap();
    SD_TLARS_Solver solver(Xm, ym, 0.0, kLMax, kT, true, kSeed);
    const auto& stored = solver.get_auto_calibration();
    ASSERT_TRUE(stored.has_value());
    calibration::Options sopt;
    sopt.L = kLMax;
    sopt.stop_at_first_feasible = true;
    const calibration::Result expected = calibration::calibrate(data.X, data.y, sopt);
    EXPECT_EQ(stored->k, expected.k);
    EXPECT_EQ(stored->rho_d, expected.rho_d);
    ASSERT_TRUE(stored->feasible);
    ASSERT_EQ(stored->table.size(), expected.table.size());
    EXPECT_EQ(stored->table.back().k, stored->k);
}

// ========================================================================================
// 7. TRexSD: the jackknife of the FDP estimate over the K random experiments
// ========================================================================================

namespace {

// ----------------------------------------------------------------------------------------
// Five predictors that share the signal, from the raw output of the generator alone, on the
// SD solver contract. signal = 0 gives a response of noise alone.
// ----------------------------------------------------------------------------------------
struct SDSignalData {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;

    SDSignalData(int n, int p, unsigned long long seed, double signal, double noise) {
        std::mt19937_64 rng(seed);
        // 53 random bits scaled to [-1, 1)
        const auto u = [&] { return static_cast<double>(rng() >> 11) * (2.0 / 9007199254740992.0) - 1.0; };

        X.resize(n, p);
        for (int j = 0; j < p; ++j)
            for (int i = 0; i < n; ++i) X(i, j) = u();
        for (int j = 0; j < p; ++j) {
            X.col(j).array() -= X.col(j).mean();
            X.col(j) /= X.col(j).norm();
        }

        y = signal * X.leftCols(5).rowwise().sum();
        for (int i = 0; i < n; ++i) y(i) += noise * u();
        y.array() -= y.mean();
    }
};

/** @brief An execution path of TRexSD: the calibration mode, the post-hoc switch, the T ceiling and the
 *         stride of the early stop.
 */
struct JackknifePath {
    const char*    name;
    tsd::CalibMode calib;
    bool           posthoc;
    int            T_stop;
    int            stride;

    /** @brief True for the two modes that run at a fixed T and keep one stopping time. */
    bool fixed_T() const { return calib == tsd::CalibMode::FixedTL || calib == tsd::CalibMode::CalibrateL; }
};

/** @brief Every execution path: fixed T with a fixed and a calibrated L, and the (T, v) search with the
 *         early stop and post hoc, each with a fixed and a calibrated L.
 */
const std::vector<JackknifePath>& jackknife_paths() {
    static const std::vector<JackknifePath> paths = {
        {"FixedTL, T = 1", tsd::CalibMode::FixedTL, false, 1, 1},
        {"FixedTL, T = 3", tsd::CalibMode::FixedTL, false, 3, 1},
        {"CalibrateL, T = 2", tsd::CalibMode::CalibrateL, false, 2, 1},
        {"CalibrateT, early stop", tsd::CalibMode::CalibrateT, false, 6, 1},
        {"CalibrateT, early stop, stride 3", tsd::CalibMode::CalibrateT, false, 7, 3},
        {"CalibrateT, post hoc", tsd::CalibMode::CalibrateT, true, 6, 1},
        {"CalibrateBoth, early stop", tsd::CalibMode::CalibrateBoth, false, 6, 1},
        {"CalibrateBoth, post hoc", tsd::CalibMode::CalibrateBoth, true, 6, 1},
    };
    return paths;
}

/** @brief A dummy law with a selection algorithm. */
struct JackknifeSolver {
    const char*       name;
    tsd::SDSolverType law;
    tsd::SDAlgo       algo;
};

/** @brief The nine combinations of the three dummy laws and the three algorithms. */
const std::vector<JackknifeSolver>& jackknife_solvers() {
    static const std::vector<JackknifeSolver> solvers = {
        {"General, LARS", tsd::SDSolverType::General, tsd::SDAlgo::LARS},
        {"General, OMP", tsd::SDSolverType::General, tsd::SDAlgo::OMP},
        {"General, AFS", tsd::SDSolverType::General, tsd::SDAlgo::AFS},
        {"Pair, LARS", tsd::SDSolverType::Pair, tsd::SDAlgo::LARS},
        {"Pair, OMP", tsd::SDSolverType::Pair, tsd::SDAlgo::OMP},
        {"Pair, AFS", tsd::SDSolverType::Pair, tsd::SDAlgo::AFS},
        {"PairGeometric, LARS", tsd::SDSolverType::PairGeometric, tsd::SDAlgo::LARS},
        {"PairGeometric, OMP", tsd::SDSolverType::PairGeometric, tsd::SDAlgo::OMP},
        {"PairGeometric, AFS", tsd::SDSolverType::PairGeometric, tsd::SDAlgo::AFS},
    };
    return solvers;
}

/** @brief Options of the jackknife tests on a path: K experiments, a fixed dummy sparsity, a seeded run. */
tsd::TRexSDOptions jackknife_options(const JackknifePath& path, const JackknifeSolver& solver, int K = 8) {
    tsd::TRexSDOptions opts;
    opts.tFDR         = 0.2;
    opts.K            = K;
    opts.L_factor     = 4;
    opts.max_L_factor = 10;
    opts.rho_d        = 0.1;          // explicit: skip the calibration MC
    opts.T_stop       = path.T_stop;
    opts.stride_width = path.stride;
    opts.posthoc_mode = path.posthoc;
    opts.solver       = solver.law;
    opts.algo         = solver.algo;
    opts.calib        = path.calib;
    opts.verbose      = false;
    opts.seed         = kSeed;
    opts.n_threads    = 1;
    return opts;
}

/** @brief Column of v_thresh in the voting grid, -1 when it is no level of the grid. */
Eigen::Index v_index(const tsd::TRexSDResult& r) {
    for (Eigen::Index i = 0; i < r.V.size(); ++i) {
        if (r.V(i) == r.v_thresh) { return i; }
    }
    return -1;
}

/** @brief Row of the selected cell in FDP_hat_mat and Phi_mat: the one row of a fixed-T run, else T_star - 1. */
Eigen::Index cell_row(const tsd::TRexSDResult& r, bool fixed_T) {
    return fixed_T ? 0 : static_cast<Eigen::Index>(r.T_star) - 1;
}

/** @brief TRexSD with a look at the records that its jackknife read and at its estimator. */
class ProbeSD : public tsd::TRexSD {
public:
    using tsd::TRexSD::TRexSD;

    /** @brief The outcomes of the K experiments that the jackknife of the run read. */
    tsd::fj::ExperimentRecords records;

    /** @brief Number of stopping times that the estimate of the cell read. */
    int T_history = 0;

    /** @brief The estimate of the selected cell for a history, with the occurrences of the run held. */
    double estimate_at_cell(const Eigen::MatrixXd& phi_T_mat, const tsd::TRexSDResult& r) const {
        const int T = static_cast<int>(phi_T_mat.cols());
        const Eigen::VectorXd Phi_held = r.Phi_mat.row(T - 1).transpose();
        const Eigen::VectorXd Phi_prime =
            Phi_prime_fun_(static_cast<int>(r.Phi_mat.cols()), T, r.num_dummies, phi_T_mat, Phi_held);
        return fdp_hat_(r.V, Phi_held, Phi_prime)(v_index(r));
    }

    /** @brief The jackknife step of the class on given records and a given cell of `out`. */
    void jackknife(const tsd::fj::ExperimentRecords& given_records, int given_T_history, tsd::TRexSDResult& out) {
        run_FDP_hat_jackknife_(given_records, given_T_history, out);
    }

protected:
    void run_FDP_hat_jackknife_(const tsd::fj::ExperimentRecords& run_records, int run_T_history,
                                tsd::TRexSDResult& out) override {
        records   = run_records;
        T_history = run_T_history;
        tsd::TRexSD::run_FDP_hat_jackknife_(run_records, run_T_history, out);
    }
};

/** @brief Mean and standard error of the jackknife by a plain recomputation: every leave-one-out history is
 *         counted anew from the records of the other experiments.
 *
 * @param theta    The estimate from all experiments.
 * @param estimate The estimate of the selected cell as a function of the p x T relative occurrences.
 *
 * @return The mean of the pseudo-values, cut to [0, 1], and their standard deviation over sqrt(K).
 */
template <class Estimate>
std::pair<double, double> plain_jackknife(const tsd::fj::ExperimentRecords& records, std::size_t p, std::size_t T,
                                          double theta, Estimate estimate) {
    const std::size_t K = records.size();
    std::vector<double> pseudo(K);
    double sum = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        Eigen::MatrixXd less =
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(T));
        for (std::size_t other = 0; other < K; ++other) {
            if (other == k) { continue; }
            for (std::size_t t = 0; t < T; ++t) {
                for (const std::size_t j : records[other][t]) {
                    less(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(t)) += 1.0;
                }
            }
        }
        less /= static_cast<double>(K - 1);
        pseudo[k] = static_cast<double>(K) * theta - static_cast<double>(K - 1) * estimate(less);
        sum += pseudo[k];
    }
    const double mean = sum / static_cast<double>(K);
    double ssq = 0.0;
    for (const double f : pseudo) { ssq += (f - mean) * (f - mean); }
    const double se = std::sqrt(ssq / static_cast<double>(K - 1) / static_cast<double>(K));
    return {std::max(0.0, std::min(1.0, mean)), se};
}

/** @brief The cell of the (T, v) search, written out from its rule: among the rows up to the last one with
 *         a feasible level, the feasible cell with the most selected variables, at equal counts the highest
 *         level and then the latest row.
 *
 * @return The stopping time of the cell and the column of its level, (0, -1) without a feasible cell.
 */
std::pair<int, Eigen::Index> cell_by_the_rule(const tsd::TRexSDResult& r, double tFDR) {
    Eigen::Index last_feasible_row = -1;
    for (Eigen::Index t = 0; t < r.FDP_hat_mat.rows(); ++t) {
        if ((r.FDP_hat_mat.row(t).array() <= tFDR).any()) { last_feasible_row = t; }
    }
    int best_T = 0;
    Eigen::Index best_v = -1;
    Eigen::Index best_count = -1;
    for (Eigen::Index t = 0; t <= last_feasible_row; ++t) {
        for (Eigen::Index v = 0; v < r.V.size(); ++v) {
            if (r.FDP_hat_mat(t, v) > tFDR) { continue; }
            const Eigen::Index count = (r.Phi_mat.row(t).array() > r.V(v)).count();
            const bool wins = count > best_count
                              || (count == best_count && (v > best_v || (v == best_v && t + 1 > best_T)));
            if (wins) { best_count = count; best_T = static_cast<int>(t) + 1; best_v = v; }
        }
    }
    return {best_T, best_v};
}

/** @brief A result with what the jackknife step reads, made from records by hand: their relative occurrences
 *         per stopping time, the voting grid of their K experiments, the cell (v_thresh, T) and the dummies.
 */
tsd::TRexSDResult result_of_records(const tsd::fj::ExperimentRecords& records, int p, int T, int num_dummies,
                                    double v_thresh) {
    const int K = static_cast<int>(records.size());
    tsd::TRexSDResult r;
    r.K           = K;
    r.num_dummies = num_dummies;
    r.T_stop      = T;
    r.T_star      = T;
    r.v_thresh    = v_thresh;
    r.V.resize((K + 1) / 2);
    for (int i = 0; i < (K + 1) / 2; ++i) { r.V(i) = double(K + 2 * i) / double(2 * K); }
    const Eigen::MatrixXd counts =
        tsd::fj::occurrence_counts(records, static_cast<std::size_t>(p), static_cast<std::size_t>(T));
    r.Phi_mat = (counts / double(K)).transpose();
    return r;
}

}  // namespace

/** @brief Before a run the cell is 0 and the two numbers of the jackknife are NaN. */
TEST(SDJackknife, NumbersAreNaNBeforeARun) {
    const tsd::TRexSDResult result;
    EXPECT_EQ(result.T_star, 0);
    EXPECT_TRUE(std::isnan(result.mean_FDP_hat));
    EXPECT_TRUE(std::isnan(result.sd_FDP_hat));
}

/**
 * @brief The jackknife step on records made by hand, K = 4 experiments at one stopping time.
 *
 * Variable 0 is active in all four experiments and variable 1 in the first three, with p = 4 and L = 4.
 * At the level 0.5 both are selected, the estimate is 13/32, the pseudo-values are 1/4, 1/4, 1/4 and 7/8,
 * their mean is the estimate (the selection is the set above 0.5, the linear case) and the standard error
 * is 5/32. At the level 0.75 variable 0 alone is selected, the estimate is 9/28, the pseudo-values are
 * 33/140 three times and 15/28, their mean is 87/280 and the standard error 3/40.
 */
TEST(SDJackknife, StepOnRecordsMadeByHand) {
    const tsd::fj::ExperimentRecords records = {{{0, 1}}, {{0, 1}}, {{0, 1}}, {{0}}};
    ProbeSD selector(tsd::TRexSDOptions{});

    tsd::TRexSDResult low = result_of_records(records, 4, 1, 4, 0.5);
    selector.jackknife(records, 1, low);
    Eigen::MatrixXd phi_all(4, 1);
    phi_all << 1.0, 0.75, 0.0, 0.0;
    EXPECT_NEAR(selector.estimate_at_cell(phi_all, low), 13.0 / 32.0, 1e-15);
    EXPECT_NEAR(low.mean_FDP_hat, 13.0 / 32.0, 1e-14);
    EXPECT_NEAR(low.sd_FDP_hat, 5.0 / 32.0, 1e-14);

    tsd::TRexSDResult high = result_of_records(records, 4, 1, 4, 0.75);
    selector.jackknife(records, 1, high);
    EXPECT_NEAR(selector.estimate_at_cell(phi_all, high), 9.0 / 28.0, 1e-15);
    EXPECT_NEAR(high.mean_FDP_hat, 87.0 / 280.0, 1e-14);
    EXPECT_NEAR(high.sd_FDP_hat, 3.0 / 40.0, 1e-14);
}

/**
 * @brief The mean of the pseudo-values is cut to [0, 1], on records made by hand with K = 4 experiments.
 *
 * Above 1: the records of the test before with p = 15 and L = 7 at the level 0.75. The estimate is cut to 1
 * with and without one of the first three experiments and is 13/14 without the last one, so the
 * pseudo-values are 1, 1, 1 and 17/14 with the mean 59/56, and the standard error is 3/56.
 * Below 0: two stopping times, p = 4, L = 7, the level 0.75, which selects variable 1 alone. The estimate
 * is 25/168 and it is 1/48, 25/189, 95/168 and 17/105 without one experiment, so the pseudo-values are
 * 179/336, 25/126, -185/168 and 23/210 with a mean below 0.
 */
TEST(SDJackknife, MeanIsCutToTheUnitInterval) {
    ProbeSD selector(tsd::TRexSDOptions{});

    const tsd::fj::ExperimentRecords above = {{{0, 1}}, {{0, 1}}, {{0, 1}}, {{0}}};
    tsd::TRexSDResult capped = result_of_records(above, 15, 1, 7, 0.75);
    selector.jackknife(above, 1, capped);
    EXPECT_EQ(capped.mean_FDP_hat, 1.0);
    EXPECT_NEAR(capped.sd_FDP_hat, 3.0 / 56.0, 1e-14);

    const tsd::fj::ExperimentRecords below = {
        {{1}, {1, 2}}, {{}, {0, 1, 3}}, {{0, 2, 3}, {0, 1, 2, 3}}, {{}, {0, 1, 2, 3}}};
    tsd::TRexSDResult floored = result_of_records(below, 4, 2, 7, 0.75);
    selector.jackknife(below, 2, floored);
    Eigen::MatrixXd phi_all(4, 2);
    phi_all << 0.25, 0.75,
               0.25, 1.0,
               0.25, 0.75,
               0.25, 0.75;
    EXPECT_NEAR(selector.estimate_at_cell(phi_all, floored), 25.0 / 168.0, 1e-15);
    EXPECT_EQ(floored.mean_FDP_hat, 0.0);

    const std::vector<double> pseudo = {179.0 / 336.0, 25.0 / 126.0, -185.0 / 168.0, 23.0 / 210.0};
    double mean = 0.0;
    for (const double f : pseudo) { mean += f / 4.0; }
    ASSERT_LT(mean, 0.0);
    double ssq = 0.0;
    for (const double f : pseudo) { ssq += (f - mean) * (f - mean); }
    EXPECT_NEAR(floored.sd_FDP_hat, std::sqrt(ssq / 3.0 / 4.0), 1e-14);
}

/**
 * @brief The jackknife of every execution path against the estimator and against a plain recomputation.
 *
 * The records give the relative occurrences of the run, the estimator applied to them gives FDP_hat_mat at
 * the selected cell bit for bit, and the two numbers equal a recomputation that counts every leave-one-out
 * history anew, within 1e-12 because it is compiled apart from the library. With the strong signal five
 * predictors carry the whole response, so a cell below the target exists in every run. A noisy response
 * gives cells with more variables of a partial occurrence, and a run of it without a cell is checked for
 * its zeros.
 */
TEST(SDJackknife, AgreesWithTheEstimatorAndAPlainRecomputationOnEveryPath) {
    SDSignalData strong(kN, kP, 21, 1.0, 0.02);
    SDSignalData noisy(kN, kP, 22, 1.0, 0.5);

    int cells_compared = 0;
    int cells_with_a_positive_error = 0;
    int runs_without_cell = 0;

    // One run: its cell is compared, or it has no cell and reports the zeros
    const auto check_run = [&](SDSignalData& data, const JackknifePath& path, const JackknifeSolver& solver,
                               bool cell_is_sure) {
        ProbeSD selector(jackknife_options(path, solver));
        const tsd::TRexSDResult result = selector.run(data.X, data.y);

        if (result.T_star == 0) {
            EXPECT_FALSE(cell_is_sure);
            EXPECT_EQ(result.selected_var.size(), 0);
            EXPECT_EQ(result.mean_FDP_hat, 0.0);
            EXPECT_EQ(result.sd_FDP_hat, 0.0);
            ++runs_without_cell;
            return;
        }
        const Eigen::Index v_idx = v_index(result);
        ASSERT_GE(v_idx, 0);
        const Eigen::Index row = cell_row(result, path.fixed_T());
        ASSERT_LT(row, result.FDP_hat_mat.rows());

        // The records: one stopping time at a fixed T, else every stopping time of the run
        const std::size_t K = selector.records.size();
        ASSERT_EQ(K, 8U);
        const std::size_t kept = path.fixed_T() ? 1U : static_cast<std::size_t>(result.T_stop);
        for (std::size_t k = 0; k < K; ++k) {
            ASSERT_EQ(selector.records[k].size(), kept) << "experiment " << k;
        }
        ASSERT_EQ(selector.T_history, path.fixed_T() ? 1 : result.T_star);
        const std::size_t p = static_cast<std::size_t>(kP);
        const std::size_t T = static_cast<std::size_t>(selector.T_history);

        // The records give the occurrences of the run at every stopping time that the estimate reads
        Eigen::MatrixXd phi_all = tsd::fj::occurrence_counts(selector.records, p, T);
        phi_all /= static_cast<double>(K);
        for (std::size_t t = 0; t < T; ++t) {
            const Eigen::Index phi_row = path.fixed_T() ? 0 : static_cast<Eigen::Index>(t);
            for (Eigen::Index j = 0; j < phi_all.rows(); ++j) {
                ASSERT_EQ(phi_all(j, static_cast<Eigen::Index>(t)), result.Phi_mat(phi_row, j))
                    << "variable " << j << ", stopping time " << t + 1;
            }
        }

        // The estimator on them is the stored estimate of the selected cell
        const double theta = selector.estimate_at_cell(phi_all, result);
        EXPECT_EQ(theta, result.FDP_hat_mat(row, v_idx));

        const auto estimate = [&](const Eigen::MatrixXd& phi) { return selector.estimate_at_cell(phi, result); };
        const std::pair<double, double> plain = plain_jackknife(selector.records, p, T, theta, estimate);
        EXPECT_NEAR(result.mean_FDP_hat, plain.first, 1e-12);
        EXPECT_NEAR(result.sd_FDP_hat, plain.second, 1e-12);
        ++cells_compared;
        if (result.sd_FDP_hat > 0.0) { ++cells_with_a_positive_error; }
    };

    for (const JackknifePath& path : jackknife_paths()) {
        for (const JackknifeSolver& solver : jackknife_solvers()) {
            {
                SCOPED_TRACE(testing::Message() << "strong signal, " << path.name << ", " << solver.name);
                check_run(strong, path, solver, true);
            }
            SCOPED_TRACE(testing::Message() << "noisy response, " << path.name << ", " << solver.name);
            check_run(noisy, path, solver, false);
        }
    }
    RecordProperty("cells_compared", cells_compared);
    RecordProperty("cells_with_a_positive_error", cells_with_a_positive_error);
    RecordProperty("runs_without_cell", runs_without_cell);
    // 72 runs on each response, and every run of the strong signal has a cell
    EXPECT_EQ(cells_compared + runs_without_cell, 144);
    EXPECT_GE(cells_compared, 72);
}

/** @brief T_star points at the cell that gives the reported selection: the variables whose occurrence in the
 *         row of the cell exceeds v_thresh are the selected ones, the estimate of the cell meets the target,
 *         and on the (T, v) grid the cell is the one that the rule of the search names.
 */
TEST(SDJackknife, TStarPointsAtTheCellOfTheSelection) {
    SDSignalData strong(kN, kP, 21, 1.0, 0.02);
    SDSignalData noisy(kN, kP, 22, 1.0, 0.5);

    for (SDSignalData* data : {&strong, &noisy}) {
        for (const JackknifePath& path : jackknife_paths()) {
            for (const JackknifeSolver& solver : jackknife_solvers()) {
                for (const double tFDR : {0.2, 0.05}) {
                    SCOPED_TRACE(testing::Message() << (data == &strong ? "strong signal, " : "noisy response, ")
                                                    << path.name << ", " << solver.name << ", tFDR " << tFDR);
                    tsd::TRexSDOptions opts = jackknife_options(path, solver);
                    opts.tFDR = tFDR;
                    tsd::TRexSD selector(opts);
                    const tsd::TRexSDResult result = selector.run(data->X, data->y);

                    if (path.fixed_T()) {
                        // One row: the cell is at T_stop, or there is none
                        ASSERT_EQ(result.FDP_hat_mat.rows(), 1);
                        const bool feasible = (result.FDP_hat_mat.row(0).array() <= tFDR).any();
                        EXPECT_EQ(result.T_star, feasible ? result.T_stop : 0);
                    } else {
                        ASSERT_EQ(result.FDP_hat_mat.rows(), result.T_stop);
                        const std::pair<int, Eigen::Index> cell = cell_by_the_rule(result, tFDR);
                        EXPECT_EQ(result.T_star, cell.first);
                        EXPECT_EQ(v_index(result), cell.second);
                        EXPECT_LE(result.T_star, result.T_stop);
                    }
                    if (result.T_star == 0) {
                        EXPECT_EQ(result.selected_var.size(), 0);
                        EXPECT_EQ(result.v_thresh, 1.0);
                        continue;
                    }

                    const Eigen::Index v_idx = v_index(result);
                    ASSERT_GE(v_idx, 0);
                    const Eigen::Index row = cell_row(result, path.fixed_T());
                    ASSERT_LT(row, result.Phi_mat.rows());
                    EXPECT_LE(result.FDP_hat_mat(row, v_idx), tFDR);
                    std::vector<int> from_cell;
                    for (int j = 0; j < kP; ++j) {
                        if (result.Phi_mat(row, j) > result.v_thresh) { from_cell.push_back(j); }
                    }
                    const std::vector<int> selected(result.selected_var.data(),
                                                    result.selected_var.data() + result.selected_var.size());
                    EXPECT_EQ(from_cell, selected);
                }
            }
        }
    }
}

/** @brief A run without a feasible cell: at the target 0 the five predictors of the signal fill every level
 *         in every row with a positive estimate, so T_star is 0, the selection is empty and both numbers
 *         are 0.
 */
TEST(SDJackknife, NoFeasibleCellGivesZero) {
    SDSignalData strong(kN, kP, 21, 1.0, 0.02);

    for (const JackknifePath& path : jackknife_paths()) {
        for (const JackknifeSolver& solver : {jackknife_solvers()[0], jackknife_solvers()[4]}) {
            SCOPED_TRACE(testing::Message() << path.name << ", " << solver.name);
            tsd::TRexSDOptions opts = jackknife_options(path, solver, 10);
            opts.tFDR = 0.0;
            tsd::TRexSD selector(opts);
            const tsd::TRexSDResult result = selector.run(strong.X, strong.y);

            // Some variable is in all K experiments in every row, so no level is empty
            ASSERT_GT(result.Phi_mat.rows(), 0);
            ASSERT_EQ(result.Phi_mat.rowwise().maxCoeff().minCoeff(), 1.0);
            ASSERT_GT(result.FDP_hat_mat.minCoeff(), 0.0);

            EXPECT_EQ(result.T_star, 0);
            EXPECT_EQ(result.selected_var.size(), 0);
            EXPECT_EQ(result.v_thresh, 1.0);
            EXPECT_EQ(result.mean_FDP_hat, 0.0);
            EXPECT_EQ(result.sd_FDP_hat, 0.0);
        }
    }
}

/** @brief An empty selection has the estimate 0, so both numbers are 0. On a response of noise alone and at
 *         the target 1e-12 a cell with a selected variable has an estimate far above the target, so every
 *         run ends without a cell or at an empty one, whatever the dummies are.
 */
TEST(SDJackknife, EmptySelectionGivesZero) {
    SDSignalData noise(kN, kP, 23, 0.0, 1.0);

    int empty_cells = 0;
    for (const JackknifePath& path : jackknife_paths()) {
        for (const JackknifeSolver& solver : {jackknife_solvers()[0], jackknife_solvers()[4]}) {
            SCOPED_TRACE(testing::Message() << path.name << ", " << solver.name);
            tsd::TRexSDOptions opts = jackknife_options(path, solver);
            opts.tFDR = 1e-12;
            opts.max_L_factor = 2;
            tsd::TRexSD selector(opts);
            const tsd::TRexSDResult result = selector.run(noise.X, noise.y);

            EXPECT_EQ(result.selected_var.size(), 0);
            EXPECT_EQ(result.mean_FDP_hat, 0.0);
            EXPECT_EQ(result.sd_FDP_hat, 0.0);
            if (result.T_star > 0) { ++empty_cells; }
        }
    }
    RecordProperty("runs_that_end_at_an_empty_cell", empty_cells);
}

/** @brief The cell and the two numbers are equal bit for bit for one, two and four threads of the K-loop. */
TEST(SDJackknife, NumbersDoNotDependOnTheThreadCount) {
    SDSignalData strong(kN, kP, 21, 1.0, 0.02);

    for (const JackknifePath& path : jackknife_paths()) {
        for (const JackknifeSolver& solver :
             {jackknife_solvers()[0], jackknife_solvers()[2], jackknife_solvers()[4]}) {
            SCOPED_TRACE(testing::Message() << path.name << ", " << solver.name);
            tsd::TRexSDOptions opts = jackknife_options(path, solver, 12);
            opts.n_threads = 1;
            tsd::TRexSD serial(opts);
            const tsd::TRexSDResult reference = serial.run(strong.X, strong.y);
            ASSERT_GT(reference.T_star, 0);
            ASSERT_TRUE(std::isfinite(reference.mean_FDP_hat));
            ASSERT_TRUE(std::isfinite(reference.sd_FDP_hat));

            for (const int threads : {2, 4}) {
                opts.n_threads = threads;
                tsd::TRexSD selector(opts);
                const tsd::TRexSDResult result = selector.run(strong.X, strong.y);
                EXPECT_EQ(result.T_star, reference.T_star) << threads << " threads";
                EXPECT_EQ(result.v_thresh, reference.v_thresh) << threads << " threads";
                EXPECT_EQ(result.mean_FDP_hat, reference.mean_FDP_hat) << threads << " threads";
                EXPECT_EQ(result.sd_FDP_hat, reference.sd_FDP_hat) << threads << " threads";
                EXPECT_TRUE(result.Phi_mat == reference.Phi_mat) << threads << " threads";
                EXPECT_TRUE(result.FDP_hat_mat == reference.FDP_hat_mat) << threads << " threads";
            }
        }
    }
}

/** @brief The mean lies in [0, 1] and the standard error is finite and not negative, on every path and for
 *         an even, an odd and the smallest number of experiments.
 */
TEST(SDJackknife, MeanLiesInTheUnitIntervalAndTheErrorIsNotNegative) {
    SDSignalData strong(kN, kP, 21, 1.0, 0.02);
    SDSignalData noisy(kN, kP, 22, 1.0, 0.5);

    for (SDSignalData* data : {&strong, &noisy}) {
        for (const JackknifePath& path : jackknife_paths()) {
            for (const int K : {2, 9, 20}) {
                for (const double tFDR : {0.05, 0.2, 0.5}) {
                    SCOPED_TRACE(testing::Message() << (data == &strong ? "strong signal, " : "noisy response, ")
                                                    << path.name << ", K " << K << ", tFDR " << tFDR);
                    tsd::TRexSDOptions opts = jackknife_options(path, jackknife_solvers()[0], K);
                    opts.tFDR = tFDR;
                    tsd::TRexSD selector(opts);
                    const tsd::TRexSDResult result = selector.run(data->X, data->y);

                    EXPECT_TRUE(std::isfinite(result.mean_FDP_hat));
                    EXPECT_TRUE(std::isfinite(result.sd_FDP_hat));
                    EXPECT_GE(result.mean_FDP_hat, 0.0);
                    EXPECT_LE(result.mean_FDP_hat, 1.0);
                    EXPECT_GE(result.sd_FDP_hat, 0.0);
                }
            }
        }
    }
}

}  // namespace trex::test::tsolvers::sd
