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
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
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

}  // namespace trex::test::tsolvers::sd
