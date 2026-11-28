// ========================================================================================
// test_tsolvers_execution.cpp
// ========================================================================================
/**
 * @file test_tsolvers_execution.cpp
 *
 * @brief Unit tests verifying core execution path integrity (bounds checking, monotonicity)
 *        for TSolverBase via the concrete proxy TSolverLARS.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_stagewise.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet_aug.hpp>
#include <tsolvers/ad/linear_model/afs_based/tsolver_afs.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_acgp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_ncgmp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_mp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_omp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_gp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_ools.hpp>

// utils includes
#include <utils/datageneration/utils_datagen.hpp>
#include <utils/eval_metrics/utils_eval_cdiagnostics.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::tsolvers::ad::linear_model {

using namespace trex::tsolvers::ad::linear_model::lars_based;
using namespace trex::utils::datageneration::datagen;

// ========================================================================================

class TSolverExecutionTest : public ::testing::Test {
protected:
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;

    void SetUp() override {
        // Use datagen utilities to get well-conditioned design matrices
        SyntheticData data(
            200, 50, 50,
            {0, 10, 20},
            {5.0, -3.0, 2.0},
            1.0, 42, -1, -1,
            predictor_policy::Normal(),
            dummygen::DummyDistribution::normal(),
            noisegen::noise_policy::Normal()
        );

        X = data.get_X();
        D = data.get_D();
        y = data.get_y();
    }
};

// ========================================================================================

/** @brief Test to validate that the solver properly respects early T_stop halting constraints. */
TEST_F(TSolverExecutionTest, ExecuteEarlyStoppingAtTStop) {
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TSolverLARS solver(X_map, D_map, y_map);

    // Goal: Stop when 4 dummy variables have entered the active set.
    int T_stop = 4;
    solver.execute_step(T_stop, true);

    // It should have executed some steps...
    EXPECT_GT(solver.get_num_steps(), 0);

    // Check dummy capacity actively constrained to exactly what we requested
    auto active_dummies = solver.get_active_dummy_indices();
    EXPECT_EQ(active_dummies.size(), T_stop);
}


/** @brief Test to ensure the residual sum of squares shrinks monotonically along the inclusion path. */
TEST_F(TSolverExecutionTest, MonotonicRSSDecrease) {
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TSolverLARS solver(X_map, D_map, y_map);

    // Execute multiple steps
    solver.execute_step(10, true);

    const auto& rss_path = solver.get_rss();
    EXPECT_FALSE(rss_path.empty());

    // RSS should strictly decrease (or at least remain non-increasing) over successful
    // variable inclusions
    for (std::size_t i = 1; i < rss_path.size(); ++i) {
        // We use EXPECT_LE due to minor precision limits on edge updates
        EXPECT_LE(rss_path[i], rss_path[i-1] + 1e-12);
    }
}

/** @brief MP and GP must re-select atoms (their defining difference from
 *         OMP): on a full path, some atom is picked in more than one step,
 *         while the active set keeps each index exactly once. */
TEST_F(TSolverExecutionTest, MPAndGPReSelectAtoms) {
    using trex::tsolvers::ad::linear_model::omp_based::TSolverMP;
    using trex::tsolvers::ad::linear_model::omp_based::TSolverGP;

    auto max_selection_count = [this](auto make_solver) {
        Eigen::MatrixXd Xc = X, Dc = D;
        Eigen::VectorXd yc = y;
        Eigen::Map<Eigen::MatrixXd> X_map(Xc.data(), Xc.rows(), Xc.cols());
        Eigen::Map<Eigen::MatrixXd> D_map(Dc.data(), Dc.rows(), Dc.cols());
        Eigen::Map<Eigen::VectorXd> y_map(yc.data(), yc.size());
        auto solver = make_solver(X_map, D_map, y_map);
        solver.execute_step(0, false); // full path

        std::map<int, int> counts;
        for (const auto& step : solver.get_actions()) {
            for (int a : step) {
                if (a > 0) { counts[a]++; } // Additions are positive 1-based indices
            }
        }
        int max_count = 0;
        for (const auto& [idx, c] : counts) { max_count = std::max(max_count, c); }

        // Active set holds each index exactly once despite repeated picks
        std::set<std::size_t> unique_actives(solver.get_actives().begin(),
                                             solver.get_actives().end());
        EXPECT_EQ(unique_actives.size(), solver.get_actives().size());
        return max_count;
    };

    int mp_max = max_selection_count([](auto& Xm, auto& Dm, auto& ym) {
        return TSolverMP(Xm, Dm, ym);
    });
    EXPECT_GE(mp_max, 2) << "MP never re-selected an atom on a full path";

    int gp_max = max_selection_count([](auto& Xm, auto& Dm, auto& ym) {
        return TSolverGP(Xm, Dm, ym);
    });
    EXPECT_GE(gp_max, 2) << "GP never re-selected an atom on a full path";
}


/** @brief Pin the documented equivalence (Locatello et al. 2017, Alg. 4): for
 *         the least-squares objective (L = 1), NCGMP-LineSearch is exactly
 *         T-MP and NCGMP-FullyCorrective is exactly T-OMP. */
TEST_F(TSolverExecutionTest, NCGMPVariantsMatchMPAndOMP) {
    using trex::tsolvers::ad::linear_model::omp_based::TSolverMP;
    using trex::tsolvers::ad::linear_model::omp_based::TSolverOMP;
    using trex::tsolvers::ad::linear_model::omp_based::TSolverNCGMP;
    using trex::tsolvers::ad::linear_model::omp_based::NCGMPVariant;

    auto fit = [this](auto make_solver) {
        Eigen::MatrixXd Xc = X, Dc = D;
        Eigen::VectorXd yc = y;
        Eigen::Map<Eigen::MatrixXd> X_map(Xc.data(), Xc.rows(), Xc.cols());
        Eigen::Map<Eigen::MatrixXd> D_map(Dc.data(), Dc.rows(), Dc.cols());
        Eigen::Map<Eigen::VectorXd> y_map(yc.data(), yc.size());
        auto solver = make_solver(X_map, D_map, y_map);
        solver.execute_step(4, true);
        return solver.get_beta_path().dense();
    };

    Eigen::MatrixXd mp_path = fit([](auto& Xm, auto& Dm, auto& ym) {
        return TSolverMP(Xm, Dm, ym);
    });
    Eigen::MatrixXd ncg_ls_path = fit([](auto& Xm, auto& Dm, auto& ym) {
        return TSolverNCGMP(Xm, Dm, ym);
    });
    ASSERT_EQ(mp_path.cols(), ncg_ls_path.cols());
    EXPECT_TRUE(mp_path.isApprox(ncg_ls_path, 1e-12))
        << "max abs diff: " << (mp_path - ncg_ls_path).cwiseAbs().maxCoeff();

    Eigen::MatrixXd omp_path = fit([](auto& Xm, auto& Dm, auto& ym) {
        return TSolverOMP(Xm, Dm, ym);
    });
    Eigen::MatrixXd ncg_fc_path = fit([](auto& Xm, auto& Dm, auto& ym) {
        return TSolverNCGMP(Xm, Dm, ym,
            trex::tsolvers::ad::TSolverOptions{.ncgmp_variant = NCGMPVariant::FULLY_CORRECTIVE});
    });
    ASSERT_EQ(omp_path.cols(), ncg_fc_path.cols());
    EXPECT_TRUE(omp_path.isApprox(ncg_fc_path, 1e-12))
        << "max abs diff: " << (omp_path - ncg_fc_path).cwiseAbs().maxCoeff();

    // Full paths: the stopping rules agree as well (active-set cap and step
    // limit of T-MP / T-OMP), so both variants end where their reference does
    auto full = [this](auto make_solver) {
        Eigen::MatrixXd Xc = X, Dc = D;
        Eigen::VectorXd yc = y;
        Eigen::Map<Eigen::MatrixXd> X_map(Xc.data(), Xc.rows(), Xc.cols());
        Eigen::Map<Eigen::MatrixXd> D_map(Dc.data(), Dc.rows(), Dc.cols());
        Eigen::Map<Eigen::VectorXd> y_map(yc.data(), yc.size());
        auto solver = make_solver(X_map, D_map, y_map);
        solver.execute_step(0, false);
        return std::make_pair(solver.get_actions(), solver.get_beta_path().dense());
    };
    const auto [mp_actions, mp_full] = full([](auto& Xm, auto& Dm, auto& ym) {
        return TSolverMP(Xm, Dm, ym);
    });
    const auto [ls_actions, ls_full] = full([](auto& Xm, auto& Dm, auto& ym) {
        return TSolverNCGMP(Xm, Dm, ym);
    });
    EXPECT_EQ(mp_actions, ls_actions);
    ASSERT_EQ(mp_full.cols(), ls_full.cols());
    EXPECT_TRUE(mp_full.isApprox(ls_full, 1e-12))
        << "max abs diff: " << (mp_full - ls_full).cwiseAbs().maxCoeff();

    const auto [omp_actions, omp_full] = full([](auto& Xm, auto& Dm, auto& ym) {
        return TSolverOMP(Xm, Dm, ym);
    });
    const auto [fc_actions, fc_full] = full([](auto& Xm, auto& Dm, auto& ym) {
        return TSolverNCGMP(Xm, Dm, ym,
            trex::tsolvers::ad::TSolverOptions{.ncgmp_variant = NCGMPVariant::FULLY_CORRECTIVE});
    });
    EXPECT_EQ(omp_actions, fc_actions);
    ASSERT_EQ(omp_full.cols(), fc_full.cols());
    EXPECT_TRUE(omp_full.isApprox(fc_full, 1e-12))
        << "max abs diff: " << (omp_full - fc_full).cwiseAbs().maxCoeff();
}


/** @brief Coverage for the Fully Corrective (OMP) variant of TNCGMP, which the
 *         typed suite does not reach (its factory hardcodes LineSearch). Also
 *         asserts the actions/diagnostics alignment invariant that collinear
 *         rejections must not break. */
TEST_F(TSolverExecutionTest, TNCGMPFullyCorrectiveExecutesAndStaysAligned) {
    using trex::tsolvers::ad::linear_model::omp_based::TSolverNCGMP;
    using trex::tsolvers::ad::linear_model::omp_based::NCGMPVariant;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TSolverNCGMP solver(X_map, D_map, y_map,
        trex::tsolvers::ad::TSolverOptions{.ncgmp_variant = NCGMPVariant::FULLY_CORRECTIVE});
    solver.execute_step(4, true);

    EXPECT_GT(solver.get_num_steps(), 0u);
    EXPECT_EQ(solver.get_active_dummy_indices().size(), 4u);

    // One actions entry per recorded step, aligned with the diagnostics arrays
    EXPECT_EQ(solver.get_actions().size(), solver.get_num_steps());
    EXPECT_EQ(solver.get_actions().size(), solver.get_rss().size() - 1);
    EXPECT_EQ(solver.get_rss().size(), solver.get_dof().size());

    // Fully corrective refits must decrease RSS monotonically
    const auto& rss = solver.get_rss();
    for (std::size_t i = 1; i < rss.size(); ++i) {
        EXPECT_LE(rss[i], rss[i - 1] + 1e-12);
    }
}


/** @brief Regression test: execute_step() with defaults (T_stop=0, early_stop=true)
 *         must compute the full solution path as documented — historically it was
 *         a silent no-op because the loop guard treated T_stop=0 as "zero dummies
 *         allowed". T_stop=0 now means "no dummy limit". */
TEST_F(TSolverExecutionTest, DefaultExecuteStepComputesFullPath) {
    auto X2 = X; auto D2 = D; auto y2 = y;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TSolverLARS by_default(X_map, D_map, y_map);
    by_default.execute_step(); // T_stop = 0, early_stop = true

    Eigen::Map<Eigen::MatrixXd> X_map2(X2.data(), X2.rows(), X2.cols());
    Eigen::Map<Eigen::MatrixXd> D_map2(D2.data(), D2.rows(), D2.cols());
    Eigen::Map<Eigen::VectorXd> y_map2(y2.data(), y2.size());

    TSolverLARS explicit_full(X_map2, D_map2, y_map2);
    explicit_full.execute_step(0, false); // documented full-path form

    EXPECT_GT(by_default.get_num_steps(), 0u);
    EXPECT_EQ(by_default.get_num_steps(), explicit_full.get_num_steps());
    EXPECT_EQ(by_default.get_actions(), explicit_full.get_actions());
}


/** @brief Pin T-LASSO cycling behavior: zero-crossing drops must keep the
 *         lambda sequence monotone, zero the dropped coefficient at the drop
 *         step, and keep the actions/diagnostics arrays aligned. */
TEST_F(TSolverExecutionTest, LassoZeroCrossingDropsBehaveConsistently) {
    std::srand(3);

    // Strongly correlated predictors with opposing effects provoke
    // coefficient sign changes and hence LASSO drops.
    Eigen::MatrixXd Xc = Eigen::MatrixXd::Random(200, 20);
    Xc.col(1) = 0.95 * Xc.col(0) + 0.05 * Xc.col(1);
    Xc.col(2) = 0.90 * Xc.col(0) + 0.10 * Xc.col(2);
    Eigen::MatrixXd Dc = Eigen::MatrixXd::Random(200, 20);
    Eigen::VectorXd yc = 5.0 * Xc.col(0) - 4.0 * Xc.col(1) + 2.0 * Xc.col(2)
                         + 0.1 * Eigen::VectorXd::Random(200);

    Eigen::Map<Eigen::MatrixXd> X_map(Xc.data(), Xc.rows(), Xc.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(Dc.data(), Dc.rows(), Dc.cols());
    Eigen::Map<Eigen::VectorXd> y_map(yc.data(), yc.size());

    TSolverLASSO solver(X_map, D_map, y_map);
    solver.execute_step(0, false); // full path

    // The design must actually trigger drops, otherwise this test is vacuous.
    ASSERT_GT(solver.get_num_removals(), 0u);

    // Max correlation must be non-increasing along the path
    const auto& lambda = solver.get_lambda();
    for (std::size_t k = 1; k < lambda.size(); ++k) {
        EXPECT_LE(lambda[k], lambda[k - 1] + 1e-8) << "lambda jumped upward at step " << k;
    }

    // One actions entry per recorded step
    const auto& actions = solver.get_actions();
    EXPECT_EQ(actions.size(), solver.get_rss().size() - 1);

    // Every drop must zero the coefficient at its step (beta column k+1).
    // Actions are 1-based signed indices; decode drops with -a - 1.
    Eigen::MatrixXd path = solver.get_beta_path().dense();
    for (std::size_t k = 0; k < actions.size(); ++k) {
        for (int a : actions[k]) {
            if (a < 0) {
                EXPECT_EQ(path(static_cast<Eigen::Index>(-a) - 1,
                                static_cast<Eigen::Index>(k + 1)), 0.0)
                    << "dropped variable " << (-a - 1)
                    << " has nonzero beta at step " << k + 1;
            }
        }
    }
}


/** @brief Regression test: NNLS drops in T-Stagewise must refresh the dropped
 *         variable's correlation entry. A stale (inflated) entry re-enters
 *         find_tied_max_correlations and shows up as an upward jump in the lambda
 *         (max correlation) sequence, which must be non-increasing. */
TEST_F(TSolverExecutionTest, StagewiseNNLSDropKeepsLambdaMonotone) {
    std::srand(7);

    // Strongly correlated predictors with opposing effects provoke
    // direction-sign violations and hence NNLS removals.
    Eigen::MatrixXd Xc = Eigen::MatrixXd::Random(200, 20);
    Xc.col(1) = 0.95 * Xc.col(0) + 0.05 * Xc.col(1);
    Xc.col(2) = 0.90 * Xc.col(0) + 0.10 * Xc.col(2);
    Eigen::MatrixXd Dc = Eigen::MatrixXd::Random(200, 20);
    Eigen::VectorXd yc = 5.0 * Xc.col(0) - 4.0 * Xc.col(1) + 2.0 * Xc.col(2)
                         + 0.1 * Eigen::VectorXd::Random(200);

    Eigen::Map<Eigen::MatrixXd> X_map(Xc.data(), Xc.rows(), Xc.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(Dc.data(), Dc.rows(), Dc.cols());
    Eigen::Map<Eigen::VectorXd> y_map(yc.data(), yc.size());

    TSolverStagewise solver(X_map, D_map, y_map);
    solver.execute_step(0, false); // full path

    // The design must actually trigger NNLS removals, otherwise this test is vacuous.
    EXPECT_GT(solver.get_num_removals(), 0u);

    // Max correlation must be non-increasing along the path.
    const auto& lambda = solver.get_lambda();
    ASSERT_FALSE(lambda.empty());
    for (std::size_t k = 1; k < lambda.size(); ++k) {
        EXPECT_LE(lambda[k], lambda[k - 1] + 1e-8) << "lambda jumped upward at step " << k;
    }
}


/** @brief The native pathwise TIENET and the row-augmented TIENETAug solve
 *  the same IEN problem (both standardize the data blocks before the group
 *  penalty enters, and neither re-normalizes the penalty rows), so with
 *  identical inputs the two must walk the identical solution path. */
TEST_F(TSolverExecutionTest, TIENETNativeMatchesAugmentedPath) {
    // 10 contiguous groups of 5; the single dummy layer (L = p = 50) shares
    // the group of its originating variable, per the T-Rex+GVS convention.
    Eigen::VectorXi groups(X.cols());
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        groups(j) = static_cast<int>(j / 5);
    }

    for (double lambda2 : {0.5, 2.0}) {
        // Native solver normalizes in place -> give it its own copies.
        Eigen::MatrixXd Xn = X, Dn = D;
        Eigen::VectorXd yn = y;
        Eigen::Map<Eigen::MatrixXd> Xn_map(Xn.data(), Xn.rows(), Xn.cols());
        Eigen::Map<Eigen::MatrixXd> Dn_map(Dn.data(), Dn.rows(), Dn.cols());
        Eigen::Map<Eigen::VectorXd> yn_map(yn.data(), yn.size());
        TSolverIENET native(Xn_map, Dn_map, yn_map, groups, trex::tsolvers::ad::TSolverOptions{.lambda2 = lambda2});
        native.execute_step(5, true);

        Eigen::MatrixXd Xa = X, Da = D;
        Eigen::VectorXd ya = y;
        Eigen::Map<Eigen::MatrixXd> Xa_map(Xa.data(), Xa.rows(), Xa.cols());
        Eigen::Map<Eigen::MatrixXd> Da_map(Da.data(), Da.rows(), Da.cols());
        Eigen::Map<Eigen::VectorXd> ya_map(ya.data(), ya.size());
        TSolverIENETAug aug(Xa_map, Da_map, ya_map, groups, trex::tsolvers::ad::TSolverOptions{.lambda2 = lambda2});
        aug.execute_step(5, true);

        // Identical step-by-step action sequences (adds and drops).
        EXPECT_EQ(native.get_actions(), aug.get_actions())
            << "native and augmented IEN paths diverged at lambda2 = "
            << lambda2;
        EXPECT_EQ(native.get_actives(), aug.get_actives());
        EXPECT_EQ(native.get_active_dummy_indices().size(),
                  aug.get_active_dummy_indices().size());
        // The wrapper counts the intercept although its inner solver runs
        // intercept-free on the augmented system
        EXPECT_EQ(native.get_dof(), aug.get_dof());
    }
}


/** @brief lambda2 == 0 collapses the native TIENET exactly to T-LASSO. */
TEST_F(TSolverExecutionTest, TIENETLambda2ZeroReducesToTLASSO) {
    Eigen::VectorXi groups(X.cols());
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        groups(j) = static_cast<int>(j / 5);
    }

    Eigen::MatrixXd Xi = X, Di = D;
    Eigen::VectorXd yi = y;
    Eigen::Map<Eigen::MatrixXd> Xi_map(Xi.data(), Xi.rows(), Xi.cols());
    Eigen::Map<Eigen::MatrixXd> Di_map(Di.data(), Di.rows(), Di.cols());
    Eigen::Map<Eigen::VectorXd> yi_map(yi.data(), yi.size());
    TSolverIENET ien(Xi_map, Di_map, yi_map, groups,
                      trex::tsolvers::ad::TSolverOptions{.lambda2 = 0.0});
    ien.execute_step(5, true);

    Eigen::MatrixXd Xl = X, Dl = D;
    Eigen::VectorXd yl = y;
    Eigen::Map<Eigen::MatrixXd> Xl_map(Xl.data(), Xl.rows(), Xl.cols());
    Eigen::Map<Eigen::MatrixXd> Dl_map(Dl.data(), Dl.rows(), Dl.cols());
    Eigen::Map<Eigen::VectorXd> yl_map(yl.data(), yl.size());
    TSolverLASSO lasso(Xl_map, Dl_map, yl_map);
    lasso.execute_step(5, true);

    EXPECT_EQ(ien.get_actions(), lasso.get_actions());
    auto beta_ien   = ien.get_beta(-1);
    auto beta_lasso = lasso.get_beta(-1);
    EXPECT_TRUE(beta_ien.isApprox(beta_lasso, 1e-10));
}

// ========================================================================================
/**
 * @brief T-OLS with the selection score recomputed from scratch at every step:
 *        h_j = X_A^T x_j and one triangular solve per candidate, the direct
 *        form of ||P_perp x_j||^2 = ||x_j||^2 - ||R^{-T} h_j||^2.
 */
class TOOLSFromScratch : public trex::tsolvers::ad::linear_model::omp_based::TSolverOOLS {
public:
    using TSolverOOLS::TSolverOOLS;

protected:
    std::pair<double, std::vector<std::size_t>> find_tied_max_correlations() const override {
        double Cmax = 0.0;
        std::vector<std::size_t> tied;
        if (inactives_.empty()) return {Cmax, tied};

        const auto m = static_cast<Eigen::Index>(actives_.size());
        for (std::size_t j : inactives_) {
            const double corr = correlations_(static_cast<Eigen::Index>(j));
            double score;
            if (m == 0) {
                const double nrm = get_column(j).norm();
                score = (nrm > eps_) ? std::abs(corr) / nrm : -1.0;
            } else {
                Eigen::VectorXd hj(m);
                for (Eigen::Index k = 0; k < m; ++k) {
                    hj(k) = get_column(actives_[static_cast<std::size_t>(k)]).dot(get_column(j));
                }
                const Eigen::VectorXd w = backsolve_T(R_, hj);
                const double orth_sq = get_column(j).squaredNorm() - w.squaredNorm();
                score = (orth_sq < eps_) ? -1.0 : std::abs(corr) / std::sqrt(orth_sq);
            }
            if (score > Cmax + eps_) {
                Cmax = score;
                tied.clear();
                tied.push_back(j);
            } else if (score >= Cmax - eps_ && score > 0.0) {
                tied.push_back(j);
            }
        }
        return {Cmax, tied};
    }
};

/**
 * @brief T-OLS downdates the projected candidate norms by (q^T x_j)^2 per new
 *        active position instead of re-projecting every candidate: the path
 *        (actions and coefficients, bit for bit) must match the from-scratch
 *        score on centered designs run to the n - 1 row bound.
 */
TEST(TOOLSScoring, DowndatedNormsMatchFromScratchProjection) {
    using trex::tsolvers::ad::TSolverOptions;
    using trex::tsolvers::ad::linear_model::omp_based::TSolverOOLS;

    constexpr Eigen::Index n = 60, p = 120, L = 120;
    for (int seed : {1, 2, 3, 4, 5}) {
        SyntheticData data(n, p, L, {3, 17, 41, 77, 101}, {3.0, -2.0, 2.0, -3.0, 2.5},
                           10.0, seed, -1, -1, predictor_policy::Normal(),
                           dummygen::DummyDistribution::normal(), noisegen::noise_policy::Normal());
        Eigen::MatrixXd Xs = data.get_X();
        Eigen::MatrixXd Ds = data.get_D();
        Eigen::VectorXd ys = data.get_y();

        // Caller-side centering and unit-L2 scaling; the solvers are readers
        auto center_scale = [](Eigen::MatrixXd& M) {
            M.rowwise() -= M.colwise().mean();
            M.array().rowwise() /= M.colwise().norm().array();
        };
        center_scale(Xs);
        center_scale(Ds);
        ys.array() -= ys.mean();

        Eigen::Map<Eigen::MatrixXd> X_map(Xs.data(), n, p);
        Eigen::Map<Eigen::MatrixXd> D_map(Ds.data(), n, L);
        Eigen::Map<Eigen::VectorXd> y_map(ys.data(), n);

        const TSolverOptions opts{.normalize = false, .intercept = false, .precentered = true,
                                 .tie_seed = seed};
        TSolverOOLS downdated(X_map, D_map, y_map, opts);
        TOOLSFromScratch reference(X_map, D_map, y_map, opts);
        for (std::size_t T : {1, 5, 20, 120}) {  // warm starts through a T grid
            downdated.execute_step(T, true);
            reference.execute_step(T, true);
        }

        EXPECT_EQ(downdated.get_actions(), reference.get_actions()) << "seed " << seed;
        const auto pd = downdated.get_beta_path();
        const auto pr = reference.get_beta_path();
        ASSERT_EQ(pd.steps.size(), pr.steps.size()) << "seed " << seed;
        for (std::size_t s = 0; s < pd.steps.size(); ++s) {
            EXPECT_EQ(pd.steps[s].idx, pr.steps[s].idx) << "seed " << seed << ", step " << s;
            EXPECT_EQ(pd.steps[s].val, pr.steps[s].val) << "seed " << seed << ", step " << s;
        }
        // The paths run into the row bound of the centered design
        EXPECT_EQ(downdated.get_num_actives(), static_cast<std::size_t>(n - 1)) << "seed " << seed;
    }
}

/**
 * @brief T-Stagewise keeps the coefficient of a variable its NNLS reduction
 *        removes from the active set: cdiagnostics::selected_variables() reads
 *        the selection from the coefficient path, so it covers those frozen
 *        variables, while the active set does not.
 */
TEST(TStagewiseSelection, FrozenCoefficientsAreSelected) {
    namespace cdiag = trex::utils::eval::cdiagnostics;
    constexpr Eigen::Index n = 60, p = 60, L = 60;
    int runs_with_frozen = 0;
    for (int seed = 1; seed <= 10; ++seed) {
        SyntheticData data(n, p, L, {2, 11, 23, 37, 49}, {3.0, -2.0, 2.0, -3.0, 2.5}, 10.0, seed,
                           -1, -1, predictor_policy::Normal(), dummygen::DummyDistribution::normal(),
                           noisegen::noise_policy::Normal());
        Eigen::MatrixXd Xs = data.get_X(), Ds = data.get_D();
        Eigen::VectorXd ys = data.get_y();
        Eigen::Map<Eigen::MatrixXd> X_map(Xs.data(), n, p), D_map(Ds.data(), n, L);
        Eigen::Map<Eigen::VectorXd> y_map(ys.data(), n);
        TSolverStagewise solver(X_map, D_map, y_map, trex::tsolvers::ad::TSolverOptions{.tie_seed = seed});
        solver.execute_step(10, true);

        const auto sel = cdiag::selected_variables(solver);
        const auto path = solver.get_beta_path();
        const auto& last = path.steps.back();
        std::size_t support = 0;
        for (double v : last.val) { support += std::abs(v) > std::numeric_limits<double>::epsilon(); }
        EXPECT_EQ(sel.predictors.size() + sel.dummies.size(), support) << "seed " << seed;
        const auto& actives = solver.get_actives();
        for (std::size_t j : sel.frozen) {
            EXPECT_EQ(std::find(actives.begin(), actives.end(), j), actives.end()) << "seed " << seed;
        }
        EXPECT_EQ(sel.predictors.size() + sel.dummies.size(),
                  solver.get_num_actives() + sel.frozen.size()) << "seed " << seed;
        runs_with_frozen += sel.frozen.empty() ? 0 : 1;
    }
    EXPECT_GT(runs_with_frozen, 0) << "no T-Stagewise run froze a coefficient";
}

/**
 * @brief A variable the NNLS reduction removes within a step is no candidate
 *        for that step's move: it still sits at the level it just left, so its
 *        step root is rounding noise. Without the exclusion a noise root above
 *        eps gives a near-zero step, re-entry and removal again, and the path
 *        depends on the rounding of the build (BLAS against no BLAS). With it,
 *        every step lowers the active level by a visible fraction.
 */
TEST(TStagewiseSelection, NoRoundingNoiseStepsAfterNNLSRemoval) {
    constexpr Eigen::Index n = 50, p = 300, L = 300;
    int runs_with_removals = 0;
    for (int seed = 1; seed <= 10; ++seed) {
        SyntheticData data(n, p, L, {2, 11, 23, 37, 49, 60, 71, 83, 97, 110}, std::vector<double>(10, 3.0),
                           90.0, seed, -1, -1, predictor_policy::Normal(), dummygen::DummyDistribution::normal(),
                           noisegen::noise_policy::Normal());
        Eigen::MatrixXd Xs = data.get_X(), Ds = data.get_D();
        Eigen::VectorXd ys = data.get_y();
        Eigen::Map<Eigen::MatrixXd> X_map(Xs.data(), n, p), D_map(Ds.data(), n, L);
        Eigen::Map<Eigen::VectorXd> y_map(ys.data(), n);
        TSolverStagewise solver(X_map, D_map, y_map, trex::tsolvers::ad::TSolverOptions{.tie_seed = seed});
        solver.execute_step(10, true);

        const auto& lambda = solver.get_lambda();
        for (std::size_t s = 1; s < lambda.size(); ++s) {
            EXPECT_GT((lambda[s - 1] - lambda[s]) / lambda[s - 1], 1e-12) << "seed " << seed << ", step " << s;
        }
        bool removed = false;
        for (const auto& step : solver.get_actions()) {
            removed = removed || std::any_of(step.begin(), step.end(), [](int a) { return a < 0; });
        }
        runs_with_removals += removed;
    }
    EXPECT_GT(runs_with_removals, 0) << "no T-Stagewise run removed a variable";
}

/**
 * @brief T counts the dummies of the support: a dummy the NNLS reduction
 *        removes keeps its frozen coefficient and stays selected, so it keeps
 *        counting toward T_stop, and a frozen dummy that re-enters is not
 *        counted twice. The path therefore stops at the first step whose
 *        support holds T_stop dummies, the step the T-Rex runner maps to
 *        t = T_stop; counting the active dummies only ran the path on past
 *        that step whenever a dummy had been removed.
 */
TEST(TStagewiseSelection, FrozenDummiesCountTowardT) {
    constexpr Eigen::Index n = 60, p = 60, L = 60;
    constexpr std::size_t T_stop = 10;
    const double eps = std::numeric_limits<double>::epsilon();
    int runs_with_frozen_dummies = 0;
    for (int seed = 1; seed <= 20; ++seed) {
        SyntheticData data(n, p, L, {2, 11, 23, 37, 49}, {3.0, -2.0, 2.0, -3.0, 2.5}, 10.0, seed,
                           -1, -1, predictor_policy::Normal(), dummygen::DummyDistribution::normal(),
                           noisegen::noise_policy::Normal());
        Eigen::MatrixXd Xs = data.get_X(), Ds = data.get_D();
        Eigen::VectorXd ys = data.get_y();
        Eigen::Map<Eigen::MatrixXd> X_map(Xs.data(), n, p), D_map(Ds.data(), n, L);
        Eigen::Map<Eigen::VectorXd> y_map(ys.data(), n);
        TSolverStagewise solver(X_map, D_map, y_map, trex::tsolvers::ad::TSolverOptions{.tie_seed = seed});
        solver.execute_step(T_stop, true);

        const auto path = solver.get_beta_path();
        const auto dummies_in_support = [&](const auto& st) {
            std::size_t count = 0;
            for (std::size_t k = 0; k < st.idx.size(); ++k) {
                count += (st.idx[k] >= static_cast<std::size_t>(p) && std::abs(st.val[k]) > eps);
            }
            return count;
        };
        ASSERT_GE(path.steps.size(), 2u) << "seed " << seed;
        const std::size_t last = path.steps.size() - 1;
        EXPECT_GE(dummies_in_support(path.steps[last]), T_stop) << "seed " << seed;
        EXPECT_LT(dummies_in_support(path.steps[last - 1]), T_stop) << "seed " << seed;

        const auto& actives = solver.get_actives();
        const auto& st = path.steps[last];
        for (std::size_t k = 0; k < st.idx.size(); ++k) {
            const bool frozen_dummy = st.idx[k] >= static_cast<std::size_t>(p) && std::abs(st.val[k]) > eps &&
                                      std::find(actives.begin(), actives.end(), st.idx[k]) == actives.end();
            if (frozen_dummy) { ++runs_with_frozen_dummies; break; }
        }
    }
    EXPECT_GT(runs_with_frozen_dummies, 0) << "no run removed a dummy with a frozen coefficient";
}


/**
 * @brief The tie seed reaches the inner solver of the augmented wrappers on
 *        every path: set_tie_seed() through a TSolverBase pointer (the R
 *        binding's path, virtual) and TSolverOptions::tie_seed at construction
 *        give the pruned dummy tie the same outcome as set_tie_seed() on the
 *        concrete type. Two bitwise identical dummies enter together at the
 *        first step with a budget of one, and prune_tied_dummies draws the
 *        survivor from the tie-break engine.
 */
TEST(TieSeedDispatch, AugmentedWrappersForwardThroughBasePointer) {
    using trex::tsolvers::ad::TSolverOptions;
    using trex::tsolvers::ad::TSolverBase;
    constexpr Eigen::Index n = 40, p = 10, L = 10;
    std::mt19937 gen(3);
    std::normal_distribution<double> dist(0.0, 1.0);
    const auto draw = [&](Eigen::Index r, Eigen::Index c) {
        return Eigen::MatrixXd::NullaryExpr(r, c, [&](Eigen::Index, Eigen::Index) { return dist(gen); });
    };
    Eigen::MatrixXd X = draw(n, p), D = draw(n, L);
    D.col(1) = D.col(0);
    Eigen::VectorXd y = 3.0 * D.col(0) + 0.1 * draw(n, 1).col(0);
    // Caller-side centering and unit-L2 scaling; the solvers are readers
    const auto center_scale = [](Eigen::MatrixXd& M) {
        M.rowwise() -= M.colwise().mean();
        M.array().rowwise() /= M.colwise().norm().array();
    };
    center_scale(X);
    center_scale(D);
    y.array() -= y.mean();
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p), D_map(D.data(), n, L);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);
    const TSolverOptions opts{.normalize = false, .intercept = false, .precentered = true, .lambda2 = 0.5};
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) { groups(j) = static_cast<int>(j / 5); }

    // The surviving dummy (p or p + 1) after the first step with T_stop = 1
    const auto survivor = [&](TSolverBase& s) {
        s.execute_step(1, true);
        const auto& act = s.get_actives();
        const bool d0 = std::find(act.begin(), act.end(), static_cast<std::size_t>(p)) != act.end();
        const bool d1 = std::find(act.begin(), act.end(), static_cast<std::size_t>(p) + 1) != act.end();
        EXPECT_NE(d0, d1) << "exactly one of the tied dummies survives";
        return d0 ? static_cast<std::size_t>(p) : static_cast<std::size_t>(p) + 1;
    };

    std::set<std::size_t> seen_tenet, seen_tienet;
    for (std::uint32_t seed = 0; seed < 16; ++seed) {
        TSolverOptions seeded = opts;
        seeded.tie_seed = static_cast<long long>(seed);

        TSolverENETAug concrete(X_map, D_map, y_map, opts);
        concrete.set_tie_seed(seed);
        const std::size_t k = survivor(concrete);
        std::unique_ptr<TSolverBase> base = std::make_unique<TSolverENETAug>(X_map, D_map, y_map, opts);
        base->set_tie_seed(seed);
        EXPECT_EQ(survivor(*base), k) << "TENETAug through the base pointer, seed " << seed;
        TSolverENETAug constructed(X_map, D_map, y_map, seeded);
        EXPECT_EQ(survivor(constructed), k) << "TENETAug through the options, seed " << seed;
        seen_tenet.insert(k);

        TSolverIENETAug concrete_g(X_map, D_map, y_map, groups, opts);
        concrete_g.set_tie_seed(seed);
        const std::size_t kg = survivor(concrete_g);
        std::unique_ptr<TSolverBase> base_g =
            std::make_unique<TSolverIENETAug>(X_map, D_map, y_map, groups, opts);
        base_g->set_tie_seed(seed);
        EXPECT_EQ(survivor(*base_g), kg) << "TIENETAug through the base pointer, seed " << seed;
        TSolverIENETAug constructed_g(X_map, D_map, y_map, groups, seeded);
        EXPECT_EQ(survivor(constructed_g), kg) << "TIENETAug through the options, seed " << seed;
        seen_tienet.insert(kg);
    }
    // The seed decides the survivor, so the equalities above are not vacuous
    EXPECT_EQ(seen_tenet.size(), 2u);
    EXPECT_EQ(seen_tienet.size(), 2u);
}


// ========================================================================================
// Exchangeable-tie band of the greedy solvers
// ========================================================================================

namespace {

/** @brief Design whose signal sits in one cluster of four nearly equal columns (0 to 3). */
struct ClusterDesign {
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;

    ClusterDesign() {
        const Eigen::Index n = 120, p = 12;
        std::mt19937 rng(7);
        std::normal_distribution<double> normal(0.0, 1.0);
        auto draw = [&](Eigen::Index rows, Eigen::Index cols) {
            Eigen::MatrixXd M(rows, cols);
            for (Eigen::Index j = 0; j < cols; ++j) {
                for (Eigen::Index i = 0; i < rows; ++i) { M(i, j) = normal(rng); }
            }
            return M;
        };
        const Eigen::VectorXd base = draw(n, 1);
        X = draw(n, p);
        for (Eigen::Index j = 0; j < 4; ++j) { X.col(j) = base + 0.1 * X.col(j); }
        D = draw(n, p);
        y = 3.0 * base + 0.5 * draw(n, 1);
    }
};

/** @brief Variable of the first step of a solver run with the given band and tie seed. */
template <class Solver>
std::size_t firstPick(const ClusterDesign& d, double alpha, long long tie_seed,
                      trex::tsolvers::ad::TSolverOptions options = {}) {
    Eigen::MatrixXd Xc = d.X, Dc = d.D;
    Eigen::VectorXd yc = d.y;
    Eigen::Map<Eigen::MatrixXd> X_map(Xc.data(), Xc.rows(), Xc.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(Dc.data(), Dc.rows(), Dc.cols());
    Eigen::Map<Eigen::VectorXd> y_map(yc.data(), yc.size());
    options.exch_tie_alpha = alpha;
    options.exch_tie_floor = 0.5;
    options.tie_seed = tie_seed;
    Solver solver(X_map, D_map, y_map, options);
    solver.execute_step(1, true);
    return static_cast<std::size_t>(std::abs(solver.get_actions().front().front())) - 1;
}

/** @brief The band off gives one first pick, the band on draws it from the cluster. */
template <class Solver>
void expectBandDrawsFromTheCluster(const char* name, trex::tsolvers::ad::TSolverOptions options = {}) {
    SCOPED_TRACE(name);
    const ClusterDesign d;
    // A band this wide holds every column that correlates with the top one
    const double wide = 1e6;
    const std::size_t off = firstPick<Solver>(d, 0.0, 1, options);
    EXPECT_LT(off, 4u);
    std::set<std::size_t> picks;
    for (long long seed = 1; seed <= 24; ++seed) {
        EXPECT_EQ(firstPick<Solver>(d, 0.0, seed, options), off) << "band off, seed " << seed;
        const std::size_t pick = firstPick<Solver>(d, wide, seed, options);
        EXPECT_LT(pick, 4u) << "band on, seed " << seed;
        picks.insert(pick);
    }
    EXPECT_GE(picks.size(), 2u) << "the band never changed the first pick";
    EXPECT_EQ(firstPick<Solver>(d, wide, 5, options), firstPick<Solver>(d, wide, 5, options));
}

/** @brief Matching pursuit with access to the band, to probe single candidates. */
struct BandProbe : trex::tsolvers::ad::linear_model::omp_based::TSolverMP {
    using TSolverMP::TSolverMP;

    std::size_t pickFor(std::size_t candidate) {
        std::vector<std::size_t> step{candidate};
        apply_exchangeable_tie_break(step);
        return step.front();
    }
};

} // namespace


/** @brief Every greedy solver applies the exchangeable-tie band. */
TEST(ExchangeableTieBand, EveryGreedySolverDrawsItsPickFromTheTieSet) {
    using namespace trex::tsolvers::ad::linear_model::omp_based;
    using trex::tsolvers::ad::linear_model::afs_based::TSolverAFS;
    expectBandDrawsFromTheCluster<TSolverOMP>("TOMP");
    expectBandDrawsFromTheCluster<TSolverOOLS>("TOOLS");
    expectBandDrawsFromTheCluster<TSolverGP>("TGP");
    expectBandDrawsFromTheCluster<TSolverACGP>("TACGP");
    expectBandDrawsFromTheCluster<TSolverMP>("TMP");
    expectBandDrawsFromTheCluster<TSolverNCGMP>("TNCGMP, line search");
    trex::tsolvers::ad::TSolverOptions corrective;
    corrective.ncgmp_variant = trex::tsolvers::ad::NCGMPVariant::FULLY_CORRECTIVE;
    expectBandDrawsFromTheCluster<TSolverNCGMP>("TNCGMP, fully corrective", corrective);
    expectBandDrawsFromTheCluster<TSolverAFS>("TAFS");
}


/** @brief The band leaves a re-selected active variable alone and draws for an inactive one. */
TEST(ExchangeableTieBand, ReselectedActiveVariableKeepsItsPick) {
    const ClusterDesign d;
    Eigen::MatrixXd Xc = d.X, Dc = d.D;
    Eigen::VectorXd yc = d.y;
    Eigen::Map<Eigen::MatrixXd> X_map(Xc.data(), Xc.rows(), Xc.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(Dc.data(), Dc.rows(), Dc.cols());
    Eigen::Map<Eigen::VectorXd> y_map(yc.data(), yc.size());
    const std::size_t p = static_cast<std::size_t>(d.X.cols());

    // Floor 0 and a wide band: every inactive variable is a candidate
    trex::tsolvers::ad::TSolverOptions options;
    options.exch_tie_alpha = 1e6;
    options.exch_tie_floor = 0.0;
    BandProbe solver(X_map, D_map, y_map, options);
    solver.execute_step(1, true);

    std::vector<std::size_t> active_real, inactive_real;
    for (std::size_t j : solver.get_actives()) { if (j < p) { active_real.push_back(j); } }
    for (std::size_t j : solver.get_inactives()) { if (j < p) { inactive_real.push_back(j); } }
    ASSERT_FALSE(active_real.empty());
    ASSERT_GE(inactive_real.size(), 3u);

    std::set<std::size_t> drawn;
    for (std::uint32_t seed = 1; seed <= 24; ++seed) {
        solver.set_tie_seed(seed);
        EXPECT_EQ(solver.pickFor(active_real.front()), active_real.front()) << "seed " << seed;
        drawn.insert(solver.pickFor(inactive_real.front()));
    }
    // The probe is live: an inactive candidate is drawn from the tie set
    EXPECT_GE(drawn.size(), 2u);
}

// ========================================================================================
} /* End of namespace trex::test::tsolvers::ad::linear_model */
