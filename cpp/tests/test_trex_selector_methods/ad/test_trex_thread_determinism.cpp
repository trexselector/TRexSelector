// ===================================================================================
// test_trex_thread_determinism.cpp
// ===================================================================================
/**
 * @file test_trex_thread_determinism.cpp
 *
 * @brief Selections are bitwise independent of the thread options.
 *
 * @details Every selector runs a seeded problem under six thread settings:
 *  experiments in sequence with a solver budget of 1, 2 and 4, experiments in
 *  parallel on 2 and 4 threads, and both options at 4 at once. The
 *  selected support, the stopping time, the voting threshold, the Phi and
 *  FDP-hat matrices and the R matrix of every setting equal those of the
 *  sequential run with one thread. Experiment k derives its own seed, every
 *  reduction is summed in a fixed order, and a pass split over threads writes
 *  its results per element, so no setting may move a bit.
 *
 *  Without OpenMP the settings are inert and the identities hold trivially;
 *  the test still runs, so the option plumbing is exercised in every build.
 */
// ===================================================================================

#include <gtest/gtest.h>

#include <cmath>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cstddef>
#include <random>
#include <utility>
#include <vector>

#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>
#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>
#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_cluster_dummies.hpp>

#include <utils/datageneration/utils_datagen.hpp>
#include <utils/openmp/utils_openmp.hpp>

// ===================================================================================

namespace trex::test::trex_selector_methods::ad::trex_core {

using namespace trex::trex_selector_methods::ad::trex_core;
using namespace trex::utils::datageneration::datagen;
namespace da   = trex::trex_selector_methods::ad::trex_da;
namespace gvs  = trex::trex_selector_methods::ad::trex_gvs;
namespace scr  = trex::trex_selector_methods::ad::trex_screening;
namespace bio  = trex::trex_selector_methods::ad::trex_biobank_screening;
namespace spca = trex::trex_selector_methods::ad::trex_spca;
namespace tik  = trex::trex_selector_methods::ad::trex_tikhonov;

namespace {

/** @brief One thread setting of the control. */
struct ThreadSetting {
    bool parallel;
    int outer;
    int inner;
    const char* label;
};

/** @brief The reference comes first: experiments in sequence, one thread. */
constexpr ThreadSetting kSettings[] = {
    {false, 1, 1, "sequential, one thread"},
    {false, 1, 2, "sequential, solver budget 2"},
    {false, 1, 4, "sequential, solver budget 4"},
    {true,  2, 1, "parallel experiments on 2 threads"},
    {true,  4, 1, "parallel experiments on 4 threads"},
    {true,  4, 4, "parallel experiments on 4 threads with a solver budget of 4"},
};

void applySetting(TRexControl& ctrl, const ThreadSetting& s) {
    ctrl.parallel_rnd_experiments = s.parallel;
    ctrl.max_outer_threads = s.outer;
    ctrl.max_inner_threads = s.inner;
    ctrl.K = 4;
    ctrl.max_dummy_multiplier = 2;
}

/** @brief The shared seeded problem; every run gets private copies. */
struct Problem {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;

    Problem() {
        std::vector<std::size_t> support = {1, 2, 3, 7};
        std::vector<double> coefs = {5.0, -3.0, 2.0, 4.0};
        SyntheticData data(120, 40, support, coefs, 1.0, 42);
        X = data.get_X();
        y = data.get_y();
    }
};

template <class Derived>
void expectBitwiseEqual(const Eigen::MatrixBase<Derived>& a,
                        const Eigen::MatrixBase<Derived>& b, const char* what) {
    ASSERT_EQ(a.rows(), b.rows()) << what;
    ASSERT_EQ(a.cols(), b.cols()) << what;
    EXPECT_TRUE((a.array() == b.array()).all()) << what << " differs from the sequential run";
}

void expectSameSelection(const TRexResult& ref,
                         const TRexResult& run) {
    expectBitwiseEqual(ref.selected_var, run.selected_var, "selected_var");
    EXPECT_EQ(ref.T_stop, run.T_stop);
    EXPECT_EQ(ref.v_thresh, run.v_thresh);
    EXPECT_EQ(ref.dummy_multiplier_L, run.dummy_multiplier_L);
    EXPECT_EQ(ref.num_dummies, run.num_dummies);
    expectBitwiseEqual(ref.Phi_mat, run.Phi_mat, "Phi_mat");
    expectBitwiseEqual(ref.FDP_hat_mat, run.FDP_hat_mat, "FDP_hat_mat");
    expectBitwiseEqual(ref.R_mat, run.R_mat, "R_mat");
    expectBitwiseEqual(ref.Phi_prime, run.Phi_prime, "Phi_prime");
    // The jackknife of the FDP estimate runs over the experiments in their order
    EXPECT_TRUE(ref.mean_FDP_hat == run.mean_FDP_hat
                || (std::isnan(ref.mean_FDP_hat) && std::isnan(run.mean_FDP_hat))) << "mean_FDP_hat";
    EXPECT_TRUE(ref.sd_FDP_hat == run.sd_FDP_hat
                || (std::isnan(ref.sd_FDP_hat) && std::isnan(run.sd_FDP_hat))) << "sd_FDP_hat";
}

/** @brief Run every setting and compare it with the first. */
template <class Run, class Compare>
void checkEverySetting(Run run, Compare compare) {
    const auto ref = run(kSettings[0]);
    for (std::size_t i = 1; i < std::size(kSettings); ++i) {
        SCOPED_TRACE(kSettings[i].label);
        compare(ref, run(kSettings[i]));
    }
}

}  // namespace

// ===================================================================================

TEST(TRexThreadDeterminismTest, CoreSelector) {
    Problem pb;
    for (auto strategy : {LLoopStrategy::HCONCAT, LLoopStrategy::STANDARD,
                          LLoopStrategy::SEEDED, LLoopStrategy::PERMUTATION_SEEDED}) {
        SCOPED_TRACE(static_cast<int>(strategy));
        checkEverySetting(
            [&](const ThreadSetting& s) {
                Eigen::MatrixXd X = pb.X;
                Eigen::VectorXd y = pb.y;
                Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
                Eigen::Map<Eigen::VectorXd> ym(y.data(), y.size());
                TRexControl ctrl;
                applySetting(ctrl, s);
                ctrl.lloop_strategy = strategy;
                ctrl.seed = 42;
                ctrl.verbose = false;
                TRexSelector sel(Xm, ym, ctrl);
                return sel.select();
            },
            expectSameSelection);
    }
}


TEST(TRexThreadDeterminismTest, DependencyAwareSelector) {
    Problem pb;
    checkEverySetting(
        [&](const ThreadSetting& s) {
            Eigen::MatrixXd X = pb.X;
            Eigen::VectorXd y = pb.y;
            Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
            Eigen::Map<Eigen::VectorXd> ym(y.data(), y.size());
            da::TRexDAControl ctrl;
            ctrl.da_method = da::DAMethod::AR1;
            applySetting(ctrl, s);
            ctrl.seed = 42;
            ctrl.verbose = false;
            da::TRexDASelector sel(Xm, ym, ctrl);
            return sel.select();
        },
        expectSameSelection);
}


TEST(TRexThreadDeterminismTest, GroupedVariableSelector) {
    Problem pb;
    checkEverySetting(
        [&](const ThreadSetting& s) {
            Eigen::MatrixXd X = pb.X;
            Eigen::VectorXd y = pb.y;
            Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
            Eigen::Map<Eigen::VectorXd> ym(y.data(), y.size());
            gvs::TRexGVSControl ctrl;
            ctrl.gvs_type = gvs::GVSType::EN;
            ctrl.lambda2 = 1.0;
            applySetting(ctrl, s);
            ctrl.seed = 42;
            ctrl.verbose = false;
            gvs::TRexGVSSelector sel(Xm, ym, ctrl);
            return sel.select();
        },
        expectSameSelection);
}


TEST(TRexThreadDeterminismTest, ScreeningSelector) {
    Problem pb;
    checkEverySetting(
        [&](const ThreadSetting& s) {
            Eigen::MatrixXd X = pb.X;
            Eigen::VectorXd y = pb.y;
            Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
            Eigen::Map<Eigen::VectorXd> ym(y.data(), y.size());
            scr::TRexScreeningControl ctrl;
            ctrl.screening_method = scr::ScreeningMethod::TREX;
            applySetting(ctrl, s);
            ctrl.lloop_strategy = LLoopStrategy::STANDARD;
            ctrl.seed = 42;
            ctrl.verbose = false;
            scr::TRexScreeningSelector sel(Xm, ym, ctrl);
            sel.select();
            return sel.get_result();   // select() slices to the base type
        },
        [](const scr::TRexScreeningResult& ref, const scr::TRexScreeningResult& run) {
            expectBitwiseEqual(ref.selected_var, run.selected_var, "selected_var");
            EXPECT_EQ(ref.estimated_FDR, run.estimated_FDR);
            expectBitwiseEqual(ref.avg_beta, run.avg_beta, "avg_beta");
        });
}


TEST(TRexThreadDeterminismTest, BiobankScreeningSelector) {
    Problem pb;
    checkEverySetting(
        [&](const ThreadSetting& s) {
            Eigen::MatrixXd X = pb.X;
            Eigen::VectorXd y = pb.y;
            Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
            Eigen::Map<Eigen::VectorXd> ym(y.data(), y.size());
            bio::TRexBiobankScreeningControl ctrl;
            ctrl.screening_method = scr::ScreeningMethod::TREX;
            applySetting(ctrl, s);
            ctrl.lloop_strategy = LLoopStrategy::STANDARD;
            ctrl.seed = 42;
            bio::TRexBiobankScreeningSelector sel(Xm, ym, ctrl);
            return sel.screen_phenotype();
        },
        [](const bio::TRexBiobankScreeningResult& ref, const bio::TRexBiobankScreeningResult& run) {
            EXPECT_EQ(ref.selected_indices, run.selected_indices);
            EXPECT_EQ(ref.estimated_FDR, run.estimated_FDR);
            EXPECT_EQ(ref.method_used, run.method_used);
        });
}


TEST(TRexThreadDeterminismTest, SparsePcaSelector) {
    Problem pb;
    checkEverySetting(
        [&](const ThreadSetting& s) {
            Eigen::MatrixXd X = pb.X;
            Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
            spca::TRexSPCAControl ctrl;
            ctrl.lambda2 = 1.0;
            applySetting(ctrl, s);
            ctrl.M = 2;
            ctrl.seed = 42;
            spca::TRexSPCASelector sel(Xm, ctrl);
            return sel.select();
        },
        [](const spca::TRexSPCAResult& ref, const spca::TRexSPCAResult& run) {
            EXPECT_EQ(ref.active_sets, run.active_sets);
            expectBitwiseEqual(ref.V, run.V, "V");
            expectBitwiseEqual(ref.Z, run.Z, "Z");
        });
}


TEST(TRexThreadDeterminismTest, TikhonovSelector) {
    Problem pb;
    const Eigen::Index p = pb.X.cols();
    checkEverySetting(
        [&](const ThreadSetting& s) {
            Eigen::MatrixXd X = pb.X;
            Eigen::VectorXd y = pb.y;
            Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
            Eigen::Map<Eigen::VectorXd> ym(y.data(), y.size());
            tik::TRexTikhonovControl ctrl;
            Eigen::SparseMatrix<double> K(p, p);
            K.setIdentity();
            ctrl.tikhonov_K = K;
            ctrl.lambda2 = 1.0;
            applySetting(ctrl, s);
            ctrl.seed = 42;
            ctrl.verbose = false;
            tik::TRexTikhonovSelector sel(Xm, ym, ctrl);
            return sel.select();
        },
        expectSameSelection);
}


#ifndef EIGEN_USE_BLAS
/** @brief The Cholesky factor and one dummy layer of a cluster of 300 columns are the same for every Eigen
 *  thread count. Eigen splits the depth of a product by the team size, which changed the last bits from a
 *  cluster of about 200 columns on. Live only where Eigen runs its own products (a build without a BLAS). */
TEST(TRexThreadDeterminismTest, ClusterDummiesForEveryEigenThreadCount) {
    namespace cdum = trex::trex_selector_methods::ad::utils::cluster_dummies;
    const int previous = Eigen::nbThreads();
    Eigen::setNbThreads(4);
    const bool live = Eigen::nbThreads() == 4;
    Eigen::setNbThreads(previous);
    if (!live) { GTEST_SKIP() << "Eigen's thread count is not live in this build"; }

    const Eigen::Index n = 100, size = 300;
    std::mt19937 gen(7);
    std::normal_distribution<double> N01(0.0, 1.0);
    // one common factor: the columns of the cluster are correlated, the covariance stays positive definite
    const Eigen::VectorXd factor = Eigen::VectorXd::NullaryExpr(n, [&](Eigen::Index) { return N01(gen); });
    Eigen::MatrixXd X = Eigen::MatrixXd::NullaryExpr(n, size, [&](Eigen::Index, Eigen::Index) { return N01(gen); });
    X = 0.6 * X + factor * Eigen::RowVectorXd::Ones(size);
    Eigen::Map<Eigen::MatrixXd> Xm(X.data(), n, size);
    std::vector<std::vector<Eigen::Index>> clusters(1);
    for (Eigen::Index j = 0; j < size; ++j) { clusters[0].push_back(j); }

    auto draw = [&](int threads) {
        Eigen::setNbThreads(threads);
        const std::vector<Eigen::MatrixXd> L = cdum::build_cluster_choleskys(Xm, clusters, n, "test");
        std::mt19937 rng = cdum::make_layer_stream(7u, 0u, 1u);
        Eigen::MatrixXd layer = cdum::draw_cluster_dummy_layer(n, size, clusters, L, rng);
        Eigen::setNbThreads(previous);
        return std::make_pair(L[0], layer);
    };
    const auto one = draw(1);
    const auto four = draw(4);
    expectBitwiseEqual(one.first, four.first, "Cholesky factor");
    expectBitwiseEqual(one.second, four.second, "dummy layer");
}
#endif  // EIGEN_USE_BLAS

// ========================================================================================
} /* End of namespace trex::test::trex_selector_methods::ad::trex_core */
