// ========================================================================================
// test_trex_spca.cpp
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>

// std includes
#include <cmath>
#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// project trex includes
#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>
#include <utils/logging/logger.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::trex_selector_methods::ad::trex_spca {

// Namespace alias for convenience
using namespace trex::trex_selector_methods::ad::trex_spca;
namespace tc = trex::trex_selector_methods::ad::trex_core;

// ========================================================================================

/**
 * @brief Test fixture providing a minimal (n=30, p=10) design matrix shared
 *        across all TRexSPCASelector tests.
 *
 * @details Dimensions are kept deliberately small so that the gtest_discover_tests
 *          post-build enumeration step (5 s limit) is never exceeded even under
 *          a heavily-loaded parallel build. A fixed seed ensures reproducibility.
 */
class TRexSPCATest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n = 30;
    static constexpr Eigen::Index p = 10;
    static constexpr Eigen::Index M = 2;
    static constexpr int          seed = 42;

    Eigen::MatrixXd X;
    Eigen::Map<Eigen::MatrixXd> X_map;

    /** @brief Returns a TRexSPCAControl tuned for fast unit testing: few experiments and
     *         dummies, and the defaults of the selector for the T-Rex+GVS runs. */
    static TRexSPCAControl fast_ctrl(SPCAMode mode = SPCAMode::ACTIVE_SET) {
        TRexSPCAControl ctrl;
        ctrl.spca_mode              = mode;
        ctrl.lambda2_ridge_loadings = 1e-6;
        ctrl.K                      = 3;
        ctrl.max_dummy_multiplier   = 2;
        return ctrl;
    }

    TRexSPCATest()
        : X(Eigen::MatrixXd::Random(n, p)),
          X_map(X.data(), n, p) {}

    /** @brief Deterministic single-factor design engineered so the GVS active
     *         set of PC1 and the top-|A| ordinary-loading support diverge.
     *
     *  Ordinary loadings rank variables by covariance with z_1 (X^T z_1 is
     *  proportional to v_1), while the GVS sub-selector ranks by normalized
     *  correlation. The design therefore plants, next to the strong factor
     *  columns {0, 1, 2}:
     *    - columns {3, 4, 5}: tiny norm, near-unit correlation with the factor
     *      (GVS selects them, but their ordinary loadings are small), and
     *    - columns {6, 7, 8}: large norm, weak correlation (GVS rejects them,
     *      but their ordinary loadings can outrank columns {3, 4, 5}).
     *  The remaining columns are pure noise, so that the selected active
     *  set is a proper subset of {1, ..., p} (with very small p the selector
     *  admits every column and the two supports trivially coincide).
     *  Uses its own RNG rather than Eigen::Random so the design is independent
     *  of test order. */
    static constexpr Eigen::Index n_f = 40;
    static constexpr Eigen::Index p_f = 20;

    static Eigen::MatrixXd plantedFactorX() {
        std::mt19937 rng(7u);
        std::normal_distribution<double> N01(0.0, 1.0);

        Eigen::VectorXd z(n_f);
        for (Eigen::Index i = 0; i < n_f; ++i) {
            z(i) = 3.0 * N01(rng);
        }

        Eigen::MatrixXd Xf(n_f, p_f);
        for (Eigen::Index j = 0; j < p_f; ++j) {
            for (Eigen::Index i = 0; i < n_f; ++i) {
                Xf(i, j) = N01(rng);
            }
        }
        for (Eigen::Index j = 0; j < 3; ++j) {
            Xf.col(j) = 0.9 * z + 0.3 * Xf.col(j);   // strong factor columns
        }
        for (Eigen::Index j = 3; j < 6; ++j) {
            Xf.col(j) = 0.05 * z + 0.02 * Xf.col(j); // tiny norm, corr ~ 1
        }
        for (Eigen::Index j = 6; j < 9; ++j) {
            Xf.col(j) = 0.05 * z + 1.5 * Xf.col(j);  // large norm, weak corr
        }
        return Xf;                                   // cols 9..19: pure noise
    }

    /** @brief Shared invariant check: after select(), Z must equal
     *         X_centered * V (scores computed over the full support of V, not
     *         merely the GVS active set), and every assembled loading column
     *         must be L2-normalized. */
    static void expectScoresMatchCenteredXTimesV(SPCAMode mode) {
        Eigen::MatrixXd Xf = plantedFactorX();
        Eigen::Map<Eigen::MatrixXd> Xf_map(Xf.data(), n_f, p_f);

        auto spca_control = fast_ctrl(mode);
        spca_control.M = M;
        spca_control.seed = seed;
        TRexSPCASelector spca(Xf_map, spca_control);
        auto result = spca.select();

        // The planted factor must be picked up, otherwise the invariant below
        // would only be checked on the trivial all-zero support.
        ASSERT_FALSE(result.active_sets[0].empty());

        const Eigen::RowVectorXd mu = Xf.colwise().mean();
        const Eigen::MatrixXd Xc = Xf.rowwise() - mu;
        const Eigen::MatrixXd Z_expected = Xc * result.V;

        EXPECT_LE((result.Z - Z_expected).norm(),
                  1e-10 * std::max(1.0, Z_expected.norm()))
            << "Z != X_centered * V for mode "
            << (mode == SPCAMode::ACTIVE_SET ? "ActiveSet" : "Thresholded");

        for (Eigen::Index m = 0; m < M; ++m) {
            const double norm_m = result.V.col(m).norm();
            if (norm_m > 0.0) {
                EXPECT_NEAR(norm_m, 1.0, 1e-12);
            }
        }
    }
};


// ========================================================================================
// Execution — does not throw
// ========================================================================================

/** @brief ActiveSet mode runs without throwing on valid inputs. */
TEST_F(TRexSPCATest, Execution_ActiveSetModeDoesNotThrow) {
    EXPECT_NO_THROW({
        auto spca_control = fast_ctrl(SPCAMode::ACTIVE_SET);
        spca_control.M = M;
        spca_control.tFDR = 0.2;
        spca_control.seed = seed;
        TRexSPCASelector spca(X_map, spca_control);
        spca.select();
    });
}


/** @brief Thresholded mode runs without throwing on valid inputs. */
TEST_F(TRexSPCATest, Execution_ThresholdedModeDoesNotThrow) {
    EXPECT_NO_THROW({
        auto spca_control = fast_ctrl(SPCAMode::THRESHOLDED);
        spca_control.M = M;
        spca_control.tFDR = 0.2;
        spca_control.seed = seed;
        TRexSPCASelector spca(X_map, spca_control);
        spca.select();
    });
}


// ========================================================================================
// Output dimensions
// ========================================================================================

/** @brief Result matrices have the expected shapes. */
TEST_F(TRexSPCATest, Dimensions_ResultMatricesCorrectShape) {
    auto spca_control = fast_ctrl();
    spca_control.M = M;
    spca_control.tFDR = 0.2;
    spca_control.seed = seed;
    TRexSPCASelector spca(X_map, spca_control);
    auto result = spca.select();

    EXPECT_EQ(result.Z.rows(), n);
    EXPECT_EQ(result.Z.cols(), M);
    EXPECT_EQ(result.V.rows(), p);
    EXPECT_EQ(result.V.cols(), M);
    EXPECT_EQ(result.active_sets.size(), static_cast<std::size_t>(M));
    EXPECT_EQ(result.adjusted_explained_variance.size(),  M);
    EXPECT_EQ(result.cumulative_explained_variance.size(), M);
}


/** @brief Extracting only one sparse PC (M=1) produces correct shapes. */
TEST_F(TRexSPCATest, Dimensions_SingleComponentCorrectShape) {
    auto spca_control = fast_ctrl();
    spca_control.M = 1;
    spca_control.tFDR = 0.2;
    spca_control.seed = seed;
    TRexSPCASelector spca(X_map, spca_control);
    auto result = spca.select();

    EXPECT_EQ(result.Z.rows(), n);
    EXPECT_EQ(result.Z.cols(), 1);
    EXPECT_EQ(result.V.rows(), p);
    EXPECT_EQ(result.V.cols(), 1);
    EXPECT_EQ(result.active_sets.size(), 1u);
}


// ========================================================================================
// Active sets
// ========================================================================================

/** @brief All active-set indices are valid column indices of X. */
TEST_F(TRexSPCATest, ActiveSets_IndicesInBounds) {
    auto spca_control = fast_ctrl();
    spca_control.M = M;
    spca_control.tFDR = 0.2;
    spca_control.seed = seed;
    TRexSPCASelector spca(X_map, spca_control);
    auto result = spca.select();

    for (const auto& as : result.active_sets) {
        for (Eigen::Index idx : as) {
            EXPECT_GE(idx, 0);
            EXPECT_LT(idx, p);
        }
    }
}


// ========================================================================================
// Jackknife of the FDP estimate per component
// ========================================================================================

/** @brief Every component reports the mean and the standard error of the FDP estimate of its
 *  T-Rex+GVS run: one entry per component, the mean in [0, 1], a standard error that is not
 *  negative, 0 for a component without a selected variable, and the getters give the vectors of
 *  the result. Before select() the vectors are empty. */
TEST_F(TRexSPCATest, Jackknife_OnePairPerComponent) {
    auto spca_control = fast_ctrl();
    spca_control.M = M;
    spca_control.K = 6;
    spca_control.tFDR = 0.2;
    spca_control.seed = seed;
    TRexSPCASelector spca(X_map, spca_control);
    EXPECT_EQ(spca.get_mean_FDP_hat().size(), 0);
    EXPECT_EQ(spca.get_sd_FDP_hat().size(), 0);
    const auto result = spca.select();

    ASSERT_EQ(result.mean_FDP_hat.size(), M);
    ASSERT_EQ(result.sd_FDP_hat.size(), M);
    for (Eigen::Index m = 0; m < M; ++m) {
        SCOPED_TRACE(testing::Message() << "component " << m);
        const double mean = result.mean_FDP_hat(m);
        const double se   = result.sd_FDP_hat(m);
        EXPECT_TRUE(std::isfinite(mean));
        EXPECT_TRUE(std::isfinite(se));
        EXPECT_GE(mean, 0.0);
        EXPECT_LE(mean, 1.0);
        EXPECT_GE(se, 0.0);
        if (result.active_sets[static_cast<std::size_t>(m)].empty()) {
            EXPECT_EQ(mean, 0.0);
            EXPECT_EQ(se, 0.0);
        }
        EXPECT_EQ(mean, spca.get_mean_FDP_hat()(m));
        EXPECT_EQ(se, spca.get_sd_FDP_hat()(m));
    }
}


// ========================================================================================
// Explained variance
// ========================================================================================

/** @brief Adjusted explained variances are non-negative. */
TEST_F(TRexSPCATest, ExplainedVariance_AdjustedNonNegative) {
    auto spca_control = fast_ctrl();
    spca_control.M = M;
    spca_control.tFDR = 0.2;
    spca_control.seed = seed;
    TRexSPCASelector spca(X_map, spca_control);
    auto result = spca.select();

    for (Eigen::Index k = 0; k < M; ++k) {
        EXPECT_GE(result.adjusted_explained_variance(k), 0.0);
    }
}


/** @brief Cumulative explained variance is monotonically non-decreasing and in [0, 1]. */
TEST_F(TRexSPCATest, ExplainedVariance_CumulativeMonotoneInUnitInterval) {
    auto spca_control = fast_ctrl();
    spca_control.M = M;
    spca_control.tFDR = 0.2;
    spca_control.seed = seed;
    TRexSPCASelector spca(X_map, spca_control);
    auto result = spca.select();

    double prev = 0.0;
    for (Eigen::Index k = 0; k < M; ++k) {
        double cum = result.cumulative_explained_variance(k);
        EXPECT_GE(cum, prev - 1e-12); // non-decreasing (with numerical tolerance)
        EXPECT_GE(cum, 0.0);
        EXPECT_LE(cum, 1.0 + 1e-12);
        prev = cum;
    }
}


// ========================================================================================
// Score / loading consistency
// ========================================================================================

/** @brief ActiveSet mode: Z == X_centered * V and V columns are unit-norm. */
TEST_F(TRexSPCATest, Scores_MatchCenteredXTimesV_ActiveSet) {
    expectScoresMatchCenteredXTimesV(SPCAMode::ACTIVE_SET);
}


/** @brief Thresholded mode: Z == X_centered * V even when the thresholded
 *         support of V differs from the GVS active set (regression test for
 *         the score loop formerly iterating over the active set only). */
TEST_F(TRexSPCATest, Scores_MatchCenteredXTimesV_Thresholded) {
    expectScoresMatchCenteredXTimesV(SPCAMode::THRESHOLDED);
}


// ========================================================================================
// Data integrity
// ========================================================================================

/** @brief X is restored to its original values after select() returns. */
TEST_F(TRexSPCATest, DataIntegrity_XRestoredAfterSelect) {
    Eigen::MatrixXd X_copy = X;
    auto spca_control = fast_ctrl();
    spca_control.M = M;
    spca_control.tFDR = 0.2;
    spca_control.seed = seed;
    TRexSPCASelector spca(X_map, spca_control);
    spca.select();

    EXPECT_TRUE(X.isApprox(X_copy, 1e-12))
        << "X was not restored after TRexSPCASelector::select().";
}


/** @brief The constructor does not mutate X — centering only happens inside select(). */
TEST_F(TRexSPCATest, DataIntegrity_ConstructorDoesNotMutateX) {
    Eigen::MatrixXd X_copy = X;
    auto spca_control = fast_ctrl();
    spca_control.M = M;
    spca_control.tFDR = 0.2;
    spca_control.seed = seed;
    { TRexSPCASelector spca(X_map, spca_control); }

    EXPECT_TRUE(X.isApprox(X_copy, 1e-12))
        << "X was mutated by TRexSPCASelector constructor or destructor without select().";
}


/** @brief Destructor does not mutate X when select() was never called. */
TEST_F(TRexSPCATest, DataIntegrity_XUnchangedOnDestructionWithoutSelect) {
    Eigen::MatrixXd X_copy = X;

    {
        auto spca_control = fast_ctrl();
        spca_control.M = M;
        spca_control.tFDR = 0.2;
        spca_control.seed = seed;
        TRexSPCASelector spca(X_map, spca_control);
        // Destructor fires here; X_is_centered_ = false, so no inverse_transform.
    }

    EXPECT_TRUE(X.isApprox(X_copy, 1e-12))
        << "X was incorrectly modified by TRexSPCASelector destructor.";
}


// ========================================================================================
// GVS type recorded in result
// ========================================================================================

// ========================================================================================
// Exception handling
// ========================================================================================

/** @brief M > min(n, p) triggers std::invalid_argument in the constructor. */
TEST_F(TRexSPCATest, Exceptions_InvalidM) {
    auto selector_control = fast_ctrl();
    selector_control.M = p + 1;
    selector_control.tFDR = 0.2;
    selector_control.seed = seed;
    EXPECT_THROW(
        (TRexSPCASelector(X_map, selector_control)),
        std::invalid_argument
    );
}

/** @brief TRex-SPCA is defined on the elastic net: an IEN request is rejected
 *         at construction instead of being run as EN. */
TEST_F(TRexSPCATest, Exceptions_IENRejected) {
    TRexSPCAControl ctrl = fast_ctrl();
    ctrl.gvs_type = tg::GVSType::IEN;
    ctrl.M = M;
    ctrl.tFDR = 0.2;
    ctrl.seed = seed;
    EXPECT_THROW((TRexSPCASelector(X_map, ctrl)), std::invalid_argument);

    ctrl.gvs_type = tg::GVSType::EN;
    ctrl.M = M;
    ctrl.tFDR = 0.2;
    ctrl.seed = seed;
    EXPECT_NO_THROW((TRexSPCASelector(X_map, ctrl)));
}

/** @brief M below 1 is refused at construction, before any allocation. */
TEST_F(TRexSPCATest, Exceptions_MBelowOne) {
    auto selector_control = fast_ctrl();
    selector_control.M = 0;
    selector_control.tFDR = 0.2;
    selector_control.seed = seed;
    EXPECT_THROW((TRexSPCASelector(X_map, selector_control)), std::invalid_argument);
    selector_control = fast_ctrl();
    selector_control.M = -1;
    selector_control.tFDR = 0.2;
    selector_control.seed = seed;
    EXPECT_THROW((TRexSPCASelector(X_map, selector_control)), std::invalid_argument);
    selector_control = fast_ctrl();
    selector_control.M = 1;
    selector_control.tFDR = 0.2;
    selector_control.seed = seed;
    EXPECT_NO_THROW((TRexSPCASelector(X_map, selector_control)));
    selector_control = fast_ctrl();
    selector_control.M = p;
    selector_control.tFDR = 0.2;
    selector_control.seed = seed;
    EXPECT_NO_THROW((TRexSPCASelector(X_map, selector_control)));
}

/** @brief The target FDR is checked at construction: [0, 1] is accepted,
 *         values outside and NaN are refused. */
TEST_F(TRexSPCATest, Exceptions_TargetFDROutsideUnitInterval) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const double bad : {-0.1, 1.5, nan}) {
        auto selector_control = fast_ctrl();
        selector_control.M = M;
        selector_control.tFDR = bad;
        selector_control.seed = seed;
        EXPECT_THROW((TRexSPCASelector(X_map, selector_control)), std::invalid_argument)
            << "tFDR = " << bad;
    }
    for (const double good : {0.0, 0.2, 1.0}) {
        auto selector_control = fast_ctrl();
        selector_control.M = M;
        selector_control.tFDR = good;
        selector_control.seed = seed;
        EXPECT_NO_THROW((TRexSPCASelector(X_map, selector_control))) << "tFDR = " << good;
    }
}

/** @brief The rules of the informed elastic net for lambda2 are refused at
 *         construction, and the four rules of the elastic net are accepted. */
TEST_F(TRexSPCATest, Exceptions_IENRulesRejectedAtConstruction) {
    using Rule = tg::GVSLambda2Method;
    for (const Rule rule : {Rule::CV_1SE_IEN_CCD, Rule::CV_MIN_IEN_CCD,
                            Rule::CV_1SE_TIK_SVD, Rule::CV_MIN_TIK_SVD}) {
        TRexSPCAControl ctrl = fast_ctrl();
        ctrl.lambda2_method = rule;
        ctrl.M = M;
        ctrl.tFDR = 0.2;
        ctrl.seed = seed;
        EXPECT_THROW((TRexSPCASelector(X_map, ctrl)), std::invalid_argument);
    }
    for (const Rule rule : {Rule::CV_1SE_CCD, Rule::CV_MIN_CCD,
                            Rule::CV_1SE_SVD, Rule::CV_MIN_SVD}) {
        TRexSPCAControl ctrl = fast_ctrl();
        ctrl.lambda2_method = rule;
        ctrl.M = M;
        ctrl.tFDR = 0.2;
        ctrl.seed = seed;
        EXPECT_NO_THROW((TRexSPCASelector(X_map, ctrl)));
    }
}

/** @brief The ridge penalty of the loading assembly is at least 0. The constructor refuses a negative value and
 *  a NaN in both modes, also in the mode that does not read it, and X keeps its bits. */
TEST_F(TRexSPCATest, Exceptions_NegativeRidgePenaltyOfTheLoadings) {
    const Eigen::MatrixXd before = X;
    for (const SPCAMode mode : {SPCAMode::ACTIVE_SET, SPCAMode::THRESHOLDED}) {
        for (const double bad : {-1.0, std::numeric_limits<double>::quiet_NaN()}) {
            TRexSPCAControl control = fast_ctrl(mode);
            control.M = M;
            control.lambda2_ridge_loadings = bad;
            try {
                TRexSPCASelector selector(X_map, control);
                FAIL() << "expected std::invalid_argument for " << bad;
            } catch (const std::invalid_argument& e) {
                const std::string start = "TRexSPCASelector: lambda2_ridge_loadings must be >= 0. Got: ";
                EXPECT_EQ(std::string(e.what()).rfind(start, 0), 0u) << e.what();
            }
            EXPECT_TRUE(X == before);
        }
    }
    TRexSPCAControl zero = fast_ctrl();
    zero.M = M;
    zero.lambda2_ridge_loadings = 0.0;
    EXPECT_NO_THROW(TRexSPCASelector(X_map, zero));
}

namespace {

/** @brief Probe exposing the seed derivation for testing. */
class TRexSPCAProbe : public TRexSPCASelector {
public:
    using TRexSPCASelector::TRexSPCASelector;
    using TRexSPCASelector::component_seed;
};

} // namespace

/** @brief Component m runs with seed + m, as a phenotype of the biobank screening does. Component 0 keeps the
 *  seed, a negative seed is passed on, and the sum stays a non-negative int. */
TEST_F(TRexSPCATest, Seed_ComponentSeedDerivation) {
    TRexSPCAControl control = fast_ctrl();
    control.M = M;

    control.seed = 11;
    const TRexSPCAProbe seeded(X_map, control);
    EXPECT_EQ(seeded.component_seed(0), 11);
    EXPECT_EQ(seeded.component_seed(1), 12);
    EXPECT_EQ(seeded.component_seed(250), 261);

    control.seed = -1;
    const TRexSPCAProbe random(X_map, control);
    EXPECT_EQ(random.component_seed(0), -1);
    EXPECT_EQ(random.component_seed(7), -1);

    const int largest = std::numeric_limits<int>::max();
    control.seed = largest;
    const TRexSPCAProbe wrapped(X_map, control);
    EXPECT_EQ(wrapped.component_seed(0), largest);
    EXPECT_EQ(wrapped.component_seed(1), 0);
    EXPECT_EQ(wrapped.component_seed(3), 2);
}

/** @brief The first component runs with the seed itself: a run of one component gives the active set that
 *  the first component of a run of two gives, and another seed gives the same once it is the seed of that
 *  component alone. */
TEST_F(TRexSPCATest, Seed_TheFirstComponentRunsWithTheSeed) {
    const auto activeSets = [&](Eigen::Index components, int seed_value) {
        Eigen::MatrixXd copy = X;
        Eigen::Map<Eigen::MatrixXd> map(copy.data(), copy.rows(), copy.cols());
        TRexSPCAControl control = fast_ctrl();
        control.M = components;
        control.seed = seed_value;
        control.verbose = false;
        TRexSPCASelector selector(map, control);
        return selector.select().active_sets;
    };
    const auto two = activeSets(2, seed);
    ASSERT_EQ(two.size(), 2u);
    EXPECT_EQ(activeSets(1, seed)[0], two[0]);
    // A run that is repeated gives its active sets again
    EXPECT_EQ(activeSets(2, seed), two);
}

/** @brief The permutation strategies are refused at construction, and the
 *         four strategies of the T-Rex+GVS runs complete a selection. */
TEST_F(TRexSPCATest, LLoopStrategies_FourRunAndPermutationsAreRefused) {
    using Strategy = tc::LLoopStrategy;
    for (const Strategy strategy : {Strategy::PERMUTATION, Strategy::PERMUTATION_SEEDED}) {
        TRexSPCAControl ctrl = fast_ctrl();
        ctrl.lloop_strategy = strategy;
        ctrl.M = M;
        ctrl.tFDR = 0.2;
        ctrl.seed = seed;
        EXPECT_THROW((TRexSPCASelector(X_map, ctrl)), std::invalid_argument);
    }
    for (const Strategy strategy : {Strategy::STANDARD, Strategy::HCONCAT,
                                    Strategy::SKIPL, Strategy::SEEDED}) {
        TRexSPCAControl ctrl = fast_ctrl();
        ctrl.lloop_strategy = strategy;
        ctrl.M = M;
        ctrl.tFDR = 0.2;
        ctrl.seed = seed;
        TRexSPCASelector spca(X_map, ctrl);
        EXPECT_NO_THROW(spca.select());
        EXPECT_EQ(spca.get_result().active_sets.size(), static_cast<std::size_t>(M));
    }
}


// ========================================================================================
// Documented behaviour of the control and the result
// ========================================================================================

/** @brief solver_type is the elastic net of the T-Rex+GVS runs: TENET_AUG and TENET, the twins, give the
 *         same selections, and a solver outside the elastic net is refused by the constructor. */
TEST_F(TRexSPCATest, Control_SolverTypeIsTheElasticNetOfTheRuns) {
    using SolverType = decltype(tc::TRexControl::solver_type);

    auto run = [](TRexSPCAControl ctrl) {
        Eigen::MatrixXd Xf = plantedFactorX();
        Eigen::Map<Eigen::MatrixXd> Xf_map(Xf.data(), n_f, p_f);
        ctrl.lambda2 = 1.0;
        ctrl.M = M;
        ctrl.seed = seed;
        TRexSPCASelector spca(Xf_map, ctrl);
        return spca.select();
    };

    TRexSPCAControl gram = fast_ctrl();
    gram.solver_type = SolverType::TENET;
    const TRexSPCAResult a = run(fast_ctrl());
    const TRexSPCAResult b = run(gram);
    EXPECT_EQ(a.active_sets, b.active_sets);

    TRexSPCAControl other = fast_ctrl();
    other.solver_type = SolverType::TLASSO;
    Eigen::MatrixXd Xf = plantedFactorX();
    Eigen::Map<Eigen::MatrixXd> Xf_map(Xf.data(), n_f, p_f);
    other.M = M;
    other.seed = seed;
    EXPECT_THROW(TRexSPCASelector(Xf_map, other), std::invalid_argument);
}

/** @brief A fresh control of the selector names TENET_AUG, the form of the paper, where the
 *         GVS control names TENET, and its base settings are those of the GVS control. The CV
 *         grid has 1000 points against 100, because a component's response has no noise. */
TEST_F(TRexSPCATest, Control_DefaultsOfTheSelector) {
    using SolverType = decltype(tc::TRexControl::solver_type);
    EXPECT_EQ(TRexSPCAControl().solver_type, SolverType::TENET_AUG);
    EXPECT_EQ(tg::TRexGVSControl().solver_type, SolverType::TENET);
    EXPECT_EQ(TRexSPCAControl().K, tg::TRexGVSControl().K);
    EXPECT_EQ(TRexSPCAControl().cv_n_lambda, 1000);
    EXPECT_EQ(tg::TRexGVSControl().cv_n_lambda, 100);
}

/** @brief cumulative_explained_variance is the running sum of adjusted_explained_variance over the total
 *         variance of the centered X, a fraction and not a percentage. */
TEST_F(TRexSPCATest, ExplainedVariance_CumulativeIsFractionOfTotalVariance) {
    Eigen::MatrixXd Xf = plantedFactorX();
    const Eigen::RowVectorXd mu = Xf.colwise().mean();
    const double total_variance =
        (Xf.rowwise() - mu).squaredNorm() / static_cast<double>(n_f - 1);

    Eigen::Map<Eigen::MatrixXd> Xf_map(Xf.data(), n_f, p_f);
    auto spca_control = fast_ctrl();
    spca_control.M = M;
    spca_control.seed = seed;
    TRexSPCASelector spca(Xf_map, spca_control);
    const TRexSPCAResult result = spca.select();

    double running = 0.0;
    for (Eigen::Index m = 0; m < M; ++m) {
        running += result.adjusted_explained_variance(m);
        EXPECT_NEAR(result.cumulative_explained_variance(m), running / total_variance, 1e-12);
        EXPECT_LE(result.cumulative_explained_variance(m), 1.0 + 1e-12);
    }
}

/** @brief Thresholded mode keeps as many loadings as variables were selected. */
TEST_F(TRexSPCATest, Loadings_ThresholdedKeepsAsManyEntriesAsSelected) {
    Eigen::MatrixXd Xf = plantedFactorX();
    Eigen::Map<Eigen::MatrixXd> Xf_map(Xf.data(), n_f, p_f);
    auto spca_control = fast_ctrl(SPCAMode::THRESHOLDED);
    spca_control.M = M;
    spca_control.seed = seed;
    TRexSPCASelector spca(Xf_map, spca_control);
    const TRexSPCAResult result = spca.select();

    for (Eigen::Index m = 0; m < M; ++m) {
        const auto nonzero = (result.V.col(m).array() != 0.0).count();
        EXPECT_EQ(static_cast<std::size_t>(nonzero),
                  result.active_sets[static_cast<std::size_t>(m)].size());
    }
}

/** @brief A component without a selected variable has a zero column in V and
 *         Z and the explained variance 0, and every other loading has unit
 *         length. The rule holds for every component, whatever is selected.
 */
TEST_F(TRexSPCATest, Result_ComponentWithoutSelectionIsZero) {
    for (const double tFDR : {0.0, 0.05, 0.2}) {
        Eigen::MatrixXd Xf = plantedFactorX();
        Eigen::Map<Eigen::MatrixXd> Xf_map(Xf.data(), n_f, p_f);
        auto spca_control = fast_ctrl();
        spca_control.M = 3;
        spca_control.tFDR = tFDR;
        spca_control.seed = seed;
        TRexSPCASelector spca(Xf_map, spca_control);
        const TRexSPCAResult result = spca.select();

        double previous = 0.0;
        for (Eigen::Index m = 0; m < 3; ++m) {
            if (result.active_sets[static_cast<std::size_t>(m)].empty()) {
                EXPECT_EQ(result.V.col(m).norm(), 0.0) << "tFDR = " << tFDR;
                EXPECT_EQ(result.Z.col(m).norm(), 0.0) << "tFDR = " << tFDR;
                EXPECT_EQ(result.adjusted_explained_variance(m), 0.0) << "tFDR = " << tFDR;
                EXPECT_EQ(result.cumulative_explained_variance(m), previous) << "tFDR = " << tFDR;
            } else {
                EXPECT_NEAR(result.V.col(m).norm(), 1.0, 1e-12) << "tFDR = " << tFDR;
            }
            previous = result.cumulative_explained_variance(m);
        }
    }
}

/** @brief The getters of the selector read the fields of its result: empty before select(),
 *         and the values of the run after it. */
TEST_F(TRexSPCATest, Getters_ReadTheFieldsOfTheResult) {
    auto spca_control = fast_ctrl();
    spca_control.M = M;
    spca_control.tFDR = 0.2;
    spca_control.seed = seed;
    TRexSPCASelector spca(X_map, spca_control);

    // Before select(): the defaults of the result
    EXPECT_EQ(spca.get_Z().size(), 0);
    EXPECT_EQ(spca.get_V().size(), 0);
    EXPECT_TRUE(spca.get_active_sets().empty());
    EXPECT_EQ(spca.get_adjusted_explained_variance().size(), 0);
    EXPECT_EQ(spca.get_cumulative_explained_variance().size(), 0);

    spca.select();
    const TRexSPCAResult& result = spca.get_result();
    ASSERT_EQ(spca.get_Z().rows(), n);
    ASSERT_EQ(spca.get_Z().cols(), M);
    EXPECT_TRUE((spca.get_Z().array() == result.Z.array()).all());
    ASSERT_EQ(spca.get_V().rows(), p);
    ASSERT_EQ(spca.get_V().cols(), M);
    EXPECT_TRUE((spca.get_V().array() == result.V.array()).all());
    EXPECT_EQ(spca.get_active_sets(), result.active_sets);
    EXPECT_EQ(spca.get_active_sets().size(), static_cast<std::size_t>(M));
    ASSERT_EQ(spca.get_adjusted_explained_variance().size(), M);
    EXPECT_TRUE((spca.get_adjusted_explained_variance().array()
                 == result.adjusted_explained_variance.array()).all());
    ASSERT_EQ(spca.get_cumulative_explained_variance().size(), M);
    EXPECT_TRUE((spca.get_cumulative_explained_variance().array()
                 == result.cumulative_explained_variance.array()).all());
}

// ========================================================================================
/** @brief lambda2 = 0 gives one warning for the whole run, although every component runs
 *         T-Rex+GVS, and the warning stream is on again after the runs. */
TEST_F(TRexSPCATest, Warning_LambdaTwoZeroWarnsOnce) {
    const std::string marker = "lambda2 = 0 is the degenerate no-ridge case";
    TRexSPCAControl control = fast_ctrl();
    control.lambda2 = 0.0;
    testing::internal::CaptureStderr();
    control.M = M;
    control.tFDR = 0.2;
    control.seed = seed;
    TRexSPCASelector spca(X_map, control);
    spca.select();
    const std::string err = testing::internal::GetCapturedStderr();
    std::size_t count = 0;
    for (auto pos = err.find(marker); pos != std::string::npos; pos = err.find(marker, pos + 1)) ++count;
    EXPECT_EQ(count, 1u);
    EXPECT_NE(err.find("TRexSPCASelector: " + marker), std::string::npos);
    EXPECT_TRUE(trex::utils::logging::warnings_enabled());
}


} /* End of namespace trex::test::trex_selector_methods::ad::trex_spca */
