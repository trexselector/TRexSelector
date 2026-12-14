// ========================================================================================
/**
 * @file test_utils_dummy_scaling.cpp
 *
 * @brief Unit tests for dummy column scaling correctness (L2 and ZSCORE modes).
 *
 * @details The T-Rex FDR machinery requires every dummy column to live on the
 * SAME scale as the (identically normalized) predictor columns:
 *   - L2:     centered, unit L2 norm            (||d_c|| = 1)
 *   - ZSCORE: centered, unit sample SD          (||d_c|| = sqrt(n-1))
 *
 * A dummy column on the wrong scale competes unfairly in the max-correlation
 * selection and silently biases the FDP estimate. These tests pin the scaling
 * invariant on every generation path (initial blocks, HCONCAT expansions,
 * PERMUTATION base + expansions) and verify that row permutations preserve
 * both the scaling and the exact column content.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

// project includes
#include <utils/datageneration/utils_dummygen.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_data_normalizer.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_dummy_generator.hpp>
#include <utils/logging/logger.hpp>

// Eigen includes
#include <Eigen/Dense>

// ========================================================================================

// Embed into test namespace
namespace trex::test::utils::dummyscaling {

namespace dummygen = trex::utils::datageneration::dummygen;
namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
using trex::trex_selector_methods::ad::utils::dummy_generator::DummyGenerator;

namespace {

/** @brief Expected column norm for a scaling mode on n rows. */
double expectedNorm(dn::ScalingMode mode, Eigen::Index n) {
    return (mode == dn::ScalingMode::ZSCORE)
        ? std::sqrt(static_cast<double>(n - 1))
        : 1.0;
}

/** @brief Assert every column of M is centered and on the mode's scale. */
void expectCenteredAndScaled(const Eigen::MatrixXd& M,
                             dn::ScalingMode mode,
                             const std::string& label,
                             double tol = 1e-10) {
    const double target = expectedNorm(mode, M.rows());
    for (Eigen::Index j = 0; j < M.cols(); ++j) {
        EXPECT_NEAR(M.col(j).mean(), 0.0, tol)
            << label << ": column " << j << " not centered";
        EXPECT_NEAR(M.col(j).norm(), target, tol * target)
            << label << ": column " << j << " off-scale";
    }
}

/** @brief True iff column a is an exact element permutation of column b. */
bool isElementPermutation(const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
    std::vector<double> sa(a.data(), a.data() + a.size());
    std::vector<double> sb(b.data(), b.data() + b.size());
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    return sa == sb;  // bitwise: permutation only reorders, never recomputes
}

struct ModeCase {
    dn::ScalingMode mode;
    const char* name;
};

const ModeCase kModes[] = {
    {dn::ScalingMode::L2,     "L2"},
    {dn::ScalingMode::ZSCORE, "ZSCORE"},
};

} // namespace

// ========================================================================================

/** @brief Initial generation: every column centered + on-scale, for both
 *         modes and several distributions. */
/** @brief Dummy columns without a scale are reported in one warning, whatever verbose says, with their number
 *  and the first of them. */
TEST(DummyScaling, ColumnsWithoutScaleAreReportedInOneWarning) {
    Eigen::MatrixXd M = Eigen::MatrixXd::Random(20, 5);
    M.col(1).setConstant(2.0);
    M.col(3).setZero();
    trex::utils::logging::ScopedWarningCollector collector;
    dn::center_and_l2_normalize_matrix(M, 1e-12, /*verbose=*/false, dn::ScalingMode::L2, 1);
    const std::vector<std::string> texts = collector.take();
    ASSERT_EQ(texts.size(), 1u);
    EXPECT_EQ(texts[0],
              "TRex data normalizer: 2 dummy column(s) have a scale near zero and are not normalized. The "
              "first is column 1 (0-based).");

    Eigen::MatrixXd good = Eigen::MatrixXd::Random(20, 5);
    dn::center_and_l2_normalize_matrix(good, 1e-12, /*verbose=*/true, dn::ScalingMode::L2, 1);
    EXPECT_TRUE(collector.take().empty());
}

TEST(DummyScaling, GenerateAndStoreColumnsCenteredAndScaled) {
    const std::size_t n = 40, p = 25, K = 3;

    const dummygen::DummyDistribution dists[] = {
        dummygen::DummyDistribution::normal(),
        dummygen::DummyDistribution::uniform(),
        dummygen::DummyDistribution::rademacher(),
    };

    for (const auto& mc : kModes) {
        for (const auto& dist : dists) {
            DummyGenerator gen(n, dist, /*seed=*/321, /*verbose=*/false, mc.mode);
            gen.generate_and_store(K, p, /*l_tag=*/0);
            for (std::size_t k = 0; k < K; ++k) {
                expectCenteredAndScaled(gen.get_stored(k), mc.mode,
                                        std::string(mc.name) + "/initial k="
                                            + std::to_string(k));
            }
        }
    }
}


/** @brief ScalingMode::NONE is the user-managed design convention; the
 *         dummies keep the unit-L2 standard, so a NONE generator must be
 *         bit-identical to the L2 generator with the same seed. */
TEST(DummyScaling, NoneMapsDummiesToTheUnitL2Standard) {
    const std::size_t n = 40, p = 25, K = 3;

    DummyGenerator gen_none(n, dummygen::DummyDistribution::normal(),
                            /*seed=*/321, /*verbose=*/false, dn::ScalingMode::NONE);
    DummyGenerator gen_l2(n, dummygen::DummyDistribution::normal(),
                          /*seed=*/321, /*verbose=*/false, dn::ScalingMode::L2);
    gen_none.generate_and_store(K, p, /*l_tag=*/0);
    gen_l2.generate_and_store(K, p, /*l_tag=*/0);

    for (std::size_t k = 0; k < K; ++k) {
        expectCenteredAndScaled(gen_none.get_stored(k), dn::ScalingMode::L2,
                                "NONE/initial k=" + std::to_string(k));
        EXPECT_TRUE(gen_none.get_stored(k) == gen_l2.get_stored(k))
            << "NONE dummies differ from L2 dummies for k=" << k;
    }
}


/** @brief HCONCAT expansions: appended blocks must satisfy the same scaling
 *         invariant as the initial block (expand_into normalizes only the new
 *         block — this test catches any miss). */
TEST(DummyScaling, ExpandStoredKeepsAllBlocksOnScale) {
    const std::size_t n = 35, p = 20, K = 2, L_max = 5;

    for (const auto& mc : kModes) {
        DummyGenerator gen(n, dummygen::DummyDistribution::normal(),
                           /*seed=*/11, /*verbose=*/false, mc.mode);
        gen.generate_and_store(K, p, /*l_tag=*/0);
        for (std::size_t L = 2; L <= L_max; ++L) { gen.expand_stored(p); }

        for (std::size_t k = 0; k < K; ++k) {
            ASSERT_EQ(gen.get_stored(k).cols(),
                      static_cast<Eigen::Index>(L_max * p));
            expectCenteredAndScaled(gen.get_stored(k), mc.mode,
                                    std::string(mc.name) + "/expanded k="
                                        + std::to_string(k));
        }
    }
}


/** @brief PERMUTATION: row-permuted variants must preserve centering, the
 *         mode's scale, and the exact multiset of column entries (a
 *         permutation reorders — it must never rescale or recompute). */
TEST(DummyScaling, PermutationPreservesScaleAndContentExactly) {
    const std::size_t n = 30, p = 15, K = 5;

    for (const auto& mc : kModes) {
        DummyGenerator gen(n, dummygen::DummyDistribution::normal(),
                           /*seed=*/7, /*verbose=*/false, mc.mode);

        const std::size_t base_id = 99u;
        Eigen::MatrixXd base = gen.generate(p, base_id);
        gen.store_base_dummies(base, base_id);

        for (std::size_t k = 0; k < K; ++k) {
            const Eigen::MatrixXd Dk = gen.get_permuted(k, p);

            // Scaling preserved (fp-exact up to summation order)
            expectCenteredAndScaled(Dk, mc.mode,
                                    std::string(mc.name) + "/permuted k="
                                        + std::to_string(k), 1e-12);

            // Content preserved: each column is an exact element permutation
            for (Eigen::Index j = 0; j < Dk.cols(); ++j) {
                EXPECT_TRUE(isElementPermutation(Dk.col(j), base.col(j)))
                    << mc.name << ": permuted column " << j
                    << " is not an element permutation of the base (k="
                    << k << ")";
            }
        }

        // k = 0 must be the base verbatim
        EXPECT_TRUE(gen.get_permuted(0, p) == base);
    }
}


/** @brief PERMUTATION base expansion: the grown base must be fully on-scale
 *         in both modes, and permuted variants of the grown base likewise. */
TEST(DummyScaling, ExpandBaseDummiesGrownBaseOnScale) {
    const std::size_t n = 30, p = 15, L_max = 4;

    for (const auto& mc : kModes) {
        DummyGenerator gen(n, dummygen::DummyDistribution::normal(),
                           /*seed=*/13, /*verbose=*/false, mc.mode);

        const std::size_t base_id = 5u;
        gen.store_base_dummies(gen.generate(p, base_id), base_id);
        for (std::size_t L = 2; L <= L_max; ++L) { gen.expand_base_dummies(p); }

        const Eigen::MatrixXd grown = gen.get_permuted(0, L_max * p);
        expectCenteredAndScaled(grown, mc.mode,
                                std::string(mc.name) + "/grown base");

        const Eigen::MatrixXd permuted = gen.get_permuted(2, L_max * p);
        expectCenteredAndScaled(permuted, mc.mode,
                                std::string(mc.name) + "/permuted grown base",
                                1e-12);
    }
}


/** @brief mmap parity: permute_into must produce the identical matrix as
 *         get_permuted for every experiment (scaling rides along). */
TEST(DummyScaling, PermuteIntoMatchesGetPermuted) {
    const std::size_t n = 25, p = 12, K = 4;

    for (const auto& mc : kModes) {
        DummyGenerator gen(n, dummygen::DummyDistribution::normal(),
                           /*seed=*/3, /*verbose=*/false, mc.mode);
        const std::size_t base_id = 17u;
        gen.store_base_dummies(gen.generate(p, base_id), base_id);

        for (std::size_t k = 0; k < K; ++k) {
            Eigen::MatrixXd target(n, p);
            gen.permute_into(target, k, p);
            EXPECT_TRUE(target == gen.get_permuted(k, p))
                << mc.name << ": permute_into != get_permuted at k=" << k;
        }
    }
}


/** @brief X and dummies must share one convention: the dummy normalizer and
 *         the X normalizer must place columns on the identical scale for the
 *         same mode (guards against convention drift, e.g. sqrt(n) vs
 *         sqrt(n-1) in ZSCORE). */
TEST(DummyScaling, XAndDummyNormalizersAgreeOnScale) {
    const Eigen::Index n = 50, p = 8;

    for (const auto& mc : kModes) {
        // Same raw matrix through both normalizers
        Eigen::MatrixXd raw = Eigen::MatrixXd::Random(n, p) * 3.7;
        raw.array() += 1.5;  // nonzero means so centering matters

        Eigen::MatrixXd as_X = raw;
        dn::NormalizationParams params;
        dn::center_and_l2_normalize_X(as_X, params,
                                  std::numeric_limits<double>::epsilon(),
                                  false, mc.mode);

        Eigen::MatrixXd as_D = raw;
        dn::center_and_l2_normalize_matrix(as_D,
                                       std::numeric_limits<double>::epsilon(),
                                       false, mc.mode);

        EXPECT_TRUE(as_X.isApprox(as_D, 1e-14))
            << mc.name << ": X-normalizer and dummy-normalizer diverge";
    }
}

// ========================================================================================
} /* End of namespace trex::test::utils::dummyscaling */
