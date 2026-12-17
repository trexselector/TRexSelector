// =============================================================================
// test_trex_biobank_screening.cpp
// =============================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>

// std includes
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// project trex includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>
#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>

// ===================================================================================

// Embed into test namespace
namespace trex::test::trex_selector_methods::ad::trex_biobank_screening {

// Namespace aliases for convenience
using namespace trex::trex_selector_methods::ad::trex_core;
using namespace trex::trex_selector_methods::ad::trex_screening;
using namespace trex::trex_selector_methods::ad::trex_biobank_screening;


// ===================================================================================


class TRexBiobankScreeningTest : public ::testing::Test {
protected:
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    Eigen::MatrixXd Y_matrix;

    Eigen::Map<Eigen::MatrixXd> X_map;
    Eigen::Map<Eigen::VectorXd> y_map;
    Eigen::Map<Eigen::MatrixXd> Y_matrix_map;

    TRexBiobankScreeningTest()
        : X(Eigen::MatrixXd::Random(50, 20)),
          y(Eigen::VectorXd::Random(50)),
          Y_matrix(Eigen::MatrixXd::Random(50, 3)),
          X_map(X.data(), X.rows(), X.cols()),
          y_map(y.data(), y.size()),
          Y_matrix_map(Y_matrix.data(), Y_matrix.rows(), Y_matrix.cols()) {}
};


/** @brief A call of the entry of the other form is a std::logic_error, and each text names the
 *         construction of the selector and the method to use. */
TEST_F(TRexBiobankScreeningTest, Validation_ThrowsOnMismatchedPhenotypeCalls) {
    TRexBiobankScreeningControl control;
    const auto message_of = [](const auto& call) {
        try {
            call();
        } catch (const std::logic_error& e) {
            return std::string(e.what());
        }
        return std::string("no error");
    };

    // Single Phenotype constructor
    TRexBiobankScreeningSelector single_pheno_selector(X_map, y_map, control);
    EXPECT_THROW(single_pheno_selector.screen_phenotypes(), std::logic_error);
    EXPECT_EQ(message_of([&] { single_pheno_selector.screen_phenotypes(); }),
              "TRexBiobankScreeningSelector: screen_phenotypes() called on a selector with a response "
              "vector y. Use screen_phenotype().");

    // Multiple Phenotype constructor
    TRexBiobankScreeningSelector multi_pheno_selector(X_map, Y_matrix_map, control);
    EXPECT_THROW(multi_pheno_selector.screen_phenotype(), std::logic_error);
    EXPECT_EQ(message_of([&] { multi_pheno_selector.screen_phenotype(); }),
              "TRexBiobankScreeningSelector: screen_phenotype() called on a selector with a response "
              "matrix Y. Use screen_phenotypes().");
}


/** @brief Standard single execution works cleanly */
TEST_F(TRexBiobankScreeningTest, Execution_SinglePhenotypeDoesNotThrow) {
    TRexBiobankScreeningControl control;
    control.screening_method = ScreeningMethod::TREX;

    // As identified, we must override internal defaults to standard!
    control.lloop_strategy = LLoopStrategy::STANDARD;
    control.K = 5;

    TRexBiobankScreeningSelector selector(X_map, y_map, control);
    EXPECT_NO_THROW({
        auto result = selector.screen_phenotype();
    });
}


/** @brief select() gives the results of screen_phenotypes() for a response matrix and the one
 *         result of screen_phenotype() for a response vector. */
TEST_F(TRexBiobankScreeningTest, Select_GivesTheResultsOfEveryPhenotype) {
    TRexBiobankScreeningControl control;
    control.R_boot = 100;
    control.K = 5;
    const int seed = 3;
    const auto same = [](const TRexBiobankScreeningResult& a, const TRexBiobankScreeningResult& b) {
        return a.phenotype_index == b.phenotype_index && a.selected_indices == b.selected_indices
            && a.estimated_FDR == b.estimated_FDR && a.method_used == b.method_used
            && a.estimated_FDR_ordinary == b.estimated_FDR_ordinary
            && a.estimated_FDR_bootstrap == b.estimated_FDR_bootstrap
            && a.selected_indices_ordinary == b.selected_indices_ordinary
            && a.selected_indices_bootstrap == b.selected_indices_bootstrap
            && a.fallback_used == b.fallback_used;
    };

    // A response matrix: one result per column
    Eigen::MatrixXd X_copy = X;
    Eigen::Map<Eigen::MatrixXd> X_copy_map(X_copy.data(), X_copy.rows(), X_copy.cols());
    control.seed = seed;
    TRexBiobankScreeningSelector by_old(X_copy_map, Y_matrix_map, control);
    const auto expected = by_old.screen_phenotypes();
    TRexBiobankScreeningSelector by_select(X_map, Y_matrix_map, control);
    const auto results = by_select.select();
    ASSERT_EQ(results.size(), expected.size());
    ASSERT_EQ(results.size(), 3u);
    for (std::size_t k = 0; k < results.size(); ++k) {
        EXPECT_TRUE(same(results[k], expected[k])) << "phenotype " << k;
    }

    // A response vector: one result
    TRexBiobankScreeningSelector single_old(X_copy_map, y_map, control);
    const auto expected_single = single_old.screen_phenotype();
    TRexBiobankScreeningSelector single_select(X_map, y_map, control);
    const auto single = single_select.select();
    ASSERT_EQ(single.size(), 1u);
    EXPECT_TRUE(same(single[0], expected_single));
    const auto statistics = single_select.get_statistics(single);
    EXPECT_EQ(statistics.num_phenotypes, 1u);
}


namespace {

/** @brief Probe exposing the seed derivation for testing. */
class BiobankScreenTRexProbe : public TRexBiobankScreeningSelector {
public:
    using TRexBiobankScreeningSelector::TRexBiobankScreeningSelector;
    using TRexBiobankScreeningSelector::phenotype_seed;
};

} // namespace


/** @brief Phenotype i runs with seed + i. Phenotype 0 keeps the seed, a
 *  negative seed is passed on, and the sum stays a non-negative int. */
TEST_F(TRexBiobankScreeningTest, Seed_PhenotypeSeedDerivation) {
    TRexBiobankScreeningControl control;

    control.seed = 11;
    BiobankScreenTRexProbe seeded(X_map, Y_matrix_map, control);
    EXPECT_EQ(seeded.phenotype_seed(0), 11);
    EXPECT_EQ(seeded.phenotype_seed(1), 12);
    EXPECT_EQ(seeded.phenotype_seed(250), 261);

    control.seed = -1;
    BiobankScreenTRexProbe random(X_map, Y_matrix_map, control);
    EXPECT_EQ(random.phenotype_seed(0), -1);
    EXPECT_EQ(random.phenotype_seed(7), -1);

    const int largest = std::numeric_limits<int>::max();
    control.seed = largest;
    BiobankScreenTRexProbe wrapped(X_map, Y_matrix_map, control);
    EXPECT_EQ(wrapped.phenotype_seed(0), largest);
    EXPECT_EQ(wrapped.phenotype_seed(1), 0);
    EXPECT_EQ(wrapped.phenotype_seed(3), 2);
}


/** @brief The phenotypes draw independent dummies, and each one is reproduced
 *  by a single-phenotype run with its seed. The screening of a noise response
 *  has few outcomes, and most seeds give the same one, so the single runs go
 *  on until a seed changes the result. The copies of the response then have
 *  to reproduce every single run. */
TEST(TRexBiobankScreeningSeedTest, Execution_PhenotypesUseIndependentSeeds) {
    // Uniform data from the raw output of the generator, the same on every platform
    std::mt19937 rng(31);
    auto uniform = [&rng]() { return (static_cast<double>(rng()) + 0.5) / 4294967296.0 - 0.5; };
    const Eigen::Index n = 80;
    const Eigen::Index p = 40;
    Eigen::MatrixXd X(n, p);
    Eigen::VectorXd y(n);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) { X(i, j) = uniform(); }
    }
    for (Eigen::Index i = 0; i < n; ++i) { y(i) = uniform(); }

    TRexBiobankScreeningControl control;
    control.R_boot = 100;
    control.K = 10;
    const int seed = 11;

    auto single = [&](int run_seed) {
        Eigen::MatrixXd X_run = X;
        Eigen::VectorXd y_run = y;
        Eigen::Map<Eigen::MatrixXd> X_map(X_run.data(), X_run.rows(), X_run.cols());
        Eigen::Map<Eigen::VectorXd> y_map(y_run.data(), y_run.size());
        control.seed = run_seed;
        TRexBiobankScreeningSelector selector(X_map, y_map, control);
        return selector.screen_phenotype();
    };
    auto same = [](const TRexBiobankScreeningResult& a, const TRexBiobankScreeningResult& b) {
        return a.selected_indices == b.selected_indices
            && a.selected_indices_ordinary == b.selected_indices_ordinary
            && a.selected_indices_bootstrap == b.selected_indices_bootstrap
            && a.estimated_FDR_ordinary == b.estimated_FDR_ordinary
            && a.estimated_FDR_bootstrap == b.estimated_FDR_bootstrap
            && a.method_used == b.method_used;
    };

    // The single runs, up to the first seed that changes the result
    const std::size_t limit = 1000;
    std::vector<TRexBiobankScreeningResult> singles;
    singles.push_back(single(seed));
    while (singles.size() < limit && same(singles.back(), singles.front())) {
        singles.push_back(single(seed + static_cast<int>(singles.size())));
    }
    ASSERT_FALSE(same(singles.back(), singles.front())) << "1,000 seeds in a row gave one result.";
    const Eigen::Index copies = static_cast<Eigen::Index>(singles.size());
    RecordProperty("copies", static_cast<int>(copies));

    // With one shared dummy draw the last copy would equal the first
    Eigen::MatrixXd X_run = X;
    Eigen::MatrixXd Y = y.replicate(1, copies);
    Eigen::Map<Eigen::MatrixXd> X_map(X_run.data(), X_run.rows(), X_run.cols());
    Eigen::Map<Eigen::MatrixXd> Y_map(Y.data(), Y.rows(), Y.cols());
    control.seed = seed;
    TRexBiobankScreeningSelector selector(X_map, Y_map, control);
    const auto results = selector.screen_phenotypes();
    ASSERT_EQ(results.size(), singles.size());

    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& expected = singles[i];
        EXPECT_EQ(results[i].selected_indices, expected.selected_indices) << "phenotype " << i;
        EXPECT_EQ(results[i].selected_indices_ordinary, expected.selected_indices_ordinary);
        EXPECT_EQ(results[i].selected_indices_bootstrap, expected.selected_indices_bootstrap);
        EXPECT_DOUBLE_EQ(results[i].estimated_FDR_ordinary, expected.estimated_FDR_ordinary);
        EXPECT_DOUBLE_EQ(results[i].estimated_FDR_bootstrap, expected.estimated_FDR_bootstrap);
        EXPECT_EQ(results[i].method_used, expected.method_used);
    }
}


/** @brief An empty screening result reports an estimated FDR of 0, and the
 *  workflow never accepts it: an empty set that its window accepts goes to the
 *  T-Rex selector (step 2.3 of Algorithm 1), as does one outside the window.
 *  The windows from 0 accept the estimate 0, the default one does not. */
TEST(TRexBiobankScreeningEstimateTest, Execution_EmptyScreeningFallsBack) {
    std::srand(23);
    const Eigen::Index n = 80;
    const Eigen::Index p = 40;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    const Eigen::VectorXd noise = Eigen::VectorXd::Random(n);

    // Residual of the noise after the projection onto [1, X]: every variable
    // stays behind the first dummy, so the screening selects nothing.
    Eigen::MatrixXd basis(n, p + 1);
    basis << Eigen::VectorXd::Ones(n), X;
    const Eigen::VectorXd y = noise - basis * basis.colPivHouseholderQr().solve(noise);

    // Each run gets its own copies, because a selector standardizes its data in place
    const std::pair<double, double> windows[] = {{0.0, 0.15}, {0.0, 1.0}, {0.05, 0.15}};
    for (const auto& [lower, upper] : windows) {
        TRexBiobankScreeningControl control;
        control.lower_bound_FDR = lower;
        control.upper_bound_FDR = upper;
        control.R_boot = 100;
        control.K = 5;

        control.seed = 5;
        Eigen::MatrixXd X_run = X;
        Eigen::VectorXd y_run = y;
        Eigen::Map<Eigen::MatrixXd> X_map(X_run.data(), X_run.rows(), X_run.cols());
        Eigen::Map<Eigen::VectorXd> y_map(y_run.data(), y_run.size());
        TRexBiobankScreeningSelector selector(X_map, y_map, control);
        const auto result = selector.screen_phenotype();

        EXPECT_TRUE(result.selected_indices_ordinary.empty()) << "window [" << lower << ", " << upper << "]";
        EXPECT_TRUE(result.selected_indices_bootstrap.empty()) << "window [" << lower << ", " << upper << "]";
        EXPECT_EQ(result.estimated_FDR_ordinary, 0.0);
        EXPECT_EQ(result.estimated_FDR_bootstrap, 0.0);
        EXPECT_TRUE(result.fallback_used) << "window [" << lower << ", " << upper << "]";
        EXPECT_EQ(result.method_used, "T-Rex (fallback)");

        // A fallback result reports the target level, and the flag marks it.
        EXPECT_DOUBLE_EQ(result.estimated_FDR, 0.1);   // the target level tFDR of the selector
    }
}


/** @brief The decision rule of the class documentation: a variant is accepted
 *  inside the bounds, the larger accepted estimate wins, the bootstrap variant
 *  on a tie, and the T-Rex selector runs otherwise. Both variants are computed
 *  whatever use_bootstrap_ci says. */
TEST_F(TRexBiobankScreeningTest, Execution_FollowsTheDocumentedDecisionRule) {
    auto run = [&](double lower, double upper, bool use_bootstrap) {
        TRexBiobankScreeningControl control;
        control.lower_bound_FDR = lower;
        control.upper_bound_FDR = upper;
        control.use_bootstrap_ci = use_bootstrap;
        control.R_boot = 100;
        control.K = 5;
        control.seed = 5;
        TRexBiobankScreeningSelector selector(X_map, y_map, control);
        return selector.screen_phenotype();
    };

    const std::pair<double, double> windows[] = {
        {0.01, 0.05}, {0.05, 0.15}, {0.1, 0.25}, {0.15, 0.3}, {0.2, 1.0}, {0.3, 0.5}};
    for (const auto& [lower, upper] : windows) {
        const auto res = run(lower, upper, false);
        const double ordinary = res.estimated_FDR_ordinary;
        const double bootstrap = res.estimated_FDR_bootstrap;
        const bool ok_ordinary = lower <= ordinary && ordinary <= upper;
        const bool ok_bootstrap = lower <= bootstrap && bootstrap <= upper;
        std::string expected = "T-Rex (fallback)";
        if (ok_bootstrap && (!ok_ordinary || bootstrap >= ordinary)) {
            expected = "Screen-TRex (bootstrap-CI)";
        } else if (ok_ordinary) {
            expected = "Screen-TRex (ordinary)";
        }
        EXPECT_EQ(res.method_used, expected) << "window [" << lower << ", " << upper << "]";
        EXPECT_EQ(res.fallback_used, expected == "T-Rex (fallback)");

        const auto with_flag = run(lower, upper, true);
        EXPECT_EQ(with_flag.method_used, res.method_used);
        EXPECT_EQ(with_flag.selected_indices, res.selected_indices);
        EXPECT_DOUBLE_EQ(with_flag.estimated_FDR_bootstrap, bootstrap);
    }
}


/** @brief Execute fallback testing under bounds that no estimate meets */
TEST_F(TRexBiobankScreeningTest, Execution_FallbackLogicActivation) {
    TRexBiobankScreeningControl control;
    // The decision logic abandons Screen-TRex: no estimate 1 / R lies in this window
    control.lower_bound_FDR = 0.0001;
    control.upper_bound_FDR = 0.0002;
    control.seed = 3;

    // Prevent the Screen-TRex components from crashing under SKIPL
    control.lloop_strategy = LLoopStrategy::STANDARD;
    control.K = 2; // Keep loop overhead low

    TRexBiobankScreeningSelector selector(X_map, y_map, control);
    auto result = selector.screen_phenotype();

    // Verify Algorithm 1 dumped us into the full T-Rex calculation tree
    EXPECT_EQ(result.method_used, "T-Rex (fallback)");
    EXPECT_TRUE(result.fallback_used);
}



/** @brief The response matrix Y is only read, so it may live in a
 *  memory-mapped file opened ReadOnly: the results equal those of the run
 *  on Y in memory and the file is as it was. */
TEST(TRexBiobankScreeningMemoryMappedTest, Execution_ReadsAReadOnlyMemoryMappedY) {
    namespace mm = trex::utils::memmap;
    namespace fs = std::filesystem;
    std::mt19937 rng(17);
    std::normal_distribution<double> N01(0.0, 1.0);
    const Eigen::Index n = 80;
    const Eigen::Index p = 40;
    const Eigen::Index q = 4;
    Eigen::MatrixXd X(n, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) { X(i, j) = N01(rng); }
    }
    Eigen::MatrixXd Y(n, q);
    for (Eigen::Index k = 0; k < q; ++k) {
        for (Eigen::Index i = 0; i < n; ++i) { Y(i, k) = 4.0 * X(i, k) - 3.0 * X(i, k + 10) + N01(rng); }
    }

    TRexBiobankScreeningControl control;
    control.R_boot = 100;
    control.K = 10;
    const int seed = 5;

    // The reference: Y in memory
    Eigen::MatrixXd X_memory = X;
    Eigen::MatrixXd Y_memory = Y;
    Eigen::Map<Eigen::MatrixXd> X_memory_map(X_memory.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> Y_memory_map(Y_memory.data(), n, q);
    control.seed = seed;
    TRexBiobankScreeningSelector reference(X_memory_map, Y_memory_map, control);
    const auto expected = reference.screen_phenotypes();

    const std::string file = (fs::path(::testing::TempDir()) / "biobank_readonly_Y.bin").string();
    fs::remove(file);
    {
        mm::MemoryMappedMatrix<double> writer(file, n, q, mm::AccessMode::READ_WRITE);
        writer.get_map() = Y;
    }
    {
        mm::MemoryMappedMatrix<double> mapped(file, n, q, mm::AccessMode::READ_ONLY);
        auto Y_map = mapped.get_reader_map();
        Eigen::MatrixXd X_run = X;
        Eigen::Map<Eigen::MatrixXd> X_map(X_run.data(), n, p);
        control.seed = seed;
        TRexBiobankScreeningSelector selector(X_map, Y_map, control);
        const auto results = selector.screen_phenotypes();

        ASSERT_EQ(results.size(), expected.size());
        for (std::size_t k = 0; k < results.size(); ++k) {
            EXPECT_EQ(results[k].selected_indices, expected[k].selected_indices) << "phenotype " << k;
            EXPECT_EQ(results[k].method_used, expected[k].method_used) << "phenotype " << k;
        }
        EXPECT_TRUE(mapped.get_reader_map() == Y);
    }
    fs::remove(file);
}

// ===================================================================================
} /* End of namespace trex::test::trex_selector_methods::ad::trex_biobank_screening */
