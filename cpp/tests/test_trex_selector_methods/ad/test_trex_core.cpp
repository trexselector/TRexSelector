// ========================================================================================
// test_trex_core.cpp
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>

// std includes
#include <algorithm>
#include <filesystem>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

// project trex includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_temp_dir_manager.hpp>

// project utils includes
#include <utils/datageneration/utils_datagen.hpp>
#include <utils/openmp/utils_openmp.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::trex_selector_methods::ad::trex_core {

// Namespace aliases for convenience
using namespace trex::trex_selector_methods::ad::trex_core;
using namespace trex::utils::datageneration::datagen;
namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;

// ========================================================================================


/**
 * @brief Helper to set up TRexSelector boilerplate for testing.
 *
 * @param n Number of samples
 * @param p Number of features
 * @param solver Solver type for TRex
 * @param l_strategy L loop strategy
 * @param multi_threaded Whether to use multi-threading
 */
void run_trex_core_test(Eigen::Index n,
                        Eigen::Index p,
                        disp::TSolverType solver = disp::TSolverType::TLARS,
                        LLoopStrategy l_strategy = LLoopStrategy::HCONCAT,
                        bool multi_threaded = false)
{
    // Explicit vectors prevent template resolution errors in the constructor
    std::vector<std::size_t> support = {1, 2, 3};
    std::vector<double> coefs = {5.0, -3.0, 2.0};

    SyntheticData data(n, p, support, coefs, 1.0, 42);

    auto X = data.get_X();
    auto y = data.get_y();

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexControl trex_ctrl;
    trex_ctrl.K = 3; // Keep K small for fast testing
    trex_ctrl.max_dummy_multiplier = 2;
    trex_ctrl.solver_type = solver;
    trex_ctrl.lloop_strategy = l_strategy;

    if (multi_threaded) {
        trex_ctrl.parallel_rnd_experiments = true;
        trex_ctrl.max_outer_threads = 2;
    }

    trex_ctrl.seed = 42;
    trex_ctrl.verbose = false;
    TRexSelector trex(X_map, y_map, trex_ctrl);

    // Assert configuration getters
    EXPECT_EQ(trex.get_tFDR(), 0.1);
    EXPECT_EQ(trex.get_K(), 3);
    EXPECT_EQ(trex.get_max_dummy_multiplier(), 2);

    // Test the select() execution safely
    auto result = trex.select();

    // Dimensions shouldn't crash and MUST match `p`
    EXPECT_EQ(result.Phi_prime.size(), p);
    EXPECT_GE(result.selected_var.size(), 0);

    if (result.T_stop > 0) {
        EXPECT_EQ(result.Phi_mat.cols(), p);
        EXPECT_EQ(result.Phi_mat.rows(), result.T_stop);
    }

    // Phi_prime is capped at 1 and may be negative (no lower clamp, see compute_Phi_prime)
    for (Eigen::Index j = 0; j < p; ++j) {
        EXPECT_LE(result.Phi_prime(j), 1.0);
    }
}

/** @brief Test TRexSelector with low-dimensional data. */
/** @brief The penalty of the elastic nets and the step of TAFS have one
 *  default, inside a selector and in the stand-alone solver. The two
 *  tolerances differ on purpose. */
TEST(TRexCoreTest, SolverDefaultsOfTheSelectorMatchTheSolverOptions) {
    const TRexControl ctrl;
    const trex::tsolvers::ad::TSolverOptions opts;

    EXPECT_DOUBLE_EQ(opts.lambda2, 0.1);
    EXPECT_DOUBLE_EQ(opts.rho_afs, 0.3);
    EXPECT_DOUBLE_EQ(ctrl.solver_params.lambda2, opts.lambda2);
    EXPECT_DOUBLE_EQ(ctrl.solver_params.rho_afs, opts.rho_afs);

    EXPECT_DOUBLE_EQ(ctrl.solver_params.tol, 1e-6);
    EXPECT_DOUBLE_EQ(opts.tol, std::numeric_limits<double>::epsilon());
}


TEST(TRexCoreTest, LowDimensional) {
    run_trex_core_test(300, 100);
}


/** @brief Test TRexSelector with high-dimensional data. */
TEST(TRexCoreTest, HighDimensional) {
    run_trex_core_test(150, 300);
}


/** @brief Test TRexSelector with TLASSO solver. */
TEST(TRexCoreTest, Param_Solvers_TLASSO) {
    run_trex_core_test(150, 200, disp::TSolverType::TLASSO);
}


/** @brief Test TRexSelector with the row-augmented elastic net (TENET_AUG). */
TEST(TRexCoreTest, Param_Solvers_TENET_AUG) {
    run_trex_core_test(150, 200, disp::TSolverType::TENET_AUG);
}


/** @brief A select-time C++ exception must surface as a catchable exception,
 *  not a process abort. Regression test for the OpenMP structured-block
 *  rule: an exception may not leave an `omp parallel` region — even an
 *  INACTIVE one (`if(false)`, single thread) — or the runtime calls
 *  std::terminate, which killed the R host session before the runner and
 *  GVS loops gained the capture-and-rethrow discipline. T-AFS refuses a
 *  step of 0 inside the experiment loop, while the selector admits
 *  [0, 1], which makes it the trigger. */
TEST(TRexCoreTest, SelectTimeThrowPropagatesInsteadOfTerminating) {
    std::vector<std::size_t> support = {1, 2, 3};
    std::vector<double> coefs = {5.0, -3.0, 2.0};
    SyntheticData data(60, 20, support, coefs, 1.0, 42);

    auto X = data.get_X();
    auto y = data.get_y();
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexControl trex_ctrl;
    trex_ctrl.K = 3;
    trex_ctrl.max_dummy_multiplier = 2;
    trex_ctrl.solver_type = disp::TSolverType::TAFS;
    trex_ctrl.solver_params.rho_afs = 0.0;

    // Serial path (parallel_rnd_experiments = false): the omp region is
    // inactive but still a structured block.
    trex_ctrl.seed = 42;
    trex_ctrl.verbose = false;
    TRexSelector trex(X_map, y_map, trex_ctrl);
    EXPECT_THROW(trex.select(), std::invalid_argument);

    // Parallel path: the same discipline must hold with live threads.
    TRexControl par_ctrl = trex_ctrl;
    par_ctrl.parallel_rnd_experiments = true;
    par_ctrl.max_outer_threads = 2;
    SyntheticData data2(60, 20, support, coefs, 1.0, 42);
    auto X2 = data2.get_X();
    auto y2 = data2.get_y();
    Eigen::Map<Eigen::MatrixXd> X2_map(X2.data(), X2.rows(), X2.cols());
    Eigen::Map<Eigen::VectorXd> y2_map(y2.data(), y2.size());
    par_ctrl.seed = 42;
    par_ctrl.verbose = false;
    TRexSelector trex_par(X2_map, y2_map, par_ctrl);
    EXPECT_THROW(trex_par.select(), std::invalid_argument);
}


/** @brief TENET_AUG is the row-augmented formulation of the SAME elastic-net
 *  problem TENET solves via the Gram-based path (proved equivalent for
 *  lambda2 >= 0), so with identical data and seed the two must select the
 *  same variables in the core selector. */
TEST(TRexCoreTest, Equivalence_TenetAugMatchesTenet) {

    auto run_with = [](disp::TSolverType solver) {
        std::vector<std::size_t> support = {1, 2, 3};
        std::vector<double> coefs = {5.0, -3.0, 2.0};
        SyntheticData data(150, 60, support, coefs, 1.0, 42);

        auto X = data.get_X();
        auto y = data.get_y();
        Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

        TRexControl trex_ctrl;
        trex_ctrl.K = 3;
        trex_ctrl.max_dummy_multiplier = 2;
        trex_ctrl.solver_type = solver;

        trex_ctrl.seed = 42;
        trex_ctrl.verbose = false;
        TRexSelector trex(X_map, y_map, trex_ctrl);
        return trex.select().selected_var;
    };

    const auto sel_tenet = run_with(disp::TSolverType::TENET);
    const auto sel_aug   = run_with(disp::TSolverType::TENET_AUG);

    ASSERT_EQ(sel_tenet.size(), sel_aug.size());
    EXPECT_TRUE((sel_tenet.array() == sel_aug.array()).all())
        << "TENET_AUG selection diverged from TENET in the core selector.";
}


/** @brief Test TRexSelector with SKIPL L loop strategy. */
TEST(TRexCoreTest, Param_LStrategies_SKIPL) {
    run_trex_core_test(150, 200, disp::TSolverType::TLARS,
                       LLoopStrategy::SKIPL);
}


/** @brief Test TRexSelector with concurrency enabled. */
TEST(TRexCoreTest, Param_Concurrency) {
    // Parallel random experiments on two threads
    run_trex_core_test(150, 200, disp::TSolverType::TLARS,
                       LLoopStrategy::HCONCAT, true);
}


/** @brief The thread options are validated at construction: a value below
 *  1 throws (0 included: there is no "every core" value), the outer count is
 *  capped at K, and the defaults are one thread each (no parallelism unless
 *  asked for). */
TEST(TRexCoreTest, ThreadOptionsResolveAtConstruction) {
    TRexControl ctrl;
    ctrl.K = 4;
    ctrl.resolve_thread_options();
    EXPECT_EQ(ctrl.max_outer_threads, 1);
    EXPECT_EQ(ctrl.max_inner_threads, 1);

    TRexControl zero_outer;
    zero_outer.K = 4;
    zero_outer.max_outer_threads = 0;
    EXPECT_THROW(zero_outer.resolve_thread_options(), std::invalid_argument);
    TRexControl zero_inner;
    zero_inner.K = 4;
    zero_inner.max_inner_threads = 0;
    EXPECT_THROW(zero_inner.resolve_thread_options(), std::invalid_argument);

    TRexControl capped;
    capped.K = 2;
    capped.max_outer_threads = 64;
    capped.resolve_thread_options();
    EXPECT_EQ(capped.max_outer_threads, 2);

    TRexControl negative;
    negative.max_inner_threads = -1;
    EXPECT_THROW(negative.resolve_thread_options(), std::invalid_argument);

    std::vector<std::size_t> support = {1, 2, 3};
    std::vector<double> coefs = {5.0, -3.0, 2.0};
    SyntheticData data(60, 20, support, coefs, 1.0, 42);
    auto X = data.get_X();
    auto y = data.get_y();
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
    TRexControl bad;
    bad.max_outer_threads = -2;
    bad.seed = 42;
    bad.verbose = false;
    EXPECT_THROW(TRexSelector(X_map, y_map, bad), std::invalid_argument);
}


/** @brief A seeded selector selects the same variables with the experiments
 *  in sequence and in parallel: every experiment derives its own seed, so
 *  the dummies do not depend on the thread that draws them. */
TEST(TRexCoreTest, ParallelExperimentsSelectAsSerial) {
    if (!trex::utils::openmp::is_available() || omp_get_num_procs() < 2) {
        GTEST_SKIP() << "needs OpenMP and at least two cores";
    }
    std::vector<std::size_t> support = {1, 2, 3};
    std::vector<double> coefs = {5.0, -3.0, 2.0};
    SyntheticData data(100, 40, support, coefs, 1.0, 42);
    auto X = data.get_X();
    auto y = data.get_y();

    auto run = [&](bool parallel, int outer, int inner) {
        Eigen::MatrixXd Xc = X;
        Eigen::VectorXd yc = y;
        Eigen::Map<Eigen::MatrixXd> X_map(Xc.data(), Xc.rows(), Xc.cols());
        Eigen::Map<Eigen::VectorXd> y_map(yc.data(), yc.size());
        TRexControl ctrl;
        ctrl.K = 4;
        ctrl.max_dummy_multiplier = 2;
        ctrl.parallel_rnd_experiments = parallel;
        ctrl.max_outer_threads = outer;
        ctrl.max_inner_threads = inner;
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexSelector trex(X_map, y_map, ctrl);
        return trex.select().selected_var;
    };

    const auto serial   = run(false, 1, 1);
    const auto parallel = run(true, 2, 1);
    const auto budget   = run(false, 1, 2);
    ASSERT_EQ(serial.size(), parallel.size());
    EXPECT_TRUE((serial.array() == parallel.array()).all())
        << "parallel experiments selected differently from the sequential run";
    EXPECT_TRUE((serial.array() == budget.array()).all())
        << "the solvers' thread budget changed the selection";
}


/** @brief Test TRexSelector with invalid input dimensions. */
TEST(TRexCoreTest, Exceptions_InvalidDimensions) {
    Eigen::MatrixXd X_empty(0, 0);
    Eigen::VectorXd y_empty(0);
    Eigen::Map<Eigen::MatrixXd> X_map(X_empty.data(), 0, 0);
    Eigen::Map<Eigen::VectorXd> y_map(y_empty.data(), 0);

    TRexControl trex_ctrl;
    EXPECT_THROW(TRexSelector(X_map, y_map, trex_ctrl),
                 std::invalid_argument);
}


/** @brief Test TRexSelector with mismatched input dimensions. */
TEST(TRexCoreTest, Exceptions_MismatchedDimensions) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(100, 50);
    Eigen::VectorXd y = Eigen::VectorXd::Random(99); // Mismatched
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexControl trex_ctrl;
    EXPECT_THROW(TRexSelector(X_map, y_map, trex_ctrl),
                 std::invalid_argument);
}


/** @brief Test TRexSelector with invalid parameters. */
TEST(TRexCoreTest, Exceptions_InvalidParameters) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(100, 50);
    Eigen::VectorXd y = Eigen::VectorXd::Random(100);
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexControl trex_ctrl;

    // Test invalid tFDR bounds
    trex_ctrl.tFDR = -0.1;
    EXPECT_THROW(TRexSelector(X_map, y_map, trex_ctrl),
                 std::invalid_argument);
    trex_ctrl.tFDR = 1.5;
    EXPECT_THROW(TRexSelector(X_map, y_map, trex_ctrl),
                 std::invalid_argument);
    trex_ctrl.tFDR = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(TRexSelector(X_map, y_map, trex_ctrl),
                 std::invalid_argument);

    // Test invalid K
    trex_ctrl.K = 0;
    trex_ctrl.tFDR = 0.1;
    EXPECT_THROW(TRexSelector(X_map, y_map, trex_ctrl),
                 std::invalid_argument);

    // The stagnation window is at least one step
    TRexControl zero_steps;
    zero_steps.tloop_max_stagnant_steps = 0;
    EXPECT_THROW(TRexSelector(X_map, y_map, zero_steps),
                 std::invalid_argument);
    zero_steps.tloop_max_stagnant_steps = 1;
    EXPECT_NO_THROW(TRexSelector(X_map, y_map, zero_steps));
}


// ========================================================================================
// Data Integrity
// ========================================================================================

/** @brief X is restored to its original values after select() returns (object still alive). */
TEST(TRexCoreTest, DataIntegrity_XRestoredAfterSelect) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(30, 10);
    Eigen::VectorXd y = Eigen::VectorXd::Random(30);
    Eigen::MatrixXd X_copy = X;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexControl trex_ctrl;
    trex_ctrl.K = 3;
    trex_ctrl.max_dummy_multiplier = 2;

    trex_ctrl.seed = 42;
    trex_ctrl.verbose = false;
    TRexSelector trex(X_map, y_map, trex_ctrl);
    trex.select();

    EXPECT_TRUE(X.isApprox(X_copy, 1e-12))
        << "X was not restored after TRexSelector::select().";
}


/** @brief X is restored to its original values when the object is destroyed without
 *         calling select() (normalization happens in the constructor). */
TEST(TRexCoreTest, DataIntegrity_XRestoredOnDestruction) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(30, 10);
    Eigen::VectorXd y = Eigen::VectorXd::Random(30);
    Eigen::MatrixXd X_copy = X;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexControl trex_ctrl;
    trex_ctrl.K = 3;
    trex_ctrl.max_dummy_multiplier = 2;

    {
        trex_ctrl.seed = 42;
        trex_ctrl.verbose = false;
        TRexSelector trex(X_map, y_map, trex_ctrl);
        // X is now normalized. Destructor fires here.
    }

    EXPECT_TRUE(X.isApprox(X_copy, 1e-12))
        << "X was not restored by TRexSelector destructor.";
}


/** @brief A constructor that throws after the normalization gives X back and releases its claim: the
 *         memory-mapped dummy files cannot be created in a temporary directory that vanished after the
 *         setter checked it. */
TEST(TRexCoreTest, DataIntegrity_XRestoredWhenTheConstructorThrows) {
    namespace fs = std::filesystem;
    namespace txfs = trex::trex_selector_methods::ad::utils::filesystem;
    Eigen::MatrixXd X = 3.0 * Eigen::MatrixXd::Random(30, 10) + Eigen::MatrixXd::Constant(30, 10, 5.0);
    Eigen::VectorXd y = Eigen::VectorXd::Random(30);
    const Eigen::MatrixXd X_copy = X;
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    std::random_device rd;
    const fs::path gone = fs::temp_directory_path() /
                          ("trex_core_ctor_test_" + std::to_string(rd()) + "_" + std::to_string(rd()));
    ASSERT_TRUE(fs::create_directory(gone));
    txfs::TempDirManager::set_custom_temp_dir(gone.string());
    fs::remove(gone);

    TRexControl trex_ctrl;
    trex_ctrl.K = 3;
    trex_ctrl.max_dummy_multiplier = 2;
    trex_ctrl.seed = 42;
    trex_ctrl.verbose = false;
    trex_ctrl.use_memory_mapping = true;
    EXPECT_THROW(TRexSelector(X_map, y_map, trex_ctrl), std::runtime_error);
    txfs::TempDirManager::set_custom_temp_dir("");

    EXPECT_TRUE(X.isApprox(X_copy, 1e-12)) << "X stayed standardized after the constructor threw.";
    trex_ctrl.use_memory_mapping = false;
    EXPECT_NO_THROW(TRexSelector(X_map, y_map, trex_ctrl)) << "the claim of X was not released.";
}


// ========================================================================================
// Row bound of the solvers on the selector-centered design
// ========================================================================================

/** @brief Exposes the protected runner configuration of the selector. */
class RunnerConfigProbe : public TRexSelector {
public:
    using TRexSelector::TRexSelector;
    using TRexSelector::build_runner_config;
};

/** @brief The selector centers X and y in every ScalingMode except NONE, so the
 *         runner marks the design precentered (the solvers cap their active sets
 *         at n - 1, the rank of the centered design); NONE leaves the design
 *         untouched and keeps the bound n. The dispatch forwards the flag into
 *         the solver options.
 */
TEST(TRexCoreTest, RunnerMarksCenteredDesignPrecentered) {
    namespace tdn = trex::trex_selector_methods::ad::utils::data_normalizer;
    namespace ter = trex::trex_selector_methods::ad::utils::experiment_runner;

    for (const auto mode : {tdn::ScalingMode::L2, tdn::ScalingMode::ZSCORE, tdn::ScalingMode::NONE}) {
        Eigen::MatrixXd X = Eigen::MatrixXd::Random(30, 10);
        Eigen::VectorXd y = Eigen::VectorXd::Random(30);
        Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

        TRexControl trex_ctrl;
        trex_ctrl.K = 3;
        trex_ctrl.max_dummy_multiplier = 2;
        trex_ctrl.scaling_mode = mode;

        trex_ctrl.seed = 42;
        trex_ctrl.verbose = false;
        RunnerConfigProbe trex(X_map, y_map, trex_ctrl);
        const ter::ExperimentRunnerConfig cfg =
            trex.build_runner_config(10, 1, false, ter::ExperimentStrategy::STANDARD);
        EXPECT_EQ(cfg.precentered, mode != tdn::ScalingMode::NONE)
            << "scaling mode " << static_cast<int>(mode);
    }

    Eigen::MatrixXd Xs = Eigen::MatrixXd::Zero(4, 2), Ds = Eigen::MatrixXd::Zero(4, 2);
    Eigen::VectorXd ys = Eigen::VectorXd::Zero(4);
    Eigen::Map<Eigen::MatrixXd> Xs_map(Xs.data(), 4, 2), Ds_map(Ds.data(), 4, 2);
    Eigen::Map<Eigen::VectorXd> ys_map(ys.data(), 4);
    disp::SolverConfig solver_cfg{.X = Xs_map, .D = Ds_map, .y = ys_map, .precentered = true};
    EXPECT_TRUE(disp::to_solver_options(solver_cfg).precentered);
    solver_cfg.precentered = false;
    EXPECT_FALSE(disp::to_solver_options(solver_cfg).precentered);
}


// ========================================================================================
// Stagnation-stop AUTO default (resolved by solver family in the constructor)
// ========================================================================================

/** @brief The AUTO default disables stagnation control for equiangular
 *         LARS-path solvers (R reference / paper behavior) and enables it for
 *         greedy solvers (noise-trap guard); an explicit value always wins. */
TEST(TRexCoreTest, StagnationStop_AutoDefaultResolvesBySolverFamily) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(30, 10);
    Eigen::VectorXd y = Eigen::VectorXd::Random(30);
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    auto resolved_default = [&](disp::TSolverType solver,
                                std::optional<bool> user_choice) {
        TRexControl ctrl;
        ctrl.K = 3;
        ctrl.solver_type = solver;
        ctrl.tloop_stagnation_stop = user_choice;
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexSelector trex(X_map, y_map, ctrl);
        return trex.get_tloop_stagnation_stop();
    };

    // AUTO: off for the equiangular LARS family, on for greedy solvers.
    EXPECT_FALSE(resolved_default(disp::TSolverType::TLARS,  std::nullopt));
    EXPECT_FALSE(resolved_default(disp::TSolverType::TLASSO, std::nullopt));
    EXPECT_FALSE(resolved_default(disp::TSolverType::TENET,  std::nullopt));
    EXPECT_TRUE(resolved_default(disp::TSolverType::TOMP,    std::nullopt));
    EXPECT_TRUE(resolved_default(disp::TSolverType::TSTEPWISE, std::nullopt));
    EXPECT_TRUE(resolved_default(disp::TSolverType::TAFS,    std::nullopt));

    // Explicit user choice overrides the family default in both directions.
    EXPECT_TRUE(resolved_default(disp::TSolverType::TLARS, true));
    EXPECT_FALSE(resolved_default(disp::TSolverType::TOMP, false));
}


// ========================================================================================
// Warm-start wiring (regression: solvers were never retained, so warm starts
// silently never engaged and every T-step re-solved from scratch)
// ========================================================================================

namespace {

/** @brief Shared setup for the ExperimentRunner warm-start tests. */
struct RunnerTestData {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;

    RunnerTestData(Eigen::Index n, Eigen::Index p) {
        std::vector<std::size_t> support = {1, 2, 3};
        std::vector<double> coefs = {5.0, -3.0, 2.0};
        SyntheticData data(n, p, support, coefs, 1.0, 42);
        X = data.get_X();
        y = data.get_y();
    }
};

/** @brief Baseline ExperimentRunnerConfig for warm-start tests. */
er::ExperimentRunnerConfig make_runner_cfg(std::size_t K,
                                           std::size_t p,
                                           er::ExperimentStrategy strategy) {
    er::ExperimentRunnerConfig cfg;
    cfg.K = K;
    cfg.num_dummies = p;
    cfg.T_stop = 1;
    cfg.p = p;
    cfg.strategy = strategy;
    cfg.use_warm_start = true;
    return cfg;
}

} // namespace


/** @brief In-memory warm start engages (solvers retained after the first
 *         warm run), the continued T-step reproduces a cold run exactly, and
 *         invalidate() keeps the slots repopulatable. */
TEST(TRexCoreTest, WarmStart_EngagesAndMatchesColdRun) {
    const Eigen::Index n = 60, p = 20;
    const std::size_t K = 3;
    RunnerTestData d(n, p);
    Eigen::Map<Eigen::MatrixXd> X_map(d.X.data(), d.X.rows(), d.X.cols());

    dg::DummyGenerator dummy_gen(static_cast<std::size_t>(n),
                                 dummygen::DummyDistribution::normal(), 42, false);
    dummy_gen.generate_and_store(K, static_cast<std::size_t>(p), 1);

    wsm::WarmStartManager warm_mgr(K, wsm::WarmStartMode::IN_MEMORY, false);
    er::ExperimentRunner runner(X_map, d.y, dummy_gen, warm_mgr, nullptr);

    auto cfg = make_runner_cfg(K, static_cast<std::size_t>(p),
                               er::ExperimentStrategy::STANDARD);

    // T = 1: fresh solvers must be retained for continuation.
    runner.run(cfg);
    for (std::size_t k = 0; k < K; ++k) {
        EXPECT_TRUE(warm_mgr.has_solver(k))
            << "Solver " << k << " was not retained after a warm-start run.";
    }

    // T = 2: warm continuation.
    cfg.T_stop = 2;
    auto res_warm = runner.run(cfg);

    // Cold reference: fresh manager, identical stored dummies.
    wsm::WarmStartManager cold_mgr(K, wsm::WarmStartMode::IN_MEMORY, false);
    er::ExperimentRunner cold_runner(X_map, d.y, dummy_gen, cold_mgr, nullptr);
    auto cold_cfg = cfg;
    cold_cfg.use_warm_start = false;
    auto res_cold = cold_runner.run(cold_cfg);

    ASSERT_EQ(res_warm.phi_T_mat.rows(), res_cold.phi_T_mat.rows());
    ASSERT_EQ(res_warm.phi_T_mat.cols(), res_cold.phi_T_mat.cols());
    EXPECT_LE((res_warm.phi_T_mat - res_cold.phi_T_mat).cwiseAbs().maxCoeff(),
              1e-12)
        << "Warm-continued phi_T_mat differs from the cold reference run.";

    // invalidate() must keep the K slots usable (regression: clear() shrank
    // the vectors to zero and has_solver() stayed false forever).
    warm_mgr.invalidate();
    for (std::size_t k = 0; k < K; ++k) {
        EXPECT_FALSE(warm_mgr.has_solver(k));
    }
    runner.run(cfg);
    for (std::size_t k = 0; k < K; ++k) {
        EXPECT_TRUE(warm_mgr.has_solver(k))
            << "Slot " << k << " could not be repopulated after invalidate().";
    }
}


/** @brief DIRECT strategy: warm continuation matches a cold run — exercises
 *         the co-retained dummy buffers (the retained solver views a per-call
 *         temporary D_k) and the deterministic re-derivation of dummies. */
TEST(TRexCoreTest, WarmStart_DirectStrategyContinuationMatchesCold) {
    const Eigen::Index n = 60, p = 20;
    const std::size_t K = 3;
    RunnerTestData d(n, p);
    Eigen::Map<Eigen::MatrixXd> X_map(d.X.data(), d.X.rows(), d.X.cols());

    dg::DummyGenerator dummy_gen(static_cast<std::size_t>(n),
                                 dummygen::DummyDistribution::normal(), 7, false);
    wsm::WarmStartManager warm_mgr(K, wsm::WarmStartMode::IN_MEMORY, false);
    er::ExperimentRunner runner(X_map, d.y, dummy_gen, warm_mgr, nullptr);

    auto cfg = make_runner_cfg(K, static_cast<std::size_t>(p),
                               er::ExperimentStrategy::SEEDED);

    runner.run(cfg);           // T = 1, retains solvers + dummy buffers
    cfg.T_stop = 2;
    auto res_warm = runner.run(cfg);   // warm continuation

    // Cold reference with a separate, equally seeded generator: DIRECT
    // dummies must be reproducible across instances for the same seed.
    dg::DummyGenerator cold_gen(static_cast<std::size_t>(n),
                                dummygen::DummyDistribution::normal(), 7, false);
    wsm::WarmStartManager cold_mgr(K, wsm::WarmStartMode::IN_MEMORY, false);
    er::ExperimentRunner cold_runner(X_map, d.y, cold_gen, cold_mgr, nullptr);
    auto cold_cfg = cfg;
    cold_cfg.use_warm_start = false;
    auto res_cold = cold_runner.run(cold_cfg);

    ASSERT_EQ(res_warm.phi_T_mat.rows(), res_cold.phi_T_mat.rows());
    ASSERT_EQ(res_warm.phi_T_mat.cols(), res_cold.phi_T_mat.cols());
    EXPECT_LE((res_warm.phi_T_mat - res_cold.phi_T_mat).cwiseAbs().maxCoeff(),
              1e-12)
        << "DIRECT warm continuation differs from the cold reference run.";
}


/** @brief Memory-mapped runs use SERIALIZED warm starts (save/load per
 *         T-step). With identical data and seed they must reproduce the
 *         in-memory (retention-based) run exactly. */
TEST(TRexCoreTest, WarmStart_MemoryMappedMatchesInMemory) {
    std::vector<std::size_t> support = {1, 2, 3};
    std::vector<double> coefs = {5.0, -3.0, 2.0};
    SyntheticData data(200, 50, support, coefs, 1.0, 42);

    auto X_mem = data.get_X();
    auto y_mem = data.get_y();
    auto X_map_data = X_mem;   // independent copies: X is normalized in-place
    auto y_map_data = y_mem;

    TRexControl ctrl;
    ctrl.K = 3;
    ctrl.max_dummy_multiplier = 2;

    // tFDR = 0.2: with K = 3 and few strong actives the FDP estimate cannot
    // drop below ~0.15, so a tighter target (e.g. 0.1) would end the T-loop
    // at T_stop = 1 — leaving the warm-start continuation unexercised
    // (the EXPECT_GT below guards this).
    const double tFDR = 0.2;

    Eigen::Map<Eigen::MatrixXd> X1(X_mem.data(), X_mem.rows(), X_mem.cols());
    Eigen::Map<Eigen::VectorXd> y1(y_mem.data(), y_mem.size());
    ctrl.tFDR = tFDR;
    ctrl.seed = 42;
    ctrl.verbose = false;
    TRexSelector trex_in_memory(X1, y1, ctrl);
    auto res_in_memory = trex_in_memory.select();

    ctrl.use_memory_mapping = true;
    Eigen::Map<Eigen::MatrixXd> X2(X_map_data.data(),
                                   X_map_data.rows(), X_map_data.cols());
    Eigen::Map<Eigen::VectorXd> y2(y_map_data.data(), y_map_data.size());
    ctrl.tFDR = tFDR;
    ctrl.seed = 42;
    ctrl.verbose = false;
    TRexSelector trex_memmap(X2, y2, ctrl);
    auto res_memmap = trex_memmap.select();

    EXPECT_EQ(res_in_memory.T_stop, res_memmap.T_stop);
    // The comparison is only meaningful if the T-loop actually continued
    // (T_stop > 1), i.e. the serialized load-and-continue cycle fired.
    EXPECT_GT(res_in_memory.T_stop, 1u)
        << "Test data no longer drives the T-loop past T = 1; "
           "the warm-start continuation path is not being exercised.";
    ASSERT_EQ(res_in_memory.selected_var.size(), res_memmap.selected_var.size());
    EXPECT_TRUE((res_in_memory.selected_var.array()
                 == res_memmap.selected_var.array()).all())
        << "Memory-mapped selection differs from the in-memory selection.";
    if (res_in_memory.Phi_mat.size() > 0 &&
        res_in_memory.Phi_mat.rows() == res_memmap.Phi_mat.rows()) {
        EXPECT_LE((res_in_memory.Phi_mat - res_memmap.Phi_mat)
                      .cwiseAbs().maxCoeff(), 1e-9);
    }
}


// ========================================================================================
// DIRECT dummy seeding (regression: the user seed was ignored — dummies were
// derived from the PERMUTATION-only base seed, which is 0 for DIRECT — and
// unseeded runs drew fresh entropy on every call, changing the dummies
// between T-steps)
// ========================================================================================

/** @brief DIRECT dummies honour the user seed, are reproducible across
 *         equally seeded instances, and are stable within one run even when
 *         unseeded. */
TEST(TRexCoreTest, DirectDummies_HonourUserSeedAndAreStableWithinRun) {
    const std::size_t n = 50, num_dummies = 30;

    dg::DummyGenerator g_seed1(n, dummygen::DummyDistribution::normal(), 1, false);
    dg::DummyGenerator g_seed2(n, dummygen::DummyDistribution::normal(), 2, false);
    dg::DummyGenerator g_seed1_again(n, dummygen::DummyDistribution::normal(), 1, false);

    Eigen::MatrixXd D1  = g_seed1.generate_seeded(num_dummies, 0, /*l_tag=*/1);
    Eigen::MatrixXd D2  = g_seed2.generate_seeded(num_dummies, 0, /*l_tag=*/1);
    Eigen::MatrixXd D1b = g_seed1_again.generate_seeded(num_dummies, 0, /*l_tag=*/1);

    EXPECT_FALSE(D1.isApprox(D2, 1e-12))
        << "Different user seeds produced identical DIRECT dummies.";
    EXPECT_TRUE(D1.isApprox(D1b, 1e-12))
        << "Equal user seeds did not reproduce the same DIRECT dummies.";

    // Unseeded (seed < 0): the base is resolved once per generator, so
    // repeated derivation of the same experiment's dummies must be identical
    // (the T-loop re-derives D_k at every step).
    dg::DummyGenerator g_random(n, dummygen::DummyDistribution::normal(), -1, false);
    Eigen::MatrixXd Da = g_random.generate_seeded(num_dummies, 3, /*l_tag=*/1);
    Eigen::MatrixXd Db = g_random.generate_seeded(num_dummies, 3, /*l_tag=*/1);
    EXPECT_TRUE(Da.isApprox(Db, 1e-12))
        << "Unseeded DIRECT dummies changed between calls within one run.";
}

// ========================================================================================
// Shared-buffer claim guard
// ========================================================================================

/** @brief Two selectors on the SAME Eigen::Map must not coexist: the second
 *  construction throws, because both would normalize/restore the one buffer in
 *  place and silently corrupt each other. */
TEST(TRexCoreTest, SharedBufferClaim_ThrowsOnSecondSelector) {
    SyntheticData data(60, 15, {1, 2, 3}, {5.0, -3.0, 2.0}, 1.0, 42);
    auto X = data.get_X();
    auto y = data.get_y();
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexControl ctrl;
    ctrl.K = 3;
    ctrl.max_dummy_multiplier = 2;

    ctrl.seed = 42;
    ctrl.verbose = false;
    TRexSelector first(X_map, y_map, ctrl);
    // Second selector on the SAME buffer while `first` still holds it normalized.
    EXPECT_THROW(
        { TRexSelector second(X_map, y_map, ctrl); },
        std::logic_error);
}

/** @brief After a selector finishes select() (which restores X and releases the
 *  claim) a new selector on the same buffer is allowed — mirrors the biobank
 *  screen->fallback pattern. */
TEST(TRexCoreTest, SharedBufferClaim_ReleasedAfterSelect) {
    SyntheticData data(60, 15, {1, 2, 3}, {5.0, -3.0, 2.0}, 1.0, 42);
    auto X = data.get_X();
    auto y = data.get_y();
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexControl ctrl;
    ctrl.K = 3;
    ctrl.max_dummy_multiplier = 2;

    {
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexSelector first(X_map, y_map, ctrl);
        first.select();   // restores X, releases the claim
        // Second selector on the same buffer is now permitted.
        EXPECT_NO_THROW(
            { TRexSelector second(X_map, y_map, ctrl); });
    }
}

/** @brief Selectors on DISTINCT buffers never conflict. */
TEST(TRexCoreTest, SharedBufferClaim_DistinctBuffersOk) {
    SyntheticData data(60, 15, {1, 2, 3}, {5.0, -3.0, 2.0}, 1.0, 42);
    auto Xa = data.get_X();
    auto Xb = data.get_X();   // independent copy
    auto y = data.get_y();
    Eigen::Map<Eigen::MatrixXd> Xam(Xa.data(), Xa.rows(), Xa.cols());
    Eigen::Map<Eigen::MatrixXd> Xbm(Xb.data(), Xb.rows(), Xb.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexControl ctrl;
    ctrl.K = 3;
    ctrl.max_dummy_multiplier = 2;

    ctrl.seed = 42;
    ctrl.verbose = false;
    TRexSelector s1(Xam, y_map, ctrl);
    EXPECT_NO_THROW(
        { TRexSelector s2(Xbm, y_map, ctrl); });
}

// ========================================================================================
// FDP estimator: Phi_prime keeps negative values
// ========================================================================================

/** @brief Exposes the protected FDP estimator of the selector. */
class FdpEstimatorProbe : public TRexSelector {
public:
    using TRexSelector::TRexSelector;
    using TRexSelector::compute_Phi_prime;
    using TRexSelector::compute_FDP_hat;
};


/** @brief SKIPL with L >= 10 warns only for a path solver running without the stagnation stop. */
TEST(TRexCoreTest, SkiplLargeBudgetWithoutStopWarns) {
    SyntheticData data(20, 10, {0, 1, 2}, {5.0, -3.0, 2.0}, 1.0, 42);
    auto X = data.get_X();
    auto y = data.get_y();
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    const auto warns = [&](LLoopStrategy strategy, std::size_t multiplier, std::optional<bool> stop) {
        TRexControl ctrl;
        ctrl.K = 5;
        ctrl.solver_type = disp::TSolverType::TLARS;
        ctrl.lloop_strategy = strategy;
        ctrl.max_dummy_multiplier = multiplier;
        ctrl.tloop_stagnation_stop = stop;
        testing::internal::CaptureStderr();
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexSelector trex(X_map, y_map, ctrl);
        return testing::internal::GetCapturedStderr().find(
                   "TRexSelector: lloop_strategy = SKIPL with max_dummy_multiplier >= 10") != std::string::npos;
    };

    EXPECT_TRUE(warns(LLoopStrategy::SKIPL, 10, std::nullopt));
    EXPECT_TRUE(warns(LLoopStrategy::SKIPL, 20, false));
    EXPECT_FALSE(warns(LLoopStrategy::SKIPL, 5, std::nullopt));
    EXPECT_FALSE(warns(LLoopStrategy::SKIPL, 20, true));
    EXPECT_FALSE(warns(LLoopStrategy::STANDARD, 20, std::nullopt));
}

/** @brief A step in which the variables above Phi = 0.5 gain less mass than the
 *         expected number of null entries gives a negative Phi_prime. It stays
 *         negative, as in the T-Rex paper, so the variable carries more than one
 *         expected false discovery (a clamp at 0 lowered FDP_hat).
 */
TEST(TRexCoreTest, PhiPrimeKeepsNegativeValues) {
    SyntheticData data(20, 10, {0, 1, 2}, {5.0, -3.0, 2.0}, 1.0, 42);
    auto X = data.get_X();
    auto y = data.get_y();
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
    TRexControl ctrl;
    ctrl.K = 5;
    ctrl.seed = 42;
    ctrl.verbose = false;
    FdpEstimatorProbe trex(X_map, y_map, ctrl);

    // p x T occurrences: variables 0-2 in every experiment from T = 1, variable 3
    // joins at T = 2 in 60 % of the experiments, variables 4-9 in 10 %
    Eigen::MatrixXd phi_T = Eigen::MatrixXd::Zero(10, 2);
    phi_T.topRows(3).setOnes();
    phi_T(3, 1) = 0.6;
    phi_T.block(4, 1, 6, 1).setConstant(0.1);
    const Eigen::VectorXd Phi = phi_T.col(1);

    const Eigen::VectorXd phi_prime = trex.compute_Phi_prime(phi_T, Phi, /*num_dummies=*/10);

    // scale_t = 1 - ((p - sum Phi_t) / (num_dummies - (t - 1))) / delta_t
    const double scale1 = 1.0 - ((10.0 - 3.0) / 10.0) / 3.0;
    const double scale2 = 1.0 - ((10.0 - 4.2) / 9.0) / 0.6;
    EXPECT_NEAR(phi_prime(0), scale1, 1e-12);
    EXPECT_NEAR(phi_prime(3), 0.6 * scale2, 1e-12);
    EXPECT_LT(phi_prime(3), 0.0);

    // At v = 0.5 variables 0-3 are selected, and variable 3 counts 1 - Phi' > 1
    Eigen::VectorXd grid(1);
    grid << 0.5;
    const double expected = (3.0 * (1.0 - scale1) + (1.0 - 0.6 * scale2)) / 4.0;
    EXPECT_NEAR(trex.compute_FDP_hat(grid, Phi, phi_prime)(0), expected, 1e-12);
}

// ========================================================================================
// T_star: the stopping time of the selection
// ========================================================================================

/** @brief Exposes the protected selection rule of the selector. */
class SelectionRuleProbe : public TRexSelector {
public:
    using TRexSelector::TRexSelector;
    using TRexSelector::selected_variables;
};

namespace {

/** @brief The indices of the variables that a result selects. */
std::vector<Eigen::Index> support_of(const TRexResult& result) {
    std::vector<Eigen::Index> support;
    for (Eigen::Index j = 0; j < result.selected_var.size(); ++j) {
        if (result.selected_var(j) == 1) { support.push_back(j); }
    }
    return support;
}

} // namespace


/** @brief T_star is the row of the winning cell: the largest count among the feasible cells of the
 *         stopping times 1 to T_stop - 1, ties to the highest voting level, then the latest stopping time.
 */
TEST(TRexCoreTest, TStarIsTheStoppingTimeOfTheWinningCell) {
    SyntheticData data(20, 6, {0, 1, 2}, {5.0, -3.0, 2.0}, 1.0, 42);
    auto X = data.get_X();
    auto y = data.get_y();
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
    TRexControl ctrl;
    ctrl.K = 5;
    ctrl.seed = 42;
    ctrl.verbose = false;
    SelectionRuleProbe trex(X_map, y_map, ctrl);

    Eigen::VectorXd grid(3);
    grid << 0.5, 0.75, 0.9;

    // Counts per row at the levels 0.5, 0.75, 0.9: (3, 2, 2), (4, 3, 2), (5, 4, 3), (6, 6, 6)
    Eigen::MatrixXd Phi(4, 6);
    Phi << 1.0, 1.0, 0.6, 0.2, 0.0, 0.0,
           1.0, 1.0, 0.8, 0.6, 0.2, 0.0,
           1.0, 1.0, 1.0, 0.8, 0.6, 0.2,
           1.0, 1.0, 1.0, 1.0, 1.0, 1.0;

    // Feasible cells with the count 3: (T = 1, 0.5), (T = 2, 0.75) and (T = 3, 0.9). The highest voting
    // level wins. The last row is feasible with the count 6 and is no candidate, because T_stop = 4.
    Eigen::MatrixXd FDP(4, 3);
    FDP << 0.05, 0.00, 0.00,
           0.20, 0.05, 0.00,
           0.30, 0.20, 0.05,
           0.00, 0.00, 0.00;
    const TRexResult by_level = trex.selected_variables(FDP, Phi, grid, /*T_stop=*/4);
    EXPECT_EQ(by_level.T_star, 3u);
    EXPECT_DOUBLE_EQ(by_level.v_thresh, 0.9);
    EXPECT_EQ(support_of(by_level), (std::vector<Eigen::Index>{0, 1, 2}));

    // The count 3 at the highest level for T = 1 and T = 2, and T = 3 is not feasible there: the latest
    // feasible stopping time wins.
    Eigen::MatrixXd Phi_tie(4, 6);
    Phi_tie << 1.0, 1.0, 1.0, 0.0, 0.0, 0.0,
               1.0, 1.0, 1.0, 0.6, 0.0, 0.0,
               1.0, 1.0, 1.0, 1.0, 0.6, 0.0,
               1.0, 1.0, 1.0, 1.0, 1.0, 1.0;
    Eigen::MatrixXd FDP_tie(4, 3);
    FDP_tie << 0.00, 0.00, 0.00,
               0.20, 0.00, 0.00,
               0.30, 0.20, 0.20,
               0.00, 0.00, 0.00;
    const TRexResult by_time = trex.selected_variables(FDP_tie, Phi_tie, grid, 4);
    EXPECT_EQ(by_time.T_star, 2u);
    EXPECT_DOUBLE_EQ(by_time.v_thresh, 0.9);
    EXPECT_EQ(support_of(by_time), (std::vector<Eigen::Index>{0, 1, 2}));

    // T_stop = 1 keeps its one row
    const TRexResult one_row = trex.selected_variables(FDP.topRows(1), Phi.topRows(1), grid, 1);
    EXPECT_EQ(one_row.T_star, 1u);
    EXPECT_DOUBLE_EQ(one_row.v_thresh, 0.5);
    EXPECT_EQ(support_of(one_row), (std::vector<Eigen::Index>{0, 1, 2}));

    // No feasible cell: the empty set, the voting threshold 1 and no stopping time
    const Eigen::MatrixXd FDP_none = Eigen::MatrixXd::Constant(4, 3, 0.5);
    const TRexResult none = trex.selected_variables(FDP_none, Phi, grid, 4);
    EXPECT_EQ(none.T_star, 0u);
    EXPECT_DOUBLE_EQ(none.v_thresh, 1.0);
    EXPECT_TRUE(support_of(none).empty());
}


/** @brief The voting grid of the T-Rex paper: 0.5 in steps of 1/K up to the last
 *         point below 1, and v_thresh is one of its points, or exactly 1 for the empty selection.
 */
TEST(TRexCoreTest, VotingGridEndsAtTheLastPointBelowOne) {
    SyntheticData data(100, 60, {1, 2, 3, 4, 5}, {5.0, -4.0, 4.0, -3.0, 3.0}, 1.0, 42);
    for (std::size_t K : {std::size_t{20}, std::size_t{5}, std::size_t{2}}) {
        auto X = data.get_X();
        auto y = data.get_y();
        Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
        TRexControl ctrl;
        ctrl.K = K;
        ctrl.tFDR = 0.2;
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexSelector trex(X_map, y_map, ctrl);
        const TRexResult res = trex.select();

        // (K + 2i) / (2K) for i = 0, 1, ... while below 1: K = 20 gives 0.5 to 0.95, K = 5 gives 0.5, 0.7, 0.9
        const Eigen::VectorXd& grid = res.voting_grid;
        ASSERT_EQ(grid.size(), static_cast<Eigen::Index>((K + 1) / 2)) << "K = " << K;
        for (Eigen::Index i = 0; i < grid.size(); ++i) {
            EXPECT_DOUBLE_EQ(grid(i), static_cast<double>(K + 2 * static_cast<std::size_t>(i)) /
                                      static_cast<double>(2 * K)) << "K = " << K << ", point " << i;
        }
        EXPECT_LT(grid(grid.size() - 1), 1.0);
        EXPECT_EQ(res.FDP_hat_mat.cols(), grid.size());

        const bool on_grid = (grid.array() == res.v_thresh).any();
        EXPECT_TRUE(on_grid || (res.v_thresh == 1.0 && res.T_star == 0)) << "K = " << K << ", v_thresh "
                                                                          << res.v_thresh;
    }
}


/** @brief get_result() gives the result that select() returned, and T_star names the row of Phi_mat
 *         that the selection is read from.
 */
TEST(TRexCoreTest, GetResultIsTheResultOfSelect) {
    SyntheticData data(100, 60, {1, 2, 3, 4, 5}, {5.0, -4.0, 4.0, -3.0, 3.0}, 1.0, 42);
    auto X = data.get_X();
    auto y = data.get_y();
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
    TRexControl ctrl;
    ctrl.K = 10;
    ctrl.tFDR = 0.2;
    ctrl.seed = 42;
    ctrl.verbose = false;
    TRexSelector trex(X_map, y_map, ctrl);

    const TRexResult before = trex.get_result();
    EXPECT_EQ(before.T_stop, 0u);
    EXPECT_EQ(before.T_star, 0u);
    EXPECT_EQ(before.Phi_mat.size(), 0);
    EXPECT_EQ(before.selected_var.size(), 0);

    const TRexResult returned = trex.select();
    const TRexResult stored = trex.get_result();

    EXPECT_EQ(stored.selected_var, returned.selected_var);
    EXPECT_EQ(stored.v_thresh, returned.v_thresh);
    EXPECT_EQ(stored.R_mat, returned.R_mat);
    EXPECT_EQ(stored.T_stop, returned.T_stop);
    EXPECT_EQ(stored.T_star, returned.T_star);
    EXPECT_EQ(stored.num_dummies, returned.num_dummies);
    EXPECT_EQ(stored.dummy_multiplier_L, returned.dummy_multiplier_L);
    EXPECT_EQ(stored.FDP_hat_mat, returned.FDP_hat_mat);
    EXPECT_EQ(stored.Phi_mat, returned.Phi_mat);
    EXPECT_EQ(stored.Phi_prime, returned.Phi_prime);
    EXPECT_EQ(stored.voting_grid, returned.voting_grid);
    EXPECT_EQ(trex.get_T_star(), returned.T_star);

    // The winning cell lies among the stopping times 1 to T_stop - 1, and it gives the selection
    ASSERT_GT(returned.T_stop, 1u) << "the run has to pass the first stopping time";
    ASSERT_GE(returned.T_star, 1u);
    EXPECT_LE(returned.T_star, std::max<std::size_t>(returned.T_stop - 1, 1));
    ASSERT_FALSE(support_of(returned).empty());
    const auto row = static_cast<Eigen::Index>(returned.T_star) - 1;
    for (Eigen::Index j = 0; j < returned.selected_var.size(); ++j) {
        EXPECT_EQ(returned.selected_var(j) == 1, returned.Phi_mat(row, j) > returned.v_thresh) << "variable " << j;
    }
}

// ========================================================================================
} /* End of namespace trex::test::trex_selector_methods::ad::trex_core */
