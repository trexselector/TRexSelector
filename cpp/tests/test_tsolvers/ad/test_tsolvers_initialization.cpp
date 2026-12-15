// ========================================================================================
// test_tsolvers_initialization.cpp
// ========================================================================================
/**
 * @file test_tsolvers_initialization.cpp
 * @brief Unit tests verifying initialization behavior (preprocessing, mappings,
 * collinearity checks) for TSolverBase via the concrete proxy TSolverLARS.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <cmath>
#include <string>

// Eigen includes
#include <Eigen/Dense>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>
#include <tsolvers/ad/linear_model/afs_based/tsolver_afs.hpp>

// utils includes
#include <utils/datageneration/utils_datagen.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::tsolvers::ad::linear_model {

using namespace trex::tsolvers::ad::linear_model::lars_based;
using namespace trex::utils::datageneration::datagen;

// ========================================================================================

class TSolverInitTest : public ::testing::Test {
protected:
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;

    void SetUp() override {
        // Use a fixed random seed for reproducible testing
        std::srand(42);

        X = Eigen::MatrixXd::Random(200, 10);
        D = Eigen::MatrixXd::Random(200, 10);
        y = Eigen::VectorXd::Random(200);

        // Add extreme offsets to effectively test centering
        X.rowwise() += Eigen::VectorXd::Constant(10, 15.0).transpose();
        D.rowwise() += Eigen::VectorXd::Constant(10, -50.0).transpose();
        y.array() += 100.0;
    }
};

// ========================================================================================

/** @brief Test to verify unit L2-normalization and centroid subtraction during initialization */
TEST_F(TSolverInitTest, NormalizationAndCentering) {

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    // Creating the solver triggers the preprocessing inside TSolverBase
    TSolverLARS solver(X_map, D_map, y_map);

    // After centering and scaling, each column should have a zero mean and unit L2-norm
    for (int j = 0; j < X.cols(); ++j) {
        EXPECT_NEAR(X_map.col(j).mean(), 0.0, 1e-10);
        EXPECT_NEAR(X_map.col(j).norm(), 1.0, 1e-10);
    }

    for (int j = 0; j < D.cols(); ++j) {
        EXPECT_NEAR(D_map.col(j).mean(), 0.0, 1e-10);
        EXPECT_NEAR(D_map.col(j).norm(), 1.0, 1e-10);
    }
}


/** @brief Test to verify collinear columns are caught and tracked correctly to avoid singularity */
TEST_F(TSolverInitTest, CollinearDroppingLogic) {
    // Force a perfect collinearity (Column 1 is exactly 3x Column 0)
    X.col(1) = X.col(0) * 3.0;

    // Force a constant (zero variance) column
    X.col(2) = Eigen::VectorXd::Constant(200, 42.0);

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TSolverLARS solver(X_map, D_map, y_map);

    // Since we forced dependent columns, there should be dropped indices
    const auto& dropped = solver.get_dropped_indices();
    EXPECT_FALSE(dropped.empty());

    // The perfectly collinear and constant columns should be safely dropped
    // ensuring execute_step doesn't encounter floating point limits
    EXPECT_NO_THROW(solver.execute_step(2, true));
}

/** @brief Regression test: an exactly constant column whose mean is not exactly
 *         representable leaves O(|c| * eps) rounding residue after centering.
 *         It must be dropped — not scaled by its own tiny residue norm into a
 *         unit-norm noise column that competes in the correlation screening. */
TEST_F(TSolverInitTest, NearConstantColumnIsDropped) {
    const double c = 1000.0 / 3.0;
    X.col(3) = Eigen::VectorXd::Constant(200, c);

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TSolverLARS solver(X_map, D_map, y_map);

    const auto& dropped = solver.get_dropped_indices();
    EXPECT_TRUE(std::find(dropped.begin(), dropped.end(), 3u) != dropped.end())
        << "near-constant column normalized into a noise column instead of dropped "
        << "(residual norm after centering: " << X_map.col(3).norm() << ")";
}

/** @brief restore() must exactly reverse the in-place preprocessing
 *         (centering + scaling of X, D and centering of y). */
TEST_F(TSolverInitTest, RestoreReversesPreprocessing) {
    Eigen::MatrixXd X0 = X, D0 = D;
    Eigen::VectorXd y0 = y;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TSolverLARS solver(X_map, D_map, y_map);

    // Preprocessing mutated the buffers in place
    ASSERT_FALSE(X.isApprox(X0, 1e-12));

    solver.restore(X_map, D_map, y_map);

    EXPECT_TRUE(X.isApprox(X0, 1e-9)) << "X not restored";
    EXPECT_TRUE(D.isApprox(D0, 1e-9)) << "D not restored";
    EXPECT_TRUE(y.isApprox(y0, 1e-9)) << "y not restored";
}

/** @brief After restore() wrote X and D back, the state of the solver fits them standardized: a step
 *  refuses, the path stays readable, and reconnect() to matrices in that state lets the solver run on. */
TEST_F(TSolverInitTest, AStepAfterRestoreRefusesUntilReconnect) {
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TSolverLARS solver(X_map, D_map, y_map);
    solver.execute_step(2, true);
    Eigen::MatrixXd X_std = X, D_std = D;   // the standardized state of the run
    const Eigen::VectorXd beta = solver.get_beta(-1);
    solver.restore(X_map, D_map, y_map);
    try {
        solver.execute_step(4, true);
        FAIL() << "expected std::logic_error";
    } catch (const std::logic_error& e) {
        EXPECT_STREQ(e.what(), "TLARS: execute_step(): restore() gave X and D back, and the state of the solver "
                               "fits them standardized. Construct a new solver, or reconnect() it to matrices in "
                               "that state.");
    }
    EXPECT_TRUE(solver.get_beta(-1).isApprox(beta, 0.0));

    Eigen::Map<Eigen::MatrixXd> X_std_map(X_std.data(), X_std.rows(), X_std.cols());
    Eigen::Map<Eigen::MatrixXd> D_std_map(D_std.data(), D_std.rows(), D_std.cols());
    solver.reconnect(X_std_map, D_std_map);
    EXPECT_NO_THROW(solver.execute_step(4, true));
}

/** @brief A design without rows or columns is refused at construction, and a writer refuses an entry of X or
 *  D that is not finite before it writes: the centering would turn the whole column into NaN. */
TEST_F(TSolverInitTest, AnEmptyDesignAndANonFiniteEntryOfAWriterAreRefused) {
    Eigen::MatrixXd none(200, 0);
    Eigen::Map<Eigen::MatrixXd> none_map(none.data(), 200, 0);
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
    try {
        TSolverLARS solver(none_map, D_map, y_map);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "T-solver: X must have at least one row and one column. Got: 200 x 0");
    }

    X(5, 2) = std::numeric_limits<double>::infinity();
    const Eigen::MatrixXd X0 = X, D0 = D;
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    try {
        TSolverLARS solver(X_map, D_map, y_map);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "TLARS: X(5, 2) is not finite (NaN or Inf; 0-based indices). A writer standardizes "
                               "X in place, which turns that column into NaN: clean or impute column 2 before "
                               "constructing the solver, or construct a reader (normalize = false, intercept = "
                               "false).");
    }
    EXPECT_TRUE((X.array() == X0.array()).all()) << "a refused writer wrote X";

    X(5, 2) = 1.0;
    D(0, 1) = std::numeric_limits<double>::infinity();
    try {
        TSolverLARS solver(X_map, D_map, y_map);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("TLARS: D(0, 1) is not finite"), std::string::npos) << e.what();
    }
    EXPECT_EQ(X(0, 0), X0(0, 0));
}

/** @brief The default tie seed is fixed: two solvers built with default
 *         options start from the same tie-break engine state (reproducible
 *         runs also where exact ties occur); a negative seed draws from
 *         std::random_device. Readers, so both share the fixture buffers. */
/** @brief The tolerance of a solver is positive and finite. The options and the setter refuse another value,
 *  the design stays untouched by a refused construction, and the Kahan setter refuses an interval of 0. */
TEST_F(TSolverInitTest, ToleranceAndKahanIntervalAreChecked) {
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
    const Eigen::MatrixXd X_before = X;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    for (const double bad : {0.0, -1e-6, nan, inf}) {
        trex::tsolvers::ad::TSolverOptions options;
        options.tol = bad;
        EXPECT_THROW(TSolverLARS(X_map, D_map, y_map, options), std::invalid_argument) << "tol = " << bad;
        EXPECT_TRUE(X == X_before) << "tol = " << bad;
    }

    TSolverLARS solver(X_map, D_map, y_map);
    for (const double bad : {0.0, -1e-6, nan, inf}) {
        EXPECT_THROW(solver.set_tolerance(bad), std::invalid_argument) << "tol = " << bad;
    }
    // A built solver knows its tag, so the setter speaks under it and not as "T-solver"
    try {
        solver.set_tolerance(-1.0);
        ADD_FAILURE() << "set_tolerance(-1) passed";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "TLARS: tol must be positive and finite. Got: -1");
    }
    EXPECT_NO_THROW(solver.set_tolerance(1e-9));

    const std::size_t interval = solver.get_kahan_refresh_interval();
    try {
        solver.set_kahan_refresh_interval(0);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "TLARS: the Kahan refresh interval must be >= 1. Got: 0");
    }
    EXPECT_EQ(solver.get_kahan_refresh_interval(), interval);
    solver.set_kahan_refresh_interval(7);
    EXPECT_EQ(solver.get_kahan_refresh_interval(), 7u);
}

/** @brief T-ENET and T-ENET-Aug report the ridge weight of their options, as the informed elastic nets do. */
TEST_F(TSolverInitTest, TheElasticNetsReportTheirLambda2) {
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    for (const double lambda2 : {0.0, 0.5}) {
        trex::tsolvers::ad::TSolverOptions options;
        options.lambda2 = lambda2;
        {
            // A writer: it gives X and D back before the next solver takes them
            const TSolverENET native(X_map, D_map, y_map, options);
            EXPECT_EQ(native.get_lambda2(), lambda2);
        }
        const TSolverENETAug augmented(X_map, D_map, y_map, options);
        EXPECT_EQ(augmented.get_lambda2(), lambda2);
    }
}

/** @brief A NaN is no penalty and no step fraction: the solvers refuse it as they refuse a value outside the
 *  range. */
TEST_F(TSolverInitTest, ANaNOptionIsRefused) {
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
    const double nan = std::numeric_limits<double>::quiet_NaN();

    trex::tsolvers::ad::TSolverOptions penalty;
    penalty.lambda2 = nan;
    EXPECT_THROW(TSolverENET(X_map, D_map, y_map, penalty), std::invalid_argument);

    trex::tsolvers::ad::TSolverOptions fraction;
    fraction.rho_afs = nan;
    EXPECT_THROW(trex::tsolvers::ad::linear_model::afs_based::TSolverAFS(X_map, D_map, y_map, fraction),
                 std::invalid_argument);
}

TEST_F(TSolverInitTest, DefaultTieSeedIsReproducible) {
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    trex::tsolvers::ad::TSolverOptions reader;
    reader.normalize = false;
    reader.intercept = false;
    EXPECT_EQ(reader.tie_seed, 0);

    TSolverLARS a(X_map, D_map, y_map, reader);
    TSolverLARS b(X_map, D_map, y_map, reader);
    EXPECT_TRUE(a.get_rng() == b.get_rng());

    trex::tsolvers::ad::TSolverOptions entropy = reader;
    entropy.tie_seed = -1;
    TSolverLARS c(X_map, D_map, y_map, entropy);
    TSolverLARS d(X_map, D_map, y_map, entropy);
    EXPECT_FALSE(c.get_rng() == d.get_rng());  // equal with probability 2^-32
}


/** @brief The thread budget of a solver's own regions defaults to 1 (serial),
 *         a value below 1 throws (there is no "every core" value), and the
 *         setter follows the same rules. */
TEST_F(TSolverInitTest, ThreadBudgetDefaultsToSerial) {
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    trex::tsolvers::ad::TSolverOptions reader;
    reader.normalize = false;
    reader.intercept = false;
    EXPECT_EQ(reader.n_threads, 1);

    TSolverLARS serial(X_map, D_map, y_map, reader);
    EXPECT_EQ(serial.get_num_threads(), 1);

    trex::tsolvers::ad::TSolverOptions zero = reader;
    zero.n_threads = 0;   // no "every core" value: below 1 throws
    EXPECT_THROW(TSolverLARS(X_map, D_map, y_map, zero), std::invalid_argument);

    trex::tsolvers::ad::TSolverOptions negative = reader;
    negative.n_threads = -1;
    EXPECT_THROW(TSolverLARS(X_map, D_map, y_map, negative), std::invalid_argument);

    serial.set_num_threads(4);
    EXPECT_EQ(serial.get_num_threads(), 4);
    EXPECT_THROW(serial.set_num_threads(-2), std::invalid_argument);
    // The constructor speaks as "T-solver", the setter of a built solver under its tag
    try {
        TSolverLARS refused(X_map, D_map, y_map, zero);
        ADD_FAILURE() << "n_threads = 0 passed";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "T-solver: n_threads must be >= 1. Got: 0");
    }
    try {
        serial.set_num_threads(0);
        ADD_FAILURE() << "set_num_threads(0) passed";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "TLARS: n_threads must be >= 1. Got: 0");
    }
    EXPECT_EQ(serial.get_num_threads(), 4);
}

// ========================================================================================
} /* End of namespace trex::test::tsolvers::ad::linear_model */
