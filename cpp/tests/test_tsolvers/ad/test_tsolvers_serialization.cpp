// ========================================================================================
// test_tsolvers_serialization.cpp
// ========================================================================================
/**
 * @file test_tsolvers_serialization.cpp
 *
 * @brief Unit tests verifying serialization and warm-start capabilities
 *        for TSolverBase via the concrete proxy TSolverLARS.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>

// std includes
#include <filesystem>
#include <string>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>

// utils includes
#include <utils/datageneration/utils_datagen.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::tsolvers::ad::linear_model {

using namespace trex::tsolvers::ad::linear_model::lars_based;
using namespace trex::utils::datageneration::datagen;
namespace fs = std::filesystem;

// ========================================================================================

class TSolverSerializationTest : public ::testing::Test {
protected:
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;

    void SetUp() override {
        // Construct a small, well-behaved dataset for testing
        SyntheticData data(
            150, 40, 40,
            {5, 15, 25},
            {4.0, -2.5, 3.1},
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

/** @brief Verify resuming essentially replicates a continuous run */
TEST_F(TSolverSerializationTest, ExpectResumePathMatchesContinuousPath) {
    // CRUCIAL: TSolverBase mutates the input matrices via Eigen::Map because of normalization!
    // If we run `ref_solver` on X, X is permanently centered and scaled.
    // `partial_solver` would then receive ALREADY NORMALIZED data, calculate new normalization
    // weights, and diverge!
    // We must pass a copy to the second workflow.

    auto X2 = X; auto D2 = D; auto y2 = y;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    // 1. Continuous Reference execution to T_stop = 10
    TSolverLARS ref_solver(X_map, D_map, y_map);
    ref_solver.execute_step(10, true);

    Eigen::Map<Eigen::MatrixXd> X_map2(X2.data(), X2.rows(), X2.cols());
    Eigen::Map<Eigen::MatrixXd> D_map2(D2.data(), D2.rows(), D2.cols());
    Eigen::Map<Eigen::VectorXd> y_map2(y2.data(), y2.size());

    // 2. Partial execution followed by save and resume
    TSolverLARS partial_solver(X_map2, D_map2, y_map2);
    partial_solver.execute_step(5, true);

    std::string checkpoint = ::testing::TempDir() + "temp_tlars_checkpoint.bin";
    partial_solver.save(checkpoint);

    // Ensure checkpoint exists
    EXPECT_TRUE(fs::exists(checkpoint));

    // Reload from file (Provide the tracking maps which hold their internally preprocessed state)
    TSolverLARS resumed_solver = TSolverLARS::load(checkpoint, X_map2, D_map2);

    // Verify it picked up correctly
    EXPECT_EQ(resumed_solver.get_num_steps(), partial_solver.get_num_steps());

    // Continue execution to T_stop = 10
    resumed_solver.execute_step(10, true);

    // Assert parity against the uninterrupted run
    EXPECT_EQ(ref_solver.get_num_steps(), resumed_solver.get_num_steps());

    auto ref_beta = ref_solver.get_beta(-1);
    auto res_beta = resumed_solver.get_beta(-1);

    // Exact state mapping implies minimal floating point drift
    EXPECT_TRUE(ref_beta.isApprox(res_beta, 1e-9));

    // Cleanup
    fs::remove(checkpoint);
}

// ========================================================================================
} /* End of namespace trex::test::tsolvers::ad::linear_model */
