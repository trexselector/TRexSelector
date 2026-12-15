// ========================================================================================
/**
 * @file test_utils_deprecated_names.cpp
 *
 * @brief The old type names and enumerators are aliases of the new ones, the old include paths of the
 *        T-solvers, the biobank screening and the metrics forward to the new files, the old names
 *        of the virtual functions of TSolverBase forward to the new ones, and the old call shape of
 *        the PCA gives the values of the new one.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <cmath>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>

// project includes
#include <tsolvers/ad/solver_utils/solver_preprocessing.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_experiment_runner.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/distance_policy.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_types.hpp>
#include <ml_methods/model_selection/enet_cv_ccd.hpp>
#include <ml_methods/model_selection/lambda2_cv_diagnostics.hpp>
#include <ml_methods/model_selection/ridge_cv_svd.hpp>
#include <ml_methods/pca/pca.hpp>
#include <ml_methods/ridge_regression/ridge.hpp>
#include <ml_methods/svd/svd.hpp>
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>
#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_solver_dispatch.hpp>
#include <tsolvers/ad/linear_model/afs_based/tsolver_afs.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_tiknet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_stagewise.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_stepwise.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_acgp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_gp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_mp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_ncgmp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_omp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_ools.hpp>
#include <tsolvers/ad/tsolver_options.hpp>
#include <tsolvers/ad/tsolver_base.hpp>
#include <utils/datageneration/utils_dummygen.hpp>
#include <utils/global_temp_dir.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_temp_dir_manager.hpp>

// The old include paths forward to the new files. Each one prints a note on purpose.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-W#pragma-messages"
#endif
#include <tsolvers/ad/linear_model/afs_based/tafs_solver.hpp>
#include <tsolvers/ad/linear_model/lars_based/tenet_aug_solver.hpp>
#include <tsolvers/ad/linear_model/lars_based/tenet_solver.hpp>
#include <tsolvers/ad/linear_model/lars_based/tienet_aug_solver.hpp>
#include <tsolvers/ad/linear_model/lars_based/tienet_solver.hpp>
#include <tsolvers/ad/linear_model/lars_based/tiknet_solver.hpp>
#include <tsolvers/ad/linear_model/lars_based/tlars_solver.hpp>
#include <tsolvers/ad/linear_model/lars_based/tlasso_solver.hpp>
#include <tsolvers/ad/linear_model/lars_based/tstagewise_solver.hpp>
#include <tsolvers/ad/linear_model/lars_based/tstepwise_solver.hpp>
#include <tsolvers/ad/linear_model/omp_based/tacgp_solver.hpp>
#include <tsolvers/ad/linear_model/omp_based/tgp_solver.hpp>
#include <tsolvers/ad/linear_model/omp_based/tmp_solver.hpp>
#include <tsolvers/ad/linear_model/omp_based/tncgmp_solver.hpp>
#include <tsolvers/ad/linear_model/omp_based/tomp_solver.hpp>
#include <tsolvers/ad/linear_model/omp_based/tools_solver.hpp>
#include <tsolvers/ad/solver_options.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_biobank_screening.hpp>
#include <utils/eval_metrics/utils_eval_composites.hpp>
#include <utils/eval_metrics/utils_eval_counts.hpp>
#include <utils/eval_metrics/utils_eval_rates.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

// ========================================================================================

// The old names warn on purpose. This file is the one place that uses them.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif

static_assert(std::is_same_v<trex::ml_methods::model_selection::enet_cv_ccd,
                             trex::ml_methods::model_selection::ElasticNetCV>);
static_assert(std::is_same_v<trex::ml_methods::model_selection::enet_gaussian,
                             trex::ml_methods::model_selection::ElasticNet>);
static_assert(std::is_same_v<trex::ml_methods::model_selection::lambda2_cv_diagnostics,
                             trex::ml_methods::model_selection::Lambda2CVDiagnostics>);
static_assert(std::is_same_v<trex::ml_methods::model_selection::ridge_cv_svd,
                             trex::ml_methods::model_selection::RidgeCV>);
static_assert(std::is_same_v<trex::ml_methods::ridge::RidgeSolver,
                             trex::ml_methods::ridge::Ridge>);
static_assert(std::is_same_v<trex::ml_methods::svd::SVDSolver,
                             trex::ml_methods::svd::SVD>);
// The solver enumeration of the EN track is TSolverType now, and its values keep their names
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_gvs::ENSolverType,
                             trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType>);
static_assert(trex::trex_selector_methods::ad::trex_gvs::ENSolverType::TENET_AUG ==
              trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType::TENET_AUG);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_biobank_screening::BiobankScreenTRex,
                             trex::trex_selector_methods::ad::trex_biobank_screening::TRexBiobankScreeningSelector>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_biobank_screening::BiobankScreenTRexControl,
                             trex::trex_selector_methods::ad::trex_biobank_screening::TRexBiobankScreeningControl>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_biobank_screening::BiobankScreenTRexResult,
                             trex::trex_selector_methods::ad::trex_biobank_screening::TRexBiobankScreeningResult>);
static_assert(std::is_same_v<
    trex::trex_selector_methods::ad::trex_biobank_screening::TRexBiobankScreeningSelector::BiobankScreenTRexStatistics,
    trex::trex_selector_methods::ad::trex_biobank_screening::TRexBiobankScreeningStatistics>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_core::TRexControlParameter,
                             trex::trex_selector_methods::ad::trex_core::TRexControl>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_core::TRexSelector::SelectionResult,
                             trex::trex_selector_methods::ad::trex_core::TRexResult>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_da::TRexDAControlParameter,
                             trex::trex_selector_methods::ad::trex_da::TRexDAControl>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_da::TRexDASelector::DASelectionResult,
                             trex::trex_selector_methods::ad::trex_da::TRexDAResult>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_gvs::TRexGVSControlParameter,
                             trex::trex_selector_methods::ad::trex_gvs::TRexGVSControl>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_gvs::TRexGVSSelector::GVSSelectionResult,
                             trex::trex_selector_methods::ad::trex_gvs::TRexGVSResult>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_screening::ScreenTRexControlParameter,
                             trex::trex_selector_methods::ad::trex_screening::TRexScreeningControl>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_screening::ScreenTRexSelectionResult,
                             trex::trex_selector_methods::ad::trex_screening::TRexScreeningResult>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_screening::ScreenTRexSelector,
                             trex::trex_selector_methods::ad::trex_screening::TRexScreeningSelector>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_spca::TRexSPCA,
                             trex::trex_selector_methods::ad::trex_spca::TRexSPCASelector>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_spca::TRexSPCAControlParameter,
                             trex::trex_selector_methods::ad::trex_spca::TRexSPCAControl>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_tikhonov::TRexTikhonovControlParameter,
                             trex::trex_selector_methods::ad::trex_tikhonov::TRexTikhonovControl>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::utils::solver_dispatch::SolverHyperparameters,
                             trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverParams>);
static_assert(std::is_same_v<trex::tsolvers::ad::SolverOptions,
                             trex::tsolvers::ad::TSolverOptions>);
static_assert(std::is_same_v<trex::tsolvers::ad::TSolver_Base,
                             trex::tsolvers::ad::TSolverBase>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::afs_based::TAFS_Solver,
                             trex::tsolvers::ad::linear_model::afs_based::TSolverAFS>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::lars_based::TENETAug_Solver,
                             trex::tsolvers::ad::linear_model::lars_based::TSolverENETAug>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::lars_based::TENET_Solver,
                             trex::tsolvers::ad::linear_model::lars_based::TSolverENET>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::lars_based::TIENETAug_Solver,
                             trex::tsolvers::ad::linear_model::lars_based::TSolverIENETAug>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::lars_based::TIENET_Solver,
                             trex::tsolvers::ad::linear_model::lars_based::TSolverIENET>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::lars_based::TIKNET_Solver,
                             trex::tsolvers::ad::linear_model::lars_based::TSolverTIKNET>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::lars_based::TLARS_Solver,
                             trex::tsolvers::ad::linear_model::lars_based::TSolverLARS>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::lars_based::TLASSO_Solver,
                             trex::tsolvers::ad::linear_model::lars_based::TSolverLASSO>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::lars_based::TSTAGEWISE_Solver,
                             trex::tsolvers::ad::linear_model::lars_based::TSolverStagewise>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::lars_based::TSTEPWISE_Solver,
                             trex::tsolvers::ad::linear_model::lars_based::TSolverStepwise>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::omp_based::TACGP_Solver,
                             trex::tsolvers::ad::linear_model::omp_based::TSolverACGP>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::omp_based::TGP_Solver,
                             trex::tsolvers::ad::linear_model::omp_based::TSolverGP>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::omp_based::TMP_Solver,
                             trex::tsolvers::ad::linear_model::omp_based::TSolverMP>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::omp_based::TNCGMP_Solver,
                             trex::tsolvers::ad::linear_model::omp_based::TSolverNCGMP>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::omp_based::TOMP_Solver,
                             trex::tsolvers::ad::linear_model::omp_based::TSolverOMP>);
static_assert(std::is_same_v<trex::tsolvers::ad::linear_model::omp_based::TOOLS_Solver,
                             trex::tsolvers::ad::linear_model::omp_based::TSolverOOLS>);
static_assert(std::is_same_v<trex::utils::datageneration::dummygen::Distribution,
                             trex::utils::datageneration::dummygen::DummyDistribution>);

// The old names of the enumeration types.
static_assert(std::is_same_v<trex::trex_selector_methods::ad::utils::solver_dispatch::SolverTypeForTRex,
                             trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_gvs::LambdaSelectionMethod,
                             trex::trex_selector_methods::ad::trex_gvs::GVSLambda2Method>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_tikhonov::TikLambda2Method,
                             trex::trex_selector_methods::ad::trex_tikhonov::TikhonovLambda2Method>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_tikhonov::TikPenaltyStructure,
                             trex::trex_selector_methods::ad::trex_tikhonov::TikhonovPenaltyStructure>);
static_assert(std::is_same_v<trex::trex_selector_methods::ad::trex_screening::ScreenTRexMethod,
                             trex::trex_selector_methods::ad::trex_screening::ScreeningMethod>);
static_assert(std::is_same_v<trex::tsolvers::ad::solver_utils::preprocessing::ScalingMode,
                             trex::tsolvers::ad::solver_utils::preprocessing::TSolverScalingMode>);
static_assert(std::is_same_v<trex::tsolvers::ad::ScalingMode,
                             trex::tsolvers::ad::TSolverScalingMode>);

// The old enumerators have the value of the new ones.
static_assert(trex::utils::memmap::AccessMode::ReadOnly == trex::utils::memmap::AccessMode::READ_ONLY);
static_assert(trex::utils::memmap::AccessMode::ReadWrite == trex::utils::memmap::AccessMode::READ_WRITE);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::Ward ==
              trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::WARD);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::Average ==
              trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::AVERAGE);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::Complete ==
              trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::COMPLETE);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::Single ==
              trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::SINGLE);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::Median ==
              trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::MEDIAN);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::Centroid ==
              trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::CENTROID);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::DistanceMetric::Euclidean ==
              trex::ml_methods::clustering::hierarchical::agglomerative::DistanceMetric::EUCLIDEAN);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::DistanceMetric::Correlation ==
              trex::ml_methods::clustering::hierarchical::agglomerative::DistanceMetric::CORRELATION);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::DistanceMetric::Manhattan ==
              trex::ml_methods::clustering::hierarchical::agglomerative::DistanceMetric::MANHATTAN);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::DistanceMetric::Correlation_LSH_Filter ==
              trex::ml_methods::clustering::hierarchical::agglomerative::DistanceMetric::CORRELATION_LSH_FILTER);
static_assert(trex::ml_methods::clustering::hierarchical::agglomerative::DistanceMetric::Correlation_LSH_Approx ==
              trex::ml_methods::clustering::hierarchical::agglomerative::DistanceMetric::CORRELATION_LSH_APPROX);
static_assert(trex::tsolvers::ad::NCGMPVariant::LineSearch == trex::tsolvers::ad::NCGMPVariant::LINE_SEARCH);
static_assert(trex::tsolvers::ad::NCGMPVariant::FullyCorrective ==
              trex::tsolvers::ad::NCGMPVariant::FULLY_CORRECTIVE);
static_assert(trex::trex_selector_methods::ad::trex_spca::SPCAMode::ActiveSet ==
              trex::trex_selector_methods::ad::trex_spca::SPCAMode::ACTIVE_SET);
static_assert(trex::trex_selector_methods::ad::trex_spca::SPCAMode::Thresholded ==
              trex::trex_selector_methods::ad::trex_spca::SPCAMode::THRESHOLDED);
static_assert(trex::trex_selector_methods::ad::utils::experiment_runner::ExperimentStrategy::Standard ==
              trex::trex_selector_methods::ad::utils::experiment_runner::ExperimentStrategy::STANDARD);
static_assert(trex::trex_selector_methods::ad::utils::experiment_runner::ExperimentStrategy::Permutation ==
              trex::trex_selector_methods::ad::utils::experiment_runner::ExperimentStrategy::PERMUTATION);
static_assert(trex::trex_selector_methods::ad::utils::experiment_runner::ExperimentStrategy::PermutationSeeded ==
              trex::trex_selector_methods::ad::utils::experiment_runner::ExperimentStrategy::PERMUTATION_SEEDED);
static_assert(trex::trex_selector_methods::ad::utils::experiment_runner::ExperimentStrategy::Seeded ==
              trex::trex_selector_methods::ad::utils::experiment_runner::ExperimentStrategy::SEEDED);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::Normal ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::NORMAL);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::Uniform ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::UNIFORM);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::Rademacher ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::RADEMACHER);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::StudentT ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::STUDENT_T);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::Laplace ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::LAPLACE);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::Gumbel ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::GUMBEL);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::Triangle ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::TRIANGLE);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::UniformSphere ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::UNIFORM_SPHERE);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::Mammen ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::MAMMEN);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::ConstrainedSparseRademacher ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::CONSTRAINED_SPARSE_RADEMACHER);
static_assert(trex::utils::datageneration::dummygen::DummyDistribution::Type::Logistic ==
              trex::utils::datageneration::dummygen::DummyDistribution::Type::LOGISTIC);

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

// ========================================================================================

// Embed into test namespace
namespace trex::test::utils {

/** @brief The checks of this file run at compile time. */
TEST(DeprecatedNamesTest, OldTypeNamesAreAliases) {
    SUCCEED();
}

/** @brief The old header paths of the metrics give the functions of trex::metrics. */
TEST(DeprecatedNamesTest, OldMetricPathsForward) {
    EXPECT_DOUBLE_EQ(trex::metrics::fdp({1, 2}, {1}), 0.5);
}

// The old virtual names warn on purpose.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif

/** @brief The ten old virtual names of TSolverBase forward to the new ones: a run through the old
 *         names gives what a run through the new names gives on a copy of the data. */
TEST(DeprecatedNamesTest, OldVirtualNamesForward) {
    using trex::tsolvers::ad::linear_model::lars_based::TSolverLARS;
    const Eigen::Index n = 30;
    const Eigen::Index p = 6;
    Eigen::MatrixXd X(n, p);
    Eigen::MatrixXd D(n, p);
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < p; ++j) {
            X(i, j) = std::sin(0.37 * static_cast<double>((i + 1) * (j + 1)));
            D(i, j) = std::cos(0.53 * static_cast<double>((i + 1) * (j + 2)));
        }
        y(i) = 2.0 * X(i, 0) - 1.5 * X(i, 3) + 0.1 * std::sin(1.7 * static_cast<double>(i));
    }
    Eigen::MatrixXd X_old = X;
    Eigen::MatrixXd D_old = D;
    Eigen::VectorXd y_old = y;
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), n, p);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);
    Eigen::Map<Eigen::MatrixXd> X_old_map(X_old.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> D_old_map(D_old.data(), n, p);
    Eigen::Map<Eigen::VectorXd> y_old_map(y_old.data(), n);

    TSolverLARS by_new(X_map, D_map, y_map);
    by_new.set_tolerance(1e-10);
    by_new.set_tie_seed(7u);
    by_new.set_num_threads(1);
    by_new.execute_step(2, true);

    TSolverLARS by_old(X_old_map, D_old_map, y_old_map);
    by_old.setTolerance(1e-10);
    by_old.setTieSeed(7u);
    by_old.setNumThreads(1);
    by_old.executeStep(2, true);

    EXPECT_EQ(by_old.get_num_threads(), 1);
    EXPECT_GT(by_new.get_num_steps(), 0u);
    EXPECT_EQ(by_old.get_num_steps(), by_new.get_num_steps());
    EXPECT_EQ(by_old.solverTypeToString(), by_new.solver_type_to_string());
    EXPECT_TRUE((by_old.getBeta().array() == by_new.get_beta().array()).all());
    EXPECT_EQ(by_old.getIntercept(), by_new.get_intercept());
    EXPECT_TRUE((by_old.getBetaPathSparse().dense().array() == by_new.get_beta_path().dense().array()).all());
    EXPECT_EQ(by_old.getCp(), by_new.get_cp());
    EXPECT_EQ(by_old.memoryBytes(), by_new.get_memory_bytes());
}

/** @brief The old call shape of the PCA, with the data in the constructor, gives the values of the
 *         new one and keeps its checks. */
TEST(DeprecatedNamesTest, OldCallShapeOfThePCA) {
    using trex::ml_methods::pca::PCA;
    using trex::ml_methods::pca::PCAResult;
    const Eigen::Index n = 30;
    const Eigen::Index p = 8;
    Eigen::MatrixXd X(n, p);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < p; ++j) {
            X(i, j) = std::sin(0.41 * static_cast<double>((i + 1) * (j + 1))) + 0.1 * static_cast<double>(j);
        }
    }
    const Eigen::MatrixXd X0 = X;

    // The values of the new shape
    Eigen::MatrixXd X_new = X0;
    PCA by_new;
    const PCAResult expected = by_new.fit(X_new, 3);
    by_new.restore();

    // The old constructor checks the shape before it writes
    EXPECT_THROW((PCA{X, 9}), std::invalid_argument);
    EXPECT_EQ((X - X0).cwiseAbs().maxCoeff(), 0.0);

    {
        PCA by_old(X, 3);
        // The old constructor has preprocessed X, so the means stand before fit()
        EXPECT_FALSE(X.isApprox(X0, 1e-12));
        EXPECT_EQ((by_old.get_means() - by_new.get_means()).cwiseAbs().maxCoeff(), 0.0);
        EXPECT_THROW(by_old.get_loadings(), std::logic_error);

        const PCAResult result = by_old.fit();
        EXPECT_EQ((result.V - expected.V).cwiseAbs().maxCoeff(), 0.0);
        EXPECT_EQ((result.Z - expected.Z).cwiseAbs().maxCoeff(), 0.0);
        EXPECT_EQ((result.explained_variance - expected.explained_variance).cwiseAbs().maxCoeff(), 0.0);
        EXPECT_THROW(by_old.fit(), std::logic_error);   // the old fit() runs once

        // restore(X) takes the matrix of the fit alone
        Eigen::MatrixXd other = Eigen::MatrixXd::Zero(n, p);
        Eigen::MatrixXd wrong = Eigen::MatrixXd::Zero(n + 1, p);
        EXPECT_THROW(by_old.restore(other), std::invalid_argument);
        EXPECT_THROW(by_old.restore(wrong), std::invalid_argument);
        by_old.restore(X);
        EXPECT_TRUE(X.isApprox(X0, 1e-12));
    }
    EXPECT_TRUE(X.isApprox(X0, 1e-12));   // written back once

    // fit() without arguments has no data on an object of the new shape
    PCA without_data;
    EXPECT_THROW(without_data.fit(), std::logic_error);

    // The old read-only factory never writes its matrix
    Eigen::MatrixXd X_ro = X0;
    const Eigen::MatrixXd& Xc = X_ro;
    {
        PCA ro = PCA::read_only(Xc, 3);
        const PCAResult r = ro.fit();
        Eigen::MatrixXd X_plain = X0;
        PCA plain(/*center=*/false, /*normalize=*/false);
        const PCAResult r2 = plain.fit(X_plain, 3);
        EXPECT_EQ((r.V - r2.V).cwiseAbs().maxCoeff(), 0.0);

        // A row-major matrix reaches the factory as a copy inside the Eigen::Ref, which dies with the call:
        // the factory fits at once, and fit() returns the values of the column-major matrix.
        const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> X_rows = X0;
        PCA ro_rows = PCA::read_only(X_rows, 3);
        EXPECT_THROW(ro_rows.get_loadings(), std::logic_error);   // fitted from fit() on, as before
        const PCAResult r_rows = ro_rows.fit();
        EXPECT_EQ((r_rows.V - r2.V).cwiseAbs().maxCoeff(), 0.0);
        EXPECT_EQ((r_rows.Z - r2.Z).cwiseAbs().maxCoeff(), 0.0);
        EXPECT_EQ((r_rows.explained_variance - r2.explained_variance).cwiseAbs().maxCoeff(), 0.0);
        EXPECT_THROW(ro_rows.fit(), std::logic_error);   // the old fit() runs once
    }
    EXPECT_EQ((X_ro - X0).cwiseAbs().maxCoeff(), 0.0);
}

/** @brief The old setter of the temporary directory does what TempDirManager::set_custom_temp_dir() does:
 *         it refuses a directory that does not exist and writes the one store that both getters read. */
TEST(DeprecatedNamesTest, OldTempDirSetterChecksAndWritesTheOneStore) {
    namespace fs = std::filesystem;
    using trex::trex_selector_methods::ad::utils::filesystem::TempDirManager;
    std::random_device rd;
    const fs::path dir = fs::temp_directory_path() /
                         ("trex_old_setter_test_" + std::to_string(rd()) + "_" + std::to_string(rd()));
    ASSERT_TRUE(fs::create_directory(dir));
    const fs::path missing = dir / "missing";

    trex::utils::set_global_temp_dir(dir.string());
    EXPECT_EQ(TempDirManager::base_dir(), dir);
    EXPECT_EQ(trex::utils::get_global_temp_dir(), dir);

    try {
        trex::utils::set_global_temp_dir(missing.string());
        ADD_FAILURE() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()), "set_temp_dir: '" + missing.string() + "' does not exist or is "
                                         "no directory. Create it first, or pass an existing directory.");
    }
    EXPECT_EQ(TempDirManager::base_dir(), dir);   // a refused directory changes nothing

    // The public setter writes the store that the old getter reads, and the empty string is the default
    TempDirManager::set_custom_temp_dir("");
    EXPECT_EQ(trex::utils::get_global_temp_dir(), fs::temp_directory_path());
    EXPECT_EQ(TempDirManager::base_dir(), fs::temp_directory_path());
    std::error_code ec;
    fs::remove_all(dir, ec);
}

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

} // namespace trex::test::utils
