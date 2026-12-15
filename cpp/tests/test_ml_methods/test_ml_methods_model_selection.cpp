// ==================================================================================
/**
 * @file test_ml_methods_model_selection.cpp
 *
 * @brief Unit tests for ML methods model selection: the coordinate-descent
 *        elastic-net engine (ElasticNet), its CV wrapper (ElasticNetCV), and
 *        the SVD-based ridge CV (RidgeCV).
 */
// ==================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

// Eigen includes
#include <Eigen/Dense>

// project ml_methods includes
#include <ml_methods/model_selection/enet_cv_ccd.hpp>
#include <ml_methods/model_selection/ridge_cv_svd.hpp>
#include <ml_methods/model_selection/ienet_cv_ccd.hpp>
#include <ml_methods/model_selection/tikhonov_cv_svd.hpp>

// Eigen sparse (Tikhonov K construction)
#include <Eigen/SparseCore>

// ==================================================================================

// Embed into test namespace
namespace trex::test::ml_methods::model_selection {

using namespace trex::ml_methods::model_selection;

// ==================================================================================
// Helpers: deterministic data generation independent of global RNG state
// ==================================================================================

namespace {

Eigen::MatrixXd random_matrix(Eigen::Index n, Eigen::Index p, unsigned seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    return Eigen::MatrixXd::NullaryExpr(
        n, p, [&](Eigen::Index, Eigen::Index) { return dist(gen); });
}

Eigen::VectorXd random_vector(Eigen::Index n, unsigned seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    return Eigen::VectorXd::NullaryExpr(
        n, [&](Eigen::Index) { return dist(gen); });
}

/** @brief glmnet-style preprocessing replicated for reference computations. */
struct GlmnetScaling {
    Eigen::VectorXd x_mean;   // column means
    Eigen::VectorXd x_scale;  // column population SDs
    Eigen::MatrixXd Xs;       // centered + standardised predictors
    double          y_mean;
    double          y_scale;  // population SD of y
    Eigen::VectorXd ycs;      // centered response / y_scale
};

GlmnetScaling glmnet_preprocess(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) {
    const Eigen::Index n = X.rows(), p = X.cols();
    GlmnetScaling s;
    s.x_mean = X.colwise().mean();
    Eigen::MatrixXd Xc = X.rowwise() - s.x_mean.transpose();
    s.x_scale.resize(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        s.x_scale(j) = std::sqrt(Xc.col(j).squaredNorm() / static_cast<double>(n));
    }
    s.Xs = Xc * s.x_scale.cwiseInverse().asDiagonal();
    s.y_mean = y.mean();
    Eigen::VectorXd yc = y.array() - s.y_mean;
    s.y_scale = std::sqrt(yc.squaredNorm() / static_cast<double>(n));
    s.ycs = yc / s.y_scale;
    return s;
}

} // namespace


// ==================================================================================
// ElasticNet: coordinate-descent engine
// ==================================================================================

/**
 * @brief Ridge (alpha = 0) at a single lambda must match the closed-form solution
 *        of glmnet's standardised-space problem:
 *          beta_s = (Xs^T Xs / n + (lambda/y_scale) I)^{-1} Xs^T ycs / n
 *        back-scaled to the original parameterisation.
 */
TEST(EnetGaussianTest, RidgeClosedFormSingleLambda) {
    const Eigen::Index n = 20, p = 5;
    Eigen::MatrixXd X = random_matrix(n, p, 7);
    Eigen::VectorXd w(p);
    w << 2.0, -1.0, 0.5, 0.0, 1.5;
    Eigen::VectorXd y = X * w + 0.1 * random_vector(n, 8);

    const double lambda = 0.5;
    Eigen::VectorXd grid(1);
    grid << lambda;

    ElasticNet en;
    en.fit(X, y, grid, /*alpha=*/0.0, /*standardize=*/true, /*intercept=*/true,
           /*use_strong_rule=*/false, /*max_iter=*/100000, /*tol=*/1e-12);
    ASSERT_TRUE(en.get_converged());

    // Closed-form reference
    const GlmnetScaling s = glmnet_preprocess(X, y);
    const double lam_int = lambda / s.y_scale;
    const Eigen::MatrixXd A =
        s.Xs.transpose() * s.Xs / static_cast<double>(n)
        + lam_int * Eigen::MatrixXd::Identity(p, p);
    const Eigen::VectorXd b_s =
        A.ldlt().solve(s.Xs.transpose() * s.ycs / static_cast<double>(n));
    const Eigen::VectorXd beta_ref =
        (b_s.array() * s.y_scale / s.x_scale.array()).matrix();
    const double a0_ref = s.y_mean - s.x_mean.dot(beta_ref);

    ASSERT_EQ(en.get_coef().cols(), 1);
    EXPECT_TRUE(en.get_coef().col(0).isApprox(beta_ref, 1e-6))
        << "CD ridge deviates from the closed-form solution.";
    EXPECT_NEAR(en.get_intercepts()(0), a0_ref, 1e-6);
}


/**
 * @brief fit_grid(), the name of R and Python, fits the same path as the grid overload of fit().
 */
TEST(EnetGaussianTest, FitGridEqualsTheGridOverloadOfFit) {
    const Eigen::Index n = 30, p = 6;
    const Eigen::MatrixXd X = random_matrix(n, p, 21);
    const Eigen::VectorXd y = X.col(0) - 0.5 * X.col(3) + 0.2 * random_vector(n, 22);
    Eigen::VectorXd grid(4);
    grid << 0.05, 0.5, 0.01, 0.2;   // unsorted on purpose

    ElasticNet by_name, by_overload;
    by_name.fit_grid(X, y, grid, /*alpha=*/0.7);
    by_overload.fit(X, y, grid, /*alpha=*/0.7);

    EXPECT_TRUE(by_name.get_lambdas().isApprox(by_overload.get_lambdas(), 0.0));
    EXPECT_TRUE(by_name.get_coef().isApprox(by_overload.get_coef(), 0.0));
    EXPECT_TRUE(by_name.get_intercepts().isApprox(by_overload.get_intercepts(), 0.0));
    EXPECT_THROW(by_name.fit_grid(X, y, Eigen::VectorXd(0)), std::invalid_argument);
}


/**
 * @brief Lasso path invariants: all coefficients are zero at lambda_max (by
 *        definition of the grid anchor), the model is non-trivial at the smallest
 *        lambda, and the deviance ratio is bounded and non-decreasing along the path.
 */
TEST(EnetGaussianTest, LassoPathStartsEmptyAndGrows) {
    const Eigen::Index n = 30, p = 8;
    Eigen::MatrixXd X = random_matrix(n, p, 11);
    Eigen::VectorXd y = 2.0 * X.col(0) - X.col(3) + 0.3 * random_vector(n, 12);

    ElasticNet en;
    en.fit(X, y, /*alpha=*/1.0, /*n_lambda=*/50);

    const Eigen::Index K = en.get_lambdas().size();
    ASSERT_GE(K, 2);
    ASSERT_EQ(en.get_coef().cols(), K);

    // At the anchor lambda_max every coefficient is exactly soft-thresholded to 0.
    EXPECT_LT(en.get_coef().col(0).cwiseAbs().maxCoeff(), 1e-10);

    // At the smallest fitted lambda the true signal variables are active.
    EXPECT_GT(std::abs(en.get_coef()(0, K - 1)), 0.1);
    EXPECT_GT(std::abs(en.get_coef()(3, K - 1)), 0.1);

    // Deviance ratio: within [0, 1], non-decreasing as lambda decreases.
    const Eigen::VectorXd& dr = en.get_dev_ratio();
    ASSERT_EQ(dr.size(), K);
    for (Eigen::Index l = 0; l < K; ++l) {
        EXPECT_GE(dr(l), -1e-12);
        EXPECT_LE(dr(l), 1.0 + 1e-12);
        if (l > 0) EXPECT_GE(dr(l), dr(l - 1) - 1e-8);
    }
}


/**
 * @brief The lasso solution must satisfy the KKT optimality conditions in the
 *        standardised space: |x_j^T r / n| == lambda_int for active coordinates
 *        (with matching sign) and <= lambda_int for inactive ones.
 */
TEST(EnetGaussianTest, LassoKKTConditionsHold) {
    const Eigen::Index n = 30, p = 8;
    Eigen::MatrixXd X = random_matrix(n, p, 21);
    Eigen::VectorXd y = 2.0 * X.col(0) - X.col(3) + 0.3 * random_vector(n, 22);

    const GlmnetScaling s = glmnet_preprocess(X, y);

    // A mid-path lambda: 30% of the anchor
    const double lambda_max =
        (s.Xs.transpose() * s.ycs).cwiseAbs().maxCoeff()
        / static_cast<double>(n) * s.y_scale;
    const double lambda = 0.3 * lambda_max;

    Eigen::VectorXd grid(1);
    grid << lambda;
    ElasticNet en;
    en.fit(X, y, grid, /*alpha=*/1.0, /*standardize=*/true, /*intercept=*/true,
           /*use_strong_rule=*/false, /*max_iter=*/100000, /*tol=*/1e-12);
    ASSERT_TRUE(en.get_converged());

    // Map the reported coefficients back to standardised units
    const Eigen::VectorXd b_s =
        (en.get_coef().col(0).array() * s.x_scale.array() / s.y_scale).matrix();
    const Eigen::VectorXd r = s.ycs - s.Xs * b_s;
    const Eigen::VectorXd g = s.Xs.transpose() * r / static_cast<double>(n);
    const double lam_int = lambda / s.y_scale;

    for (Eigen::Index j = 0; j < p; ++j) {
        if (std::abs(b_s(j)) > 1e-12) {
            EXPECT_NEAR(g(j), lam_int * (b_s(j) > 0 ? 1.0 : -1.0), 1e-6)
                << "Active coordinate " << j << " violates stationarity.";
        } else {
            EXPECT_LE(std::abs(g(j)), lam_int + 1e-6)
                << "Inactive coordinate " << j << " violates the KKT bound.";
        }
    }
}


/** @brief Input validation and the degenerate-response guard. */
TEST(EnetGaussianTest, ValidationAndDegenerateThrows) {
    Eigen::MatrixXd X = random_matrix(10, 3, 31);
    Eigen::VectorXd y = random_vector(10, 32);

    ElasticNet en;
    // Dimension mismatch / bad alpha / empty explicit grid
    EXPECT_THROW(en.fit(X, random_vector(9, 33)), std::invalid_argument);
    EXPECT_THROW(en.fit(X, y, /*alpha=*/-0.1), std::invalid_argument);
    EXPECT_THROW(en.fit(X, y, /*alpha=*/1.1), std::invalid_argument);
    Eigen::VectorXd empty_grid(0);
    EXPECT_THROW(en.fit(X, y, empty_grid), std::invalid_argument);

    // Constant y: lambda grid anchor degenerates -> must throw, not emit NaNs.
    Eigen::VectorXd y_const = Eigen::VectorXd::Ones(10);
    EXPECT_THROW(en.fit(X, y_const), std::runtime_error);
}


/**
 * @brief A design without columns is refused at the start of every fit that builds a lambda grid, in place of
 *        the SIGSEGV of the grid anchor on an empty vector. Ridge::solve answers with an empty vector.
 */
TEST(EnetGaussianTest, ADesignWithoutColumnsIsRefused) {
    const Eigen::MatrixXd X(40, 0);
    const Eigen::VectorXd y = random_vector(40, 34);
    const auto refused = [](const auto& fit, const std::string& text) {
        try {
            fit();
            ADD_FAILURE() << "no throw, expected: " << text;
        } catch (const std::invalid_argument& error) {
            EXPECT_EQ(std::string(error.what()), text);
        }
    };
    const std::string en_text = "ElasticNet: the number of columns of X must be >= 1. Got: 0";
    refused([&] { ElasticNet().fit(X, y); }, en_text);
    refused([&] { ElasticNet().fit_grid(X, y, Eigen::VectorXd::Constant(1, 0.5)); }, en_text);
    refused([&] { RidgeCV().fit(X, y, 4); }, "RidgeCV: fit(): the number of columns of X must be >= 1. Got: 0");
    refused([&] { ElasticNetCV().fit(X, y, 0.5, 4); },
            "ElasticNetCV: fit(): the number of columns of X must be >= 1. Got: 0");
}


// ==================================================================================
// RidgeCV: SVD-based ridge cross-validation
// ==================================================================================

/**
 * @brief With a noiseless linear response and n >> p, regularisation only hurts:
 *        the CV-minimal lambda must be the smallest grid point (index 0, grid is
 *        ascending) and its CV-MSE must be orders of magnitude below the largest
 *        lambda's.
 */
TEST(RidgeCvSvdTest, NoiselessSignalSelectsSmallestLambda) {
    const Eigen::Index n = 40, p = 5;
    Eigen::MatrixXd X = random_matrix(n, p, 41);
    Eigen::VectorXd w(p);
    w << 1.0, -2.0, 0.5, 3.0, -1.5;
    Eigen::VectorXd y = X * w;  // exact linear signal, no noise

    RidgeCV cv;
    cv.fit(X, y, /*n_folds=*/5, /*n_lambda=*/50, /*lambda_ratio=*/1e4, /*seed=*/1);

    const Eigen::Index K = cv.get_lambdas().size();
    ASSERT_EQ(K, 50);
    EXPECT_EQ(cv.get_index_min(), 0);
    EXPECT_LT(cv.get_cv_mse()(cv.get_index_min()), 1e-4 * cv.get_cv_mse()(K - 1));

    // lambda.1se is the largest lambda within one SE — never below lambda.min.
    EXPECT_GE(cv.get_cv_1se(), cv.get_cv_min());
    EXPECT_LE(cv.get_cv_mse()(cv.get_index_1se()),
              cv.get_cv_mse()(cv.get_index_min()) + cv.get_cv_sem()(cv.get_index_min()) + 1e-12);
}


/** @brief Grid structure: ascending, spans exactly lambda_ratio, SEM non-negative. */
TEST(RidgeCvSvdTest, GridPropertiesAndAccessors) {
    const Eigen::Index n = 30, p = 4;
    Eigen::MatrixXd X = random_matrix(n, p, 51);
    Eigen::VectorXd y = X * random_vector(p, 52) + 0.2 * random_vector(n, 53);

    const double ratio = 1000.0;
    RidgeCV cv;
    cv.fit(X, y, /*n_folds=*/5, /*n_lambda=*/25, ratio, /*seed=*/0);

    const Eigen::VectorXd& lam = cv.get_lambdas();
    const Eigen::Index K = lam.size();
    ASSERT_EQ(K, 25);
    for (Eigen::Index k = 1; k < K; ++k) {
        EXPECT_GT(lam(k), lam(k - 1)) << "Grid is not strictly ascending.";
    }
    EXPECT_NEAR(lam(K - 1) / lam(0), ratio, ratio * 1e-9);

    ASSERT_EQ(cv.get_cv_mse().size(), K);
    ASSERT_EQ(cv.get_cv_sem().size(), K);
    for (Eigen::Index k = 0; k < K; ++k) {
        EXPECT_GE(cv.get_cv_mse()(k), 0.0);
        EXPECT_GE(cv.get_cv_sem()(k), 0.0);
    }
}


/** @brief Identical seeds must give identical folds and therefore identical results. */
TEST(RidgeCvSvdTest, DeterministicWithSeed) {
    const Eigen::Index n = 30, p = 4;
    Eigen::MatrixXd X = random_matrix(n, p, 61);
    Eigen::VectorXd y = X * random_vector(p, 62) + 0.3 * random_vector(n, 63);

    RidgeCV cv1, cv2;
    cv1.fit(X, y, 5, 30, 1000.0, /*seed=*/7);
    cv2.fit(X, y, 5, 30, 1000.0, /*seed=*/7);

    EXPECT_TRUE(cv1.get_cv_mse().isApprox(cv2.get_cv_mse(), 0.0));
    EXPECT_EQ(cv1.get_index_min(), cv2.get_index_min());
    EXPECT_EQ(cv1.get_index_1se(), cv2.get_index_1se());
}


/** @brief Input validation, unfitted access, and the orthogonal-response guard. */
TEST(RidgeCvSvdTest, ValidationAndDegenerateThrows) {
    Eigen::MatrixXd X = random_matrix(10, 3, 71);
    Eigen::VectorXd y = random_vector(10, 72);

    RidgeCV cv;
    EXPECT_THROW(cv.fit(X, random_vector(9, 73)), std::invalid_argument);
    EXPECT_THROW(cv.fit(X, y, /*n_folds=*/1), std::invalid_argument);
    EXPECT_THROW(cv.fit(X, y, /*n_folds=*/11), std::invalid_argument);
    EXPECT_THROW(cv.fit(X, y, 5, /*n_lambda=*/0), std::invalid_argument);
    EXPECT_THROW(cv.fit(X, y, 5, 10, /*lambda_ratio=*/0.0), std::invalid_argument);

    // A NaN is no ratio: the check refuses it as it refuses 0
    EXPECT_THROW(cv.fit(X, y, 5, 10, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);

    // Accessors before a successful fit
    EXPECT_THROW(cv.get_cv_min(), std::logic_error);
    EXPECT_THROW(cv.get_cv_1se(), std::logic_error);

    // y exactly orthogonal to every centered column -> c_max == 0 -> throw.
    Eigen::MatrixXd X_orth(4, 2);
    X_orth.col(0) << 1.0, 1.0, -1.0, -1.0;
    X_orth.col(1) << 1.0, -1.0, -1.0, 1.0;
    Eigen::VectorXd y_orth(4);
    y_orth << 1.0, -1.0, 1.0, -1.0;
    EXPECT_THROW(cv.fit(X_orth, y_orth, /*n_folds=*/2), std::runtime_error);
}


// ==================================================================================
// ElasticNetCV: glmnet-faithful CV wrapper
// ==================================================================================

/**
 * @brief Noiseless ridge CV: the CV curve must reach a near-zero minimum, the grid
 *        is descending, and the 1-SE selection obeys glmnet semantics
 *        (largest lambda within one SE, hence lambda.1se >= lambda.min).
 */
TEST(EnetCvCcdTest, NoiselessRidgeStructure) {
    const Eigen::Index n = 40, p = 5;
    Eigen::MatrixXd X = random_matrix(n, p, 81);
    Eigen::VectorXd w(p);
    w << 1.0, -2.0, 0.5, 3.0, -1.5;
    Eigen::VectorXd y = X * w;  // exact linear signal

    ElasticNetCV cv;
    cv.fit(X, y, /*alpha=*/0.0, /*n_folds=*/5, /*n_lambda=*/60);

    const Eigen::VectorXd& lam = cv.get_lambdas();
    const Eigen::Index K = lam.size();
    ASSERT_GE(K, 2);
    for (Eigen::Index k = 1; k < K; ++k) {
        EXPECT_LT(lam(k), lam(k - 1)) << "Grid is not strictly descending.";
    }

    // glmnet's ridge convention bounds how low the path descends: the grid anchor
    // uses alpha_eff = 1e-3 (very high lambda_max) and the devmax rule truncates
    // the path once dev.ratio exceeds 0.999 — so the minimum CV-MSE saturates
    // around 1e-3 * Var(y) even for a noiseless response.
    EXPECT_LT(cv.get_cv_mse().minCoeff(), 1e-2 * cv.get_cv_mse().maxCoeff());
    EXPECT_GE(cv.get_cv_1se(), cv.get_cv_min());
    EXPECT_LE(cv.get_cv_mse()(cv.get_index_1se()),
              cv.get_cv_mse()(cv.get_index_min()) + cv.get_cv_sem()(cv.get_index_min()) + 1e-12);
}


/** @brief Identical seeds must give identical folds and therefore identical results. */
TEST(EnetCvCcdTest, DeterministicWithSeed) {
    const Eigen::Index n = 30, p = 4;
    Eigen::MatrixXd X = random_matrix(n, p, 91);
    Eigen::VectorXd y = X * random_vector(p, 92) + 0.3 * random_vector(n, 93);

    ElasticNetCV cv1, cv2;
    cv1.fit(X, y, 0.0, 5, 40, -1.0, /*seed=*/3);
    cv2.fit(X, y, 0.0, 5, 40, -1.0, /*seed=*/3);

    EXPECT_TRUE(cv1.get_cv_mse().isApprox(cv2.get_cv_mse(), 0.0));
    EXPECT_EQ(cv1.get_index_min(), cv2.get_index_min());
    EXPECT_EQ(cv1.get_index_1se(), cv2.get_index_1se());
}


/** @brief Input validation and unfitted access. */
TEST(EnetCvCcdTest, ValidationThrows) {
    Eigen::MatrixXd X = random_matrix(10, 3, 95);
    Eigen::VectorXd y = random_vector(10, 96);

    ElasticNetCV cv;
    EXPECT_THROW(cv.fit(X, random_vector(9, 97)), std::invalid_argument);
    EXPECT_THROW(cv.fit(X, y, 0.0, /*n_folds=*/1), std::invalid_argument);
    EXPECT_THROW(cv.fit(X, y, 0.0, /*n_folds=*/11), std::invalid_argument);
    EXPECT_THROW(cv.fit(X, y, 0.0, 5, /*n_lambda=*/0), std::invalid_argument);
    EXPECT_THROW(cv.fit(X, y, /*alpha=*/std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW(cv.get_cv_min(), std::logic_error);
    EXPECT_THROW(cv.get_cv_1se(), std::logic_error);
}


/** @brief A refit that throws after its checks leaves no fit behind: the getters refuse as before a first
 *  fit, so no index of the earlier fit reads a new, shorter grid. A refit that its checks refuse changes
 *  nothing. ElasticNetCV refuses a training fold below two rows before it fits. */
TEST(ModelSelectionRefit, ARefitThatThrowsLeavesNoEarlierFit) {
    Eigen::MatrixXd X = random_matrix(30, 6, 41);
    Eigen::VectorXd y = X * random_vector(6, 42) + 0.3 * random_vector(30, 43);
    // y orthogonal to every centered column: the grid anchor is degenerate, a throw after the checks
    Eigen::MatrixXd X_orth(4, 2);
    X_orth.col(0) << 1.0, 1.0, -1.0, -1.0;
    X_orth.col(1) << 1.0, -1.0, -1.0, 1.0;
    Eigen::VectorXd y_orth(4);
    y_orth << 1.0, -1.0, 1.0, -1.0;

    RidgeCV ridge;
    ridge.fit(X, y, 5, 50);
    EXPECT_THROW(ridge.fit(X_orth, y_orth, 2, 3), std::runtime_error);
    EXPECT_THROW(ridge.get_cv_min(), std::logic_error);

    ElasticNet path;
    path.fit(X, y, 0.5);
    EXPECT_THROW(path.fit(X_orth, y_orth, 0.5), std::runtime_error);
    EXPECT_THROW(path.get_coef(), std::logic_error);

    ElasticNetCV enet;
    enet.fit(X, y, 0.5, 5, 40);
    const double kept = enet.get_cv_min();
    try {
        enet.fit(X.topRows(3), y.head(3), 0.5, 2);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()), "ElasticNetCV: fit(): the smallest training fold, n - ceil(n / n_folds) "
                                         "rows, must have >= 2 rows. Got: n = 3, n_folds = 2, so 1.");
    }
    EXPECT_EQ(enet.get_cv_min(), kept);   // refused by the checks: the earlier fit stands
    EXPECT_THROW(enet.fit(X_orth, y_orth, 0.5, 2, 3), std::runtime_error);
    EXPECT_THROW(enet.get_cv_min(), std::logic_error);

    Eigen::VectorXi groups(6);
    groups << 0, 0, 1, 1, 2, 2;
    Eigen::VectorXi gap = groups;
    gap(5) = 4;                              // ids {0, 1, 4}: a throw after the common checks
    tikhonov_cv_svd tik;
    tik.fit(X, y, groups, 5, 20, 1e4, 3);
    EXPECT_THROW(tik.fit(X, y, gap, 5, 20, 1e4, 3), std::invalid_argument);
    EXPECT_THROW(tik.get_cv_min(), std::logic_error);

    ienet_cv_ccd ien;
    ien.fit(X, y, groups, 5, 10, 1e3, 30, -1.0, 9);
    EXPECT_THROW(ien.fit(X, y, groups, /*n_folds=*/1), std::invalid_argument);
    EXPECT_THROW(ien.get_cv_min(), std::logic_error);
}

#ifndef EIGEN_USE_BLAS
/** @brief The CV errors of RidgeCV and ElasticNetCV are the same for every thread budget: a fit runs its
 *  products at one Eigen thread. With the budget as the Eigen team they differed in the last bit at these
 *  sizes. Live only where Eigen runs its own products (a build without a BLAS). */
TEST(ModelSelectionThreads, TheCvErrorsAreTheSameForEveryBudget) {
    const int previous = Eigen::nbThreads();
    Eigen::setNbThreads(4);
    const bool live = Eigen::nbThreads() == 4;
    Eigen::setNbThreads(previous);
    if (!live) { GTEST_SKIP() << "Eigen's thread count is not live in this build"; }

    // At this size the CV errors of the budgets 1 and 4 differed in 21 (RidgeCV) and 8 (ElasticNetCV) entries
    const Eigen::MatrixXd X = random_matrix(200, 200, 51);
    const Eigen::VectorXd y = X.col(0) - X.col(5) + random_vector(200, 52);
    RidgeCV ridge1(false, 1), ridge4(false, 4);
    ridge1.fit(X, y, 5, 50);
    ridge4.fit(X, y, 5, 50);
    EXPECT_TRUE((ridge1.get_cv_mse().array() == ridge4.get_cv_mse().array()).all());
    ElasticNetCV enet1(false, 1), enet4(false, 4);
    enet1.fit(X, y, 0.0, 5, 50);
    enet4.fit(X, y, 0.0, 5, 50);
    EXPECT_TRUE((enet1.get_cv_mse().array() == enet4.get_cv_mse().array()).all());
}
#endif  // EIGEN_USE_BLAS

namespace {

/** @brief The call stops with std::logic_error and exactly this text. */
template <class Call>
void expectBeforeFit(Call&& call, const std::string& text) {
    try {
        call();
        ADD_FAILURE() << "no exception, expected: " << text;
    } catch (const std::logic_error& e) {
        EXPECT_EQ(std::string(e.what()), text);
    }
}

} // namespace

/** @brief Every getter of a fitted quantity stops before fit() with a text that names it, in RidgeCV,
 *  ElasticNetCV and ElasticNet, and answers behind a fit. */
TEST(ModelSelectionBeforeFit, EveryGetterNamesItselfBeforeFit) {
    const Eigen::MatrixXd X = random_matrix(30, 4, 201);
    const Eigen::VectorXd y = X.col(0) - X.col(1) + 0.1 * random_vector(30, 202);

    RidgeCV ridge;
    expectBeforeFit([&] { ridge.get_lambdas(); }, "RidgeCV: get_lambdas() called before fit().");
    expectBeforeFit([&] { ridge.get_cv_mse(); }, "RidgeCV: get_cv_mse() called before fit().");
    expectBeforeFit([&] { ridge.get_cv_sem(); }, "RidgeCV: get_cv_sem() called before fit().");
    expectBeforeFit([&] { ridge.get_cv_min(); }, "RidgeCV: get_cv_min() called before fit().");
    expectBeforeFit([&] { ridge.get_cv_1se(); }, "RidgeCV: get_cv_1se() called before fit().");
    expectBeforeFit([&] { ridge.get_index_min(); }, "RidgeCV: get_index_min() called before fit().");
    expectBeforeFit([&] { ridge.get_index_1se(); }, "RidgeCV: get_index_1se() called before fit().");
    expectBeforeFit([&] { ridge.is_interpolating(); }, "RidgeCV: is_interpolating() called before fit().");
    expectBeforeFit([&] { ridge.is_selection_at_grid_edge(); },
                    "RidgeCV: is_selection_at_grid_edge() called before fit().");
    ridge.fit(X, y, 5, 10);
    EXPECT_EQ(ridge.get_lambdas().size(), 10);
    EXPECT_NO_THROW(ridge.get_index_min());
    EXPECT_NO_THROW(ridge.is_selection_at_grid_edge());

    ElasticNetCV cv;
    expectBeforeFit([&] { cv.get_lambdas(); }, "ElasticNetCV: get_lambdas() called before fit().");
    expectBeforeFit([&] { cv.get_cv_mse(); }, "ElasticNetCV: get_cv_mse() called before fit().");
    expectBeforeFit([&] { cv.get_cv_sem(); }, "ElasticNetCV: get_cv_sem() called before fit().");
    expectBeforeFit([&] { cv.get_cv_min(); }, "ElasticNetCV: get_cv_min() called before fit().");
    expectBeforeFit([&] { cv.get_cv_1se(); }, "ElasticNetCV: get_cv_1se() called before fit().");
    expectBeforeFit([&] { cv.get_index_min(); }, "ElasticNetCV: get_index_min() called before fit().");
    expectBeforeFit([&] { cv.get_index_1se(); }, "ElasticNetCV: get_index_1se() called before fit().");
    expectBeforeFit([&] { cv.is_selection_at_grid_edge(); },
                    "ElasticNetCV: is_selection_at_grid_edge() called before fit().");
    expectBeforeFit([&] { cv.is_grid_truncated(); }, "ElasticNetCV: is_grid_truncated() called before fit().");
    cv.fit(X, y, 0.5, 5, 10);
    EXPECT_GT(cv.get_lambdas().size(), 0);
    EXPECT_NO_THROW(cv.is_grid_truncated());

    ElasticNet net;
    expectBeforeFit([&] { net.get_lambdas(); }, "ElasticNet: get_lambdas() called before fit().");
    expectBeforeFit([&] { net.get_coef(); }, "ElasticNet: get_coef() called before fit().");
    expectBeforeFit([&] { net.get_intercepts(); }, "ElasticNet: get_intercepts() called before fit().");
    expectBeforeFit([&] { net.get_dev_ratio(); }, "ElasticNet: get_dev_ratio() called before fit().");
    expectBeforeFit([&] { net.get_converged(); }, "ElasticNet: get_converged() called before fit().");
    expectBeforeFit([&] { net.get_num_nonconverged(); }, "ElasticNet: get_num_nonconverged() called before fit().");
    expectBeforeFit([&] { net.predict(X); }, "ElasticNet: predict() called before fit().");
    net.fit(X, y, 0.5, 10);
    EXPECT_EQ(net.get_coef().rows(), 4);
    EXPECT_NO_THROW(net.get_converged());
}

// ==================================================================================
// tikhonov_cv_svd (generalized-Tikhonov ridge CV, IEN geometry)
// ==================================================================================

/** @brief All-singleton groups (K = I) must reproduce RidgeCV exactly:
 *  identical grid anchor, folds (same seed), and CV curves — for BOTH the
 *  closed-form group basis and the general eigendecomposition path. */
TEST(TikhonovCvSvdTest, SingletonGroupsMatchRidgeCvSvd) {
    const Eigen::Index n = 60, p = 15;
    Eigen::MatrixXd X = random_matrix(n, p, 11);
    Eigen::VectorXd y = X.col(0) - 2.0 * X.col(3) + 0.5 * random_vector(n, 12);

    RidgeCV ref;
    ref.fit(X, y, 5, 50, 1e4, 3);

    // Closed-form group basis (singleton groups).
    Eigen::VectorXi singleton = Eigen::VectorXi::LinSpaced(
        p, 0, static_cast<int>(p) - 1);
    tikhonov_cv_svd grp;
    grp.fit(X, y, singleton, 5, 50, 1e4, 3);

    // General eigendecomposition path (sparse identity K).
    Eigen::SparseMatrix<double> I(p, p);
    I.setIdentity();
    tikhonov_cv_svd gen;
    gen.fit(X, y, I, 5, 50, 1e4, 3);

    ASSERT_EQ(ref.get_lambdas().size(), grp.get_lambdas().size());
    for (Eigen::Index k = 0; k < ref.get_lambdas().size(); ++k) {
        EXPECT_NEAR(grp.get_lambdas()(k), ref.get_lambdas()(k),
                    1e-9 * ref.get_lambdas()(k));
        EXPECT_NEAR(grp.get_cv_mse()(k), ref.get_cv_mse()(k),
                    1e-7 * (1.0 + ref.get_cv_mse()(k)));
        EXPECT_NEAR(gen.get_cv_mse()(k), ref.get_cv_mse()(k),
                    1e-7 * (1.0 + ref.get_cv_mse()(k)));
    }
    EXPECT_EQ(grp.get_index_min(), ref.get_index_min());
    EXPECT_EQ(grp.get_index_1se(), ref.get_index_1se());
    EXPECT_EQ(gen.get_index_min(), ref.get_index_min());
}


/** @brief The closed-form group basis and the general sparse-K
 *  eigendecomposition path must coincide for a NON-trivial K: the group-mean
 *  matrix W = sum_m 1_m 1_m^T / p_m (rank M, null_dim p - M). Also pins the
 *  tall-regime diagnostics: no interpolation, zero null-space floor. */
TEST(TikhonovCvSvdTest, GroupSparseKMatchesGroupMode) {
    const Eigen::Index n = 60, p = 20;
    const int M = 5;                       // 5 groups of 4
    Eigen::MatrixXd X = random_matrix(n, p, 61);
    Eigen::VectorXd y = 2.0 * X.col(2) - X.col(9) + 0.5 * random_vector(n, 62);
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 4);

    Eigen::SparseMatrix<double> W(p, p);
    {
        std::vector<Eigen::Triplet<double>> trip;
        for (Eigen::Index i = 0; i < p; ++i)
            for (Eigen::Index j = 0; j < p; ++j)
                if (groups(i) == groups(j))
                    trip.emplace_back(i, j, 0.25);   // 1 / p_m, p_m = 4
        W.setFromTriplets(trip.begin(), trip.end());
    }

    tikhonov_cv_svd grp, gen;
    grp.fit(X, y, groups, 5, 40, 1e4, 3);
    gen.fit(X, y, W, 5, 40, 1e4, 3);

    ASSERT_EQ(grp.get_lambdas().size(), gen.get_lambdas().size());
    for (Eigen::Index k = 0; k < grp.get_lambdas().size(); ++k) {
        EXPECT_NEAR(gen.get_lambdas()(k), grp.get_lambdas()(k),
                    1e-9 * grp.get_lambdas()(k));
        EXPECT_NEAR(gen.get_cv_mse()(k), grp.get_cv_mse()(k),
                    1e-7 * (1.0 + grp.get_cv_mse()(k)));
    }
    EXPECT_EQ(gen.get_index_min(), grp.get_index_min());
    EXPECT_EQ(gen.get_index_1se(), grp.get_index_1se());

    // Tall regime (n_train = 48 > null_dim = 15): informative curve.
    EXPECT_FALSE(grp.contrast_interpolates());
    EXPECT_EQ(grp.epsilon(), 0.0);
    EXPECT_EQ(grp.null_dim(), p - M);
    EXPECT_EQ(gen.null_dim(), p - M);
}


/** @brief Malformed inputs and pre-fit accessors must throw. */
TEST(TikhonovCvSvdTest, ValidationAndDegenerateThrows) {
    const Eigen::Index n = 30, p = 8;
    Eigen::MatrixXd X = random_matrix(n, p, 71);
    Eigen::VectorXd y = random_vector(n, 72);

    // Pre-fit accessors.
    tikhonov_cv_svd unfitted;
    EXPECT_THROW(unfitted.get_cv_min(), std::logic_error);
    EXPECT_THROW(unfitted.get_cv_1se(), std::logic_error);

    // Non-contiguous group ids.
    Eigen::VectorXi bad_groups = Eigen::VectorXi::Zero(p);
    bad_groups(p - 1) = 2;                 // ids {0, 2}: 1 is missing
    tikhonov_cv_svd cv;
    EXPECT_THROW(cv.fit(X, y, bad_groups, 5, 20, 1e4, 3),
                 std::invalid_argument);

    // Dimension-mismatched K.
    Eigen::SparseMatrix<double> K_bad(p + 1, p + 1);
    K_bad.setIdentity();
    EXPECT_THROW(cv.fit(X, y, K_bad, 5, 20, 1e4, 3), std::invalid_argument);

    // Non-PSD K (negative identity).
    Eigen::SparseMatrix<double> K_neg(p, p);
    K_neg.setIdentity();
    K_neg *= -1.0;
    EXPECT_THROW(cv.fit(X, y, K_neg, 5, 20, 1e4, 3), std::invalid_argument);
}


/** @brief In the wide regime p - M >= n_train the unpenalized contrast block
 *  interpolates the training folds: the class must flag it (and auto-select
 *  a positive null-space floor). */
TEST(TikhonovCvSvdTest, InterpolationFlagInWideRegime) {
    const Eigen::Index n = 30, p = 60;
    Eigen::MatrixXd X = random_matrix(n, p, 21);
    Eigen::VectorXd y = X.col(0) + 0.5 * random_vector(n, 22);

    Eigen::VectorXi groups(p);           // 6 groups of 10 -> null_dim = 54
    for (Eigen::Index j = 0; j < p; ++j)
        groups(j) = static_cast<int>(j / 10);

    tikhonov_cv_svd cv;
    cv.fit(X, y, groups, 5, 30, 1e4, 3);
    EXPECT_TRUE(cv.contrast_interpolates());
    EXPECT_GT(cv.epsilon(), 0.0);
    EXPECT_EQ(cv.null_dim(), p - 6);
}

// ==================================================================================
// ien_gaussian (CCD IEN path engine)
// ==================================================================================

/** @brief Solutions must satisfy the IEN KKT conditions on the standardized
 *  solver scale: |x_j^T r - lambda2 sigma_m / p_m| <= lambda1 on the
 *  non-support, == lambda1 * sign(beta_j) on the support. */
TEST(IenGaussianTest, KktConditionsHoldGroupMode) {
    const Eigen::Index n = 50, p = 20;
    Eigen::MatrixXd X = random_matrix(n, p, 31);
    Eigen::VectorXd y = 3.0 * X.col(0) - 2.0 * X.col(5)
                        + 0.5 * random_vector(n, 32);
    Eigen::VectorXi groups(p);           // 5 groups of 4
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 4);
    const double lambda2 = 0.7;

    Eigen::VectorXd grid(3);
    grid << 2.0, 1.0, 0.5;

    ien_gaussian en;
    en.fit(X, y, lambda2, groups, grid);
    ASSERT_TRUE(en.get_converged());

    // Standardized replica (center + column-L2-normalize X, center y).
    Eigen::MatrixXd Xs = X.rowwise() - X.colwise().mean();
    for (Eigen::Index j = 0; j < p; ++j) Xs.col(j) /= Xs.col(j).norm();
    Eigen::VectorXd yc = y.array() - y.mean();

    for (Eigen::Index l = 0; l < grid.size(); ++l) {
        const double l1 = en.lambda1s()(l);
        const Eigen::VectorXd beta = en.coef_std().col(l);
        const Eigen::VectorXd r = yc - Xs * beta;

        Eigen::VectorXd sigma = Eigen::VectorXd::Zero(5);
        Eigen::VectorXd pm = Eigen::VectorXd::Zero(5);
        for (Eigen::Index j = 0; j < p; ++j) {
            sigma(groups(j)) += beta(j);
            pm(groups(j)) += 1.0;
        }

        const double tol = 1e-4 * std::max(1.0, l1);
        for (Eigen::Index j = 0; j < p; ++j) {
            const double c_j = Xs.col(j).dot(r)
                - lambda2 * sigma(groups(j)) / pm(groups(j));
            if (beta(j) == 0.0) {
                EXPECT_LE(std::abs(c_j), l1 + tol)
                    << "KKT violated on non-support at (l=" << l
                    << ", j=" << j << ")";
            } else {
                EXPECT_NEAR(c_j, l1 * (beta(j) > 0.0 ? 1.0 : -1.0), tol)
                    << "KKT violated on support at (l=" << l
                    << ", j=" << j << ")";
            }
        }
    }
}


/** @brief The O(1) group-sum specialization and the matrix-passing sparse-K
 *  path must produce identical coefficient paths for K = W. */
TEST(IenGaussianTest, GroupMatchesSparseW) {
    const Eigen::Index n = 50, p = 20;
    Eigen::MatrixXd X = random_matrix(n, p, 41);
    Eigen::VectorXd y = 2.0 * X.col(1) - X.col(7) + 0.5 * random_vector(n, 42);
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 4);

    // W = sum_m 1_m 1_m^T / p_m as an explicit sparse matrix.
    Eigen::SparseMatrix<double> W(p, p);
    {
        std::vector<Eigen::Triplet<double>> trip;
        for (Eigen::Index i = 0; i < p; ++i)
            for (Eigen::Index j = 0; j < p; ++j)
                if (groups(i) == groups(j))
                    trip.emplace_back(i, j, 0.25);   // 1 / p_m, p_m = 4
        W.setFromTriplets(trip.begin(), trip.end());
    }

    Eigen::VectorXd grid(4);
    grid << 3.0, 1.5, 0.8, 0.4;

    ien_gaussian grp, spk;
    grp.fit(X, y, 0.9, groups, grid);
    spk.fit(X, y, 0.9, W, grid);

    EXPECT_TRUE(grp.get_coef().isApprox(spk.get_coef(), 1e-8));
    EXPECT_TRUE(grp.get_intercepts().isApprox(spk.get_intercepts(), 1e-8));
}

/** @brief The glmnet-style `dfmax` support cap truncates the path at the
 *  first point whose support exceeds the cap, leaves the fitted prefix
 *  bit-identical to the uncapped fit, and constant-extends the remainder. */
TEST(IenGaussianTest, DfmaxCapTruncatesPathWithoutChangingThePrefix) {
    const Eigen::Index n = 40, p = 120;          // p > n: support saturates
    Eigen::MatrixXd X = random_matrix(n, p, 61);
    Eigen::VectorXd y = 2.0 * X.col(0) - X.col(3) + 0.5 * random_vector(n, 62);
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 4);

    Eigen::MatrixXd Xs = X.rowwise() - X.colwise().mean();
    for (Eigen::Index j = 0; j < p; ++j) Xs.col(j) /= Xs.col(j).norm();
    const Eigen::VectorXd yc = y.array() - y.mean();
    const double c_max = (Xs.transpose() * yc).cwiseAbs().maxCoeff();

    const Eigen::Index K1 = 40;
    Eigen::VectorXd grid(K1);
    for (Eigen::Index i = 0; i < K1; ++i)
        grid(i) = std::exp(std::log(c_max)
                           - std::log(1e2) * static_cast<double>(i)
                                 / static_cast<double>(K1 - 1));

    const Eigen::Index dfmax = 12;
    ien_gaussian full, capped;
    full.fit(X, y, 0.5, groups, grid);
    capped.fit(X, y, 0.5, groups, grid, 100000, 1e-7, 0.0, 1.0, dfmax);

    // The cap bit, and it was the cap (not a deviance rule) that stopped it.
    const Eigen::Index len = capped.n_computed();
    ASSERT_LT(len, K1);
    ASSERT_GT(len, 0);
    EXPECT_TRUE(capped.stopped_on_dfmax());
    EXPECT_EQ(full.n_computed(), K1);

    // Stop point is the FIRST path point exceeding the cap: the one before
    // it is still within budget, the last computed one is over.
    EXPECT_GT((capped.coef_std().col(len - 1).array() != 0.0).count(), dfmax);
    if (len > 1)
        EXPECT_LE((capped.coef_std().col(len - 2).array() != 0.0).count(),
                  dfmax);

    // Fitted prefix identical to the uncapped path (same iterations).
    EXPECT_TRUE(capped.get_coef().leftCols(len).isApprox(
        full.get_coef().leftCols(len), 0.0));

    // Remainder is constant-extended with the last computed solution.
    for (Eigen::Index l = len; l < K1; ++l)
        EXPECT_TRUE(capped.get_coef().col(l).isApprox(
            capped.get_coef().col(len - 1), 0.0));
}

// ==================================================================================
// ienet_cv_ccd (2D CV with lambda1 profiled out)
// ==================================================================================

/** @brief Structural coherence and seed determinism of the profiled CV. */
TEST(IenetCvCcdTest, StructureAndDeterminism) {
    const Eigen::Index n = 60, p = 24;
    Eigen::MatrixXd X = random_matrix(n, p, 51);
    Eigen::VectorXd y = 2.0 * X.col(0) + X.col(1) - X.col(6)
                        + 0.5 * random_vector(n, 52);
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 3);

    ienet_cv_ccd cv;
    cv.fit(X, y, groups, 5, 10, 1e3, 30, -1.0, 9);

    // Grids: lambda2 ascending, lambda1 descending; surface dimensions.
    ASSERT_EQ(cv.get_lambdas().size(), 10);
    ASSERT_EQ(cv.lambda1s().size(), 30);
    for (Eigen::Index k = 1; k < cv.get_lambdas().size(); ++k)
        EXPECT_GT(cv.get_lambdas()(k), cv.get_lambdas()(k - 1));
    for (Eigen::Index k = 1; k < cv.lambda1s().size(); ++k)
        EXPECT_LT(cv.lambda1s()(k), cv.lambda1s()(k - 1));
    EXPECT_EQ(cv.cv_mse_full().rows(), 10);
    EXPECT_EQ(cv.cv_mse_full().cols(), 30);

    // Profiled curve is the row-min of the surface; picks are on-grid.
    for (Eigen::Index k = 0; k < 10; ++k)
        EXPECT_NEAR(cv.get_cv_mse()(k), cv.cv_mse_full().row(k).minCoeff(),
                    1e-12);
    EXPECT_GT(cv.get_cv_min(), 0.0);
    EXPECT_GE(cv.get_cv_1se(), cv.get_cv_min());
    EXPECT_GE(cv.lambda1_at_min(), cv.lambda1s()(cv.lambda1s().size() - 1));
    EXPECT_LE(cv.lambda1_at_min(), cv.lambda1s()(0));

    // Same seed => identical curves.
    ienet_cv_ccd cv2;
    cv2.fit(X, y, groups, 5, 10, 1e3, 30, -1.0, 9);
    EXPECT_TRUE(cv.get_cv_mse().isApprox(cv2.get_cv_mse(), 0.0));
    EXPECT_EQ(cv.get_index_min(), cv2.get_index_min());
    EXPECT_EQ(cv.get_index_1se(), cv2.get_index_1se());
}


/** @brief The boundary-pick guard fields describe the pick the
 *  caller uses: grid position, grid-edge flag, the chosen lambda2's own
 *  profile-at-edge flag, and their OR; the per-lambda2 flags sum to the
 *  edge counter; the message is empty exactly when the pick is healthy. */
TEST(IenetCvCcdTest, DiagnosticsDescribeTheChosenPick) {
    const Eigen::Index n = 60, p = 24;
    Eigen::MatrixXd X = random_matrix(n, p, 51);
    Eigen::VectorXd y = 2.0 * X.col(0) + X.col(1) - X.col(6)
                        + 0.5 * random_vector(n, 52);
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 3);

    ienet_cv_ccd cv;
    cv.fit(X, y, groups, 5, 10, 1e3, 30, -1.0, 9);
    const Eigen::Index K = cv.get_lambdas().size();

    for (const bool one_se : {false, true}) {
        const auto d = cv.diagnostics(one_se);
        const Eigen::Index idx = one_se ? cv.get_index_1se() : cv.get_index_min();
        EXPECT_TRUE(d.ran);
        EXPECT_EQ(d.grid_index, idx);
        EXPECT_EQ(d.grid_size, K);
        EXPECT_EQ(d.at_grid_edge, idx == 0 || idx == K - 1);
        EXPECT_EQ(d.profile_at_edge, cv.profile_at_edge(idx));
        EXPECT_EQ(d.boundary_pick, d.at_grid_edge || d.profile_at_edge);
        EXPECT_EQ(d.num_profile_at_edge, cv.num_profile_at_edge());
        EXPECT_EQ(d.support_cap, cv.support_cap());
        EXPECT_DOUBLE_EQ(d.dfmax_ratio, 0.8);   // the fit() default, as passed
        EXPECT_TRUE(d.profile_at_edge || !d.profile_at_support_cap);
        const std::string msg = boundary_pick_message(d, "Tag", "M", 1.0);
        EXPECT_EQ(msg.empty(), !d.boundary_pick) << msg;
    }

    Eigen::Index count = 0;
    for (Eigen::Index k = 0; k < K; ++k) { count += cv.profile_at_edge(k) ? 1 : 0; }
    EXPECT_EQ(count, cv.num_profile_at_edge());
    EXPECT_EQ(cv.is_selection_at_grid_edge(),
              cv.diagnostics(false).at_grid_edge || cv.diagnostics(true).at_grid_edge);

    ienet_cv_ccd unfitted;
    EXPECT_THROW(unfitted.diagnostics(false), std::logic_error);
}


/** @brief record_grid_pick / boundary_pick_message contract: lower edge,
 *  upper edge, the benign truncated upper edge (EN CCD), interior, the
 *  profile-only mode, and its support-cap case; the message names the mode
 *  and the remedies. */
TEST(Lambda2CvDiagnosticsTest, GridPickRecordAndMessage) {
    Lambda2CVDiagnostics d;
    record_grid_pick(d, 0, 10);
    EXPECT_TRUE(d.at_grid_edge); EXPECT_TRUE(d.boundary_pick);
    EXPECT_NE(boundary_pick_message(d, "S", "CV_1SE_CCD", 2.0).find("first point"),
              std::string::npos);

    record_grid_pick(d, 9, 10);
    EXPECT_TRUE(d.at_grid_edge);
    const std::string upper = boundary_pick_message(d, "S", "CV_1SE_CCD", 2.0);
    EXPECT_NE(upper.find("last point"), std::string::npos);
    EXPECT_NE(upper.find("S: CV_1SE_CCD"), std::string::npos);
    EXPECT_NE(upper.find("returned unchanged"), std::string::npos);
    EXPECT_EQ(upper.find("cv_n_lambda1"), std::string::npos);  // no profile mode
    EXPECT_EQ(upper.find("cv_dfmax_ratio"), std::string::npos);

    record_grid_pick(d, 9, 10, /*upper_edge_benign=*/true);
    EXPECT_FALSE(d.at_grid_edge); EXPECT_FALSE(d.boundary_pick);
    EXPECT_TRUE(boundary_pick_message(d, "S", "M", 2.0).empty());

    record_grid_pick(d, 4, 10);
    EXPECT_FALSE(d.boundary_pick);

    d.profile_at_edge = true;
    record_grid_pick(d, 4, 10);
    EXPECT_FALSE(d.at_grid_edge); EXPECT_TRUE(d.boundary_pick);
    const std::string prof = boundary_pick_message(d, "S", "CV_MIN_IEN_CCD", 2.0);
    EXPECT_NE(prof.find("truncation edge"), std::string::npos);
    EXPECT_NE(prof.find("cv_n_lambda1"), std::string::npos);
    EXPECT_EQ(prof.find("last point"), std::string::npos);
    EXPECT_EQ(prof.find("cv_dfmax_ratio"), std::string::npos);  // edge not the cap

    // The edge is the support cap: the cap and its ratio are named as well.
    d.profile_at_support_cap = true;
    d.support_cap = 43;
    d.dfmax_ratio = 0.8;
    const std::string cap = boundary_pick_message(d, "S", "CV_MIN_IEN_CCD", 2.0);
    EXPECT_NE(cap.find("truncation edge"), std::string::npos);
    EXPECT_NE(cap.find("more than 43 nonzero coefficients"), std::string::npos) << cap;
    EXPECT_NE(cap.find("raise the support cap (cv_dfmax_ratio)"), std::string::npos) << cap;
    EXPECT_NE(cap.find("cv_n_lambda1"), std::string::npos);
}


/** @brief A pure-noise response (flat CV curve) pins the IEN tuner's 1SE
 *  pick to the lambda2 grid ceiling while the truncation-edge counter can
 *  stay at zero — a failure mode the guard must see through at_grid_edge,
 *  not num_profile_at_edge. */
TEST(IenetCvCcdTest, PureNoisePinsThePickToTheGridCeiling) {
    const Eigen::Index n = 60, p = 24;
    Eigen::MatrixXd X = random_matrix(n, p, 61);
    Eigen::VectorXd y = random_vector(n, 62);
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 3);

    ienet_cv_ccd cv;
    cv.fit(X, y, groups, 5, 10, 1e3, 30, -1.0, 9);
    const auto d = cv.diagnostics(/*one_se=*/true);
    EXPECT_EQ(d.grid_index, d.grid_size - 1) << "1SE pick not at the ceiling";
    EXPECT_TRUE(d.at_grid_edge);
    EXPECT_TRUE(d.boundary_pick);
    EXPECT_NE(boundary_pick_message(d, "S", "CV_1SE_IEN_CCD", cv.get_cv_1se()).find("last point"),
              std::string::npos);
}


/** @brief The sparse-K overload with the group-mean matrix W must reproduce
 *  the O(1) group-sum specialization: identical grids, CV surface, profiled
 *  curve, and picks (same folds via the same seed). Also pins the lambda1
 *  profile accessors to the surface argmin. */
TEST(IenetCvCcdTest, SparseKOverloadMatchesGroupMode) {
    const Eigen::Index n = 60, p = 20;
    Eigen::MatrixXd X = random_matrix(n, p, 81);
    Eigen::VectorXd y = 2.0 * X.col(0) - X.col(5) + 0.5 * random_vector(n, 82);
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 4);

    Eigen::SparseMatrix<double> W(p, p);
    {
        std::vector<Eigen::Triplet<double>> trip;
        for (Eigen::Index i = 0; i < p; ++i)
            for (Eigen::Index j = 0; j < p; ++j)
                if (groups(i) == groups(j))
                    trip.emplace_back(i, j, 0.25);   // 1 / p_m, p_m = 4
        W.setFromTriplets(trip.begin(), trip.end());
    }

    ienet_cv_ccd grp, spk;
    grp.fit(X, y, groups, 4, 8, 1e3, 25, -1.0, 9);
    spk.fit(X, y, W, 4, 8, 1e3, 25, -1.0, 9);

    EXPECT_TRUE(grp.get_lambdas().isApprox(spk.get_lambdas(), 1e-12));
    EXPECT_TRUE(grp.lambda1s().isApprox(spk.lambda1s(), 1e-12));
    EXPECT_TRUE(grp.cv_mse_full().isApprox(spk.cv_mse_full(), 1e-6));
    EXPECT_TRUE(grp.get_cv_mse().isApprox(spk.get_cv_mse(), 1e-6));
    EXPECT_EQ(grp.get_index_min(), spk.get_index_min());
    EXPECT_EQ(grp.get_index_1se(), spk.get_index_1se());

    // lambda1 profile: one on-grid lambda1 per lambda2, equal to the row
    // argmin of the CV surface; the at-min / at-1se accessors read it.
    ASSERT_EQ(grp.lambda1_profile().size(), grp.get_lambdas().size());
    for (Eigen::Index k = 0; k < grp.get_lambdas().size(); ++k) {
        Eigen::Index amin = 0;
        grp.cv_mse_full().row(k).minCoeff(&amin);
        EXPECT_DOUBLE_EQ(grp.lambda1_profile()(k), grp.lambda1s()(amin));
    }
    EXPECT_DOUBLE_EQ(grp.lambda1_at_min(),
                     grp.lambda1_profile()(grp.get_index_min()));
    EXPECT_DOUBLE_EQ(grp.lambda1_at_1se(),
                     grp.lambda1_profile()(grp.get_index_1se()));
}


/** @brief The support cap must be a pure speed mechanism: on a p > n design
 *  where it genuinely bites, the capped tuner has to reproduce the uncapped
 *  tuner's picks and profiled curve.  It removes only the deep-lambda1 tail
 *  in which nnz exceeds the fold training size — overfit territory whose
 *  held-out MSE lies above the profiled optimum, so the row minimum cannot
 *  live there.  `num_profile_at_edge() == 0` certifies exactly that for this
 *  design; a nonzero count would mean the cap WAS binding on the answer. */
TEST(IenetCvCcdTest, SupportCapPreservesPicks) {
    const Eigen::Index n = 50, p = 150;
    Eigen::MatrixXd X = random_matrix(n, p, 71);
    Eigen::VectorXd y = 2.5 * X.col(0) + 1.5 * X.col(1) - X.col(9)
                        + 0.5 * random_vector(n, 72);
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 5);

    ienet_cv_ccd capped, uncapped;
    capped.fit(X, y, groups, 4, 6, 1e3, 25, -1.0, 7, 100000, 1e-7, 0.8);
    uncapped.fit(X, y, groups, 4, 6, 1e3, 25, -1.0, 7, 100000, 1e-7, -1.0);

    // The cap must actually have bitten, or the test proves nothing.
    ASSERT_LT(capped.path_lengths().minCoeff(), 25);
    EXPECT_EQ(capped.path_lengths().size(), capped.get_lambdas().size());

    // ... and it must not have been binding on any profiled optimum.
    EXPECT_EQ(capped.num_profile_at_edge(), 0);

    // Same answer: identical picks and identical profiled curve.
    EXPECT_EQ(capped.get_index_min(), uncapped.get_index_min());
    EXPECT_EQ(capped.get_index_1se(), uncapped.get_index_1se());
    EXPECT_DOUBLE_EQ(capped.get_cv_min(), uncapped.get_cv_min());
    EXPECT_DOUBLE_EQ(capped.get_cv_1se(), uncapped.get_cv_1se());
    EXPECT_TRUE(capped.get_cv_mse().isApprox(uncapped.get_cv_mse(), 1e-12));
    EXPECT_TRUE(capped.lambda1_profile().isApprox(
        uncapped.lambda1_profile(), 1e-12));
}


/** @brief A cap far below the support the signal needs is binding: every
 *  reference path stops on it while the CV-MSE still falls, so the chosen
 *  pick's profiled optimum sits on the support-cap edge. The diagnostics
 *  record the ratio as passed and flag the cap edge, and the warning names
 *  cv_dfmax_ratio; with the cap disabled neither appears. */
TEST(IenetCvCcdTest, BindingSupportCapIsReportedAndNamed) {
    const Eigen::Index n = 60, p = 24;
    Eigen::MatrixXd X = random_matrix(n, p, 141);
    Eigen::VectorXd y = 0.5 * random_vector(n, 142);
    for (Eigen::Index j = 0; j < 12; ++j) { y += X.col(j); }
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 3);

    // 5 folds -> n_train_min = 48; ratio 0.05 -> cap = floor(2.4) = 2.
    ienet_cv_ccd capped;
    capped.fit(X, y, groups, 5, 6, 1e3, 20, -1.0, 9, 100000, 1e-4, 0.05);
    ASSERT_EQ(capped.support_cap(), 2);
    EXPECT_GT(capped.num_profile_at_edge(), 0);
    for (const bool one_se : {false, true}) {
        const auto d = capped.diagnostics(one_se);
        EXPECT_DOUBLE_EQ(d.dfmax_ratio, 0.05);
        EXPECT_EQ(d.support_cap, 2);
        EXPECT_TRUE(d.profile_at_edge);
        EXPECT_TRUE(d.profile_at_support_cap);
        EXPECT_TRUE(d.boundary_pick);
        const std::string msg = boundary_pick_message(d, "S", "CV_MIN_IEN_CCD", 1.0);
        EXPECT_NE(msg.find("raise the support cap (cv_dfmax_ratio)"), std::string::npos) << msg;
        EXPECT_NE(msg.find("more than 2 nonzero coefficients"), std::string::npos) << msg;
    }

    // Cap disabled: recorded as passed, no support-cap edge, no cap remedy.
    ienet_cv_ccd uncapped;
    uncapped.fit(X, y, groups, 5, 6, 1e3, 20, -1.0, 9, 100000, 1e-4, -1.0);
    for (const bool one_se : {false, true}) {
        const auto d = uncapped.diagnostics(one_se);
        EXPECT_DOUBLE_EQ(d.dfmax_ratio, -1.0);
        EXPECT_LT(d.support_cap, 0);
        EXPECT_FALSE(d.profile_at_support_cap);
        EXPECT_EQ(boundary_pick_message(d, "S", "CV_MIN_IEN_CCD", 1.0).find("cv_dfmax_ratio"),
                  std::string::npos);
    }
}


/** @brief RidgeCV, ElasticNet and ElasticNetCV have one constructor whose arguments all have defaults,
 *  and fit() returns the object, so a call chains as with the scalers. */
TEST(ModelSelectionSurfaceTest, OneConstructorAndFitReturnsTheObject) {
    const Eigen::MatrixXd X = random_matrix(40, 6, 211);
    const Eigen::VectorXd y = X.col(0) * 2.0 - X.col(3) + 0.1 * random_matrix(40, 1, 212).col(0);

    RidgeCV ridge_default;
    EXPECT_FALSE(ridge_default.is_low_memory());
    const RidgeCV ridge_threads(/*low_memory=*/false, /*n_threads=*/2);
    EXPECT_EQ(ridge_threads.get_num_threads(), 2);
    EXPECT_TRUE(RidgeCV(true).is_low_memory());
    EXPECT_EQ(&ridge_default.fit(X, y, 4), &ridge_default);
    EXPECT_EQ(RidgeCV().fit(X, y, 4).get_cv_min(), ridge_default.get_cv_min());

    ElasticNet path_default;
    EXPECT_FALSE(path_default.is_low_memory());
    EXPECT_EQ(ElasticNet(false, 2).get_num_threads(), 2);
    EXPECT_TRUE(ElasticNet(true).is_low_memory());
    EXPECT_EQ(&path_default.fit(X, y), &path_default);
    const Eigen::VectorXd grid = path_default.get_lambdas();
    ElasticNet path_grid;
    EXPECT_EQ(&path_grid.fit(X, y, grid), &path_grid);
    ElasticNet path_grid_named;
    EXPECT_EQ(&path_grid_named.fit_grid(X, y, grid), &path_grid_named);
    EXPECT_EQ(path_grid.get_lambdas(), path_grid_named.get_lambdas());

    ElasticNetCV cv_default;
    EXPECT_FALSE(cv_default.is_low_memory());
    EXPECT_EQ(ElasticNetCV(false, 2).get_num_threads(), 2);
    EXPECT_TRUE(ElasticNetCV(true).is_low_memory());
    EXPECT_EQ(&cv_default.fit(X, y, 0.5, 4), &cv_default);
    EXPECT_EQ(ElasticNetCV().fit(X, y, 0.5, 4).get_cv_min(), cv_default.get_cv_min());
}


/** @brief RidgeCV's dimensional checker: `is_interpolating()` is decided by
 *  p vs the SMALLEST training fold, and the grid-edge checker fires only when
 *  a pick really sits on a grid boundary. Ridge is used at alpha = 0 only, so
 *  it has no support to saturate and needs no cap — these two accessors are
 *  the whole dimensional surface. */
TEST(RidgeCvSvdTest, DimensionalAndGridCheckers) {
    // n = 60, 4 folds -> n_test_max = 15, n_train_min = 45.
    Eigen::VectorXd y_lo, y_hi;
    {   // p = 20 < 45: does not interpolate.
        Eigen::MatrixXd X = random_matrix(60, 20, 121);
        Eigen::VectorXd y = 2.0 * X.col(0) - X.col(4)
                            + 0.5 * random_vector(60, 122);
        RidgeCV cv;
        cv.fit(X, y, 4, 200, 1e3);
        EXPECT_FALSE(cv.is_interpolating());
        EXPECT_FALSE(cv.is_selection_at_grid_edge());
    }
    {   // p = 80 >= 45: the lambda -> 0 end interpolates the training folds.
        Eigen::MatrixXd X = random_matrix(60, 80, 123);
        Eigen::VectorXd y = 2.0 * X.col(0) - X.col(4)
                            + 0.5 * random_vector(60, 124);
        RidgeCV cv;
        cv.fit(X, y, 4, 200, 1e3);
        EXPECT_TRUE(cv.is_interpolating());
    }
    {   // A one-point grid is by construction both ends at once.
        Eigen::MatrixXd X = random_matrix(60, 20, 121);
        Eigen::VectorXd y = 2.0 * X.col(0) + 0.5 * random_vector(60, 122);
        RidgeCV cv;
        cv.fit(X, y, 4, 1, 1e3);
        EXPECT_TRUE(cv.is_selection_at_grid_edge());
    }
}


/** @brief ElasticNetCV keeps glmnet's (n < p ? 1e-2 : 1e-4) rule ON PURPOSE —
 *  the opposite of ienet_cv_ccd. Its lambda is the selection target of a 1-D
 *  CV, not a nuisance profiled out, so the deep end is a region the answer
 *  may legitimately occupy, and the flat 1e-2 that ienet_cv_ccd uses would be
 *  wrong here. Pinned so the two classes do not get "harmonized".
 *
 *  This test ALSO pins a KNOWN DEFICIENCY that `is_selection_at_grid_edge()`
 *  was added to surface. At alpha = 0 the grid anchor is
 *  lambda_max = max|X^T y| / (n * alpha_eff) with alpha_eff = 1e-3, i.e.
 *  inflated ~1000x above the natural ridge scale, so glmnet's 1e-4 span
 *  reaches only ~0.1x that scale. On this problem that is not deep enough:
 *  the grid is NOT truncated by the deviance rules, yet cv_min pins to the
 *  very last grid point. Widening the range moves the pick interior and
 *  changes the answer materially (lambda_1se 0.3024 -> 0.1576, a factor
 *  1.9). CV_1SE_CCD is the DEFAULT EN lambda2 tuner and its output is
 *  multiplied by p/2, so this propagates. The grid has NOT been changed —
 *  that is a pipeline-wide decision. If it ever is, this test should start
 *  failing at the "still pinned" assertion, which is the point. */
TEST(EnetCvCcdTest, KeepsGlmnetLambdaRuleAndDetectsGridFloorPin) {
    Eigen::MatrixXd X = random_matrix(60, 20, 131);          // n > p
    Eigen::VectorXd y = 2.0 * X.col(0) - X.col(6)
                        + 0.5 * random_vector(60, 132);

    ElasticNetCV cv;
    cv.fit(X, y, 0.0, 4, 100);
    const Eigen::Index K = cv.get_lambdas().size();
    ASSERT_GT(K, 1);

    // The glmnet rule is intact: n > p gives the DEEP 1e-4 span, untruncated.
    ASSERT_FALSE(cv.is_grid_truncated());
    EXPECT_NEAR(cv.get_lambdas()(K - 1) / cv.get_lambdas()(0), 1e-4, 1e-10);

    // ... and on this problem it is still not deep enough: the checker fires,
    // with the pick on the deep end rather than at the range ceiling.
    EXPECT_TRUE(cv.is_selection_at_grid_edge());
    EXPECT_EQ(cv.get_index_min(), K - 1);
    EXPECT_NE(cv.get_index_min(), 0);

    // Widening the range moves the pick interior and materially changes it —
    // i.e. the flag above is a true positive, not a formality. The size of
    // the move depends on the drawn data, and std::normal_distribution is
    // implementation-defined: the same mt19937 seed gives different deviates
    // under libc++ (macOS: ratio 1.9) and libstdc++ (Linux: 1.32). The
    // margin below holds on both.
    ElasticNetCV wide;
    wide.fit(X, y, 0.0, 4, 100, 1e-6);
    EXPECT_FALSE(wide.is_selection_at_grid_edge());
    EXPECT_LT(wide.get_cv_min(), cv.get_cv_min());
    EXPECT_LT(wide.get_cv_1se(), cv.get_cv_1se());
    EXPECT_GT(cv.get_cv_1se() / wide.get_cv_1se(), 1.2);
}


/** @brief The dimensional switcher must classify both regimes correctly and
 *  report the cap it actually applied.
 *
 *  LOW-dimensional means the support cap CANNOT bind because p <= dfmax; the
 *  path then has no adaptive truncation from it and every path length is
 *  governed by the deviance rules alone. HIGH-dimensional is the regime the
 *  cap was built for. This mirrors tikhonov_cv_svd::contrast_interpolates(),
 *  which flags the opposite boundary. */
TEST(IenetCvCcdTest, DimensionalRegimeSwitch) {
    Eigen::VectorXi groups_lo(20), groups_hi(150);
    for (Eigen::Index j = 0; j < 20; ++j)
        groups_lo(j) = static_cast<int>(j / 4);
    for (Eigen::Index j = 0; j < 150; ++j)
        groups_hi(j) = static_cast<int>(j / 5);

    // n = 60, p = 20, 4 folds -> n_train_min = 45, dfmax = 0.8*45 = 36 >= p.
    {
        Eigen::MatrixXd X = random_matrix(60, 20, 101);
        Eigen::VectorXd y = 2.0 * X.col(0) - X.col(7)
                            + 0.5 * random_vector(60, 102);
        ienet_cv_ccd cv;
        cv.fit(X, y, groups_lo, 4, 6, 1e3, 20, -1.0, 5);
        EXPECT_TRUE(cv.is_low_dimensional());
        EXPECT_EQ(cv.support_cap(), 36);
        // Inert by construction: no path may end on the cap.
        for (Eigen::Index k = 0; k < cv.path_lengths().size(); ++k)
            EXPECT_LE(cv.path_lengths()(k), cv.lambda1s().size());
    }

    // n = 50, p = 150, 4 folds -> n_test_max = 13, n_train_min = 37,
    // dfmax = floor(0.8 * 37) = 29 < p.
    {
        Eigen::MatrixXd X = random_matrix(50, 150, 103);
        Eigen::VectorXd y = 2.5 * X.col(0) + X.col(3)
                            + 0.5 * random_vector(50, 104);
        ienet_cv_ccd cv;
        cv.fit(X, y, groups_hi, 4, 6, 1e3, 20, -1.0, 5);
        EXPECT_FALSE(cv.is_low_dimensional());
        EXPECT_EQ(cv.support_cap(), 29);
    }

    // Disabling the cap classifies as low-dimensional whatever p/n is: there
    // is then no cap that could ever bind.
    {
        Eigen::MatrixXd X = random_matrix(50, 150, 103);
        Eigen::VectorXd y = 2.5 * X.col(0) + X.col(3)
                            + 0.5 * random_vector(50, 104);
        ienet_cv_ccd cv;
        cv.fit(X, y, groups_hi, 4, 6, 1e3, 20, -1.0, 5, 100000, 1e-7, -1.0);
        EXPECT_TRUE(cv.is_low_dimensional());
        EXPECT_LT(cv.support_cap(), 0);
    }
}


/** @brief The auto lambda1 range is 1e-2 in BOTH regimes — deliberately not
 *  glmnet's (n < p ? 1e-2 : 1e-4). Pinning it here so the departure is not
 *  silently "corrected" back to the glmnet rule later: with lambda1 profiled
 *  out, the deep tail costs grid resolution in a region the CV profile never
 *  selects (measured on the scenario-A shape: the deep range made the answer
 *  WORSE at fixed grid size, not just slower). */
TEST(IenetCvCcdTest, AutoLambda1RangeIsRegimeIndependent) {
    Eigen::MatrixXd X = random_matrix(60, 20, 111);   // n > p: glmnet -> 1e-4
    Eigen::VectorXd y = 2.0 * X.col(0) - X.col(5)
                        + 0.5 * random_vector(60, 112);
    Eigen::VectorXi groups(20);
    for (Eigen::Index j = 0; j < 20; ++j) groups(j) = static_cast<int>(j / 4);

    ienet_cv_ccd cv_auto, cv_explicit;
    cv_auto.fit(X, y, groups, 4, 6, 1e3, 20, -1.0, 5);
    cv_explicit.fit(X, y, groups, 4, 6, 1e3, 20, 1e-2, 5);

    ASSERT_TRUE(cv_auto.is_low_dimensional());
    EXPECT_TRUE(cv_auto.lambda1s().isApprox(cv_explicit.lambda1s(), 1e-12));
    const Eigen::Index last = cv_auto.lambda1s().size() - 1;
    EXPECT_NEAR(cv_auto.lambda1s()(last) / cv_auto.lambda1s()(0), 1e-2, 1e-12);
}


/** @brief Malformed inputs and pre-fit accessors must throw; the pathwise
 *  engine rejects non-positive lambda1 grid entries (lambda1 = 0 is the
 *  tikhonov_cv_svd backbone, not an IEN path point). */
TEST(IenetCvCcdTest, ValidationThrows) {
    const Eigen::Index n = 30, p = 8;
    Eigen::MatrixXd X = random_matrix(n, p, 91);
    Eigen::VectorXd y = random_vector(n, 92);
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups(j) = static_cast<int>(j / 2);

    // Pre-fit accessors.
    ienet_cv_ccd unfitted;
    EXPECT_THROW(unfitted.get_cv_min(), std::logic_error);
    EXPECT_THROW(unfitted.get_cv_1se(), std::logic_error);

    // Non-contiguous group ids.
    Eigen::VectorXi bad_groups = Eigen::VectorXi::Zero(p);
    bad_groups(p - 1) = 2;                 // ids {0, 2}: 1 is missing
    ienet_cv_ccd cv;
    EXPECT_THROW(cv.fit(X, y, bad_groups, 4, 5, 1e3, 10, -1.0, 9),
                 std::invalid_argument);

    // Degenerate fold counts.
    EXPECT_THROW(cv.fit(X, y, groups, 1, 5, 1e3, 10, -1.0, 9),
                 std::invalid_argument);

    // Path engine: a grid containing lambda1 <= 0 is rejected.
    ien_gaussian en;
    Eigen::VectorXd bad_grid(2);
    bad_grid << 1.0, 0.0;
    EXPECT_THROW(en.fit(X, y, 0.5, groups, bad_grid), std::invalid_argument);
}

// ==================================================================================
} /* End of namespace trex::test::ml_methods::model_selection */
// ==================================================================================
