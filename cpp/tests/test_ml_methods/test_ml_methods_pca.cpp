// ========================================================================================
/**
 * @file test_ml_methods_pca.cpp
 * @brief Unit tests for the PCA class.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>

// std includes
#include <stdexcept>
#include <string>

// project ml_methods includes
#include <ml_methods/pca/pca.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::ml_methods::pca {

using namespace trex::ml_methods::pca;

// ========================================================================================
// Output dimensions
// ========================================================================================

/** @brief Test fit() returns results with correct shapes. */
/** @brief fit(X, M) with M below 1 stops before X is touched and before an earlier fit is dropped. */
TEST(PCATest, MBelowOneLeavesTheMatrixAndAnEarlierFit) {
    Eigen::MatrixXd first = Eigen::MatrixXd::Random(20, 5);
    first.array() += 3.0;
    Eigen::MatrixXd second = Eigen::MatrixXd::Random(20, 5);
    second.array() += 3.0;
    const Eigen::MatrixXd second_before = second;

    PCA fresh;
    for (const Eigen::Index M : {Eigen::Index{0}, Eigen::Index{-1}}) {
        try {
            fresh.fit(second, M);
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument& e) {
            EXPECT_EQ(std::string(e.what()), "PCA: M must be at least 1. Got: " + std::to_string(M));
        }
        EXPECT_TRUE(second == second_before) << "X changed for M = " << M;
    }

    PCA pca;
    pca.fit(first, 2);
    const Eigen::MatrixXd loadings = pca.get_loadings();
    const Eigen::MatrixXd first_in_place = first;
    EXPECT_THROW(pca.fit(second, 0), std::invalid_argument);
    EXPECT_TRUE(second == second_before);
    EXPECT_TRUE(first == first_in_place) << "the matrix of the earlier fit was given back";
    EXPECT_TRUE(pca.get_loadings() == loadings);
}

TEST(PCATest, Dimensions_ResultShapes) {
    const Eigen::Index n = 50, p = 20, M = 5;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);

    PCA pca;
    PCAResult res = pca.fit(X, M);

    EXPECT_EQ(res.Z.rows(), n);
    EXPECT_EQ(res.Z.cols(), M);
    EXPECT_EQ(res.V.rows(), p);
    EXPECT_EQ(res.V.cols(), M);
    EXPECT_EQ(res.explained_variance.size(), M);
}


/** @brief Test get_loadings() and get_means() are accessible after fit(). */
TEST(PCATest, Dimensions_GetterShapesAfterFit) {
    const Eigen::Index n = 40, p = 15, M = 4;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);

    PCA pca;
    pca.fit(X, M);

    EXPECT_EQ(pca.get_loadings().rows(), p);
    EXPECT_EQ(pca.get_loadings().cols(), M);
    EXPECT_EQ(pca.get_means().size(), p);
    EXPECT_EQ(pca.get_norms().size(), p);
    EXPECT_EQ(pca.get_explained_variance().size(), M);
}


// ========================================================================================
// Centering
// ========================================================================================

/**
 * @brief Test when center=true, fit() subtracts column means from X in-place.
 *        The stored means equal the original column means of X.
 */
TEST(PCATest, Centering_MeansStoredCorrectly) {
    const Eigen::Index n = 30, p = 10, M = 3;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::RowVectorXd expected_mean = X.colwise().mean();

    PCA pca(/*center=*/true, /*normalize=*/false);
    pca.fit(X, M);

    EXPECT_TRUE(pca.get_means().isApprox(expected_mean, 1e-12));
}


/** @brief Test when center=false, get_means() returns a zero vector. */
TEST(PCATest, Centering_NoCenterMeansIsZero) {
    const Eigen::Index n = 30, p = 10, M = 3;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    X.rowwise() -= X.colwise().mean();  // Pre-center manually

    PCA pca(/*center=*/false, /*normalize=*/false);
    pca.fit(X, M);

    EXPECT_TRUE(
        pca.get_means().isApprox(Eigen::RowVectorXd::Zero(p), 1e-12)
    );
}


// ========================================================================================
// Normalisation
// ========================================================================================

/** @brief Test when normalize=true, get_norms() stores the correct column L2 norms. */
TEST(PCATest, Normalisation_NormsStoredCorrectly) {
    const Eigen::Index n = 30, p = 10, M = 3;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    // Snapshot of column norms of the already-centered X
    Eigen::MatrixXd Xc = X.rowwise() - X.colwise().mean();
    Eigen::RowVectorXd expected_norms = Xc.colwise().norm();

    PCA pca(/*center=*/true, /*normalize=*/true);
    pca.fit(X, M);

    EXPECT_TRUE(pca.get_norms().isApprox(expected_norms, 1e-10));
}


/** @brief Test when normalize=false, get_norms() returns a ones vector. */
TEST(PCATest, Normalisation_NoNormalizeNormsAreOnes) {
    const Eigen::Index n = 30, p = 10, M = 3;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);

    PCA pca(/*center=*/true, /*normalize=*/false);
    pca.fit(X, M);

    EXPECT_TRUE(
        pca.get_norms().isApprox(Eigen::RowVectorXd::Ones(p), 1e-12)
    );
}


// ========================================================================================
// Restoration
// ========================================================================================

/** @brief Test restore() undoes centering correctly. */
TEST(PCATest, Restoration_CenteringUndone) {
    const Eigen::Index n = 30, p = 10, M = 3;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd X_original = X;

    PCA pca(/*center=*/true, /*normalize=*/false);
    pca.fit(X, M);
    pca.restore();

    EXPECT_TRUE(X.isApprox(X_original, 1e-12))
        << "X was not restored after centering.";
}


/** @brief Test restore() undoes both centering and normalisation correctly. */
TEST(PCATest, Restoration_CenterAndNormaliseUndone) {
    const Eigen::Index n = 30, p = 10, M = 3;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd X_original = X;

    PCA pca(/*center=*/true, /*normalize=*/true);
    pca.fit(X, M);
    pca.restore();

    EXPECT_TRUE(X.isApprox(X_original, 1e-10))
        << "X was not restored after centering + normalisation.";
}


/** @brief Test restore() is a no-op when both flags are false. */
TEST(PCATest, Restoration_BothFalseDoesNotModifyX) {
    const Eigen::Index n = 30, p = 10, M = 3;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    X.rowwise() -= X.colwise().mean();  // pre-center
    Eigen::MatrixXd X_snapshot = X;

    PCA pca(/*center=*/false, /*normalize=*/false);
    pca.fit(X, M);

    EXPECT_TRUE(X.isApprox(X_snapshot, 1e-12))
        << "X was modified despite center=false, normalize=false.";

    pca.restore();  // no-op
    EXPECT_TRUE(X.isApprox(X_snapshot, 1e-12));
}


/** @brief Test restore() is idempotent: second call is a safe no-op (state flags). */
TEST(PCATest, Restoration_Idempotent) {
    const Eigen::Index n = 30, p = 10, M = 3;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd X_original = X;

    PCA pca;
    pca.fit(X, M);

    pca.restore();
    EXPECT_TRUE(X.isApprox(X_original, 1e-10));

    // Second call: is_centered_ / is_normalized_ are now false — no-op.
    EXPECT_NO_THROW(pca.restore());
    EXPECT_TRUE(X.isApprox(X_original, 1e-10))
        << "X was modified by a second restore() call (should be a no-op).";
}


// ========================================================================================
// Loadings orthogonality
// ========================================================================================

/** @brief Test Loadings are orthonormal: V^T V ≈ I_M. */
TEST(PCATest, Loadings_Orthonormal) {
    const Eigen::Index n = 50, p = 20, M = 5;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);

    PCA pca;
    PCAResult res = pca.fit(X, M);

    Eigen::MatrixXd VtV = res.V.transpose() * res.V;
    EXPECT_TRUE(
        VtV.isApprox(Eigen::MatrixXd::Identity(M, M), 1e-10)
    ) << "Loading matrix V is not orthonormal.";
}


// ========================================================================================
// Explained variance
// ========================================================================================

/** @brief Test explained variances are non-negative and non-increasing. */
TEST(PCATest, ExplainedVariance_NonNegativeAndNonIncreasing) {
    const Eigen::Index n = 50, p = 20, M = 6;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);

    PCA pca;
    PCAResult res = pca.fit(X, M);

    for (Eigen::Index k = 0; k < M; ++k) {
        EXPECT_GE(res.explained_variance(k), 0.0);
    }
    for (Eigen::Index k = 1; k < M; ++k) {
        EXPECT_GE(res.explained_variance(k - 1),
                  res.explained_variance(k) - 1e-12);
    }
}


/**
 * @brief Test the sum of all explained variances equals the total variance of X
 *        (center only, no normalisation, full decomposition).
 */
TEST(PCATest, ExplainedVariance_SumEqualsTotalVariance) {
    const Eigen::Index n = 30, p = 10;
    Eigen::Index M = std::min(n, p);  // full decomposition
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::RowVectorXd mu = X.colwise().mean();
    Eigen::MatrixXd Xc = X.rowwise() - mu;
    double total_var = Xc.colwise().squaredNorm().sum() / static_cast<double>(n - 1);

    PCA pca(/*center=*/true, /*normalize=*/false);
    PCAResult res = pca.fit(X, M);

    double sum_ev = res.explained_variance.sum();
    EXPECT_NEAR(sum_ev, total_var, 1e-9);
}


/**
 * @brief Numerical cross-check against a direct eigendecomposition of the sample
 *        covariance matrix (center only): explained variances must equal the top-M
 *        eigenvalues and the loadings must span the same subspace.
 */
TEST(PCATest, ExplainedVariance_MatchesCovarianceEigendecomposition) {
    const Eigen::Index n = 40, p = 10, M = 4;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd Xc = X.rowwise() - X.colwise().mean();

    // Reference: eigendecomposition of the sample covariance
    Eigen::MatrixXd cov = Xc.transpose() * Xc / static_cast<double>(n - 1);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(cov);
    Eigen::VectorXd evals_desc = es.eigenvalues().reverse();
    Eigen::MatrixXd evecs_desc = es.eigenvectors().rowwise().reverse();

    PCA pca(/*center=*/true, /*normalize=*/false);
    PCAResult res = pca.fit(X, M);

    EXPECT_TRUE(res.explained_variance.isApprox(evals_desc.head(M), 1e-8))
        << "Explained variances deviate from the covariance eigenvalues.";

    // Compare subspace projectors (sign/rotation independent)
    Eigen::MatrixXd P_pca = res.V * res.V.transpose();
    Eigen::MatrixXd P_ref = evecs_desc.leftCols(M) * evecs_desc.leftCols(M).transpose();
    EXPECT_TRUE(P_pca.isApprox(P_ref, 1e-6))
        << "Loadings do not span the top-M covariance eigenspace.";

    // Scores must equal the projection of the preprocessed data: Z = Xc * V
    EXPECT_TRUE(res.Z.isApprox(Xc * res.V, 1e-8));
}


/**
 * @brief Regression test: a non-contiguous column-block view (outer stride larger
 *        than the row count) must produce identical results to a contiguous copy.
 *        fit() previously rebuilt X with a stride-less Map and misread such views.
 */
TEST(PCATest, NonContiguousBlockInput_MatchesContiguous) {
    Eigen::MatrixXd big = Eigen::MatrixXd::Random(40, 10);
    Eigen::MatrixXd big_backup = big;

    // Reference: contiguous copy of the top 20 rows
    Eigen::MatrixXd sub = big.topRows(20);
    PCA ref_pca(/*center=*/true, /*normalize=*/true);
    PCAResult ref = ref_pca.fit(sub, 3);

    // Same data as a non-contiguous view into `big` (outer stride 40, rows 20)
    PCA blk_pca(/*center=*/true, /*normalize=*/true);
    PCAResult res = blk_pca.fit(big.topRows(20), 3);

    EXPECT_TRUE(res.explained_variance.isApprox(ref.explained_variance, 1e-12));
    EXPECT_TRUE(res.V.isApprox(ref.V, 1e-12));
    EXPECT_TRUE(res.Z.isApprox(ref.Z, 1e-12));

    // Restore through the same view; the bottom 20 rows must be untouched.
    blk_pca.restore();
    EXPECT_TRUE(big.isApprox(big_backup, 1e-12))
        << "Restoring through the view corrupted the parent matrix.";
}


// ========================================================================================
// transform()
// ========================================================================================

/**
 * @brief Test scores from fit() equal transform() applied to the original X.
 *
 * @details transform() applies the same centering and normalisation internally,
 *          so it must receive the original (un-preprocessed) X.
 *          X is copied before fit() modifies it.
 */
TEST(PCATest, Transform_ConsistentWithFitScores) {
    const Eigen::Index n = 40, p = 15, M = 4;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd X_original = X;  // copy before fit() preprocesses X in place

    PCA pca;
    PCAResult res = pca.fit(X, M);

    // transform() expects the original (un-preprocessed) X.
    Eigen::MatrixXd Z_via_transform = pca.transform(X_original);
    EXPECT_TRUE(Z_via_transform.isApprox(res.Z, 1e-10))
        << "transform() does not reproduce fit() scores on original X.";
}


/** @brief Test transform() on held-out data has the expected shape. */
TEST(PCATest, Transform_HeldOutDataShape) {
    const Eigen::Index n = 40, p = 15, M = 4;
    Eigen::MatrixXd X_train = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd X_test  = Eigen::MatrixXd::Random(20, p);

    PCA pca;
    pca.fit(X_train, M);

    Eigen::MatrixXd Z_test = pca.transform(X_test);
    EXPECT_EQ(Z_test.rows(), 20);
    EXPECT_EQ(Z_test.cols(), M);
}


// ========================================================================================
// Exception handling
// ========================================================================================

/** @brief M > min(n, p) throws std::invalid_argument in fit(), and X is not written. */
TEST(PCATest, Exceptions_InvalidM) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(20, 10);
    const Eigen::MatrixXd X0 = X;
    PCA pca;
    EXPECT_THROW(pca.fit(X, 11), std::invalid_argument);
    EXPECT_EQ((X - X0).cwiseAbs().maxCoeff(), 0.0);
}


/** @brief n <= 1 throws std::invalid_argument in fit(). */
TEST(PCATest, Exceptions_SingleSample) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(1, 5);
    PCA pca;
    EXPECT_THROW(pca.fit(X, 1), std::invalid_argument);
}


/** @brief A second fit() gives the matrix of the first one back and fits the new data. */
TEST(PCATest, SecondFitGivesTheFirstMatrixBack) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(20, 10);
    Eigen::MatrixXd Y = Eigen::MatrixXd::Random(25, 6);
    const Eigen::MatrixXd X0 = X;
    const Eigen::MatrixXd Y0 = Y;
    PCA pca;
    pca.fit(X, 3);
    EXPECT_FALSE(X.isApprox(X0, 1e-12));
    const PCAResult second = pca.fit(Y, 2);
    EXPECT_TRUE(X.isApprox(X0, 1e-12));   // given back by the second fit
    EXPECT_FALSE(Y.isApprox(Y0, 1e-12));
    EXPECT_EQ(pca.get_loadings().rows(), 6);
    EXPECT_EQ(pca.get_loadings().cols(), 2);
    EXPECT_EQ(pca.get_means().size(), 6);

    // The values of a fresh object on the same data
    Eigen::MatrixXd Y2 = Y0;
    PCA fresh;
    const PCAResult expected = fresh.fit(Y2, 2);
    EXPECT_EQ((second.V - expected.V).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((second.Z - expected.Z).cwiseAbs().maxCoeff(), 0.0);

    // A fit that is refused leaves the matrix and the results of the earlier one
    Eigen::MatrixXd one_row = Eigen::MatrixXd::Random(1, 6);
    EXPECT_THROW(pca.fit(one_row, 1), std::invalid_argument);
    EXPECT_EQ(pca.get_loadings().cols(), 2);
    EXPECT_FALSE(Y.isApprox(Y0, 1e-12));
    pca.restore();
    EXPECT_TRUE(Y.isApprox(Y0, 1e-12));
}


/** @brief Test transform() before fit() throws std::runtime_error. */
TEST(PCATest, Exceptions_TransformBeforeFit) {
    Eigen::MatrixXd X_test = Eigen::MatrixXd::Random(10, 10);
    PCA pca;
    EXPECT_THROW(pca.transform(X_test), std::runtime_error);
}


/** @brief restore() before fit() has nothing to undo, and it is idempotent after fit(). */
TEST(PCATest, RestoreBeforeFitDoesNothing) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(20, 10);
    const Eigen::MatrixXd X0 = X;
    PCA pca;
    EXPECT_NO_THROW(pca.restore());
    pca.fit(X, 3);
    EXPECT_FALSE(X.isApprox(X0, 1e-12));
    EXPECT_NO_THROW(pca.restore());
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_NO_THROW(pca.restore());   // idempotent
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
}


/** @brief The destructor writes X back when restore() was never called
 *         (the T-solver rule); a restored object writes nothing twice. */
TEST(PCATest, DestructorWritesBack) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(30, 8);
    const Eigen::MatrixXd X0 = X;
    {
        PCA pca;
        pca.fit(X, 3);
        EXPECT_FALSE(X.isApprox(X0, 1e-12));
    }
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    {
        PCA pca;
        pca.fit(X, 3);
        pca.restore();
    }
    EXPECT_TRUE(X.isApprox(X0, 1e-12));   // exactly one write-back
}


/** @brief fit_read_only(): no preprocessing, X never written, restore a no-op; the fit equals
 *         fit() with both settings off, and both settings have to be off. */
TEST(PCATest, FitReadOnlyNeverWrites) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(30, 8);
    const Eigen::MatrixXd X0 = X;
    const Eigen::MatrixXd& Xc = X0;   // a const matrix is accepted
    {
        PCA ro(/*center=*/false, /*normalize=*/false);
        const PCAResult r = ro.fit_read_only(Xc, 3);
        EXPECT_NO_THROW(ro.restore());   // nothing to undo: a no-op
        EXPECT_EQ(ro.get_means().cwiseAbs().maxCoeff(), 0.0);
        EXPECT_EQ((ro.get_norms().array() - 1.0).abs().maxCoeff(), 0.0);
        PCA plain(/*center=*/false, /*normalize=*/false);
        const PCAResult r2 = plain.fit(X, 3);
        EXPECT_EQ((r.V - r2.V).cwiseAbs().maxCoeff(), 0.0);
        EXPECT_EQ((r.explained_variance - r2.explained_variance).cwiseAbs().maxCoeff(), 0.0);
    }
    EXPECT_EQ((X - X0).cwiseAbs().maxCoeff(), 0.0);

    // The preprocessing would write X, so both settings have to be off
    PCA centering(/*center=*/true, /*normalize=*/false);
    EXPECT_THROW(centering.fit_read_only(Xc, 3), std::invalid_argument);
    PCA normalizing(/*center=*/false, /*normalize=*/true);
    EXPECT_THROW(normalizing.fit_read_only(Xc, 3), std::invalid_argument);
    PCA both;
    EXPECT_THROW(both.fit_read_only(Xc, 3), std::invalid_argument);
}


/** @brief get_scores() is the Z of the result of fit(), refused before fit(), and a move and a
 *         move assignment carry it. */
TEST(PCATest, ScoresAreZOfTheFitAndTravelWithAMove) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(30, 8);
    const Eigen::MatrixXd X0 = X;
    {
        PCA pca;
        EXPECT_THROW(pca.get_scores(), std::runtime_error);
        const PCAResult result = pca.fit(X, 3);
        ASSERT_EQ(pca.get_scores().rows(), 30);
        ASSERT_EQ(pca.get_scores().cols(), 3);
        EXPECT_TRUE(pca.get_scores().isApprox(result.Z, 0.0));

        PCA moved(std::move(pca));
        EXPECT_TRUE(moved.get_scores().isApprox(result.Z, 0.0));

        Eigen::MatrixXd Y = X0;
        PCA target;
        target.fit(Y, 2);
        target = std::move(moved);
        EXPECT_TRUE(target.get_scores().isApprox(result.Z, 0.0));
        EXPECT_TRUE(Y.isApprox(X0, 1e-12));   // the move assignment wrote Y back
    }
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
}


/** @brief A moved-from PCA hands over the write-back duty: X is written
 *         back exactly once, by the moved-to object. */
TEST(PCATest, MoveTransfersWriteBack) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(30, 8);
    const Eigen::MatrixXd X0 = X;
    {
        PCA src;
        src.fit(X, 3);
        PCA dst(std::move(src));
        // src is destroyed after dst (reverse order) and must not restore
        // again: X is still preprocessed when dst writes it back.
        EXPECT_FALSE(X.isApprox(X0, 1e-12));
    }
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
}


/** @brief The thread budget is the one of the constructor, and set_num_threads() changes it. */
TEST(PCATest, ThreadBudget_SetAndGet) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(30, 8);
    const Eigen::MatrixXd X0 = X;
    PCA pca(/*center=*/true, /*normalize=*/true, /*n_threads=*/2);
    EXPECT_EQ(pca.get_num_threads(), 2);

    pca.set_num_threads(1);
    EXPECT_EQ(pca.get_num_threads(), 1);
    EXPECT_THROW(pca.set_num_threads(0), std::invalid_argument);
    EXPECT_EQ(pca.get_num_threads(), 1);
    EXPECT_THROW((PCA{true, true, 0}), std::invalid_argument);

    // The budget changes no result
    const PCAResult one = pca.fit(X, 3);
    Eigen::MatrixXd Y = X0;
    PCA other(/*center=*/true, /*normalize=*/true, /*n_threads=*/2);
    const PCAResult two = other.fit(Y, 3);
    EXPECT_LT((one.V.cwiseAbs() - two.V.cwiseAbs()).cwiseAbs().maxCoeff(), 1e-12);
    pca.restore();
    other.restore();
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
}


/** @brief A move carries the thread budget, and the moved-to object fits under it. */
TEST(PCATest, MoveCarriesThreadBudget) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(30, 8);
    const Eigen::MatrixXd X0 = X;
    PCA reference(/*center=*/true, /*normalize=*/true, /*n_threads=*/2);
    const PCAResult expected = reference.fit(X, 3);
    reference.restore();

    {
        PCA src(/*center=*/true, /*normalize=*/true, /*n_threads=*/2);
        PCA dst(std::move(src));
        EXPECT_EQ(dst.get_num_threads(), 2);
        const PCAResult moved = dst.fit(X, 3);
        EXPECT_LT((moved.V.cwiseAbs() - expected.V.cwiseAbs()).cwiseAbs().maxCoeff(), 1e-12);
    }
    EXPECT_TRUE(X.isApprox(X0, 1e-12));

    // A move assignment takes the budget of the source and gives the matrix of the target back
    Eigen::MatrixXd Y = X0;
    {
        PCA target(/*center=*/true, /*normalize=*/true, /*n_threads=*/1);
        target.fit(Y, 3);
        PCA source(/*center=*/true, /*normalize=*/true, /*n_threads=*/2);
        target = std::move(source);
        EXPECT_EQ(target.get_num_threads(), 2);
        EXPECT_TRUE(Y.isApprox(X0, 1e-12));
        const PCAResult assigned = target.fit(X, 3);
        EXPECT_LT((assigned.V.cwiseAbs() - expected.V.cwiseAbs()).cwiseAbs().maxCoeff(), 1e-12);
    }
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_TRUE(Y.isApprox(X0, 1e-12));
}


/** @brief Every getter throws before fit(), because the data arrive there. */
TEST(PCATest, Exceptions_GettersBeforeFit) {
    PCA pca;
    EXPECT_THROW(pca.get_means(),              std::runtime_error);
    EXPECT_THROW(pca.get_norms(),              std::runtime_error);
    EXPECT_THROW(pca.get_loadings(),           std::runtime_error);
    EXPECT_THROW(pca.get_explained_variance(), std::runtime_error);
    EXPECT_THROW(pca.get_scores(),             std::runtime_error);
}

// ========================================================================================
} /* End of namespace trex::test::ml_methods::pca */
