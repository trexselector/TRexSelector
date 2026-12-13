// ===================================================================================
/**
 * @file test_ml_methods_agglomerative_dispatcher.cpp
 *
 * @brief Unit tests for the Agglomerative Clustering Dispatcher.
 */
// ===================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>

// std includes
#include <cmath>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// project ml_methods includes
#include "ml_methods/clustering/hierarchical/agglomerative/agglomerative_dispatcher.hpp"
#include "ml_methods/clustering/hierarchical/agglomerative/distance_policy.hpp"
#include "ml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp"
#include "utils/memmap/memory_mapped_matrix.hpp"

// ===================================================================================

// Embed into test namespace
namespace trex::test::ml_methods::clustering::hierarchical::agglomerative {

// Namespace import for convenience
using namespace trex::ml_methods::clustering::hierarchical::agglomerative;

// ===================================================================================
// End-To-End Integration Tests validating Dispatcher Routing and SciPy Geometry
// ===================================================================================
// Note on SciPy Equivalence:
// 1. Distance Metrics: The C++ engine computes squared distances natively for performance.
//    `DistanceMetric::EUCLIDEAN` maps directly to SciPy's `metric='sqeuclidean'`.
//
// 2. Inversions: For non-reducible linkage methods (Centroid, Median), SciPy preserves
//    chronological inversions (later merges with smaller distances). This framework enforces
//    distance monotonicity by globally sorting merges (via `format_nnchain_merges`).
//    When inversions occur, this is more than a row reordering: the monotone rebuild can
//    produce a tree with a DIFFERENT topology than SciPy's chronological dendrogram.
//    The test data below is chosen inversion-free, so the trees coincide.
//
// 3. Ward's Method: SciPy's Ward implementation internally takes the square root of the
//    variance delta. Our framework propagates the squared ESS natively.
//
// 4. Tie-breaking: Minor differences may occur depending on internal sort stability and
//    array traversal loop orientation.
// ===================================================================================

/** @brief Test case for Single Linkage Agglomerative Clustering matching SciPy results */
TEST(AgglomerativeDispatcherTest, SingleLinkageSciPyMatch) {

    // 5 points in 1D space, mapped to 2D
    Eigen::MatrixXd data(2, 5);
    // P0=0, P1=2, P2=5, P3=10, P4=16
    data.row(0) << 0, 2, 5, 10, 16;
    data.row(1) << 0, 0, 0, 0, 0;

    auto merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd,
        DistancePolicy<Eigen::MatrixXd, DistanceMetric::EUCLIDEAN>,
        LinkageMethod::SINGLE>(data, false);

    ASSERT_EQ(merges.size(), 4);

    // Sequence (Squared Euclidean Distance):
    // 1: {0, 1}, dist=4, size=2   -> ID 5
    // 2: {2, 5}, dist=9, size=3   -> ID 6
    // 3: {3, 6}, dist=25, size=4  -> ID 7
    // 4: {4, 7}, dist=36, size=5  -> ID 8

    EXPECT_EQ(merges[0].cluster1, 0);
    EXPECT_EQ(merges[0].cluster2, 1);
    EXPECT_NEAR(merges[0].distance, 4.0, 1e-6);
    EXPECT_EQ(merges[0].new_cluster_size, 2);

    EXPECT_EQ(merges[1].cluster1, 2);
    EXPECT_EQ(merges[1].cluster2, 5);
    EXPECT_NEAR(merges[1].distance, 9.0, 1e-6);
    EXPECT_EQ(merges[1].new_cluster_size, 3);

    EXPECT_EQ(merges[2].cluster1, 3);
    EXPECT_EQ(merges[2].cluster2, 6);
    EXPECT_NEAR(merges[2].distance, 25.0, 1e-6);
    EXPECT_EQ(merges[2].new_cluster_size, 4);

    EXPECT_EQ(merges[3].cluster1, 4);
    EXPECT_EQ(merges[3].cluster2, 7);
    EXPECT_NEAR(merges[3].distance, 36.0, 1e-6);
    EXPECT_EQ(merges[3].new_cluster_size, 5);
}


/** @brief Test case for Average Linkage Agglomerative Clustering matching SciPy results */
TEST(AgglomerativeDispatcherTest, AverageLinkageSciPyMatch) {

    Eigen::MatrixXd data(2, 5);
    data.row(0) << 0, 2, 5, 10, 16;
    data.row(1) << 0, 0, 0, 0, 0;

    auto merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd,
        DistancePolicy<Eigen::MatrixXd, DistanceMetric::EUCLIDEAN>,
        LinkageMethod::AVERAGE>(data, false);

    ASSERT_EQ(merges.size(), 4);

    // Sequentially building centers and averaging out the vectors.
    // 1: {0, 1}, dist=4, size=2   -> ID 5
    // 2: {2, 5}, dist=17, size=3  -> ID 6
    // 3: {3, 4}, dist=36, size=2  -> ID 7
    // 4: {6, 7}, dist=127, size=5 -> ID 8

    EXPECT_EQ(merges[0].cluster1, 0);
    EXPECT_EQ(merges[0].cluster2, 1);
    EXPECT_NEAR(merges[0].distance, 4.0, 1e-6);
    EXPECT_EQ(merges[0].new_cluster_size, 2);

    EXPECT_EQ(merges[1].cluster1, 2);
    EXPECT_EQ(merges[1].cluster2, 5);
    EXPECT_NEAR(merges[1].distance, 17.0, 1e-6);
    EXPECT_EQ(merges[1].new_cluster_size, 3);

    EXPECT_EQ(merges[2].cluster1, 3);
    EXPECT_EQ(merges[2].cluster2, 4);
    EXPECT_NEAR(merges[2].distance, 36.0, 1e-6);
    EXPECT_EQ(merges[2].new_cluster_size, 2);

    EXPECT_EQ(merges[3].cluster1, 6);
    EXPECT_EQ(merges[3].cluster2, 7);
    EXPECT_NEAR(merges[3].distance, 127.0, 1e-6);
    EXPECT_EQ(merges[3].new_cluster_size, 5);
}


/** @brief Test case for Centroid Linkage Agglomerative Clustering matching SciPy results */
TEST(AgglomerativeDispatcherTest, CentroidLinkageSciPyMatch) {

    Eigen::MatrixXd data(2, 5);
    data.row(0) << 0, 2, 5, 10, 16;
    data.row(1) << 0, 0, 0, 0, 0;

    auto merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd,
        DistancePolicy<Eigen::MatrixXd, DistanceMetric::EUCLIDEAN>,
        LinkageMethod::CENTROID>(data, false);

    ASSERT_EQ(merges.size(), 4);

    // Sequence utilizing the GenericLinkage loop internally over non-reducible Lance Williams
    // 1: {0, 1}, dist=4, size=2   -> ID 5
    // 2: {2, 5}, dist=16, size=3  -> ID 6
    // 3: {3, 4}, dist=36, size=2  -> ID 7
    // 4: {6, 7}, dist=113.77777777777777, size=5 -> ID 8

    EXPECT_EQ(merges[0].cluster1, 0);
    EXPECT_EQ(merges[0].cluster2, 1);
    EXPECT_NEAR(merges[0].distance, 4.0, 1e-6);
    EXPECT_EQ(merges[0].new_cluster_size, 2);

    EXPECT_EQ(merges[1].cluster1, 2);
    EXPECT_EQ(merges[1].cluster2, 5);
    EXPECT_NEAR(merges[1].distance, 16.0, 1e-6);
    EXPECT_EQ(merges[1].new_cluster_size, 3);

    EXPECT_EQ(merges[2].cluster1, 3);
    EXPECT_EQ(merges[2].cluster2, 4);
    EXPECT_NEAR(merges[2].distance, 36.0, 1e-6);
    EXPECT_EQ(merges[2].new_cluster_size, 2);

    EXPECT_EQ(merges[3].cluster1, 6);
    EXPECT_EQ(merges[3].cluster2, 7);
    EXPECT_NEAR(merges[3].distance, 113.77777777777777, 1e-5);
    EXPECT_EQ(merges[3].new_cluster_size, 5);
}


// ===================================================================================
// Correlation-metric tests mirroring the production configuration
// (trex_gvs / trex_da dispatch with DistanceMetric::CORRELATION and
// Single/Complete/Average/WPGMA linkage).
// ===================================================================================

namespace {

constexpr double kPi = 3.14159265358979323846;

/**
 * @brief Builds a 4-sample x 4-variable matrix of centered columns whose pairwise
 * Pearson correlations are cos(delta_theta) by construction.
 *
 * @details Columns are built as x_j = s_j * (cos(theta_j) e1 + sin(theta_j) e2) with
 * the centered orthogonal basis e1 = (1,-1,0,0), e2 = (0,0,1,-1) and angles
 * theta = {0, 15, 40, 90} degrees. The correlation distance is therefore exactly
 * 1 - |cos(theta_i - theta_j)|. Column scales s_j differ on purpose: the Correlation
 * policy normalizes by the column norms, so scaling must not change the result.
 */
Eigen::MatrixXd make_correlation_test_data() {
    const Eigen::Vector4d e1(1.0, -1.0, 0.0, 0.0);
    const Eigen::Vector4d e2(0.0, 0.0, 1.0, -1.0);
    const double thetas_deg[4] = {0.0, 15.0, 40.0, 90.0};
    const double scales[4] = {1.0, 2.0, 0.5, 3.0};

    Eigen::MatrixXd data(4, 4);
    for (int j = 0; j < 4; ++j) {
        const double t = thetas_deg[j] * kPi / 180.0;
        data.col(j) = scales[j] * (std::cos(t) * e1 + std::sin(t) * e2);
    }
    return data;
}

// Pairwise angular gaps used by the expected heights below:
// d(0,1) = 1-cos15, d(0,2) = 1-cos40, d(0,3) = 1-cos90 = 1,
// d(1,2) = 1-cos25, d(1,3) = 1-cos75, d(2,3) = 1-cos50.
inline double cos_deg(double deg) { return std::cos(deg * kPi / 180.0); }

} // namespace


/** @brief Complete linkage with the Correlation metric (production configuration). */
TEST(AgglomerativeDispatcherTest, CompleteLinkageCorrelationMetric) {
    Eigen::MatrixXd data = make_correlation_test_data();

    auto merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd,
        DistancePolicy<Eigen::MatrixXd, DistanceMetric::CORRELATION>,
        LinkageMethod::COMPLETE>(data, false, false);

    ASSERT_EQ(merges.size(), 3);

    // 1: {0, 1} at 1-cos15                              -> ID 4
    // 2: {2, 4} at max(1-cos40, 1-cos25) = 1-cos40      -> ID 5
    // 3: {3, 5} at max(1-cos50, 1-cos90) = 1            -> ID 6
    EXPECT_EQ(merges[0].cluster1, 0);
    EXPECT_EQ(merges[0].cluster2, 1);
    EXPECT_NEAR(merges[0].distance, 1.0 - cos_deg(15.0), 1e-9);
    EXPECT_EQ(merges[0].new_cluster_size, 2);

    EXPECT_EQ(merges[1].cluster1, 2);
    EXPECT_EQ(merges[1].cluster2, 4);
    EXPECT_NEAR(merges[1].distance, 1.0 - cos_deg(40.0), 1e-9);
    EXPECT_EQ(merges[1].new_cluster_size, 3);

    EXPECT_EQ(merges[2].cluster1, 3);
    EXPECT_EQ(merges[2].cluster2, 5);
    EXPECT_NEAR(merges[2].distance, 1.0, 1e-9);
    EXPECT_EQ(merges[2].new_cluster_size, 4);
}


/** @brief Average (UPGMA) linkage with the Correlation metric (production configuration). */
TEST(AgglomerativeDispatcherTest, AverageLinkageCorrelationMetric) {
    Eigen::MatrixXd data = make_correlation_test_data();

    auto merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd,
        DistancePolicy<Eigen::MatrixXd, DistanceMetric::CORRELATION>,
        LinkageMethod::AVERAGE>(data, false, false);

    ASSERT_EQ(merges.size(), 3);

    // 1: {0, 1} at 1-cos15                                        -> ID 4
    // 2: {2, 4} at mean of {1-cos40, 1-cos25}                     -> ID 5
    // 3: {3, 5} at mean of {1-cos90, 1-cos75, 1-cos50} over pairs -> ID 6
    EXPECT_EQ(merges[0].cluster1, 0);
    EXPECT_EQ(merges[0].cluster2, 1);
    EXPECT_NEAR(merges[0].distance, 1.0 - cos_deg(15.0), 1e-9);
    EXPECT_EQ(merges[0].new_cluster_size, 2);

    EXPECT_EQ(merges[1].cluster1, 2);
    EXPECT_EQ(merges[1].cluster2, 4);
    EXPECT_NEAR(merges[1].distance,
                1.0 - (cos_deg(40.0) + cos_deg(25.0)) / 2.0, 1e-9);
    EXPECT_EQ(merges[1].new_cluster_size, 3);

    EXPECT_EQ(merges[2].cluster1, 3);
    EXPECT_EQ(merges[2].cluster2, 5);
    EXPECT_NEAR(merges[2].distance,
                1.0 - (cos_deg(90.0) + cos_deg(75.0) + cos_deg(50.0)) / 3.0, 1e-9);
    EXPECT_EQ(merges[2].new_cluster_size, 4);
}


/** @brief WPGMA (McQuitty) linkage with the Correlation metric (production configuration). */
TEST(AgglomerativeDispatcherTest, WPGMALinkageCorrelationMetric) {
    Eigen::MatrixXd data = make_correlation_test_data();

    auto merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd,
        DistancePolicy<Eigen::MatrixXd, DistanceMetric::CORRELATION>,
        LinkageMethod::WPGMA>(data, false, false);

    ASSERT_EQ(merges.size(), 3);

    // 1: {0, 1} at 1-cos15                                            -> ID 4
    // 2: {2, 4} at (d(2,0)+d(2,1))/2 (same as UPGMA for singletons)   -> ID 5
    // 3: {3, 5} at (d(3,4)+d(3,2))/2 = 1 - cos75/4 - cos50/2          -> ID 6
    //    where d(3,4) = (d(3,0)+d(3,1))/2 = 1 - cos75/2
    EXPECT_EQ(merges[0].cluster1, 0);
    EXPECT_EQ(merges[0].cluster2, 1);
    EXPECT_NEAR(merges[0].distance, 1.0 - cos_deg(15.0), 1e-9);
    EXPECT_EQ(merges[0].new_cluster_size, 2);

    EXPECT_EQ(merges[1].cluster1, 2);
    EXPECT_EQ(merges[1].cluster2, 4);
    EXPECT_NEAR(merges[1].distance,
                1.0 - (cos_deg(40.0) + cos_deg(25.0)) / 2.0, 1e-9);
    EXPECT_EQ(merges[1].new_cluster_size, 3);

    EXPECT_EQ(merges[2].cluster1, 3);
    EXPECT_EQ(merges[2].cluster2, 5);
    EXPECT_NEAR(merges[2].distance,
                1.0 - cos_deg(75.0) / 4.0 - cos_deg(50.0) / 2.0, 1e-9);
    EXPECT_EQ(merges[2].new_cluster_size, 4);
}


/** @brief Test case for Ward Linkage matching SciPy geometry (squared-ESS convention). */
TEST(AgglomerativeDispatcherTest, WardLinkageSciPyMatch) {
    Eigen::MatrixXd data(2, 5);
    data.row(0) << 0, 2, 5, 10, 16;
    data.row(1) << 0, 0, 0, 0, 0;

    auto merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd,
        DistancePolicy<Eigen::MatrixXd, DistanceMetric::EUCLIDEAN>,
        LinkageMethod::WARD>(data, false, false);

    ASSERT_EQ(merges.size(), 4);

    // Lance-Williams Ward on squared distances. Heights equal 2x the ESS increase;
    // SciPy's ward heights are the square roots of these values.
    // 1: {0, 1} at 4       -> ID 5
    // 2: {2, 5} at 64/3    -> ID 6  [(2*25 + 2*9 - 4) / 3]
    // 3: {3, 4} at 36      -> ID 7
    // 4: {6, 7} at 4096/15 -> ID 8  [(4*(529/6) + 4*(1681/6) - 3*36) / 5]
    EXPECT_EQ(merges[0].cluster1, 0);
    EXPECT_EQ(merges[0].cluster2, 1);
    EXPECT_NEAR(merges[0].distance, 4.0, 1e-9);
    EXPECT_EQ(merges[0].new_cluster_size, 2);

    EXPECT_EQ(merges[1].cluster1, 2);
    EXPECT_EQ(merges[1].cluster2, 5);
    EXPECT_NEAR(merges[1].distance, 64.0 / 3.0, 1e-9);
    EXPECT_EQ(merges[1].new_cluster_size, 3);

    EXPECT_EQ(merges[2].cluster1, 3);
    EXPECT_EQ(merges[2].cluster2, 4);
    EXPECT_NEAR(merges[2].distance, 36.0, 1e-9);
    EXPECT_EQ(merges[2].new_cluster_size, 2);

    EXPECT_EQ(merges[3].cluster1, 6);
    EXPECT_EQ(merges[3].cluster2, 7);
    EXPECT_NEAR(merges[3].distance, 4096.0 / 15.0, 1e-9);
    EXPECT_EQ(merges[3].new_cluster_size, 5);
}


/** @brief Test case for Median (WPGMC) Linkage matching SciPy geometry. */
TEST(AgglomerativeDispatcherTest, MedianLinkageSciPyMatch) {
    Eigen::MatrixXd data(2, 5);
    data.row(0) << 0, 2, 5, 10, 16;
    data.row(1) << 0, 0, 0, 0, 0;

    auto merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd,
        DistancePolicy<Eigen::MatrixXd, DistanceMetric::EUCLIDEAN>,
        LinkageMethod::MEDIAN>(data, false, false);

    ASSERT_EQ(merges.size(), 4);

    // Squared distances between cluster midpoints:
    // 1: {0, 1} at 4    -> ID 5 (midpoint 1)
    // 2: {2, 5} at 16   -> ID 6 ((5-1)^2, midpoint 3)
    // 3: {3, 4} at 36   -> ID 7 (midpoint 13)
    // 4: {6, 7} at 100  -> ID 8 ((13-3)^2)
    EXPECT_EQ(merges[0].cluster1, 0);
    EXPECT_EQ(merges[0].cluster2, 1);
    EXPECT_NEAR(merges[0].distance, 4.0, 1e-9);
    EXPECT_EQ(merges[0].new_cluster_size, 2);

    EXPECT_EQ(merges[1].cluster1, 2);
    EXPECT_EQ(merges[1].cluster2, 5);
    EXPECT_NEAR(merges[1].distance, 16.0, 1e-9);
    EXPECT_EQ(merges[1].new_cluster_size, 3);

    EXPECT_EQ(merges[2].cluster1, 3);
    EXPECT_EQ(merges[2].cluster2, 4);
    EXPECT_NEAR(merges[2].distance, 36.0, 1e-9);
    EXPECT_EQ(merges[2].new_cluster_size, 2);

    EXPECT_EQ(merges[3].cluster1, 6);
    EXPECT_EQ(merges[3].cluster2, 7);
    EXPECT_NEAR(merges[3].distance, 100.0, 1e-9);
    EXPECT_EQ(merges[3].new_cluster_size, 5);
}


/**
 * @brief Centroid linkage with a genuine inversion: the monotone rebuild must emit
 * sorted heights and recompute sizes from the actual rebuilt components.
 *
 * @details Near-equilateral triangle: {0,1} merge chronologically first at 1.0, but
 * their centroid is CLOSER to point 2 (0.81 < 1.0) — an inversion in GenericLinkage's
 * chronological output. The monotone rebuild processes the 0.81 edge first, producing
 * a different (but sorted) topology, as documented in the dispatcher.
 */
TEST(AgglomerativeDispatcherTest, CentroidInversionMonotoneRebuild) {
    Eigen::MatrixXd data(2, 3);
    data.col(0) << 0.0, 0.0;
    data.col(1) << 1.0, 0.0;
    data.col(2) << 0.5, 0.9;

    auto merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd,
        DistancePolicy<Eigen::MatrixXd, DistanceMetric::EUCLIDEAN>,
        LinkageMethod::CENTROID>(data, false, false);

    ASSERT_EQ(merges.size(), 2);

    // The 0.81 edge joins two singletons (leaves 1 and 2) in the rebuild -> size 2.
    EXPECT_EQ(merges[0].cluster1, 1);
    EXPECT_EQ(merges[0].cluster2, 2);
    EXPECT_NEAR(merges[0].distance, 0.81, 1e-9);
    EXPECT_EQ(merges[0].new_cluster_size, 2);

    // The 1.0 edge then joins leaf 0 with the rebuilt cluster 3 -> size 3.
    EXPECT_EQ(merges[1].cluster1, 0);
    EXPECT_EQ(merges[1].cluster2, 3);
    EXPECT_NEAR(merges[1].distance, 1.0, 1e-9);
    EXPECT_EQ(merges[1].new_cluster_size, 3);
}


/**
 * @brief Ward + Correlation_LSH_Approx routes to the projected geometric engine
 * (64-bit SimHash) and must recover well-separated correlation bundles.
 */
TEST(AgglomerativeDispatcherTest, WardLSHApproxSeparatesClusters) {
    // Two tight bundles of variables: angles {0, 2, 4} and {90, 92, 94} degrees in
    // the plane spanned by two orthogonal sign patterns (48 samples).
    const Eigen::Index n = 48;
    Eigen::VectorXd u(n), w(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        u(i) = (i % 2 == 0) ? 1.0 : -1.0;
        w(i) = (i % 4 < 2) ? 1.0 : -1.0;
    }

    const double thetas_deg[6] = {0.0, 2.0, 4.0, 90.0, 92.0, 94.0};
    Eigen::MatrixXd data(n, 6);
    for (int j = 0; j < 6; ++j) {
        const double t = thetas_deg[j] * kPi / 180.0;
        data.col(j) = std::cos(t) * u + std::sin(t) * w;
    }

    auto merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd,
        DistancePolicy<Eigen::MatrixXd, DistanceMetric::CORRELATION_LSH_APPROX>,
        LinkageMethod::WARD>(data, false, false);

    ASSERT_EQ(merges.size(), 5);

    // Output must be monotone after the global re-sort and cover all 6 variables.
    for (std::size_t i = 1; i < merges.size(); ++i) {
        EXPECT_GE(merges[i].distance, merges[i - 1].distance);
    }
    EXPECT_EQ(merges.back().new_cluster_size, 6);

    // Cutting at K = 2 must recover the two bundles exactly (intra-bundle Hamming
    // distances ~ 0-2 bits vs ~ 32 bits across bundles).
    auto labels = DendrogramUtils::cut_tree(merges, 6, 2);
    EXPECT_EQ(labels[0], labels[1]);
    EXPECT_EQ(labels[1], labels[2]);
    EXPECT_EQ(labels[3], labels[4]);
    EXPECT_EQ(labels[4], labels[5]);
    EXPECT_NE(labels[0], labels[3]);
}


/** @brief The mmap distance-matrix backend must produce results identical to RAM. */
TEST(AgglomerativeDispatcherTest, MmapBackendMatchesRam) {
    Eigen::MatrixXd data = make_correlation_test_data();

    using CorrPolicy = DistancePolicy<Eigen::MatrixXd, DistanceMetric::CORRELATION>;

    auto ram_merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd, CorrPolicy, LinkageMethod::AVERAGE>(
            data, /*use_memory_mapping=*/false, /*verbose=*/false);
    auto mmap_merges = AgglomerativeClustering::cluster<
        Eigen::MatrixXd, CorrPolicy, LinkageMethod::AVERAGE>(
            data, /*use_memory_mapping=*/true, /*verbose=*/false);

    ASSERT_EQ(ram_merges.size(), mmap_merges.size());
    for (std::size_t i = 0; i < ram_merges.size(); ++i) {
        EXPECT_EQ(ram_merges[i].cluster1, mmap_merges[i].cluster1);
        EXPECT_EQ(ram_merges[i].cluster2, mmap_merges[i].cluster2);
        EXPECT_DOUBLE_EQ(ram_merges[i].distance, mmap_merges[i].distance);
        EXPECT_EQ(ram_merges[i].new_cluster_size, mmap_merges[i].new_cluster_size);
    }
}


/** @brief agglomerative_cluster() clusters the rows: its linkage equals the engine on the
 *  contiguous transpose bitwise, the linkage converts back to the merges, and a linkage that the
 *  metric does not allow is refused. */
TEST(AgglomerativeDispatcherTest, AgglomerativeClusterOfRowsEqualsTheEngine) {
    std::mt19937 gen(11);
    std::normal_distribution<double> dist(0.0, 1.0);
    const Eigen::MatrixXd rows = Eigen::MatrixXd::NullaryExpr(14, 5, [&](Eigen::Index, Eigen::Index) {
        return dist(gen);
    });
    const Eigen::MatrixXd columns = rows.transpose();

    using CorrPolicy = DistancePolicy<Eigen::MatrixXd, DistanceMetric::CORRELATION>;
    const auto merges = AgglomerativeClustering::cluster<Eigen::MatrixXd, CorrPolicy, LinkageMethod::AVERAGE>(
        columns, /*use_memory_mapping=*/false, /*verbose=*/false);
    const Eigen::MatrixXd linkage = agglomerative_cluster(rows, LinkageMethod::AVERAGE, DistanceMetric::CORRELATION);
    ASSERT_EQ(linkage.rows(), 13);
    ASSERT_EQ(linkage.cols(), 4);
    EXPECT_TRUE(linkage.isApprox(merge_steps_to_linkage(merges), 0.0));

    const auto back = linkage_to_merge_steps(linkage);
    ASSERT_EQ(back.size(), merges.size());
    for (std::size_t i = 0; i < merges.size(); ++i) {
        EXPECT_EQ(back[i].cluster1, merges[i].cluster1);
        EXPECT_EQ(back[i].cluster2, merges[i].cluster2);
        EXPECT_EQ(back[i].distance, merges[i].distance);
        EXPECT_EQ(back[i].new_cluster_size, merges[i].new_cluster_size);
    }
    EXPECT_THROW(linkage_to_merge_steps(Eigen::MatrixXd::Zero(3, 3)), std::invalid_argument);

    EXPECT_THROW(agglomerative_cluster(rows, LinkageMethod::WARD, DistanceMetric::CORRELATION),
                 std::invalid_argument);
    EXPECT_THROW(agglomerative_cluster(rows, LinkageMethod::MEDIAN, DistanceMetric::MANHATTAN),
                 std::invalid_argument);
    EXPECT_NO_THROW(agglomerative_cluster(rows, LinkageMethod::WARD));   // Euclidean by default
}


/** @brief The overload for a memory-mapped matrix reads a ReadOnly file without a copy and gives
 *  the merges of the matrix in memory; the heights agree up to the rounding of the strided reads. */
TEST(AgglomerativeDispatcherTest, AgglomerativeClusterOfAMemoryMappedMatrix) {
    using trex::utils::memmap::AccessMode;
    using trex::utils::memmap::MemoryMappedMatrix;
    std::mt19937 gen(12);
    std::normal_distribution<double> dist(0.0, 1.0);
    const Eigen::MatrixXd rows = Eigen::MatrixXd::NullaryExpr(16, 4, [&](Eigen::Index, Eigen::Index) {
        return dist(gen);
    });
    const std::string file = (std::filesystem::temp_directory_path() /
        ("trex_hc_mmap_" + std::to_string(std::random_device{}()) + ".bin")).string();
    { auto writer = MemoryMappedMatrix<double>::from_matrix(rows, file); }
    {
        const MemoryMappedMatrix<double> reader(file, 16, 4, AccessMode::READ_ONLY);
        for (const auto linkage_method : {LinkageMethod::SINGLE, LinkageMethod::AVERAGE, LinkageMethod::WARD}) {
            const Eigen::MatrixXd in_memory = agglomerative_cluster(rows, linkage_method);
            const Eigen::MatrixXd mapped = agglomerative_cluster(reader, linkage_method);
            ASSERT_EQ(mapped.rows(), in_memory.rows());
            EXPECT_TRUE(mapped.col(0) == in_memory.col(0));
            EXPECT_TRUE(mapped.col(1) == in_memory.col(1));
            EXPECT_TRUE(mapped.col(3) == in_memory.col(3));
            EXPECT_LT((mapped.col(2) - in_memory.col(2)).cwiseAbs().maxCoeff(), 1e-12);
        }
    }
    std::filesystem::remove(file);
}



/** @brief cut_tree() and cut_tree_by_height() take the linkage matrix of agglomerative_cluster() and
 *  give the labels of the cuts of the merges. A linkage matrix that is malformed is refused. */
TEST(AgglomerativeDispatcherTest, CutsOfALinkageMatrix) {
    std::mt19937 gen(13);
    std::normal_distribution<double> dist(0.0, 1.0);
    const Eigen::MatrixXd rows = Eigen::MatrixXd::NullaryExpr(12, 3, [&](Eigen::Index, Eigen::Index) {
        return dist(gen);
    });
    const Eigen::MatrixXd linkage = agglomerative_cluster(rows, LinkageMethod::AVERAGE);
    const auto merges = linkage_to_merge_steps(linkage);

    for (const Eigen::Index n_clusters : {Eigen::Index{1}, Eigen::Index{3}, Eigen::Index{12}}) {
        EXPECT_EQ(cut_tree(linkage, 12, n_clusters), DendrogramUtils::cut_tree(merges, 12, n_clusters));
    }
    // Between the merge distances 4 and 5 the cut by height leaves 12 - 5 = 7 clusters
    const double height = 0.5 * (linkage(4, 2) + linkage(5, 2));
    const auto by_height = cut_tree_by_height(linkage, 12, height);
    EXPECT_EQ(by_height, DendrogramUtils::cut_tree_by_height(merges, 12, height));
    EXPECT_EQ(by_height, cut_tree(linkage, 12, 7));
    // Below the first merge every object stands alone, above the last one all form one cluster
    EXPECT_EQ(cut_tree_by_height(linkage, 12, 0.5 * linkage(0, 2)), cut_tree(linkage, 12, 12));
    EXPECT_EQ(cut_tree_by_height(linkage, 12, 2.0 * linkage(10, 2)), cut_tree(linkage, 12, 1));

    EXPECT_THROW(cut_tree(Eigen::MatrixXd::Zero(3, 3), 12, 2), std::invalid_argument);
    EXPECT_THROW(cut_tree_by_height(Eigen::MatrixXd::Zero(3, 3), 12, 1.0), std::invalid_argument);
    EXPECT_THROW(cut_tree(linkage, 12, 0), std::invalid_argument);
    EXPECT_THROW(cut_tree(linkage, 12, 13), std::invalid_argument);
}


/** @brief agglomerative_cluster() checks its data in the coordinates of the caller: a row is an object,
 *  so one row is refused by the count of the rows, and an entry that is not finite is named by its row and
 *  its column, the first one in the order of the rows. The memory-mapped overload speaks the same way. */
TEST(AgglomerativeDispatcherTest, AgglomerativeClusterSpeaksInTheCoordinatesOfTheCaller) {
    const auto text_of = [](const auto& call) -> std::string {
        try {
            call();
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "no std::invalid_argument";
    };
    const std::string not_finite = " is not finite (NaN or Inf; 0-based indices). The rows of data are the "
                                   "objects and the columns their features. Clean the data first.";

    const Eigen::MatrixXd one_row = Eigen::MatrixXd::Ones(1, 4);
    EXPECT_EQ(text_of([&] { (void)agglomerative_cluster(one_row, LinkageMethod::AVERAGE); }),
              "agglomerative_cluster: the number of rows of data, the objects to cluster, must be >= 2. Got: 1");
    // One column is one feature of the objects, and fine
    EXPECT_NO_THROW((void)agglomerative_cluster(Eigen::MatrixXd::Random(6, 1), LinkageMethod::SINGLE));

    std::mt19937 gen(14);
    std::normal_distribution<double> dist(0.0, 1.0);
    Eigen::MatrixXd rows = Eigen::MatrixXd::NullaryExpr(9, 4, [&](Eigen::Index, Eigen::Index) {
        return dist(gen);
    });
    rows(5, 0) = std::numeric_limits<double>::infinity();
    rows(2, 3) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(text_of([&] { (void)agglomerative_cluster(rows, LinkageMethod::AVERAGE); }),
              "agglomerative_cluster: data(2, 3)" + not_finite);
    rows(2, 3) = 0.0;
    EXPECT_EQ(text_of([&] { (void)agglomerative_cluster(rows, LinkageMethod::WARD); }),
              "agglomerative_cluster: data(5, 0)" + not_finite);

    using trex::utils::memmap::AccessMode;
    using trex::utils::memmap::MemoryMappedMatrix;
    const std::string file = (std::filesystem::temp_directory_path() /
        ("trex_hc_coords_" + std::to_string(std::random_device{}()) + ".bin")).string();
    { auto writer = MemoryMappedMatrix<double>::from_matrix(rows, file); }
    {
        const MemoryMappedMatrix<double> reader(file, 9, 4, AccessMode::READ_ONLY);
        EXPECT_EQ(text_of([&] { (void)agglomerative_cluster(reader, LinkageMethod::AVERAGE); }),
                  "agglomerative_cluster: data(5, 0)" + not_finite);
    }
    std::filesystem::remove(file);
}


/** @brief The template entry and the two policies are quiet unless verbose is passed: a call without it
 *  compiles and gives the merges of the call that passes false. */
TEST(AgglomerativeDispatcherTest, TemplateEntryIsQuietByDefault) {
    std::mt19937 gen(15);
    std::normal_distribution<double> dist(0.0, 1.0);
    const Eigen::MatrixXd columns = Eigen::MatrixXd::NullaryExpr(4, 10, [&](Eigen::Index, Eigen::Index) {
        return dist(gen);
    });
    using Policy = DistancePolicy<Eigen::MatrixXd, DistanceMetric::EUCLIDEAN>;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const auto quiet = AgglomerativeClustering::cluster<Eigen::MatrixXd, Policy, LinkageMethod::AVERAGE>(
        columns, /*use_memory_mapping=*/false);
    const std::string out = testing::internal::GetCapturedStdout();
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(out, "");
    EXPECT_EQ(err, "");
    const auto explicit_false = AgglomerativeClustering::cluster<Eigen::MatrixXd, Policy, LinkageMethod::AVERAGE>(
        columns, /*use_memory_mapping=*/false, /*verbose=*/false);
    ASSERT_EQ(quiet.size(), explicit_false.size());
    for (std::size_t i = 0; i < quiet.size(); ++i) {
        EXPECT_EQ(quiet[i].cluster1, explicit_false[i].cluster1);
        EXPECT_EQ(quiet[i].cluster2, explicit_false[i].cluster2);
        EXPECT_EQ(quiet[i].distance, explicit_false[i].distance);
    }
}

// ===================================================================================
} /* namespace trex::test::ml_methods::clustering::hierarchical::agglomerative */
