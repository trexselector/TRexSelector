// ========================================================================================
// agglomerative_cluster.hpp
// ========================================================================================
#ifndef ML_METHODS_CLUSTERING_HC_AGGLOMERATIVE_CLUSTER_HPP
#define ML_METHODS_CLUSTERING_HC_AGGLOMERATIVE_CLUSTER_HPP
/**
 * @file agglomerative_cluster.hpp
 *
 * @brief agglomerative_cluster(): the clustering of R and Python as one C++ function, with
 *        the linkage and the metric chosen at run time and rows as objects.
 */

#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_dispatcher.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_types.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/distance_policy.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>
#include <utils/openmp/utils_openmp.hpp>

namespace trex::ml_methods::clustering::hierarchical::agglomerative {

/**
 * @brief Convert merge steps into a SciPy-style linkage matrix.
 *
 * @param merges The merge steps, in the order of the merges.
 *
 * @return An (N-1) x 4 matrix with the columns: first cluster, second cluster, distance,
 *         size of the new cluster.
 */
inline Eigen::MatrixXd merge_steps_to_linkage(const std::vector<MergeStep>& merges) {
    Eigen::MatrixXd linkage(static_cast<Eigen::Index>(merges.size()), 4);
    for (Eigen::Index i = 0; i < linkage.rows(); ++i) {
        const MergeStep& step = merges[static_cast<std::size_t>(i)];
        linkage(i, 0) = static_cast<double>(step.cluster1);
        linkage(i, 1) = static_cast<double>(step.cluster2);
        linkage(i, 2) = step.distance;
        linkage(i, 3) = static_cast<double>(step.new_cluster_size);
    }
    return linkage;
}

/**
 * @brief Convert a SciPy-style linkage matrix into merge steps (the reverse of
 *        merge_steps_to_linkage()).
 *
 * @param linkage An (N-1) x 4 linkage matrix.
 *
 * @return The merge steps.
 *
 * @throws std::invalid_argument if the matrix does not have 4 columns.
 */
inline std::vector<MergeStep> linkage_to_merge_steps(const Eigen::Ref<const Eigen::MatrixXd>& linkage) {
    if (linkage.cols() != 4) {
        throw std::invalid_argument("linkage_to_merge_steps: the linkage matrix must have 4 columns");
    }
    std::vector<MergeStep> merges(static_cast<std::size_t>(linkage.rows()));
    for (Eigen::Index i = 0; i < linkage.rows(); ++i) {
        MergeStep& step = merges[static_cast<std::size_t>(i)];
        step.cluster1         = static_cast<Eigen::Index>(linkage(i, 0));
        step.cluster2         = static_cast<Eigen::Index>(linkage(i, 1));
        step.distance         = linkage(i, 2);
        step.new_cluster_size = static_cast<Eigen::Index>(linkage(i, 3));
    }
    return merges;
}

namespace detail {

/** @brief The linkage chosen at run time, for a metric fixed at compile time. Ward, median and
 *  centroid need Euclidean distances, with Ward on CORRELATION_LSH_APPROX as the one exception
 *  (Ward in a SimHash-projected Euclidean space). */
template <typename ObjectsType, DistanceMetric Metric>
std::vector<MergeStep> dispatch_linkage(const ObjectsType& objects, LinkageMethod method,
                                        bool use_memory_mapping, bool verbose, int n_threads) {
    using Policy = DistancePolicy<ObjectsType, Metric>;
    switch (method) {
        case LinkageMethod::WARD:
            if constexpr (Metric == DistanceMetric::EUCLIDEAN || Metric == DistanceMetric::CORRELATION_LSH_APPROX) {
                return AgglomerativeClustering::cluster<ObjectsType, Policy, LinkageMethod::WARD>(
                    objects, use_memory_mapping, verbose, n_threads);
            } else {
                throw std::invalid_argument(
                    "Ward linkage strictly requires Euclidean distance (exception: CORRELATION_LSH_APPROX, "
                    "which runs Ward in a SimHash-projected Euclidean space).");
            }
        case LinkageMethod::AVERAGE:
            return AgglomerativeClustering::cluster<ObjectsType, Policy, LinkageMethod::AVERAGE>(
                objects, use_memory_mapping, verbose, n_threads);
        case LinkageMethod::COMPLETE:
            return AgglomerativeClustering::cluster<ObjectsType, Policy, LinkageMethod::COMPLETE>(
                objects, use_memory_mapping, verbose, n_threads);
        case LinkageMethod::SINGLE:
            return AgglomerativeClustering::cluster<ObjectsType, Policy, LinkageMethod::SINGLE>(
                objects, use_memory_mapping, verbose, n_threads);
        case LinkageMethod::WPGMA:
            return AgglomerativeClustering::cluster<ObjectsType, Policy, LinkageMethod::WPGMA>(
                objects, use_memory_mapping, verbose, n_threads);
        case LinkageMethod::MEDIAN:
            if constexpr (Metric == DistanceMetric::EUCLIDEAN) {
                return AgglomerativeClustering::cluster<ObjectsType, Policy, LinkageMethod::MEDIAN>(
                    objects, use_memory_mapping, verbose, n_threads);
            } else {
                throw std::invalid_argument("Median linkage strictly requires Euclidean distance.");
            }
        case LinkageMethod::CENTROID:
            if constexpr (Metric == DistanceMetric::EUCLIDEAN) {
                return AgglomerativeClustering::cluster<ObjectsType, Policy, LinkageMethod::CENTROID>(
                    objects, use_memory_mapping, verbose, n_threads);
            } else {
                throw std::invalid_argument("Centroid linkage strictly requires Euclidean distance.");
            }
        default:
            throw std::invalid_argument("Unknown LinkageMethod");
    }
}

/** @brief The metric and the linkage chosen at run time; objects are the columns. */
template <typename ObjectsType>
Eigen::MatrixXd dispatch_metric(const ObjectsType& objects, LinkageMethod method, DistanceMetric metric,
                                bool use_memory_mapping, bool verbose, int n_threads) {
    std::vector<MergeStep> merges;
    switch (metric) {
        case DistanceMetric::EUCLIDEAN:
            merges = dispatch_linkage<ObjectsType, DistanceMetric::EUCLIDEAN>(
                objects, method, use_memory_mapping, verbose, n_threads);
            break;
        case DistanceMetric::CORRELATION:
            merges = dispatch_linkage<ObjectsType, DistanceMetric::CORRELATION>(
                objects, method, use_memory_mapping, verbose, n_threads);
            break;
        case DistanceMetric::MANHATTAN:
            merges = dispatch_linkage<ObjectsType, DistanceMetric::MANHATTAN>(
                objects, method, use_memory_mapping, verbose, n_threads);
            break;
        case DistanceMetric::CORRELATION_LSH_FILTER:
            merges = dispatch_linkage<ObjectsType, DistanceMetric::CORRELATION_LSH_FILTER>(
                objects, method, use_memory_mapping, verbose, n_threads);
            break;
        case DistanceMetric::CORRELATION_LSH_APPROX:
            merges = dispatch_linkage<ObjectsType, DistanceMetric::CORRELATION_LSH_APPROX>(
                objects, method, use_memory_mapping, verbose, n_threads);
            break;
        default:
            throw std::invalid_argument("Unknown DistanceMetric");
    }
    return merge_steps_to_linkage(merges);
}

} // namespace detail

/**
 * @brief Hierarchical agglomerative clustering of the rows of a matrix.
 *
 * @details The rows are the objects, as in R and Python. The engine reads each object as a
 *          contiguous column, so the data are copied once into their transpose (p x n): the
 *          reads stay contiguous and the sums run in the order of the engine, which gives
 *          the same heights on the three surfaces.
 *
 * @param data               Data matrix (n objects x p features).
 * @param method             Linkage criterion.
 * @param metric             Distance metric (default: EUCLIDEAN).
 * @param use_memory_mapping Keep the distance matrix of the matrix-based engines in a
 *                           memory-mapped file (default: false).
 * @param verbose            Print the backend's allocation line (default: false).
 * @param n_threads          Thread budget of the distance loops; the library's default
 *                           budget unless given.
 *
 * @return The (n-1) x 4 linkage matrix (see merge_steps_to_linkage()).
 *
 * @throws std::invalid_argument for a linkage that the metric does not allow.
 */
inline Eigen::MatrixXd agglomerative_cluster(const Eigen::Ref<const Eigen::MatrixXd>& data,
                                             LinkageMethod method,
                                             DistanceMetric metric = DistanceMetric::EUCLIDEAN,
                                             bool use_memory_mapping = false,
                                             bool verbose = false,
                                             int n_threads = ::trex::utils::openmp::get_num_threads()) {
    const Eigen::MatrixXd objects = data.transpose();
    return detail::dispatch_metric(objects, method, metric, use_memory_mapping, verbose, n_threads);
}

/**
 * @brief Hierarchical agglomerative clustering of the rows of a memory-mapped matrix.
 *
 * @details The file is read through a lazy transpose, so it is never copied, and the
 *          distance matrix of the matrix-based engines is memory-mapped as well. A file
 *          opened ReadOnly is accepted, because the clustering writes nothing.
 *
 * @param data      Memory-mapped data matrix (n objects x p features).
 * @param method    Linkage criterion.
 * @param metric    Distance metric (default: EUCLIDEAN).
 * @param verbose   Print the backend's allocation line (default: false).
 * @param n_threads Thread budget of the distance loops; the library's default budget
 *                  unless given.
 *
 * @return The (n-1) x 4 linkage matrix.
 *
 * @throws std::invalid_argument for a linkage that the metric does not allow.
 * @throws std::runtime_error for a closed matrix.
 */
inline Eigen::MatrixXd agglomerative_cluster(const ::trex::utils::memmap::MemoryMappedMatrix<double>& data,
                                             LinkageMethod method,
                                             DistanceMetric metric = DistanceMetric::EUCLIDEAN,
                                             bool verbose = false,
                                             int n_threads = ::trex::utils::openmp::get_num_threads()) {
    const auto view = data.get_map();
    const auto objects = view.transpose();
    return detail::dispatch_metric(objects, method, metric, /*use_memory_mapping=*/true, verbose, n_threads);
}

} // namespace trex::ml_methods::clustering::hierarchical::agglomerative

#endif // ML_METHODS_CLUSTERING_HC_AGGLOMERATIVE_CLUSTER_HPP
