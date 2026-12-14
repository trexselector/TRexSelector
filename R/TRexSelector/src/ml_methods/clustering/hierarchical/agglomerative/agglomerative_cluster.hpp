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

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_dispatcher.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_types.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/dendrogram_utils.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/distance_policy.hpp>
#include <utils/fp_classify/fp_classify.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>
#include <utils/number_text.hpp>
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
 * @throws std::invalid_argument if the matrix does not have 4 columns, or if an id (columns 0 and 1) or a
 *         size (column 3) is no whole number within 2^53.
 */
inline std::vector<MergeStep> linkage_to_merge_steps(const Eigen::Ref<const Eigen::MatrixXd>& linkage) {
    if (linkage.cols() != 4) {
        throw std::invalid_argument(
            "cut_tree: the linkage matrix must have 4 columns. Got: " + std::to_string(linkage.cols()));
    }
    // A cast of a fraction cuts it, and the cast of NaN or of a value beyond the range is undefined
    const auto whole = [&linkage](Eigen::Index i, Eigen::Index col) {
        const double value = linkage(i, col);
        const std::string what = "cut_tree: merge " + std::to_string(i) +
            (col == 3 ? " records the cluster size " : " refers to cluster id ") + ::trex::utils::text::number(value);
        if (!(::trex::utils::fp_classify::isfinite(value) && value == std::floor(value))) {
            throw std::invalid_argument(what + ", which is no whole number." + DendrogramUtils::kCountNote);
        }
        if (std::fabs(value) > 9007199254740992.0) {
            throw std::invalid_argument(what + ", which is out of range." + DendrogramUtils::kCountNote);
        }
        return static_cast<Eigen::Index>(value);
    };
    std::vector<MergeStep> merges(static_cast<std::size_t>(linkage.rows()));
    for (Eigen::Index i = 0; i < linkage.rows(); ++i) {
        MergeStep& step = merges[static_cast<std::size_t>(i)];
        step.cluster1         = whole(i, 0);
        step.cluster2         = whole(i, 1);
        step.distance         = linkage(i, 2);
        step.new_cluster_size = whole(i, 3);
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
                    "agglomerative_cluster: the linkage WARD needs the metric EUCLIDEAN or CORRELATION_LSH_APPROX, "
                    "which runs Ward in a SimHash-projected Euclidean space.");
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
                throw std::invalid_argument("agglomerative_cluster: the linkage MEDIAN needs the metric EUCLIDEAN.");
            }
        case LinkageMethod::CENTROID:
            if constexpr (Metric == DistanceMetric::EUCLIDEAN) {
                return AgglomerativeClustering::cluster<ObjectsType, Policy, LinkageMethod::CENTROID>(
                    objects, use_memory_mapping, verbose, n_threads);
            } else {
                throw std::invalid_argument("agglomerative_cluster: the linkage CENTROID needs the metric EUCLIDEAN.");
            }
        default:
            throw std::invalid_argument("agglomerative_cluster: unknown linkage method. Got: " +
                                        std::to_string(static_cast<int>(method)));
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
            throw std::invalid_argument("agglomerative_cluster: unknown distance metric. Got: " +
                                        std::to_string(static_cast<int>(metric)));
    }
    return merge_steps_to_linkage(merges);
}

/**
 * @brief Check the data of agglomerative_cluster() in the coordinates of the caller: a row is an object and
 *        a column one of its features. The engines cluster columns and would name the transposed positions.
 * @throws std::invalid_argument for fewer than 2 objects and for an entry that is not finite.
 */
template <typename MatrixType>
void check_objects(const MatrixType& data) {
    if (data.rows() < 2) {
        throw std::invalid_argument(
            "agglomerative_cluster: the number of rows of data, the objects to cluster, must be >= 2. Got: "
            + std::to_string(data.rows()));
    }
    // Column by column, as the data are stored, with the bit-based test of the engines. The entry that is
    // named is the first one in the order of the rows
    Eigen::Index bad_row = data.rows();
    Eigen::Index bad_col = 0;
    for (Eigen::Index j = 0; j < data.cols(); ++j) {
        for (Eigen::Index i = 0; i < bad_row; ++i) {
            if (!::trex::utils::fp_classify::isfinite(static_cast<double>(data(i, j)))) {
                bad_row = i;
                bad_col = j;
                break;
            }
        }
    }
    if (bad_row == data.rows()) return;
    throw std::invalid_argument(
        "agglomerative_cluster: data(" + std::to_string(bad_row) + ", " + std::to_string(bad_col)
        + ") is not finite (NaN or Inf; 0-based indices). The rows of data are the objects and the columns "
        "their features. Clean the data first.");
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
 * @throws std::invalid_argument for a linkage that the metric does not allow, for fewer than 2 objects and
 *         for an entry of data that is not finite, named by its row (object) and its column (feature).
 */
inline Eigen::MatrixXd agglomerative_cluster(const Eigen::Ref<const Eigen::MatrixXd>& data,
                                             LinkageMethod method,
                                             DistanceMetric metric = DistanceMetric::EUCLIDEAN,
                                             bool use_memory_mapping = false,
                                             bool verbose = false,
                                             int n_threads = ::trex::utils::openmp::get_num_threads()) {
    detail::check_objects(data);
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
 * @throws std::logic_error for a closed matrix.
 */
inline Eigen::MatrixXd agglomerative_cluster(const ::trex::utils::memmap::MemoryMappedMatrix<double>& data,
                                             LinkageMethod method,
                                             DistanceMetric metric = DistanceMetric::EUCLIDEAN,
                                             bool verbose = false,
                                             int n_threads = ::trex::utils::openmp::get_num_threads()) {
    const auto view = data.get_map();
    detail::check_objects(view);
    const auto objects = view.transpose();
    return detail::dispatch_metric(objects, method, metric, /*use_memory_mapping=*/true, verbose, n_threads);
}

/**
 * @brief Cut the linkage matrix of agglomerative_cluster() into a given number of clusters.
 *
 * @param linkage The (n-1) x 4 linkage matrix.
 * @param n_objects Number of clustered objects, n.
 * @param n_clusters Number of clusters, 1 to n.
 *
 * @return The cluster label (0 to n_clusters - 1) of each object.
 *
 * @throws std::invalid_argument for a linkage matrix that is malformed, among them one whose size column
 *         does not fit n_objects, and for a number of clusters outside 1 to n.
 */
inline std::vector<Eigen::Index> cut_tree(const Eigen::Ref<const Eigen::MatrixXd>& linkage,
                                          Eigen::Index n_objects, Eigen::Index n_clusters) {
    return DendrogramUtils::cut_tree(linkage_to_merge_steps(linkage), n_objects, n_clusters);
}

/**
 * @brief Cut the linkage matrix of agglomerative_cluster() at a height: the merges up to this distance
 *        are kept, and the ones above it are severed.
 *
 * @param linkage The (n-1) x 4 linkage matrix, with merge distances that do not decrease.
 * @param n_objects Number of clustered objects, n.
 * @param height The largest merge distance that is kept, on the scale of the third column of linkage.
 *
 * @return The cluster label of each object, counted from 0.
 *
 * @throws std::invalid_argument for a linkage matrix that is malformed, among them one whose size column
 *         does not fit n_objects, or whose merge distances decrease.
 */
inline std::vector<Eigen::Index> cut_tree_by_height(const Eigen::Ref<const Eigen::MatrixXd>& linkage,
                                                    Eigen::Index n_objects, double height) {
    return DendrogramUtils::cut_tree_by_height(linkage_to_merge_steps(linkage), n_objects, height);
}

} // namespace trex::ml_methods::clustering::hierarchical::agglomerative

#endif // ML_METHODS_CLUSTERING_HC_AGGLOMERATIVE_CLUSTER_HPP
