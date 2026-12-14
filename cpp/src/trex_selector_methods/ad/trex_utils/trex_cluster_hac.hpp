// ===================================================================================
// trex_cluster_hac.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_UTILS_TREX_CLUSTER_HAC_HPP
#define TREX_SELECTOR_METHODS_UTILS_TREX_CLUSTER_HAC_HPP
// ===================================================================================
/**
 * @file trex_cluster_hac.hpp
 *
 * @brief Shared correlation-HAC cluster discovery for the T-Rex selectors.
 *
 * @details
 *  The HAC-dependent half of the shared cluster-dummy machinery (see
 *  trex_cluster_dummies.hpp for the Eigen-only draw/Cholesky/stream part):
 *  agglomerative clustering on the 1 - |corr| distance with the configured
 *  linkage, and the dendrogram cut into disjoint variable clusters. Kept in
 *  its own header so the DummyGenerator can consume the draw machinery
 *  without dragging the agglomerative backend into the base T-Rex
 *  translation units.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <stdexcept>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// Hierarchical clustering
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_dispatcher.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_types.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/dendrogram_utils.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/distance_policy.hpp>

// ===================================================================================

// Embedded into namespace trex::trex_selector_methods::ad::utils::cluster_dummies
// (same namespace as trex_cluster_dummies.hpp — one logical component).
namespace trex::trex_selector_methods::ad::utils::cluster_dummies {

// Local namespace alias
namespace hac = trex::ml_methods::clustering::hierarchical::agglomerative;


/**
 * @brief The name under which a selector reports the linkage of its
 *        clustering: "single", "complete", "average" or "wpgma", and
 *        "unknown" for a linkage the correlation clustering does not take.
 */
inline const char* linkage_name(hac::LinkageMethod linkage) noexcept {
    switch (linkage) {
        case hac::LinkageMethod::SINGLE:   return "single";
        case hac::LinkageMethod::COMPLETE: return "complete";
        case hac::LinkageMethod::AVERAGE:  return "average";
        case hac::LinkageMethod::WPGMA:    return "wpgma";
        default:                           return "unknown";
    }
}


/**
 * @brief Run agglomerative clustering on the 1 - |corr| distance.
 *
 * @param X       Working design matrix (columns = variables; centered so the
 *                correlation distance is valid).
 * @param linkage Linkage method (Single / Complete / Average / WPGMA).
 * @param verbose Progress output of the clustering backend.
 *
 * @return Full merge sequence (dendrogram).
 *
 * @throws std::logic_error on an unsupported linkage method, which the selectors refuse at construction.
 */
inline std::vector<hac::MergeStep> run_corr_hac(
    Eigen::Map<Eigen::MatrixXd>& X,
    hac::LinkageMethod linkage,
    bool verbose)
{
    using MapType = Eigen::Map<Eigen::MatrixXd>;
    using CorrDist = hac::DistancePolicy<MapType, hac::DistanceMetric::CORRELATION>;

    switch (linkage) {
        case hac::LinkageMethod::SINGLE:
            return hac::AgglomerativeClustering::cluster<
                MapType, CorrDist, hac::LinkageMethod::SINGLE>(X, /*use_memory_mapping=*/false, verbose);
        case hac::LinkageMethod::COMPLETE:
            return hac::AgglomerativeClustering::cluster<
                MapType, CorrDist, hac::LinkageMethod::COMPLETE>(X, /*use_memory_mapping=*/false, verbose);
        case hac::LinkageMethod::AVERAGE:
            return hac::AgglomerativeClustering::cluster<
                MapType, CorrDist, hac::LinkageMethod::AVERAGE>(X, /*use_memory_mapping=*/false, verbose);
        case hac::LinkageMethod::WPGMA:
            return hac::AgglomerativeClustering::cluster<
                MapType, CorrDist, hac::LinkageMethod::WPGMA>(X, /*use_memory_mapping=*/false, verbose);
        default:
            throw std::logic_error(
                "T-Rex selector (dummy clustering): hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA.");
    }
}


/**
 * @brief Cut the dendrogram at height 1 - corr_max and group the variables.
 *
 * @param merges   Merge sequence from `run_corr_hac()`.
 * @param p        Number of variables.
 * @param corr_max Maximum allowed cross-cluster |corr|; cut height 1 - corr_max.
 *
 * @return clusters_list (per-cluster 0-based column indices).
 */
inline std::vector<std::vector<Eigen::Index>> clusters_from_hac(
    const std::vector<hac::MergeStep>& merges,
    std::size_t p,
    double corr_max)
{
    const double height = 1.0 - corr_max;
    auto labels = hac::DendrogramUtils::cut_tree_by_height(
        merges, static_cast<Eigen::Index>(p), height);
    return hac::DendrogramUtils::group_indices_by_label(labels);
}

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::utils::cluster_dummies */
// ===================================================================================
#endif /* End of TREX_SELECTOR_METHODS_UTILS_TREX_CLUSTER_HAC_HPP */
