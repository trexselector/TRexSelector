// ========================================================================================
// rcpp_clustering.cpp - Rcpp bindings for hierarchical agglomerative clustering
// ========================================================================================
/*
 * Note on Roxygen Documentation:
 * All functions exported via Rcpp in this file are documented using standard Roxygen tags
 * but strictly include the `@noRd` tag. These are internal C++ bindings that are wrapped
 * by user-friendly R6 classes and R functions in the package namespace. Generating `.Rd`
 * manuals for these endpoints would clutter the public API.
 */
 //

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <stdexcept>

// Pull in the agglomerative clustering types and dispatcher
#include "ml_methods/clustering/hierarchical/agglomerative/agglomerative_types.hpp"
#include "ml_methods/clustering/hierarchical/agglomerative/agglomerative_dispatcher.hpp"
#include "ml_methods/clustering/hierarchical/agglomerative/dendrogram_utils.hpp"
#include "ml_methods/clustering/hierarchical/agglomerative/distance_policy.hpp"
#include "ml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp"

// Memory-mapped matrix support
#include <utils/memmap/memory_mapped_matrix.hpp>

// The bridge of the warnings and the progress lines
#include "rcpp_trex_warnings.h"

// ========================================================================================

using namespace Rcpp;
using namespace trex::ml_methods::clustering::hierarchical::agglomerative;

//' @title Rcpp Agglomerative Clustering
//'
//' @description Perform agglomerative clustering
//'
//' @param data Matrix of shape (N, Features).
//' @param method_idx Linkage method index (0=Ward, 1=Average, 2=Complete, 3=Single, 4=WPGMA,
//'                      5=Median, 6=Centroid)
//' @param metric_idx Distance metric index (0=Euclid, 1=Corr, 2=Manhattan, 3=CorrLSHF, 4=CorrLSHA)
//' @param use_mmap Boolean flag for memory mapping
//' @param verbose Print the backend's allocation line
//'
//' @return A linkage matrix
//'
//' @noRd
// [[Rcpp::export]]
NumericMatrix rcpp_agglomerative_cluster(
    const Eigen::Map<Eigen::MatrixXd>& data,
    int method_idx,
    int metric_idx,
    bool use_mmap = false,
    bool verbose = false,
    int n_threads = 1) {

    // The library clusters the rows (observations, as hclust does). It copies the data once into
    // the contiguous transpose its engine reads, so the heights equal those of Python and C++.
    const Eigen::MatrixXd res = trex_r::with_library_warnings([&]() {
        return agglomerative_cluster(data, static_cast<LinkageMethod>(method_idx),
                                     static_cast<DistanceMetric>(metric_idx), use_mmap, verbose, n_threads);
    });
    return wrap(res);
}


//' @title Rcpp Agglomerative Clustering (memory-mapped input)
//'
//' @description Perform agglomerative clustering on a memory-mapped input matrix.
//'              The intermediate distance storage is also disk-backed (use_mmap = true).
//'
//' @param data_ptr XPtr to a MemoryMappedMatrix<double> of shape (N, Features).
//' @param method_idx Linkage method index (0=Ward, 1=Average, 2=Complete, 3=Single, 4=WPGMA,
//'                      5=Median, 6=Centroid)
//' @param metric_idx Distance metric index (0=Euclid, 1=Corr, 2=Manhattan, 3=CorrLSHF, 4=CorrLSHA)
//' @param verbose Print the backend's allocation line
//'
//' @return A linkage matrix
//'
//' @noRd
// [[Rcpp::export]]
NumericMatrix rcpp_agglomerative_cluster_mmap(
    XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> data_ptr,
    int method_idx,
    int metric_idx,
    bool verbose = false,
    int n_threads = 1) {

    // The file is read through a lazy transpose (no copy), and the distances are memory-mapped too.
    // A file opened READ_ONLY is accepted, because the clustering never writes.
    const trex::utils::memmap::MemoryMappedMatrix<double>& mmap = *data_ptr;
    const Eigen::MatrixXd res = trex_r::with_library_warnings([&]() {
        return agglomerative_cluster(mmap, static_cast<LinkageMethod>(method_idx),
                                     static_cast<DistanceMetric>(metric_idx), verbose, n_threads);
    });
    return wrap(res);
}


//' @title Rcpp Cut Tree
//'
//' @description Cut a linkage matrix into flat clusters
//'
//' @param linkage Linkage matrix from agglomerative_cluster
//' @param num_orig_objs Original number of rows in dataset
//' @param num_clusters Desired number of flat clusters
//'
//' @return Integer vector of cluster indices
//'
//' @noRd
// [[Rcpp::export]]
IntegerVector rcpp_cut_tree(
    const Eigen::Map<Eigen::MatrixXd>& linkage,
    int num_orig_objs,
    int num_clusters) {

    const auto clusters = cut_tree(linkage, num_orig_objs, num_clusters);

    IntegerVector out(clusters.size());
    for (int i = 0; i < static_cast<int>(clusters.size()); ++i) {
        out[i] = static_cast<int>(clusters[i]);
    }

    return out;
}

//' @title Cut a linkage matrix at a height
//'
//' @param linkage The linkage matrix, with cluster ids counted from 0.
//' @param num_orig_objs Number of clustered objects.
//' @param height The largest merge distance that is kept.
//'
//' @return The cluster label of each object, counted from 0.
//'
//' @noRd
// [[Rcpp::export]]
IntegerVector rcpp_cut_tree_by_height(
    const Eigen::Map<Eigen::MatrixXd>& linkage,
    int num_orig_objs,
    double height) {

    const auto clusters = cut_tree_by_height(linkage, num_orig_objs, height);

    IntegerVector out(clusters.size());
    for (int i = 0; i < static_cast<int>(clusters.size()); ++i) {
        out[i] = static_cast<int>(clusters[i]);
    }

    return out;
}
