// =============================================================================
// rcpp_trex_spca.cpp - Rcpp bindings for TRexSPCASelector
// =============================================================================

// [[Rcpp::plugins(cpp20)]]
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "rcpp_trex_spca.h"
#include <utils/memmap/memory_mapped_matrix.hpp>
#include <utils/logging/logger.hpp>

using namespace Rcpp;
using namespace trex::trex_selector_methods::ad::trex_spca;

namespace tg = trex::trex_selector_methods::ad::trex_gvs;

/*
 * Note on Roxygen Documentation:
 * All functions exported via Rcpp in this file use @noRd. They are internal
 * C++ bindings wrapped by the TRexSPCASelector R6 class.
 */

// =============================================================================

// The fields of the grouped selection, from rcpp_trex_gvs.cpp
extern void fill_gvs_fields(const Rcpp::List& control, tg::TRexGVSControl& params);

/**
 * @brief Parses the list of trex_spca_control() into a TRexSPCAControl: the assembly of the loadings,
 *        the fields of trex_gvs_control() and those of trex_control(). lambda2 and tenet_aug_use_lars
 *        of the list are those of the T-Rex+GVS runs, so the base part keeps its own.
 */
TRexSPCAControl parse_spca_control(const Rcpp::List& control) {
    TRexSPCAControl params;
    check_control_fields(control, {"spca_mode", "lambda2_ridge_loadings", "gvs_type", "corr_max", "hc_linkage",
        "lambda2", "lambda2_method", "en_solver_type", "tenet_aug_use_lars", "prior_groups", "group_labels",
        "cv_n_folds", "cv_n_lambda", "cv_n_lambda1", "cv_n_lambda2", "cv_dfmax_ratio", "cv_seed"},
        "trex_spca_control", true);
    fill_base_fields(control, params, {"lambda2", "tenet_aug_use_lars"});
    fill_gvs_fields(control, params);

    if (control.containsElementNamed("spca_mode")) {
        std::string mode_str = control["spca_mode"];
        if (mode_str == "ACTIVE_SET") {
            params.spca_mode = SPCAMode::ACTIVE_SET;
        } else if (mode_str == "THRESHOLDED") {
            params.spca_mode = SPCAMode::THRESHOLDED;
        } else {
            Rcpp::stop("Unknown SPCAMode: '" + mode_str +
                       "'. Use 'ACTIVE_SET' or 'THRESHOLDED'.");
        }
    }
    if (control.containsElementNamed("lambda2_ridge_loadings")) {
        params.lambda2_ridge_loadings = control["lambda2_ridge_loadings"];
    }
    return params;
}


// ==============================================================================
// Shared body of the in-memory and the memory-mapped entry points: the
// selector centers X in place through the map during select() and restores
// it on return.
// ==============================================================================
static Rcpp::List spca_select_on_map(
    Eigen::Map<Eigen::MatrixXd>& X_map,
    int M,
    double tFDR,
    const Rcpp::List& spca_ctrl_list,
    int seed,
    bool verbose
) {
    const TRexSPCAControl spca_control = parse_spca_control(spca_ctrl_list);
    // The R6 class warns on lambda2 = 0 in R, so the line of the library stays off here
    trex::utils::logging::ScopedWarningsOff quiet(spca_control.lambda2 == 0.0);
    TRexSPCASelector spca(X_map, static_cast<Eigen::Index>(M), tFDR, spca_control, seed, verbose);
    quiet.restore();
    const TRexSPCAResult& res = spca.select();   // wrapped once below, not copied here

    // Convert active sets to R-friendly 1-based integer vectors
    Rcpp::List active_sets_r(static_cast<R_xlen_t>(M));
    for (int m = 0; m < M; ++m) {
        const auto& as_cpp = res.active_sets[static_cast<std::size_t>(m)];
        Rcpp::IntegerVector as_r(static_cast<R_xlen_t>(as_cpp.size()));
        for (std::size_t i = 0; i < as_cpp.size(); ++i) {
            as_r[static_cast<R_xlen_t>(i)] =
                static_cast<int>(as_cpp[i]) + 1; // 0-based → 1-based
        }
        active_sets_r[m] = as_r;
    }

    return Rcpp::List::create(
        Rcpp::Named("Z")            = res.Z,
        Rcpp::Named("V")            = res.V,
        Rcpp::Named("active_sets")  = active_sets_r,
        Rcpp::Named("adjusted_explained_variance")   = res.adjusted_explained_variance,
        Rcpp::Named("cumulative_explained_variance") = res.cumulative_explained_variance
    );
}

//' @title Run the T-Rex sparse PCA selection
//'
//' @description The ordinary PCA of the centered X, one T-Rex+GVS run with the
//'   elastic net per component, and the assembly of the sparse loadings.
//'
//' @param X Design matrix (n x p). Centered in place and restored on return.
//' @param M Number of sparse principal components, 1 to min(n, p).
//' @param tFDR Target FDR level of each component, between 0 and 1.
//' @param spca_ctrl_list The list of trex_spca_control().
//' @param seed Random seed. A negative value gives a run that is not reproducible.
//' @param verbose Whether to print one line per component.
//'
//' @return Named list:
//'   \itemize{
//'     \item \code{Z} Scores of the sparse components (n x M).
//'     \item \code{V} Sparse loadings (p x M).
//'     \item \code{active_sets} List of M integer vectors (1-based indices).
//'     \item \code{adjusted_explained_variance} Adjusted explained variance per component (length M).
//'     \item \code{cumulative_explained_variance} Cumulative adjusted explained variance as a fraction of
//'       the total variance (length M).
//'   }
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_spca_select(
    Rcpp::NumericMatrix X,
    int M,
    double tFDR,
    Rcpp::List spca_ctrl_list,
    int seed,
    bool verbose
) {
    // Zero-copy view over the R buffer (X is REALSXP by contract — the R6 layer
    // enforces double storage, so no silent integer→double copy happens here).
    // No prot slot needed: the TRexSPCASelector object lives and dies within this call,
    // so its map never outlives X.
    Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
    return spca_select_on_map(X_map, M, tFDR, spca_ctrl_list, seed, verbose);
}

//' @title Sparse PCA selection on a MemoryMappedMatrix (zero-copy)
//'
//' @description The file is centered in place during the selection and
//'   restored on return ("READ_WRITE" mapping required). Before, the R6 class
//'   read the whole file into RAM through as.matrix().
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_spca_select_mmap(
    Rcpp::XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> X_ptr, // NOLINT(performance-unnecessary-value-param)
    int M,
    double tFDR,
    Rcpp::List spca_ctrl_list,
    int seed,
    bool verbose
) {
    // The selector centers the design in every run, whatever the scaling mode.
    if (X_ptr->mode() == trex::utils::memmap::AccessMode::READ_ONLY) {
        Rcpp::stop("TRexSPCASelector centers the design in place and restores it on return, "
                   "so an mmap_matrix must be open in \"READ_WRITE\" mode.");
    }
    auto X_map = X_ptr->get_map();
    return spca_select_on_map(X_map, M, tFDR, spca_ctrl_list, seed, verbose);
}
