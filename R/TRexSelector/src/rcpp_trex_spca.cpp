// =============================================================================
// rcpp_trex_spca.cpp - Rcpp bindings for TRexSPCASelector
// =============================================================================

// [[Rcpp::plugins(cpp20)]]
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "rcpp_mem_holders.h"
#include "rcpp_option_strings.h"
#include "rcpp_trex_spca.h"
#include "rcpp_trex_warnings.h"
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
 * @brief Parses the list of trex_spca_control() into a TRexSPCAControl: the number of components, the
 *        assembly of the loadings, the fields of trex_gvs_control() and those of trex_control().
 *        lambda2 and tenet_aug_use_lars of the list are those of the T-Rex+GVS runs, so the base part
 *        keeps its own.
 */
TRexSPCAControl parse_spca_control(const Rcpp::List& control) {
    TRexSPCAControl params;
    check_control_fields(control, {"M", "spca_mode", "lambda2_ridge_loadings", "gvs_type", "corr_max", "hc_linkage",
        "lambda2", "lambda2_method", "tenet_aug_use_lars", "prior_groups", "group_labels",
        "cv_n_folds", "cv_n_lambda", "cv_n_lambda1", "cv_n_lambda2", "cv_dfmax_ratio", "cv_seed"},
        "trex_spca_control", true);
    fill_base_fields(control, params, {"lambda2", "tenet_aug_use_lars"});
    fill_gvs_fields(control, params);

    if (control.containsElementNamed("spca_mode")) {
        const std::string mode_str_written = Rcpp::as<std::string>(control["spca_mode"]);
        std::string mode_str = trex_r::option_upper(mode_str_written);
        if (mode_str == "ACTIVE_SET") {
            params.spca_mode = SPCAMode::ACTIVE_SET;
        } else if (mode_str == "THRESHOLDED") {
            params.spca_mode = SPCAMode::THRESHOLDED;
        } else {
            Rcpp::stop(trex_r::option_text("trex_spca_control", "spca_mode",
                                           R"("ACTIVE_SET", "THRESHOLDED")", mode_str_written));
        }
    }
    if (control.containsElementNamed("lambda2_ridge_loadings")) {
        params.lambda2_ridge_loadings = control["lambda2_ridge_loadings"];
    }
    if (control.containsElementNamed("M")) {
        params.M = static_cast<Eigen::Index>(Rcpp::as<double>(control["M"]));
    }
    return params;
}


//' @title Create a TRexSPCASelector
//'
//' @description Builds the C++ selector, which checks the control and the design. X is read and not
//'   changed here. It is centered in place during the selection and restored on return.
//'
//' @param X Design matrix (n x p).
//' @param spca_ctrl_list The list of trex_spca_control().
//'
//' @noRd
// [[Rcpp::export]]
Rcpp::XPtr<RTRexSPCASelector> trex_spca_create(
    Rcpp::NumericMatrix X,
    Rcpp::List spca_ctrl_list
) {
    return trex_r::with_library_warnings([&]() {
        // Zero-copy view over the R buffer (X is REALSXP by contract: the R6 layer enforces double
        // storage, so no silent integer to double copy happens here).
        Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
        const TRexSPCAControl spca_control = parse_spca_control(spca_ctrl_list);
        // The prot slot pins X until the finalizer has run: the destructor of the selector gives a
        // centered X back through the stored map (the order of the finalizers is unspecified).
        return writer_xptr<RTRexSPCASelector>(new RTRexSPCASelector(X_map, spca_control), Rcpp::List::create(X));
    });
}

//' @title Create a TRexSPCASelector from a MemoryMappedMatrix (zero-copy)
//'
//' @description The file is centered in place during the selection and restored on return, so it
//'   must be open in "READ_WRITE" mode.
//' @noRd
// [[Rcpp::export]]
Rcpp::XPtr<RTRexSPCASelector> trex_spca_mmap_create(
    Rcpp::XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> X_ptr, // NOLINT(performance-unnecessary-value-param)
    Rcpp::List spca_ctrl_list
) {
    return trex_r::with_library_warnings([&]() {
        // The selector centers the design in every run, whatever the scaling mode.
        if (X_ptr->mode() == trex::utils::memmap::AccessMode::READ_ONLY) {
            Rcpp::stop("TRexSPCASelector: X must be opened in the mode \"READ_WRITE\", because the selector "
                       "centers the design in place and restores it on return.");
        }
        const TRexSPCAControl spca_control = parse_spca_control(spca_ctrl_list);
        // Pin the mmap holder until the finalizer has run (see above).
        return writer_xptr<RTRexSPCASelector>(new RTRexSPCASelector(X_ptr->get_map(), spca_control),
                                              Rcpp::List::create(hold_mmap(X_ptr)));
    });
}

//' @title Whether select() can still run
//' @noRd
// [[Rcpp::export]]
bool trex_spca_can_select(Rcpp::XPtr<RTRexSPCASelector> r_ptr) { // NOLINT(performance-unnecessary-value-param)
    return r_ptr->get()->can_select();
}

//' @title Run the T-Rex sparse PCA selection
//'
//' @description The ordinary PCA of the centered X, one T-Rex+GVS run with the
//'   elastic net per component, and the assembly of the sparse loadings. A selector runs once.
//'
//' @param r_ptr The selector of trex_spca_create() or trex_spca_mmap_create().
//'
//' @return Named list:
//'   \itemize{
//'     \item \code{Z} Scores of the sparse components (n x M).
//'     \item \code{V} Sparse loadings (p x M).
//'     \item \code{active_sets} List of M integer vectors (1-based indices).
//'     \item \code{adjusted_explained_variance} Adjusted explained variance per component (length M).
//'     \item \code{cumulative_explained_variance} Cumulative adjusted explained variance as a fraction of
//'       the total variance (length M).
//'     \item \code{mean_FDP_hat} Mean of the FDP estimate of the selection of each component over the K
//'       random experiments (length M).
//'     \item \code{sd_FDP_hat} Standard error of the FDP estimate of each component with respect to the
//'       K random experiments (length M).
//'   }
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_spca_select(Rcpp::XPtr<RTRexSPCASelector> r_ptr) { // NOLINT(performance-unnecessary-value-param)
    return trex_r::with_library_warnings([&]() {
        const TRexSPCAResult& res = r_ptr->get()->select();   // wrapped once below, not copied here

        // Convert active sets to R-friendly 1-based integer vectors
        const auto M = static_cast<R_xlen_t>(res.active_sets.size());
        Rcpp::List active_sets_r(M);
        for (R_xlen_t m = 0; m < M; ++m) {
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
            Rcpp::Named("cumulative_explained_variance") = res.cumulative_explained_variance,
            Rcpp::Named("mean_FDP_hat") = res.mean_FDP_hat,
            Rcpp::Named("sd_FDP_hat")   = res.sd_FDP_hat
        );
    });
}
