// =============================================================================
// rcpp_trex_screening.cpp - Rcpp bindings for TRexScreeningSelector
// =============================================================================

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "rcpp_mem_holders.h"
#include "rcpp_checked_numbers.h"
#include "rcpp_option_strings.h"
#include "rcpp_trex_warnings.h"
#include "rcpp_trex_screening.h"

using namespace Rcpp;
using namespace trex::trex_selector_methods::ad::trex_screening;
using namespace trex::trex_selector_methods::ad::trex_core;


/**
 * @brief Fills the fields of the screening into a control: bootstrap iterations, confidence
 *        thresholds, the variant of the screening and the parameters of the dependency-aware
 *        variants. The biobank screening reads them from its list as well.
 *
 * @param control List of parameters passed from R.
 * @param params  The control that is filled.
 */
void fill_screening_fields(const Rcpp::List& control, TRexScreeningControl& params) {

    if (control.containsElementNamed("use_bootstrap_ci")) {
        params.use_bootstrap_ci = control["use_bootstrap_ci"];
    }
    if (control.containsElementNamed("R_boot")) {
        // Checked before the conversion: a negative count would wrap around.
        const int R_boot = control["R_boot"];
        if (R_boot < 2) {
            Rcpp::stop("trex_screening_control: R_boot must be >= 2. Got: " + std::to_string(R_boot));
        }
        params.R_boot = static_cast<std::size_t>(R_boot);
    }
    if (control.containsElementNamed("ci_grid_step")) {
        params.ci_grid_step = control["ci_grid_step"];
    }

    if (control.containsElementNamed("screening_method")) {
        const std::string method_written = Rcpp::as<std::string>(control["screening_method"]);
        std::string method = trex_r::option_upper(method_written);
        if (method == "TREX") {
            params.screening_method = ScreeningMethod::TREX;
        } else if (method == "TREX_DA_AR1") {
            params.screening_method = ScreeningMethod::TREX_DA_AR1;
        } else if (method == "TREX_DA_EQUI") {
            params.screening_method = ScreeningMethod::TREX_DA_EQUI;
        } else if (method == "TREX_DA_BLOCK_EQUI") {
            params.screening_method = ScreeningMethod::TREX_DA_BLOCK_EQUI;
        } else if (method == "TREX_DA_NN") {
            params.screening_method = ScreeningMethod::TREX_DA_NN;
        } else {
            Rcpp::stop(trex_r::option_text(
                "trex_screening_control", "screening_method",
                R"("TREX", "TREX_DA_AR1", "TREX_DA_EQUI", "TREX_DA_BLOCK_EQUI", "TREX_DA_NN")", method_written));
        }
    }

    if (control.containsElementNamed("corr_coef")) {
        params.corr_coef = control["corr_coef"];
    }
    if (control.containsElementNamed("rho_thresh_da")) {
        params.rho_thresh_da = control["rho_thresh_da"];
    }
    if (control.containsElementNamed("n_blocks")) {
        // A count is checked before its conversion. Its range is the matter of the library
        params.n_blocks = trex_r::checked_count(Rcpp::as<double>(control["n_blocks"]),
                                                "trex_screening_control: n_blocks");
    }
}

/**
 * @brief Parses the list of trex_screening_control() into a TRexScreeningControl: the fields of
 *        the screening and those of trex_control().
 */
TRexScreeningControl parse_screen_parameter(const Rcpp::List& control) {
    TRexScreeningControl params;
    check_control_fields(control, {"use_bootstrap_ci", "R_boot", "ci_grid_step", "screening_method", "corr_coef",
        "rho_thresh_da", "n_blocks"}, "trex_screening_control", true);
    fill_base_fields(control, params, {});
    fill_screening_fields(control, params);
    return params;
}



//' @title Create RTRexScreeningSelector
//'
//' @details Instantiates a T-Rex+Screening selector object.
//'
//' @param X Design matrix (n x p).
//' @param y Response vector (n).
//' @param screening_control_list The list of trex_screening_control().
//'
//' @return XPtr to RTRexScreeningSelector instance.
//'
//' @noRd
//'
// [[Rcpp::export]]
XPtr<RTRexScreeningSelector> trex_screening_create(
    Rcpp::NumericMatrix X,
    Rcpp::NumericVector y,
    Rcpp::List screening_control_list
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        TRexScreeningControl screen_control = parse_screen_parameter(screening_control_list);
        // Pin X and y until the finalizer has run: the base destructor writes the
        // de-normalized X back through the stored map (GC order is unspecified).
        return XPtr<RTRexScreeningSelector>(new RTRexScreeningSelector(X_map, y_map, screen_control),
                                            true, R_NilValue, Rcpp::List::create(X, y));
    });
}



//' @title Create RTRexScreeningSelector from mmap
//'
//' @details Instantiates a T-Rex+Screening selector object using a memory-mapped design matrix
//'
//' @param X_ptr Pointer to MemoryMappedMatrix for the design matrix.
//' @param y Response vector (n).
//' @param screening_control_list The list of trex_screening_control().
//'
//' @noRd
//'
// [[Rcpp::export]]
XPtr<RTRexScreeningSelector> trex_screening_mmap_create(
    XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> X_ptr,
    Rcpp::NumericVector y,
    Rcpp::List screening_control_list
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        TRexScreeningControl screen_control = parse_screen_parameter(screening_control_list);
        // Pin the mmap holder and y until the finalizer has run (see above).
        return XPtr<RTRexScreeningSelector>(new RTRexScreeningSelector(mapped_design_for(*X_ptr, screen_control),
                                            y_map, screen_control),
                                            true, R_NilValue, Rcpp::List::create(hold_mmap(X_ptr), y));
    });
}



//' @title Run RTRexScreeningSelector
//'
//' @details Executes the selection procedure of the T-Rex+Screening selector.
//'
//' @param r_ptr Pointer to the RTRexScreeningSelector instance
//'
//' @noRd
//'
// [[Rcpp::export]]
void trex_screening_select(XPtr<RTRexScreeningSelector> r_ptr) {
    trex_r::with_library_warnings([&]() {
        r_ptr->select();
    });
}



//' @title Get estimated_FDR
//' @noRd
// [[Rcpp::export]]
double trex_screening_get_estimated_fdr(XPtr<RTRexScreeningSelector> r_ptr) {
    return r_ptr->get()->get_result().estimated_FDR;
}

//' @title Get used_bootstrap
//' @noRd
// [[Rcpp::export]]
bool trex_screening_get_used_bootstrap(XPtr<RTRexScreeningSelector> r_ptr) {
    return r_ptr->get()->get_result().bootstrap_used;
}

//' @title Get confidence_level
//' @noRd
// [[Rcpp::export]]
double trex_screening_get_confidence_level(XPtr<RTRexScreeningSelector> r_ptr) {
    return r_ptr->get()->get_result().confidence_level;
}

//' @title Get estimated_correlation
//' @noRd
// [[Rcpp::export]]
double trex_screening_get_estimated_correlation(XPtr<RTRexScreeningSelector> r_ptr) {
    return r_ptr->get()->get_result().corr_coef_used;
}

//' @title Get beta_mat
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd trex_screening_get_beta_mat(XPtr<RTRexScreeningSelector> r_ptr) {
    return r_ptr->get()->get_result().avg_beta;
}

//' @title Get dummy_betas
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd trex_screening_get_dummy_betas(XPtr<RTRexScreeningSelector> r_ptr) {
    return r_ptr->get()->get_result().dummy_betas;
}

//' @title Get Selected Indices
//'
//' @details Retrieves the indices of the selected variables from the T-Rex+Screening selector.
//'
//' @param r_ptr Pointer to the RTRexScreeningSelector instance.
//'
//' @noRd
//'
// [[Rcpp::export]]
IntegerVector trex_screening_get_selected_indices(XPtr<RTRexScreeningSelector> r_ptr) {
    const auto& indices = r_ptr->get()->get_selected_indices();
    IntegerVector r_indices(indices.size());
    for (size_t i = 0; i < indices.size(); ++i) {
        r_indices[i] = indices[i] + 1; // 1-based indexing for R
    }
    return r_indices;
}
