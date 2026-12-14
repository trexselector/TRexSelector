// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "rcpp_mem_holders.h"
#include "rcpp_option_strings.h"
#include "rcpp_trex_warnings.h"
#include "rcpp_checked_numbers.h"
#include <algorithm>
#include "rcpp_trex_da.h"

using namespace Rcpp;
using namespace trex::trex_selector_methods::ad::trex_core;
using namespace trex::trex_selector_methods::ad::trex_da;


/**
 * @brief Parses the list of trex_da_control() into a TRexDAControl: the dependency-aware
 *        fields, such as da_method (BT, AR1, EQUI, NN, PRIOR_GROUPS), and the fields of trex_control().
 *
 * @param control List of parameters passed from R.
 * @return Populated TRexDAControl instance.
 */
TRexDAControl parse_da_parameter(const Rcpp::List& control) {
    TRexDAControl params;
    check_control_fields(control, {"da_method", "corr_coef", "rho_thresh_da", "hc_linkage", "hc_grid_length",
        "prior_groups", "bt_selection_mode"}, "trex_da_control", true);
    fill_base_fields(control, params, {});

    if (control.containsElementNamed("da_method")) {
        const std::string method_written = Rcpp::as<std::string>(control["da_method"]);
        std::string method = trex_r::option_upper(method_written);
        if (method == "BT") params.da_method = DAMethod::BT;
        else if (method == "AR1") params.da_method = DAMethod::AR1;
        else if (method == "EQUI") params.da_method = DAMethod::EQUI;
        else if (method == "NN") params.da_method = DAMethod::NN;
        else if (method == "PRIOR_GROUPS") params.da_method = DAMethod::PRIOR_GROUPS;
        else Rcpp::stop(trex_r::option_text("trex_da_control", "da_method",
                                            R"("BT", "AR1", "EQUI", "NN", "PRIOR_GROUPS")", method_written));
    }

    if (control.containsElementNamed("bt_selection_mode")) {
        std::string mode = control["bt_selection_mode"];
        if (mode == "FeasibleOnly") params.bt_selection_mode = BTSelectionMode::FeasibleOnly;
        else if (mode == "RFaithful") params.bt_selection_mode = BTSelectionMode::RFaithful;
        else
            Rcpp::stop(trex_r::option_text("trex_da_control", "bt_selection_mode",
                                           R"("FeasibleOnly", "RFaithful")", mode));
    }

    if (control.containsElementNamed("corr_coef")) params.corr_coef = control["corr_coef"];
    if (control.containsElementNamed("rho_thresh_da")) params.rho_thresh_da = control["rho_thresh_da"];

    if (control.containsElementNamed("hc_grid_length")) {
        // Checked before the conversion: -1 would become the largest count there is
        params.hc_grid_length =
            trex_r::checked_count(Rcpp::as<double>(control["hc_grid_length"]), "trex_da_control: hc_grid_length");
    }

    if (control.containsElementNamed("hc_linkage")) {
        params.hc_linkage = parse_hc_linkage(Rcpp::as<std::string>(control["hc_linkage"]),
                                             "trex_da_control");
    }

    // Prior-groups constraints: a list of integer label vectors, each of
    // length p. When supplied, the core routes through setup_da_prior_groups(),
    // the da_method field is ignored, and hierarchical sub-clustering runs
    // within the finest common refinement of the supplied levels. Labels are
    // matched by equality (and must be non-negative), so the 1-based labels
    // natural to R need no adjustment.
    if (control.containsElementNamed("prior_groups") &&
        !Rf_isNull(control["prior_groups"])) {
        Rcpp::List levels = control["prior_groups"];
        params.prior_groups.reserve(static_cast<std::size_t>(levels.size()));
        for (R_xlen_t l = 0; l < levels.size(); ++l) {
            Rcpp::IntegerVector labels = levels[l];
            std::vector<Eigen::Index> level_labels;
            level_labels.reserve(static_cast<std::size_t>(labels.size()));
            for (R_xlen_t j = 0; j < labels.size(); ++j) {
                level_labels.push_back(static_cast<Eigen::Index>(labels[j]));
            }
            params.prior_groups.push_back(std::move(level_labels));
        }
    }

    return params;
}

//' @title Create TRexDASelector
//' @noRd
// [[Rcpp::export]]
XPtr<RTRexDASelector> trex_da_create(
    Rcpp::NumericMatrix X,
    Rcpp::NumericVector y,
    Rcpp::List da_control_list
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        TRexDAControl da_control = parse_da_parameter(da_control_list);
        // Pin X and y until the finalizer has run: the base destructor writes the
        // de-normalized X back through the stored map (GC order is unspecified).
        return XPtr<RTRexDASelector>(new RTRexDASelector(X_map, y_map, da_control),
                                     true, R_NilValue, Rcpp::List::create(X, y));
    });
}

//' @title Create TRexDASelector from mmap
//' @noRd
// [[Rcpp::export]]
XPtr<RTRexDASelector> trex_da_mmap_create(
    XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> X_ptr,
    Rcpp::NumericVector y,
    Rcpp::List da_control_list
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        TRexDAControl da_control = parse_da_parameter(da_control_list);
        // Pin the mmap holder and y until the finalizer has run (see above).
        return XPtr<RTRexDASelector>(new RTRexDASelector(mapped_design_for(*X_ptr, da_control), y_map, da_control),
                                     true, R_NilValue, Rcpp::List::create(hold_mmap(X_ptr), y));
    });
}

//' @title Run TRexDASelector
//' @noRd
// [[Rcpp::export]]
void trex_da_select(XPtr<RTRexDASelector> r_ptr) {
    trex_r::with_library_warnings([&]() {
        r_ptr->select();
    });
}

// =========================================================================================
// Getters
// =========================================================================================

//' @title Cast DA pointer to Base pointer
//' @noRd

// ==============================================================================
// A vector of R x (T_stop x p) matrices as one R array T_stop x p x R, filled
// once from the const references (a by-value std::vector return would copy
// every matrix, Rcpp::wrap into a list and simplify2array() in R twice more).
// ==============================================================================
static Rcpp::NumericVector da_array_from_matrices(const std::vector<Eigen::MatrixXd>& mats) {
    const R_xlen_t R = static_cast<R_xlen_t>(mats.size());
    if (R == 0) { return Rcpp::NumericVector(0); }
    const R_xlen_t T = static_cast<R_xlen_t>(mats[0].rows());
    const R_xlen_t P = static_cast<R_xlen_t>(mats[0].cols());
    Rcpp::NumericVector arr(Rcpp::Dimension(T, P, R));
    double* out = arr.begin();
    for (R_xlen_t r = 0; r < R; ++r) {
        const Eigen::MatrixXd& m = mats[static_cast<std::size_t>(r)];
        if (m.rows() != T || m.cols() != P) {
            Rcpp::stop("TRexDASelector: the result matrices differ in their dimensions.");
        }
        std::copy(m.data(), m.data() + static_cast<std::ptrdiff_t>(T * P), out + r * T * P);
    }
    return arr;
}

// [[Rcpp::export]]
XPtr<RTRexSelector> trex_da_to_base_ptr(XPtr<RTRexDASelector> r_ptr) {
    RTRexSelector* base_ptr = static_cast<RTRexSelector*>(r_ptr.get());
    // Non-owning view; the owning XPtr is pinned in the protection slot so the
    // object outlives every base-pointer handle.
    return XPtr<RTRexSelector>(base_ptr, false, R_NilValue, r_ptr);
}

//' @title Get DA Rho Threshold
//' @noRd
// [[Rcpp::export]]
double trex_da_get_rho_thresh(XPtr<RTRexDASelector> r_ptr) {
    return r_ptr->get()->get_result().rho_thresh;
}

//' @title Get DA Rho Grid
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd trex_da_get_rho_grid(XPtr<RTRexDASelector> r_ptr) {
    return r_ptr->get()->get_result().rho_grid;
}

//' @title Get DA Method String
//' @noRd
// [[Rcpp::export]]
std::string trex_da_get_method_string(XPtr<RTRexDASelector> r_ptr) {
    DAMethod m = r_ptr->get()->get_result().da_method_used;
    if (m == DAMethod::BT) return "BT";
    if (m == DAMethod::AR1) return "AR1";
    if (m == DAMethod::EQUI) return "EQUI";
    if (m == DAMethod::NN) return "NN";
    if (m == DAMethod::PRIOR_GROUPS) return "PRIOR_GROUPS";
    return "UNKNOWN";
}

//' @title Get DA Cor Coef
//' @noRd
// [[Rcpp::export]]
double trex_da_get_cor_coef(XPtr<RTRexDASelector> r_ptr) {
    return r_ptr->get()->get_result().corr_coef_used;
}

//' @title Get DA FDP Hat Array BT
//' @noRd
// [[Rcpp::export]]
Rcpp::NumericVector trex_da_get_fdp_hat_array_bt(XPtr<RTRexDASelector> r_ptr) {
    return da_array_from_matrices(r_ptr->get()->get_result().FDP_hat_array_bt);
}

//' @title Get DA Phi Array BT
//' @noRd
// [[Rcpp::export]]
Rcpp::NumericVector trex_da_get_phi_array_bt(XPtr<RTRexDASelector> r_ptr) {
    return da_array_from_matrices(r_ptr->get()->get_result().Phi_array_bt);
}

//' @title Get DA R Array BT
//' @noRd
// [[Rcpp::export]]
Rcpp::NumericVector trex_da_get_r_array_bt(XPtr<RTRexDASelector> r_ptr) {
    return da_array_from_matrices(r_ptr->get()->get_result().R_array_bt);
}
