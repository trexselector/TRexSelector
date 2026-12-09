// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "rcpp_mem_holders.h"
#include "rcpp_trex_warnings.h"
#include "rcpp_trex_biobank_screening.h"
#include "rcpp_trex_selector.h"
#include <utils/memmap/memory_mapped_matrix.hpp>

using namespace Rcpp;

extern void validate_core_solver_type(const TRexControl& params);
extern void fill_screening_fields(const Rcpp::List& control, TRexScreeningControl& params);

/**
 * @brief Parses the list of trex_biobank_screening_control() into a TRexBiobankScreeningControl: the
 *        accepted range of the FDR estimate, the fields of the screening and those of trex_control().
 *        The target of the fallback selector is the argument tFDR of the selector.
 */
TRexBiobankScreeningControl parse_biobank_screen_parameter(const Rcpp::List& control) {
    TRexBiobankScreeningControl params;
    check_control_fields(control, {"lower_bound_FDR", "upper_bound_FDR", "use_bootstrap_ci", "R_boot",
        "ci_grid_step", "screening_method", "corr_coef", "rho_thresh_da", "n_blocks"},
        "trex_biobank_screening_control", true);
    fill_base_fields(control, params, {});
    fill_screening_fields(control, params);
    if (control.containsElementNamed("lower_bound_FDR")) {
        params.lower_bound_FDR = control["lower_bound_FDR"];
    }
    if (control.containsElementNamed("upper_bound_FDR")) {
        params.upper_bound_FDR = control["upper_bound_FDR"];
    }
    // The base part is shared by the T-Rex+Screening runs and the T-Rex fallback
    validate_core_solver_type(params);
    return params;
}

// ==============================================================================

//' @title Create RTRexBiobankScreeningSelector 1D
//' @noRd
// [[Rcpp::export]]
XPtr<RTRexBiobankScreeningSelector> trex_biobank_screening_1d_create(
    Rcpp::NumericMatrix X,
    Rcpp::NumericVector y,
    double tFDR,
    Rcpp::List biobank_control_list,
    int seed,
    bool verbose
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        const TRexBiobankScreeningControl control = parse_biobank_screen_parameter(biobank_control_list);
        // Pin X and y until the finalizer has run: the base destructor writes the
        // de-normalized X back through the stored map (GC order is unspecified).
        return XPtr<RTRexBiobankScreeningSelector>(new RTRexBiobankScreeningSelector(
            X_map, y_map, tFDR, control, seed, verbose),
                                                   true, R_NilValue, Rcpp::List::create(X, y));
    });
}

/**
 * @brief Eigen::Map of the response matrix Y, without a copy.
 *
 * The selector only reads Y, so a memory-mapped file serves in "READ_ONLY"
 * and in "READ_WRITE" mode.
 *
 * @param Y R double matrix (in memory) or mmap_matrix (the handle of a
 *          memory-mapped file).
 *
 * @return Eigen::Map of the R matrix or of the memory-mapped file.
 */
static Eigen::Map<Eigen::MatrixXd> response_map_of(SEXP Y) {
    if (Rf_inherits(Y, "mmap_matrix")) {
        XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> ptr(Y);
        return ptr->get_reader_map();
    }
    if (!Rf_isMatrix(Y) || TYPEOF(Y) != REALSXP) {
        stop("Y must be a double matrix or an mmap_matrix.");
    }
    return {REAL(Y), Rf_nrows(Y), Rf_ncols(Y)};
}

//' @title Create RTRexBiobankScreeningSelector 2D
//' @noRd
// [[Rcpp::export]]
XPtr<RTRexBiobankScreeningSelector> trex_biobank_screening_2d_create(
    Rcpp::NumericMatrix X,
    SEXP Y,
    double tFDR,
    Rcpp::List biobank_control_list,
    int seed,
    bool verbose
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
        Eigen::Map<Eigen::MatrixXd> Y_map = response_map_of(Y);
        const TRexBiobankScreeningControl control = parse_biobank_screen_parameter(biobank_control_list);
        // Pin X and Y until the finalizer has run (see above).
        return XPtr<RTRexBiobankScreeningSelector>(new RTRexBiobankScreeningSelector(
            X_map, Y_map, tFDR, control, seed, verbose),
                                                   true, R_NilValue, Rcpp::List::create(X, hold_if_mmap(Y)));
    });
}

// ==============================================================================
// Memory-mapped X: the file is bound directly (never read into RAM). The
// screening's inner selectors normalize it in place per screening call and
// restore it ("READ_WRITE"), except under scaling mode NONE ("READ_ONLY" serves).
// ==============================================================================

//' @noRd
// [[Rcpp::export]]
XPtr<RTRexBiobankScreeningSelector> trex_biobank_screening_1d_mmap_create(
    XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> X_ptr, // NOLINT(performance-unnecessary-value-param)
    Rcpp::NumericVector y,
    double tFDR,
    Rcpp::List biobank_control_list,
    int seed,
    bool verbose
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        const TRexBiobankScreeningControl control = parse_biobank_screen_parameter(biobank_control_list);
        // Pin the mmap holder and y until the finalizer has run.
        return XPtr<RTRexBiobankScreeningSelector>(new RTRexBiobankScreeningSelector(
            mapped_design_for(*X_ptr, control), y_map, tFDR, control, seed, verbose),
                                                   true, R_NilValue, Rcpp::List::create(hold_mmap(X_ptr), y));
    });
}

//' @noRd
// [[Rcpp::export]]
XPtr<RTRexBiobankScreeningSelector> trex_biobank_screening_2d_mmap_create(
    XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> X_ptr, // NOLINT(performance-unnecessary-value-param)
    SEXP Y,
    double tFDR,
    Rcpp::List biobank_control_list,
    int seed,
    bool verbose
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::MatrixXd> Y_map = response_map_of(Y);
        const TRexBiobankScreeningControl control = parse_biobank_screen_parameter(biobank_control_list);
        // Pin the mmap holder and Y until the finalizer has run.
        return XPtr<RTRexBiobankScreeningSelector>(
            new RTRexBiobankScreeningSelector(mapped_design_for(*X_ptr, control), Y_map, tFDR, control, seed, verbose),
            true, R_NilValue, Rcpp::List::create(hold_mmap(X_ptr), hold_if_mmap(Y)));
    });
}

// ==============================================================================

// Helper to convert std::vector<std::size_t> to 1-based R IntegerVector
IntegerVector convert_indices_1based(const std::vector<std::size_t>& cpp_indices) {
    IntegerVector r_indices(cpp_indices.size());
    for (std::size_t i = 0; i < cpp_indices.size(); ++i) {
        r_indices[i] = cpp_indices[i] + 1; // 1-based indexing for R
    }
    return r_indices;
}

// Build the canonical per-phenotype record (a 9-field named list). This is the
// single source of truth for the biobank result shape: the 1-D getter returns
// one such record, and the 2-D getter returns a plain list of them. Keeping the
// record identical across both paths mirrors the Python binding, which hands
// back one TRexBiobankScreeningResult (1-D) or a list of them (matrix).
List biobank_result_to_record(const TRexBiobankScreeningResult& res) {
    List out = List::create(
        Named("phenotype_index") = res.phenotype_index + 1, // 1-based for R
        Named("selected_indices") = convert_indices_1based(res.selected_indices),
        Named("estimated_FDR") = res.estimated_FDR,
        Named("method_used") = res.method_used,
        Named("estimated_FDR_ordinary") = res.estimated_FDR_ordinary,
        Named("estimated_FDR_bootstrap") = res.estimated_FDR_bootstrap,
        Named("selected_indices_ordinary") = convert_indices_1based(res.selected_indices_ordinary),
        Named("selected_indices_bootstrap") = convert_indices_1based(res.selected_indices_bootstrap),
        Named("fallback_used") = res.fallback_used
    );
    out.attr("class") = CharacterVector::create("TRexBiobankScreeningResult", "trex_record");
    return out;
}

//' @title The statistics of biobank records, as get_statistics() of C++ computes them
//' @noRd
// [[Rcpp::export]]
List trex_biobank_screening_get_statistics(XPtr<RTRexBiobankScreeningSelector> r_ptr, // NOLINT
                                           List records) {
    // The records of R hold 1-based indices
    auto zero_based = [](const IntegerVector& v) {
        std::vector<std::size_t> out(static_cast<std::size_t>(v.size()));
        for (R_xlen_t i = 0; i < v.size(); ++i) {
            out[static_cast<std::size_t>(i)] = static_cast<std::size_t>(v[i] - 1);
        }
        return out;
    };
    std::vector<TRexBiobankScreeningResult> results(static_cast<std::size_t>(records.size()));
    for (R_xlen_t i = 0; i < records.size(); ++i) {
        const List r = records[i];
        TRexBiobankScreeningResult& res = results[static_cast<std::size_t>(i)];
        res.phenotype_index = static_cast<std::size_t>(as<int>(r["phenotype_index"]) - 1);
        res.selected_indices = zero_based(r["selected_indices"]);
        res.estimated_FDR = as<double>(r["estimated_FDR"]);
        res.method_used = as<std::string>(r["method_used"]);
        res.estimated_FDR_ordinary = as<double>(r["estimated_FDR_ordinary"]);
        res.estimated_FDR_bootstrap = as<double>(r["estimated_FDR_bootstrap"]);
        res.selected_indices_ordinary = zero_based(r["selected_indices_ordinary"]);
        res.selected_indices_bootstrap = zero_based(r["selected_indices_bootstrap"]);
        res.fallback_used = as<bool>(r["fallback_used"]);
    }
    const TRexBiobankScreeningStatistics s = r_ptr->get()->get_statistics(results);
    List out = List::create(
        Named("num_phenotypes") = static_cast<int>(s.num_phenotypes),
        Named("num_ordinary_used") = static_cast<int>(s.num_ordinary_used),
        Named("num_bootstrap_used") = static_cast<int>(s.num_bootstrap_used),
        Named("num_trex_used") = static_cast<int>(s.num_trex_used),
        Named("avg_estimated_FDR") = s.avg_estimated_FDR,
        Named("avg_num_selected") = s.avg_num_selected
    );
    out.attr("class") = CharacterVector::create("TRexBiobankScreeningStatistics", "trex_record");
    return out;
}

//' @title Screen Single Phenotype
//' @noRd
// [[Rcpp::export]]
List trex_biobank_screening_screen_phenotype(XPtr<RTRexBiobankScreeningSelector> r_ptr) {
    return trex_r::with_library_warnings([&]() {
        return biobank_result_to_record(r_ptr->get()->screen_phenotype());
    });
}

//' @title Screen Multiple Phenotypes
//' @noRd
// [[Rcpp::export]]
List trex_biobank_screening_screen_phenotypes(XPtr<RTRexBiobankScreeningSelector> r_ptr) {
    return trex_r::with_library_warnings([&]() {
        auto results = r_ptr->get()->screen_phenotypes();
        std::size_t n = results.size();

        // A plain list of per-phenotype records: res[[i]] has the same shape as the
        // 1-D return. The former struct-of-arrays layout ($statistics data.frame +
        // parallel index lists) is dropped; every field it carried now lives inside
        // each record, so no information is lost and the shape matches Python's
        // list[TRexBiobankScreeningResult].
        List out(n);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = biobank_result_to_record(results[i]);
        }
        return out;
    });
}