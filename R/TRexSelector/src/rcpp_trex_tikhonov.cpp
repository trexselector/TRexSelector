// =========================================================================================
// rcpp_trex_tikhonov.cpp - Rcpp bindings for the TRexTikhonovSelector class.
// =========================================================================================

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "rcpp_mem_holders.h"
#include "rcpp_option_strings.h"
#include "rcpp_trex_warnings.h"
#include "rcpp_trex_tikhonov.h"
#include "rcpp_trex_gvs.h"

// std includes
#include <string>
#include <utility>
#include <vector>

// project includes
#include <trex_selector_methods/ad/trex_tikhonov/tik_lambda2_power_rule.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>

// =========================================================================================

using namespace Rcpp;

// =========================================================================================

/**
 * @brief Convert an R matrix (dense numeric or dgCMatrix) to Eigen sparse.
 *
 * Accepting both spares the package a hard dependency on the Matrix
 * package: dense inputs are converted via sparseView().
 */
static Eigen::SparseMatrix<double> as_sparse_matrix(SEXP m) {
    if (Rf_isS4(m)) {
        return Rcpp::as<Eigen::SparseMatrix<double>>(m);
    }
    const Eigen::MatrixXd dense = Rcpp::as<Eigen::MatrixXd>(m);
    return dense.sparseView();
}


/**
 * @brief Parses the list of trex_tikhonov_control() into a TRexTikhonovControl: the fields of the
 *        Tikhonov selector and those of trex_control(). lambda2 of the list is the weight of the
 *        penalty, which the selector reads, so the base part keeps its own.
 */
TRexTikhonovControl parse_tikhonov_parameter(const Rcpp::List& control) {
    TRexTikhonovControl params;
    check_control_fields(control, {"tikhonov_K", "penalty_structure", "lambda2", "lambda2_method", "cv_n_folds",
        "cv_n_lambda", "cv_n_lambda1", "cv_n_lambda2", "cv_dfmax_ratio", "cv_seed", "pilot_grid", "pilot_K", "pilot_T",
        "pilot_dummy_multiplier", "pilot_knee_tolerance", "pilot_statistic", "pilot_group_fraction",
        "pilot_shared_dummies", "cluster_dummies", "prior_groups", "corr_max", "hc_linkage"}, "trex_tikhonov_control",
        true);
    fill_base_fields(control, params, {"lambda2"});

    if (control.containsElementNamed("tikhonov_K") &&
        !Rf_isNull(control["tikhonov_K"])) {
        params.tikhonov_K = as_sparse_matrix(control["tikhonov_K"]);
    }

    if (control.containsElementNamed("penalty_structure")) {
        const std::string ps_written = Rcpp::as<std::string>(control["penalty_structure"]);
        std::string ps = trex_r::option_upper(ps_written);
        if (ps == "SPARSE_GENERAL") {
            params.penalty_structure = TikhonovPenaltyStructure::SPARSE_GENERAL;
        } else if (ps == "GROUP_CENTERING") {
            params.penalty_structure = TikhonovPenaltyStructure::GROUP_CENTERING;
        } else {
            Rcpp::stop(trex_r::option_text("trex_tikhonov_control", "penalty_structure",
                                           R"("SPARSE_GENERAL", "GROUP_CENTERING")", ps_written));
        }
    }

    if (control.containsElementNamed("lambda2")) {
        params.lambda2 = control["lambda2"];
    }

    if (control.containsElementNamed("lambda2_method")) {
        const std::string method_str_written = Rcpp::as<std::string>(control["lambda2_method"]);
        std::string method_str = trex_r::option_upper(method_str_written);
        if (method_str == "CV_1SE_IEN_CCD") {
            params.lambda2_method = TikhonovLambda2Method::CV_1SE_IEN_CCD;
        } else if (method_str == "CV_MIN_IEN_CCD") {
            params.lambda2_method = TikhonovLambda2Method::CV_MIN_IEN_CCD;
        } else if (method_str == "CV_1SE_TIK_SVD") {
            params.lambda2_method = TikhonovLambda2Method::CV_1SE_TIK_SVD;
        } else if (method_str == "CV_MIN_TIK_SVD") {
            params.lambda2_method = TikhonovLambda2Method::CV_MIN_TIK_SVD;
        } else if (method_str == "PILOT_KNEE") {
            params.lambda2_method = TikhonovLambda2Method::PILOT_KNEE;
        } else {
            Rcpp::stop(trex_r::option_text(
                "trex_tikhonov_control", "lambda2_method",
                R"("PILOT_KNEE", "CV_1SE_IEN_CCD", "CV_MIN_IEN_CCD", "CV_1SE_TIK_SVD", "CV_MIN_TIK_SVD")",
                method_str_written));
        }
    }

    if (control.containsElementNamed("cv_n_folds")) {
        params.cv_n_folds = Rcpp::as<int>(control["cv_n_folds"]);
    }
    if (control.containsElementNamed("cv_n_lambda")) {
        params.cv_n_lambda =
            static_cast<Eigen::Index>(Rcpp::as<int>(control["cv_n_lambda"]));
    }
    if (control.containsElementNamed("cv_n_lambda1")) {
        params.cv_n_lambda1 =
            static_cast<Eigen::Index>(Rcpp::as<int>(control["cv_n_lambda1"]));
    }
    if (control.containsElementNamed("cv_n_lambda2")) {
        params.cv_n_lambda2 =
            static_cast<Eigen::Index>(Rcpp::as<int>(control["cv_n_lambda2"]));
    }
    if (control.containsElementNamed("cv_dfmax_ratio")) {
        params.cv_dfmax_ratio = Rcpp::as<double>(control["cv_dfmax_ratio"]);
    }
    if (control.containsElementNamed("cv_seed")) {
        params.cv_seed = Rcpp::as<int>(control["cv_seed"]);
    }

    // ---- Pilot rule (PILOT_KNEE) --------------------------------------------
    // Negative counts would wrap through size_t; refuse them here (the C++
    // constructor gates the rest: pilot_K >= 2, pilot_T >= 1, ...).
    auto as_count = [&](const char* name) -> std::size_t {
        const int v = Rcpp::as<int>(control[name]);
        if (v < 0) {
            Rcpp::stop("trex_tikhonov_control: " + std::string(name) + " must be >= 0. Got: " +
                       std::to_string(v));
        }
        return static_cast<std::size_t>(v);
    };
    if (control.containsElementNamed("pilot_grid") &&
        !Rf_isNull(control["pilot_grid"])) {
        params.pilot_grid = Rcpp::as<std::vector<double>>(control["pilot_grid"]);
    }
    if (control.containsElementNamed("pilot_K")) {
        params.pilot_K = as_count("pilot_K");
    }
    if (control.containsElementNamed("pilot_T")) {
        params.pilot_T = as_count("pilot_T");
    }
    if (control.containsElementNamed("pilot_dummy_multiplier")) {
        params.pilot_dummy_multiplier = as_count("pilot_dummy_multiplier");
    }
    if (control.containsElementNamed("pilot_knee_tolerance")) {
        params.pilot_knee_tolerance =
            Rcpp::as<double>(control["pilot_knee_tolerance"]);
    }
    if (control.containsElementNamed("pilot_statistic")) {
        const std::string stat_written = Rcpp::as<std::string>(control["pilot_statistic"]);
        std::string stat = trex_r::option_upper(stat_written);
        if (stat == "MAJORITY") {
            params.pilot_statistic = PilotStatistic::MAJORITY;
        } else if (stat == "CALIBRATED") {
            params.pilot_statistic = PilotStatistic::CALIBRATED;
        } else if (stat == "GROUP_MAJORITY") {
            params.pilot_statistic = PilotStatistic::GROUP_MAJORITY;
        } else {
            Rcpp::stop(trex_r::option_text("trex_tikhonov_control", "pilot_statistic",
                                           R"("MAJORITY", "CALIBRATED", "GROUP_MAJORITY")", stat_written));
        }
    }
    if (control.containsElementNamed("pilot_group_fraction")) {
        params.pilot_group_fraction =
            Rcpp::as<double>(control["pilot_group_fraction"]);
    }
    if (control.containsElementNamed("pilot_shared_dummies")) {
        params.pilot_shared_dummies =
            Rcpp::as<bool>(control["pilot_shared_dummies"]);
    }

    if (control.containsElementNamed("cluster_dummies")) {
        params.cluster_dummies = Rcpp::as<bool>(control["cluster_dummies"]);
    }

    // 1-based R group IDs -> 0-based C++ cluster IDs (GVS convention).
    if (control.containsElementNamed("prior_groups") &&
        !Rf_isNull(control["prior_groups"])) {
        IntegerVector r_groups = control["prior_groups"];
        params.prior_groups = std::vector<Eigen::Index>(r_groups.size());
        for (int i = 0; i < r_groups.size(); ++i) {
            params.prior_groups[i] = r_groups[i] - 1;
        }
    }

    if (control.containsElementNamed("corr_max")) {
        params.corr_max = control["corr_max"];
    }

    if (control.containsElementNamed("hc_linkage")) {
        params.hc_linkage = parse_hc_linkage(Rcpp::as<std::string>(control["hc_linkage"]),
                                             "trex_tikhonov_control");
    }

    return params;
}


// =========================================================================================
// Exports
// =========================================================================================

// The parser of trex_gvs_control(), from rcpp_trex_gvs.cpp
extern TRexGVSControl parse_gvs_parameter(const Rcpp::List& control);

// Shared tuner-diagnostics converter from rcpp_trex_gvs.cpp
extern Rcpp::List lambda2_cv_diagnostics_to_list(
    const trex::ml_methods::model_selection::Lambda2CVDiagnostics& d);


/** @brief A G x T table of numbers (vector of per-grid-point rows) as an R matrix. */
template <typename T>
static Rcpp::NumericMatrix rows_to_matrix(const std::vector<std::vector<T>>& rows) {
    const int G = static_cast<int>(rows.size());
    const int Tn = (G > 0) ? static_cast<int>(rows[0].size()) : 0;
    Rcpp::NumericMatrix m(G, Tn);
    for (int g = 0; g < G; ++g) {
        for (int t = 0; t < Tn; ++t) {
            m(g, t) = static_cast<double>(rows[static_cast<std::size_t>(g)]
                                               [static_cast<std::size_t>(t)]);
        }
    }
    return m;
}

/** @brief A G x T count table as an integer matrix of R: a count is std::size_t in C++. */
static Rcpp::IntegerMatrix count_rows_to_matrix(const std::vector<std::vector<std::size_t>>& rows) {
    const int G = static_cast<int>(rows.size());
    const int Tn = (G > 0) ? static_cast<int>(rows[0].size()) : 0;
    Rcpp::IntegerMatrix m(G, Tn);
    for (int g = 0; g < G; ++g) {
        for (int t = 0; t < Tn; ++t) {
            m(g, t) = static_cast<int>(rows[static_cast<std::size_t>(g)][static_cast<std::size_t>(t)]);
        }
    }
    return m;
}


//' @title Create TRexTikhonovSelector
//' @noRd
// [[Rcpp::export]]
XPtr<RTRexTikhonovSelector> trex_tikhonov_create(
    Rcpp::NumericMatrix X,
    Rcpp::NumericVector y,
    Rcpp::List tikhonov_control_list
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        const TRexTikhonovControl tik_control = parse_tikhonov_parameter(tikhonov_control_list);
        // Pin X and y until the finalizer has run: the base destructor writes the
        // de-normalized X back through the stored map (GC order is unspecified).
        return XPtr<RTRexTikhonovSelector>(
            new RTRexTikhonovSelector(X_map, y_map, tik_control),
            true, R_NilValue, Rcpp::List::create(X, y));
    });
}


//' @title Create TRexTikhonovSelector from MemoryMappedMatrix
//' @noRd
// [[Rcpp::export]]
XPtr<RTRexTikhonovSelector> trex_tikhonov_mmap_create(
    XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> X_ptr,
    Rcpp::NumericVector y,
    Rcpp::List tikhonov_control_list
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        const TRexTikhonovControl tik_control = parse_tikhonov_parameter(tikhonov_control_list);
        // Pin the mmap holder and y until the finalizer has run (see above).
        return XPtr<RTRexTikhonovSelector>(
            new RTRexTikhonovSelector(mapped_design_for(*X_ptr, tik_control), y_map, tik_control),
            true, R_NilValue, Rcpp::List::create(hold_mmap(X_ptr), y));
    });
}


//' @title Run TRexTikhonovSelector
//' @noRd
// [[Rcpp::export]]
void trex_tikhonov_select(XPtr<RTRexTikhonovSelector> r_ptr) {
    trex_r::with_library_warnings([&]() {
        r_ptr->select();
    });
}


//' @title Get the lambda_2 the last run used
//' @noRd
// [[Rcpp::export]]
double trex_tikhonov_get_lambda2_used(XPtr<RTRexTikhonovSelector> r_ptr) {
    return r_ptr->get()->get_lambda2_used();
}


//' @title Get the lambda_2 tuner diagnostics
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_tikhonov_get_lambda2_cv_diagnostics(
    XPtr<RTRexTikhonovSelector> r_ptr) {
    return lambda2_cv_diagnostics_to_list(
        r_ptr->get()->get_lambda2_cv_diagnostics());
}


/** @brief The pick of a lambda_2 rule as an R list, the index 1-based. */
static Rcpp::List pick_info_to_list(const Lambda2PickInfo& p) {
    Rcpp::List out = Rcpp::List::create(
        Rcpp::Named("index")            = static_cast<int>(p.index) + 1,  // 1-based
        Rcpp::Named("max_num_selected") = static_cast<int>(p.max_num_selected),
        Rcpp::Named("num_ties")         = static_cast<int>(p.num_ties));
    out.attr("class") = Rcpp::CharacterVector::create("Lambda2PickInfo", "trex_record");
    return out;
}


/** @brief The record of the lambda_2 pilot as an R list, the pick 1-based. */
static Rcpp::List pilot_result_to_list(const Lambda2PilotResult& r) {
    auto counts = [](const std::vector<std::size_t>& v) {
        Rcpp::IntegerVector out(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) {
            out[static_cast<R_xlen_t>(i)] = static_cast<int>(v[i]);
        }
        return out;
    };
    // Rcpp::List::create() takes 20 elements at most, so the record is filled
    // by hand. Every value is stored at once, which keeps it protected.
    const R_xlen_t n = 20;
    Rcpp::List out(n);
    Rcpp::CharacterVector names(n);
    R_xlen_t k = 0;
    auto put = [&](const char* name, const Rcpp::RObject& value) {
        out[k]   = value;
        names[k] = name;
        ++k;
    };
    put("ran",               Rcpp::wrap(r.ran));
    put("grid",              Rcpp::wrap(r.grid));
    put("grid_scale",        Rcpp::wrap(r.grid_scale));
    put("counts",            counts(r.counts));
    put("curve_majority",    count_rows_to_matrix(r.curve_majority));
    put("curve_soft",        rows_to_matrix(r.curve_soft));
    put("calibrated",        counts(r.calibrated));
    put("group_majority",    counts(r.group_majority));
    put("groups_qualifying", counts(r.groups_qualifying));
    put("probe_seconds",     Rcpp::wrap(r.probe_seconds));
    put("index",             Rcpp::wrap(static_cast<int>(r.index) + 1));  // 1-based
    put("lambda2",           Rcpp::wrap(r.lambda2));
    put("pick",              pick_info_to_list(r.pick));
    put("at_lower_end",      Rcpp::wrap(r.at_lower_end));
    put("at_upper_end",      Rcpp::wrap(r.at_upper_end));
    put("K_pilot",           Rcpp::wrap(static_cast<int>(r.K_pilot)));
    put("T_pilot",           Rcpp::wrap(static_cast<int>(r.T_pilot)));
    put("L_0",               Rcpp::wrap(static_cast<int>(r.L_0)));
    put("dummy_tag",         Rcpp::wrap(static_cast<int>(r.dummy_tag)));   // at most 2^30
    put("seconds",           Rcpp::wrap(r.seconds));
    out.attr("names") = names;
    out.attr("class") = Rcpp::CharacterVector::create("Lambda2PilotResult", "trex_record");
    return out;
}


//' @title Get the lambda_2 pilot record (ran == FALSE when no pilot ran)
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_tikhonov_get_lambda2_pilot_result(
    XPtr<RTRexTikhonovSelector> r_ptr) {
    return pilot_result_to_list(r_ptr->get()->get_lambda2_pilot());
}


//' @title Run the lambda_2 pilot alone and return its record
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_tikhonov_run_pilot_only(XPtr<RTRexTikhonovSelector> r_ptr) {
    return trex_r::with_library_warnings([&]() {
        return pilot_result_to_list(r_ptr->get()->run_pilot_only());
    });
}


//' @title Get the clusters the dummies of the last run were drawn for
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_tikhonov_get_dummy_clusters(XPtr<RTRexTikhonovSelector> r_ptr) {
    const DummyClusters& c = r_ptr->get()->get_dummy_clusters();
    Rcpp::IntegerVector groups(c.assigned_groups.size());
    for (Eigen::Index i = 0; i < c.assigned_groups.size(); ++i) {
        groups[i] = c.assigned_groups[i] + 1;  // 0-based cluster IDs -> 1-based for R
    }
    Rcpp::List out = Rcpp::List::create(
        Rcpp::Named("assigned_groups") = groups,
        Rcpp::Named("num_groups")      = static_cast<int>(c.num_groups),
        Rcpp::Named("hc_linkage_used") = c.hc_linkage_used
    );
    out.attr("class") = Rcpp::CharacterVector::create("DummyClusters", "trex_record");
    return out;
}


/** @brief The result of a lambda_2 power rule as an R list, indices 1-based. */
static Rcpp::List power_rule_result_to_list(const Lambda2PowerRuleResult& r) {
    auto one_based = [](const std::vector<std::size_t>& v) {
        Rcpp::IntegerVector out(static_cast<R_xlen_t>(v.size()));
        for (std::size_t i = 0; i < v.size(); ++i) {
            out[static_cast<R_xlen_t>(i)] = static_cast<int>(v[i]) + 1;
        }
        return out;
    };
    const auto G = static_cast<R_xlen_t>(r.probes.size());
    Rcpp::List          probes(G);
    Rcpp::IntegerVector counts(G);
    for (R_xlen_t k = 0; k < G; ++k) {
        const Lambda2Probe& pr = r.probes[static_cast<std::size_t>(k)];
        Rcpp::List probe = Rcpp::List::create(
            Rcpp::Named("lambda2")          = pr.lambda2,
            Rcpp::Named("selected_indices") = one_based(pr.selected_indices),
            Rcpp::Named("T_stop")           = static_cast<int>(pr.T_stop),
            Rcpp::Named("seconds")          = pr.seconds);
        probe.attr("class") = Rcpp::CharacterVector::create("Lambda2Probe", "trex_record");
        probes[k] = probe;
        counts[k] = static_cast<int>(pr.selected_indices.size());
    }
    // counts and selection are the methods counts() and selection() of C++ and Python
    Rcpp::List out = Rcpp::List::create(
        Rcpp::Named("lambda2")      = r.lambda2,
        Rcpp::Named("index")        = static_cast<int>(r.index) + 1,  // 1-based
        Rcpp::Named("selection")    = one_based(r.selection()),
        Rcpp::Named("grid_scale")   = r.grid_scale,
        Rcpp::Named("seed")         = r.seed,
        Rcpp::Named("counts")       = counts,
        Rcpp::Named("probes")       = probes,
        Rcpp::Named("pick")         = pick_info_to_list(r.pick),
        Rcpp::Named("at_lower_end") = r.at_lower_end,
        Rcpp::Named("at_upper_end") = r.at_upper_end,
        Rcpp::Named("seconds")      = r.seconds
    );
    out.attr("class") = Rcpp::CharacterVector::create("Lambda2PowerRuleResult", "trex_record");
    return out;
}


/** @brief The rule control of a power rule: the grid and the tolerance of the knee. */
static Lambda2PowerRuleControl power_rule_control(std::vector<double> grid, double knee_tolerance) {
    Lambda2PowerRuleControl rule_control;
    rule_control.grid           = std::move(grid);
    rule_control.knee_tolerance = knee_tolerance;
    return rule_control;
}


//' @title The knee of the full lambda_2 profile: one selection per grid value
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_tikhonov_lambda2_power_rule_impl(
    Rcpp::NumericMatrix X,
    Rcpp::NumericVector y,
    Rcpp::List tikhonov_control_list,
    std::vector<double> grid,
    double knee_tolerance
) {
    return trex_r::with_library_warnings([&]() {
        // Every probe normalizes X in place and hands it back on return, so X
        // and y are read through their maps and never copied.
        Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        const TRexTikhonovControl tik_control = parse_tikhonov_parameter(tikhonov_control_list);
        return power_rule_result_to_list(tikhonov_lambda2_power_rule(
            X_map, y_map, tik_control,
            power_rule_control(std::move(grid), knee_tolerance)));
    });
}


//' @title The power rule of the Tikhonov selector on a memory-mapped design
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_tikhonov_lambda2_power_rule_mmap_impl(
    XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> X_ptr,
    Rcpp::NumericVector y,
    Rcpp::List tikhonov_control_list,
    std::vector<double> grid,
    double knee_tolerance
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        const TRexTikhonovControl tik_control = parse_tikhonov_parameter(tikhonov_control_list);
        // The probes work on the file through its Eigen::Map, as a selector does
        return power_rule_result_to_list(tikhonov_lambda2_power_rule(
            mapped_design_for(*X_ptr, tik_control), y_map, tik_control,
            power_rule_control(std::move(grid), knee_tolerance)));
    });
}


//' @title The knee of the full lambda_2 profile of the GVS selector
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_gvs_lambda2_power_rule_impl(
    Rcpp::NumericMatrix X,
    Rcpp::NumericVector y,
    Rcpp::List gvs_control_list,
    std::vector<double> grid,
    double knee_tolerance
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        const TRexGVSControl gvs_control = parse_gvs_parameter(gvs_control_list);
        return power_rule_result_to_list(gvs_lambda2_power_rule(
            X_map, y_map, gvs_control,
            power_rule_control(std::move(grid), knee_tolerance)));
    });
}


//' @title The power rule of the GVS selector on a memory-mapped design
//' @noRd
// [[Rcpp::export]]
Rcpp::List trex_gvs_lambda2_power_rule_mmap_impl(
    XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> X_ptr,
    Rcpp::NumericVector y,
    Rcpp::List gvs_control_list,
    std::vector<double> grid,
    double knee_tolerance
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        const TRexGVSControl gvs_control = parse_gvs_parameter(gvs_control_list);
        return power_rule_result_to_list(gvs_lambda2_power_rule(
            mapped_design_for(*X_ptr, gvs_control), y_map, gvs_control,
            power_rule_control(std::move(grid), knee_tolerance)));
    });
}


//' @title The default lambda_2 grid of the pilot rule and of the power rules
//' @noRd
// [[Rcpp::export]]
std::vector<double> trex_default_lambda2_grid_impl() {
    return default_lambda2_grid();
}


//' @title Build K = Gamma^T Gamma from a Tikhonov operator Gamma
//' @noRd
// [[Rcpp::export]]
Eigen::SparseMatrix<double> trex_tikhonov_gamma_to_k(SEXP gamma) {
    return TRexTikhonovSelector::gamma_to_K(as_sparse_matrix(gamma));
}


//' @title Build the centering matrix of a group assignment (1-based groups)
//' @noRd
// [[Rcpp::export]]
Eigen::SparseMatrix<double> trex_tikhonov_group_centering_k(Rcpp::IntegerVector groups) {
    std::vector<Eigen::Index> zero_based(static_cast<std::size_t>(groups.size()));
    for (R_xlen_t i = 0; i < groups.size(); ++i) {
        zero_based[static_cast<std::size_t>(i)] = groups[i] - 1;
    }
    return TRexTikhonovSelector::build_group_centering_K(zero_based);
}
