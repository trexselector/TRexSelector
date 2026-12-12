// ==============================================================================
// rcpp_control_defaults.cpp - The defaults of the R control functions against the C++ structures
// ==============================================================================
#include <RcppEigen.h>
#include "rcpp_trex_selector.h"
#include "rcpp_trex_da.h"
#include "rcpp_trex_gvs.h"
#include "rcpp_trex_screening.h"
#include "rcpp_trex_biobank_screening.h"
#include "rcpp_trex_tikhonov.h"
#include "rcpp_trex_spca.h"
#include <string>
#include <vector>
#include <trex_selector_methods/ad/trex_tikhonov/tik_lambda2_power_rule.hpp>

// ==============================================================================

namespace {

namespace tc  = trex::trex_selector_methods::ad::trex_core;
namespace tda = trex::trex_selector_methods::ad::trex_da;
namespace tg  = trex::trex_selector_methods::ad::trex_gvs;
namespace ts  = trex::trex_selector_methods::ad::trex_screening;
namespace tb  = trex::trex_selector_methods::ad::trex_biobank_screening;
namespace tt  = trex::trex_selector_methods::ad::trex_tikhonov;
namespace tsp = trex::trex_selector_methods::ad::trex_spca;

} // namespace

// The parsers of the control lists, each defined beside its selector
tc::TRexControl parse_control_parameter(const Rcpp::List& control);
tda::TRexDAControl parse_da_parameter(const Rcpp::List& control);
tg::TRexGVSControl parse_gvs_parameter(const Rcpp::List& control);
ts::TRexScreeningControl parse_screen_parameter(const Rcpp::List& control);
tb::TRexBiobankScreeningControl parse_biobank_screen_parameter(const Rcpp::List& control);
tt::TRexTikhonovControl parse_tikhonov_parameter(const Rcpp::List& control);
tsp::TRexSPCAControl parse_spca_control(const Rcpp::List& control);

namespace {

/** @brief Collects the names of the fields in which a parsed control differs from the default structure. */
class Differences {
public:
    /** @brief Note @p name when the two values of the field differ. */
    template <class T>
    void field(const char* name, const T& parsed, const T& standard) {
        if (!(parsed == standard)) names_.emplace_back(name);
    }
    const std::vector<std::string>& names() const { return names_; }

private:
    std::vector<std::string> names_;
};

/** @brief The fields of TRexControl, with which every control starts. */
void compare_base(Differences& d, const tc::TRexControl& a, const tc::TRexControl& b) {
    d.field("tFDR", a.tFDR, b.tFDR);
    d.field("K", a.K, b.K);
    d.field("max_dummy_multiplier", a.max_dummy_multiplier, b.max_dummy_multiplier);
    d.field("use_max_T_stop", a.use_max_T_stop, b.use_max_T_stop);
    d.field("opt_thresh", a.opt_thresh, b.opt_thresh);
    d.field("dummy_distribution", a.dummy_distribution.type, b.dummy_distribution.type);
    d.field("lloop_strategy", a.lloop_strategy, b.lloop_strategy);
    d.field("tloop_stagnation_stop", a.tloop_stagnation_stop, b.tloop_stagnation_stop);
    d.field("tloop_max_stagnant_steps", a.tloop_max_stagnant_steps, b.tloop_max_stagnant_steps);
    d.field("parallel_rnd_experiments", a.parallel_rnd_experiments, b.parallel_rnd_experiments);
    d.field("max_outer_threads", a.max_outer_threads, b.max_outer_threads);
    d.field("max_inner_threads", a.max_inner_threads, b.max_inner_threads);
    d.field("use_memory_mapping", a.use_memory_mapping, b.use_memory_mapping);
    d.field("solver_type", a.solver_type, b.solver_type);
    d.field("lambda2", a.solver_params.lambda2, b.solver_params.lambda2);
    d.field("rho_afs", a.solver_params.rho_afs, b.solver_params.rho_afs);
    d.field("ncgmp_variant", a.solver_params.ncgmp_variant, b.solver_params.ncgmp_variant);
    d.field("tol", a.solver_params.tol, b.solver_params.tol);
    d.field("exch_tie_alpha", a.solver_params.exch_tie_alpha, b.solver_params.exch_tie_alpha);
    d.field("exch_tie_floor", a.solver_params.exch_tie_floor, b.solver_params.exch_tie_floor);
    d.field("tenet_aug_use_lars", a.solver_params.tenet_aug_use_lars, b.solver_params.tenet_aug_use_lars);
    d.field("scaling_mode", a.scaling_mode, b.scaling_mode);
    d.field("precentered", a.precentered, b.precentered);
    d.field("seed", a.seed, b.seed);
    d.field("verbose", a.verbose, b.verbose);
}

/** @brief The fields that TRexGVSControl adds, which the control of T-Rex+SPCA carries as well. */
void compare_gvs(Differences& d, const tg::TRexGVSControl& a, const tg::TRexGVSControl& b) {
    d.field("gvs_type", a.gvs_type, b.gvs_type);
    d.field("corr_max", a.corr_max, b.corr_max);
    d.field("hc_linkage", a.hc_linkage, b.hc_linkage);
    d.field("lambda2", a.lambda2, b.lambda2);
    d.field("lambda2_method", a.lambda2_method, b.lambda2_method);
    d.field("cv_n_folds", a.cv_n_folds, b.cv_n_folds);
    d.field("cv_n_lambda", a.cv_n_lambda, b.cv_n_lambda);
    d.field("cv_n_lambda2", a.cv_n_lambda2, b.cv_n_lambda2);
    d.field("cv_n_lambda1", a.cv_n_lambda1, b.cv_n_lambda1);
    d.field("cv_dfmax_ratio", a.cv_dfmax_ratio, b.cv_dfmax_ratio);
    d.field("cv_seed", a.cv_seed, b.cv_seed);
    d.field("prior_groups", a.prior_groups.size(), b.prior_groups.size());
    d.field("group_labels", a.group_labels.size(), b.group_labels.size());
    d.field("tenet_aug_use_lars", a.tenet_aug_use_lars, b.tenet_aug_use_lars);
}

/** @brief The fields that TRexScreeningControl adds, which the control of the biobank screening carries as well. */
void compare_screening(Differences& d, const ts::TRexScreeningControl& a, const ts::TRexScreeningControl& b) {
    d.field("use_bootstrap_ci", a.use_bootstrap_ci, b.use_bootstrap_ci);
    d.field("R_boot", a.R_boot, b.R_boot);
    d.field("ci_grid_step", a.ci_grid_step, b.ci_grid_step);
    d.field("screening_method", a.screening_method, b.screening_method);
    d.field("rho_thresh_da", a.rho_thresh_da, b.rho_thresh_da);
    d.field("corr_coef", a.corr_coef, b.corr_coef);
    d.field("n_blocks", a.n_blocks, b.n_blocks);
}

} // namespace

//' @title The fields in which a control list differs from the default C++ control
//'
//' @details Parses the list as the selector of its kind does and compares the result with a default
//'   constructed control of the C++ library, field by field. The penalty matrix of T-Rex+Tikhonov is
//'   left out, because the R control requires one. For the control of a power rule the list holds
//'   `grid` and `knee_tolerance`.
//'
//' @param kind The name of the R control function.
//' @param control The list that the function returns.
//'
//' @return The names of the fields that differ, empty when the list gives the default control.
//' @noRd
// [[Rcpp::export]]
Rcpp::CharacterVector trex_control_default_differences(const std::string& kind, const Rcpp::List& control) {
    Differences d;
    if (kind == "trex_control") {
        compare_base(d, parse_control_parameter(control), tc::TRexControl());
    } else if (kind == "trex_da_control") {
        const tda::TRexDAControl a = parse_da_parameter(control);
        const tda::TRexDAControl b;
        compare_base(d, a, b);
        d.field("da_method", a.da_method, b.da_method);
        d.field("corr_coef", a.corr_coef, b.corr_coef);
        d.field("rho_thresh_da", a.rho_thresh_da, b.rho_thresh_da);
        d.field("hc_linkage", a.hc_linkage, b.hc_linkage);
        d.field("hc_grid_length", a.hc_grid_length, b.hc_grid_length);
        d.field("prior_groups", a.prior_groups.size(), b.prior_groups.size());
    } else if (kind == "trex_gvs_control") {
        const tg::TRexGVSControl a = parse_gvs_parameter(control);
        const tg::TRexGVSControl b;
        compare_base(d, a, b);
        compare_gvs(d, a, b);
    } else if (kind == "trex_screening_control") {
        const ts::TRexScreeningControl a = parse_screen_parameter(control);
        const ts::TRexScreeningControl b;
        compare_base(d, a, b);
        compare_screening(d, a, b);
    } else if (kind == "trex_biobank_screening_control") {
        const tb::TRexBiobankScreeningControl a = parse_biobank_screen_parameter(control);
        const tb::TRexBiobankScreeningControl b;
        compare_base(d, a, b);
        compare_screening(d, a, b);
        d.field("lower_bound_FDR", a.lower_bound_FDR, b.lower_bound_FDR);
        d.field("upper_bound_FDR", a.upper_bound_FDR, b.upper_bound_FDR);
    } else if (kind == "trex_tikhonov_control") {
        const tt::TRexTikhonovControl a = parse_tikhonov_parameter(control);
        const tt::TRexTikhonovControl b;
        compare_base(d, a, b);
        d.field("penalty_structure", a.penalty_structure, b.penalty_structure);
        d.field("lambda2", a.lambda2, b.lambda2);
        d.field("lambda2_method", a.lambda2_method, b.lambda2_method);
        d.field("cv_n_folds", a.cv_n_folds, b.cv_n_folds);
        d.field("cv_n_lambda", a.cv_n_lambda, b.cv_n_lambda);
        d.field("cv_n_lambda2", a.cv_n_lambda2, b.cv_n_lambda2);
        d.field("cv_n_lambda1", a.cv_n_lambda1, b.cv_n_lambda1);
        d.field("cv_dfmax_ratio", a.cv_dfmax_ratio, b.cv_dfmax_ratio);
        d.field("cv_seed", a.cv_seed, b.cv_seed);
        d.field("pilot_grid", a.pilot_grid, b.pilot_grid);
        d.field("pilot_K", a.pilot_K, b.pilot_K);
        d.field("pilot_T", a.pilot_T, b.pilot_T);
        d.field("pilot_dummy_multiplier", a.pilot_dummy_multiplier, b.pilot_dummy_multiplier);
        d.field("pilot_knee_tolerance", a.pilot_knee_tolerance, b.pilot_knee_tolerance);
        d.field("pilot_statistic", a.pilot_statistic, b.pilot_statistic);
        d.field("pilot_group_fraction", a.pilot_group_fraction, b.pilot_group_fraction);
        d.field("pilot_shared_dummies", a.pilot_shared_dummies, b.pilot_shared_dummies);
        d.field("cluster_dummies", a.cluster_dummies, b.cluster_dummies);
        d.field("prior_groups", a.prior_groups.size(), b.prior_groups.size());
        d.field("corr_max", a.corr_max, b.corr_max);
        d.field("hc_linkage", a.hc_linkage, b.hc_linkage);
    } else if (kind == "trex_spca_control") {
        const tsp::TRexSPCAControl a = parse_spca_control(control);
        const tsp::TRexSPCAControl b;
        compare_base(d, a, b);
        compare_gvs(d, a, b);
        d.field("M", a.M, b.M);
        d.field("spca_mode", a.spca_mode, b.spca_mode);
        d.field("lambda2_ridge_loadings", a.lambda2_ridge_loadings, b.lambda2_ridge_loadings);
    } else if (kind == "trex_lambda2_power_rule_control") {
        const tt::Lambda2PowerRuleControl b;
        d.field("grid", Rcpp::as<std::vector<double>>(control["grid"]), b.grid);
        d.field("knee_tolerance", Rcpp::as<double>(control["knee_tolerance"]), b.knee_tolerance);
    } else {
        Rcpp::stop("trex_control_default_differences: unknown kind " + kind);
    }
    return Rcpp::wrap(d.names());
}
