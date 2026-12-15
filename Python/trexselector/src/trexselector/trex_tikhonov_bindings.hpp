// =====================================================================================
// trex_tikhonov_bindings.hpp - Pybind11 bindings for TRexTikhonovSelector
// =====================================================================================
#ifndef TREX_PYTHON_TREX_TIKHONOV_BINDINGS_HPP
#define TREX_PYTHON_TREX_TIKHONOV_BINDINGS_HPP
// =====================================================================================
/**
 * @file trex_tikhonov_bindings.hpp
 * @brief Pybind11 bindings for TRexTikhonovSelector (general-Tikhonov T-Rex).
 *
 * @details Mirrors the R surface (rcpp_trex_tikhonov.cpp): the control struct,
 *          which holds the base settings too, the lambda2 getters (used value, CV diagnostics, pilot
 *          record) and the two K builders. The penalty matrix K crosses the
 *          boundary as a dense p x p array and is converted with
 *          sparseView() (no SciPy dependency), the same convention as the
 *          Tikhonov T-solvers.
 */
// =====================================================================================

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "control_init.hpp"
#include "library_warnings.hpp"
#include "pickle_support.hpp"

// std includes
#include <optional>
#include <utility>

// trex includes
#include <ml_methods/model_selection/lambda2_cv_diagnostics.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/tik_lambda2_pick.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/tik_lambda2_power_rule.hpp>
#include "trex_core_bindings.hpp"
#include "trex_gvs_bindings.hpp"

// =====================================================================================

namespace py = pybind11;
namespace tik    = trex::trex_selector_methods::ad::trex_tikhonov;
namespace tik_sd = trex::trex_selector_methods::ad::utils::solver_dispatch;
using trex::trex_selector_methods::ad::trex_core::TRexControl;

// =====================================================================================

/**
 * @brief Python wrapper class for TRexTikhonovSelector leveraging zero-copy references.
 */
class PyTRexTikhonovSelector : public PyTRexSelector {
public:
    /**
     * @brief Zero-copy constructor for the PyTRexTikhonovSelector wrapper.
     *
     * @param X Reference to the design matrix (n × p).
     * @param y Reference to the response vector (n × 1).
     * @param tikhonov_control Control: the base settings and the Tikhonov settings (K or penalty
     *        structure, lambda2 rule, dummies).
     */
    PyTRexTikhonovSelector(
        Eigen::Ref<Eigen::MatrixXd> X,
        const Eigen::Ref<const Eigen::VectorXd>& y,
        const tik::TRexTikhonovControl& tikhonov_control
    ) {
        this->X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X.data(),
                                                                  X.rows(),
                                                                  X.cols());
        this->y_map_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(const_cast<double*>(y.data()),
                                                                  y.size());
        this->selector_ = trex_py::with_library_warnings([&]() {
            return std::make_unique<tik::TRexTikhonovSelector>(*(this->X_map_), *(this->y_map_),
                                                               tikhonov_control);
        });
    }

    /**
     * @brief Zero-copy constructor on a design that is not writable.
     *
     * Accepted under ScalingMode::NONE, where the selector writes nothing
     * into the design, and refused under L2 and ZSCORE.
     *
     * @param X Design array, taken as it is (n × p).
     */
    PyTRexTikhonovSelector(
        const DesignArray& X,
        const Eigen::Ref<const Eigen::VectorXd>& y,
        const tik::TRexTikhonovControl& tikhonov_control
    ) : PyTRexTikhonovSelector(
            selector_design_ref(X, tikhonov_control), y, tikhonov_control) {}

    /** @brief The lambda2 the last run used, on the scale of a supplied value; -1 before a run. */
    double get_lambda2_used() const {
        return static_cast<tik::TRexTikhonovSelector*>(this->selector_.get())
            ->get_lambda2_used();
    }

    /** @brief The lambda2 tuner health record of the last select(). */
    const trex::ml_methods::model_selection::Lambda2CVDiagnostics&
    get_lambda2_cv_diagnostics() const {
        return static_cast<tik::TRexTikhonovSelector*>(this->selector_.get())
            ->get_lambda2_cv_diagnostics();
    }

    /** @brief The lambda2 pilot record of the last select() (the pilot rule). */
    const tik::Lambda2PilotResult& get_lambda2_pilot() const {
        return static_cast<tik::TRexTikhonovSelector*>(this->selector_.get())
            ->get_lambda2_pilot();
    }

    /** @brief Run only the lambda2 pilot and give X back. */
    tik::Lambda2PilotResult run_pilot_only() {
        return trex_py::with_library_warnings([&]() {
            return static_cast<tik::TRexTikhonovSelector*>(this->selector_.get())->run_pilot_only();
        });
    }

    /** @brief The clusters the dummies of the last run were drawn for. */
    const tik::DummyClusters& get_dummy_clusters() const {
        return static_cast<tik::TRexTikhonovSelector*>(this->selector_.get())
            ->get_dummy_clusters();
    }

    /** @brief The result of the run with its three lambda2 records, assembled on call. */
    tik::TRexTikhonovResult get_result() const {
        return static_cast<tik::TRexTikhonovSelector*>(this->selector_.get())->get_result();
    }
};


/**
 * @brief Binds the TRexTikhonovSelector and related configurations.
 *
 * @param m The Python module to bind against (the AD selector submodule;
 *          bind_trex_gvs must have registered Lambda2CVDiagnostics before).
 */
inline void bind_trex_tikhonov(py::module& m) {
    py::enum_<tik::TikhonovLambda2Method>(m, "TikhonovLambda2Method",
        "Rule that chooses lambda2 when no value is supplied (lambda2 < 0). The pilot rule reads it "
            "off a few random experiments per value of pilot_grid. The four cross-validation rules tune on the "
            "normalized data before the random experiments. Every rule reports its pick on the working scale of "
            "the run. The knee of the full selection profile is tikhonov_lambda2_power_rule().")
        .value("CV_1SE_IEN_CCD", tik::TikhonovLambda2Method::CV_1SE_IEN_CCD, "Cross-validation with the lambda_1 path "
            "profiled out per lambda2 candidate, 1-SE rule. Well-posed for every p and n.")
        .value("CV_MIN_IEN_CCD", tik::TikhonovLambda2Method::CV_MIN_IEN_CCD, "Cross-validation with the lambda_1 path "
            "profiled out, minimum rule.")
        .value("CV_1SE_TIK_SVD", tik::TikhonovLambda2Method::CV_1SE_TIK_SVD, "Analytic ridge cross-validation "
            "(lambda_1 = 0), 1-SE rule. Exact for n > p, refused when the unpenalized null space interpolates the "
            "training folds.")
        .value("CV_MIN_TIK_SVD", tik::TikhonovLambda2Method::CV_MIN_TIK_SVD, "Analytic ridge cross-validation "
            "(lambda_1 = 0), minimum rule.")
        .value("PILOT_KNEE",     tik::TikhonovLambda2Method::PILOT_KNEE,     "The pilot rule (default): a few random "
            "experiments per value of pilot_grid, then the smallest lambda2 whose count is within "
            "pilot_knee_tolerance of the largest.")
        .export_values();

    py::enum_<tik::PilotStatistic>(m, "PilotStatistic",
        "The count the pilot rule picks on, per value of the grid. The record holds all three.")
        .value("MAJORITY",       tik::PilotStatistic::MAJORITY,       "The number of variables ahead of the "
            "T_pilot-th dummy in more than half of the pilot experiments, the count of the T-Rex selector at the "
            "voting level 1/2. Zero under the global null.")
        .value("CALIBRATED",     tik::PilotStatistic::CALIBRATED,     "The T-Rex selection rule applied to the "
            "pilot data: the largest selection whose estimated FDP stays within tFDR. Coarser at a small pilot_K.")
        .value("GROUP_MAJORITY", tik::PilotStatistic::GROUP_MAJORITY, "The MAJORITY count restricted to the groups "
            "of prior_groups in which at least pilot_group_fraction of the members are ahead. A group that enters "
            "as a whole counts with its members, a group that enters as a minority counts nothing. It needs "
            "prior_groups.")
        .export_values();

    py::enum_<tik::TikhonovPenaltyStructure>(m, "TikhonovPenaltyStructure",
        "Structural form of the Tikhonov penalty.")
        .value("SPARSE_GENERAL",  tik::TikhonovPenaltyStructure::SPARSE_GENERAL,
            "tikhonov_K of the control is the p x p PSD penalty matrix (a scipy.sparse matrix or a dense array).")
        .value("GROUP_CENTERING", tik::TikhonovPenaltyStructure::GROUP_CENTERING, "K = blockdiag(I - J/p_m) over "
            "prior_groups: the members of a group share a coefficient. The groups are required, and tikhonov_K "
            "may be left out.")
        .export_values();

    py::class_<tik::Lambda2PickInfo>(m, "Lambda2PickInfo",
        "How the knee was read off a selection-count profile (the pilot rule and the power rule). "
        "It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def(py::init<>())
        .def_readonly("index", &tik::Lambda2PickInfo::index, "0-based index of the pick on the grid.")
        .def_readonly("max_num_selected", &tik::Lambda2PickInfo::max_num_selected,
            "Largest selection count on the grid.")
        .def_readonly("num_ties", &tik::Lambda2PickInfo::num_ties, "Grid values within the tolerance of the "
            "maximum (at tolerance 0: the values attaining it).")
        .def(trex_py::pickle_of<tik::Lambda2PickInfo>(
            &tik::Lambda2PickInfo::index, &tik::Lambda2PickInfo::max_num_selected, &tik::Lambda2PickInfo::num_ties));

    py::class_<tik::Lambda2Probe>(m, "Lambda2Probe",
        "One grid value's selection in the full lambda2 profile of tikhonov_lambda2_power_rule(). "
        "It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def(py::init<>())
        .def_readonly("lambda2",  &tik::Lambda2Probe::lambda2,  "The lambda2 this probe ran at: the grid value "
            "times grid_scale of the result.")
        .def_readonly("selected_indices", &tik::Lambda2Probe::selected_indices,
            "The selected variables (0-based, ascending).")
        .def_readonly("T_stop",   &tik::Lambda2Probe::T_stop,   "The calibrated stopping time of the run.")
        .def_readonly("seconds",  &tik::Lambda2Probe::seconds,  "Wall-clock seconds of the run.")
        .def(trex_py::pickle_of<tik::Lambda2Probe>(
            &tik::Lambda2Probe::lambda2, &tik::Lambda2Probe::selected_indices, &tik::Lambda2Probe::T_stop,
            &tik::Lambda2Probe::seconds));

    py::class_<tik::Lambda2PowerRuleControl> rule_control(m, "Lambda2PowerRuleControl",
        "The control of the lambda2 power rules: the grid and the knee. The control of the selector, the other "
        "input of a rule, holds everything the probes share. Construct it with keywords, "
        "Lambda2PowerRuleControl(grid=[0, 1, 10], knee_tolerance=0), or set the fields.");
    rule_control.def(py::init<>(), "The defaults: the grid of the pilot rule and the knee tolerance 1.");
    rule_control
        .def_readwrite("grid", &tik::Lambda2PowerRuleControl::grid, "lambda2 candidates (>= 0, finite), stated "
            "for columns of unit L2 norm. The rule sorts them and drops duplicates. Under ScalingMode.ZSCORE the "
            "probes run at these values times n - 1. Default: default_lambda2_grid(), the grid of the pilot "
            "rule. Keep 0 on the grid so that no penalty is an admissible answer.")
        .def_readwrite("knee_tolerance", &tik::Lambda2PowerRuleControl::knee_tolerance, "How many selections "
            "below the largest count still count as on the plateau. Default 1, and 0 reads the largest "
            "selection, ties toward the smallest lambda2.");
    // After the fields, so the keyword constructor lists them
    trex_py::def_keyword_init<tik::Lambda2PowerRuleControl>(rule_control, "Lambda2PowerRuleControl");
    trex_py::def_copy<tik::Lambda2PowerRuleControl>(rule_control);

    py::class_<tik::Lambda2PowerRuleResult>(m, "Lambda2PowerRuleResult",
        "The full lambda2 profile and its knee: every grid value's selection, the pick and the boundary flags. "
        "It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def(py::init<>())
        .def_readonly("lambda2",      &tik::Lambda2PowerRuleResult::lambda2,      "The chosen lambda2, on the "
            "working scale of the runs. Supplied as lambda2, it reproduces the selection at the pick.")
        .def_readonly("grid_scale",   &tik::Lambda2PowerRuleResult::grid_scale,   "The factor between the supplied "
            "grid and the values the probes ran at: n - 1 under ScalingMode.ZSCORE, 1 otherwise.")
        .def_readonly("seed",         &tik::Lambda2PowerRuleResult::seed,         "The seed of every probe: the "
            "seed of the control, or the one drawn for a negative seed. A control with this seed repeats the "
            "profile.")
        .def_readonly("index",        &tik::Lambda2PowerRuleResult::index,        "0-based index of the pick into "
            "probes.")
        .def_readonly("probes",       &tik::Lambda2PowerRuleResult::probes,       "Every grid value's selection, "
            "ascending in lambda2.")
        .def_readonly("pick",         &tik::Lambda2PowerRuleResult::pick,         "Lambda2PickInfo of the pick.")
        .def_readonly("at_lower_end", &tik::Lambda2PowerRuleResult::at_lower_end, "The pick sits on the first "
            "grid value.")
        .def_readonly("at_upper_end", &tik::Lambda2PowerRuleResult::at_upper_end, "The pick sits on the last grid "
            "value, a boundary solution: widen the grid before trusting it.")
        .def_readonly("seconds",      &tik::Lambda2PowerRuleResult::seconds,      "Wall-clock seconds of the whole "
            "profile.")
        .def("selection", [](const tik::Lambda2PowerRuleResult& r) { return r.selection(); },
             "The selection at the chosen lambda2 (0-based, ascending).")
        .def("counts", &tik::Lambda2PowerRuleResult::counts, "The selection counts, ascending in lambda2.")
        .def(trex_py::pickle_of<tik::Lambda2PowerRuleResult>(
            &tik::Lambda2PowerRuleResult::lambda2, &tik::Lambda2PowerRuleResult::grid_scale,
            &tik::Lambda2PowerRuleResult::seed, &tik::Lambda2PowerRuleResult::index,
            &tik::Lambda2PowerRuleResult::probes, &tik::Lambda2PowerRuleResult::pick,
            &tik::Lambda2PowerRuleResult::at_lower_end, &tik::Lambda2PowerRuleResult::at_upper_end,
            &tik::Lambda2PowerRuleResult::seconds));

    py::class_<tik::Lambda2PilotResult>(m, "Lambda2PilotResult",
        "What the lambda2 pilot of the last select() or run_pilot_only() did: the grid, the counts and curves per "
            "grid value, the pick and the size of the pilot. "
            "It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def(py::init<>())
        .def_readonly("ran",               &tik::Lambda2PilotResult::ran,               "A pilot ran (False: lambda2 "
            "came from the caller or a cross-validation rule).")
        .def_readonly("grid",              &tik::Lambda2PilotResult::grid,              "The lambda2 values the "
            "pilot ran at, ascending and without duplicates: pilot_grid times grid_scale.")
        .def_readonly("grid_scale",        &tik::Lambda2PilotResult::grid_scale,        "The factor between "
            "pilot_grid and grid: n - 1 under ScalingMode.ZSCORE, 1 otherwise.")
        .def_readonly("counts",            &tik::Lambda2PilotResult::counts,            "The count the pick was read "
            "off, per grid value: the count of pilot_statistic.")
        .def_readonly("curve_majority",    &tik::Lambda2PilotResult::curve_majority,    "The majority count per grid "
            "value and pilot stopping time t = 1 .. T_pilot.")
        .def_readonly("curve_soft",        &tik::Lambda2PilotResult::curve_soft,        "The mean number of "
            "variables ahead of the t-th dummy, per grid value and t (a diagnostic).")
        .def_readonly("calibrated",        &tik::Lambda2PilotResult::calibrated,        "The calibrated pilot "
            "selection count per grid value.")
        .def_readonly("group_majority",    &tik::Lambda2PilotResult::group_majority,    "The group-majority count "
            "per grid value: the members ahead, summed over the groups that reach pilot_group_fraction. Zeros "
            "without prior_groups.")
        .def_readonly("groups_qualifying", &tik::Lambda2PilotResult::groups_qualifying, "The number of groups that "
            "reach pilot_group_fraction, per grid value. Zeros without prior_groups.")
        .def_readonly("probe_seconds",     &tik::Lambda2PilotResult::probe_seconds,     "Wall-clock seconds per grid "
            "value.")
        .def_readonly("pick",              &tik::Lambda2PilotResult::pick,              "Lambda2PickInfo of the pick.")
        .def_readonly("index",             &tik::Lambda2PilotResult::index,             "0-based index of the pick "
            "into grid.")
        .def_readonly("lambda2",           &tik::Lambda2PilotResult::lambda2,           "The picked lambda2, "
            "grid[index], on the working scale.")
        .def_readonly("at_lower_end",      &tik::Lambda2PilotResult::at_lower_end,      "The pick sits on the first "
            "grid value.")
        .def_readonly("at_upper_end",      &tik::Lambda2PilotResult::at_upper_end,      "The pick sits on the last "
            "grid value: widen the grid before trusting it.")
        .def_readonly("K_pilot",           &tik::Lambda2PilotResult::K_pilot,           "Pilot experiments per grid "
            "value that ran: pilot_K, capped at K.")
        .def_readonly("T_pilot",           &tik::Lambda2PilotResult::T_pilot,           "Stopping time of the pilot "
            "paths that was used: pilot_T, capped at min(L_0, ceil(n / 2)).")
        .def_readonly("L_0",               &tik::Lambda2PilotResult::L_0,               "Number of pilot dummies, "
            "pilot_dummy_multiplier times p.")
        .def_readonly("dummy_tag",         &tik::Lambda2PilotResult::dummy_tag,         "Seed tag under which the "
            "pilot dummies were drawn.")
        .def_readonly("seconds",           &tik::Lambda2PilotResult::seconds,           "Wall-clock seconds of the "
            "whole pilot.")
        .def(trex_py::pickle_of<tik::Lambda2PilotResult>(
            &tik::Lambda2PilotResult::ran, &tik::Lambda2PilotResult::grid, &tik::Lambda2PilotResult::grid_scale,
            &tik::Lambda2PilotResult::counts, &tik::Lambda2PilotResult::curve_majority,
            &tik::Lambda2PilotResult::curve_soft, &tik::Lambda2PilotResult::calibrated,
            &tik::Lambda2PilotResult::group_majority, &tik::Lambda2PilotResult::groups_qualifying,
            &tik::Lambda2PilotResult::probe_seconds, &tik::Lambda2PilotResult::pick, &tik::Lambda2PilotResult::index,
            &tik::Lambda2PilotResult::lambda2, &tik::Lambda2PilotResult::at_lower_end,
            &tik::Lambda2PilotResult::at_upper_end, &tik::Lambda2PilotResult::K_pilot,
            &tik::Lambda2PilotResult::T_pilot, &tik::Lambda2PilotResult::L_0, &tik::Lambda2PilotResult::dummy_tag,
            &tik::Lambda2PilotResult::seconds));

    py::class_<tik::DummyClusters>(m, "DummyClusters",
        "The clusters of the variables for which the dummies of a run were drawn. The fields have the names of "
            "the GVS result. It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def(py::init<>())
        .def_readonly("assigned_groups", &tik::DummyClusters::assigned_groups, "Cluster of each variable "
            "(0-based, length p). Empty when the dummies are not drawn per cluster or no run was made.")
        .def_readonly("num_groups", &tik::DummyClusters::num_groups, "Number of clusters (0 when there are "
            "none).")
        .def_readonly("hc_linkage_used", &tik::DummyClusters::hc_linkage_used, "Origin of the clusters: \"prior\" "
            "when prior_groups was supplied, else the linkage of the clustering, \"single\", \"complete\", "
            "\"average\" or \"wpgma\". Empty when there are no clusters.")
        .def(trex_py::pickle_of<tik::DummyClusters>(
            &tik::DummyClusters::assigned_groups, &tik::DummyClusters::num_groups,
            &tik::DummyClusters::hc_linkage_used));

    py::class_<tik::TRexTikhonovResult, trex::trex_selector_methods::ad::trex_core::TRexResult>(
        m, "TRexTikhonovResult",
        "Result of T-Rex+Tikhonov: the TRexResult with the three records of the penalty weight and the "
        "clusters of the dummies. It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def_readonly("lambda2_used", &tik::TRexTikhonovResult::lambda2_used, "The lambda2 that the run "
            "used: the supplied value, or the pick of the pilot rule or of a cross-validation rule, on the "
            "scale of a supplied value. -1 before a run.")
        .def_readonly("lambda2_cv_diagnostics", &tik::TRexTikhonovResult::lambda2_cv_diagnostics, "Health "
            "record of the lambda2 resolution of the run (Lambda2CVDiagnostics). ran is False when the value "
            "came from the caller.")
        .def_readonly("lambda2_pilot", &tik::TRexTikhonovResult::lambda2_pilot, "What the pilot rule of the "
            "run did (Lambda2PilotResult). ran is False when no pilot executed.")
        .def_readonly("dummy_clusters", &tik::TRexTikhonovResult::dummy_clusters, "The clusters the dummies of "
            "the run were drawn for (DummyClusters), as the selector's dummy_clusters reports them.")
        .def(trex_py::pickle_of<tik::TRexTikhonovResult>(
            TREX_PY_RESULT_MEMBERS, &tik::TRexTikhonovResult::lambda2_used,
            &tik::TRexTikhonovResult::lambda2_cv_diagnostics, &tik::TRexTikhonovResult::lambda2_pilot,
            &tik::TRexTikhonovResult::dummy_clusters));

    py::class_<tik::TRexTikhonovControl, TRexControl> tikhonov_control_class(m, "TRexTikhonovControl",
        "Control parameters of the Tikhonov selector: the settings of TRexControl, the penalty (a p x p PSD matrix "
            "tikhonov_K, sparse or dense, or GROUP_CENTERING built from groups), the rule for lambda2, and the "
            "dummies, on one level. A fresh control names the solver TIKNET, where TRexControl names TLARS. Two "
            "base settings follow a rule of the selector: solver_type has to be TIKNET, and the L-loop strategies "
            "PERMUTATION and PERMUTATION_SEEDED are refused while cluster_dummies is on.");
    tikhonov_control_class
        .def(py::init<>())
        .def_readwrite("penalty_structure", &tik::TRexTikhonovControl::penalty_structure, "Structural form "
            "of the penalty: SPARSE_GENERAL (default, tikhonov_K is the penalty) or GROUP_CENTERING (K from "
            "prior_groups, which it requires).")
        .def_property("tikhonov_K",
            [](const tik::TRexTikhonovControl& c) { return c.tikhonov_K; },
            [](tik::TRexTikhonovControl& c, const Eigen::SparseMatrix<double>& K) {
                c.tikhonov_K = K;
            },
            "The p x p PSD penalty matrix K. It is held sparse: assign a scipy.sparse matrix of any format, or a "
                "dense array, which is converted. It is read back as a scipy.sparse.csc_matrix. "
                "Required under SPARSE_GENERAL, where the selector checks its content at construction (finite "
                "entries, symmetry, positive semi-definiteness). Optional under GROUP_CENTERING, where the "
                "selector builds the centering matrix from prior_groups when it is left out. A supplied matrix "
                "is compared with that matrix, and another matrix raises ValueError.")
        .def_readwrite("lambda2",        &tik::TRexTikhonovControl::lambda2,        "Weight of the "
            "penalty. A negative value (default -1) lets lambda2_method choose it, 0 is no penalty (the lasso path "
            "of the solver), and a positive value is used as it is. It must be finite. A supplied value refers to "
            "the scale of the standardized columns: under ScalingMode.ZSCORE the columns have the squared norm "
            "n - 1, so the same shrinkage needs the value times n - 1. The rules report their pick on this scale.")
        .def_readwrite("lambda2_method",  &tik::TRexTikhonovControl::lambda2_method,  "Rule that chooses "
            "lambda2 when lambda2 < 0 (default PILOT_KNEE, the pilot rule; the cross-validation rules are the "
            "alternatives).")
        .def_readwrite("cv_n_folds",      &tik::TRexTikhonovControl::cv_n_folds,      "Folds of the "
            "cross-validation rules, 2 to n (default 10).")
        .def_readwrite("cv_n_lambda",     &tik::TRexTikhonovControl::cv_n_lambda,     "CV_*_TIK_SVD: points "
            "on the lambda2 grid (default 100).")
        .def_readwrite("cv_n_lambda1",    &tik::TRexTikhonovControl::cv_n_lambda1,    "CV_*_IEN_CCD: points "
            "on the profiled lambda_1 path per lambda2 value (default 40).")
        .def_readwrite("cv_dfmax_ratio",  &tik::TRexTikhonovControl::cv_dfmax_ratio,  "CV_*_IEN_CCD: support "
            "cap as a fraction of the smallest fold's training size (default 0.8). A value <= 0 disables the cap, "
            "larger values allow larger supports at a higher cost. It must be finite.")
        .def_readwrite("cv_n_lambda2",    &tik::TRexTikhonovControl::cv_n_lambda2,    "CV_*_IEN_CCD: points "
            "on the lambda2 grid (default 100).")
        .def_readwrite("cv_seed",         &tik::TRexTikhonovControl::cv_seed,         "Seed of the fold "
            "permutation of the cross-validation rules. -1 (default) derives it from the seed of the selector, a "
            "value >= 0 replaces it for the folds only.")
        .def_readwrite("pilot_grid",      &tik::TRexTikhonovControl::pilot_grid,      "lambda2 grid of the "
            "pilot rule, stated for columns of unit norm. Under ScalingMode.ZSCORE the pilot runs at these values "
            "times n - 1, as the CV tuners return their pick, so one grid means the same shrinkage under every "
            "scaling mode. The pick is reported on the working scale and can be supplied as lambda2. Keep 0 on "
            "the grid so that no penalty is an admissible answer. Default: default_lambda2_grid().")
        .def_readwrite("pilot_K",         &tik::TRexTikhonovControl::pilot_K,         "Pilot experiments per "
            "grid value (default 10; at least 2, capped at K).")
        .def_readwrite("pilot_T",         &tik::TRexTikhonovControl::pilot_T,         "Stopping time of the "
            "pilot paths (default 5; at least 1, capped at min(L_0, ceil(n / 2))).")
        .def_readwrite("pilot_dummy_multiplier", &tik::TRexTikhonovControl::pilot_dummy_multiplier, "Pilot "
            "dummies L_0 = pilot_dummy_multiplier times p (default 1; in [1, max_dummy_multiplier] of the base "
            "control).")
        .def_readwrite("pilot_knee_tolerance", &tik::TRexTikhonovControl::pilot_knee_tolerance, "Pilot "
            "rule: selections below the largest count that still count as on the plateau (default 1; 0 reads the "
            "largest count).")
        .def_readwrite("pilot_statistic", &tik::TRexTikhonovControl::pilot_statistic, "The count the pilot "
            "rule picks on: MAJORITY (default), CALIBRATED or GROUP_MAJORITY.")
        .def_readwrite("pilot_group_fraction", &tik::TRexTikhonovControl::pilot_group_fraction,
            "GROUP_MAJORITY: the share of a group's members that must be ahead for the group to count, in (0, 1] "
            "(default 0.5).")
        .def_readwrite("pilot_shared_dummies", &tik::TRexTikhonovControl::pilot_shared_dummies, "False "
            "(default): the pilot draws its dummies from a seed stream of its own, so the dummies of the main run "
            "do not depend on the pick. True: the pilot uses the first dummy block of the main strategy (not with "
            "the PERMUTATION strategies).")
        .def_readwrite("cluster_dummies", &tik::TRexTikhonovControl::cluster_dummies, "Draw the dummies per "
            "cluster of correlated variables, as in TRexGVSSelector (default True). False gives i.i.d. dummies, "
            "for validation runs only: with an informed K they deform the exchangeability of dummies and null "
            "variables that the FDR calibration relies on.")
        .def_readwrite("prior_groups",    &tik::TRexTikhonovControl::prior_groups,    "Groups of the "
            "variables: a 0-based group ID per variable (length p, IDs without gaps). They define the clusters of "
            "the dummies (with cluster_dummies), the penalty under GROUP_CENTERING and the count GROUP_MAJORITY of "
            "the pilot rule. Empty (default): the clusters of the dummies are found by clustering the "
            "correlations with corr_max and hc_linkage. prior_groups of TRexDAControl has another form, a list "
            "of label vectors.")
        .def_readwrite("corr_max",        &tik::TRexTikhonovControl::corr_max,        "Correlation threshold "
            "of the automatic clustering (default 0.5, in [0, 1]). The dendrogram is cut at the height "
            "1 - corr_max. With Single linkage (default) no two variables of different clusters correlate above "
            "corr_max. With Complete linkage every two variables of one cluster correlate at least at corr_max, "
            "and variables of different clusters can exceed it. Ignored when prior_groups is set or "
            "cluster_dummies is False.")
        .def_readwrite("hc_linkage",      &tik::TRexTikhonovControl::hc_linkage,      "Linkage of the "
            "hierarchical clustering (ml_methods.clustering.LinkageMethod, default SINGLE). Supported: SINGLE, "
            "COMPLETE, AVERAGE, WPGMA. Ward is rejected, because its update is valid for squared Euclidean "
            "distances only and the correlation distance 1 - abs(cor) is not Euclidean. The centroid and median "
            "linkages are rejected as well, because they are not reducible. Ignored when prior_groups is set or "
            "cluster_dummies is False.");
    trex_py::def_keyword_init<tik::TRexTikhonovControl>(tikhonov_control_class, "TRexTikhonovControl");
    trex_py::def_copy<tik::TRexTikhonovControl>(tikhonov_control_class);

    m.def("gamma_to_K",
          [](const Eigen::SparseMatrix<double>& gamma) {
              return tik::TRexTikhonovSelector::gamma_to_K(gamma);
          },
          py::arg("gamma"),
          "Build the penalty matrix K = Gamma^T Gamma from a (q x p) Tikhonov operator Gamma, a scipy.sparse "
          "matrix or a dense array. Returns a scipy.sparse.csc_matrix (p x p).");

    m.def("build_group_centering_K",
          [](const std::vector<Eigen::Index>& prior_groups) {
              return tik::TRexTikhonovSelector::build_group_centering_K(prior_groups);
          },
          py::arg("prior_groups"),
          "Build the GROUP_CENTERING penalty K = blockdiag(I - J/p_m) from a 0-based group assignment. Returns a "
          "scipy.sparse.csc_matrix (p x p). The ids run from 0 to M - 1 without gaps, as a selector takes "
          "prior_groups: a negative id, an id beyond p - 1 or a gap raises ValueError.");

    m.def("default_lambda2_grid", &tik::default_lambda2_grid,
          "The default lambda2 grid of the pilot rule and of the power rule: 0, 1, 3, 10, 30, 100, 300, 1000, "
          "3000. It holds 0, so that no penalty is an admissible answer.");

    // The power rules on a writable design, and on one that is not writable, which they take under
    // ScalingMode.NONE as the selectors do. Every probe copies y, so y may be read-only as well.
    auto gvs_power_rule = [](Eigen::Ref<Eigen::MatrixXd> X, const Eigen::Ref<const Eigen::VectorXd>& y,
                             const TRexGVSControl& gvs_control, const tik::Lambda2PowerRuleControl& rule_control) {
        // Every probe normalizes X in place and hands it back on return, so X is read through a map and
        // never copied. The map of y only hands y to the probes, which copy it.
        Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(const_cast<double*>(y.data()), y.size());
        // The controls are copied while the GIL is held, and the rule runs without it on the copies:
        // another thread can write the controls of the caller during the run
        TRexGVSControl own_control = gvs_control;
        const tik::Lambda2PowerRuleControl own_rule_control = rule_control;
        py::gil_scoped_release without_gil;
        return trex_py::with_library_warnings([&]() {
            return tik::gvs_lambda2_power_rule(X_map, y_map, std::move(own_control), own_rule_control);
        });
    };
    m.def("gvs_lambda2_power_rule", gvs_power_rule,
          py::arg("X"), py::arg("y"),
          py::arg("gvs_control") = TRexGVSControl(),
          py::arg("rule_control") = tik::Lambda2PowerRuleControl(),
          "The power rule on the GVS selector: one selection per value of the grid of rule_control for lambda2, "
          "the ridge part of the elastic net or of the informed elastic net, with one seed (common dummies), then "
          "the smallest lambda2 whose selection is within knee_tolerance selections of the largest. The grid is "
          "stated for columns of unit norm, and under ScalingMode.ZSCORE the probes run at its values times n - 1. "
          "gvs_control is taken as by TRexGVSSelector, and its lambda2 is replaced per probe. Its tFDR and seed "
          "are those of every probe, a negative seed draws one, which the result reports, and its verbose prints "
          "one line per grid value while the probes run quiet. X (F-contiguous float64) and y are accessed "
          "zero-copy: every probe normalizes X in place and hands it back. The pick depends on y and lies outside "
          "the setting of a fixed lambda2, in which each probe aims to control the FDR.");
    m.def("gvs_lambda2_power_rule",
          [gvs_power_rule](const DesignArray& X, const Eigen::Ref<const Eigen::VectorXd>& y,
                           const TRexGVSControl& gvs_control, const tik::Lambda2PowerRuleControl& rule_control) {
              return gvs_power_rule(selector_design_ref(X, gvs_control), y, gvs_control, rule_control);
          },
          py::arg("X").noconvert(), py::arg("y"),
          py::arg("gvs_control") = TRexGVSControl(),
          py::arg("rule_control") = tik::Lambda2PowerRuleControl(),
          kReaderPowerRuleDoc);

    auto tikhonov_power_rule = [](Eigen::Ref<Eigen::MatrixXd> X, const Eigen::Ref<const Eigen::VectorXd>& y,
                                  const tik::TRexTikhonovControl& tikhonov_control,
                                  const tik::Lambda2PowerRuleControl& rule_control) {
        // As the GVS rule: X through a map, y handed to the probes, which copy it
        Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(const_cast<double*>(y.data()), y.size());
        tik::TRexTikhonovControl own_control = tikhonov_control;
        const tik::Lambda2PowerRuleControl own_rule_control = rule_control;
        py::gil_scoped_release without_gil;
        return trex_py::with_library_warnings([&]() {
            return tik::tikhonov_lambda2_power_rule(X_map, y_map, std::move(own_control), own_rule_control);
        });
    };
    m.def("tikhonov_lambda2_power_rule", tikhonov_power_rule,
          py::arg("X"), py::arg("y"),
          py::arg("tikhonov_control") = tik::TRexTikhonovControl(),
          py::arg("rule_control") = tik::Lambda2PowerRuleControl(),
          "The knee of the full lambda2 profile of the Tikhonov T-Rex: one selection per value of the grid of "
          "rule_control with one seed (common dummies), then the smallest lambda2 whose selection is within "
          "knee_tolerance selections of the largest (0 reads the largest selection, ties toward the smallest "
          "lambda2). This is the reference rule behind TikhonovLambda2Method.PILOT_KNEE at the cost of one "
          "selection per grid value; it returns every probe's selection. The grid is stated for columns of unit "
          "norm, and under ScalingMode.ZSCORE the probes run at its values times n - 1, as the pilot rule does. "
          "The tFDR and the seed of tikhonov_control are those of every probe, a negative seed draws one, which "
          "the result reports, and its verbose prints one line per grid value while the probes run quiet. "
          "X (F-contiguous float64) and y are accessed zero-copy: every probe normalizes X "
          "in place and hands it back, so X is unchanged on return. The pick depends on y and lies outside the "
          "setting of a fixed lambda2, in which each probe aims to control the FDR.");
    m.def("tikhonov_lambda2_power_rule",
          [tikhonov_power_rule](const DesignArray& X, const Eigen::Ref<const Eigen::VectorXd>& y,
                                const tik::TRexTikhonovControl& tikhonov_control,
                                const tik::Lambda2PowerRuleControl& rule_control) {
              return tikhonov_power_rule(selector_design_ref(X, tikhonov_control), y, tikhonov_control,
                                         rule_control);
          },
          py::arg("X").noconvert(), py::arg("y"),
          py::arg("tikhonov_control") = tik::TRexTikhonovControl(),
          py::arg("rule_control") = tik::Lambda2PowerRuleControl(),
          kReaderPowerRuleDoc);

    py::class_<PyTRexTikhonovSelector, PyTRexSelector>(m, "TRexTikhonovSelector",
        "T-Rex selector with a general Tikhonov penalty (T-Rex+Tikhonov): variable selection that aims to\n"
        "control the FDR, with the penalty (lambda2 / 2) * beta^T K beta, whose positive semi-definite\n"
        "matrix K carries the structure among the variables.\n"
        "\n"
        "Notes\n"
        "-----\n"
        "The penalty. K = Gamma^T Gamma (p x p) for a regularization operator Gamma, see gamma_to_K().\n"
        "Special cases: K = I is the ridge part of the elastic net. The group-mean matrix is the penalty of\n"
        "the informed elastic net of TRexGVSSelector. The group-centering matrix\n"
        "(TikhonovPenaltyStructure.GROUP_CENTERING) makes the members of a group share a coefficient. A banded\n"
        "matrix or a graph Laplacian makes neighboring coefficients smooth.\n"
        "\n"
        "The solver. TIKNET, the homotopy solver, is the one solver of the selector and the default of\n"
        "TRexTikhonovControl. Every other solver is refused.\n"
        "\n"
        "The dummies. By default they are drawn per cluster of correlated variables, as in TRexGVSSelector\n"
        "(cluster_dummies): the clusters are prior_groups, or come from a hierarchical clustering of the\n"
        "correlations (corr_max, hc_linkage). dummy_clusters reports them. In the penalty every dummy takes\n"
        "the place of the variable it was drawn for (the folded coupling), so dummies and null variables\n"
        "stay exchangeable for every K.\n"
        "\n"
        "L-loop strategies. With cluster dummies STANDARD, HCONCAT, SKIPL and SEEDED are supported, and\n"
        "SEEDED equals STANDARD. PERMUTATION and PERMUTATION_SEEDED are refused, because a row permutation\n"
        "destroys the covariance of the dummies within a cluster. With cluster_dummies = False the two run\n"
        "as well.\n"
        "\n"
        "lambda2. A supplied value is used as it is. Otherwise lambda2_method chooses it before the L-loop.\n"
        "PILOT_KNEE (default), the pilot rule: for every value of pilot_grid, pilot_K random experiments run\n"
        "to the stopping time pilot_T on one set of dummies, and the variables ahead of the dummies in more\n"
        "than half of the experiments are counted. The pick is the smallest lambda2 whose count is within\n"
        "pilot_knee_tolerance of the largest. The pilot dummies come from a seed stream of their own, so the\n"
        "main run is a T-Rex run at a fixed lambda2 whose dummies do not depend on the pick. The pick\n"
        "itself depends on y and lies outside the setting of a fixed lambda2. In simulations the pick\n"
        "cost nothing under the global null and at most 0.02 of true positive rate against the best fixed\n"
        "value under the alternatives. The record is lambda2_pilot, and tikhonov_lambda2_power_rule() runs\n"
        "the same rule on full selections. The rules CV_*_IEN_CCD cross-validate with the lambda_1 path\n"
        "profiled out and are well-posed for every p and n. The rules CV_*_TIK_SVD are an analytic ridge\n"
        "cross-validation, exact for n > p.\n"
        "\n"
        "The scale. A supplied lambda2 refers to the scale of the standardized columns: under\n"
        "ScalingMode.ZSCORE the columns have the squared norm n - 1, so the same shrinkage needs the value\n"
        "times n - 1. pilot_grid is stated for columns of unit norm, and the pilot rule and the\n"
        "cross-validation rules apply the factor n - 1 themselves. Every rule reports its pick on the scale\n"
        "of a supplied value (lambda2_used).\n"
        "\n"
        "A selector runs once: select() and run_pilot_only() exclude each other.\n"
        "\n"
        "References\n"
        "----------\n"
        "A. N. Tikhonov, \"Solution of incorrectly formulated problems and the regularization\n"
        "  method,\" Soviet Math. Dokl., vol. 4, pp. 1035–1038, 1963 (English translation of Dokl.\n"
        "  Akad. Nauk SSSR 151 (1963), no. 3, 501–504).\n"
        "Y. Park, L. Reichel, G. Rodriguez, and X. Yu, \"Parameter determination for Tikhonov\n"
        "  regularization problems in general form,\" J. Comput. Appl. Math., vol. 343, pp. 12–25,\n"
        "  2018, doi: 10.1016/j.cam.2018.04.049.\n"
        "A. J. Smola and R. Kondor, \"Kernels and regularization on graphs,\" in Learning Theory\n"
        "  and Kernel Machines (COLT/Kernel 2003), Lecture Notes in Artificial Intelligence\n"
        "  vol. 2777, 2003, pp. 144–158, doi: 10.1007/978-3-540-45167-9_12.\n"
        "F. R. K. Chung, Spectral graph theory. CBMS Regional Conference Series in Mathematics,\n"
        "  no. 92. American Mathematical Society, 1997.\n"
        "A. E. Hoerl and R. W. Kennard, \"Ridge regression: Biased estimation for nonorthogonal\n"
        "  problems,\" Technometrics, vol. 42, no. 1, pp. 80–86, 2000,\n"
        "  doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970 article in the Special 40th\n"
        "  Anniversary Issue).\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n")
        .def(py::init<Eigen::Ref<Eigen::MatrixXd>,
                      const Eigen::Ref<const Eigen::VectorXd>&,
                      const tik::TRexTikhonovControl&>(),
             py::arg("X"), py::arg("y"),
             py::arg("tikhonov_control") = tik::TRexTikhonovControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             "Construct the Tikhonov selector. X and y are accessed zero-copy via Eigen::Map. solver_type of "
             "the control must be TIKNET, its default: any other solver, TLARS included, raises ValueError.")
        .def(py::init<const DesignArray&, const Eigen::Ref<const Eigen::VectorXd>&, const tik::TRexTikhonovControl&>(),
             py::arg("X").noconvert(), py::arg("y"),
             py::arg("tikhonov_control") = tik::TRexTikhonovControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             kReaderSelectorDoc.c_str())
        .def("get_result", &PyTRexTikhonovSelector::get_result,
            "Return the TRexTikhonovResult of the run: the TRexResult with lambda2_used, "
            "lambda2_cv_diagnostics, lambda2_pilot and dummy_clusters. It is assembled from the state of the "
            "selector at "
            "every call, so keep the returned object when it is read more than once.")
        .def("get_lambda2_used", &PyTRexTikhonovSelector::get_lambda2_used, "The lambda2 the last run used: the "
            "supplied value, or the pick of the pilot rule or of a cross-validation rule, on the scale of a "
            "supplied value. -1 before a run.")
        .def("get_lambda2_cv_diagnostics", &PyTRexTikhonovSelector::get_lambda2_cv_diagnostics,
            "Return the lambda2 tuner health record of the last select().")
        .def("get_lambda2_pilot", &PyTRexTikhonovSelector::get_lambda2_pilot, "Return the lambda2 pilot "
            "record "
            "of the last select().")
        .def("run_pilot_only", &PyTRexTikhonovSelector::run_pilot_only, py::call_guard<py::gil_scoped_release>(),
             "Run only the lambda2 pilot (the cluster model, the pilot experiments and the pick), give X back and "
             "return the Lambda2PilotResult. It needs lambda2 < 0 and lambda2_method = PILOT_KNEE (RuntimeError "
             "otherwise). A selector runs once: after it select() and run_pilot_only() raise RuntimeError, and "
             "so does run_pilot_only() after select().")
        .def("get_dummy_clusters", &PyTRexTikhonovSelector::get_dummy_clusters, "Return the DummyClusters of the last "
            "run: the clusters the dummies were drawn for.");
}
// =====================================================================================
#endif /* End of TREX_PYTHON_TREX_TIKHONOV_BINDINGS_HPP */
