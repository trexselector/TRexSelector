// =====================================================================================
// trex_da_bindings.hpp - Pybind11 bindings for TRexDASelector
// =====================================================================================
#ifndef TREX_PYTHON_TREX_DA_BINDINGS_HPP
#define TREX_PYTHON_TREX_DA_BINDINGS_HPP
// =====================================================================================
/**
 * @file trex_da_bindings.hpp
 * @brief Pybind11 bindings for TRexDASelector.
 *
 */
// =====================================================================================

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "library_warnings.hpp"
#include "pickle_support.hpp"

// trex includes
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include "trex_core_bindings.hpp"
#include "control_init.hpp"
#include "deprecation.hpp"

// =====================================================================================

namespace py = pybind11;
using namespace trex::trex_selector_methods::ad::trex_da;
using namespace trex::trex_selector_methods::ad::trex_core;

// =====================================================================================

/**
 * @brief Python wrapper class for TRexDASelector leveraging zero-copy references.
 */
class PyTRexDASelector : public PyTRexSelector {
public:
    /**
     * @brief Zero-copy constructor for the PyTRexDASelector wrapper.
     *
     * @param X Reference to the design matrix (n × p).
     * @param y Reference to the response vector (n × 1).
     * @param da_control Control: the base settings and those of the dependency-aware correction.
     */
    PyTRexDASelector(
        Eigen::Ref<Eigen::MatrixXd> X,
        const Eigen::Ref<const Eigen::VectorXd>& y,
        const TRexDAControl& da_control
    ) {
        // The deprecated selection mode warns when it reaches the selector.
        if (da_control.bt_selection_mode == BTSelectionMode::RFaithful) {
            warn_deprecated("BTSelectionMode.RFaithful", "the default BTSelectionMode.FeasibleOnly");
        }

        this->X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X.data(),
                                                                  X.rows(),
                                                                  X.cols());
        this->y_map_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(const_cast<double*>(y.data()),
                                                                  y.size());

        this->selector_ = trex_py::with_library_warnings([&]() {
            return std::make_unique<TRexDASelector>(*(this->X_map_), *(this->y_map_), da_control);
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
    PyTRexDASelector(
        const DesignArray& X,
        const Eigen::Ref<const Eigen::VectorXd>& y,
        const TRexDAControl& da_control
    ) : PyTRexDASelector(selector_design_ref(X, da_control), y, da_control) {}

    /**
     * @brief Get the complete DA selection result.
     */
    const TRexDAResult& get_result() const {
        return static_cast<TRexDASelector*>(this->selector_.get())->get_result();
    }

    /** @brief The selector of the library, for the getters that read one field of the result. */
    const TRexDASelector& da_selector() const {
        return *static_cast<const TRexDASelector*>(this->selector_.get());
    }
};


/**
 * @brief Binds the TRexDASelector and related configurations.
 *
 * @param m The Python module to bind against.
 */
inline void bind_trex_da(py::module& m) {
    py::enum_<DAMethod>(m, "DAMethod", "Dependency-aware (DA) methods.")
        .value("AR1", DAMethod::AR1, "Made for a first-order autoregressive dependency across the columns. A "
            "variable is compared with a window of neighboring variables.")
        .value("EQUI", DAMethod::EQUI, "Made for variables that all share one correlation. A variable is compared "
            "with all other variables.")
        .value("BT", DAMethod::BT, "Binary tree, made for disjoint groups of highly correlated variables. The "
            "groups come from a hierarchical clustering.")
        .value("NN", DAMethod::NN, "Nearest neighbors, made for overlapping groups of highly correlated "
            "variables. The groups come from a sweep of correlation thresholds.")
        .value("PRIOR_GROUPS", DAMethod::PRIOR_GROUPS, "Groups supplied by the user, clustered within each group. "
            "The selector sets this method itself when prior_groups is supplied. Choosing it without prior_groups "
            "raises ValueError at construction.")
        .export_values();

    py::enum_<BTSelectionMode>(m, "BTSelectionMode", "Deprecated. Which cells of the calibration grid may win the "
        "selection of the methods BT, NN and PRIOR_GROUPS. Ignored by AR1 and EQUI.")
        .value("FeasibleOnly", BTSelectionMode::FeasibleOnly, "Only cells whose FDP estimate holds the target "
            "(default). This is the rule of Algorithm 1 of the dependency-aware T-Rex selector.")
        .value("RFaithful",    BTSelectionMode::RFaithful,    "Deprecated. Every cell with the largest selection "
            "count, also one whose FDP estimate exceeds the target, as the 1.x versions of the R package do. It is "
            "not the rule of Algorithm 1, and the theory of the paper does not cover it. It raises the realized FDR "
            "and lowers the power, most with NN at low correlation, where it exceeds the target.")
        .export_values();

    py::class_<TRexDAControl, TRexControl> da_control_class(
        m, "TRexDAControl",
        "Control parameters for TRexDASelector: the "
        "settings of TRexControl and the dependency-aware settings on one level. T-Rex+DA puts no restriction "
        "on a base setting.");
    da_control_class
        .def(py::init<>())
        .def_readwrite("da_method", &TRexDAControl::da_method, "Dependency-aware method (default: BT). Ignored\n"
            "when prior_groups is set.")
        .def_readwrite("corr_coef", &TRexDAControl::corr_coef, "Correlation coefficient of the AR1 and EQUI "
            "methods; -2 (default) estimates it from the data. The estimate is the magnitude of "
            "the mean lag-1 Yule-Walker autocorrelation of the rows for AR1 and the mean pairwise correlation of "
            "the variables for EQUI. Both "
            "methods use the magnitude of a supplied coefficient. Any other value outside [-1, 1] gives a warning "
            "and is replaced by the estimate.")
        .def_readwrite("rho_thresh_da", &TRexDAControl::rho_thresh_da, "Correlation threshold of the AR1 and "
            "EQUI methods (default 0.02). AR1: the window around a variable reaches "
            "ceil(log(rho_thresh_da) / log(abs(corr_coef))) columns to each side, up to the first lag whose "
            "correlation abs(corr_coef)**lag has fallen to the threshold, range [0, 1). EQUI: the correction is "
            "skipped when abs(corr_coef) does not exceed the threshold, range [0, 1].")
        .def_readwrite("hc_linkage", &TRexDAControl::hc_linkage,
            "Linkage of the hierarchical clustering: SINGLE (default), COMPLETE, AVERAGE or WPGMA. Used by BT\n"
            "and by prior groups. Ward is rejected, because the correlation distance 1 - |cor| is not "
            "Euclidean. The centroid and median linkages are rejected as well, because they are not reducible.")
        .def_readwrite("hc_grid_length", &TRexDAControl::hc_grid_length, "Number of correlation "
            "thresholds on the calibration grid of BT, NN and prior groups, between 1 and p. 0 (default) takes "
            "min(20, p). The full grid of BT and of prior groups has p thresholds, so the selector refuses a "
            "longer one for these three methods.")
        .def_readwrite("bt_selection_mode", &TRexDAControl::bt_selection_mode, "Deprecated. Which cells "
            "of the calibration grid may win the selection of the methods BT, NN and PRIOR_GROUPS: FeasibleOnly "
            "(default) or RFaithful, which is deprecated and raises a FutureWarning in TRexDASelector. Ignored by "
            "AR1 and EQUI.")
        .def_readwrite("prior_groups", &TRexDAControl::prior_groups, "Prior grouping constraints (label "
            "vectors of length p); sub-clustering runs within their finest common refinement. The labels are "
            "non-negative, and gaps are allowed. prior_groups of TRexGVSControl and TRexTikhonovControl has "
            "another form, one vector of group numbers 0 to M - 1 without gaps.");
    trex_py::def_keyword_init<TRexDAControl>(da_control_class, "TRexDAControl");
    trex_py::def_copy<TRexDAControl>(da_control_class);

    py::class_<TRexDAResult, TRexResult>(m, "TRexDAResult", "Result of "
        "T-Rex+DA: the TRexResult with the record of the dependency estimation. "
        "It can be pickled, and the pickle loads in the version of the package that wrote it.\n\n"
        "mean_FDP_hat and sd_FDP_hat belong to the deflated FDP estimate of the selected cell. In the "
        "jackknife each leave-one-out history gets its own deflation factors, and the deflated occurrences "
        "of the full run hold the selection. With EQUI every variable is compared with all others, so a "
        "selection is rare, and where one exists sd_FDP_hat of a single run is 0 in most runs and says "
        "little.")
        .def_readonly("rho_thresh", &TRexDAResult::rho_thresh, "Correlation threshold of the "
            "selected cell of the calibration grid (BT, NN and PRIOR_GROUPS). -2 for AR1 and EQUI and when no cell "
            "meets the target.")
        .def_readonly("rho_grid", &TRexDAResult::rho_grid, "Grid of correlation thresholds of "
            "BT, NN and PRIOR_GROUPS: hc_grid_length ascending values. BT and PRIOR_GROUPS take them from the merge "
            "heights of the dendrogram (1 - height) and end at 1, NN spaces them equally on [0, 1]. Empty for AR1 "
            "and EQUI.")
        .def_readonly("da_method_used", &TRexDAResult::da_method_used, "Dependency-aware method of the run. "
            "PRIOR_GROUPS when prior groups were supplied.")
        .def_readonly("corr_coef_used", &TRexDAResult::corr_coef_used, "Correlation coefficient of the "
            "methods AR1 and EQUI: the supplied value, or the estimate from the data when -2 requested it. 0 "
            "for the other methods, which use no coefficient, and before a run.")
        .def_readonly("FDP_hat_array_bt", &TRexDAResult::FDP_hat_array_bt, "FDP estimates of "
            "the methods BT, NN and PRIOR_GROUPS: one matrix per correlation threshold (rho_grid), with one row per "
            "stopping time (T_stop) and one column per voting level (voting_grid). Empty for AR1 and EQUI.")
        .def_readonly("Phi_array_bt", &TRexDAResult::Phi_array_bt, "Dependency-aware relative "
            "occurrences of the methods BT, NN and PRIOR_GROUPS: one matrix per correlation threshold (rho_grid), "
            "with one row per stopping time (T_stop) and one column per variable. Empty for AR1 and EQUI.")
        .def_readonly("R_array_bt", &TRexDAResult::R_array_bt, "Numbers of selected variables "
            "of the methods BT, NN and PRIOR_GROUPS: one matrix per correlation threshold (rho_grid), with one row "
            "per stopping time that can be selected (T_stop - 1) and one column per voting level (voting_grid). "
            "Empty for AR1 and EQUI.")
        .def(trex_py::pickle_of<TRexDAResult>(
            TREX_PY_RESULT_MEMBERS, &TRexDAResult::rho_thresh, &TRexDAResult::rho_grid,
            &TRexDAResult::da_method_used, &TRexDAResult::corr_coef_used, &TRexDAResult::FDP_hat_array_bt,
            &TRexDAResult::Phi_array_bt, &TRexDAResult::R_array_bt));

    py::class_<PyTRexDASelector, PyTRexSelector>(m, "TRexDASelector",
        "Dependency-aware T-Rex selector (T-Rex+DA): variable selection for dependent variables that\n"
        "aims to control the FDR, with a correlation-structure model (AR1, EQUI, BT, NN or PRIOR_GROUPS) that\n"
        "accounts for the dependencies among the variables.\n"
        "\n"
        "Notes\n"
        "-----\n"
        "The penalty of the last step. The dependency-aware relative occurrences of variable j at\n"
        "step t of the T-loop are\n"
        "\n"
        "    Phi^DA_t(j) = Psi_T(j) * Phi_t(j),   t = 1, ..., T,\n"
        "    Psi_T(j)    = 1 / (2 - min_j' |Phi_T(j) - Phi_T(j')|),\n"
        "\n"
        "where T is the last step of the evaluated path and j' runs over the variables that j is\n"
        "compared with (its group, its window or all other variables). A variable without a group\n"
        "gets Psi_T(j) = 1/2.\n"
        "\n"
        "This is a deliberate deviation from the papers below. Read literally, they recompute the\n"
        "penalty at every step, Psi_t(j) from Phi_t. The selector takes the penalty of the last\n"
        "step for all steps, with all five methods. The reason is the FDP estimator. It sums over\n"
        "the increments Phi^DA_t(j) - Phi^DA_(t-1)(j) and counts expected false discoveries only\n"
        "while no increment is negative. One penalty per variable keeps the increments\n"
        "non-negative. A penalty per step does not, because the penalty of a variable changes from\n"
        "step to step, and the FDP estimate then becomes too small.\n"
        "\n"
        "A Monte Carlo comparison of the two constructions (1,000 runs per setting on block, AR(1)\n"
        "and independent designs) supports the choice. With the method NN the per-step penalty\n"
        "exceeded a target FDR of 0.1, with 0.15 on an independent design and 0.13 on a block\n"
        "design, where the last-step penalty gave 0.00 and 0.03. No setting had the last-step\n"
        "penalty above the target and the per-step penalty below it. The per-step penalty selected\n"
        "more variables only where its estimate was invalid, and on AR(1) designs the last-step\n"
        "penalty had the higher true positive rate.\n"
        "\n"
        "The methods AR1 and EQUI used the per-step penalty up to trexselector 1.0.0, so their\n"
        "selections can differ slightly from earlier versions. BT, NN and PRIOR_GROUPS have always\n"
        "used the penalty of the last step.\n"
        "\n"
        "The reference threshold. The methods BT, NN and PRIOR_GROUPS evaluate every step on the\n"
        "whole grid of correlation thresholds (rho_grid). The L-loop and the T-loop read the FDP\n"
        "estimate at one of them, the reference threshold, which sits at three quarters of the\n"
        "grid: element 0.75 times its length counted from 1, a half rounded up (element 15 of the\n"
        "default 20). The 1.x versions of the R package round a half to the even number and take\n"
        "one element lower for the grid lengths 6, 14, 22, 30 and so on. The selection then\n"
        "searches all cells of stopping time, voting level and threshold, and rho_thresh is the\n"
        "threshold of the cell it takes. The matrices of FDP estimates and relative occurrences of\n"
        "the selector and its Phi' therefore hold the values at the reference threshold, while its\n"
        "matrix of selection counts, the voting threshold and the selection belong to rho_thresh.\n"
        "The values at every threshold are in FDP_hat_array_bt, Phi_array_bt and R_array_bt of the\n"
        "result, whose FDP_hat_mat and Phi_mat are empty for these methods.\n"
        "\n"
        "FDR limitation of BT, NN and PRIOR_GROUPS. At a very high correlation within the groups\n"
        "(about 0.9 and above) and with no independent (\"white\") predictors, the selector can\n"
        "exceed the target FDR, because the true signal and its collinear shadows become\n"
        "statistically exchangeable. This is inherent to the method, and it also appears in the\n"
        "1.x versions of the R package. A greedy solver (TOMP) lowers the excess slightly in such\n"
        "designs and does not remove it.\n"
        "\n"
        "Greedy solvers and the exchangeable-tie band. A greedy solver (TOMP, TOOLS, TGP, TACGP,\n"
        "TMP, TNCGMP, TAFS) picks the top candidate of a correlated cluster deterministically,\n"
        "which removes the spread of occurrences within the cluster that the penalty relies on.\n"
        "The selector therefore runs a greedy solver with the exchangeable-tie band at 0.25 when\n"
        "solver_params.exch_tie_alpha of the control is left at its default of -1. A value of\n"
        "0 switches the band off, and a positive value sets its width. The path solvers and the\n"
        "stepwise and stagewise solvers ignore the band. Evidence: a Monte Carlo study on AR(1)\n"
        "designs (1,000 runs per setting, target FDR 0.2, method AR1, November 2026). At a\n"
        "correlation of 0.9 each of the seven greedy solvers had an FDR of 0.21 to 0.27 without\n"
        "the band and of 0.13 to 0.17 with it, at a true positive rate lower by 0.07 to 0.13. At\n"
        "correlations up to 0.8 the target held without the band as well. The study shows the\n"
        "control up to a correlation of 0.9. At 0.95 the target no longer held (500 runs per\n"
        "setting), with an FDR of up to 0.23 for the path solver TLARS and of up to 0.30 for TOMP\n"
        "with the band.\n"
        "\n"
        "References\n"
        "----------\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"High-dimensional false discovery rate control\n"
        "  for dependent variables,\" Signal Process., vol. 234, Art. no. 109990, 2025,\n"
        "  doi: 10.1016/j.sigpro.2025.109990.\n"
        "J. Machkour, D. P. Palomar, and M. Muma, \"FDR-controlled portfolio optimization for\n"
        "  sparse financial index tracking,\" in Proc. IEEE Int. Conf. Acoust., Speech, Signal\n"
        "  Process. (ICASSP), 2025, pp. 1–5, doi: 10.1109/ICASSP49660.2025.10890629.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"FDR-controlled sparse index tracking with\n"
        "  autoregressive stock dependency models,\" in Proc. Eur. Signal Process. Conf.\n"
        "  (EUSIPCO), 2024, pp. 2662–2666, doi: 10.23919/EUSIPCO63174.2024.10715329.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n")
        .def(py::init<Eigen::Ref<Eigen::MatrixXd>, const Eigen::Ref<const Eigen::VectorXd>&, const TRexDAControl&>(),
             py::arg("X"), py::arg("y"), py::arg("da_control") = TRexDAControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             "Construct the DA selector. X and y are accessed zero-copy via Eigen::Map. A negative seed of\n"
             "the control (default: -1) gives a run that is not reproducible.")
        .def(py::init<const DesignArray&, const Eigen::Ref<const Eigen::VectorXd>&, const TRexDAControl&>(),
             py::arg("X").noconvert(), py::arg("y"), py::arg("da_control") = TRexDAControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             kReaderSelectorDoc.c_str())
        .def("get_result", &PyTRexDASelector::get_result,
            "Return the TRexDAResult of the last select(), the TRexResult with the record of the dependency "
            "estimation.")
        .def("get_da_method_used", [](const PyTRexDASelector& self) { return self.da_selector().get_da_method_used(); },
            "Dependency-aware method of the last run, PRIOR_GROUPS when prior groups were supplied.")
        .def("get_corr_coef_used", [](const PyTRexDASelector& self) { return self.da_selector().get_corr_coef_used(); },
            "Correlation coefficient of AR1 and EQUI in the last run: the supplied value or the estimate.")
        .def("get_rho_grid", [](const PyTRexDASelector& self) { return self.da_selector().get_rho_grid(); },
            "Grid of correlation thresholds of BT, NN and PRIOR_GROUPS, empty for AR1 and EQUI.")
        .def("get_rho_thresh", [](const PyTRexDASelector& self) { return self.da_selector().get_rho_thresh(); },
            "Correlation threshold of the selected cell of the calibration grid, -2 for AR1 and EQUI.")
        .def("get_FDP_hat_array_bt",
            [](const PyTRexDASelector& self) { return self.da_selector().get_FDP_hat_array_bt(); },
            "FDP estimates of BT, NN and PRIOR_GROUPS, one matrix per correlation threshold.")
        .def("get_Phi_array_bt", [](const PyTRexDASelector& self) { return self.da_selector().get_Phi_array_bt(); },
            "Dependency-aware relative occurrences of BT, NN and PRIOR_GROUPS, one matrix per threshold.")
        .def("get_R_array_bt", [](const PyTRexDASelector& self) { return self.da_selector().get_R_array_bt(); },
            "Numbers of selected variables of BT, NN and PRIOR_GROUPS, one matrix per threshold.");
}
// =====================================================================================
#endif /* End of TREX_PYTHON_TREX_DA_BINDINGS_HPP */
