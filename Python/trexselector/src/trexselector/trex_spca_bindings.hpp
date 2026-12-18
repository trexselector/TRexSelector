// =====================================================================================
// trex_spca_bindings.hpp - Pybind11 bindings for TRexSPCASelector
// =====================================================================================
#ifndef TREX_PYTHON_TREX_SPCA_BINDINGS_HPP
#define TREX_PYTHON_TREX_SPCA_BINDINGS_HPP
// =====================================================================================
/**
 * @file trex_spca_bindings.hpp
 *
 * @brief Pybind11 bindings for the T-Rex sparse PCA selector (T-Rex+SPCA).
 *
 * @details Exposes TRexSPCAResult, TRexSPCAControl, SPCAMode, and the
 *          PyTRexSPCASelector instance wrapper to Python.
 */
// =====================================================================================

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "library_warnings.hpp"
#include "pickle_support.hpp"

// trex_spca include
#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>
#include <utils/logging/logger.hpp>
#include "control_init.hpp"
#include "deprecation.hpp"
#include "design_views.hpp"
#include "trex_gvs_bindings.hpp"

// =====================================================================================

namespace py = pybind11;

using namespace trex::trex_selector_methods::ad::trex_spca;
namespace tc = trex::trex_selector_methods::ad::trex_core;
namespace tg = trex::trex_selector_methods::ad::trex_gvs;

// =====================================================================================

/**
 * @brief Zero-copy Python wrapper for TRexSPCASelector.
 *
 * @details Holds an Eigen::Map pointing into the numpy array's buffer (no copy),
 *          and a TRexSPCASelector instance. Mirrors the pattern of PyTRexGVSSelector.
 */
class PyTRexSPCASelector {
public:
    /**
     * @brief Construct a PyTRexSPCASelector.
     *
     * @param X        Design matrix (n × p) — accessed zero-copy via Eigen::Map.
     * @param ctrl     Algorithmic control parameters.
     */
    PyTRexSPCASelector(
        Eigen::Ref<Eigen::MatrixXd> X,
        const TRexSPCAControl& ctrl
    ) {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X.data(), X.rows(), X.cols());
        selector_ = trex_py::with_library_warnings([&]() {
            return std::make_unique<TRexSPCASelector>(*X_map_, ctrl);
        });
    }

    /**
     * @brief Constructor on a design that is not writable: always refused,
     *        because the selector centers the design in every run.
     *
     * @param X Design array, taken as it is (n × p).
     */
    PyTRexSPCASelector(
        const DesignArray& X,
        const TRexSPCAControl& ctrl
    ) : PyTRexSPCASelector(
            Eigen::Ref<Eigen::MatrixXd>(reader_design_map(
                X, true, "X",
                "TRexSPCASelector centers the design in place and restores it on return, which "
                "needs a writable array.")),
            ctrl) {}

    /** @brief Run the T-Rex sparse PCA selection. */
    void select() { trex_py::with_library_warnings([&]() { selector_->select(); }); }

    /** @brief Whether select() can still run (TRexSPCASelector::can_select()). */
    bool can_select() const { return selector_->can_select(); }

    /** @brief The result of the last select() call, which the binding hands to Python as a copy. Its fields
     *  are empty before select(). */
    const TRexSPCAResult& get_result() const { return selector_->get_result(); }

private:
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> X_map_;
    std::unique_ptr<TRexSPCASelector>                    selector_;
};

// =====================================================================================

/**
 * @brief Bind TRexSPCASelector types and PyTRexSPCASelector to a Python module.
 *
 * @param m The Python module (trex_selector_methods submodule).
 */
inline void bind_trex_spca(py::module& m) {

    // =========================================================================
    // SPCAMode enum
    // =========================================================================

    py::enum_<SPCAMode>(m, "SPCAMode",
        "Assembly of the sparse loading vector from the selected set.")
        .value("ACTIVE_SET",   SPCAMode::ACTIVE_SET,
               "Ridge regression of the component on the selected variables, normalized to unit "
               "length. The T-Rex PCA of the paper.")
        .value("THRESHOLDED", SPCAMode::THRESHOLDED,
               "The largest ordinary PCA loadings in absolute value, as many as variables were "
               "selected, normalized to unit length. The T-Rex Thresholded PCA of the paper.")
        .export_values();


    // =========================================================================
    // TRexSPCAControl
    // =========================================================================

    py::class_<TRexSPCAControl, tg::TRexGVSControl> spca_control_class(m, "TRexSPCAControl",
        "Control parameters of the T-Rex sparse PCA selector: the settings of TRexControl, those of "
        "TRexGVSControl for the T-Rex+GVS run of each component, and the loading assembly, on one level.\n"
        "\n"
        "A fresh control names solver_type TENET_AUG, the elastic net as a LASSO on row-augmented data, "
        "which is the form of the paper. TENET is the elastic net on the Gram matrix. The two solve the same "
        "elastic net problem and select the same variables, and any other solver raises ValueError.\n"
        "\n"
        "Three inherited settings follow a rule of the selector. gvs_type must be GVSType.EN (the default), and "
        "IEN raises ValueError, because the method is defined on the elastic net. lambda2_method is CV_1SE_CCD "
        "(default), CV_MIN_CCD, CV_1SE_SVD or CV_MIN_SVD, and the rules of the informed elastic net "
        "(CV_*_IEN_CCD and CV_*_TIK_SVD) raise ValueError. The L-loop strategies PERMUTATION and "
        "PERMUTATION_SEEDED are refused.\n"
        "\n"
        "lambda2: a negative value (default: -1) lets the rule lambda2_method choose it, 0 is the T-LASSO "
        "without the ridge part (the selector warns once), and a positive value is used as it is. A supplied "
        "value refers to the scale "
        "of the standardized columns. Under ScalingMode.ZSCORE the columns have the squared norm n - 1, so the "
        "same shrinkage needs the value times n - 1.\n"
        "\n"
        "cv_n_lambda is 1000 here and 100 in TRexGVSControl: a component regresses its PCA score, a response "
        "without noise, so the CV error falls toward the floor of the grid, and the finer grid keeps the 1SE "
        "pick off its last point.");
    spca_control_class
        .def(py::init<>())
        .def_readwrite("M", &TRexSPCAControl::M,
                       "Number of sparse principal components, 1 to min(n, p) (default: 2).")
        .def_readwrite("spca_mode",                  &TRexSPCAControl::spca_mode,
                       "Assembly of the sparse loading vectors (default: ACTIVE_SET).")
        .def_readwrite("lambda2_ridge_loadings", &TRexSPCAControl::lambda2_ridge_loadings,
                       "Ridge penalty of the loading assembly in ACTIVE_SET mode (default: 1e-6), at least 0. "
                       "The selector refuses a negative value in both modes. Not used in THRESHOLDED mode.");
    trex_py::def_keyword_init<TRexSPCAControl>(spca_control_class, "TRexSPCAControl");
    trex_py::def_copy<TRexSPCAControl>(spca_control_class);


    // =========================================================================
    // TRexSPCAResult
    // =========================================================================

    py::class_<TRexSPCAResult>(m, "TRexSPCAResult",
        "Result of the T-Rex sparse PCA selector. A component without a selected variable has a "
        "zero column in V and Z and the explained variance 0. The fields are read-only. "
        "It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def(py::init<>())
        .def_readonly("Z",            &TRexSPCAResult::Z,
                       "Scores of the sparse components (n x M): column m is the centered X times "
                       "column m of V.")
        .def_readonly("V",            &TRexSPCAResult::V,
                       "Sparse loadings (p x M), each column of unit L2 norm. In ACTIVE_SET mode the "
                       "non-zero entries of column m are the variables of active_sets[m]. In "
                       "THRESHOLDED mode they are the largest ordinary PCA loadings, as many as "
                       "active_sets[m] has entries, which can be other variables.")
        .def_readonly("active_sets",  &TRexSPCAResult::active_sets,
                       "Selected variables per component (list of M index lists, 0-based), the result "
                       "of the T-Rex+GVS runs, which aim to control the FDR. In THRESHOLDED "
                       "mode they can differ from the non-zero entries of V.")
        .def_readonly("adjusted_explained_variance",  &TRexSPCAResult::adjusted_explained_variance,
                       "Adjusted explained variance per component (length M): r_mm^2 / (n - 1), with "
                       "r_mm the m-th diagonal element of R in the QR decomposition Z = QR. The "
                       "adjustment accounts for sparse components that are not orthogonal.")
        .def_readonly("cumulative_explained_variance",&TRexSPCAResult::cumulative_explained_variance,
                       "Cumulative adjusted explained variance as a fraction of the total variance of "
                       "the centered X (length M), between 0 and 1. It is not the PEV of Definition 1 "
                       "of the paper, whose denominator (signal EV plus mixed EV) needs the true "
                       "support.")
        .def_readonly("mean_FDP_hat", &TRexSPCAResult::mean_FDP_hat,
                       "Mean of the FDP estimate of the selection of each component over the K random "
                       "experiments (length M): mean_FDP_hat of the T-Rex+GVS run of the component, the "
                       "mean of its jackknife pseudo-values. 0 for a component without a selected "
                       "variable. Empty before select().")
        .def_readonly("sd_FDP_hat", &TRexSPCAResult::sd_FDP_hat,
                       "Standard error of the FDP estimate of each component with respect to the K random "
                       "experiments (length M): sd_FDP_hat of the T-Rex+GVS run of the component. It "
                       "carries no confidence level. The M components belong to M responses, so the "
                       "entries are not pooled. Empty before select().")
        .def(trex_py::pickle_of<TRexSPCAResult>(
            &TRexSPCAResult::Z, &TRexSPCAResult::V, &TRexSPCAResult::active_sets,
            &TRexSPCAResult::adjusted_explained_variance, &TRexSPCAResult::cumulative_explained_variance,
            &TRexSPCAResult::mean_FDP_hat, &TRexSPCAResult::sd_FDP_hat));


    // =========================================================================
    // PyTRexSPCASelector (instance wrapper)
    // =========================================================================

    py::class_<PyTRexSPCASelector>(m, "TRexSPCASelector",
        "T-Rex sparse PCA selector (T-Rex+SPCA): sparse principal components whose non-zero\n"
        "loadings come from selections that aim to control the FDR. Each ordinary principal component is\n"
        "the response of a T-Rex+GVS run with the elastic net.\n"
        "\n"
        "Notes\n"
        "-----\n"
        "Steps. (1) X is centered and its first M ordinary principal components are computed (a\n"
        "PCA of the covariance, the columns are not scaled). (2) For each component, a T-Rex+GVS\n"
        "run with the elastic net and the component as response selects its variables at the\n"
        "target FDR. (3) The sparse loading vector is assembled from the selected set (see\n"
        "SPCAMode), and the scores of the sparse component are the centered X times the loading\n"
        "vector. (4) The explained variance is adjusted for components that are not orthogonal,\n"
        "by the QR decomposition of the scores.\n"
        "\n"
        "A component without a selected variable has a zero column in V and Z and the explained\n"
        "variance 0.\n"
        "\n"
        "L-loop strategies. STANDARD, HCONCAT, SKIPL and SEEDED of the T-Rex+GVS runs are\n"
        "supported. PERMUTATION and PERMUTATION_SEEDED are refused at construction, as by the\n"
        "T-Rex+GVS selector.\n"
        "\n"
        "Warnings. A warning of the T-Rex+GVS run of a component starts with the name of that\n"
        "run, \"TRexGVSSelector: \". The checks at construction speak under the name of this\n"
        "selector.\n"
        "\n"
        "References\n"
        "----------\n"
        "J. Machkour, A. Breloy, M. Muma, D. P. Palomar, and F. Pascal, \"Sparse PCA with false\n"
        "  discovery rate controlled variable selection,\" in Proc. IEEE 49th Int. Conf. Acoust.,\n"
        "  Speech, Signal Process. (ICASSP), 2024, pp. 9716–9720,\n"
        "  doi: 10.1109/ICASSP48485.2024.10448237.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n")
        .def(py::init<Eigen::Ref<Eigen::MatrixXd>, const TRexSPCAControl&>(),
             py::arg("X"),
             py::arg("spca_control") = TRexSPCAControl(),
             py::keep_alive<1, 2>(),
             "Construct the selector. X (n x p) is used without a copy and is centered in place "
             "during select() and restored on return. The control holds M, the number of sparse "
             "principal components, 1 to min(n, p), and tFDR, the target FDR level of each component, "
             "in [0, 1]. A negative seed of the control (default: -1) gives a run that is not "
             "reproducible, and component m (0-based) runs its T-Rex+GVS selection with seed + m. verbose prints "
             "one line per component (default: False), and the T-Rex+GVS runs stay quiet.")
        .def(py::init<const DesignArray&, const TRexSPCAControl&>(),
             py::arg("X").noconvert(),
             py::arg("spca_control") = TRexSPCAControl(),
             py::keep_alive<1, 2>(),
             "A design that is not writable is refused with ValueError: the selector centers the "
             "design in place and restores it on return, whatever the scaling mode.")
        .def("select",    &PyTRexSPCASelector::select, py::call_guard<py::gil_scoped_release>(),
             "Run the T-Rex sparse PCA selection. The GIL is released while it runs.")
        .def("can_select", &PyTRexSPCASelector::can_select,
             "Whether select() can still run. A selector runs once: True before a run, False after select(), also one "
             "that ended with an error.")
        .def("get_result", &PyTRexSPCASelector::get_result, py::return_value_policy::copy,
             "The TRexSPCAResult of the last select(), as a copy that Python owns: its arrays stay "
             "valid when the selector runs again or is gone, and nothing reaches back into the selector.");
}

// =====================================================================================
#endif /* End of TREX_PYTHON_TREX_SPCA_BINDINGS_HPP */
