// =====================================================================================
// trex_gvs_bindings.hpp - Pybind11 bindings for TRexGVSSelector
// =====================================================================================
#ifndef TREX_PYTHON_TREX_GVS_BINDINGS_HPP
#define TREX_PYTHON_TREX_GVS_BINDINGS_HPP
// =====================================================================================
/**
 * @file trex_gvs_bindings.hpp
 * @brief Pybind11 bindings for TRexGVSSelector.
 *
 */
// =====================================================================================

// std includes
#include <optional>

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "control_init.hpp"
#include "library_warnings.hpp"
#include "pickle_support.hpp"

// trex includes
#include <ml_methods/model_selection/lambda2_cv_diagnostics.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <utils/logging/logger.hpp>
#include "trex_core_bindings.hpp"

// =====================================================================================

namespace py = pybind11;
using namespace trex::trex_selector_methods::ad::trex_gvs;
using namespace trex::trex_selector_methods::ad::trex_core;
namespace gvs_sd = trex::trex_selector_methods::ad::utils::solver_dispatch;

// =====================================================================================

/**
 * @brief Python wrapper class for TRexGVSSelector leveraging zero-copy references.
 */
class PyTRexGVSSelector : public PyTRexSelector {
public:
    /**
     * @brief Zero-copy constructor for the PyTRexGVSSelector wrapper.
     *
     * @param X Reference to the design matrix (n × p).
     * @param y Reference to the response vector (n × 1).
     * @param gvs_control Control: the base settings and those of the group variable selection.
     */
    PyTRexGVSSelector(
        Eigen::Ref<Eigen::MatrixXd> X,
        const Eigen::Ref<const Eigen::VectorXd>& y,
        const TRexGVSControl& gvs_control
    ) {
        this->X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X.data(),
                                                                  X.rows(),
                                                                  X.cols());
        this->y_map_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(const_cast<double*>(y.data()),
                                                                  y.size());

        this->selector_ = trex_py::with_library_warnings([&]() {
            return std::make_unique<TRexGVSSelector>(*(this->X_map_), *(this->y_map_), gvs_control);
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
    PyTRexGVSSelector(
        const DesignArray& X,
        const Eigen::Ref<const Eigen::VectorXd>& y,
        const TRexGVSControl& gvs_control
    ) : PyTRexGVSSelector(selector_design_ref(X, gvs_control), y, gvs_control) {}

    /**
     * @brief Get the complete GVS selection result.
     */
    const TRexGVSResult& get_result() const {
        return static_cast<TRexGVSSelector*>(this->selector_.get())->get_result();
    }

    /** @brief The selector of the library, for the getters that read one field of the result. */
    const TRexGVSSelector& gvs_selector() const {
        return *static_cast<const TRexGVSSelector*>(this->selector_.get());
    }

    /**
     * @brief The lambda2 tuner health record of the last select().
     */
    const trex::ml_methods::model_selection::Lambda2CVDiagnostics&
    get_lambda2_cv_diagnostics() const {
        return static_cast<TRexGVSSelector*>(this->selector_.get())
            ->get_lambda2_cv_diagnostics();
    }
};


/**
 * @brief Binds the TRexGVSSelector and related configurations.
 *
 * @param m The Python module to bind against.
 */
inline void bind_trex_gvs(py::module& m) {
    py::enum_<GVSType>(m, "GVSType", "Penalty of the grouped selection of T-Rex+GVS.")
        .value("EN", GVSType::EN, "Elastic net (solver_type of the control: TENET or TENET_AUG).")
        .value("IEN", GVSType::IEN, "Informed elastic net, with the groups in the penalty (solver_type of the "
            "control: TIENET or TIENET_AUG, and the default TENET stands for TIENET).")
        .export_values();

    py::class_<trex::ml_methods::model_selection::Lambda2CVDiagnostics>(m, "Lambda2CVDiagnostics",
        "Health record of a lambda2 tuner run: whether it ran, its cost, the truncation-edge count, and the "
            "boundary-pick guard fields for the returned pick (grid_index / grid_size, at_grid_edge, profile_at_edge, "
            "boundary_pick). It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def(py::init<>())
        .def_readonly("ran", &trex::ml_methods::model_selection::Lambda2CVDiagnostics::ran, "A tuner ran (False: "
            "lambda2 came from the caller).")
        .def_readonly("seconds", &trex::ml_methods::model_selection::Lambda2CVDiagnostics::seconds, "Wall-clock "
            "seconds spent resolving lambda2.")
        .def_readonly("num_profile_at_edge",
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::num_profile_at_edge, "lambda2 "
            ""
            "values whose profiled lambda_1 optimum landed on a truncation edge (0 = healthy).")
        .def_readonly("support_cap", &trex::ml_methods::model_selection::Lambda2CVDiagnostics::support_cap, "Support "
            "cap (glmnet dfmax) applied, or -1 when disabled.")
        .def_readonly("dfmax_ratio", &trex::ml_methods::model_selection::Lambda2CVDiagnostics::dfmax_ratio, "IEN "
            "tuner: the support-cap ratio it was called with (cv_dfmax_ratio, as passed; <= 0 disabled the cap). 0 "
                "when "
            "no IEN-geometry tuner ran.")
        .def_readonly("low_dimensional", &trex::ml_methods::model_selection::Lambda2CVDiagnostics::low_dimensional,
            "p "
            ""
            "<= cap: the cap was inert.")
        // Boundary-pick guard: the chosen pick on its grid.
        .def_readonly("grid_index", &trex::ml_methods::model_selection::Lambda2CVDiagnostics::grid_index, "0-based "
            "index of the returned lambda2 on the tuner's grid (-1: no tuner ran).")
        .def_readonly("grid_size", &trex::ml_methods::model_selection::Lambda2CVDiagnostics::grid_size, "Number of "
            "lambda2 grid points searched (0: no tuner ran).")
        .def_readonly("at_grid_edge", &trex::ml_methods::model_selection::Lambda2CVDiagnostics::at_grid_edge, "The "
            "returned lambda2 is the first or last grid point: the grid boundary, not a CV optimum.")
        .def_readonly("profile_at_edge", &trex::ml_methods::model_selection::Lambda2CVDiagnostics::profile_at_edge,
            "IEN "
            ""
            "tuner: the profiled lambda_1 optimum of the chosen lambda2 sat on the truncation edge of the lambda_1 "
            "path.")
        .def_readonly("profile_at_support_cap",
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::profile_at_support_cap, "IEN "
            ""
            "tuner: profile_at_edge, and that edge is the support cap (raise cv_dfmax_ratio to move it).")
        .def_readonly("boundary_pick", &trex::ml_methods::model_selection::Lambda2CVDiagnostics::boundary_pick,
            "at_grid_edge "
            ""
            "or profile_at_edge: the selector warned once and returned the pick unchanged.")
        .def(trex_py::pickle_of<trex::ml_methods::model_selection::Lambda2CVDiagnostics>(
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::ran,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::seconds,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::num_profile_at_edge,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::support_cap,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::dfmax_ratio,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::low_dimensional,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::grid_index,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::grid_size,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::at_grid_edge,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::profile_at_edge,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::profile_at_support_cap,
            &trex::ml_methods::model_selection::Lambda2CVDiagnostics::boundary_pick));

    py::enum_<GVSLambda2Method>(m, "GVSLambda2Method", "Rule for auto-selecting the ridge parameter lambda2 "
        "when lambda2 < 0.")
        .value("CV_1SE_SVD", GVSLambda2Method::CV_1SE_SVD, "JacobiSVD ridge CV, 1-SE rule.")
        .value("CV_MIN_SVD", GVSLambda2Method::CV_MIN_SVD, "JacobiSVD ridge CV, minimum-CV-error rule.")
        .value("CV_1SE_CCD", GVSLambda2Method::CV_1SE_CCD, "Coordinate-descent ridge CV, glmnet-faithful 1-SE "
            "rule "
            "(default).")
        .value("CV_MIN_CCD", GVSLambda2Method::CV_MIN_CCD, "Coordinate-descent ridge CV, glmnet-faithful minimum "
            "rule.")
        .value("CV_1SE_IEN_CCD", GVSLambda2Method::CV_1SE_IEN_CCD, "IEN-geometry coordinate-descent CV (lambda1 "
            "profiled, group-consuming), 1-SE rule. IEN default.")
        .value("CV_MIN_IEN_CCD", GVSLambda2Method::CV_MIN_IEN_CCD, "IEN-geometry coordinate-descent CV (lambda1 "
            "profiled, group-consuming), minimum rule.")
        .value("CV_1SE_TIK_SVD", GVSLambda2Method::CV_1SE_TIK_SVD, "Generalized-Tikhonov SVD ridge CV (IEN "
            "geometry), 1-SE rule.")
        .value("CV_MIN_TIK_SVD", GVSLambda2Method::CV_MIN_TIK_SVD, "Generalized-Tikhonov SVD ridge CV (IEN "
            "geometry), minimum rule.")
        .export_values();

    py::class_<TRexGVSControl, TRexControl> gvs_control_class(
        m, "TRexGVSControl",
        "Control parameters for TRexGVSSelector: the "
        "settings of TRexControl and the group settings on one level. A fresh control names the solver TENET, "
        "where TRexControl names TLARS. Two base settings follow a rule of the selector: solver_type names "
        "TENET or TENET_AUG with gvs_type EN and TIENET or TIENET_AUG with IEN, where the default TENET stands "
        "for TIENET, and the L-loop strategies PERMUTATION and PERMUTATION_SEEDED are refused.");
    gvs_control_class
        .def(py::init<>())
        .def_readwrite("gvs_type",    &TRexGVSControl::gvs_type,    "Penalty of the grouped selection: EN "
            "(elastic net, default) or IEN (informed elastic net).")
        .def_readwrite("corr_max",    &TRexGVSControl::corr_max,    "Correlation threshold of the automatic "
            "clustering (default 0.5, in [0, 1]). The dendrogram is cut at the height 1 - corr_max. With Single "
            "linkage "
            "(default) no two variables of different clusters correlate above corr_max. With Complete linkage every "
            "two variables of one cluster correlate at least at corr_max, and variables of different clusters can "
            "exceed it.")
        .def_readwrite("hc_linkage",  &TRexGVSControl::hc_linkage,
            "Linkage of the hierarchical clustering: SINGLE (default), COMPLETE, AVERAGE or WPGMA. Used when no\n"
            "groups are supplied. Ward is rejected, because the correlation distance 1 - |cor| is not "
            "Euclidean. The centroid and median linkages are rejected as well, because they are not reducible.")
        .def_readwrite("lambda2", &TRexGVSControl::lambda2, "Ridge L2 penalty (default -1; < 0 = auto-select, 0 = "
            "pure TLASSO with a warning, > 0 = fixed). The value must be finite. A supplied value refers to the "
            "scale of the "
            "standardized columns. Under "
            "ScalingMode.ZSCORE the columns have the squared norm n - 1, so the same shrinkage needs the value "
            "times n - 1.")
        .def_readwrite("lambda2_method", &TRexGVSControl::lambda2_method, "Rule for auto-selecting lambda2 "
            "when lambda2 < 0 (default CV_1SE_CCD). On the IEN track the constructor turns this default into "
            "CV_1SE_IEN_CCD, and the IEN-geometry rules (CV_*_IEN_CCD, CV_*_TIK_SVD) are refused on the EN track.")
        .def_readwrite("cv_n_folds", &TRexGVSControl::cv_n_folds, "Number of folds for cross-validated "
            "lambda2 selection, 2 to n (default 10). When a rule will choose lambda2, the selector checks the "
            "folds and the grid sizes of the rule at construction.")
        .def_readwrite("cv_n_lambda", &TRexGVSControl::cv_n_lambda, "Number of points on the lambda2 grid "
            "of the rules CV_*_SVD, CV_*_CCD and CV_*_TIK_SVD (default 100, as in cv.glmnet, and 1000 in "
            "TRexSPCAControl). The rules CV_*_IEN_CCD use cv_n_lambda2.")
        .def_readwrite("cv_n_lambda1", &TRexGVSControl::cv_n_lambda1, "IEN-geometry CD tuners (CV_*_IEN_CCD): "
            "points on the profiled lambda_1 path per lambda2 value (default 40).")
        .def_readwrite("cv_dfmax_ratio", &TRexGVSControl::cv_dfmax_ratio, "IEN-geometry CD tuners "
            "(CV_*_IEN_CCD): support cap as a fraction of the smallest fold's training size (default 0.8; <= 0 "
                "disables "
            "the cap; larger values allow larger supports at a higher tuner cost; must be finite).")
        .def_readwrite("cv_n_lambda2", &TRexGVSControl::cv_n_lambda2, "IEN-geometry CD tuners: points on the "
            "lambda2 grid (default 100).")
        .def_readwrite("cv_seed", &TRexGVSControl::cv_seed, "Seed for the CV fold-permutation RNG (-1, the "
            "default, derives it from the T-Rex seed, and a value >= 0 replaces it for the folds only).")
        .def_readwrite("prior_groups", &TRexGVSControl::prior_groups, "Manually specified group assignments: "
            "one entry per variable, numbered 0 to M - 1 without gaps. Empty (default) clusters the variables. "
            "prior_groups of TRexDAControl has another form, a list of label vectors.")
        .def_readwrite("group_labels", &TRexGVSControl::group_labels, "Optional human-readable cluster names "
            "(size must equal number of clusters).")
        .def_readwrite("tenet_aug_use_lars", &TRexGVSControl::tenet_aug_use_lars, "For the augmented "
            "solvers, solver_type TENET_AUG or TIENET_AUG: use a pure-LARS inner "
            "solver that never drops variables, as trex(type = \"lar\") of the 1.x versions of the R package does "
            "(default False). Ignored for TENET and TIENET.");
    trex_py::def_keyword_init<TRexGVSControl>(gvs_control_class, "TRexGVSControl");
    trex_py::def_copy<TRexGVSControl>(gvs_control_class);

    py::class_<TRexGVSResult, TRexResult>(m, "TRexGVSResult",
        "TRexResult "
        ""
        "extended with GVS-specific fields. "
        "It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def_readonly("lambda2_used", &TRexGVSResult::lambda2_used, "lambda2 of the last "
            "select(): the supplied value, or the pick of the cross-validation rule lambda2_method. -1 before "
            "a run.")
        .def_readonly("gvs_type", &TRexGVSResult::gvs_type, "Penalty of the grouped selection "
            "that was applied, EN or IEN.")
        .def_readonly("num_groups", &TRexGVSResult::num_groups, "Number of groups M, "
            "supplied or found by the clustering.")
        .def_readonly("hc_linkage_used", &TRexGVSResult::hc_linkage_used, "Origin of the groups: "
            "\"prior\" when they were supplied, else the linkage of the clustering, \"single\", \"complete\", "
            "\"average\" or \"wpgma\".")
        .def_readonly("assigned_groups", &TRexGVSResult::assigned_groups, "Group assignment vector "
            "(0-based "
            "group index per predictor).")
        .def_readonly("group_labels", &TRexGVSResult::group_labels, "Names of the groups "
            "(length num_groups), or an empty list when none were supplied.")
        .def_readonly("lambda2_cv_diagnostics", &TRexGVSResult::lambda2_cv_diagnostics, "Health record of the lambda2 "
            "tuner (Lambda2CVDiagnostics).")
        .def(trex_py::pickle_of<TRexGVSResult>(
            TREX_PY_RESULT_MEMBERS, &TRexGVSResult::lambda2_used, &TRexGVSResult::gvs_type,
            &TRexGVSResult::num_groups, &TRexGVSResult::hc_linkage_used, &TRexGVSResult::assigned_groups,
            &TRexGVSResult::group_labels, &TRexGVSResult::lambda2_cv_diagnostics));

    py::class_<PyTRexGVSSelector, PyTRexSelector>(m, "TRexGVSSelector",
        "T-Rex selector for grouped variable selection (T-Rex+GVS): variable selection for groups of\n"
        "highly correlated variables that aims to control the FDR.\n"
        "\n"
        "Notes\n"
        "-----\n"
        "The solver. solver_type of the control names it on both tracks: TENET (default) or TENET_AUG\n"
        "on the EN track, TIENET or TIENET_AUG on the IEN track, where the default TENET stands for\n"
        "TIENET. Every other solver is refused at construction, also TLARS, the default of TRexControl.\n"
        "\n"
        "L-loop strategies. The selector supports STANDARD, HCONCAT, SKIPL and SEEDED, and SEEDED\n"
        "equals STANDARD here. PERMUTATION and PERMUTATION_SEEDED are refused, because a row\n"
        "permutation destroys the covariance of the dummies within a cluster.\n"
        "\n"
        "References\n"
        "----------\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"False discovery rate control for grouped\n"
        "  variable selection in high-dimensional linear models using the T-Knock filter,\" in\n"
        "  Proc. 30th Eur. Signal Process. Conf. (EUSIPCO), 2022, pp. 892–896,\n"
        "  doi: 10.23919/EUSIPCO55093.2022.9909883.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The informed elastic net for fast grouped\n"
        "  variable selection and FDR control in genomics research,\" in Proc. IEEE 9th Int.\n"
        "  Workshop Comput. Adv. Multi-Sensor Adapt. Process. (CAMSAP), 2023, pp. 466–470,\n"
        "  doi: 10.1109/CAMSAP58249.2023.10403489.\n"
        "H. Zou and T. Hastie, \"Regularization and variable selection via the elastic net,\" J. R.\n"
        "  Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,\n"
        "  doi: 10.1111/j.1467-9868.2005.00503.x.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n")
        .def(py::init<Eigen::Ref<Eigen::MatrixXd>, const Eigen::Ref<const Eigen::VectorXd>&, const TRexGVSControl&>(),
             py::arg("X"), py::arg("y"), py::arg("gvs_control") = TRexGVSControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             "Construct the GVS selector. X and y are accessed zero-copy via Eigen::Map. A solver that does not\n"
             "fit the track raises ValueError. A negative seed of the control (default: -1) gives a run that\n"
             "is not reproducible.")
        .def(py::init<const DesignArray&, const Eigen::Ref<const Eigen::VectorXd>&, const TRexGVSControl&>(),
             py::arg("X").noconvert(), py::arg("y"), py::arg("gvs_control") = TRexGVSControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             kReaderSelectorDoc.c_str())
        .def("get_result", &PyTRexGVSSelector::get_result, "Return the TRexGVSResult of the last select().")
        .def("get_lambda2_cv_diagnostics", &PyTRexGVSSelector::get_lambda2_cv_diagnostics,
            "Return the lambda2 tuner health record of the last select().")
        .def("get_gvs_type", [](const PyTRexGVSSelector& self) { return self.gvs_selector().get_gvs_type(); },
            "Penalty of the grouped selection that the last run applied.")
        .def("get_lambda2_used", [](const PyTRexGVSSelector& self) { return self.gvs_selector().get_lambda2_used(); },
            "lambda2 of the last run: the supplied value or the pick of the rule lambda2_method.")
        .def("get_num_groups", [](const PyTRexGVSSelector& self) { return self.gvs_selector().get_num_groups(); },
            "Number of groups M of the last run, supplied or found by the clustering.")
        .def("get_hc_linkage_used",
            [](const PyTRexGVSSelector& self) { return self.gvs_selector().get_hc_linkage_used(); },
            "Origin of the groups of the last run: 'prior' or the linkage of the clustering.")
        .def("get_assigned_groups",
            [](const PyTRexGVSSelector& self) { return self.gvs_selector().get_assigned_groups(); },
            "0-based group of each variable in the last run (length p).")
        .def("get_group_labels", [](const PyTRexGVSSelector& self) { return self.gvs_selector().get_group_labels(); },
            "Labels of the groups, empty when none were supplied.");
}
// =====================================================================================
#endif /* End of TREX_PYTHON_TREX_GVS_BINDINGS_HPP */
