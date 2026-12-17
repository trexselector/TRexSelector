// =====================================================================================
// trex_screening_biobanks_bindings.hpp - Pybind11 bindings for TRexBiobankScreeningSelector
// =====================================================================================
#ifndef TREX_PYTHON_TREX_SCREENING_BIOBANKS_BINDINGS_HPP
#define TREX_PYTHON_TREX_SCREENING_BIOBANKS_BINDINGS_HPP
// =====================================================================================
/**
 * @file trex_screening_biobanks_bindings.hpp
 * @brief Pybind11 bindings for TRexBiobankScreeningSelector.
 *
 */
// =====================================================================================

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "control_init.hpp"
#include "library_warnings.hpp"
#include "pickle_support.hpp"

// trex includes
#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>
#include "trex_core_bindings.hpp"
#include "trex_screen_bindings.hpp"

// =====================================================================================

namespace py = pybind11;
using namespace trex::trex_selector_methods::ad::trex_screening;
using namespace trex::trex_selector_methods::ad::trex_biobank_screening;

// =====================================================================================

/**
 * @brief Response matrix Y from an array that is taken as it is.
 *
 * The selector only reads Y, so an array that is not writable serves. An
 * array that is not two-dimensional is left to the next overload.
 *
 * @param Y Response array, typically not writable.
 *
 * @return Reference to the array's buffer.
 */
inline Eigen::Ref<Eigen::MatrixXd> response_ref(const DesignArray& Y) {
    if (Y.ndim() != 2) { throw py::reference_cast_error(); }
    return reader_design_map(Y, false, "Y", "");
}

// =====================================================================================

/**
 * @brief Python wrapper class for TRexBiobankScreeningSelector leveraging zero-copy references.
 */
class PyBiobankScreenTRex {
private:
    /** @brief Map for the design matrix (X) */
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> X_map_;

    /** @brief Map for the response vector (y) when single phenotype mapping is used. */
    std::unique_ptr<Eigen::Map<Eigen::VectorXd>> y_map_1d_;

    /** @brief Map for the response matrix (Y) when multiple phenotype mapping is used. */
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> Y_map_2d_;

    /** @brief Pointer to the underlying TRexBiobankScreeningSelector selector instance. */
    std::unique_ptr<TRexBiobankScreeningSelector> selector_;

public:

    /**
     * @brief Zero-copy constructor for single phenotype mapping.
     *
     * @param X Reference to the design matrix (n × p).
     * @param y Reference to the response vector (n × 1).
     * @param biobank_screening_control Control: the base settings, those of the screening runs and
     *        the two FDR bounds.
     */
    PyBiobankScreenTRex(
        Eigen::Ref<Eigen::MatrixXd> X,
        const Eigen::Ref<const Eigen::VectorXd>& y,
        const TRexBiobankScreeningControl& biobank_screening_control
    ) {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X.data(),
                                                                  X.rows(),
                                                                  X.cols());

        y_map_1d_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(const_cast<double*>(y.data()),
                                                                     y.size());

        selector_ = trex_py::with_library_warnings([&]() {
            return std::make_unique<TRexBiobankScreeningSelector>(*X_map_, *y_map_1d_, biobank_screening_control);
        });
    }


    /**
     * @brief Zero-copy constructor for multiple phenotype mapping.
     */
    PyBiobankScreenTRex(
        Eigen::Ref<Eigen::MatrixXd> X,
        Eigen::Ref<Eigen::MatrixXd> Y,
        const TRexBiobankScreeningControl& biobank_screening_control
    ) {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X.data(),
                                                                  X.rows(),
                                                                  X.cols());

        Y_map_2d_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(Y.data(),
                                                                     Y.rows(),
                                                                     Y.cols());

        selector_ = trex_py::with_library_warnings([&]() {
            return std::make_unique<TRexBiobankScreeningSelector>(*X_map_, *Y_map_2d_, biobank_screening_control);
        });
    }

    /**
     * @brief Zero-copy constructors on a design that is not writable.
     *
     * Accepted under ScalingMode::NONE, where the inner selectors write
     * nothing into the design, and refused under L2 and ZSCORE.
     *
     * @param X Design array, taken as it is (n × p).
     */
    PyBiobankScreenTRex(
        const DesignArray& X,
        const Eigen::Ref<const Eigen::VectorXd>& y,
        const TRexBiobankScreeningControl& biobank_screening_control
    ) : PyBiobankScreenTRex(selector_design_ref(X, biobank_screening_control), y,
                            biobank_screening_control) {}

    PyBiobankScreenTRex(
        const DesignArray& X,
        Eigen::Ref<Eigen::MatrixXd> Y,
        const TRexBiobankScreeningControl& biobank_screening_control
    ) : PyBiobankScreenTRex(selector_design_ref(X, biobank_screening_control), Y,
                            biobank_screening_control) {}

    /**
     * @brief Zero-copy constructors on a response matrix that is not
     *        writable. The selector only reads Y.
     *
     * @param Y Response array, taken as it is (n × q).
     */
    PyBiobankScreenTRex(
        Eigen::Ref<Eigen::MatrixXd> X,
        const DesignArray& Y,
        const TRexBiobankScreeningControl& biobank_screening_control
    ) : PyBiobankScreenTRex(X, response_ref(Y), biobank_screening_control) {}

    PyBiobankScreenTRex(
        const DesignArray& X,
        const DesignArray& Y,
        const TRexBiobankScreeningControl& biobank_screening_control
    ) : PyBiobankScreenTRex(selector_design_ref(X, biobank_screening_control), response_ref(Y),
                            biobank_screening_control) {}


    /**
     * @brief Execute the Biobank Screening mapping for the loaded phenotype.
     */
    /** @brief Whether select() can still run (TRexBiobankScreeningSelector::can_select()). */
    bool can_select() const { return selector_->can_select(); }

    TRexBiobankScreeningResult screen_phenotype() {
        return trex_py::with_library_warnings([&]() { return selector_->screen_phenotype(); });
    }


    /**
     * @brief Execute multi-phenotype bounds sequence mapping.
     */
    std::vector<TRexBiobankScreeningResult> screen_phenotypes() {
        return trex_py::with_library_warnings([&]() { return selector_->screen_phenotypes(); });
    }


    /**
     * @brief Summary statistics of results of the screening.
     */
    TRexBiobankScreeningStatistics get_statistics(
        const std::vector<TRexBiobankScreeningResult>& results) const {
        return selector_->get_statistics(results);
    }
};


/**
 * @brief Binds the TRexBiobankScreeningSelector and related configurations.
 *
 * @param m The Python module to bind against.
 */
inline void bind_trex_screening_biobanks(py::module& m) {
    py::class_<TRexBiobankScreeningControl, TRexScreeningControl> biobank_screening_control_class(
        m, "TRexBiobankScreeningControl",
        "Control parameters for TRexBiobankScreeningSelector: the settings of TRexControl, those of "
        "TRexScreeningControl for the screening runs, and the two FDR bounds, on one level. The base settings "
        "serve the screening runs and the fallback T-Rex selector. use_bootstrap_ci has no effect, because the "
        "biobank screening computes the ordinary and the bootstrap variant for every phenotype. The L-loop "
        "strategies HCONCAT and SKIPL are refused, as by TRexScreeningSelector.");
    biobank_screening_control_class
        .def(py::init<>())
        .def_readwrite("lower_bound_FDR", &TRexBiobankScreeningControl::lower_bound_FDR, "Lower bound of the accepted "
            "range of the FDR estimate of the screening (default 0.05). An estimate below it suggests too little "
            "power.")
        .def_readwrite("upper_bound_FDR", &TRexBiobankScreeningControl::upper_bound_FDR, "Upper bound of the accepted "
            "range of the FDR estimate of the screening (default 0.15). An estimate above it suggests too many "
            "false discoveries. The selector refuses bounds outside 0 <= lower_bound_FDR <= upper_bound_FDR <= 1.");
    trex_py::def_keyword_init<TRexBiobankScreeningControl>(biobank_screening_control_class,
                                                           "TRexBiobankScreeningControl");
    trex_py::def_copy<TRexBiobankScreeningControl>(biobank_screening_control_class);

    py::class_<TRexBiobankScreeningResult>(m, "TRexBiobankScreeningResult", "Result of screening a single "
        "phenotype. select() returns one for a response vector and a list of them for a response matrix. "
        "It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def_readonly("phenotype_index", &TRexBiobankScreeningResult::phenotype_index, "0-based column index of the "
            "screened phenotype.")
        .def_readonly("selected_indices", &TRexBiobankScreeningResult::selected_indices, "0-based indices of selected "
            "predictors.")
        .def_readonly("estimated_FDR", &TRexBiobankScreeningResult::estimated_FDR, "FDR level of the final selection: "
            "the estimate of the accepted screening variant, or, for a fallback result, the target level "
            "tFDR, at which the T-Rex selector aims to control the FDR. An estimate can equal the target, so "
            "fallback_used tells the two cases apart.")
        .def_readonly("method_used", &TRexBiobankScreeningResult::method_used, "Method that gave the final selection: "
            "'Screen-TRex (ordinary)', 'Screen-TRex (bootstrap-CI)' or 'T-Rex (fallback)'.")
        .def_readonly("estimated_FDR_ordinary", &TRexBiobankScreeningResult::estimated_FDR_ordinary,
            "Estimated FDR of the ordinary screening, stored for every phenotype, a fallback result included.")
        .def_readonly("estimated_FDR_bootstrap", &TRexBiobankScreeningResult::estimated_FDR_bootstrap,
            "Estimated FDR of the bootstrap screening, stored for every phenotype, a fallback result included.")
        .def_readonly("selected_indices_ordinary",
            &TRexBiobankScreeningResult::selected_indices_ordinary,
            "Selected indices of the ordinary screening (0-based), stored for every phenotype, also when another "
            "method gave the final selection.")
        .def_readonly("selected_indices_bootstrap",
            &TRexBiobankScreeningResult::selected_indices_bootstrap,
            "Selected indices of the bootstrap screening (0-based), stored for every phenotype, also when another "
            "method gave the final selection.")
        .def_readonly("fallback_used", &TRexBiobankScreeningResult::fallback_used,
            "True if the fallback T-Rex selector gave the final selection. estimated_FDR then holds the target "
            "level and not an estimate.")
        .def(trex_py::pickle_of<TRexBiobankScreeningResult>(
            &TRexBiobankScreeningResult::phenotype_index, &TRexBiobankScreeningResult::selected_indices,
            &TRexBiobankScreeningResult::estimated_FDR, &TRexBiobankScreeningResult::method_used,
            &TRexBiobankScreeningResult::estimated_FDR_ordinary,
            &TRexBiobankScreeningResult::estimated_FDR_bootstrap,
            &TRexBiobankScreeningResult::selected_indices_ordinary,
            &TRexBiobankScreeningResult::selected_indices_bootstrap, &TRexBiobankScreeningResult::fallback_used));

    py::class_<TRexBiobankScreeningStatistics>(m, "TRexBiobankScreeningStatistics", "Summary statistics of "
        "results of the biobank screening, from get_statistics(). "
        "It can be pickled, and the pickle loads in the version of the package that wrote it.")
        .def_readonly("num_phenotypes", &TRexBiobankScreeningStatistics::num_phenotypes,
            "Number of phenotypes.")
        .def_readonly("num_ordinary_used", &TRexBiobankScreeningStatistics::num_ordinary_used,
            "Phenotypes whose result came from the ordinary screening.")
        .def_readonly("num_bootstrap_used", &TRexBiobankScreeningStatistics::num_bootstrap_used,
            "Phenotypes whose result came from the bootstrap screening.")
        .def_readonly("num_trex_used", &TRexBiobankScreeningStatistics::num_trex_used,
            "Phenotypes whose result came from the fallback T-Rex selector.")
        .def_readonly("avg_estimated_FDR", &TRexBiobankScreeningStatistics::avg_estimated_FDR,
            "Average of estimated_FDR over the phenotypes: the estimates of the screening results and "
            "the target level of the fallback results.")
        .def_readonly("avg_num_selected", &TRexBiobankScreeningStatistics::avg_num_selected,
            "Average number of selected variables over the phenotypes.")
        .def(trex_py::pickle_of<TRexBiobankScreeningStatistics>(
            &TRexBiobankScreeningStatistics::num_phenotypes, &TRexBiobankScreeningStatistics::num_ordinary_used,
            &TRexBiobankScreeningStatistics::num_bootstrap_used, &TRexBiobankScreeningStatistics::num_trex_used,
            &TRexBiobankScreeningStatistics::avg_estimated_FDR, &TRexBiobankScreeningStatistics::avg_num_selected));

    py::class_<PyBiobankScreenTRex>(m, "TRexBiobankScreeningSelector",
        "Biobank screening with the T-Rex selector: per phenotype the fast screening\n"
        "(T-Rex+Screening), and the T-Rex selector as fallback when no FDR estimate of the\n"
        "screening lies in the accepted range or the accepted selection is empty.\n"
        "\n"
        "Notes\n"
        "-----\n"
        "Decision rule per phenotype. The screening gives two FDR estimates, the one of its\n"
        "ordinary variant and the one of its bootstrap variant. A variant is accepted when its\n"
        "estimate lies in [lower_bound_FDR, upper_bound_FDR]. Of two accepted variants the one\n"
        "with the larger estimate is taken, and the bootstrap variant on a tie. With no accepted\n"
        "variant the T-Rex selector runs at the target tFDR of the control, and so it does when the\n"
        "taken variant selected nothing (step 2.3 of Algorithm 1). The estimate of an empty\n"
        "selection is 0.\n"
        "\n"
        "Both estimates come from one set of K experiments. The screening runs once, and the\n"
        "bootstrap variant is derived from its coefficients.\n"
        "\n"
        "L-loop strategies. STANDARD (default), SEEDED, PERMUTATION and PERMUTATION_SEEDED, as for\n"
        "TRexScreeningSelector. HCONCAT and SKIPL are refused.\n"
        "\n"
        "Warnings. A warning of a run that the screening builds starts with the name of that\n"
        "run, \"TRexScreeningSelector: \" for the screening of a phenotype and \"TRexSelector: \"\n"
        "for the fallback. The checks at construction speak under the name of this selector.\n"
        "\n"
        "References\n"
        "----------\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"False discovery rate control for fast\n"
        "  screening of large-scale genomics biobanks,\" in Proc. 22nd IEEE Statist. Signal\n"
        "  Process. Workshop (SSP), 2023, pp. 666–670, doi: 10.1109/SSP53291.2023.10207957.\n"
        "F. Scheidt, J. Machkour, and M. Muma, \"Solving FDR-controlled sparse regression problems\n"
        "  with five million variables on a laptop,\" in Proc. IEEE 9th Int. Workshop Comput. Adv.\n"
        "  Multi-Sensor Adapt. Process. (CAMSAP), 2023, pp. 116–120,\n"
        "  doi: 10.1109/CAMSAP58249.2023.10403478.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n")
        .def(py::init<Eigen::Ref<Eigen::MatrixXd>,
                      const Eigen::Ref<const Eigen::VectorXd>&,
                      const TRexBiobankScreeningControl&>(),
             py::arg("X"), py::arg("y"),
             py::arg("biobank_screening_control") = TRexBiobankScreeningControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             "Construct for a single phenotype (1-D y). X and y are accessed zero-copy. A negative seed "
             "of the control (default: -1) gives a run that is not reproducible. tFDR of the control is the "
             "target of the fallback T-Rex selector.")
        .def(py::init<Eigen::Ref<Eigen::MatrixXd>, Eigen::Ref<Eigen::MatrixXd>, const TRexBiobankScreeningControl&>(),
             py::arg("X"), py::arg("Y"),
             py::arg("biobank_screening_control") = TRexBiobankScreeningControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             "Construct for multiple phenotypes (2-D Y). X and Y are accessed zero-copy. Phenotype i (0-based) "
             "runs with seed + i, so the phenotypes draw independent dummies and a single phenotype is reproduced "
             "by a single-phenotype run with that seed.")
        .def(py::init<const DesignArray&,
                      const Eigen::Ref<const Eigen::VectorXd>&,
                      const TRexBiobankScreeningControl&>(),
             py::arg("X").noconvert(), py::arg("y"),
             py::arg("biobank_screening_control") = TRexBiobankScreeningControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             ("Single phenotype (1-D y). " + kReaderSelectorDoc).c_str())
        .def(py::init<const DesignArray&, Eigen::Ref<Eigen::MatrixXd>, const TRexBiobankScreeningControl&>(),
             py::arg("X").noconvert(), py::arg("Y"),
             py::arg("biobank_screening_control") = TRexBiobankScreeningControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             ("Multiple phenotypes (2-D Y). " + kReaderSelectorDoc).c_str())
        .def(py::init<Eigen::Ref<Eigen::MatrixXd>, const DesignArray&, const TRexBiobankScreeningControl&>(),
             py::arg("X"), py::arg("Y").noconvert(),
             py::arg("biobank_screening_control") = TRexBiobankScreeningControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             "Multiple phenotypes (2-D Y) with a response matrix that is not writable, for example the "
             "to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Y must be a "
             "Fortran-contiguous float64 array and is accessed zero-copy. The selector only reads Y.")
        .def(py::init<const DesignArray&, const DesignArray&, const TRexBiobankScreeningControl&>(),
             py::arg("X").noconvert(), py::arg("Y").noconvert(),
             py::arg("biobank_screening_control") = TRexBiobankScreeningControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             ("Multiple phenotypes (2-D Y) with X and Y that are not writable. The selector only reads Y. " +
              kReaderSelectorDoc).c_str())
        .def("can_select", &PyBiobankScreenTRex::can_select,
             "Whether select() can still run. A selector runs once: True before a run, False after select(), also one "
             "that ended with an error.")
        .def("screen_phenotype", &PyBiobankScreenTRex::screen_phenotype, py::call_guard<py::gil_scoped_release>(),
            "Run screening for the single loaded phenotype.")
        .def("get_statistics", &PyBiobankScreenTRex::get_statistics, py::arg("results"),
             "Summary statistics of results of select() (a list of TRexBiobankScreeningResult), "
             "as get_statistics() of the C++ library computes them.")
        .def("screen_phenotypes", &PyBiobankScreenTRex::screen_phenotypes, py::call_guard<py::gil_scoped_release>(),
            "Run screening for all loaded phenotypes.");

// =====================================================================================
}
// =====================================================================================
#endif /* End of TREX_PYTHON_TREX_SCREENING_BIOBANKS_BINDINGS_HPP */
