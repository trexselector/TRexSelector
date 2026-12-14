// =====================================================================================
// bindings.cpp - Core Python bindings for TRexSelector
// =====================================================================================
/**
 * @file bindings.cpp
 *
 * @brief Main Pybind11 entry point for the TRexSelector Python package.
 *        Constructs the modules, binds the core TRexSelector orchestrator,
 *        and orchestrates the inclusion of other sub-module bindings.
 */
// =====================================================================================

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

// trexselector project utils include
#include <utils/logging/logger.hpp>

// project
#include "library_warnings.hpp"
#include "tsolver_bindings.hpp"
#include "ml_bindings.hpp"
#include "clustering_bindings.hpp"
#include "trex_core_bindings.hpp"
#include "utils_bindings.hpp"
#include "metrics_bindings.hpp"

// Extracted Subclass bindings
#include "trex_da_bindings.hpp"
#include "trex_gvs_bindings.hpp"
#include "trex_screen_bindings.hpp"
#include "trex_screening_biobanks_bindings.hpp"
#include "trex_spca_bindings.hpp"
#include "trex_tikhonov_bindings.hpp"

// =====================================================================================

namespace py = pybind11;

// =====================================================================================
// Sub-Module Export Definitions
// =====================================================================================

PYBIND11_MODULE(_core, m) {
    m.doc() = "Core C++ bindings for TRexSelector";

    // The progress lines of the library go to sys.stdout, so a notebook shows them and print() keeps its order
    trex::utils::logging::InfoChannel::instance().set_receiver(&trex_py::write_to_python);

    // Define submodules mapping to C++ directories. The solver and selector
    // trees carry one submodule per dummy mechanism, mirroring
    // cpp/src/tsolvers/{ad,vd,sd} and cpp/src/trex_selector_methods/{ad,vd,sd}:
    // `ad` (augmented dummies) is the classical family bound today; `vd`
    // (virtual dummies) and `sd` (sparse dummies) join once validated.
    py::module m_utils = m.def_submodule("utils", "Utility classes and functions");
    py::module m_metrics = m.def_submodule("metrics",
        "Metrics that evaluate a selection against the true support. The index vectors selected_indices "
        "and true_support hold every index once, and the functions do not check this. A repeated index of "
        "the selection counts once as a true positive and each time as a false positive, so the precision "
        "and the FDP of such a selection no longer sum to one.");
    py::module m_ml = m.def_submodule("ml_methods", "Machine learning methods");
    py::module m_tsolvers = m.def_submodule("tsolvers",
                                            "Terminating solvers, one submodule per dummy mechanism");
    py::module m_tsolvers_ad = m_tsolvers.def_submodule("ad",
        "Augmented-dummy (AD) T-solvers: the classical family running on [X, D]");
    py::module m_tsm = m.def_submodule("trex_selector_methods",
                                       "T-Rex selectors, one submodule per dummy mechanism");
    py::module m_tsm_ad = m_tsm.def_submodule("ad",
        "Augmented-dummy (AD) T-Rex selectors: classical, DA, GVS, screening, SPCA, Tikhonov");

    // Call external binder functions
    bind_trex_core(m_tsm_ad);
    bind_tsolvers_module(m_tsolvers_ad);
    bind_ml_methods(m_ml);
    bind_utils_module(m_utils);
    bind_metrics_module(m_metrics);

    // Bind the extracted subclass logic tightly mapping to the AD selectors
    bind_trex_da(m_tsm_ad);
    bind_trex_gvs(m_tsm_ad);           // registers Lambda2CVDiagnostics (shared with Tikhonov)
    bind_trex_screen(m_tsm_ad);
    bind_trex_screening_biobanks(m_tsm_ad);
    bind_trex_spca(m_tsm_ad);
    bind_trex_tikhonov(m_tsm_ad);

    // Bind Hierarchical clustering as a submodule of m_ml
    py::module m_clustering = m_ml.def_submodule("clustering",
                                                 "Hierarchical clustering algorithms");
    trex::python_bindings::bind_clustering(m_clustering);

    // The check of a design, for the selectors of the package, which take the array as it is
    m.def("_require_design",
          [](const py::object& X, const std::string& name) -> py::array { return require_design(X, name.c_str()); },
          py::arg("X"), py::arg("name") = "X",
          "Return X if the library can read it without a copy: a float64 array in Fortran order. "
          "Raise TypeError for another object, with the text that names the conversion.");
}

// =====================================================================================
