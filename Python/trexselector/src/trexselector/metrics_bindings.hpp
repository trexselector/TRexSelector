// =====================================================================================
// metrics_bindings.hpp - Pybind11 bindings for the metrics of a selection
// =====================================================================================
#ifndef TREX_PYTHON_METRICS_BINDINGS_HPP
#define TREX_PYTHON_METRICS_BINDINGS_HPP
// =====================================================================================
/**
 * @file metrics_bindings.hpp
 * @brief Pybind11 bindings for the metrics that evaluate a selection against the
 *        true support.
 */
// =====================================================================================

// std includes
#include <limits>
#include <locale>
#include <sstream>
#include <string>

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>

// metrics include
#include <metrics/metrics.hpp>
#include <utils/number_text.hpp>

// =====================================================================================

namespace py = pybind11;

// =====================================================================================

/**
 * @brief Binds the functions of trex::metrics and the summary struct.
 *
 * @param m The Python module to bind against.
 */
inline void bind_metrics_module(py::module& m) {
    using trex::metrics::MetricsSummary;

    // =================================================================================
    // Summary struct
    // =================================================================================
    py::class_<MetricsSummary>(m, "MetricsSummary",
        "The counts and the rates of a selection against the true support, as summary() "
        "returns them. Every field has the value of the function of its name.")
        .def_readonly("true_positives", &MetricsSummary::true_positives,
            "Number of selected variables that are active.")
        .def_readonly("false_positives", &MetricsSummary::false_positives,
            "Number of selected variables that are not active.")
        .def_readonly("false_negatives", &MetricsSummary::false_negatives,
            "Number of active variables that are not selected.")
        .def_readonly("fdp", &MetricsSummary::fdp, "False discovery proportion, fdp().")
        .def_readonly("tpp", &MetricsSummary::tpp,
            "True positive proportion, tpp(). It equals the recall.")
        .def_readonly("precision", &MetricsSummary::precision, "Precision, precision().")
        .def_readonly("f1", &MetricsSummary::f1, "F1 score, f1().")
        .def("__repr__", [](const MetricsSummary& s) {
            namespace text = trex::utils::text;
            std::ostringstream out;
            out.imbue(std::locale::classic());
            out << "MetricsSummary(true_positives=" << s.true_positives
                << ", false_positives=" << s.false_positives
                << ", false_negatives=" << s.false_negatives
                << ", fdp=" << text::number(s.fdp) << ", tpp=" << text::number(s.tpp)
                << ", precision=" << text::number(s.precision) << ", f1=" << text::number(s.f1) << ")";
            return out.str();
        });

    // =================================================================================
    // Counts
    // =================================================================================
    m.def("true_positives",
          &trex::metrics::true_positives,
          py::arg("selected_indices"), py::arg("true_support"),
          "Number of true positives: the selected variables that are active.");

    m.def("false_positives",
          &trex::metrics::false_positives,
          py::arg("selected_indices"), py::arg("true_support"),
          "Number of false positives: the selected variables that are not active.");

    m.def("false_negatives",
          &trex::metrics::false_negatives,
          py::arg("selected_indices"), py::arg("true_support"),
          "Number of false negatives: the active variables that are not selected.");

    // =================================================================================
    // FDP and TPP
    // =================================================================================
    m.def("fdp",
          &trex::metrics::fdp,
          py::arg("selected_indices"), py::arg("true_support"),
          "False discovery proportion (FDP) of a set of selected indices: "
          "FDP = |false positives| / max(|selected variables|, 1).");

    m.def("tpp",
          &trex::metrics::tpp,
          py::arg("selected_indices"), py::arg("true_support"),
          "True positive proportion (TPP) of a set of selected indices: "
          "TPP = |true positives| / max(|active variables|, 1).");

    m.def("fdp_dense", [](const Eigen::VectorXd& beta_hat,
        const Eigen::VectorXd& beta, double eps) {
        return trex::metrics::fdp_dense(beta_hat, beta, eps);
    }, py::arg("beta_hat"),
    py::arg("beta"),
    py::arg("eps") = std::numeric_limits<double>::epsilon(),
    "False discovery proportion (FDP) of an estimated coefficient vector against the true "
    "one. A coefficient with |value| <= eps counts as zero, and eps is machine epsilon by "
    "default.");

    m.def("tpp_dense", [](const Eigen::VectorXd& beta_hat,
        const Eigen::VectorXd& beta, double eps) {
        return trex::metrics::tpp_dense(beta_hat, beta, eps);
    }, py::arg("beta_hat"),
    py::arg("beta"),
    py::arg("eps") = std::numeric_limits<double>::epsilon(),
    "True positive proportion (TPP) of an estimated coefficient vector against the true "
    "one. A coefficient with |value| <= eps counts as zero, and eps is machine epsilon by "
    "default.");

    // =================================================================================
    // Precision, recall and the F1 score
    // =================================================================================
    m.def("precision",
          &trex::metrics::precision,
          py::arg("selected_indices"), py::arg("true_support"),
          "Precision of a set of selected indices: |true positives| / |selected variables|, "
          "and 0 for an empty selection.");

    m.def("recall",
          &trex::metrics::recall,
          py::arg("selected_indices"), py::arg("true_support"),
          "Recall of a set of selected indices: |true positives| / |active variables|, "
          "and 0 for an empty support.");

    m.def("f1_score",
          &trex::metrics::f1_score,
          py::arg("precision"), py::arg("recall"),
          "F1 score of two given values, the harmonic mean of a precision and a recall, and 0 "
          "when both values are 0. f1() computes it for a set of selected indices.");

    m.def("f1",
          &trex::metrics::f1,
          py::arg("selected_indices"), py::arg("true_support"),
          "F1 score of a set of selected indices, the harmonic mean of its precision and its "
          "recall, and 0 when no selected variable is active.");

    // =================================================================================
    // Summary
    // =================================================================================
    m.def("summary",
          &trex::metrics::summary,
          py::arg("selected_indices"), py::arg("true_support"),
          "All counts and rates of a selection in one call, for the loop of a simulation "
          "study. Returns a MetricsSummary with the three counts, FDP, TPP, precision and F1.");
}

// =====================================================================================
#endif /* End of TREX_PYTHON_METRICS_BINDINGS_HPP */
// =====================================================================================
