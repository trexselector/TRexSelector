// =====================================================================================
// trex_core_bindings.hpp - Core Python bindings for TRexSelector classes
// =====================================================================================
#ifndef TREX_PYTHON_TREX_CORE_BINDINGS_HPP
#define TREX_PYTHON_TREX_CORE_BINDINGS_HPP
// =====================================================================================
/**
 * @file trex_core_bindings.hpp
 *
 * @brief Pybind11 bindings for the core TRexSelector algorithms and configurations.
 */
// =====================================================================================

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "library_warnings.hpp"
#include "pickle_support.hpp"

// Core TRexSelector includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_solver_dispatch.hpp>
#include <utils/datageneration/utils_dummygen.hpp>

// binding helpers
#include "control_init.hpp"
#include "deprecation.hpp"
#include "design_views.hpp"

// std includes
#include <numbers>

// =====================================================================================

namespace py = pybind11;
using namespace trex::trex_selector_methods::ad::trex_core;

// =====================================================================================

/**
 * @brief Design of a selector from an array that is taken as it is.
 *
 * @param X            Design array, typically not writable.
 * @param trex_control Control parameters that hold the scaling mode.
 *
 * @return Reference to the array's buffer.
 *
 * @throws py::value_error under a scaling mode that writes into a design
 *         that is not writable.
 */
inline Eigen::Ref<Eigen::MatrixXd> selector_design_ref(
    const DesignArray& X,
    const TRexControl& trex_control
) {
    namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
    return reader_design_map(X, dn::writes_design(trex_control.scaling_mode), "X", kSelectorDesignRule);
}

// =====================================================================================
// Core Class Mapping Wrapper
// =====================================================================================

/**
 * @brief Python wrapper class for TRexSelector leveraging zero-copy references.
 *
 * @details Retains references to the underlying numpy arrays via Eigen::Map without performing
 *          unnecessary deep copies of the data, analogous to the solver wrappers.
 */
class PyTRexSelector {
protected:
    PyTRexSelector() = default;
public:
    virtual ~PyTRexSelector() = default;
protected:
    /** @brief Map for the original design matrix (X) */
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> X_map_;

    /** @brief Map for the response vector (y) */
    std::unique_ptr<Eigen::Map<Eigen::VectorXd>> y_map_;

    /** @brief Pointer to the underlying core orchestrator instance */
    std::unique_ptr<TRexSelector> selector_;

public:
    /**
     * @brief Zero-copy constructor for the TRexSelector wrapper.
     *
     * @param X Reference to the design matrix (n × p).
     * @param y Reference to the response vector (n × 1), copied by the selector.
     * @param trex_control Control parameters of the algorithm.
     */
    PyTRexSelector(
        Eigen::Ref<Eigen::MatrixXd> X,
        const Eigen::Ref<const Eigen::VectorXd>& y,
        const TRexControl& trex_control
    ) {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X.data(),
                                                                  X.rows(),
                                                                      X.cols());
        // The selector copies y, so a read-only y is taken and the map only hands it over
        y_map_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(const_cast<double*>(y.data()),
                                                                  y.size());

        selector_ = trex_py::with_library_warnings([&]() {
            return std::make_unique<TRexSelector>(*X_map_, *y_map_, trex_control);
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
    PyTRexSelector(
        const DesignArray& X,
        const Eigen::Ref<const Eigen::VectorXd>& y,
        const TRexControl& trex_control
    ) : PyTRexSelector(selector_design_ref(X, trex_control), y, trex_control) {}

    /**
     * @brief Execute the full selection algorithm.
     *
     * @return TRexResult Containing all solution structures, selected variables,
     *         and thresholds.
     */
    virtual TRexResult select() {
        return trex_py::with_library_warnings([&]() { return selector_->select(); });
    }

    /** @brief Whether select() can still run (TRexSelector::can_select()). */
    bool can_select() const { return selector_->can_select(); }

    /** @brief Give X back before select() (idempotent; no-op after select()). */
    void restore() { selector_->restore(); }

    /** @brief Number of dummies used by the last select() (the L-loop's calibration). */
    std::size_t get_num_dummies() const noexcept { return selector_->get_num_dummies(); }

    /** @brief Get target FDR level. */
    double get_tFDR() const { return selector_->get_tFDR(); }

    /** @brief Get number of random experiments K. */
    std::size_t get_K() const { return selector_->get_K(); }

    /** @brief Get the cap of the dummy multiplier (max_dummy_multiplier). */
    std::size_t get_max_dummy_multiplier() const { return selector_->get_max_dummy_multiplier(); }

    /** @brief Check whether the bound on the stopping time is on (use_max_T_stop). */
    bool get_use_max_T_stop() const { return selector_->get_use_max_T_stop(); }

    /** @brief Check if the stagnation stop is enabled. */
    bool get_tloop_stagnation_stop() const { return selector_->get_tloop_stagnation_stop(); }

    /** @brief Get means of the design matrix columns. */
    const Eigen::VectorXd& get_X_means() const { return selector_->get_X_means(); }

    /** @brief Get the scale divisors of the design matrix columns. */
    const Eigen::VectorXd& get_X_scales() const { return selector_->get_X_scales(); }

    /** @brief Get mean of the response vector. */
    double get_y_mean() const { return selector_->get_y_mean(); }

    /** @brief Get selected variables as a binary vector. */
    const Eigen::VectorXi& get_selected_var() const { return selector_->get_selected_var(); }

    /** @brief Get indices of selected variables. */
    const std::vector<std::size_t>& get_selected_indices() const { return selector_->get_selected_indices(); }

    /** @brief Get number of selected variables. */
    std::size_t get_num_selected() const { return selector_->get_num_selected(); }

    /** @brief Get the stopping time T_stop at which the T-loop stopped. */
    std::size_t get_T_stop() const { return selector_->get_T_stop(); }

    /** @brief Get the stopping time T* of the selection (TRexResult::T_star). */
    std::size_t get_T_star() const { return selector_->get_T_star(); }

    /** @brief The result of the run, assembled from the state of the selector. */
    TRexResult get_result() const { return selector_->get_result(); }

    /** @brief Get the voting grid. */
    const Eigen::VectorXd& get_voting_grid() const { return selector_->get_voting_grid(); }

    /** @brief Get voting threshold. */
    double get_v_thresh() const { return selector_->get_v_thresh(); }

    /** @brief Get FDP hat matrix. */
    const Eigen::MatrixXd& get_FDP_hat_mat() const { return selector_->get_FDP_hat_mat(); }

    /** @brief Get Phi matrix. */
    const Eigen::MatrixXd& get_Phi_mat() const { return selector_->get_Phi_mat(); }

    /** @brief Get the numbers of selected variables (TRexResult::R_mat). */
    const Eigen::MatrixXd& get_R_mat() const { return selector_->get_R_mat(); }

    /** @brief Get Phi prime vector. */
    const Eigen::VectorXd& get_Phi_prime() const { return selector_->get_Phi_prime(); }

    /** @brief Get the mean of the FDP estimate of the selection (TRexResult::mean_FDP_hat). */
    double get_mean_FDP_hat() const { return selector_->get_mean_FDP_hat(); }

    /** @brief Get the standard error of the FDP estimate of the selection (TRexResult::sd_FDP_hat). */
    double get_sd_FDP_hat() const { return selector_->get_sd_FDP_hat(); }

    /** @brief Get dummy multiplier L. */
    std::size_t get_dummy_multiplier_L() const { return selector_->get_dummy_multiplier_L(); }
};


/**
 * @brief Binds the TRexSelector core configurations and main wrapper object.
 *
 * @param m_tsm The submodule to bind against.
 */
inline void bind_trex_core(py::module& m_tsm) {
    namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;
    namespace dg = trex::utils::datageneration::dummygen;
    namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;

    // Bind ScalingMode enum
    py::enum_<dn::ScalingMode>(m_tsm, "ScalingMode",
        "Working-design convention of the T-Rex selectors. L2 and ZSCORE center X and y and "
        "scale the columns of X (dummies follow); NONE leaves X and y exactly as supplied "
        "(user-managed centering and scaling, e.g. a pre-normalized design or an intercept-free "
        "dictionary), with the dummies kept on the unit-L2 standard.")
        .value("L2",     dn::ScalingMode::L2,     "Divide each centered column by its L2 norm (unit L2 norm).")
        .value("ZSCORE", dn::ScalingMode::ZSCORE, "Divide each centered column by its sample SD (n-1); glmnet "
            "standardize=TRUE convention.")
        .value("NONE",   dn::ScalingMode::NONE,   "Leave X and y untouched (no centering, no scaling); the design "
            "should be unit-L2-commensurate since the dummies keep the unit-L2 standard. A design pre-normalized with "
            "normalize_design() selects under NONE with precentered=True exactly what the raw design selects under "
            "L2.")
        .export_values();

    // The parameters of the selectors' normalization, and normalize_design(), the library's own
    // normalization of copies of X and y. Its result keeps the copies in the object: X and y are
    // writable views of it, so they go to a selector as they are.
    py::class_<dn::NormalizationParams>(m_tsm, "NormalizationParams",
        "The parameters of the selectors' normalization of a design: scaling_mode, X_means, X_scales "
        "(the per-column divisors: L2 norms for L2, sample SDs for ZSCORE, ones for NONE) and y_mean.")
        .def_readonly("scaling_mode", &dn::NormalizationParams::scaling_mode, "The mode of the normalization.")
        .def_readonly("X_means", &dn::NormalizationParams::X_means, "The column means of X (zeros under NONE).")
        .def_readonly("X_scales", &dn::NormalizationParams::X_scales,
                      "The per-column divisors of X (ones under NONE).")
        .def_readonly("y_mean", &dn::NormalizationParams::y_mean, "The mean of y (0 under NONE).");

    py::class_<dn::NormalizedDesign>(m_tsm, "NormalizedDesign",
        "The result of normalize_design(): the normalized copies X and y and their NormalizationParams "
        "params.")
        // Read-only properties: a setter of another shape would free the buffer that earlier views and a
        // selector built on them still use. The arrays themselves stay writable views.
        .def_property_readonly("X",
            [](dn::NormalizedDesign& self) -> Eigen::MatrixXd& { return self.X; },
            py::return_value_policy::reference_internal,
            "The normalized copy of X (a writable, Fortran-ordered view of the object). The attribute "
            "cannot be set, so the buffer lives as long as the object.")
        .def_property_readonly("y",
            [](dn::NormalizedDesign& self) -> Eigen::VectorXd& { return self.y; },
            py::return_value_policy::reference_internal,
            "The centered copy of y (a writable view of the object). The attribute cannot be set.")
        .def_readonly("params", &dn::NormalizedDesign::params,
                      "The parameters of the normalization (NormalizationParams).");

    m_tsm.def("normalize_design",
        [](const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::Ref<const Eigen::VectorXd>& y,
           dn::ScalingMode scaling_mode, double eps, std::optional<int> n_threads) {
            return trex_py::with_library_warnings([&]() {
                return dn::normalize_design(X, y, scaling_mode, eps,
                                            n_threads.value_or(trex::utils::openmp::get_num_threads()));
            });
        },
        py::arg("X"), py::arg("y"),
        py::arg("scaling_mode") = dn::ScalingMode::L2,
        py::arg("eps") = 1e-6,
        py::arg("n_threads") = py::none(),
        "Apply the selectors' data normalization to copies of X and y and return a NormalizedDesign "
        "with the normalized copies X and y and their parameters params (scaling_mode, X_means, "
        "X_scales, y_mean). Under ScalingMode.NONE the copies equal the inputs and the parameters are "
        "the identity. X and y stay unchanged. eps is the dead-column threshold on the working L2 norm "
        "(the selectors use the solver tolerance, default 1e-6). n_threads is the thread budget of the "
        "column passes (None: the library's default budget, utils.get_num_threads(), initially 1). "
        "Raises ValueError when X and y differ in their number of rows, on a non-finite entry or a dead "
        "column (constant under L2 / ZSCORE, all-zero under NONE), naming the column (0-based).");

    // Bind LLoopStrategy enum
    py::enum_<LLoopStrategy>(m_tsm, "LLoopStrategy", "L-loop strategy controlling how dummy variables are constructed "
        "in each experiment.")
        .value("SKIPL", LLoopStrategy::SKIPL, "Stored, one-shot: fixed dummies = max_dummy_multiplier * p.")
        .value("STANDARD", LLoopStrategy::STANDARD, "Stored; fresh dummies at each L-loop iteration (default).")
        .value("HCONCAT", LLoopStrategy::HCONCAT, "Stored; the dummy matrices grow by p columns per L step (faster, "
            "nearly the same FDR in simulations, not the same selection as STANDARD).")
        .value("PERMUTATION", LLoopStrategy::PERMUTATION, "Stored base dummy matrix + deterministic row permutations "
            "per experiment.")
        .value("PERMUTATION_SEEDED", LLoopStrategy::PERMUTATION_SEEDED, "Seed-derived base + row permutations per "
            "experiment; nothing stored.")
        .value("SEEDED", LLoopStrategy::SEEDED, "The storage-free twin of STANDARD: fresh dummies at every L step, "
            "re-derived from the seed per experiment and bit-identical to STANDARD for the same seed; nothing stored.")
        .export_values();

    // Bind TSolverType enum
    py::enum_<disp::TSolverType>(m_tsm, "TSolverType", "Solver algorithm variants available for T-Rex.")
        .value("TLARS",      disp::TSolverType::TLARS,      "Terminating LARS.")
        .value("TLASSO",     disp::TSolverType::TLASSO,     "Terminating LASSO.")
        .value("TENET",      disp::TSolverType::TENET,      "Terminating Elastic Net.")
        .value("TSTEPWISE",  disp::TSolverType::TSTEPWISE,  "Terminating Stepwise.")
        .value("TSTAGEWISE", disp::TSolverType::TSTAGEWISE, "Terminating Stagewise.")
        .value("TOMP",       disp::TSolverType::TOMP,       "Terminating OMP.")
        .value("TGP",        disp::TSolverType::TGP,        "Terminating Gradient Pursuit.")
        .value("TACGP",      disp::TSolverType::TACGP,      "Terminating Approximate Conjugate Gradient Pursuit.")
        .value("TMP",        disp::TSolverType::TMP,        "Terminating Matching Pursuit.")
        .value("TNCGMP",     disp::TSolverType::TNCGMP,     "Terminating Norm-Corrected Generalized Matching "
            "Pursuit.")
        .value("TOOLS",      disp::TSolverType::TOOLS,      "Terminating Orthogonal Least Squares.")
        .value("TAFS",       disp::TSolverType::TAFS,       "Terminating AFS.")
        .value("TENET_AUG",  disp::TSolverType::TENET_AUG,  "Terminating Elastic Net via augmented LASSO; "
            "accepted wherever TENET runs (LASSO inner path standard, LARS via tenet_aug_use_lars).")
        .value("TIENET",     disp::TSolverType::TIENET,     "Terminating Informed Elastic Net, native pathwise "
            "(GVS-only, gvs_type=IEN; IEN default).")
        .value("TIENET_AUG", disp::TSolverType::TIENET_AUG, "Terminating Informed Elastic Net via augmented "
            "LASSO "
            "(GVS-only, gvs_type=IEN).")
        .value("TIKNET",     disp::TSolverType::TIKNET,     "Terminating Tikhonov Net, native pathwise "
            "(sparse-K, "
            "FOLDED; TRexTikhonovSelector only).")
        .export_values();

    // Bind TSolverParams struct
    py::class_<disp::TSolverParams>(m_tsm, "TSolverParams", "Hyperparameters for the selected T-Rex "
        "solver.")
        .def(py::init<>())
        .def_readwrite("lambda2",       &disp::TSolverParams::lambda2,       "L2 penalty for ENET-type "
            "solvers (default 0.1). T-Rex+GVS, T-Rex+SPCA and T-Rex+Tikhonov read the lambda2 of their own control "
            "and not this one, which they do not check. The other selectors refuse a negative value and NaN.")
        .def_readwrite("rho_afs",       &disp::TSolverParams::rho_afs,       "Shrinkage step size for AFS "
            "solver in (0, 1] (default 0.3).")
        .def_readwrite("ncgmp_variant", &disp::TSolverParams::ncgmp_variant, "NCGMP variant: 0 = LINE_SEARCH "
            "(default), 1 = FULLY_CORRECTIVE.")
        .def_readwrite("tol",           &disp::TSolverParams::tol,           "Numerical tolerance of the "
            "selector (default 1e-6), positive and finite: the threshold of its own comparisons and the "
            "tolerance of the solvers in its random experiments. A stand-alone solver defaults to machine "
            "epsilon (TSolverOptions.tol). The two tolerances serve different purposes and differ on purpose.")
        .def_readwrite("exch_tie_alpha", &disp::TSolverParams::exch_tie_alpha, "Exchangeable-tie band width "
            "of the greedy solvers (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS) in pairwise ranking-noise sd "
            "units. -1 (default): the selector decides. TRexDASelector runs with 0.25, every other selector without "
            "the band. 0 = off, also under T-Rex+DA. The path solvers and the stepwise and stagewise solvers "
            "ignore the option.")
        .def_readwrite("exch_tie_floor", &disp::TSolverParams::exch_tie_floor, "Minimum |correlation| for "
            "exchangeable-tie candidates in [0, 1) (default 0.5), and a value outside it is clamped into the range; "
            "ignored "
            "unless exch_tie_alpha > 0.")
        .def_readwrite("tenet_aug_use_lars", &disp::TSolverParams::tenet_aug_use_lars, "TENET_AUG: False "
            "(default) = standard LASSO inner path; True = optional pure-LARS inner path that never drops "
            "variables. T-Rex+GVS and T-Rex+SPCA read the field of their own control and not this one.");

    // Bind DummyDistribution (wraps C++ dummygen::DummyDistribution)
    py::class_<dg::DummyDistribution> dummy_dist(m_tsm, "DummyDistribution",
        "Specification of the dummy variable distribution injected by T-Rex.\n"
        "\n"
        "References\n"
        "----------\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n"
        "E. Mammen, \"Bootstrap and wild bootstrap for high dimensional linear models,\" Ann.\n"
        "  Statist., vol. 21, no. 1, pp. 255–285, 1993, doi: 10.1214/aos/1176349025.\n");

    py::enum_<dg::DummyDistribution::Type>(dummy_dist, "Type",
        "Dummy distribution type enumeration.")
        .value("NORMAL",                      dg::DummyDistribution::Type::NORMAL)
        .value("UNIFORM",                     dg::DummyDistribution::Type::UNIFORM)
        .value("RADEMACHER",                  dg::DummyDistribution::Type::RADEMACHER)
        .value("STUDENT_T",                    dg::DummyDistribution::Type::STUDENT_T)
        .value("LAPLACE",                     dg::DummyDistribution::Type::LAPLACE)
        .value("GUMBEL",                      dg::DummyDistribution::Type::GUMBEL)
        .value("TRIANGLE",                    dg::DummyDistribution::Type::TRIANGLE)
        .value("UNIFORM_SPHERE",               dg::DummyDistribution::Type::UNIFORM_SPHERE)
        .value("MAMMEN",                      dg::DummyDistribution::Type::MAMMEN)
        .value("CONSTRAINED_SPARSE_RADEMACHER", dg::DummyDistribution::Type::CONSTRAINED_SPARSE_RADEMACHER)
        .value("LOGISTIC",                    dg::DummyDistribution::Type::LOGISTIC)
        .export_values();

    dummy_dist
        .def(py::init<>(), "Default constructor: Normal distribution.")
        .def_static("normal",     &dg::DummyDistribution::normal,     "Create Normal distribution.")
        .def_static("rademacher", &dg::DummyDistribution::rademacher, "Create Rademacher distribution.")
        .def_static("mammen",     &dg::DummyDistribution::mammen,
            py::arg("p1") = (std::sqrt(5.0) + 1.0) / (2.0 * std::sqrt(5.0)),
            py::arg("p2") = (std::sqrt(5.0) - 1.0) / (2.0 * std::sqrt(5.0)),
            "Create Mammen two-point distribution.")
        .def_static("uniform", &dg::DummyDistribution::uniform,
            py::arg("a") = std::sqrt(3.0),
            "Create Uniform U(-a, a) distribution.")
        .def_static("student_t", &dg::DummyDistribution::student_t,
            py::arg("df") = 5.0,
            "Create Student's t-distribution.")
        .def_static("laplace", &dg::DummyDistribution::laplace,
            py::arg("location") = 0.0, py::arg("scale") = 1.0 / std::sqrt(2.0),
            "Create Laplace distribution.")
        .def_static("gumbel", &dg::DummyDistribution::gumbel,
            py::arg("location") = 0.0, py::arg("scale") = 1.0,
            "Create Gumbel distribution.")
        .def_static("triangle", &dg::DummyDistribution::triangle,
            py::arg("a") = -std::sqrt(6.0), py::arg("b") = 0.0, py::arg("c") = std::sqrt(6.0),
            "Create Triangle distribution.")
        .def_static("uniform_sphere", &dg::DummyDistribution::uniform_sphere,
            py::arg("dim") = 3,
            "Create Uniform distribution on the unit d-sphere.")
        .def_static("constrained_sparse_rademacher", &dg::DummyDistribution::constrained_sparse_rademacher,
            py::arg("s") = 0.1,
            "Create Constrained Sparse Rademacher distribution: an entry is +1 or -1 with probability s / 2 each "
            "and 0 otherwise, s in (0, 1] (default 0.1), and s = 1 gives the Rademacher distribution.")
        .def_static("logistic", &dg::DummyDistribution::logistic,
            py::arg("location") = 0.0, py::arg("scale") = std::sqrt(3.0) / std::numbers::pi,
            "Create Logistic distribution.")
        .def("get_type", &dg::DummyDistribution::get_type, "Get the distribution type.")
        .def_readwrite("uniform_a",                       &dg::DummyDistribution::uniform_a,
            "Half-range of the uniform distribution U(-a, a) (default sqrt(3)).")
        .def_readwrite("student_t_df",                    &dg::DummyDistribution::student_t_df,
            "Degrees of freedom of Student's t-distribution (default 5).")
        .def_readwrite("laplace_location",                &dg::DummyDistribution::laplace_location,
            "Location of the Laplace distribution (default 0).")
        .def_readwrite("laplace_scale",                   &dg::DummyDistribution::laplace_scale,
            "Scale of the Laplace distribution (default 1 / sqrt(2)).")
        .def_readwrite("gumbel_location",                 &dg::DummyDistribution::gumbel_location,
            "Location of the Gumbel distribution (default 0).")
        .def_readwrite("gumbel_scale",                    &dg::DummyDistribution::gumbel_scale,
            "Scale of the Gumbel distribution (default 1).")
        .def_readwrite("triangle_a",                      &dg::DummyDistribution::triangle_a,
            "Lower bound of the triangle distribution (default -sqrt(6)).")
        .def_readwrite("triangle_b",                      &dg::DummyDistribution::triangle_b,
            "Mode of the triangle distribution (default 0).")
        .def_readwrite("triangle_c",                      &dg::DummyDistribution::triangle_c,
            "Upper bound of the triangle distribution (default sqrt(6)).")
        .def_readwrite("sphere_dim",                      &dg::DummyDistribution::sphere_dim,
            "Dimension of the sphere of the uniform sphere distribution (default 3).")
        .def_readwrite("mammen_param_p1",                 &dg::DummyDistribution::mammen_param_p1,
            "Probability of the point -(sqrt(5) - 1) / 2 of the Mammen distribution.")
        .def_readwrite("mammen_param_p2",                 &dg::DummyDistribution::mammen_param_p2,
            "Probability of the point (sqrt(5) + 1) / 2 of the Mammen distribution.")
        .def_readwrite("constrained_sparse_rademacher_s", &dg::DummyDistribution::constrained_sparse_rademacher_s,
            "Sparsity parameter s of the constrained sparse Rademacher distribution in (0, 1] (default 0.1).")
        .def_readwrite("logistic_location",               &dg::DummyDistribution::logistic_location,
            "Location of the logistic distribution (default 0).")
        .def_readwrite("logistic_scale",                  &dg::DummyDistribution::logistic_scale,
            "Scale of the logistic distribution (default sqrt(3) / pi).");

    // Bind TRexControl
    py::class_<TRexControl> trex_control_class(m_tsm, "TRexControl", "Control of the T-Rex selector: the target "
        "FDR level tFDR, the settings of the algorithm, the seed and the output verbose. Every selector takes its "
        "data and one control, which derives from this one. Construct it with keywords, "
        "TRexControl(tFDR=0.2, K=50, seed=42), or set the fields.");
    trex_control_class
        .def(py::init<>())
        .def_readwrite("tFDR", &TRexControl::tFDR,
            "Target FDR level in [0, 1] (default 0.1). T-Rex+Screening estimates the FDR and does not use it.")
        .def_readwrite("K", &TRexControl::K,
            "Number of random experiments (default 20, at least 2).")
        .def_readwrite("max_dummy_multiplier", &TRexControl::max_dummy_multiplier, "Cap of the dummy "
            "multiplier L: the L-loop adds dummies up to this multiple of p (default 10).")
        .def_readwrite("use_max_T_stop", &TRexControl::use_max_T_stop, "If true (default), the T-loop ends at "
            "ceil(n / 2) at the latest. If false, it can run up to the number of dummies.")
        .def_readwrite("opt_thresh", &TRexControl::opt_thresh,
            "Reference voting level of the L-loop (default 0.75, in [0, 1]). The L-loop raises L until "
            "the FDP estimate at the largest voting level that does not exceed opt_thresh is at or "
            "below tFDR.")
        .def_readwrite("lloop_strategy", &TRexControl::lloop_strategy,
            "L-loop strategy (default STANDARD). STANDARD draws fresh dummies at every L step, as the 1.x "
            "versions do. HCONCAT keeps the dummies of the earlier steps and appends p columns per step, "
            "which is faster. The two gave nearly the same FDR in simulations and can select differently. See "
            "LLoopStrategy for the others.")
        .def_readwrite("tloop_stagnation_stop", &TRexControl::tloop_stagnation_stop,
                       "T-loop early stopping when the selection stagnates. None (default) resolves by solver "
                       "family: off for the path solvers (TLARS, TLASSO, TENET, TENET_AUG, TIENET, TIENET_AUG "
                       "and TIKNET), which terminate on their own, as in the 1.x "
                       "versions and the T-Rex paper, and on for the greedy solvers (TSTEPWISE, TSTAGEWISE, TOMP, "
                       "TGP, TACGP, TMP, TNCGMP, TOOLS, TAFS), which otherwise run into a noise trap. Set True or "
                       "False to override.")
        .def_readwrite("tloop_max_stagnant_steps", &TRexControl::tloop_max_stagnant_steps,
            "Number of T steps in a row without a growing selection that ends the T-loop under the "
            "stagnation stop (default 5, at least 1). The selection is counted at the highest voting "
            "level whose FDP estimate does not exceed tFDR.")
        .def_readwrite("parallel_rnd_experiments", &TRexControl::parallel_rnd_experiments,
                       "Run the K random experiments in parallel (default False: in sequence). Inside a "
                       "parallel run every solver runs serially; the lean L-loop strategies (SEEDED, "
                       "PERMUTATION, PERMUTATION_SEEDED) always run their experiments in sequence.")
        .def_readwrite("use_memory_mapping",  &TRexControl::use_memory_mapping,
            "Keep the dummy matrices in memory-mapped files instead of in memory (default False).")
        .def_readwrite("max_outer_threads",   &TRexControl::max_outer_threads,
                       "Threads of the parallel K-loop (default 1; a whole number of at least 1), capped at "
                       "K. Ignored while parallel_rnd_experiments is False.")
        .def_readwrite("max_inner_threads",   &TRexControl::max_inner_threads,
                       "Thread budget of the solvers' own passes over the design (default 1, serial; a whole "
                       "number of at least 1). Live when the experiments run in sequence; inside a parallel "
                       "run the solvers stay serial. A pass splits only above about a million entries.")
        .def_readwrite("solver_type",         &TRexControl::solver_type,
            "Solver of the random experiments (default TLARS). The plain selector takes every solver of "
            "TSolverType but three: TIENET and TIENET_AUG run in TRexGVSSelector with GVSType.IEN alone, and "
            "TIKNET runs in TRexTikhonovSelector alone. The other selectors refuse the three at construction.")
        .def_readwrite("solver_params",       &TRexControl::solver_params,       "Hyperparameters for the "
            "selected solver.")
        .def_readwrite("scaling_mode",        &TRexControl::scaling_mode,        "Working-design convention: "
            "L2 (default) or ZSCORE center X and y and scale X; NONE leaves X and y as supplied (user-managed; dummies "
            "keep the unit-L2 standard). Non-finite entries and dead columns are rejected in every mode (ValueError). "
            "L2 and ZSCORE standardize X in place and restore it, so X must be writable. NONE writes nothing into X, "
            "so an array that is not writable serves (the view of a READ_ONLY MemoryMappedMatrix).")
        .def_readwrite("precentered",         &TRexControl::precentered,         "Under ScalingMode.NONE: the "
            "caller centered X and y (default False). The solvers then count the intercept, so the active set is "
            "capped at n - 1 as under L2 and ZSCORE, and a design pre-normalized with normalize_design() selects "
            "exactly what the raw design selects under L2. The selector warns once if a column of X or y is not "
            "centered. False takes X and y as supplied, for example a dictionary whose columns must not be "
            "centered. Under L2 and ZSCORE the selector centers itself and the field has no effect, and "
            "TRexSPCASelector centers X in every run.")
        .def_readwrite("dummy_distribution",  &TRexControl::dummy_distribution,  "Distribution used to "
            "generate dummy variables (default: DummyDistribution.normal(), the standard normal).")
        .def_readwrite("seed", &TRexControl::seed,
            "Random seed (default -1). A seed of 0 or more makes the run deterministic and reproducible: the "
            "same seed draws the same dummies. A negative seed draws them from the hardware entropy source, and "
            "the run is not reproducible bit by bit. A Monte Carlo study gives every trial a seed of its own, or "
            "uses -1.")
        .def_readwrite("verbose", &TRexControl::verbose,
            "Whether to print progress (default True, False for the biobank screening and T-Rex+SPCA). The lines "
            "go to sys.stdout, so a notebook shows them and print() keeps its order with them.");
    trex_py::def_keyword_init<TRexControl>(trex_control_class, "TRexControl");
    trex_py::def_copy<TRexControl>(trex_control_class);

    // Bind TRexResult
    py::class_<TRexResult>(m_tsm, "TRexResult", "Return value of TRexSelector.select(): "
        "selected variables and diagnostic matrices. It can be pickled, and the pickle loads in the "
        "version of the package that wrote it.")
        .def_readonly("selected_var", &TRexResult::selected_var, "Selection indicator vector "
            "(length "
            "p; 1 = selected, 0 = not selected).")
        .def_readonly("selected_indices", &TRexResult::selected_indices, "Indices of the selected "
            "variables (0-based, rising): the positions of the ones of selected_var.")
        .def_readonly("v_thresh", &TRexResult::v_thresh,
            "Voting threshold applied to the relative occurrences to obtain the selection.")
        .def_readonly("R_mat", &TRexResult::R_mat,
            "Number of selected variables per stopping time (rows) and voting level (columns), (T_stop - "
            "1) x len(voting_grid). The stopping time T_stop is not part of it. One row for T_stop = 1.")
        .def_readonly("T_stop", &TRexResult::T_stop,
            "Stopping time T_stop: the number of included dummies at which the T-loop stopped, so the "
            "random experiments ran until T_stop dummies were included. For T_stop > 1 it is not the "
            "stopping time of the selection, which is T_star.")
        .def_readonly("T_star", &TRexResult::T_star,
            "Stopping time T* of the selection: the selected variables are those whose relative occurrence "
            "at T_star dummies exceeds v_thresh. It is the stopping time of the cell (v*, T*) that the "
            "calibration picks, between 1 and max(T_stop - 1, 1), mostly T_stop - 1 and sometimes an earlier "
            "one (see select()). 0 when no cell satisfies the FDP constraint: the selection is then empty "
            "and v_thresh is 1.")
        .def_readonly("num_dummies", &TRexResult::num_dummies,
            "Total number of dummy variables used (L * p).")
        .def_readonly("dummy_multiplier_L", &TRexResult::dummy_multiplier_L,
            "Dummy multiplier L determined by the L-loop.")
        .def_readonly("FDP_hat_mat", &TRexResult::FDP_hat_mat,
            "Estimated FDP per stopping time (rows) and voting level (columns), T_stop x "
            "len(voting_grid).")
        .def_readonly("Phi_mat", &TRexResult::Phi_mat,
            "Relative occurrences of the variables over the K random experiments per stopping time "
            "(rows), T_stop x p.")
        .def_readonly("Phi_prime", &TRexResult::Phi_prime,
            "Calibrated relative occurrences that enter the FDP estimate (length p), at most 1 and "
            "possibly negative.")
        .def_readonly("voting_grid", &TRexResult::voting_grid,
            "Voting levels 0.5, 0.5 + 1/K, ... up to the last level below 1 (1 - 1/K for an even K).")
        .def_readonly("mean_FDP_hat", &TRexResult::mean_FDP_hat,
            "Mean of the FDP estimate of the selection over the K random experiments: the mean of the K "
            "jackknife pseudo-values at the cell (v_thresh, T_star), cut to [0, 1]. Each pseudo-value leaves "
            "one experiment out and keeps the selection of the run. 0 for an empty selection. It is no part "
            "of the selection rule and can lie above tFDR. NaN before select() and in a selector that does "
            "not compute it (T-Rex+Screening).")
        .def_readonly("sd_FDP_hat", &TRexResult::sd_FDP_hat,
            "Standard error of the FDP estimate of the selection with respect to the K random experiments: "
            "the standard deviation of the pseudo-values over sqrt(K). It describes the influence of the "
            "dummies on the estimate and carries no confidence level. It rests on K - 1 degrees of freedom. "
            "Under the permutation strategies of the L-loop the experiments share one base matrix, and it "
            "covers the permutations only. It is 0 when no left-out experiment moves the estimate, also for "
            "a selection that is not empty. 0 for an empty selection, and NaN where mean_FDP_hat is NaN.")
        .def(trex_py::pickle_of<TRexResult>(
            TREX_PY_RESULT_MEMBERS));

    // Bind PyTRexSelector
    py::class_<PyTRexSelector>(m_tsm, "TRexSelector",
        "T-Rex Selector: variable selection via dummy comparison that aims to control the FDR.\n"
        "\n"
        "References\n"
        "----------\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n")
        .def(py::init<Eigen::Ref<Eigen::MatrixXd>, const Eigen::Ref<const Eigen::VectorXd>&, const TRexControl&>(),
             py::arg("X"), py::arg("y"), py::arg("trex_control") = TRexControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             "Construct the selector. X is used without a copy, y is copied by the selector.")
        .def(py::init<const DesignArray&, const Eigen::Ref<const Eigen::VectorXd>&, const TRexControl&>(),
             py::arg("X").noconvert(), py::arg("y"), py::arg("trex_control") = TRexControl(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             kReaderSelectorDoc.c_str())
        .def("get_num_dummies", &PyTRexSelector::get_num_dummies,
             "Number of dummies used by the last select() (the L-loop's calibration).")
        .def("restore", &PyTRexSelector::restore,
             "Give X back before select(): undo the in-place normalization applied at "
             "construction and release the buffer claim (idempotent; a no-op after "
             "select(), which restores X itself). A restored selector cannot run: "
             "select() then raises, construct a new one. Without it, an unselected "
             "selector gives X back only when it is garbage-collected.")
        .def("can_select", &PyTRexSelector::can_select,
             "Whether select() can still run. A selector runs once: True before a run, False after select(), also one "
             "that ended with an error, and after restore() gave X back. For T-Rex+Tikhonov also False "
             "after run_pilot_only().")
        .def("select", &PyTRexSelector::select, py::call_guard<py::gil_scoped_release>(),
             "Run the T-Rex algorithm and return a TRexResult. A selector runs once: select() gives X "
             "back when it ends, so a second call raises RuntimeError instead of running on a design that "
             "is no longer standardized. Construct a new selector to run again. A select() that ends with "
             "an error gives X back at once (original scale) and retires the selector as well.\n\nThe "
             "T-loop raises the stopping time until the FDP estimate at the highest voting level exceeds "
             "tFDR, or until its bound or the stagnation stop ends it, and T_stop is where it stopped. "
             "The selection is the cell with the largest number of "
             "selected variables among the stopping times 1 to T_stop - 1 (the stopping time 1 for T_stop "
             "= 1) and the voting levels whose FDP estimate does not exceed tFDR. Among equal counts the "
             "highest voting level wins, then the latest stopping time. The stopping time of the selection "
             "is therefore below T_stop, mostly by one and sometimes by more.\n\nAfter the selection a "
             "jackknife over the K random experiments gives mean_FDP_hat and sd_FDP_hat: each experiment is "
             "left out once, and the FDP estimate of the selected cell is formed again from the others with "
             "the selection held. The step reads the outcomes of the experiments and changes no other "
             "result.")
        .def("get_result", &PyTRexSelector::get_result,
            "Return the result of the run, as select() returned it. It is assembled from the state of the "
            "selector at every call, so keep the returned object when it is read more than once. Before "
            "select() the matrices are empty, T_stop and T_star are 0, and mean_FDP_hat and sd_FDP_hat are "
            "NaN.")
        .def("get_T_star", &PyTRexSelector::get_T_star,
            "Return T_star, the stopping time of the selection, see TRexResult.T_star.")
        .def("get_mean_FDP_hat", &PyTRexSelector::get_mean_FDP_hat,
            "Return mean_FDP_hat, the mean of the FDP estimate of the selection over the K random "
            "experiments, see TRexResult.mean_FDP_hat.")
        .def("get_sd_FDP_hat", &PyTRexSelector::get_sd_FDP_hat,
            "Return sd_FDP_hat, the standard error of the FDP estimate of the selection with respect to "
            "the K random experiments, see TRexResult.sd_FDP_hat.")
        .def("get_tFDR", &PyTRexSelector::get_tFDR, "Return the target FDR.")
        .def("get_K", &PyTRexSelector::get_K, "Return K: the number of random experiments.")
        .def("get_max_dummy_multiplier", &PyTRexSelector::get_max_dummy_multiplier,
            "Return the cap of the dummy multiplier (max_dummy_multiplier), a multiplier and not a number "
            "of dummies.")
        .def("get_use_max_T_stop", &PyTRexSelector::get_use_max_T_stop, "Return whether use_max_T_stop is active.")
        .def("get_tloop_stagnation_stop", &PyTRexSelector::get_tloop_stagnation_stop,
            "Return whether T-loop stagnation stopping is active.")
        .def("get_X_means", &PyTRexSelector::get_X_means,
            "Return the column means of X that the selector subtracted (zeros under NONE).")
        .def("get_X_scales", &PyTRexSelector::get_X_scales,
            "Return the scale divisors of the columns of X: the L2 norms of the centered columns under "
            "L2, the sample standard deviations under ZSCORE, ones under NONE.")
        .def("get_y_mean", &PyTRexSelector::get_y_mean,
            "Return the mean of y that the selector subtracted (0 under NONE).")
        .def("get_selected_var", &PyTRexSelector::get_selected_var, "Return the binary selection indicator vector (1 = "
            "selected).")
        .def("get_selected_indices", &PyTRexSelector::get_selected_indices,
            "Return the 0-based indices of the selected variables.")
        .def("get_num_selected", &PyTRexSelector::get_num_selected,
            "Return the number of selected variables.")
        .def("get_T_stop", &PyTRexSelector::get_T_stop,
            "Return T_stop, the stopping time at which the T-loop stopped. The selection is taken from an "
            "earlier one, see TRexResult.T_stop.")
        .def("get_voting_grid", &PyTRexSelector::get_voting_grid,
            "Return the voting levels 0.5, 0.5 + 1/K, ... up to the last level below 1 (1 - 1/K for an even K).")
        .def("get_v_thresh", &PyTRexSelector::get_v_thresh,
            "Return the voting threshold of the selection.")
        .def("get_FDP_hat_mat", &PyTRexSelector::get_FDP_hat_mat,
            "Return the estimated FDP per stopping time (rows) and voting level (columns).")
        .def("get_Phi_mat", &PyTRexSelector::get_Phi_mat,
            "Return the relative occurrences of the variables per stopping time (rows).")
        .def("get_R_mat", &PyTRexSelector::get_R_mat,
            "Return the number of selected variables per stopping time (rows) and voting level (columns), "
            "see TRexResult.R_mat.")
        .def("get_Phi_prime", &PyTRexSelector::get_Phi_prime,
            "Return the calibrated relative occurrences that enter the FDP estimate, at most 1 and "
            "possibly negative.")
        .def("get_dummy_multiplier_L", &PyTRexSelector::get_dummy_multiplier_L, "Return L: the dummy multiplier used.");
}
// =====================================================================================
#endif /* End of TREX_PYTHON_TREX_CORE_BINDINGS_HPP */
