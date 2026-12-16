// =====================================================================================
// tsolver_bindings.hpp - Python bindings for T-Solvers
// =====================================================================================
#ifndef TREX_PYTHON_TSOLVER_BINDINGS_HPP
#define TREX_PYTHON_TSOLVER_BINDINGS_HPP
// =====================================================================================
/**
 * @file tsolver_bindings.hpp
 *
 * @brief Pybind11 bindings for T-Solvers used in the T-Rex Selector package.
 */
// =====================================================================================

 // pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "library_warnings.hpp"
#include <utils/number_text.hpp>

// T-Solvers includes
// LARS-based solvers
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_stepwise.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_stagewise.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet_aug.hpp>

// OMP-based solvers
#include <tsolvers/ad/linear_model/omp_based/tsolver_omp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_gp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_acgp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_mp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_ncgmp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_ools.hpp>

// AFS-based solvers
#include <tsolvers/ad/linear_model/afs_based/tsolver_afs.hpp>
// Native IEN and the sparse-K solvers
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_tiknet.hpp>
// CD-based solvers

// binding helpers
#include "deprecation.hpp"
#include "design_views.hpp"

// cereal includes
#include <cereal/archives/portable_binary.hpp>

// std includes
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

// =====================================================================================

namespace py = pybind11;

/**
 * @brief Python wrapper class for T-Solvers.
 *
 * @details Retains references to the underlying numpy arrays via Eigen::Map without performing
 *          unnecessary deep copies of the data. The wrapper operates zero-copy directly on the
 *          Python buffers.
 *
 * @tparam Solver The specific underlying T-Solver class from the C++ library.
 */
template <typename Solver>
class PySolverWrapper {
protected:

    /** @brief Map for the design matrix (X) */
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> X_map_;

    /** @brief Map for the dummy variable matrix (D) */
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> D_map_;

    /** @brief Pointer to the underlying solver instance */
    std::unique_ptr<Solver> solver_;

    /** @brief The arrays of the last accepted reconnect(): held while the solver views them, let go at the next
     *  one. The arrays of the construction stay held by keep_alive until the solver is deleted. */
    py::object X_owner_;
    py::object D_owner_;

public:
    /** @brief Hold the arrays that an accepted reconnect() bound, and let go of the ones before. */
    void hold(py::object X, py::object D) {
        X_owner_ = std::move(X);
        D_owner_ = std::move(D);
    }

    /**
     * @brief Construct a new Py Solver Wrapper object utilizing zero-copy mapping.
     *
     * @tparam Args Variadic template parameters for the specific solver's constructor.
     *
     * @param X Reference to the design matrix (n × p).
     * @param D Reference to the dummy variable matrix (n × num_dummies).
     * @param y The response vector (n × 1). The solver copies it into a buffer of its own.
     */
    template <typename... Args>
    PySolverWrapper(Eigen::Ref<Eigen::MatrixXd> X,
                    Eigen::Ref<Eigen::MatrixXd> D,
                    const Eigen::Ref<const Eigen::VectorXd>& y,
                    Args&&... args)
    {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X.data(),
                                                               X.rows(),
                                                               X.cols());
        D_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(D.data(),
                                                               D.rows(),
                                                               D.cols());
        // The solver copies y and never writes it, so a y that pybind11 converted lives long enough
        Eigen::Map<Eigen::VectorXd> y_map(const_cast<double*>(y.data()), y.size());

        solver_ = trex_py::with_library_warnings([&]() {
            return std::make_unique<Solver>(*X_map_, *D_map_, y_map, std::forward<Args>(args)...);
        });
    }

    /**
     * @brief Execute the solver algorithm.
     *
     * @details Computes the solution path by iteratively including variables into the active set.
     *          If `T_stop` is 0, the solver calculates the full solution path until all possible
     *          variables are included or the constraints prevent further additions.
     *
     * @param T_stop The count of active dummies at which the solver stops, 0 or more.
     *               0 computes the full solution path.
     * @param early_stop Whether to break execution early immediately upon selecting `T_stop`
     *                   dummy variables. Default is true.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) {
        trex_py::with_library_warnings([&]() { solver_->execute_step(T_stop, early_stop); });
    }

    /**
     * @brief Get the regression coefficients (Beta) for a specific step.
     *
     * @param step Specific path step to retrieve Beta for. Default is -1, returning the
     *             coefficients from the final computed step.
     *
     * @return Eigen::VectorXd containing the coefficients.
     */
    Eigen::VectorXd get_beta(int step = -1) const { return solver_->get_beta(step); }

    /**
     * @brief Get the intercept for a specific step.
     *
     * @param step Specific path step to retrieve the intercept for. Default is -1, returning
     *             the intercept from the final computed step.
     *
     * @return double representing the intercept value.
     */
    double get_intercept(int step = -1) const { return solver_->get_intercept(step); }

    /**
     * @brief Retrieve the full path history of the Beta coefficients.
     *
     * @details The solver stores the path sparsely; this densifies it for the
     * numpy exchange — O((p + num_dummies) * steps) memory at call time.
     *
     * @return Eigen::MatrixXd where each column represents the Beta coefficient state at a
     *         specific step in the sequential path computation.
     */
    Eigen::MatrixXd get_beta_path() const { return solver_->get_beta_path().dense(); }

    /**
     * @brief Retrieve the string identifier for the underlying T-Solver class used.
     *
     * @return std::string representation of the solver engine.
     */
    std::string solver_type_to_string() const { return solver_->solver_type_to_string(); }

    // =================================================================================
    // API Functionality Expansions (Metrics, Path Info, Diagnostics, and State Mgmt)
    // =================================================================================

    /** @brief Get the estimated Mallows' Cp values at each step. */
    std::vector<double> get_cp() const { return solver_->get_cp(); }

    /** @brief Get the estimated Mallows' Cp values at each step with provided sigma squared. */
    std::vector<double> get_cp_with_sigma(double sigma_hat_sq) const {
        return static_cast<const trex::tsolvers::ad::TSolverBase*>(solver_.get())->get_cp(sigma_hat_sq);
    }

    /** @brief Get the residual sum of squares at each step. */
    const std::vector<double>& get_rss() const { return solver_->get_rss(); }

    /** @brief Get the coefficient of determination (R^2) at each step. */
    const std::vector<double>& get_r2() const { return solver_->get_r2(); }

    /** @brief Get the degrees of freedom at each step. */
    const std::vector<std::size_t>& get_dof() const { return solver_->get_dof(); }

    /** @brief Get the residual vector at the current step. */
    Eigen::VectorXd get_residuals() const { return solver_->get_residuals(); }

    /** @brief Get the integer codes for actions taken at each step (e.g., param addition/drop). */
    const std::vector<std::vector<int>>& get_actions() const { return solver_->get_actions(); }

    /** @brief Get indices of variables that are active at the current step. */
    const std::vector<std::size_t>& get_actives() const { return solver_->get_actives(); }

    /** @brief Get indices of variables that are inactive at the current step. */
    const std::vector<std::size_t>& get_inactives() const { return solver_->get_inactives(); }

    /** @brief Get indices of variables that were dropped during the execution. */
    const std::vector<std::size_t>& get_dropped_indices() const { return solver_->get_dropped_indices(); }

    /** @brief Get indices of active predictor (non-dummy) variables at the current step. */
    std::vector<std::size_t> get_active_predictor_indices() const {
        return solver_->get_active_predictor_indices();
    }

    /** @brief Get indices of active dummy variables at the current step. */
    std::vector<std::size_t> get_active_dummy_indices() const {
        return solver_->get_active_dummy_indices();
    }

    /** @brief Calculate how many variables are currently active. */
    std::size_t get_num_actives() const { return solver_->get_num_actives(); }

    /** @brief Find where dummy variables start within the merged predictor index space. */
    std::size_t get_dummy_start_index() const { return solver_->get_dummy_start_index(); }

    /** @brief Quantify the number of path steps successfully taken thus far. */
    std::size_t get_num_steps() const { return solver_->get_num_steps(); }

    /** @brief Heap bytes the solver holds (TSolverBase::get_memory_bytes(); the
     *  borrowed X and D and the views of this wrapper are not counted). */
    std::size_t get_memory_bytes() const { return solver_->get_memory_bytes(); }

    /** @brief Check whether the solver has mapped access to data predictors. */
    bool is_connected() const { return solver_->is_connected(); }

    /** @brief Whether the solver holds X and D preprocessed in place (TSolverBase::holds_preprocessed()). */
    bool holds_preprocessed() const { return solver_->holds_preprocessed(); }

    /** @brief Set the numerical tolerance used for internal numeric comparisons. */
    void set_tolerance(double tol) { solver_->set_tolerance(tol); }

    /** @brief Set the random seed for reproducible tie-breaking among dummies. */
    void set_tie_seed(uint32_t seed) { solver_->set_tie_seed(seed); }

    /** @brief Set the thread budget of the solver's own regions (1 serial, at least 1). */
    void set_num_threads(int n_threads) { solver_->set_num_threads(n_threads); }

    /** @brief The resolved thread budget of the solver's own regions (>= 1). */
    int get_num_threads() const { return solver_->get_num_threads(); }

    /** @brief Configure exchangeability-calibrated stochastic tie-breaking (greedy solvers). */
    void set_exchangeable_tie(double alpha, double floor) {
        solver_->set_exchangeable_tie(alpha, floor);
    }

    /** @brief Get all recorded warnings (dropped columns, collinear rejections, ...). */
    const std::vector<std::string>& get_warnings() const { return solver_->get_warnings(); }

    /** @brief Clear the recorded warnings. */
    void clear_warnings() { solver_->clear_warnings(); }

    // =================================================================================
    // Solver-Specific Getters (only valid for the corresponding solver type)
    // =================================================================================

    /** @brief Get regularization parameter sequence (the solvers with a lambda path). */
    const std::vector<double>& get_lambda() const { return solver_->get_lambda(); }

    /** @brief Get the current Kahan summation refresh interval (TLARS, TLASSO, TSTAGEWISE, TIENET, TIKNET). */
    std::size_t get_kahan_refresh_interval() const { return solver_->get_kahan_refresh_interval(); }

    /** @brief Set the Kahan summation refresh interval (TLARS, TLASSO, TSTAGEWISE, TIENET, TIKNET). */
    void set_kahan_refresh_interval(std::size_t interval) {
        // The setter warns about an interval of 0 and about a large one
        trex_py::with_library_warnings([&]() { solver_->set_kahan_refresh_interval(interval); });
    }

    /** @brief Get total number of variable removals (TLASSO, TSTAGEWISE, TENET, TIENET, TIKNET). */
    std::size_t get_num_removals() const { return solver_->get_num_removals(); }

    /** @brief Get cycling ratio of removals to additions (TLASSO, TSTAGEWISE, TENET, TIENET, TIKNET). */
    double get_cycling_ratio() const { return solver_->get_cycling_ratio(); }

    /** @brief Get the Elastic Net mixing parameter alpha (TENET and TENETAug). */
    double get_alpha() const { return solver_->get_alpha(); }

    /** @brief Get the quadratic penalty weight lambda2 (the elastic nets, the informed ones and TIKNET). */
    double get_lambda2() const { return solver_->get_lambda2(); }

    /** @brief Get the 0-based group id per original variable (TIENETAug-specific). */
    Eigen::VectorXi get_groups() const { return solver_->get_groups(); }

    /** @brief Get the number of disjoint groups (TIENETAug-specific). */
    std::size_t get_num_groups() const { return solver_->get_num_groups(); }

    // ---- sparse-K solver ----------------------------------------------------
    /** @brief The Tikhonov matrix K, sparse p x p (a scipy.sparse.csc_matrix in Python). */
    Eigen::SparseMatrix<double> get_tikhonov_K() const { return solver_->get_tikhonov_K(); }

    // =================================================================================
    // Structural Bindings (State reconnects and Cereal Serialization)
    // =================================================================================

    /**
     * @brief Reconnect the underlying native solver engine to a new batch of underlying Maps.
     */
    void reconnect(Eigen::Ref<Eigen::MatrixXd> X, Eigen::Ref<Eigen::MatrixXd> D) {
        auto X_map = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X.data(), X.rows(), X.cols());
        auto D_map = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(D.data(), D.rows(), D.cols());
        // A refused reconnect leaves the views of this wrapper as they were. An accepted one hands them over
        // before the call ends, so an exception kept at its line finds solver and wrapper on the same arrays.
        trex_py::with_library_warnings([&]() {
            solver_->reconnect(*X_map, *D_map);
            X_map_ = std::move(X_map);
            D_map_ = std::move(D_map);
        });
    }

    /**
     * @brief Restore solver state parameters based on fresh target views.
     */
    void restore(Eigen::Ref<Eigen::MatrixXd> X,
                 Eigen::Ref<Eigen::MatrixXd> D,
                 const Eigen::Ref<const Eigen::VectorXd>& y) {
        // The views of the wrapper stay: a writer accepts only the arrays it views, and for a reader
        // restore() does nothing, so a later load() reconnects to the arrays of the solver
        Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());

        // restore() of the solver reads only the size of y
        Eigen::Map<Eigen::VectorXd> y_map(const_cast<double*>(y.data()), y.size());

        solver_->restore(X_map, D_map, y_map);
    }

    /**
     * @brief Serialize calculation state directly to disk utilizing Cereal.
     */
    void save(const std::string& filename) const {
        trex_py::with_library_warnings([&]() { solver_->save(filename); });
    }

    /**
     * @brief Load a saved state in place, as the R binding does: a copy loads the bytes of the file first,
     *  so a broken file, other sizes, or for a writer (which keeps its duty to write back) other data or
     *  options fail before the solver changes. The thread budget and the tie band stay.
     * @throws std::runtime_error for a bad file, std::invalid_argument for other sizes, and std::logic_error
     *  for a writer and a state of other data or options.
     */
    void load(const std::string& filename) {
        // The copy prints a line under verbose as well, so the whole body runs inside the bridge
        trex_py::with_library_warnings([&]() {
            std::ifstream file(filename, std::ios::binary);
            if (!file.is_open()) {
                throw std::runtime_error(
                    solver_->solver_type_to_string() + ": load(): cannot open '" + filename + "' for reading.");
            }
            const std::string bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            const std::string context = solver_->solver_type_to_string() + ": load() of '" + filename + "'";
            {
                Solver saved;
                std::istringstream is(bytes);
                trex::utils::serialization::load_checked(is, context, [&saved](auto& archive) { archive(saved); });
                saved.reconnect(*X_map_, *D_map_);
                if (solver_->holds_preprocessed() && !solver_->is_preprocessed_like(saved)) {
                    throw std::logic_error(
                        context + ": this solver holds X and D preprocessed and keeps the duty to write them "
                        "back, and the saved solver was built on other data or with other options. Load into a "
                        "writer built on the same data with the same options, or into a reader "
                        "(normalize=False and intercept=False) on data in the saved state.");
                }
            }
            std::istringstream is(bytes);
            Solver* const target = solver_.get();
            trex::utils::serialization::load_checked(is, context, [target](auto& archive) { archive(*target); });
            solver_->reconnect(*X_map_, *D_map_);
        });
    }
};


/**
 * @brief The in-place writer/reader contract, appended to every T-solver's
 *        constructor docstring (the C++ text lives on
 *        TSolverBase::restore()).
 */
inline const std::string kInPlaceContractDoc =
    "\n\nX and D are Fortran-ordered float64 arrays, which the solver shares without "
    "a copy. An array of another layout or type is refused with TypeError, and "
    "numpy.asfortranarray() converts it once. The solver copies y, so y may be any array of real "
    "numbers."
    "\n\nIn-place contract: with normalize=True or intercept=True the solver is a "
    "WRITER. It centers/scales the columns of X and D IN PLACE through the views, "
    "keeps the statistics itself and holds a claim on both buffers until restore() "
    "or destruction, both of which write X and D back (restore() is idempotent and "
    "must be given the same arrays); constructing a second writer (T-solver or "
    "T-Rex selector) on a claimed buffer raises RuntimeError, because a second "
    "in-place transformation moves the data by rounding. With normalize=False and "
    "intercept=False the solver is a READER: it runs as constructed and never "
    "touches the buffers. A pipeline with several solvers on one buffer should "
    "pre-scale once in front (LpNormScaler) and construct the solvers as readers. "
    "load() expects X and D in the state they were saved in: load into a reader on "
    "pre-scaled data, or into a writer constructed with the same options on the same "
    "data, which keeps the duty to write back. A writer on other data or with other "
    "options raises RuntimeError. y is never written (the solver centers an internal copy). A READER "
    "also accepts X and D that are not writable, for example the to_numpy() view "
    "of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous "
    "float64, zero-copy); a WRITER raises ValueError for them.";

/** @brief Contract of the solvers by row augmentation, which standardize copies of their own. */
inline const std::string kAugmentedContractDoc =
    "\n\nX and D are Fortran-ordered float64 arrays. An array of another layout or type is refused "
    "with TypeError, and numpy.asfortranarray() converts it once. The solver copies X, D and y, "
    "standardizes its own copies under normalize and intercept, and never writes X, D or y, so "
    "restore() has nothing to give back. X and D that are not writable are accepted with "
    "normalize=False and intercept=False only, and ValueError is raised otherwise. load() accepts a "
    "state saved on other data with the same numbers of predictors and dummies, also with another n.";

/** @brief Docstring of the solver constructors that take X and D as they are. */
inline const std::string kReaderSolverDoc =
    "Initializes the solver on X and D that are not writable, for example the to_numpy() view "
    "of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous "
    "float64 arrays and are accessed zero-copy. " + kSolverDesignRule +
    " Otherwise ValueError is raised.";

/** @brief Docstring of the constructors of the solvers by row augmentation that take X and D as they are. */
inline const std::string kAugmentedReaderDoc =
    "Initializes the solver on X and D that are not writable, for example the to_numpy() view "
    "of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous "
    "float64 arrays. " + kAugmentedDesignRule + " Otherwise ValueError is raised.";

/** @brief Docstrings of the getters that several solvers of the LARS family share. */
inline const char* const kNumRemovalsDoc = "Get the total number of variable removals during the solution path.";
inline const char* const kCyclingRatioDoc =
    "Get the cycling ratio (removals / additions), 0 before the first addition.";
inline const char* const kGetKahanDoc = "Get the current Kahan summation refresh interval.";
inline const char* const kSetKahanDoc =
    "Set the Kahan summation refresh interval (call before execute_step), at least 1. An interval of "
    "0 raises ValueError, and the interval stays as it was. An interval above 100 is taken with a "
    "warning.";
inline const char* const kRidgeLambda2Doc = "Get the ridge penalty lambda2 used.";

/** @brief How a solver holds X and D: views on the caller's arrays, or copies of its own (TENETAug, TIENETAug). */
enum class DesignAccess { kViews, kCopies };

/** @brief X or D of a solver from an array that is taken as it is; @p rule is the sentence of a refusal. */
inline Eigen::Ref<Eigen::MatrixXd> solver_design_ref(
    const DesignArray& M,
    const trex::tsolvers::ad::TSolverOptions& options,
    const char* name,
    const std::string& rule = kSolverDesignRule
) {
    return reader_design_map(M, options.writes_design(), name, rule);
}

/** @brief X and D of a solver, checked in this order. Two calls inside one
 *  argument list run in an unspecified order, and the message of a refused
 *  array names the one that was checked first. */
inline std::pair<Eigen::Ref<Eigen::MatrixXd>, Eigen::Ref<Eigen::MatrixXd>> solver_design_refs(
    const DesignArgument& X,
    const DesignArgument& D,
    const trex::tsolvers::ad::TSolverOptions& options,
    DesignAccess access = DesignAccess::kViews
) {
    const std::string& rule = (access == DesignAccess::kCopies) ? kAugmentedDesignRule : kSolverDesignRule;
    Eigen::Ref<Eigen::MatrixXd> X_ref = solver_design_ref(X.design("X"), options, "X", rule);
    Eigen::Ref<Eigen::MatrixXd> D_ref = solver_design_ref(D.design("D"), options, "D", rule);
    return {X_ref, D_ref};
}


/**
 * @brief Attach the method set shared by every T-Solver to an existing class binding.
 *
 * @details Binds all TSolverBase-backed methods (path execution, coefficient and
 *          diagnostics getters, state management, and Cereal serialization). The
 *          constructor is intentionally NOT bound here — each solver attaches the
 *          init matching its own C++ constructor signature.
 *
 * @tparam Solver The specific underlying T-Solver class being wrapped.
 *
 * @param cls The Pybind11 class the methods are attached to.
 */
template<typename Solver>
py::class_<PySolverWrapper<Solver>>& add_standard_tsolver_methods(
    py::class_<PySolverWrapper<Solver>>& cls) {
    cls.def("execute_step", &PySolverWrapper<Solver>::execute_step,
             py::arg("T_stop") = 0,
             py::arg("early_stop") = true,
             "Run the solver until `T_stop` dummies are in the active set. T_stop is a count of 0 or more, and "
             "0 (default) computes the full path. A negative value raises TypeError.")
        .def("get_beta", &PySolverWrapper<Solver>::get_beta, py::arg("step") = -1,
             "Retrieves the active regression coefficients (Beta) for a specific step.")
        .def("get_intercept", &PySolverWrapper<Solver>::get_intercept, py::arg("step") = -1,
             "Retrieves the calculated model intercept for a specific step.")
        .def("get_beta_path", &PySolverWrapper<Solver>::get_beta_path,
             "Retrieves a historical path history block containing all calculated Beta coefficients"
             " across execution steps.")
        .def("solver_type_to_string", &PySolverWrapper<Solver>::solver_type_to_string,
             "The tag that the texts of the solver start with: the name of its enumerator of TSolverType, "
             "except TENETAug (TENET_AUG), TIENETAug (TIENET_AUG), and TNCGMP_LineSearch or "
             "TNCGMP_FullyCorrective (TNCGMP with the variant LINE_SEARCH or FULLY_CORRECTIVE).")
        .def("get_cp", &PySolverWrapper<Solver>::get_cp,
             "Get the estimated Mallows' Cp values: the all-zero start first, then one per step\n"
             "(get_num_steps() + 1 values). Cp = RSS / sigma^2 - n + 2 df, NaN at a step with df >= n,\n"
             "with the noise variance sigma^2 = RSS / (n - df) of the last step with n - df > 0 and\n"
             "RSS > 0, and NaN in every entry when no step has n - df > 0 and RSS > 0. Every solver takes\n"
             "this rule.")
        .def("get_cp", &PySolverWrapper<Solver>::get_cp_with_sigma, py::arg("sigma_hat_sq"),
             "Get the estimated Mallows' Cp values with provided sigma squared: the all-zero start\n"
             "first, then one per step.")
        .def("get_rss", &PySolverWrapper<Solver>::get_rss,
             "Get the residual sum of squares: the all-zero start first, then one per step\n"
             "(get_num_steps() + 1 values).")
        .def("get_r2", &PySolverWrapper<Solver>::get_r2,
             "Get the coefficient of determination (R^2): the all-zero start first, then one per step\n"
             "(get_num_steps() + 1 values).")
        .def("get_dof", &PySolverWrapper<Solver>::get_dof,
             "Get the degrees of freedom: the all-zero start first, then one per step\n"
             "(get_num_steps() + 1 values).")
        .def("get_residuals", &PySolverWrapper<Solver>::get_residuals,
             "Get the residual vector at the current step, n values (the data rows). The penalty rows\n"
             "that TSolverENET, TSolverENETAug and TSolverIENETAug carry internally are left out.")
        .def("get_actions", &PySolverWrapper<Solver>::get_actions,
             "Get the integer codes for actions taken at each step. Entries "
             "follow the R lars convention: 1-based signed indices, +(j+1) "
             "for the addition and -(j+1) for the removal of 0-based "
             "variable j (decode with abs(a) - 1).")
        .def("get_actives", &PySolverWrapper<Solver>::get_actives,
             "Get the indices of the variables that are active at the current step, predictors and "
             "dummies, in the merged index space. The dummies start at get_dummy_start_index().")
        .def("get_inactives", &PySolverWrapper<Solver>::get_inactives,
             "Get the indices of the variables that are inactive at the current step, predictors and "
             "dummies, in the merged index space. The dummies start at get_dummy_start_index().")
        .def("get_dropped_indices", &PySolverWrapper<Solver>::get_dropped_indices,
             "Get indices of variables that were dropped during the execution.")
        .def("get_active_predictor_indices", &PySolverWrapper<Solver>::get_active_predictor_indices,
             "Get the indices of the active predictors at the current step (dummies excluded).")
        .def("get_active_dummy_indices", &PySolverWrapper<Solver>::get_active_dummy_indices,
             "Get the indices of the active dummies at the current step, in the merged index space, so "
             "they start at get_dummy_start_index() and point at rows of get_beta_path().")
        .def("get_num_actives", &PySolverWrapper<Solver>::get_num_actives,
             "Calculate how many variables are currently active.")
        .def("get_dummy_start_index", &PySolverWrapper<Solver>::get_dummy_start_index,
             "Find where dummy variables start within the merged predictor index space.")
        .def("get_num_steps", &PySolverWrapper<Solver>::get_num_steps,
             "Quantify the number of path steps successfully taken thus far.")
        .def("get_memory_bytes", &PySolverWrapper<Solver>::get_memory_bytes,
             "Heap bytes the solver holds: its copy of y, the residual, correlations, "
             "Cholesky factor, coefficient path, diagnostics and reserved capacity. X and D "
             "are borrowed and not counted, nor are the temporaries inside a step, so the "
             "peak of a step is higher.")
        .def("is_connected", &PySolverWrapper<Solver>::is_connected,
             "Check whether the solver has mapped access to data predictors.")
        .def("holds_preprocessed", &PySolverWrapper<Solver>::holds_preprocessed,
             "Whether the solver holds X and D preprocessed in place, which restore() or garbage "
             "collection writes back. It is True for a writer before restore() and False for a "
             "reader and after restore().")
        .def("set_tolerance", &PySolverWrapper<Solver>::set_tolerance, py::arg("tol"),
             "Set the numerical tolerance used for internal numeric comparisons, positive and finite. "
             "Another value raises ValueError, and the tolerance stays as it was.")
        .def("set_tie_seed", &PySolverWrapper<Solver>::set_tie_seed, py::arg("seed"),
             "Set the random seed for reproducible tie-breaking among dummy candidates.")
        .def("set_num_threads", &PySolverWrapper<Solver>::set_num_threads, py::arg("n_threads"),
             "Set the thread budget of the solver's own passes over the design: 1 serial, a whole "
             "number of at least 1 (other values raise). A pass splits only above about a million "
             "entries and never inside a parallel region of the caller.")
        .def("get_num_threads", &PySolverWrapper<Solver>::get_num_threads,
             "The resolved thread budget of the solver's own passes (at least 1).")
        .def("set_exchangeable_tie", &PySolverWrapper<Solver>::set_exchangeable_tie,
             py::arg("alpha"), py::arg("floor") = 0.5,
             "Exchangeable-tie band of the greedy solvers (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP "
             "and TAFS); alpha <= 0 turns it off. The path solvers, the elastic nets and their "
             "augmented twins among them, and the stepwise and stagewise solvers ignore it.")
        .def("get_warnings", &PySolverWrapper<Solver>::get_warnings,
             "Get all recorded warnings (dropped columns, collinear rejections, ...). A text names a column "
             "by its position in the merged index space, counted from 0, and says so with \"(0-based)\".")
        .def("clear_warnings", &PySolverWrapper<Solver>::clear_warnings,
             "Clear the recorded warnings.")
        .def("reconnect",
             [](PySolverWrapper<Solver>& self, const DesignArgument& X, const DesignArgument& D) {
                 // only a solver that holds X and D preprocessed writes them, and it is tied to its own
                 const bool writes = self.holds_preprocessed();
                 // X before D: the calls of one argument list run in an unspecified order
                 Eigen::Ref<Eigen::MatrixXd> X_ref = reader_design_map(X.design("X"), writes, "X", kSolverDesignRule);
                 Eigen::Ref<Eigen::MatrixXd> D_ref = reader_design_map(D.design("D"), writes, "D", kSolverDesignRule);
                 self.reconnect(X_ref, D_ref);
                 self.hold(X.object(), D.object());
             },
             py::arg("X"), py::arg("D"),
             "Bind the solver to other arrays X and D of the same sizes, such as the to_numpy() views of a "
             "memory-mapped copy of the data. A reader rebinds to any such arrays, also to arrays that are not "
             "writable. A writer that holds X and D preprocessed rebinds only to its own, because it writes them "
             "back through its views, and restore() gives them back first. A refused call raises ValueError and "
             "changes nothing. The solver holds the arrays it is bound to and lets go of the ones of an earlier "
             "reconnect(); the arrays of the construction stay held until the solver is deleted. An array of "
             "another layout or type raises TypeError, and numpy.asfortranarray() converts it once.")
        .def("restore", &PySolverWrapper<Solver>::restore, py::arg("X"), py::arg("D"),
             py::arg("y"),
             "Undo the solver's in-place centering/scaling of X and D (a writer, see the "
             "constructor) and release its claim on the buffers, so that a later writer "
             "may take them; y is not modified. No-op for a reader. The path stays readable, and "
             "execute_step() raises RuntimeError until reconnect() binds arrays in the standardized "
             "state of the solver.")
        .def("restore",
             [](PySolverWrapper<Solver>& self, const DesignArgument& X, const DesignArgument& D,
                const Eigen::Ref<const Eigen::VectorXd>& y) {
                 const bool writes = self.holds_preprocessed();
                 Eigen::Ref<Eigen::MatrixXd> X_ref = reader_design_map(X.design("X"), writes, "X", kSolverDesignRule);
                 Eigen::Ref<Eigen::MatrixXd> D_ref = reader_design_map(D.design("D"), writes, "D", kSolverDesignRule);
                 self.restore(X_ref, D_ref, y);
             },
             py::arg("X"), py::arg("D"), py::arg("y"),
             "restore() on X and D that are not writable: a no-op for a reader. A writer that holds X and "
             "D preprocessed raises ValueError for them. An array of another layout or type raises "
             "TypeError, and numpy.asfortranarray() converts it once.")
        .def("save", &PySolverWrapper<Solver>::save, py::arg("filename"),
             "Serialize calculation state directly to disk utilizing Cereal.")
        .def("load", &PySolverWrapper<Solver>::load, py::arg("filename"),
             "Restore the solver state from a binary file created by save(). The loaded solver expects X "
             "and D in the state they were saved in. Load into a reader on data in that state, or into a "
             "writer built with the same options on the same data, which keeps the duty to write back. A "
             "writer on other data or with other options raises RuntimeError, because it would write its "
             "arrays back with the saved statistics. Other sizes of X and D raise ValueError. A file of "
             "another solver class raises RuntimeError: a file of this release names its class, and a file "
             "of 1.0.3 loads as before. TSolverENETAug and TSolverIENETAug own copies of their data, so "
             "they load a state saved on other data with the same numbers of predictors and dummies, also "
             "with another n. They also "
             "load a file of an earlier release. At lambda2 = 0 it continues as a file of this release. At "
             "lambda2 > 0 its coefficients keep the values of that release (TSolverENETAug those of its "
             "system built from the raw X and D, TSolverIENETAug those on the standardized scale) and its "
             "intercept is 0, while under intercept or precentered its degrees of freedom count the "
             "intercept and TSolverIENETAug bounds the active set by n - 1 + M. RSS and R^2 of these two "
             "solvers are not stored in the file, so every file gives those of the data rows. A file holds "
             "the state of the tie breaker as text in the form of the C++ standard library that wrote it. "
             "libstdc++ (GCC: Linux, and R on Windows) writes the 624 words of the state and its position, "
             "while libc++ (Clang: macOS) and the Microsoft library (MSVC: Python on Windows) write the 624 "
             "words alone. A file of the other form is refused on load with RuntimeError, so R and Python on "
             "Windows cannot exchange a file. A damaged file is refused with RuntimeError before its stored "
             "sizes are allocated, and the error names the solver and the file. A refused or failed load "
             "changes nothing, and the solver keeps its thread budget and tie band.");
    return cls;
}


/**
 * @brief Standardized Pybind11 registration for the T-Solvers.
 *
 * @details Binds the canonical `(X, D, y, options)` constructor (every
 *          input except the data lives in TSolverOptions) plus the
 *          shared method set. The IEN solvers, which also take a group
 *          vector, bind their own init and call add_standard_tsolver_methods().
 *
 * @tparam Solver The specific underlying T-Solver class being wrapped.
 *
 * @param m The Pybind11 sub-module where this solver will be exposed.
 * @param name The class name assigned in the Python wrapper space.
 * @param class_doc The class docstring: a one-line brief of the solver and
 *        its References section.
 * @param doc One sentence naming the TSolverOptions fields this solver reads.
 * @param access Views on the caller's arrays (the in-place contract) or copies of the solver's own, which
 *        selects the constructor docs and the rule for arrays that are not writable.
 */
template<typename Solver>
py::class_<PySolverWrapper<Solver>> bind_standard_tsolver(py::module& m, const std::string& name,
                                                          const char* class_doc,
                                                          const std::string& doc = {},
                                                          DesignAccess access = DesignAccess::kViews) {
    using trex::tsolvers::ad::TSolverOptions;
    py::class_<PySolverWrapper<Solver>> cls(m, name.c_str(), class_doc);
    const bool copies = access == DesignAccess::kCopies;
    const std::string init_doc =
        (copies ? "Initializes the solver on copies of X, D and y; every other input "
                : "Initializes the solver via zero-copy views of X and D and a copy of y; every other input ") +
        std::string("comes from `options` (TSolverOptions). ") + doc +
        (copies ? kAugmentedContractDoc : kInPlaceContractDoc);
    cls.def(py::init<Eigen::Ref<Eigen::MatrixXd>, Eigen::Ref<Eigen::MatrixXd>,
                      const Eigen::Ref<const Eigen::VectorXd>&, const TSolverOptions&>(),
             py::arg("X"),
             py::arg("D"),
             py::arg("y"),
             py::arg("options") = TSolverOptions{},
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             init_doc.c_str());
    cls.def(py::init([access](const DesignArgument& X, const DesignArgument& D,
                              const Eigen::Ref<const Eigen::VectorXd>& y,
                              const TSolverOptions& options) {
                 auto [X_ref, D_ref] = solver_design_refs(X, D, options, access);
                 return std::make_unique<PySolverWrapper<Solver>>(X_ref, D_ref, y, options);
             }),
             py::arg("X"), py::arg("D"), py::arg("y"),
             py::arg("options") = TSolverOptions{},
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             (copies ? kAugmentedReaderDoc : kReaderSolverDoc).c_str());
    add_standard_tsolver_methods<Solver>(cls);
    return cls;
}


/**
 * @brief Registration for a solver whose constructor also takes the group
 *        vector (X, D, y, groups, options): TIENET and TIENETAug.
 *        `class_doc` is the class docstring, as in bind_standard_tsolver().
 */
template<typename Solver>
py::class_<PySolverWrapper<Solver>> bind_groups_tsolver(py::module& m, const std::string& name,
                                                        const char* class_doc,
                                                        const std::string& doc = {}) {
    using trex::tsolvers::ad::TSolverOptions;
    py::class_<PySolverWrapper<Solver>> cls(m, name.c_str(), class_doc);
    const std::string init_doc =
        "Initializes the solver via zero-copy views of X and D and a copy of y with a 0-based group id per "
        "original variable (`groups`, length p); every other input comes from `options` "
        "(TSolverOptions). " + doc + kInPlaceContractDoc;
    cls.def(py::init<Eigen::Ref<Eigen::MatrixXd>, Eigen::Ref<Eigen::MatrixXd>,
                      const Eigen::Ref<const Eigen::VectorXd>&, const Eigen::VectorXi&, const TSolverOptions&>(),
             py::arg("X"), py::arg("D"), py::arg("y"), py::arg("groups"),
             py::arg("options") = TSolverOptions{},
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             init_doc.c_str());
    cls.def(py::init([](const DesignArgument& X, const DesignArgument& D, const Eigen::Ref<const Eigen::VectorXd>& y,
                        const Eigen::VectorXi& groups, const TSolverOptions& options) {
                 auto [X_ref, D_ref] = solver_design_refs(X, D, options);
                 return std::make_unique<PySolverWrapper<Solver>>(X_ref, D_ref, y, groups, options);
             }),
             py::arg("X"), py::arg("D"), py::arg("y"), py::arg("groups"),
             py::arg("options") = TSolverOptions{},
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             kReaderSolverDoc.c_str());
    add_standard_tsolver_methods<Solver>(cls);
    return cls;
}


/**
 * @brief Registration for a solver whose constructor also takes the sparse
 *        Tikhonov matrix (X, D, y, tikhonov_K, options): TIKNET.
 *        K is a scipy.sparse matrix or a dense p x p array, as the
 *        control of the selector takes it. `class_doc` is the class
 *        docstring, as in bind_standard_tsolver().
 */
template<typename Solver>
py::class_<PySolverWrapper<Solver>> bind_tikhonov_tsolver(py::module& m, const std::string& name,
                                                          const char* class_doc,
                                                          const std::string& doc = {}) {
    using trex::tsolvers::ad::TSolverOptions;
    py::class_<PySolverWrapper<Solver>> cls(m, name.c_str(), class_doc);
    const std::string init_doc =
        "Initializes the solver via zero-copy views of X and D and a copy of y with the p x p PSD Tikhonov "
        "matrix K (a scipy.sparse matrix or a dense array, which is converted to a sparse matrix); every "
        "other input comes from `options` (TSolverOptions). " + doc + kInPlaceContractDoc;
    cls.def(py::init([](Eigen::Ref<Eigen::MatrixXd> X, Eigen::Ref<Eigen::MatrixXd> D,
                        const Eigen::Ref<const Eigen::VectorXd>& y, const Eigen::SparseMatrix<double>& tikhonov_K,
                        const TSolverOptions& options) {
                 return std::make_unique<PySolverWrapper<Solver>>(X, D, y, tikhonov_K, options);
             }),
             py::arg("X"), py::arg("D"), py::arg("y"), py::arg("tikhonov_K"),
             py::arg("options") = TSolverOptions{},
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             init_doc.c_str());
    cls.def(py::init([](const DesignArgument& X, const DesignArgument& D, const Eigen::Ref<const Eigen::VectorXd>& y,
                        const Eigen::SparseMatrix<double>& tikhonov_K, const TSolverOptions& options) {
                 auto [X_ref, D_ref] = solver_design_refs(X, D, options);
                 return std::make_unique<PySolverWrapper<Solver>>(X_ref, D_ref, y, tikhonov_K, options);
             }),
             py::arg("X"), py::arg("D"), py::arg("y"), py::arg("tikhonov_K"),
             py::arg("options") = TSolverOptions{},
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             kReaderSolverDoc.c_str());
    add_standard_tsolver_methods<Solver>(cls);
    return cls;
}


/**
 * @brief Bind trex::tsolvers::ad::TSolverOptions with a keyword constructor
 *        (`TSolverOptions(lambda2=0.5, normalize=False)`) and read/write fields.
 */
inline void bind_solver_options(py::module& m) {
    using trex::tsolvers::ad::TSolverOptions;
    using trex::tsolvers::ad::NCGMPVariant;
    using trex::tsolvers::ad::TSolverScalingMode;

    py::class_<TSolverOptions> cls(m, "TSolverOptions",
        "Every T-solver input except the data X, D and y. Each solver reads the fields it "
        "needs and ignores the rest; the defaults are the solver-level defaults. Construct "
        "with keywords (`TSolverOptions(lambda2=0.5, normalize=False)`) or set attributes.");
    cls.def(py::init<>(), "All defaults.")
       .def(py::init([](py::kwargs kwargs) {
                TSolverOptions o;
                py::object self = py::cast(&o, py::return_value_policy::reference);
                for (auto item : kwargs) {
                    const std::string key = py::str(item.first);
                    if (!py::hasattr(self, key.c_str())) {
                        throw py::type_error("TSolverOptions() got an unexpected keyword argument '" + key + "'");
                    }
                    py::setattr(self, key.c_str(), item.second);
                }
                return o;
            }), "Keyword constructor: every keyword must name a TSolverOptions field.")
       .def_readwrite("normalize", &TSolverOptions::normalize,
            "Scale each column of X (and D) to unit L2 norm (or unit SD, see scaling_mode), "
            "IN PLACE through the views (the solver becomes a writer and claims the buffers "
            "until restore() or destruction). False when the caller pre-scaled. Default True. "
            "TSolverENETAug and TSolverIENETAug scale copies of their own instead and never write X or D.")
       .def_readwrite("intercept", &TSolverOptions::intercept,
            "Center X and D in place (a writer, as for normalize) and the solver's internal "
            "copy of y (an intercept is fitted). False when the caller pre-centered. Default True. "
            "TSolverENETAug and TSolverIENETAug center copies of their own instead and never write X or D.")
       .def_readwrite("precentered", &TSolverOptions::precentered,
            "The caller centered X, D and y (intercept=False on centered data, as in the T-Rex "
            "selectors). The centered columns span at most n - 1 dimensions, so the solver counts "
            "the intercept as with intercept=True: the active set is capped at n - 1 and the "
            "degrees of freedom and Cp include the intercept. The data are not touched. Redundant "
            "when intercept is True. Default False.")
       .def_readwrite("scaling_mode", &TSolverOptions::scaling_mode,
            "Column scaling applied when normalize is True: TSolverScalingMode.L2 (default) or ZSCORE.")
       .def_readwrite("verbose", &TSolverOptions::verbose, "Print status and diagnostics. Default False.")
       .def_readwrite("tol", &TSolverOptions::tol,
            "Numerical tolerance of the solver's internal comparisons, positive and finite. Default: machine "
            "epsilon. A\nselector sets its own tolerance on the solvers it runs (1e-6 by default).")
       .def_readwrite("tie_seed", &TSolverOptions::tie_seed,
            "Seed of the tie-break engine. Default 0: a fixed seed, so a solver run is reproducible "
            "also where exact ties occur; < 0 seeds from std::random_device (nondeterministic).")
       .def_readwrite("n_threads", &TSolverOptions::n_threads,
            "Thread budget of the solver's own passes over the design (correlation refreshes, "
            "step-length search, standardization). Default 1 (serial); a whole number of at least "
            "1. A pass splits only above about a million entries and never inside a parallel region "
            "of the caller. The T-Rex selectors set it from max_inner_threads. The budget is no part of a "
            "saved state: load() leaves the budget of the solver as it is.")
       .def_readwrite("exch_tie_alpha", &TSolverOptions::exch_tie_alpha,
            "Exchangeable-tie band width of the greedy solvers (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS), "
            "in units of the pairwise ranking-noise sd; 0 (default) = off. The path solvers and the stepwise and "
            "stagewise solvers ignore it.")
       .def_readwrite("exch_tie_floor", &TSolverOptions::exch_tie_floor,
            "Minimum |correlation| for exchangeable-tie candidates in [0, 1). Default 0.5.")
       .def_readwrite("lambda2", &TSolverOptions::lambda2,
            "L2 (ridge / group-ridge / Tikhonov) penalty weight, >= 0; read by the elastic-net, "
            "IEN and Tikhonov solvers. Default 0.1, as inside the selectors; 0 means no quadratic penalty.")
       .def_readwrite("rho_afs", &TSolverOptions::rho_afs,
            "TAFS shrinkage step in (0, 1]. Default 0.3, as inside the selectors; 1 is forward stepwise.")
       .def_readwrite("ncgmp_variant", &TSolverOptions::ncgmp_variant,
            "TNCGMP variant (NCGMPVariant). Default LINE_SEARCH.")
       .def_readwrite("tenet_aug_use_lars", &TSolverOptions::tenet_aug_use_lars,
            "TENETAug / TIENETAug: pure-LARS inner path that never drops variables (True) instead of the LASSO inner "
                "path (False, default). The pure-LARS path takes the same standardized copies, but it stays outside "
                "the equivalence of the augmented solvers with TENET and TIENET.")
       .def_readwrite("tikhonov_validated", &TSolverOptions::tikhonov_validated,
            "TIKNET: True says that the Tikhonov matrix was checked by the caller (finite "
            "entries, symmetric, positive semi-definite), and the solver skips its own check. For a caller "
            "that builds many solvers on one matrix, as the T-Rex selector does. Default False.")
       .def("__repr__", [](const TSolverOptions& o) {
            return "TSolverOptions(normalize=" + std::string(o.normalize ? "True" : "False") +
                   ", intercept=" + (o.intercept ? "True" : "False") +
                   ", precentered=" + (o.precentered ? "True" : "False") +
                   ", lambda2=" + trex::utils::text::number(o.lambda2) +
                   ", rho_afs=" + trex::utils::text::number(o.rho_afs) + ", ...)";
       });
}


/**
 * @brief Binds all T-Solvers to the given Pybind11 module.
 *
 * @param m The Pybind11 module where the solvers will be exposed.
 */
inline void bind_tsolvers_module(py::module& m) {

    using trex::tsolvers::ad::solver_utils::preprocessing::TSolverScalingMode;

    // Column-scaling convention used by all solver constructors. This is the
    // solver-side enum (solver_utils::preprocessing::TSolverScalingMode); the
    // selector-level trex_selector_methods.ScalingMode mirrors it.
    py::enum_<TSolverScalingMode>(m, "TSolverScalingMode",
                           "Column scaling convention applied by the solver after centering.")
        .value("L2", TSolverScalingMode::L2,
               "Divide each centered column by its L2 norm (unit L2 norm).")
        .value("ZSCORE", TSolverScalingMode::ZSCORE,
               "Divide each centered column by its sample SD (n-1).")
        .export_values();

    // Sub-modules first: the option enums live where their solvers live and
    // TSolverOptions (bound next) refers to them.
    py::module m_lars = m.def_submodule("lars_based", "LARS-based T-Solvers");
    py::module m_omp  = m.def_submodule("omp_based",  "OMP-based T-Solvers");
    py::module m_afs  = m.def_submodule("afs_based",  "AFS-based T-Solvers");

    /**
     * @brief Variants defining the internal optimization mode utilized by the TNCGMP solver.
     */
    py::enum_<trex::tsolvers::ad::NCGMPVariant>(m_omp, "NCGMPVariant")
        .value("LINE_SEARCH",
               trex::tsolvers::ad::NCGMPVariant::LINE_SEARCH,
               "Standard Matching Pursuit (1D projection).")
        .value("FULLY_CORRECTIVE",
              trex::tsolvers::ad::NCGMPVariant::FULLY_CORRECTIVE,
              "Computes fully corrective projections for all active set members at each step.")
        .export_values();

    // Every input except X, D, y.
    bind_solver_options(m);

    // -------------------------------------------------------------------------
    // LARS-based sub-module
    // -------------------------------------------------------------------------
    using namespace trex::tsolvers::ad::linear_model::lars_based;

    bind_standard_tsolver<TSolverLARS>(m_lars, "TSolverLARS",
        "Terminating least angle regression (T-LARS) solver. The solver follows the least angle\n"
        "regression path on the design X and the dummies D and stops when ``T_stop`` dummies are in the\n"
        "active set. A variable that entered the active set stays in it. T-LARS is the default solver\n"
        "of the T-Rex selector.\n"
        "\n"
        "References\n"
        "----------\n"
        "B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, \"Least angle regression,\" Ann.\n"
        "  Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n",
        "Plain T-LARS reads no family hyperparameter.")
        .def("get_lambda", &PySolverWrapper<TSolverLARS>::get_lambda,
             "Get the regularization parameter sequence (max correlation per step).")
        .def("get_kahan_refresh_interval", &PySolverWrapper<TSolverLARS>::get_kahan_refresh_interval,
             kGetKahanDoc)
        .def("set_kahan_refresh_interval", &PySolverWrapper<TSolverLARS>::set_kahan_refresh_interval,
             py::arg("interval"), kSetKahanDoc);

    bind_standard_tsolver<TSolverLASSO>(m_lars, "TSolverLASSO",
        "Terminating LASSO (T-LASSO) solver. The solver follows the LARS-LASSO path, the exact LASSO\n"
        "path up to its stop. A variable whose coefficient crosses zero leaves the active set and can\n"
        "enter again later. The actions report an entry with a positive index and a removal with a\n"
        "negative one.\n"
        "\n"
        "References\n"
        "----------\n"
        "R. Tibshirani, \"Regression shrinkage and selection via the lasso,\" J. R. Stat. Soc. Ser.\n"
        "  B Stat. Methodol., vol. 58, no. 1, pp. 267–288, 1996,\n"
        "  doi: 10.1111/j.2517-6161.1996.tb02080.x.\n"
        "B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, \"Least angle regression,\" Ann.\n"
        "  Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.\n"
        "M. R. Osborne, B. Presnell, and B. A. Turlach, \"On the LASSO and its dual,\" J. Comput.\n"
        "  Graph. Statist., vol. 9, no. 2, pp. 319–337, 2000,\n"
        "  doi: 10.1080/10618600.2000.10474883.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n")
        .def("get_lambda", &PySolverWrapper<TSolverLASSO>::get_lambda,
             "Get the regularization parameter sequence (max correlation per step).")
        .def("get_num_removals", &PySolverWrapper<TSolverLASSO>::get_num_removals, kNumRemovalsDoc)
        .def("get_cycling_ratio", &PySolverWrapper<TSolverLASSO>::get_cycling_ratio, kCyclingRatioDoc)
        .def("get_kahan_refresh_interval", &PySolverWrapper<TSolverLASSO>::get_kahan_refresh_interval,
             kGetKahanDoc)
        .def("set_kahan_refresh_interval", &PySolverWrapper<TSolverLASSO>::set_kahan_refresh_interval,
             py::arg("interval"), kSetKahanDoc);

    bind_standard_tsolver<TSolverStepwise>(m_lars, "TSolverStepwise",
        "Terminating forward stepwise regression (T-Stepwise) solver. Each step adds the variable with\n"
        "the largest absolute correlation with the residual and takes the full least-squares step on\n"
        "the active set, so the residual is orthogonal to every active variable afterwards. No variable\n"
        "leaves the active set.\n"
        "\n"
        "References\n"
        "----------\n"
        "B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, \"Least angle regression,\" Ann.\n"
        "  Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n")
        .def("get_lambda", &PySolverWrapper<TSolverStepwise>::get_lambda,
             "Get the regularization parameter sequence (max correlation per step).");

    bind_standard_tsolver<TSolverStagewise>(m_lars, "TSolverStagewise",
        "Terminating incremental forward stagewise regression (T-Stagewise) solver, computed along the\n"
        "LARS-stagewise path. A coefficient moves only in the direction of the sign of its correlation.\n"
        "A variable that this rule removes from the active set keeps its coefficient, so the support of\n"
        "the coefficient path can be larger than the active set. The selection and the count of dummies\n"
        "that stops the path follow the support of the coefficients, and ``get_actives()`` lists the\n"
        "active set alone.\n"
        "\n"
        "References\n"
        "----------\n"
        "B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, \"Least angle regression,\" Ann.\n"
        "  Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.\n"
        "T. Hastie, J. Taylor, R. Tibshirani, and G. Walther, \"Forward stagewise regression and\n"
        "  the monotone lasso,\" Electron. J. Stat., vol. 1, pp. 1–29, 2007,\n"
        "  doi: 10.1214/07-EJS004.\n"
        "R. J. Tibshirani, \"A general framework for fast stagewise algorithms,\" J. Mach. Learn.\n"
        "  Res., vol. 16, no. 78, pp. 2543–2588, 2015.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n")
        .def("get_lambda", &PySolverWrapper<TSolverStagewise>::get_lambda,
             "Get the regularization parameter sequence (max correlation per step).")
        .def("get_num_removals", &PySolverWrapper<TSolverStagewise>::get_num_removals,
             "Get the total number of coefficient removals.")
        .def("get_cycling_ratio", &PySolverWrapper<TSolverStagewise>::get_cycling_ratio, kCyclingRatioDoc)
        .def("get_kahan_refresh_interval", &PySolverWrapper<TSolverStagewise>::get_kahan_refresh_interval,
             kGetKahanDoc)
        .def("set_kahan_refresh_interval", &PySolverWrapper<TSolverStagewise>::set_kahan_refresh_interval,
             py::arg("interval"), kSetKahanDoc);

    bind_standard_tsolver<TSolverENET>(m_lars, "TSolverENET",
        "Terminating elastic net (T-ENET) solver, computed along the native LARS-EN path. The penalty\n"
        "is the L1 norm plus ``lambda2`` times the squared L2 norm, and ``lambda2 = 0`` gives the T-LASSO\n"
        "path. RSS, R^2 and ``get_residuals()`` count the n data rows, the fit of the naive elastic net,\n"
        "and Mallows' Cp takes the rule of ``get_cp()`` that every solver takes.\n"
        "\n"
        "References\n"
        "----------\n"
        "H. Zou and T. Hastie, \"Regularization and variable selection via the elastic net,\" J. R.\n"
        "  Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,\n"
        "  doi: 10.1111/j.1467-9868.2005.00503.x.\n"
        "B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, \"Least angle regression,\" Ann.\n"
        "  Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n",
        "Reads options.lambda2, the secondary L2 penalty (default 0: the lasso path).")
        .def("get_lambda", &PySolverWrapper<TSolverENET>::get_lambda,
             "Get the regularization parameter sequence, one value per step: the knot at its start, the max "
             "correlation that the step uses.")
        .def("get_alpha", &PySolverWrapper<TSolverENET>::get_alpha,
             "Get the elastic net mixing parameter alpha = lambda1 / (lambda1 + lambda2), with lambda1 the "
             "current level after the last step (1 before the first step).")
        .def("get_lambda2", &PySolverWrapper<TSolverENET>::get_lambda2, kRidgeLambda2Doc)
        .def("get_num_removals", &PySolverWrapper<TSolverENET>::get_num_removals, kNumRemovalsDoc)
        .def("get_cycling_ratio", &PySolverWrapper<TSolverENET>::get_cycling_ratio, kCyclingRatioDoc);

    bind_standard_tsolver<TSolverENETAug>(m_lars, "TSolverENETAug",
        "Terminating elastic net (T-ENET-Aug) solver by row augmentation. The ridge penalty is written\n"
        "into an augmented data system of n + p + L rows, which an inner T-LASSO path solves, or a pure\n"
        "T-LARS path when ``tenet_aug_use_lars`` is set. The T-Rex+GVS selector of the 1.x versions built\n"
        "the elastic net in this way. The solver owns the augmented copies, so its memory grows by\n"
        "(n + p + L)(p + L + 1) numbers for ``lambda2 > 0``.\n"
        "\n"
        "The solver standardizes its own copies of X, D and y as TSolverENET does in place (``normalize``,\n"
        "``intercept``, ``scaling_mode``), counts the intercept under ``intercept`` or ``precentered`` as\n"
        "TSolverENET does, keeps the dropped columns out of the inner path and gives the coefficients and\n"
        "the intercept on the original scale of X and D. RSS, R^2, Cp and ``get_residuals()`` count the n\n"
        "data rows, not the ridge rows, as TSolverENET does. The solver logs the drop warnings of the\n"
        "standardization, but not the warning on already preprocessed X or D, because it never writes the\n"
        "caller's X, D or y. Its path equals that of TSolverENET in exact arithmetic when ``precentered``\n"
        "is set only on centered X, D and y, and numerically on data without ties or collinearity inside\n"
        "the tolerance. The pure-LARS inner path stays outside this equivalence. X, D and y stay\n"
        "unchanged.\n"
        "\n"
        "References\n"
        "----------\n"
        "H. Zou and T. Hastie, \"Regularization and variable selection via the elastic net,\" J. R.\n"
        "  Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,\n"
        "  doi: 10.1111/j.1467-9868.2005.00503.x.\n"
        "B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, \"Least angle regression,\" Ann.\n"
        "  Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"False discovery rate control for grouped\n"
        "  variable selection in high-dimensional linear models using the T-Knock filter,\" in\n"
        "  Proc. 30th Eur. Signal Process. Conf. (EUSIPCO), 2022, pp. 892–896,\n"
        "  doi: 10.23919/EUSIPCO55093.2022.9909883.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n",
        "Reads options.lambda2, the preprocessing flags (normalize, intercept, scaling_mode) of its own "
        "copies, options.precentered, and options.tenet_aug_use_lars (pure-LARS inner path).",
        DesignAccess::kCopies)
        .def("get_lambda", &PySolverWrapper<TSolverENETAug>::get_lambda,
             "Get the regularization parameter sequence, one value per step: the knot at its start, the max "
             "correlation that the step of the inner solver uses.")
        .def("get_alpha", &PySolverWrapper<TSolverENETAug>::get_alpha,
             "Get the elastic net mixing parameter alpha = lambda1 / (lambda1 + lambda2), with lambda1 the "
             "current level after the last step, the max correlation of the active columns of the inner "
             "solver (1 before the first step).")
        .def("get_lambda2", &PySolverWrapper<TSolverENETAug>::get_lambda2, kRidgeLambda2Doc);

    // TIENETAug: Informed Elastic Net via augmented LASSO (group-ridge penalty);
    // the group vector is data, not an option.
    py::class_<PySolverWrapper<TSolverIENETAug>> cls_tienet_aug(m_lars, "TSolverIENETAug",
        "Terminating informed elastic net (T-IENET-Aug) solver by row augmentation. The group-ridge\n"
        "penalty is written into the data as one augmented row per group, scaled by the square root of\n"
        "``lambda2``, and an inner T-LASSO path solves the augmented system, or a pure T-LARS path when\n"
        "``tenet_aug_use_lars`` is set. The T-Rex+GVS selector runs it for the type IEN with the solver\n"
        "type TIENET_AUG.\n"
        "\n"
        "The solver standardizes its own copies of X, D and y as TSolverIENET does in place\n"
        "(``normalize``, ``intercept``, ``scaling_mode``), keeps the dropped columns out of the inner path\n"
        "and gives the coefficients and the intercept on the original scale of X and D. It bounds the\n"
        "active set by n - 1 + M under ``intercept`` or ``precentered`` and by n + M without them (n - 1\n"
        "or n at ``lambda2 = 0``), as TSolverIENET does. RSS, R^2, Cp and ``get_residuals()`` count the n\n"
        "data rows, not the group-ridge rows, as TSolverIENET does. The solver logs the drop warnings of\n"
        "the standardization, but not the warning on already preprocessed X or D, because it never writes\n"
        "the caller's X, D or y. Its path equals that of TSolverIENET in exact arithmetic when\n"
        "``precentered`` is set only on centered X, D and y, and numerically on data without ties or\n"
        "collinearity inside the tolerance. The pure-LARS inner path stays outside this equivalence. X, D\n"
        "and y stay unchanged.\n"
        "\n"
        "References\n"
        "----------\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The informed elastic net for fast grouped\n"
        "  variable selection and FDR control in genomics research,\" in Proc. IEEE 9th Int.\n"
        "  Workshop Comput. Adv. Multi-Sensor Adapt. Process. (CAMSAP), 2023, pp. 466–470,\n"
        "  doi: 10.1109/CAMSAP58249.2023.10403489.\n"
        "H. Zou and T. Hastie, \"Regularization and variable selection via the elastic net,\" J. R.\n"
        "  Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,\n"
        "  doi: 10.1111/j.1467-9868.2005.00503.x.\n"
        "B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, \"Least angle regression,\" Ann.\n"
        "  Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n");
    cls_tienet_aug.def(py::init<Eigen::Ref<Eigen::MatrixXd>, Eigen::Ref<Eigen::MatrixXd>,
                                const Eigen::Ref<const Eigen::VectorXd>&, const Eigen::VectorXi&,
                                const trex::tsolvers::ad::TSolverOptions&>(),
             py::arg("X"),
             py::arg("D"),
             py::arg("y"),
             py::arg("groups"),
             py::arg("options") = trex::tsolvers::ad::TSolverOptions{},
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             ("Initializes the augmented-LASSO Informed Elastic Net solver on copies of X, D and y with a"
              " 0-based group id per original variable (`groups`, length p); reads options.lambda2 (the"
              " group-ridge penalty), the preprocessing flags (normalize, intercept, scaling_mode) of its"
              " own copies, options.precentered, and options.tenet_aug_use_lars." +
              kAugmentedContractDoc).c_str());
    cls_tienet_aug.def(py::init([](const DesignArgument& X, const DesignArgument& D,
                                   const Eigen::Ref<const Eigen::VectorXd>& y,
                                   const Eigen::VectorXi& groups,
                                   const trex::tsolvers::ad::TSolverOptions& options) {
                 auto [X_ref, D_ref] = solver_design_refs(X, D, options, DesignAccess::kCopies);
                 return std::make_unique<PySolverWrapper<TSolverIENETAug>>(X_ref, D_ref, y, groups, options);
             }),
             py::arg("X"), py::arg("D"), py::arg("y"), py::arg("groups"),
             py::arg("options") = trex::tsolvers::ad::TSolverOptions{},
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             kAugmentedReaderDoc.c_str());
    add_standard_tsolver_methods<TSolverIENETAug>(cls_tienet_aug);
    cls_tienet_aug
        .def("get_lambda", &PySolverWrapper<TSolverIENETAug>::get_lambda,
             "Get the regularization parameter sequence, one value per step: the knot at its start, the max "
             "correlation that the step of the inner solver uses.")
        .def("get_lambda2", &PySolverWrapper<TSolverIENETAug>::get_lambda2,
             "Get the group-ridge penalty lambda2 used.")
        .def("get_groups", &PySolverWrapper<TSolverIENETAug>::get_groups,
             "Get the 0-based group id per original variable (length p).")
        .def("get_num_groups", &PySolverWrapper<TSolverIENETAug>::get_num_groups,
             "Get the number of disjoint groups.");

    // TIENET: native pathwise LARS-IEN (no augmented copies); groups are data.
    bind_groups_tsolver<TSolverIENET>(m_lars, "TSolverIENET",
        "Terminating informed elastic net (T-IENET) solver, computed along the native LARS-IEN path.\n"
        "The ridge part of the penalty acts on the groups of variables (the group-ridge penalty) with\n"
        "the weight ``lambda2``, and the solver makes no augmented copy of the data. The T-Rex+GVS\n"
        "selector runs it for the type IEN with the solver type TIENET.\n"
        "\n"
        "References\n"
        "----------\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The informed elastic net for fast grouped\n"
        "  variable selection and FDR control in genomics research,\" in Proc. IEEE 9th Int.\n"
        "  Workshop Comput. Adv. Multi-Sensor Adapt. Process. (CAMSAP), 2023, pp. 466–470,\n"
        "  doi: 10.1109/CAMSAP58249.2023.10403489.\n"
        "H. Zou and T. Hastie, \"Regularization and variable selection via the elastic net,\" J. R.\n"
        "  Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,\n"
        "  doi: 10.1111/j.1467-9868.2005.00503.x.\n"
        "B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, \"Least angle regression,\" Ann.\n"
        "  Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n",
        "Reads options.lambda2, the group-ridge penalty.")
        .def("get_lambda", &PySolverWrapper<TSolverIENET>::get_lambda,
             "Get the regularization parameter sequence (max correlation per step).")
        .def("get_lambda2", &PySolverWrapper<TSolverIENET>::get_lambda2,
             "Get the group-ridge penalty lambda2 used.")
        .def("get_groups", &PySolverWrapper<TSolverIENET>::get_groups,
             "Get the 0-based group id per original variable (length p).")
        .def("get_num_groups", &PySolverWrapper<TSolverIENET>::get_num_groups,
             "Get the number of disjoint groups.")
        .def("get_num_removals", &PySolverWrapper<TSolverIENET>::get_num_removals, kNumRemovalsDoc)
        .def("get_cycling_ratio", &PySolverWrapper<TSolverIENET>::get_cycling_ratio, kCyclingRatioDoc)
        .def("get_kahan_refresh_interval", &PySolverWrapper<TSolverIENET>::get_kahan_refresh_interval,
             kGetKahanDoc)
        .def("set_kahan_refresh_interval", &PySolverWrapper<TSolverIENET>::set_kahan_refresh_interval,
             py::arg("interval"), kSetKahanDoc);

    // TIKNET: native LARS homotopy under lambda2 * beta' K beta (FOLDED dummies).
    bind_tikhonov_tsolver<TSolverTIKNET>(m_lars, "TSolverTIKNET",
        "Terminating Tikhonov net (T-TIKNET) solver, computed along the native LARS-TIK path. The\n"
        "penalty is the L1 norm plus the quadratic form ``lambda2 * beta' K beta`` with a sparse positive\n"
        "semidefinite matrix K, which is ``K = Gamma' Gamma`` for a regularization operator Gamma. The\n"
        "dummies are coupled to the penalty in the folded form alone. The T-Rex+Tikhonov selector runs\n"
        "this solver.\n"
        "\n"
        "References\n"
        "----------\n"
        "A. N. Tikhonov, \"Solution of incorrectly formulated problems and the regularization\n"
        "  method,\" Soviet Math. Dokl., vol. 4, pp. 1035–1038, 1963 (English translation of Dokl.\n"
        "  Akad. Nauk SSSR 151 (1963), no. 3, 501–504).\n"
        "Y. Park, L. Reichel, G. Rodriguez, and X. Yu, \"Parameter determination for Tikhonov\n"
        "  regularization problems in general form,\" J. Comput. Appl. Math., vol. 343, pp. 12–25,\n"
        "  2018, doi: 10.1016/j.cam.2018.04.049.\n"
        "A. E. Hoerl and R. W. Kennard, \"Ridge regression: Biased estimation for nonorthogonal\n"
        "  problems,\" Technometrics, vol. 42, no. 1, pp. 80–86, 2000,\n"
        "  doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970 article in the Special 40th\n"
        "  Anniversary Issue).\n"
        "Y. Miche, M. van Heeswijk, P. Bas, O. Simula, and A. Lendasse, \"TROP-ELM: A\n"
        "  double-regularized ELM using LARS and Tikhonov regularization,\" Neurocomputing,\n"
        "  vol. 74, pp. 2413–2421, 2011, doi: 10.1016/j.neucom.2010.12.042.\n"
        "B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, \"Least angle regression,\" Ann.\n"
        "  Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.\n"
        "J. Machkour, M. Muma, and D. P. Palomar, \"The Terminating-Random Experiments selector:\n"
        "  Fast high-dimensional variable selection with false discovery rate control,\" Signal\n"
        "  Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.\n",
        "Reads options.lambda2, the quadratic penalty weight; FOLDED dummy coupling only "
        "(D.cols() a multiple of X.cols() when lambda2 > 0).")
        .def("get_lambda", &PySolverWrapper<TSolverTIKNET>::get_lambda,
             "Get the regularization parameter sequence (max correlation per step).")
        .def("get_lambda2", &PySolverWrapper<TSolverTIKNET>::get_lambda2,
             "Get the quadratic penalty weight lambda2 used.")
        .def("get_tikhonov_K", &PySolverWrapper<TSolverTIKNET>::get_tikhonov_K,
             "The Tikhonov matrix K as a sparse p x p matrix (scipy.sparse.csc_matrix).")
        .def("get_num_removals", &PySolverWrapper<TSolverTIKNET>::get_num_removals, kNumRemovalsDoc)
        .def("get_cycling_ratio", &PySolverWrapper<TSolverTIKNET>::get_cycling_ratio, kCyclingRatioDoc)
        .def("get_kahan_refresh_interval", &PySolverWrapper<TSolverTIKNET>::get_kahan_refresh_interval,
             kGetKahanDoc)
        .def("set_kahan_refresh_interval", &PySolverWrapper<TSolverTIKNET>::set_kahan_refresh_interval,
             py::arg("interval"), kSetKahanDoc);

    // -------------------------------------------------------------------------
    // OMP-based sub-module
    // -------------------------------------------------------------------------
    using namespace trex::tsolvers::ad::linear_model::omp_based;

    bind_standard_tsolver<TSolverOMP>(m_omp, "TSolverOMP",
        "Terminating orthogonal matching pursuit (T-OMP) solver. Each step adds the variable with the\n"
        "largest absolute correlation with the residual and refits the coefficients of the active set\n"
        "by least squares. No variable leaves the active set.\n"
        "\n"
        "References\n"
        "----------\n"
        "Y. C. Pati, R. Rezaiifar, and P. S. Krishnaprasad, \"Orthogonal matching pursuit:\n"
        "  Recursive function approximation with applications to wavelet decomposition,\" in Proc.\n"
        "  27th Asilomar Conf. Signals, Syst., Comput., 1993, pp. 40–44,\n"
        "  doi: 10.1109/ACSSC.1993.342465.\n"
        "J. A. Tropp, \"Greed is good: Algorithmic results for sparse approximation,\" IEEE Trans.\n"
        "  Inf. Theory, vol. 50, no. 10, pp. 2231–2242, 2004, doi: 10.1109/TIT.2004.834793.\n"
        "T. Blumensath and M. E. Davies, \"On the difference between orthogonal matching pursuit\n"
        "  and orthogonal least squares,\" unpublished note, draft of March 29, 2007.\n"
        "F. Scheidt and M. Muma, \"Terminating greedy pursuits for high-dimensional false\n"
        "  discovery rate control,\" in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,\n"
        "  pp. 2511–2515.\n",
        "Reads options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.");
    bind_standard_tsolver<TSolverGP>(m_omp, "TSolverGP",
        "Terminating gradient pursuit (T-GP) solver. Each step selects a variable as T-OMP does and\n"
        "then moves the coefficients of the active set along the gradient with the optimal step size,\n"
        "in place of the least-squares refit, after Blumensath and Davies. The same variable can be\n"
        "selected in several steps.\n"
        "\n"
        "References\n"
        "----------\n"
        "T. Blumensath and M. E. Davies, \"Gradient pursuits,\" IEEE Trans. Signal Process.,\n"
        "  vol. 56, no. 6, pp. 2370–2382, 2008, doi: 10.1109/TSP.2007.916124.\n"
        "F. Scheidt and M. Muma, \"Terminating greedy pursuits for high-dimensional false\n"
        "  discovery rate control,\" in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,\n"
        "  pp. 2511–2515.\n",
        "Reads options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.");
    bind_standard_tsolver<TSolverACGP>(m_omp, "TSolverACGP",
        "Terminating approximate conjugate gradient pursuit (T-ACGP) solver. The solver works as T-GP\n"
        "and moves along an approximate conjugate gradient direction, after Blumensath and Davies. This\n"
        "follows the least-squares refit of T-OMP more closely at the cost per step of T-GP.\n"
        "\n"
        "References\n"
        "----------\n"
        "T. Blumensath and M. E. Davies, \"Gradient pursuits,\" IEEE Trans. Signal Process.,\n"
        "  vol. 56, no. 6, pp. 2370–2382, 2008, doi: 10.1109/TSP.2007.916124.\n"
        "F. Scheidt and M. Muma, \"Terminating greedy pursuits for high-dimensional false\n"
        "  discovery rate control,\" in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,\n"
        "  pp. 2511–2515.\n",
        "Reads options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.");
    bind_standard_tsolver<TSolverMP>(m_omp, "TSolverMP",
        "Terminating matching pursuit (T-MP) solver. Each step selects the variable with the largest\n"
        "absolute correlation with the residual and updates the coefficient of this variable alone,\n"
        "after Blumensath and Davies. No least-squares refit takes place, so a step costs one pass over\n"
        "the candidates, and the same variable can be selected in several steps.\n"
        "\n"
        "References\n"
        "----------\n"
        "S. G. Mallat and Z. Zhang, \"Matching pursuits with time-frequency dictionaries,\" IEEE\n"
        "  Trans. Signal Process., vol. 41, no. 12, pp. 3397–3415, 1993, doi: 10.1109/78.258082.\n"
        "F. Scheidt and M. Muma, \"Terminating greedy pursuits for high-dimensional false\n"
        "  discovery rate control,\" in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,\n"
        "  pp. 2511–2515.\n",
        "Reads options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.");
    bind_standard_tsolver<TSolverOOLS>(m_omp, "TSolverOOLS",
        "Terminating orthogonal least squares (T-OLS) solver. The solver works as T-OMP with another\n"
        "selection rule. The correlation of a candidate with the residual is divided by the norm of the\n"
        "part of the candidate that is orthogonal to the active set. A step costs one pass over the\n"
        "candidates, as for T-OMP.\n"
        "\n"
        "References\n"
        "----------\n"
        "S. Chen, S. A. Billings, and W. Luo, \"Orthogonal least squares methods and their\n"
        "  application to non-linear system identification,\" Int. J. Control, vol. 50, no. 5,\n"
        "  pp. 1873–1896, 1989, doi: 10.1080/00207178908953472.\n"
        "T. Blumensath and M. E. Davies, \"On the difference between orthogonal matching pursuit\n"
        "  and orthogonal least squares,\" unpublished note, draft of March 29, 2007.\n"
        "F. Scheidt and M. Muma, \"Terminating greedy pursuits for high-dimensional false\n"
        "  discovery rate control,\" in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,\n"
        "  pp. 2511–2515.\n",
        "Reads options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.");
    bind_standard_tsolver<TSolverNCGMP>(m_omp, "TSolverNCGMP",
        "Terminating norm-corrective generalized matching pursuit (T-NCGMP) solver. The solver\n"
        "implements the norm-corrective generalized matching pursuit of Locatello et al. The option\n"
        "``ncgmp_variant`` chooses the update. LINE_SEARCH moves along one variable, and FULLY_CORRECTIVE\n"
        "refits the active set by least squares. For the least-squares loss of the linear model the two\n"
        "variants give exactly the paths of T-MP and of T-OMP.\n"
        "\n"
        "References\n"
        "----------\n"
        "F. Locatello, R. Khanna, M. Tschannen, and M. Jaggi, \"A unified optimization view on\n"
        "  generalized matching pursuit and Frank-Wolfe,\" in Proc. 20th Int. Conf. Artif. Intell.\n"
        "  Statist. (AISTATS), Proc. Mach. Learn. Res. vol. 54, 2017, pp. 860–868.\n"
        "F. Scheidt and M. Muma, \"Terminating greedy pursuits for high-dimensional false\n"
        "  discovery rate control,\" in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,\n"
        "  pp. 2511–2515.\n",
        "Reads options.ncgmp_variant (LINE_SEARCH or FULLY_CORRECTIVE) and options.exch_tie_alpha / "
        "exch_tie_floor, the exchangeable-tie band.");

    // -------------------------------------------------------------------------
    // AFS-based sub-module
    // -------------------------------------------------------------------------
    using namespace trex::tsolvers::ad::linear_model::afs_based;

    bind_standard_tsolver<TSolverAFS>(m_afs, "TSolverAFS",
        "Terminating adaptive forward stepwise regression (T-AFS) solver. The solver adapts the\n"
        "adaptive forward stepwise algorithm of Zhang and Tibshirani. Its shrinkage parameter ``rho_afs``\n"
        "in (0, 1] interpolates between forward stepwise regression (``rho_afs = 1``) and the LARS-LASSO\n"
        "path (``rho_afs`` towards 0). The reported degrees of freedom count the active set and the\n"
        "intercept. With ``rho_afs < 1`` the fit is shrunken and its effective degrees of freedom are\n"
        "smaller, so a Cp value on this count penalizes conservatively.\n"
        "\n"
        "References\n"
        "----------\n"
        "I. Zhang and R. Tibshirani, \"Adaptive forward stepwise: A method for high sparsity\n"
        "  regression,\" J. Mach. Learn. Res., vol. 27, no. 35, pp. 1–24, 2026.\n"
        "F. Scheidt and M. Muma, \"Terminating greedy pursuits for high-dimensional false\n"
        "  discovery rate control,\" in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,\n"
        "  pp. 2511–2515.\n",
        "Reads options.rho_afs, the shrinkage step in (0, 1] (1: forward stepwise), and the"
        " exchangeable-tie fields.");
}
// =====================================================================================
#endif /* End of TREX_PYTHON_TSOLVER_BINDINGS_HPP */
// =====================================================================================
