// ===================================================================================
// tsolver_base.hpp
// ===================================================================================
#ifndef TSOLVERS_TSOLVER_BASE_HPP
#define TSOLVERS_TSOLVER_BASE_HPP
// ===================================================================================
/**
 * @file tsolver_base.hpp
 *
 * @brief Abstract base class TSolverBase as template for all terminating variable
 * selection solvers.
 */
// ===================================================================================

// std includes
#include <cstdint>
#include <fstream>
#include <optional>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <random>
#include <unordered_map>
#include <vector>

// Cereal includes
#include <cereal/cereal.hpp>
#include <cereal/types/vector.hpp>
#include <cereal/types/string.hpp>
#include <cereal/archives/portable_binary.hpp>
// The checked input archive is registered before polymorphic.hpp, so every registered solver binds it
#include <utils/serialization/utils_cereal_checked_archive.hpp>
#include <cereal/types/polymorphic.hpp>


// Eigen includes
#include <Eigen/Dense>

// Utils includes
#include <utils/serialization/utils_cereal_eigen.hpp>
#include <utils/openmp/utils_openmp.hpp>
#include <utils/openmp/utils_eigen_threads.hpp>
#include <utils/number_text.hpp>

// tsolvers includes
#include <tsolvers/ad/solver_utils/solver_preprocessing.hpp>
#include <tsolvers/ad/solver_utils/buffer_registry.hpp>
#include <tsolvers/ad/tsolver_options.hpp>

// ===================================================================================

namespace trex::tsolvers::ad {

// ===================================================================================

/** @brief Column-scaling convention used by all solvers (unit-L2 or z-score).
 *  Aliased from the preprocessing utility so derived solvers in nested
 *  namespaces can refer to it unqualified as `TSolverScalingMode`. */
using TSolverScalingMode = solver_utils::preprocessing::TSolverScalingMode;

// ===================================================================================

/** @brief The scoped Eigen thread budget of utils/openmp/utils_eigen_threads.hpp,
 *  aliased so the solvers refer to it unqualified. */
using EigenThreadBudgetGuard = trex::utils::openmp::EigenThreadBudgetGuard;

// ===================================================================================

/**
 * @brief One recorded step of the sparse coefficient path: the coefficient
 * values on the step's support. Every index not listed is exactly zero.
 * Indices live in the unified [0, p_original + num_dummies) space.
 */
struct SparseBetaStep {
    /** @brief Global variable indices carrying a coefficient at this step. */
    std::vector<std::size_t> idx;

    /** @brief Coefficient values aligned with idx. */
    std::vector<double> val;

    template<class Archive>
    void serialize(Archive& archive) { archive(idx, val); }
};


/**
 * @brief Consumer-facing sparse beta path on the original coefficient scale;
 * steps[s] corresponds to dense column s.
 */
struct SparseBetaPath {
    /** @brief Number of rows of the dense equivalent (p_original + num_dummies). */
    std::size_t p_total{0};

    /** @brief Recorded steps; steps.size() == recorded solver steps + 1. */
    std::vector<SparseBetaStep> steps;

    /** @brief Densify to the (p_total x steps) coefficient-path matrix.
     *  O(p_total * steps) memory — small-scale/test use only. */
    Eigen::MatrixXd dense() const {
        Eigen::MatrixXd M = Eigen::MatrixXd::Zero(
            static_cast<Eigen::Index>(p_total),
            static_cast<Eigen::Index>(steps.size()));
        for (std::size_t s = 0; s < steps.size(); ++s) {
            for (std::size_t k = 0; k < steps[s].idx.size(); ++k) {
                M(static_cast<Eigen::Index>(steps[s].idx[k]),
                  static_cast<Eigen::Index>(s)) = steps[s].val[k];
            }
        }
        return M;
    }
};

// ===================================================================================

/**
 * @brief Abstract base class for all terminating variable selection solvers.
 * Provides unified state management, memory-mapping support, and handles the
 * split design matrix (Original Predictors X + Dummy Predictors D) via a
 * unified index space. get_memory_bytes() reports the heap bytes a solver holds,
 * without the borrowed X and D. A file holds the state of the tie breaker as
 * text in the form of the C++ standard library that wrote it. libstdc++ (GCC:
 * Linux, and R on Windows) writes the 624 words of the state and its position,
 * while libc++ (Clang: macOS) and the Microsoft library (MSVC: Python on
 * Windows) write the 624 words alone. A file of the other form is refused on
 * load, so R and Python on Windows cannot exchange a file. load() throws
 * std::runtime_error for it (read_rng_state()).
 */
class TSolverBase {
protected:
    // ==========================================================================
    // Data Members
    // ==========================================================================
    /** @brief View of the original design matrix X (disengaged until connected).
     *  Stored by value: only the underlying DATA buffer must outlive the
     *  solver, not the caller's Eigen::Map wrapper object. */
    std::optional<Eigen::Map<Eigen::MatrixXd>> X_{};

    /** @brief View of the dummy design matrix D (disengaged until connected). */
    std::optional<Eigen::Map<Eigen::MatrixXd>> D_{};

    /** @brief Response vector y. */
    Eigen::VectorXd y_{};

    /** @brief Residual vector r. */
    Eigen::VectorXd r_{};

    /** @brief Correlations vector. */
    Eigen::VectorXd correlations_{};

    /** @brief Cholesky factor of the active set. */
    Eigen::MatrixXd R_{};

    /** @brief Rank of the last update to R. */
    int last_updateR_rank_{0};

    // ==========================================================================
    // Path and Diagnostics
    // ==========================================================================
    /** @brief Sparse coefficient path: entry s holds support and values of
     *  dense path column s (recorded steps + 1 entries; entry 0 is the
     *  all-zero start). Memory is O(sum_t |support_t|) instead of the dense
     *  O((p + num_dummies) * steps). */
    std::vector<SparseBetaStep> betaPathSparse_{};

    /** @brief Running sparse coefficient vector at the current path position
     *  (beta_idx_/beta_val_ aligned; beta_pos_ maps global index -> slot).
     *  The support may exceed the active set: T-Stagewise NNLS removals
     *  freeze coefficients of variables that left the active set. */
    std::vector<std::size_t> beta_idx_{};

    /** @brief Values aligned with beta_idx_. */
    std::vector<double> beta_val_{};

    /** @brief Lookup: global variable index -> slot in beta_idx_/beta_val_.
     *  Rebuilt from beta_idx_ after deserialization. */
    std::unordered_map<std::size_t, std::size_t> beta_pos_{};

    /** @brief Residual sum of squares at each step. */
    std::vector<double> RSS_{};

    /** @brief Coefficient of determination (R^2) at each step. */
    std::vector<double> R2_{};

    /** @brief Actions taken at each step. */
    std::vector<std::vector<int>> actions_{};

    /** @brief Degrees of freedom at each step. */
    std::vector<std::size_t> DoF_{};

    /** @brief Number of variable additions at each step. */
    std::size_t num_additions_{0};

    /** @brief Indices of active variables at each step. */
    std::vector<std::size_t> actives_{};

    /** @brief Indices of inactive variables at each step. */
    std::vector<std::size_t> inactives_{};

    /** @brief Indices of dropped variables at each step. */
    std::vector<std::size_t> dropped_indices_{};

    /** @brief Flag indicating if any variables have been dropped. Default is false. */
    bool any_dropped_{false};

    // ==========================================================================
    // Configuration & Preprocessing
    // ==========================================================================
    /** @brief Flag indicating if the data should be normalized. Default is true. */
    bool normalize_{true};

    /** @brief Column-scaling convention applied when normalize_ is true.
     *  Default L2 (unit-L2 norm); ZSCORE divides by the sample standard deviation. */
    TSolverScalingMode scaling_mode_{TSolverScalingMode::L2};

    /** @brief Flag indicating if an intercept should be included. Default is true. */
    bool intercept_{true};

    /** @brief The caller centered X, D and y (TSolverOptions::precentered).
     *  Default is false. */
    bool precentered_{false};

    /** @brief Flag indicating if verbose output is enabled. Default is false. */
    bool verbose_{false};

    /** @brief Means of the original predictors X. */
    Eigen::VectorXd meansx_{};

    /** @brief Norms of the original predictors X. */
    Eigen::VectorXd normsx_{};

    /** @brief Means of the dummy predictors D. */
    Eigen::VectorXd meansd_{};

    /** @brief Norms of the dummy predictors D. */
    Eigen::VectorXd normsd_{};

    /** @brief Mean of the response variable y. Default is 0.0. */
    double mu_y_{0.0};

    /** @brief Maximum number of steps allowed. Default is 0. */
    std::size_t maxSteps_{0};

    /** @brief Current step in the algorithm. Default is 0. */
    std::size_t currentStep_{0};

    /** @brief Effective number of samples. Default is 0. */
    std::size_t effective_n_{0};

    /** @brief Maximum allowed size of the active set. Default is 0. */
    std::size_t max_actives_{0};

    /**
     * @brief Numerical tolerance for various checks (e.g., collinearity).
     * Default is machine epsilon.
     */
    double eps_ = std::numeric_limits<double>::epsilon();

    /** @brief Flag indicating if the solver is connected to the data. Default is false. */
    bool is_connected_{false};

    /** @brief Claims on the caller's X and D while this solver holds them
     *  preprocessed in place (writer: normalize or intercept on). Taken in
     *  preprocess(), released by restore() or destruction; readers and
     *  solvers resumed from a checkpoint never claim. Mutable because
     *  restore() is const. See solver_utils/buffer_registry.hpp. */
    mutable solver_utils::buffer_registry::BufferClaim claim_x_{};
    mutable solver_utils::buffer_registry::BufferClaim claim_d_{};

    /** @brief A bool whose move leaves the moved-from object false, so the
     *  write-back responsibility travels with a moved solver (like the
     *  buffer claims) and the moved-from destructor does not restore. */
    struct MoveResetFlag {
        bool value{false};
        MoveResetFlag() = default;
        MoveResetFlag(MoveResetFlag&& o) noexcept : value(o.value) { o.value = false; }
        MoveResetFlag& operator=(MoveResetFlag&& o) noexcept {
            if (this != &o) { value = o.value; o.value = false; }
            return *this;
        }
        MoveResetFlag(const MoveResetFlag&) = delete;
        MoveResetFlag& operator=(const MoveResetFlag&) = delete;
    };

    /** @brief True while THIS object's in-place preprocessing of X and D is
     *  in effect (set by preprocess(), cleared by restore() and by the
     *  destructor's write-back). Makes restore() idempotent and a no-op for
     *  readers; deliberately not serialized, so a solver resumed from a
     *  checkpoint in C++ is a reader, while an object that preprocessed and
     *  is then deserialized INTO (the R binding's load) keeps the
     *  responsibility to write back. */
    mutable MoveResetFlag holds_preprocessed_{};

    /** @brief True after restore() wrote X and D back: the state of the solver fits the
     *  standardized data, so a step refuses until reconnect() binds matrices again. */
    mutable bool gave_back_{false};

    // ==========================================================================
    // Dummy Tracking for FDR
    // ==========================================================================
    /** @brief Number of dummy variables. Default is 0. */
    std::size_t num_dummies_{0};

    /** @brief Number of active dummy variables. Default is 0. */
    std::size_t count_active_dummies_{0};

    /** @brief Number of original predictors. Default is 0. */
    std::size_t p_original_{0};

    /** @brief Start index of dummy variables. Default is 0. */
    std::size_t dummy_start_idx_{0};

    /** @brief Indices of dummy variables at each step. */
    std::vector<std::size_t> dummies_at_step_{};

    // ==========================================================================
    // Constructors
    // ==========================================================================
    /** @brief Default constructor. */
    TSolverBase() = default;

    /**
     * @brief Constructor of a TSolverBase object using data and options.
     *
     * @param X Design matrix (n x p).
     * @param D Dummy design matrix (n x num_dummies).
     * @param y Response vector (n).
     * @param options Every other input (TSolverOptions): the base applies the
     *        preprocessing flags (normalize, intercept, scaling_mode,
     *        verbose), the tolerance, the tie-break seed and the
     *        exchangeable-tie configuration; the family hyperparameters are
     *        read by the derived constructors.
     *
     * @note X and D are not copied nor owned, so changes to them alter the underlying data.
     *
     * @note The class has an internal column-dropping logic for unit L2-norm columns which is
     * active if normalize is true. Otherwise ensure that you exclude collinear columns a priori
     * before passing X or use an external preprocessing step for centering and l2-normalization.
     */
    TSolverBase(Eigen::Map<Eigen::MatrixXd>& X,
                 Eigen::Map<Eigen::MatrixXd>& D,
                 Eigen::Map<Eigen::VectorXd>& y,
                 const TSolverOptions& options);

public:
    /** @brief Virtual default destructor. (X_, D_ are non-owning views). */
    /** @brief Writes X and D back if this object's in-place preprocessing
     *  is still in effect (a writer that was never restore()d, including a
     *  derived constructor that threw after the base preprocessed), then
     *  releases the claims. The caller's buffers must still be alive: the
     *  bindings pin them (keep_alive / the XPtr protection slot). */
    virtual ~TSolverBase();

    /** @brief Deleted copy constructor. */
    TSolverBase(const TSolverBase&) = delete;

    /** @brief Deleted copy assignment operator. */
    TSolverBase& operator=(const TSolverBase&) = delete;

    /** @brief Defaulted move constructor. */
    TSolverBase(TSolverBase&&) = default;

    /** @brief Sets numerical tolerance for numeric comparisons internally.
     *  Virtual: the augmented wrappers forward it to their inner solver.
     *  @throws std::invalid_argument unless tol is positive and finite. The
     *          tolerance stays as it was then. */
    virtual void set_tolerance(double tol) { eps_ = valid_tolerance(tol, message_tag()); }

    /** @brief Old name of set_tolerance(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use set_tolerance(). */
    [[deprecated("Use set_tolerance()")]]
    virtual void setTolerance(double tol) final { return set_tolerance(tol); }

    /**
     * @brief Set the random seed for reproducible tie-breaking.
     *
     * @details Virtual: the augmented wrappers (TENETAug, TIENETAug) forward
     *          the seed to their inner solver, so a call through a
     *          TSolverBase pointer reaches the engine that breaks the ties.
     *
     * @param seed The seed value to initialize the random engine.
     */
    virtual void set_tie_seed(uint32_t seed) { rng_.seed(seed); }

    /** @brief Old name of set_tie_seed(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use set_tie_seed(). */
    [[deprecated("Use set_tie_seed()")]]
    virtual void setTieSeed(uint32_t seed) final { return set_tie_seed(seed); }

    /**
     * @brief Set the thread budget of the solver's own OpenMP regions.
     *
     * @details Virtual: the augmented wrappers forward it to their inner
     *          solver. 1: serial; at least 1 (TSolverOptions::n_threads).
     *
     * @param n_threads The budget, at least 1. A value below 1 throws
     *        std::invalid_argument, and the budget stays as it was.
     */
    virtual void set_num_threads(int n_threads) {
        n_threads_ = resolve_thread_budget(n_threads, message_tag());
    }

    /** @brief Old name of set_num_threads(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use set_num_threads(). */
    [[deprecated("Use set_num_threads()")]]
    virtual void setNumThreads(int n_threads) final { return set_num_threads(n_threads); }

    /** @brief The resolved thread budget of the solver's own regions (>= 1). */
    int get_num_threads() const noexcept { return n_threads_; }

    /**
     * @brief Configure exchangeability-calibrated stochastic tie-breaking for
     *        greedy candidate selection (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP
     *        and TAFS).
     *
     * @details When alpha > 0 and the step's top candidate j* is a real
     * predictor, the inactive real predictors k with |corr(x_j*, x_k)| >=
     * floor whose correlation-with-residual gap to the maximum lies within
     * alpha * ||x_j* -/+ x_k|| * ||r|| / sqrt(n) (the noise scale of the
     * pairwise ranking) are treated as statistically exchangeable with j*,
     * and ONE member of that set is picked uniformly at random (tie-break
     * RNG). Dummy picks are never randomized, so the dummy budget /
     * early-stop semantics are unchanged.
     *
     * Purpose: greedy solvers are winner-take-all — within a T-Rex random
     * experiment the in-sample winner of a highly correlated cluster is a
     * deterministic function of (X, y), so occurrence mass concentrates on
     * one cluster member and the dependency-aware (DA) deflation
     * delta = 2 - min|Phi_j - Phi_k| degenerates to the identity (no
     * suppression of collinear shadows). Randomizing statistically
     * indistinguishable picks restores the within-trial occurrence spread
     * across exchangeable cluster members that the DA deflation relies on
     * (LARS-type solvers produce this spread via their path geometry).
     * The T-Rex+DA selector runs these solvers with alpha = 0.25 unless its
     * control sets the band. Default 0 = off (exact legacy behavior). The
     * path solvers never call the band: T-LARS, T-LASSO, the elastic nets
     * T-ENET and T-IENET and their augmented twins, which keep the value
     * without passing it to their inner T-LASSO. A top candidate that is already
     * active (TGP, TACGP, TMP and the line-search TNCGMP re-select
     * variables) is never replaced.
     *
     * @param alpha Band width in units of the pairwise noise sd (<= 0: off).
     * @param floor Minimum |correlation| for exchangeability candidates,
     *              clamped to [0, 1) (default 0.5).
     */
    void set_exchangeable_tie(double alpha, double floor = 0.5) {
        exch_tie_alpha_ = (alpha > 0.0) ? alpha : 0.0;
        exch_tie_floor_ = std::min(std::max(floor, 0.0),
                                   1.0 - std::numeric_limits<double>::epsilon());
    }

    /** @brief Get the current random engine state (for serialization and reporting). */
    const std::mt19937& get_rng() const noexcept { return rng_; }

    // ==========================================================================
    // Pure Virtual Interface
    // ==========================================================================
    /**
     * @brief Execute a single step of the solver.
     *
     * @param T_stop The count of active dummies at which the solver stops. 0 computes the full path.
     * @param early_stop If true, the solver may stop early. Otherwise, the full path is computed.
     */
    virtual void execute_step(std::size_t T_stop = 0, bool early_stop = true) = 0;

    /** @brief Old name of execute_step(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use execute_step(). */
    [[deprecated("Use execute_step()")]]
    virtual void executeStep(std::size_t T_stop = 0, bool early_stop = true) final {
        return execute_step(T_stop, early_stop);
    }

    /** @brief The tag that the texts of the solver start with: the name of its enumerator of TSolverType,
     *  except TENETAug (TENET_AUG), TIENETAug (TIENET_AUG), and
     *  TNCGMP_LineSearch or TNCGMP_FullyCorrective (TNCGMP with the variant LINE_SEARCH or FULLY_CORRECTIVE). */
    virtual std::string solver_type_to_string() const = 0;

    /** @brief Old name of solver_type_to_string(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use solver_type_to_string(). */
    [[deprecated("Use solver_type_to_string()")]]
    virtual std::string solverTypeToString() const final { return solver_type_to_string(); }

    // ==========================================================================
    // Unified Public API
    // ==========================================================================
    /** @brief Return the estimated regression coefficients at a given step: 0 to the last step, or -1 for
     *  the last step.
     *  @throws std::logic_error before the first step, when the solver has no path.
     *  @throws std::out_of_range for a step outside the path, and for a negative step other than -1. */
    virtual Eigen::VectorXd get_beta(int step = -1) const;

    /** @brief Old name of get_beta(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use get_beta(). */
    [[deprecated("Use get_beta()")]]
    virtual Eigen::VectorXd getBeta(int step = -1) const final { return get_beta(step); }

    /** @brief Return the estimated intercept at a given step, the steps as get_beta() takes them; 0 for a
     *  solver without an intercept.
     *  @throws std::logic_error and std::out_of_range as get_beta(), with the name of this method. */
    virtual double get_intercept(int step = -1) const;

    /** @brief Old name of get_intercept(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use get_intercept(). */
    [[deprecated("Use get_intercept()")]]
    virtual double getIntercept(int step = -1) const final { return get_intercept(step); }

    /**
     * @brief Return the coefficient path on the original coefficient scale
     * (sparse layout). Memory is O(sum_t |support_t|). Callers that need the
     * dense (p_total x steps) matrix densify explicitly via
     * SparseBetaPath::dense() — an O((p + num_dummies) * steps) allocation
     * that is only appropriate at small scale.
     */
    virtual SparseBetaPath get_beta_path() const;

    /** @brief Old name of get_beta_path(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use get_beta_path(). */
    [[deprecated("Use get_beta_path()")]]
    virtual SparseBetaPath getBetaPathSparse() const final { return get_beta_path(); }

    /** @brief Return the estimated Mallows' Cp values: the all-zero start first, then one per
     *  step (get_num_steps() + 1 values). Cp_k = RSS_k / sigma^2 - n + 2 DoF_k, with the noise
     *  variance sigma^2 = RSS_i / (n - DoF_i) of the last step i with DoF_i < n and RSS_i > 0;
     *  NaN where DoF_k >= n, and in every entry when no step gives the estimate. Every solver
     *  takes this rule, the elastic-net solvers with RSS and DoF of the data rows. */
    virtual std::vector<double> get_cp() const;

    /** @brief Old name of get_cp(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use get_cp(). */
    [[deprecated("Use get_cp()")]]
    virtual std::vector<double> getCp() const final { return get_cp(); }

    /** @brief Return the estimated Mallows' Cp values with provided sigma squared: the all-zero
     *  start first, then one per step. */
    std::vector<double> get_cp(double sigma_hat_sq) const;

    /**
     * @brief Reverse the in-place preprocessing (centering/scaling) applied to
     * the design matrices at construction, and release the buffer claims.
     *
     * @details The in-place contract. A solver constructed with
     *          normalize = true or intercept = true is a WRITER: it transforms
     *          the caller's X and D in place through the maps, keeps the
     *          statistics (means, norms) itself, carries them in its
     *          checkpoint archive, and holds a claim on both buffers until
     *          restore() or destruction, both of which write X and D back
     *          (restore() is idempotent and must be given the buffers the solver
     *          was constructed on); a second writer on a claimed buffer throws,
     *          because a second in-place transformation is not idempotent (it
     *          moves the data by rounding). A solver
     *          constructed with normalize = false and intercept = false is a
     *          READER: it runs as constructed and never touches the buffers,
     *          which is how the T-Rex selectors run their solvers and how a
     *          pipeline with several solvers on one buffer should be built
     *          (pre-scale once in front, keep the statistics in the scaler,
     *          restore there). A solver resumed from a checkpoint is a
     *          reader that expects the buffers in the state they were saved
     *          in (keep the writer that saved it alive, or pre-scale once in
     *          front and run readers). y is never written: the constructor centers an internal
     *          copy. The path stays readable after a write-back, and execute_step()
     *          throws std::logic_error until reconnect() binds matrices in the state
     *          of the solver, because that state fits X and D standardized.
     *
     * @param X Reference to the design matrix (n x p), un-preprocessed in place.
     * @param D Reference to the dummy matrix (n x num_dummies), un-preprocessed in place.
     * @param y Reference to the response vector (n); only validated — the
     *          constructor centers an internal copy, so the caller's y buffer
     *          is never modified and needs no restoration.
     */
    void restore(Eigen::Map<Eigen::MatrixXd>& X,
                 Eigen::Map<Eigen::MatrixXd>& D,
                 Eigen::Map<Eigen::VectorXd>& y) const;

    /**
     * @brief Reconnect the solver with new data matrices.
     *
     * @details It binds a solver that load() brought back without data. A writer that
     *  holds X and D preprocessed rebinds only to the same matrices, because its
     *  write-back goes through the stored views: restore() gives them back first.
     *  The matrices have the p and L of the state, and the n of its response.
     *
     * @param X Reference to the new design matrix (n x p).
     * @param D Reference to the new dummy design matrix (n x num_dummies).
     *
     * @throws std::invalid_argument if the solver holds X and D preprocessed and the matrices
     *  are other ones, or if the dimensions do not match the solver's state.
     */
    virtual void reconnect(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::MatrixXd>& D);

    // --- Inline Getters (no explicit inline attribute necessary) ---
    /** @brief Return the residual sum of squares: the all-zero start first, then one per step
     *  (get_num_steps() + 1 values). */
    const std::vector<double>& get_rss() const noexcept { return RSS_; }

    /** @brief Return the R-squared values: the all-zero start first, then one per step
     *  (get_num_steps() + 1 values). */
    const std::vector<double>& get_r2() const noexcept { return R2_; }

    /** @brief Return the degrees of freedom: the all-zero start first, then one per step
     *  (get_num_steps() + 1 values). */
    const std::vector<std::size_t>& get_dof() const noexcept { return DoF_; }

    /** @brief Return the residuals of the n data rows at the current step, y minus the fit on the
     *  solver's scale (n values for every solver). The penalty rows that TSolverENET, TSolverENETAug
     *  and TSolverIENETAug carry internally are left out, so their RSS counts these n rows alone. */
    Eigen::VectorXd get_residuals() const noexcept {
        return r_.head(std::max<Eigen::Index>(r_.size() - num_penalty_rows(), 0));
    }

    /**
     * @brief Return the actions taken at each step.
     *
     * @details Entries follow the R `lars` convention: 1-based signed indices,
     * i.e. +(j+1) records the addition and -(j+1) the removal of 0-based
     * variable j. This keeps the sign meaningful for variable 0 and lets a
     * future R interface pass the values through unchanged; 0-based consumers
     * decode with |a| - 1.
     */
    const std::vector<std::vector<int>>& get_actions() const noexcept { return actions_; }

    /** @brief Return the indices of the variables that are active at the current step, predictors
     *  and dummies, in the merged index space. The dummies start at get_dummy_start_index(). */
    const std::vector<std::size_t>& get_actives() const noexcept { return actives_; }

    /** @brief Return the indices of the variables that are inactive at the current step, predictors
     *  and dummies, in the merged index space. The dummies start at get_dummy_start_index(). */
    const std::vector<std::size_t>& get_inactives() const noexcept { return inactives_; }

    /** @brief Return the indices of dropped variables at each step. */
    const std::vector<std::size_t>& get_dropped_indices() const noexcept { return dropped_indices_; }

    /** @brief Return the number of active variables at the current step. */
    std::size_t get_num_actives() const noexcept { return actives_.size(); }

    /** @brief Return the starting index of dummy variables. */
    std::size_t get_dummy_start_index() const noexcept { return dummy_start_idx_; }

    /** @brief Return the number of steps taken so far. */
    std::size_t get_num_steps() const noexcept { return currentStep_; }

    /** @brief Return whether the solver is currently connected to data. */
    bool is_connected() const noexcept { return is_connected_; }

    /** @brief Whether this object's in-place preprocessing of X and D is
     *  currently in effect, i.e. restore() would write back (a writer that
     *  has not been restored). False for readers and resumed solvers. */
    bool holds_preprocessed() const noexcept { return holds_preprocessed_.value; }

    /** @brief Whether another solver preprocesses X and D as this one does: the same
     *  normalize, intercept, precentered and scaling mode, the same sizes, and the same
     *  column means and norms up to a relative 1e-12. A writer that loads a saved state
     *  keeps the duty to write back with the loaded statistics, which needs this. */
    bool is_preprocessed_like(const TSolverBase& other) const noexcept;

    /** @brief Return the indices of the active predictors at the current step (dummies excluded). */
    std::vector<std::size_t> get_active_predictor_indices() const;

    /** @brief Return the indices of the active dummies at the current step, in the merged index
     *  space, so they start at get_dummy_start_index() and point at rows of get_beta_path(). */
    std::vector<std::size_t> get_active_dummy_indices() const;

    /**
     * @brief Return all warnings recorded so far (dropped columns, collinear
     * rejections, numerical issues). Warnings are always recorded and printed
     * to the warning stream regardless of the verbose flag (unless the
     * stream is muted process-wide via
     * trex::utils::logging::set_warnings_enabled(false) — MC harness use).
     * A text names a column by its position in the merged index space,
     * counted from 0, and says so with "(0-based)".
     */
    const std::vector<std::string>& get_warnings() const noexcept { return warnings_; }

    /** @brief Clear the recorded warnings. */
    void clear_warnings() noexcept { warnings_.clear(); }

    /** @brief Heap bytes of the held state: the y copy, residual, correlations, Cholesky factor,
     *  path, diagnostics, index sets, writer statistics and reservations (vectors by capacity,
     *  Eigen by size), plus the solver's own members (overrides). Not counted: the borrowed X
     *  and D, temporaries inside a step (the peak is higher), the object itself (sizeof, fixed).
     *  The coefficient lookup map is an estimate. O(members + steps), allocates nothing. */
    virtual std::size_t get_memory_bytes() const noexcept;

    /** @brief Old name of get_memory_bytes(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use get_memory_bytes(). */
    [[deprecated("Use get_memory_bytes()")]]
    virtual std::size_t memoryBytes() const noexcept final { return get_memory_bytes(); }

protected:
    // ==========================================================================
    // Unified Internal Tools
    // ==========================================================================

    /** @brief Number of penalty rows that follow the n data rows in r_: 0 here, overridden by the
     *  solvers that run on an augmented system (TSolverENET, TSolverENETAug, TSolverIENETAug). */
    virtual Eigen::Index num_penalty_rows() const noexcept { return 0; }

    /** @brief Encode the addition of 0-based variable @p j for actions_
     *  (1-based signed, R lars convention; see get_actions()). */
    static constexpr int action_add(std::size_t j) noexcept {
        return static_cast<int>(j) + 1;
    }

    /** @brief Encode the removal of 0-based variable @p j for actions_
     *  (1-based signed, R lars convention; see get_actions()). */
    static constexpr int action_drop(std::size_t j) noexcept {
        return -(static_cast<int>(j) + 1);
    }

    /**
     * @brief Unified index management. Returns an Eigen::Ref to the correct
     * column from either X_ or D_ with zero copy overhead.
     *
     * @param j The unified column index (0 to p_original + num_dummies - 1).
     *
     * @return A reference to the j-th column of X_ if j < p_original.
     */
    inline Eigen::Ref<const Eigen::VectorXd> get_column(std::size_t j) const {
        if (j < p_original_) {
            return X_->col(static_cast<Eigen::Index>(j));
        } else {
            return D_->col(static_cast<Eigen::Index>(j - p_original_));
        }
    }

    /** @brief 1 when the model carries an intercept, fitted by this solver
     *  (intercept_) or removed by the caller's centering (precentered_),
     *  else 0. The row bound effective_n_, the degrees of freedom and Cp
     *  count it. */
    std::size_t intercept_dof() const noexcept {
        return (intercept_ || precentered_) ? 1 : 0;
    }

    /** @brief Preprocess the data as part of class constructor. */
    void preprocess();

    /**
     * @brief The standardization of preprocess() without the buffer claims: X, then D with its drops offset
     *  by p, then y. The statistics, the drops and the warnings go into this object. The solvers by row
     *  augmentation run it on their own n-row copies, which equals the in-place run to the bit.
     * @param X Predictors (n x p), changed in place.
     * @param D Dummies (n x L), changed in place; skipped without dummies.
     * @param y Response, centered in place under intercept_.
     * @param warn_preprocessed Log the warning of warn_if_already_preprocessed() (preprocess()). The solvers by
     *  row augmentation pass false, because they never write the caller's X, D or y. The drop warnings stay.
     */
    void standardize_blocks(Eigen::Ref<Eigen::MatrixXd> X, Eigen::Ref<Eigen::MatrixXd> D,
                            Eigen::Ref<Eigen::VectorXd> y, bool warn_preprocessed = true);

    /**
     * @brief Check the statistics of a standardization that a load is about to commit against the sizes of
     *  the loaded state, so that a damaged file fails before the commit and never reaches a getter.
     * @param p, L Sizes of the loaded state.
     * @param meansx, normsx Statistics of X, each empty or of length p.
     * @param meansd, normsd Statistics of D, each empty or of length L.
     * @param scaling_mode Loaded scaling mode, a value of TSolverScalingMode.
     * @param dropped Loaded drop set, every index below p + L.
     * @throws std::runtime_error naming the first field that does not fit.
     */
    void check_loaded_statistics(std::size_t p, std::size_t L, const Eigen::VectorXd& meansx,
                                 const Eigen::VectorXd& normsx, const Eigen::VectorXd& meansd,
                                 const Eigen::VectorXd& normsd, int scaling_mode,
                                 const std::vector<std::size_t>& dropped) const;

    /** @brief Write X and D back through the stored maps if this object's
     *  preprocessing is in effect, and release the claims; the shared core of
     *  restore() and of the destructor. */
    void write_back_owned_buffers() const noexcept;

    /** @brief Validate that the solver is connected to data. */
    void validate_connected() const;

    /** @brief Update the tracking of dummy variables. */
    void update_dummy_tracking();

    /** @brief Initialize inactives_ to all predictor indices not in dropped_indices_. */
    void initialize_inactives();

    /** @brief Rebuild inactives_ after drop event, exluding actives_ and dropped_indices_.
     * In no-dropping solvers this a no-op. Derived classes that perform active-set cycling
     * (e.g., T-LASSO, T-ENET) should call this after every removal.
     */
    void update_inactive_set();

    // ============================================================================
    // Beta Path Storage (sparse)
    // ============================================================================

    /**
     * @brief Reset the sparse path storage and record the all-zero step 0.
     * Call once at the end of construction (replaces the former dense
     * dense-path initialization).
     */
    void init_beta_path_storage();

    /** @brief Current coefficient of global variable @p j (0.0 if not in support). */
    double running_beta(std::size_t j) const;

    /**
     * @brief Mutable reference to the coefficient of global variable @p j,
     * inserting a zero entry if @p j is not yet in the support.
     */
    double& running_beta_ref(std::size_t j);

    /**
     * @brief Remove @p j from the running support (coefficient becomes exactly
     * zero). Used by the LASSO-style drop machinery; a re-entering variable
     * gets a fresh zero entry via running_beta_ref().
     */
    void remove_running_beta(std::size_t j);

    /** @brief Clear the running support (all coefficients exactly zero). */
    void clear_running_beta();

    /**
     * @brief Replace the running coefficients with values over the given
     * indices (full-refit solvers: OMP/OLS/GP/MP families).
     *
     * @param idx Global variable indices (typically actives_).
     * @param values Coefficients aligned with idx.
     */
    void set_running_beta(const std::vector<std::size_t>& idx,
                        const Eigen::Ref<const Eigen::VectorXd>& values);

    /**
     * @brief Snapshot the running coefficients as the next recorded path step.
     * Call exactly once per recorded step, AFTER all same-step mutations
     * (e.g. LASSO drops zero coefficients within the current step).
     */
    void record_beta_step();

    /**
     * @brief Build the consumer-facing sparse path: values are divided by
     * @p pre_divisor first (1.0 for unpenalized solvers, d2 for the EN
     * family — same order as the dense accessors) and then de-normalized by
     * the column norms when normalize_ is set.
     */
    SparseBetaPath make_scaled_sparse_path(double pre_divisor) const;

    /** @brief The scaling of make_scaled_sparse_path() on a given path: each value divided by
     *  @p pre_divisor first, then by its column scale under normalize_. */
    void scale_sparse_path(SparseBetaPath& path, double pre_divisor) const;

    /** @brief Divide dense coefficients (p + num_dummies) by their column scales under normalize_, as
     *  get_beta() does; a no-op without scales. */
    void scale_coefficients(Eigen::VectorXd& coef) const;

    // ============================================================================
    // Correlation Utilities
    // ============================================================================

    /**
    * @brief Initialize correlations_ as X^T y over all inactive columns.
    * Called once in the constructor after preprocessing.
    */
    void initialize_correlations();

    /**
    * @brief Find all inactive columns tied at maximum absolute correlation.
    *
    * Returns the maximum value and all indices within eps_ of that maximum.
    * Virtual to allow OMP-family descendants (TGP, TACGP) to override
    * tie-selection behaviour.
    *
    * @return {Cmax, tied_indices}
    */
    virtual std::pair<double, std::vector<std::size_t>>
        find_tied_max_correlations() const;

    /** @brief Old name of find_tied_max_correlations(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use find_tied_max_correlations(). */
    [[deprecated("Use find_tied_max_correlations()")]]
    virtual std::pair<double, std::vector<std::size_t>> findTiedMaxCorrelations() const final {
        return find_tied_max_correlations();
    }

    /**
     * @brief Find all NON-DROPPED columns tied at maximum absolute correlation
     * (active columns included). Selection scan shared by solvers that allow
     * atom re-selection (MP/GP families).
     *
     * @return {Cmax, tied_indices}
     */
    std::pair<double, std::vector<std::size_t>>
        find_tied_max_correlations_all_non_dropped() const;

    /**
     * @brief Refresh correlations_ as X^T r over all inactive columns.
     * Shared full-recompute used by the OMP, stepwise, and AFS families.
     */
    void refresh_inactive_correlations();

    /**
     * @brief Refresh correlations_ as X^T r over ALL non-dropped columns
     * (active ones included) and zero the dropped entries. Shared by solvers
     * that allow atom re-selection (MP/GP families).
     */
    void refresh_all_correlations();

    // ============================================================================
    // Cholesky update/downdate
    // ============================================================================

    /**
     * @brief Cholesky rank-1 update adding xnew to the active set factor R.
     *
     * @details
     * Default implementation covers the standard unpenalized case.
     * Override in penalized variants (e.g., TENET, TIENET) to incorporate
     * the L2 penalty term into the pivot computation.
     *
     * @param xnew  New column to incorporate (from get_column(j)).
     * @param eps   Numerical tolerance for collinearity detection.
     *
     * @return      Updated (k+1 x k+1) upper-triangular Cholesky factor.
     */
    virtual Eigen::MatrixXd update_R(const Eigen::Ref<const Eigen::VectorXd>& xnew, double eps);

    /** @brief Old name of update_R(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use update_R(). */
    [[deprecated("Use update_R()")]]
    virtual Eigen::MatrixXd updateR(const Eigen::Ref<const Eigen::VectorXd>& xnew, double eps) final {
        return update_R(xnew, eps);
    }

    /**
     * @brief Cholesky rank-1 downdate removing the k-th variable from R.
     *
     * @details
     * Restores upper-triangular form after column removal via Givens rotations.
     * No penalty-specific modifications are required in the downdate — the L2
     * penalty effects are already encoded in R from the update phase.
     * Not used by the OMP family.
     *
     * @param R    Current upper-triangular Cholesky factor.
     * @param k    Index (within active set) of the variable to remove.
     * @param eps  Numerical tolerance to prevent zeros on the diagonal.
     *
     * @return     Updated (k-1 x k-1) upper-triangular Cholesky factor,
     *             or an empty matrix if the last variable is removed.
     */
    static Eigen::MatrixXd downdate_R(const Eigen::Ref<const Eigen::MatrixXd>& R,
                                     std::size_t k,
                                     double eps);

    // ==========================================================================
    // Triangular Solvers (stateless)
    // ==========================================================================

    /**
     * @brief Solve R x = b for x (upper-triangular, R n x n).
     *
     * @param R Upper-triangular matrix (Cholesky factor).
     * @param b Right-hand side vector.
     *
     * @return Solution vector x.
     *
     * @note Uses Eigen's triangular solve; throws if singular/ill-conditioned.
     */
    static Eigen::VectorXd backsolve(const Eigen::Ref<const Eigen::MatrixXd>& R,
                                     const Eigen::Ref<const Eigen::VectorXd>& b);

    /**
     * @brief Solve R^T x = b for x (upper-triangular, R n x n).
     *
     * @param R Upper-triangular matrix (Cholesky factor).
     * @param b Right-hand side vector.
     *
     * @return Solution vector x.
     *
     * @note Uses Eigen's triangular solve; throws if singular/ill-conditioned.
     */
    static Eigen::VectorXd backsolve_T(const Eigen::Ref<const Eigen::MatrixXd>& R,
                                      const Eigen::Ref<const Eigen::VectorXd>& b);


    // ==========================================================================
    // Tie Handling
    // ==========================================================================

    /** @brief Random engine for tie-breaking dummy selection at T_stop boundary. */
    std::mt19937 rng_{std::random_device{}()};

    /**
     * @brief Prune tied dummy candidates to respect T_stop budget.
     *
     * @details If new_vars contains more dummy entries than the remaining budget
     * (T_stop - count_active_dummies_), a random subset of size `budget` is retained.
     * Real predictor ties are never pruned.
     * No-op if early_stop is false, T_stop is 0, or new_vars has <= 1 entry.
     *
     * @param new_vars
     * @param T_stop
     * @param early_stop
     */
    void prune_tied_dummies(std::vector<std::size_t>& new_vars,
                          std::size_t T_stop,
                          bool early_stop);

    /** @brief Exchangeable-tie band width in pairwise-noise sd units
     *  (0 = off; see set_exchangeable_tie()). Not serialized: the dispatcher
     *  re-applies it from TSolverParams on every lifecycle path. */
    double exch_tie_alpha_{0.0};

    /** @brief Minimum |correlation| for exchangeable-tie candidates. */
    double exch_tie_floor_{0.5};

    // ==========================================================================
    // Thread budget
    // ==========================================================================

    /** @brief Work of a pass (entries of the design it touches) below which
     *  its region stays serial: the fork-join cost exceeds the gain there.
     *  The library-wide threshold of utils_openmp.hpp. */
    static constexpr double kParallelWorkThreshold =
        trex::utils::openmp::kParallelWorkThreshold;

    /** @brief Resolved thread budget of the solver's own regions (>= 1).
     *  Not serialized: a loaded solver starts at 1. */
    int n_threads_{1};

    /** @brief The owner in the text of a check that a constructor runs
     *  before the tag of the solver is known. */
    static constexpr const char* kSharedCheckOwner = "T-solver";

    /** @brief The first field of an archive since 1.1.0, before the class of the solver. A file of an earlier
     *  version starts with its step, which never takes this value. */
    static constexpr std::uint64_t kArchiveMarker = 0x5452455854534F4CULL;

    /** @brief The class of the solver in its archive, the same for every option and state of the object:
     *  load() refuses a file of another class. Every concrete solver names its own class. */
    virtual const char* archive_class() const noexcept = 0;

    /** @brief Budget from an option value: a value below 1 throws (through
     *  concat_msg, so the bindings see the message).
     *  @param n_threads The value of the option or of the setter.
     *  @param owner The head of the text: kSharedCheckOwner in a constructor,
     *  message_tag() in a setter. */
    int resolve_thread_budget(int n_threads, const std::string& owner) const;

    /** @brief The tolerance, if it is positive and finite.
     *  @param tol The value of the option or of the setter.
     *  @param owner The head of the text, as in resolve_thread_budget().
     *  @throws std::invalid_argument for another value. */
    double valid_tolerance(double tol, const std::string& owner) const;

    /** @brief Threads for a region of the given work: 1 below the threshold,
     *  inside a caller's parallel region or with a budget of 1, else the
     *  budget. Every kept region uses `num_threads(nt) if (nt > 1)`. */
    int threads_for(double work) const noexcept;

    /**
     * @brief Replace the step's additions with one random member of the
     *        exchangeable tie set (called by the greedy solvers; see
     *        set_exchangeable_tie()).
     *
     * @details No-op when exch_tie_alpha_ <= 0, when new_vars is empty, when
     * the top candidate is a dummy or when it is already active (a
     * re-selection). Otherwise, if at least one inactive
     * real predictor is exchangeable with the top candidate (correlation >=
     * exch_tie_floor_ and gap within the noise band), new_vars is replaced
     * by a single uniformly drawn member of the tie set. Uses rng_, so
     * user-seeded runs remain reproducible via set_tie_seed().
     *
     * Call AFTER prune_tied_dummies() and BEFORE the active-set update.
     *
     * @param new_vars Step additions proposed by find_tied_max_correlations().
     */
    void apply_exchangeable_tie_break(std::vector<std::size_t>& new_vars);

    // ==========================================================================
    // Logging utilities
    // ==========================================================================

    /**
    * @brief Log a message.
    *
    * @param msg The message to log.
    */
    void log_msg(const std::string& msg) const;

    /**
    * @brief Log a warning message.
    *
    * @details Warnings are printed to the warning stream unconditionally
    * (NOT gated by verbose_; muteable process-wide via
    * trex::utils::logging::set_warnings_enabled) and recorded in warnings_
    * for programmatic retrieval via get_warnings().
    *
    * @param msg The warning message to log.
    */
    void log_warning(const std::string& msg) const;

    /** @brief The message a second writer receives for a claimed X or D. */
    std::string writer_claim_message(const char* which) const;

    /** @brief Throw std::invalid_argument for the first entry of X or D that is not finite: a writer
     *  standardizes in place, and such an entry turns its whole column into NaN.
     *  @param which "X" or "D", the name in the text.
     *  @param M The matrix of the caller. */
    void refuse_non_finite(const char* which, const Eigen::Ref<const Eigen::MatrixXd>& M) const;

    /** @brief After preprocess_mat_statistics(): warn when the statistics say
     *  the columns were already centered and unit-norm, i.e. the buffer was
     *  transformed before (pre-scaled: run as constructed; an unrestored
     *  solver: restore() it). No extra pass over the data. */
    void warn_if_already_preprocessed(const char* which,
                                   const Eigen::VectorXd& means,
                                   const Eigen::VectorXd& norms) const;

    /** @brief Recorded warnings (mutable: recording happens in const contexts). */
    mutable std::vector<std::string> warnings_{};

    /** @brief The tag that a wrapper handed over, empty for a solver that speaks for itself.
     *  It is no part of a saved state, so a wrapper hands it over again after a load. */
    std::string message_tag_{};

    /** @brief The tag in front of the errors and the warnings of this solver: its own type, or
     *  the tag of the solver that runs this one as its inner solver. */
    std::string message_tag() const { return message_tag_.empty() ? solver_type_to_string() : message_tag_; }

    /** @brief Let an inner solver speak under the tag of the solver that runs it. */
    static void hand_over_message_tag(TSolverBase& inner, std::string tag) { inner.message_tag_ = std::move(tag); }

    /**
    *@brief Log an informational message.
    *
    * @param msg The informational message to log.
    */
    void log_info(const std::string& msg) const;

    /**
     * @brief Concatenate multiple arguments into a single string message.
     *
     * @tparam Args The types of the arguments to concatenate.
     *
     * @param args The arguments to concatenate.
     * @return A string containing the concatenated arguments.
     */
    template<typename... Args>
    std::string concat_msg(Args&&... args) const {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        (oss << ... << args);
        return oss.str();
    }

    // ==========================================================================
    // Base Serialization
    // ==========================================================================

    friend class cereal::access;

    /**
     * @brief Shared implementation for the per-solver save() methods.
     *
     * @tparam Derived Concrete solver type. Cereal resolves the serialize
     * template on the STATIC type at the archive call site, so the derived
     * object must be passed explicitly (no virtual dispatch).
     */
    template <typename Derived>
    void save_impl(const Derived& self, const std::string& filename) const {
        std::ofstream ofs(filename, std::ios::binary);
        if (!ofs.is_open()) {
            throw std::runtime_error(
                concat_msg(message_tag(), ": save(): cannot open '", filename, "' for writing."));
        }
        cereal::PortableBinaryOutputArchive oarchive(ofs);
        oarchive(self);
        log_info(concat_msg("[", solver_type_to_string(), "] saved to '", filename, "'"));
    }

    /**
     * @brief Shared implementation for the per-solver static load() methods:
     * default-construct, deserialize, and reconnect to the given maps.
     */
    template <typename Derived>
    static Derived load_impl(const std::string& filename,
                            Eigen::Map<Eigen::MatrixXd>& X,
                            Eigen::Map<Eigen::MatrixXd>& D) {
        Derived solver;
        std::ifstream is(filename, std::ios::binary);
        if (!is.is_open()) {
            throw std::runtime_error(
                solver.concat_msg(solver.message_tag(),
                                 ": load(): cannot open '", filename, "' for reading."));
        }
        trex::utils::serialization::load_checked(
            is, solver.concat_msg(solver.message_tag(), ": load() of '", filename, "'"),
            [&solver](auto& archive) { archive(solver); });
        solver.reconnect(X, D);
        return solver;
    }

    /**
     * @brief The tie-break engine of an archive, read from its text form.
     *
     * @details The text is the standard library's own form of std::mt19937: libc++ and the Microsoft library
     *  write the 624 words of the state, libstdc++ adds the position as a 625th number. A text that does not read
     *  cleanly and completely, up to trailing blanks, comes from a library of the other form or is damaged, and
     *  its engine would continue in a wrong state. A read that throws (the Microsoft library) counts as unread.
     * @param text The text of the engine in the archive.
     * @return The engine of the text.
     * @throws std::runtime_error if the text does not read cleanly and completely with this standard library.
     */
    std::mt19937 read_rng_state(const std::string& text) const {
        std::istringstream in(text);
        in.imbue(std::locale::classic());
        std::mt19937 rng;
        bool read = false;
        try {
            in >> rng;
            read = !in.fail();
            if (read) { in >> std::ws; }
        } catch (const std::exception&) {
            read = false;
        }
        if (!read || !in.eof()) {
            throw std::runtime_error(concat_msg(
                message_tag(), ": load(): the state of the tie-break engine in the file does not read "
                "with this C++ standard library, so another standard library wrote the file or the file is damaged. "
                "libstdc++ (GCC: Linux, and R on Windows) writes the 624 words of the state and its position, while "
                "libc++ (Clang: macOS) and the Microsoft library (MSVC: Python on Windows) write the 624 words alone, "
                "and a file of the other form does not load."));
        }
        return rng;
    }

    /**
     * @brief Serialize all necessary data members to reconstruct the solver's state.
     *
     * @tparam Archive Cereal archive type.
     *
     * @param archive Output/input archive object.
     *
     * @throws std::runtime_error on load if the file holds a solver of another class (archive_class()), or if
     *  the text of the tie-break engine does not read with this C++ standard library (read_rng_state()), the
     *  text of a library of the other form (class note) or a damaged one.
     *
     * @note X_ and D_ are not serialized and must be reconnected after deserialization.
     * @note A load through cereal into a built solver is not atomic: a throw can leave fields of the file in it.
     *  The static load() of the solvers builds a fresh object and is the route that changes nothing on a throw.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        // Enums pass through a local int (reinterpret_cast aliasing is UB);
        // the assignments after archive() apply loaded values and are no-op
        // round-trips on save.
        int scaling_mode = static_cast<int>(scaling_mode_);

        // std::mt19937 streams its full state as text; round-trip through a
        // string so tie-breaking stays reproducible across save/resume.
        std::ostringstream rng_out;
        rng_out.imbue(std::locale::classic());
        rng_out << rng_;
        std::string rng_state = rng_out.str();

        // The head of the archive: a marker and the class of the solver, so that a file of another class is
        // refused. A file of 1.0.3 and 2.0.3 starts with the step instead, a value no step reaches.
        if constexpr (Archive::is_loading::value) {
            std::uint64_t head = 0;
            archive(cereal::make_nvp("archive_marker", head));
            if (head == kArchiveMarker) {
                std::string stored_class;
                archive(cereal::make_nvp("archive_class", stored_class));
                if (stored_class != archive_class()) {
                    throw std::runtime_error(concat_msg(message_tag(), ": load(): the file holds a '", stored_class,
                                                        "' and not a '", archive_class(), "'."));
                }
                archive(CEREAL_NVP(currentStep_));
            } else {
                currentStep_ = static_cast<std::size_t>(head);
            }
        } else {
            std::uint64_t head = kArchiveMarker;
            std::string own_class = archive_class();
            archive(cereal::make_nvp("archive_marker", head), cereal::make_nvp("archive_class", own_class),
                    CEREAL_NVP(currentStep_));
        }

        archive(
            // Step tracking
            CEREAL_NVP(maxSteps_),

            // Solution path (sparse; beta_pos_ is rebuilt below)
            CEREAL_NVP(betaPathSparse_),
            CEREAL_NVP(beta_idx_), CEREAL_NVP(beta_val_),
            CEREAL_NVP(actions_),
            CEREAL_NVP(RSS_), CEREAL_NVP(R2_), CEREAL_NVP(DoF_),

            // Active set
            CEREAL_NVP(actives_), CEREAL_NVP(inactives_),
            CEREAL_NVP(dropped_indices_), CEREAL_NVP(max_actives_),
            CEREAL_NVP(num_additions_), CEREAL_NVP(any_dropped_),

            // Cholesky Factor
            CEREAL_NVP(R_), CEREAL_NVP(last_updateR_rank_),

            // Residuals and correlations
            CEREAL_NVP(y_), CEREAL_NVP(r_), CEREAL_NVP(correlations_),

            // Preprocessing
            CEREAL_NVP(normalize_), CEREAL_NVP(intercept_), CEREAL_NVP(precentered_),
            CEREAL_NVP(verbose_), cereal::make_nvp("scaling_mode", scaling_mode),
            CEREAL_NVP(meansx_), CEREAL_NVP(normsx_),
            CEREAL_NVP(meansd_), CEREAL_NVP(normsd_),
            CEREAL_NVP(mu_y_), CEREAL_NVP(effective_n_),

            // Numerics, tie-breaking, and diagnostics
            CEREAL_NVP(eps_), cereal::make_nvp("rng_state", rng_state),
            CEREAL_NVP(warnings_),

            // T-Solver specific
            CEREAL_NVP(num_dummies_), CEREAL_NVP(count_active_dummies_),
            CEREAL_NVP(p_original_), CEREAL_NVP(dummy_start_idx_),
            CEREAL_NVP(dummies_at_step_)
        );

        scaling_mode_ = static_cast<TSolverScalingMode>(scaling_mode);
        if constexpr (Archive::is_loading::value) { rng_ = read_rng_state(rng_state); }

        // Rebuild the support lookup from the (de)serialized beta_idx_
        // (no-op round-trip on save).
        beta_pos_.clear();
        beta_pos_.reserve(beta_idx_.size());
        for (std::size_t s = 0; s < beta_idx_.size(); ++s) {
            beta_pos_[beta_idx_[s]] = s;
        }
    }
};

/** @brief Old name of TSolverBase.
 *  @deprecated Use TSolverBase. */
using TSolver_Base [[deprecated("Use TSolverBase")]] = TSolverBase;

// ============================================================================
} // namespace trex::tsolvers::ad

#endif /* TSOLVERS_TSOLVER_BASE_HPP */
