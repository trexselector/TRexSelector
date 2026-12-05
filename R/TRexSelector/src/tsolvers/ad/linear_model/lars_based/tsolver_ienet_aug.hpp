// ============================================================================
// tsolver_ienet_aug.hpp
// ============================================================================
#ifndef TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_IENET_AUG_HPP
#define TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_IENET_AUG_HPP
// ============================================================================
/**
 * @file tsolver_ienet_aug.hpp
 *
 * @brief Terminating Informed Elastic Net via row augmentation
 *        (TSolverIENETAug): thin wrapper around TSolverLASSO / TSolverLARS
 *        on a group-informed row-augmented system.
 *
 * @details
 *  Implements the Informed Elastic Net (IEN) of Machkour, Muma, Palomar,
 *  "The Informed Elastic Net for Fast Grouped Variable Selection and FDR
 *  Control in Genomics Research", CAMSAP 2023, as a terminating forward
 *  selector for the T-Rex framework.
 *
 *  The IEN Lagrangian
 *
 *      L(beta) = ||y - X beta||^2 + lambda1 ||beta||_1
 *                + lambda2 * sum_m (1_m^T beta)^2 / p_m
 *
 *  is cast as a Lasso-type problem (Theorem 1 of the paper) on the
 *  row-augmented system
 *
 *      X_aug = [ X ]   (n rows: data)
 *              [ B ]   (M rows: group-ridge block),
 *      B(m, j) = sqrt(lambda2) / sqrt(p_m)  if variable j is in group m,
 *                0                          otherwise,
 *      y_aug = [ y ; 0_M ],
 *
 *  where M is the number of disjoint variable groups and p_m the size of
 *  group m. Unlike the Zou-Hastie elastic-net augmentation (TSolverENETAug),
 *  the IEN appends only M << p rows and carries NO global 1/sqrt(1+lambda2)
 *  factor.
 *
 *  Dummy handling (T-Rex convention): the dummy matrix D consists of
 *  w = L / p layers of p columns each, where dummy column j of every layer
 *  belongs to the same group as original variable j (the T-Rex+GVS dummy
 *  generator draws cluster-aware MVN dummies with exactly this layout). The
 *  augmented dummy block therefore tiles B once per layer:
 *
 *      D_aug = [ D               ]   (n rows)
 *              [ B  B  ...  B    ]   (M rows, w copies).
 *
 *  Preprocessing (family convention): the DATA blocks X and D are
 *  standardized BEFORE augmentation (column centering and unit-L2 / unit-SD
 *  scaling per the caller's intercept/normalize flags and TSolverScalingMode; y is
 *  centered), the group-ridge rows are appended afterwards, and the
 *  augmented columns are NOT re-normalized. The inner solver then runs with
 *  `normalize = false, intercept = false`. This makes the wrapper exactly
 *  equivalent to the native pathwise TSolverIENET. The augmented copies are
 *  owned, so get_memory_bytes() grows with 8 (n + M)(p + L + 1) bytes (M = 0 at
 *  lambda2 = 0).
 *
 *  NOTE: the 1.x versions (lm_dummy.R, GVS_type == "IEN") instead
 *  rescales the AUGMENTED system (`X_Dummy <- scale(X_Dummy)`; centered
 *  response over n + M entries). That convention divides data and penalty
 *  rows by sqrt(||x_j||^2 + lambda2/p_m) — a per-column reweighting of
 *  lambda1 that deviates from the IEN Lagrangian for heterogeneous group
 *  sizes, and from raw-scale inputs shrinks the effective lambda2 by the
 *  data-column norms. It also centers the B rows (structural zeros become
 *  -mean, weakly coupling all groups). This wrapper deliberately uses the
 *  exact pre-augmentation convention instead.
 *
 *  Degenerate case lambda2 == 0: the group penalty vanishes and the solver
 *  collapses to a plain TLASSO / TLARS on the ORIGINAL (X, D, y), forwarding
 *  the caller's `normalize` / `intercept` flags (mirror of TSolverENETAug).
 *
 *  @note This wrapper is distinct from the reserved path-wise TIENET solver
 *        (tsolver_ienet.hpp), which would absorb the group penalty into the
 *        Gram matrix like TSolverENET does for the EN.
 */
// ============================================================================

// std includes
#include <memory>
#include <string>

// Eigen includes
#include <Eigen/Dense>

// tsolvers includes
#include <tsolvers/ad/tsolver_base.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>

// ============================================================================

namespace trex::tsolvers::ad::linear_model::lars_based {

// ============================================================================

/**
 * @brief Terminating informed elastic net (T-IENET-Aug) solver by row augmentation.
 *
 * The group-ridge penalty is written into the data as one augmented row per group, scaled by the
 * square root of `lambda2`, and an inner T-LASSO path solves the augmented system, or a pure T-LARS
 * path when `tenet_aug_use_lars` is set. The T-Rex+GVS selector runs it for the type IEN with the
 * solver type TIENET_AUG.
 *
 *  References:
 *  -----------
 *   J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped variable selection
 *     and FDR control in genomics research," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt.
 *     Process. (CAMSAP), 2023, pp. 466–470, doi: 10.1109/CAMSAP58249.2023.10403489.
 *   H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser.
 *     B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
 *   B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
 *     no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TSolverIENETAug : public TSolverBase {

    // ========================================================================
    // Owned augmented data
    // ========================================================================

    /** @brief Group-ridge regularisation parameter (>= 0). */
    double lambda2_{0.0};

    /** @brief 0-based group id per original variable (length p). */
    Eigen::VectorXi groups_;

    /** @brief Number of disjoint groups. */
    std::size_t M_{0};

    /** @brief Augmented, normalised X ((n+M) x p) */
    Eigen::MatrixXd X_aug_owned_;

    /** @brief Augmented, normalised D ((n+M) x L) */
    Eigen::MatrixXd D_aug_owned_;

    /** @brief Augmented, centred y (n+M) */
    Eigen::VectorXd y_aug_owned_;

    // Maps pointing into the above buffers (heap-allocated so that
    // their addresses are stable after the constructor runs)
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> X_aug_map_;
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> D_aug_map_;
    std::unique_ptr<Eigen::Map<Eigen::VectorXd>> y_aug_map_;

    // ========================================================================
    // Inner forward-selection solver
    // ========================================================================
    /** @brief Inner solver run on the augmented system. Held by base pointer so
     *  it can be either a TSolverLASSO (LARS-LASSO; can drop variables — the
     *  default) or a plain TSolverLARS (pure LARS; never drops — matches R's
     *  trex(type="lar")). */
    std::unique_ptr<TSolverLARS> inner_;

    /** @brief If true, the inner solver is a pure-LARS TSolverLARS instead of
     *  the default TSolverLASSO. Diagnostic / R-parity option. */
    bool use_lars_inner_{false};

    // ========================================================================
    // Static helpers
    // ========================================================================

    /**
     * @brief Build the (M x p) group-ridge block B.
     *
     * B(m, j) = sqrt(lambda2) / sqrt(p_m) for groups[j] == m, else 0.
     *
     * @param groups  0-based contiguous group ids, length p.
     * @param M       Number of groups.
     * @param lambda2 Group-ridge parameter.
     * @return B, shape (M x p).
     */
    static Eigen::MatrixXd build_group_block(
        const Eigen::VectorXi& groups,
        std::size_t M,
        double lambda2);

    /**
     * @brief Center and/or rescale each column of `A` in place.
     *
     * Divide the centered column by its L2-norm (TSolverScalingMode::L2) or by its
     * sample SD (TSolverScalingMode::ZSCORE). A degenerate column (scale below eps)
     * keeps scale 1.0, consistent with the shared data-normalizer policy.
     * Applied to the DATA blocks before augmentation (never to the appended
     * group-ridge rows).
     *
     * @param A            Matrix to normalize in place.
     * @param eps          Numerical zero for the degenerate-column guard.
     * @param scaling_mode Column-scaling convention.
     * @param center       Center the columns (intercept convention).
     * @param scale        Rescale the columns (normalize convention).
     */
    static void center_and_scale_columns(Eigen::MatrixXd& A, double eps,
                                      TSolverScalingMode scaling_mode,
                                      bool center = true, bool scale = true);

    /** @brief Construct Eigen::Maps from the three owned buffers. */
    void build_maps();

    /**
     * @brief Copy the inner solver's diagnostic state into the inherited
     * TSolverBase members so all base getters (get_rss, get_actives,
     * get_num_steps, ...) report the inner solver's progress.
     *
     * Called after construction, after every execute_step(), and after
     * deserialization.
     */
    void sync_diagnostics_from_inner();

    /**
     * @brief Create the inner solver, forwarding preprocessing flags.
     * @param normalize Passed to the inner solver (L2-normalise columns).
     * @param intercept Passed to the inner solver (centre columns and y).
     * @param precentered Passed to the inner solver (caller-centered data;
     *        false on the augmented system).
     * @param verbose Passed to the inner solver.
     * @param scaling_mode Passed to the inner solver (L2 or z-score scaling).
     * @param tie_seed Seed of the inner tie-break engine (TSolverOptions::tie_seed).
     * @param n_threads Thread budget of the inner solver (TSolverOptions::n_threads).
     */
    void build_inner_solver(bool normalize, bool intercept, bool precentered,
                          bool verbose, TSolverScalingMode scaling_mode, long long tie_seed,
                          int n_threads);

public:
    // ========================================================================
    // Constructors / destructor
    // ========================================================================

    /**
     * @brief Construct a TSolverIENETAug.
     *
     * Standardizes the DATA blocks per the caller's intercept/normalize
     * flags (pre-augmentation family convention), appends the group-ridge
     * rows un-normalized, then creates the inner solver with
     * `normalize = false, intercept = false`.
     *
     * @param X          Predictor matrix (n x p).
     * @param D          Dummy matrix (n x L) with L a multiple of p; dummy
     *                   column j of each layer shares original variable j's
     *                   group.
     * @param y          Response vector (n).
     * @param groups     0-based contiguous group ids in [0, M-1], length p.
     * @param options    Every other input (TSolverOptions); this solver reads
     *                   lambda2, the group-ridge (L2) regularisation parameter
     *                   (>= 0), and the preprocessing flags: normalize
     *                   rescales the DATA-block columns (unit L2 / unit SD per
     *                   scaling_mode) before augmentation and intercept
     *                   centers the DATA-block columns and y before
     *                   augmentation (for lambda2 == 0 both are forwarded to
     *                   the inner solver instead; default true), verbose is
     *                   forwarded to the inner solver (default false),
     *                   scaling_mode is the column-scaling convention of the
     *                   post-augmentation preprocessing (and the lambda2 == 0
     *                   inner solver; default L2), and tenet_aug_use_lars
     *                   makes the inner forward-selection solver a pure-LARS
     *                   TSolverLARS (never drops variables) instead of the
     *                   default TSolverLASSO.
     *
     * @throws std::invalid_argument on lambda2 < 0, malformed groups, or
     *         D.cols() not a multiple of X.cols() (lambda2 > 0 only).
     */
    TSolverIENETAug(Eigen::Map<Eigen::MatrixXd>& X,
                     Eigen::Map<Eigen::MatrixXd>& D,
                     Eigen::Map<Eigen::VectorXd>& y,
                     const Eigen::VectorXi& groups,
                     const TSolverOptions& options = TSolverOptions{});

    /**
     * @brief Default constructor for Cereal deserialization.
     *
     * @note After deserialization the Maps and inner solver are rebuilt
     * automatically by the serialize() template (via build_maps()).
     */
    TSolverIENETAug() = default;

    /** @brief Deleted copy constructor. */
    TSolverIENETAug(const TSolverIENETAug&) = delete;

    /** @brief Deleted copy assignment operator. */
    TSolverIENETAug& operator=(const TSolverIENETAug&) = delete;

    /** @brief Defaulted move constructor. */
    TSolverIENETAug(TSolverIENETAug&&) = default;

    /** @brief Deleted move assignment operator. */
    TSolverIENETAug& operator=(TSolverIENETAug&&) = delete;

    /** @brief Defaulted destructor. */
    ~TSolverIENETAug() override = default;

    // ========================================================================
    // Core solver interface (TSolverBase pure virtuals)
    // ========================================================================

    /**
     * @brief Execute the inner solution path on the augmented system.
     *
     * Delegates to the inner solver; warm-starting is supported (calling
     * again with a larger T_stop continues the path).
     *
     * @param T_stop    Maximum number of dummy entries allowed in the active set.
     * @param early_stop If true, stop as soon as T_stop dummies have entered.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief Return the solver type as a string. */
    std::string solver_type_to_string() const override { return "TIENETAug"; }

    // ========================================================================
    // Solution extraction overrides
    // ========================================================================

    /**
     * @brief Return the sparse coefficient path (inner path, unscaled).
     *
     * Coefficients live on the scale of the internally normalized augmented
     * columns (no global rescaling factor exists for the IEN, unlike the
     * Zou-Hastie d2 of TENETAug). The T-Rex framework consumes only the
     * active/inactive pattern, which is scale-invariant.
     */
    SparseBetaPath get_beta_path() const override;

    /**
     * @brief Return coefficients at a given step (normalized augmented scale).
     * @param step Step index (-1 = last step).
     * @return Vector (p + L).
     */
    Eigen::VectorXd get_beta(int step = -1) const override;

    /**
     * @brief Return the intercept at a given step (forwards to the inner solver).
     * @param step Step index (-1 = last step).
     */
    double get_intercept(int step = -1) const override;

    /** @brief Set the tolerance on the wrapper and on the inner solver. */
    void set_tolerance(double tol) override { eps_ = tol; inner_->set_tolerance(tol); }

    /** @brief Set the thread budget on the wrapper and on the inner solver
     *  (the inner solver owns every region). */
    void set_num_threads(int n_threads) override {
        TSolverBase::set_num_threads(n_threads);
        inner_->set_num_threads(n_threads);
    }

    /** @brief Set the tie-breaking seed on the inner solver (the wrapper's own
     *  random engine is unused). */
    void set_tie_seed(uint32_t seed) override { inner_->set_tie_seed(seed); }

    /** @brief The owned augmented X, D and y, the group vector, the wrapper's
     *  diagnostic mirror, the inner solver object and view objects (heap
     *  allocations of the wrapper) and inner_->get_memory_bytes(); the inner X and
     *  D view the owned copies, so nothing is counted twice. */
    std::size_t get_memory_bytes() const noexcept override;

    // ========================================================================
    // IEN-specific getters
    // ========================================================================

    /** @brief Group-ridge parameter used. */
    double get_lambda2() const noexcept { return lambda2_; }

    /** @brief 0-based group id per original variable (length p). */
    const Eigen::VectorXi& get_groups() const noexcept { return groups_; }

    /** @brief Number of disjoint groups M. */
    std::size_t get_num_groups() const noexcept { return M_; }

    // ========================================================================
    // Cereal serialization
    // ========================================================================

    friend class cereal::access;

    /**
     * @brief Serialize owned buffers, wrapper metadata, and inner solver state.
     *
     * @note X_ and D_ (non-owned TSolverBase pointers) are NOT serialized.
     * On load, the Maps are rebuilt from the owned buffers, the inner solver
     * is reconnected to them, and the wrapper's diagnostic mirror is refreshed.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(CEREAL_NVP(lambda2_),
                CEREAL_NVP(groups_),
                CEREAL_NVP(M_),
                CEREAL_NVP(eps_),
                CEREAL_NVP(use_lars_inner_),
                CEREAL_NVP(p_original_), CEREAL_NVP(num_dummies_),
                CEREAL_NVP(dummy_start_idx_), CEREAL_NVP(effective_n_),
                CEREAL_NVP(normalize_), CEREAL_NVP(intercept_), CEREAL_NVP(precentered_),
                CEREAL_NVP(verbose_),
                CEREAL_NVP(X_aug_owned_),
                CEREAL_NVP(D_aug_owned_),
                CEREAL_NVP(y_aug_owned_));
        archive(CEREAL_NVP(inner_));

        // Rebuild maps and reconnect the inner solver ONLY on load (rebuilding
        // during save would destroy the Map objects the inner solver points
        // into). The rebuild must be unconditional on load: when deserializing
        // into an already-constructed solver (e.g. the R bindings' load path)
        // stale maps exist but point into buffers cereal may have reallocated,
        // and the freshly deserialized inner solver is always disconnected.
        if constexpr (Archive::is_loading::value) {
            if (X_aug_owned_.size() > 0) {
                build_maps();
                if (inner_) {
                    inner_->reconnect(*X_aug_map_, *D_aug_map_);
                    sync_diagnostics_from_inner();
                }
            }
        }
    }

    /**
     * @brief Save the current TIENETAug solver state to file (binary serialization).
     * @param filename Output file path.
     */
    void save(const std::string& filename) const;

    /**
     * @brief Load a TIENETAug solver state from file (binary serialization).
     *
     * @details The wrapper owns its (augmented) data buffers, so unlike the
     * other solvers no reconnection to the passed maps happens; X and D are
     * only validated against the serialized dimensions for API parity.
     *
     * @param filename Path to input file.
     * @param X Map to the original feature matrix (dimension check only).
     * @param D Map to the original dummy matrix (dimension check only).
     * @return Deserialized TSolverIENETAug.
     */
    static TSolverIENETAug load(const std::string& filename,
                                 Eigen::Map<Eigen::MatrixXd>& X,
                                 Eigen::Map<Eigen::MatrixXd>& D);
};

/** @brief Old name of TSolverIENETAug.
 *  @deprecated Use TSolverIENETAug. */
using TIENETAug_Solver [[deprecated("Use TSolverIENETAug")]] = TSolverIENETAug;

// ============================================================================
} // namespace trex::tsolvers::ad::linear_model::lars_based

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
// The type is registered in tsolver_ienet_aug.cpp, so its serialization code is
// compiled once. The macro below links that source into every program that
// includes this header.
#include <cereal/types/polymorphic.hpp>
CEREAL_FORCE_DYNAMIC_INIT(trex_tienet_aug_solver)

#endif /* End of TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_IENET_AUG_HPP */
