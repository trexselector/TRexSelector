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
 *  Preprocessing (family convention): own copies of the DATA blocks X and D
 *  are standardized BEFORE augmentation by the routine and in the order of
 *  TSolverIENET (column centering and unit-L2 / unit-SD scaling per the
 *  caller's intercept/normalize flags and TSolverScalingMode, degenerate
 *  columns dropped; y is centered), the group-ridge rows are appended
 *  afterwards, and the augmented columns are NOT re-normalized. The inner
 *  solver is a reader (`normalize = false, intercept = false`) that excludes
 *  the dropped columns and sets precentered when the data blocks are centered
 *  (intercept or precentered): the vector that is 1 on the data rows and 0 on
 *  the penalty rows then lies in the left null space, so the augmented system
 *  has rank at most n - 1 + M, and the inner row bound and DoF match
 *  TSolverIENET. Without both flags the bound is n + M, and at lambda2 = 0 it
 *  is n - 1 or n.
 *  Coefficients come back on the original scale (divided by the column scales
 *  under normalize) with the intercept mean(y) - means' beta under intercept.
 *  get_rss() and get_r2() count the n data rows, as TSolverIENET does: the
 *  inner RSS less the group-ridge rows, lambda2 sum_m sigma_m^2 / p_m with
 *  sigma_m the sum of the coefficients of group m, and get_cp() takes the rule
 *  of TSolverBase::get_cp() on it. get_residuals() returns the n data rows
 *  of the inner residual, as TSolverIENET does; the M group-ridge rows stay
 *  inside.
 *  Warnings: the drop warnings of the standardization as TSolverIENET logs
 *  them, but not its warning on already preprocessed X or D, because the
 *  wrapper never writes the caller's X, D or y.
 *  The wrapper is equivalent to the native pathwise TSolverIENET in exact
 *  arithmetic when precentered is set only on centered X, D and y, and
 *  numerically on data without ties or collinearity inside the tolerance.
 *  The augmented copies are owned, so get_memory_bytes() grows
 *  with 8 (n + M)(p + L + 1) bytes (M = 0 at lambda2 = 0).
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
 *  collapses to a plain TLASSO / TLARS on the standardized n-row copies, with
 *  no augmentation rows (mirror of TSolverENETAug).
 *
 *  @note The pathwise twin is TSolverIENET (tsolver_ienet.hpp), which absorbs
 *        the group penalty into the Gram matrix like TSolverENET does for the EN.
 */
// ============================================================================

// std includes
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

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
 * solver type TIENET_AUG. With T-LASSO inside, its path, coefficients, intercept, RSS, R², DoF and Cp
 * equal those of TSolverIENET in exact arithmetic under every flag, provided precentered is set only on
 * centered X, D and y; the inner T-LARS never drops a variable and stays outside this equivalence.
 * RSS and R² count the n data rows, not the group-ridge rows.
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

    /** @brief Augmented, standardized X ((n+M) x p) */
    Eigen::MatrixXd X_aug_owned_;

    /** @brief Augmented, standardized D ((n+M) x L) */
    Eigen::MatrixXd D_aug_owned_;

    /** @brief Augmented, centered y (n+M) */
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

    /** @brief Number of the inner solver's warnings already merged into warnings_. Not serialized:
     *  a load merges every warning of the loaded inner solver. */
    std::size_t inner_warnings_taken_{0};

    /** @brief Archive format of this layout, written in place of the leading lambda2 (the released
     *  layout without the statistics starts with lambda2 >= 0). TSolverENETAug writes -1, so neither
     *  wrapper parses a file of the other. */
    static constexpr double kArchiveFormat = -2.0;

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

    /** @brief Construct Eigen::Maps from the three owned buffers. */
    void build_maps();

    /**
     * @brief Copy the inner solver's diagnostic state into the inherited
     * TSolverBase members so all base getters (get_rss, get_actives,
     * get_num_steps, ...) report the inner solver's progress. The drop set
     * and the warnings merge with the wrapper's own, and RSS and R² count the
     * data rows (append_data_row_statistics()), converted only for the steps
     * that the wrapper does not hold yet.
     *
     * Called after construction and after every execute_step(). A load
     * builds the mirror before its commit (load_state()).
     */
    void sync_diagnostics_from_inner();

    /**
     * @brief Append the RSS and R² of the data rows for the inner steps that @p rss and @p r2 lack.
     *
     * @details Row m of the group-ridge block holds sqrt(lambda2 / p_m) sigma_m, with sigma_m the sum of the
     *  coefficients of group m (dummy p + t in the group of variable t mod p) and p_m its real members. So
     *  RSS_k = max(RSS*_k - lambda2 sum_m sigma_{m,k}² / p_m, 0), the RSS that TSolverIENET records, and
     *  R²_k = 1 - RSS_k / RSS_0. At lambda2 = 0 the inner values themselves. One call converts every new step,
     *  also after a call of execute_step() that advanced several steps.
     * @param inner The inner solver.
     * @param lambda2 Group-ridge parameter of the augmented system.
     * @param groups 0-based group id per original variable (length p).
     * @param M Number of groups.
     * @param rss Data-row RSS of the steps converted before; a prefix that does not fit is rebuilt.
     * @param r2 R² of the same steps.
     */
    static void append_data_row_statistics(const TSolverLARS& inner, double lambda2, const Eigen::VectorXi& groups,
                                           std::size_t M, std::vector<double>& rss, std::vector<double>& r2);

    /** @brief The TSolverBase members that mirror the inner solver, the defaults without one; RSS and R²
     *  of the data rows. */
    struct InnerMirror {
        std::vector<double> rss, r2;
        std::vector<std::size_t> dof;
        std::vector<std::vector<int>> actions;
        std::vector<std::size_t> actives, inactives, dropped;
        Eigen::VectorXd residuals;
        std::size_t steps{0};
        std::size_t active_dummies{0};
        bool connected{false};
        std::vector<std::string> warnings;
        std::size_t warnings_taken{0};
    };

    /**
     * @brief Copy the diagnostic state of an inner solver.
     * @param inner The inner solver.
     * @param lambda2 Group-ridge parameter of the augmented system.
     * @param groups 0-based group id per original variable (length p).
     * @param M Number of groups.
     * @param rss Data-row RSS of the steps converted before (empty on a load); the new steps are appended.
     * @param r2 R² of the same steps.
     * @param dropped The wrapper's drop set; the inner drops it lacks are appended.
     * @param warnings The wrapper's warnings; the inner warnings after the first @p warnings_taken are appended.
     * @param warnings_taken Number of inner warnings already merged.
     * @return The mirror, not yet taken.
     */
    static InnerMirror mirror_of(const TSolverLARS& inner, double lambda2, const Eigen::VectorXi& groups,
                                 std::size_t M, std::vector<double> rss, std::vector<double> r2,
                                 std::vector<std::size_t> dropped, std::vector<std::string> warnings,
                                 std::size_t warnings_taken);

    /** @brief Move a mirror into the TSolverBase members; moves only, so it does not throw. */
    void take_mirror(InnerMirror&& mirror) noexcept;

    /**
     * @brief Create the inner solver, a reader on the augmented system that starts with the
     * wrapper's drop set and counts the intercept of the centered data blocks (precentered).
     * @param verbose Passed to the inner solver.
     * @param scaling_mode Passed to the inner solver (inert for a reader).
     * @param tie_seed Seed of the inner tie-break engine (TSolverOptions::tie_seed).
     * @param n_threads Thread budget of the inner solver (TSolverOptions::n_threads).
     */
    void build_inner_solver(bool verbose, TSolverScalingMode scaling_mode, long long tie_seed, int n_threads);

public:
    /** @brief The class of the solver in its archive (TSolverBase::archive_class()). */
    const char* archive_class() const noexcept override { return "TSolverIENETAug"; }

    // ========================================================================
    // Constructors / destructor
    // ========================================================================

    /**
     * @brief Construct a TSolverIENETAug.
     *
     * Standardizes own copies of the DATA blocks per the caller's
     * intercept/normalize flags as TSolverIENET does in place
     * (pre-augmentation family convention), appends the group-ridge rows
     * un-normalized, then creates the inner solver as a reader
     * (`normalize = false, intercept = false`, precentered when the data
     * blocks are centered) without the dropped columns. X, D and y stay
     * unchanged.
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
     *                   scaling_mode) before augmentation, intercept
     *                   centers the DATA-block columns and y before
     *                   augmentation (both at every lambda2, default true),
     *                   precentered declares X, D and y centered by the
     *                   caller (default false), verbose is forwarded to the
     *                   inner solver (default false), scaling_mode is the
     *                   column-scaling convention of the standardization
     *                   (default L2), and tenet_aug_use_lars makes the inner
     *                   forward-selection solver a pure-LARS TSolverLARS
     *                   (never drops variables) instead of the default
     *                   TSolverLASSO, outside the equivalence with TSolverIENET.
     *
     * @throws std::invalid_argument on lambda2 < 0, malformed groups,
     *         inconsistent row counts, or D.cols() not a multiple of
     *         X.cols() (lambda2 > 0 only).
     */
    TSolverIENETAug(Eigen::Map<Eigen::MatrixXd>& X,
                     Eigen::Map<Eigen::MatrixXd>& D,
                     Eigen::Map<Eigen::VectorXd>& y,
                     const Eigen::VectorXi& groups,
                     const TSolverOptions& options = TSolverOptions{});

    /**
     * @brief Default constructor for Cereal deserialization.
     *
     * @note A load builds the views on the loaded buffers and connects the
     * loaded inner solver to them (see load_state()).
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
     * @brief Return the sparse coefficient path on the original scale of X and D.
     *
     * The inner path divided by the column scales under normalize, as
     * TSolverIENET gives it (no global rescaling factor exists for the IEN,
     * unlike the Zou-Hastie d2 of TENETAug).
     */
    SparseBetaPath get_beta_path() const override;

    /**
     * @brief Return coefficients at a given step on the original scale of X and D.
     * @param step Step index (-1 = last step).
     * @return Vector (p + L): the inner coefficients divided by the column
     *         scales under normalize.
     */
    Eigen::VectorXd get_beta(int step = -1) const override;

    /**
     * @brief Return the intercept at a given step: mean(y) - means' beta under
     * intercept, else 0 (TSolverBase::get_intercept() with the wrapper's statistics).
     * @param step Step index (-1 = last step).
     */
    double get_intercept(int step = -1) const override;

    /**
     * @brief Get regularization parameter sequence: one value per step, the knot at its start,
     * i.e. the max. correlation that the step of the inner solver uses, without a conversion.
     * @return The knots of the inner solver; empty before the first step.
     */
    const std::vector<double>& get_lambda() const noexcept;

    /** @brief Set the tolerance on the wrapper and on the inner solver. */
    void set_tolerance(double tol) override {
        eps_ = valid_tolerance(tol, message_tag());
        inner_->set_tolerance(tol);
    }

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
     *  diagnostic mirror and statistics, the inner solver object and view
     *  objects (heap allocations of the wrapper) and inner_->get_memory_bytes();
     *  the inner X and D view the owned copies, so nothing is counted twice. */
    std::size_t get_memory_bytes() const noexcept override;

protected:
    /** @brief The M group-ridge rows after the n data rows of the inner residual (none at lambda2 = 0). */
    Eigen::Index num_penalty_rows() const noexcept override {
        return lambda2_ > 0.0 ? static_cast<Eigen::Index>(M_) : 0;
    }

public:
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
     * @brief Serialize owned buffers, wrapper metadata, the statistics of the standardization and the
     * inner solver state.
     *
     * @details The archive starts with the negative format marker kArchiveFormat (-2, TSolverENETAug
     * writes -1) in place of the leading lambda2 of the released layout, followed by lambda2, the groups,
     * the metadata, the scaling mode, the column means and scales, the mean of y, the drop set and the
     * warnings, the buffers and the inner solver. A file of the released layout (leading lambda2 >= 0)
     * loads and migrates (load_state()).
     *
     * @note X_ and D_ (non-owned TSolverBase pointers) are NOT serialized. A load replaces the
     * whole state, also of a built solver, as the static load() does (load_state()).
     */
    template<class Archive>
    void serialize(Archive& archive) {
        if constexpr (Archive::is_loading::value) {
            load_state(archive);
        } else {
            double format = kArchiveFormat;
            int scaling_mode = static_cast<int>(scaling_mode_);
            archive(cereal::make_nvp("format", format),
                    CEREAL_NVP(lambda2_),
                    CEREAL_NVP(groups_),
                    CEREAL_NVP(M_),
                    CEREAL_NVP(eps_),
                    CEREAL_NVP(use_lars_inner_),
                    CEREAL_NVP(p_original_), CEREAL_NVP(num_dummies_),
                    CEREAL_NVP(dummy_start_idx_), CEREAL_NVP(effective_n_),
                    CEREAL_NVP(normalize_), CEREAL_NVP(intercept_), CEREAL_NVP(precentered_),
                    CEREAL_NVP(verbose_),
                    cereal::make_nvp("scaling_mode", scaling_mode),
                    CEREAL_NVP(meansx_), CEREAL_NVP(normsx_), CEREAL_NVP(meansd_), CEREAL_NVP(normsd_),
                    CEREAL_NVP(mu_y_), CEREAL_NVP(dropped_indices_), CEREAL_NVP(warnings_),
                    CEREAL_NVP(X_aug_owned_),
                    CEREAL_NVP(D_aug_owned_),
                    CEREAL_NVP(y_aug_owned_));
            archive(CEREAL_NVP(inner_));
        }
    }

private:
    /**
     * @brief Load branch of serialize(): every field, the inner solver and the mirror of its state
     *  go into locals first, so a throw changes nothing. The built inner solver, a reader, is released
     *  before the commit, while the buffers it views are still its own. The commit moves only, which
     *  keeps the heap addresses. An archive without data leaves the mirror at its defaults.
     *
     *  A file of the released layout migrates: at lambda2 = 0 the statistics and the centered response
     *  move from the inner writer to the wrapper, at lambda2 > 0 the inner solver counts the intercept
     *  of the centered data blocks itself, with the row bound n - 1 + M. Such a file at lambda2 > 0
     *  holds no statistics and gives the coefficients of its time, on the standardized scale, and the
     *  intercept 0.
     * @param archive Input archive at the state of this solver.
     * @throws std::runtime_error for an unknown archive format (also a file of TSolverENETAug) and for
     *  statistics, lambda2, groups or buffers that do not fit the sizes of the archive, among them a group
     *  count M other than the largest group id + 1 or an id out of use, which no constructor writes.
     */
    template<class Archive>
    void load_state(Archive& archive) {
        double head = 0.0;
        archive(cereal::make_nvp("lambda2_", head));
        const bool marked = head < 0.0;
        if (marked && head != kArchiveFormat) {
            throw std::runtime_error(concat_msg(message_tag(), ": load(): unknown archive format ",
                                                head, ": a file of another solver or of a newer version."));
        }
        double lambda2 = marked ? 0.0 : head;
        Eigen::VectorXi groups;
        std::size_t M = 0;
        double eps = 0.0;
        bool use_lars_inner = false;
        std::size_t p_original = 0;
        std::size_t num_dummies = 0;
        std::size_t dummy_start_idx = 0;
        std::size_t effective_n = 0;
        bool normalize = false;
        bool intercept = false;
        bool precentered = false;
        bool verbose = false;
        int scaling_mode = static_cast<int>(TSolverScalingMode::L2);
        Eigen::VectorXd meansx, normsx, meansd, normsd;
        double mu_y = 0.0;
        std::vector<std::size_t> dropped;
        std::vector<std::string> warnings;
        Eigen::MatrixXd X_aug;
        Eigen::MatrixXd D_aug;
        Eigen::VectorXd y_aug;
        std::unique_ptr<TSolverLARS> inner;
        if (marked) { archive(cereal::make_nvp("lambda2_", lambda2)); }
        archive(cereal::make_nvp("groups_", groups),
                cereal::make_nvp("M_", M),
                cereal::make_nvp("eps_", eps),
                cereal::make_nvp("use_lars_inner_", use_lars_inner),
                cereal::make_nvp("p_original_", p_original), cereal::make_nvp("num_dummies_", num_dummies),
                cereal::make_nvp("dummy_start_idx_", dummy_start_idx),
                cereal::make_nvp("effective_n_", effective_n),
                cereal::make_nvp("normalize_", normalize), cereal::make_nvp("intercept_", intercept),
                cereal::make_nvp("precentered_", precentered),
                cereal::make_nvp("verbose_", verbose));
        if (marked) {
            archive(cereal::make_nvp("scaling_mode", scaling_mode),
                    cereal::make_nvp("meansx_", meansx), cereal::make_nvp("normsx_", normsx),
                    cereal::make_nvp("meansd_", meansd), cereal::make_nvp("normsd_", normsd),
                    cereal::make_nvp("mu_y_", mu_y), cereal::make_nvp("dropped_indices_", dropped),
                    cereal::make_nvp("warnings_", warnings));
        }
        archive(cereal::make_nvp("X_aug_owned_", X_aug),
                cereal::make_nvp("D_aug_owned_", D_aug),
                cereal::make_nvp("y_aug_owned_", y_aug));
        try {
            archive(cereal::make_nvp("inner_", inner));
        } catch (const std::runtime_error& e) {
            // The message of the inner solver names the wrapper as well
            throw std::runtime_error(concat_msg(message_tag(), ": load(): the inner solver: ", e.what()));
        }
        // A saved state holds no tag, so the loaded inner solver gets the one of this solver again,
        // before its first check can speak
        if (inner) { hand_over_message_tag(*inner, solver_type_to_string()); }

        // Migration of the released layout, on the local inner solver; at lambda2 = 0 the
        // wrapper takes the response of the inner writer, centered as a fresh wrapper holds it
        if (!marked && inner) {
            scaling_mode = static_cast<int>(inner->scaling_mode_);
            if (lambda2 == 0.0) {
                inner->hand_over_statistics(meansx, normsx, meansd, normsd, mu_y, y_aug);
            } else if (intercept || precentered) {
                inner->count_intercept_dof();
            }
        }

        // A damaged file fails here, before the commit
        check_loaded_statistics(p_original, num_dummies, meansx, normsx, meansd, normsd, scaling_mode, dropped);
        const bool has_buffers = X_aug.size() > 0;
        // The constructor gives the ids 0, ..., M - 1, each in use, so M = max id + 1 <= p
        bool groups_fit = static_cast<std::size_t>(groups.size()) == p_original &&
                          (groups.size() == 0 ? M == 0
                                              : groups.minCoeff() >= 0 && M <= p_original &&
                                                static_cast<std::size_t>(groups.maxCoeff()) + 1 == M);
        if (groups_fit && M > 0) {
            std::vector<bool> seen(M, false);
            for (Eigen::Index j = 0; j < groups.size(); ++j) { seen[static_cast<std::size_t>(groups(j))] = true; }
            for (std::size_t m = 0; m < M; ++m) { groups_fit = groups_fit && seen[m]; }
        }
        if (!(lambda2 >= 0.0) || !groups_fit || has_buffers != static_cast<bool>(inner) ||
            (has_buffers && (static_cast<std::size_t>(X_aug.cols()) != p_original ||
                             static_cast<std::size_t>(D_aug.cols()) != num_dummies ||
                             D_aug.rows() != X_aug.rows() || y_aug.size() != X_aug.rows()))) {
            throw std::runtime_error(concat_msg(message_tag(), ": load(): lambda2, the groups or the "
                                                "augmented system do not fit the sizes of the archive, so the "
                                                "file is damaged."));
        }

        // Views on the loaded buffers; the loaded inner solver is a reader on them
        std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> X_map;
        std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> D_map;
        std::unique_ptr<Eigen::Map<Eigen::VectorXd>> y_map;
        if (has_buffers) {
            X_map = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X_aug.data(), X_aug.rows(), X_aug.cols());
            D_map = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(D_aug.data(), D_aug.rows(), D_aug.cols());
            y_map = std::make_unique<Eigen::Map<Eigen::VectorXd>>(y_aug.data(), y_aug.size());
            if (inner) { inner->reconnect(*X_map, *D_map); }
        }
        // The thread budget is not serialized: the loaded inner solver takes the wrapper's. The saved
        // warnings of the wrapper hold those of the inner solver already.
        InnerMirror mirror;
        if (has_buffers && inner) {
            inner->set_num_threads(n_threads_);
            const std::size_t taken = marked ? inner->get_warnings().size() : 0;
            mirror = mirror_of(*inner, lambda2, groups, M, {}, {}, std::move(dropped), std::move(warnings), taken);
        }

        // Commit: the built inner solver first, while the buffers it views are still its own
        inner_.reset();
        lambda2_ = lambda2;
        groups_ = std::move(groups);
        M_ = M;
        eps_ = eps;
        use_lars_inner_ = use_lars_inner;
        p_original_ = p_original;
        num_dummies_ = num_dummies;
        dummy_start_idx_ = dummy_start_idx;
        effective_n_ = effective_n;
        normalize_ = normalize;
        intercept_ = intercept;
        precentered_ = precentered;
        verbose_ = verbose;
        scaling_mode_ = static_cast<TSolverScalingMode>(scaling_mode);
        meansx_ = std::move(meansx);
        normsx_ = std::move(normsx);
        meansd_ = std::move(meansd);
        normsd_ = std::move(normsd);
        mu_y_ = mu_y;
        X_aug_owned_ = std::move(X_aug);
        D_aug_owned_ = std::move(D_aug);
        y_aug_owned_ = std::move(y_aug);
        X_aug_map_ = std::move(X_map);
        D_aug_map_ = std::move(D_map);
        y_aug_map_ = std::move(y_map);
        inner_ = std::move(inner);
        take_mirror(std::move(mirror));
    }

public:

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
     * only validated against the serialized dimensions for API parity. The
     * check covers p and L, so a file of another n loads.
     *
     * A file of a released version loads as well. At lambda2 = 0 it continues
     * as a file of this version. At lambda2 > 0 its coefficients keep the
     * values of that version, on the standardized scale, its intercept is 0,
     * and under intercept or precentered its DoF count the intercept and its
     * active set is bounded by n - 1 + M. RSS and R² are not stored in the
     * file, so every file gives those of the data rows.
     *
     * @param filename Path to input file.
     * @param X Map to the original feature matrix (dimension check only).
     * @param D Map to the original dummy matrix (dimension check only).
     * @return Deserialized TSolverIENETAug.
     * @throws std::runtime_error if the file holds the tie-break engine in the text form of another C++
     *         standard library (TSolverBase), or if it is damaged.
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
