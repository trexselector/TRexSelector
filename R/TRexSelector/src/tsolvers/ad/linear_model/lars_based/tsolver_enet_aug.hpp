// ============================================================================
// tsolver_enet_aug.hpp
// ============================================================================
#ifndef TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_ENET_AUG_HPP
#define TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_ENET_AUG_HPP
// ============================================================================
/**
 * @file tsolver_enet_aug.hpp
 *
 * @brief T-ElasticNet (Augmented) solver: thin wrapper around TSolverLASSO
 * running on a data-augmented system that encodes the EN ridge penalty.
 *
 * @details
 *  Standardizes own copies of X, D and y as TSolverENET does in place (normalize, intercept,
 *  scaling_mode), then builds the augmented system once in the constructor:
 *    d1 = sqrt(lambda2),  d2 = 1/sqrt(1+lambda2)
 *
 *    X_aug = d2 * [ X_s  ]   ((n+p+L) × p)
 *                 [ d1·Ip]
 *                 [ 0_L  ]
 *
 *    D_aug = d2 * [ D_s  ]   ((n+p+L) × L)
 *                 [ 0_p  ]
 *                 [ d1·IL]
 *
 *    y_aug = [ y_c ; 0_{p+L} ]
 *
 *  At lambda2 = 0 the ridge rows vanish, and the system is the n-row standardized copy itself:
 *  augmented rows would raise the row bound of the inner solver from n to n + p + L.
 *
 *  The inner TSolverLASSO is a reader (normalize = intercept = false) with precentered set when the
 *  data blocks are centered (intercept or precentered), so its row bound and its degrees of freedom
 *  count the intercept as TSolverENET does. Columns that the standardization drops stay out of it.
 *
 *  Coefficient recovery, as TSolverENET:
 *    get_beta_path() returns the inner path divided by d2, then by the column scales under normalize,
 *    i.e. (1 + lambda2) times the naive elastic net on the original scale of X and D; get_intercept()
 *    returns mean(y) - means' beta under intercept, else 0.
 *
 *  Path statistics, as TSolverENET: get_rss() and get_r2() count the n data rows. The inner RSS of a step
 *  less its ridge rows, lambda2 / (1 + lambda2) ||theta||² of the inner coefficients theta, is the RSS of
 *  the naive elastic net, and get_cp() takes the rule of TSolverBase::get_cp() on it. get_residuals()
 *  returns the n data rows of the inner residual, as TSolverENET does; the p + L ridge rows stay inside.
 *
 *  Warnings: the drop warnings of the standardization as TSolverENET logs them, but not its warning on
 *  already preprocessed X or D, because the wrapper never writes the caller's X, D or y.
 */
// ============================================================================

// std includes
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// Cereal includes
#include <cereal/cereal.hpp>
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/base_class.hpp>
#include <cereal/types/memory.hpp>

// Eigen includes
#include <Eigen/Dense>

// tsolvers includes
#include <tsolvers/ad/tsolver_base.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>

// ============================================================================

namespace trex::tsolvers::ad::linear_model::lars_based {

// ============================================================================

/**
 * @brief Terminating elastic net (T-ENET-Aug) solver by row augmentation.
 *
 * The ridge penalty is written into an augmented data system of n + p + L rows, which an inner T-LASSO
 * path solves, or a pure T-LARS path when `tenet_aug_use_lars` is set. The T-Rex+GVS selector of the
 * 1.x versions built the elastic net in this way. The solver owns the augmented copies, so its memory
 * grows by (n + p + L)(p + L + 1) numbers for `lambda2 > 0`.
 *
 * @details The solver standardizes its own copies of X, D and y with the routine and the order of
 * TSolverENET, appends the ridge rows and delegates the LARS steps to an inner TSolverLASSO, a reader on
 * the augmented system. The augmentation encodes the ridge penalty in the data itself, yielding the Gram
 * structure of TSolverENET and of the T-Rex+GVS selector of the 1.x versions (trex(method = "trex+GVS")).
 * Its path, coefficients, intercept, RSS, R², DoF and Cp equal those of TSolverENET in exact arithmetic under
 * every flag, provided precentered is set only on centered X, D and y, and numerically on data without ties or
 * collinearity inside the tolerance. RSS and R² count the n data rows, not the ridge rows. With
 * `tenet_aug_use_lars` the inner T-LARS takes the same route but never drops a variable, so this
 * equivalence does not hold.
 *
 * Public interface: pass X, D, y, lambda2 and call execute_step() /
 * get_beta_path().  In-memory warm-starting is supported via the inner
 * solver. The augmented copies are owned, so get_memory_bytes() grows with
 * 8 (n + p + L)(p + L + 1) bytes for lambda2 > 0 (8 n (p + L + 1) at 0).
 *
 *  References:
 *  -----------
 *   H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser.
 *     B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
 *   B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
 *     no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
 *   J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for grouped variable selection in
 *     high-dimensional linear models using the T-Knock filter," in Proc. 30th Eur. Signal Process. Conf.
 *     (EUSIPCO), 2022, pp. 892–896, doi: 10.23919/EUSIPCO55093.2022.9909883.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TSolverENETAug : public TSolverBase {

    // ========================================================================
    // Owned augmented data
    // ========================================================================
    double   lambda2_{0.0};   ///< Ridge parameter
    double   d2_{1.0};        ///< 1 / sqrt(1 + lambda2) — beta-recovery scale

    Eigen::MatrixXd X_aug_owned_;  ///< Augmented, standardized X  ((n+p+L)×p)
    Eigen::MatrixXd D_aug_owned_;  ///< Augmented, standardized D  ((n+p+L)×L)
    Eigen::VectorXd y_aug_owned_;  ///< Augmented, centered y      (n+p+L)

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
     *  default, matching the augmented-Lasso EN recipe) or a plain TSolverLARS
     *  (pure LARS; never drops — matches R's trex(type="lar")). */
    std::unique_ptr<TSolverLARS> inner_;

    /** @brief If true, the inner solver is a pure-LARS TSolverLARS instead of
     *  the default TSolverLASSO. Diagnostic / R-parity option. */
    bool use_lars_inner_{false};

    /** @brief Number of the inner solver's warnings already merged into warnings_. Not serialized:
     *  a load merges every warning of the loaded inner solver. */
    std::size_t inner_warnings_taken_{0};

    /** @brief Archive format of this layout, written in place of the leading lambda2 (the released
     *  layout without the statistics starts with lambda2 >= 0). */
    static constexpr double kArchiveFormat = -1.0;

    // ========================================================================
    // Static helpers
    // ========================================================================

    /**
     * @brief Build the augmented X matrix from the standardized copy.
     *
     * Constructs d2 · [X ; d1·Ip ; 0_L].
     *
     * @param X   Standardized predictor matrix (n × p).
     * @param p   Number of original predictors.
     * @param L   Number of dummy predictors.
     * @param d1  sqrt(lambda2).
     * @param d2  1 / sqrt(1 + lambda2).
     * @return Augmented X, shape (n+p+L) × p.
     */
    static Eigen::MatrixXd build_X_aug(
        const Eigen::Ref<const Eigen::MatrixXd>& X,
        std::size_t p,
        std::size_t L,
        double d1,
        double d2);

    /**
     * @brief Build the augmented D matrix from the standardized copy.
     *
     * Constructs d2 · [D ; 0_p ; d1·IL].
     *
     * @param D   Standardized dummy matrix (n × L).
     * @param p   Number of original predictors (X-ridge block rows).
     * @param L   Number of dummy predictors.
     * @param d1  sqrt(lambda2).
     * @param d2  1 / sqrt(1 + lambda2).
     * @return Augmented D, shape (n+p+L) × L.
     */
    static Eigen::MatrixXd build_D_aug(
        const Eigen::Ref<const Eigen::MatrixXd>& D,
        std::size_t p,
        std::size_t L,
        double d1,
        double d2);

    /**
     * @brief Build the augmented response vector: y_aug = [y ; 0_{p+L}].
     *
     * @param y   Centered (intercept) or given response (n).
     * @param pL  Number of augmentation rows (p + L).
     * @return Augmented y, shape (n + pL).
     */
    static Eigen::VectorXd build_y_aug(
        const Eigen::Ref<const Eigen::VectorXd>& y,
        std::size_t pL);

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
     * @details The inner RSS of step k also holds the ridge rows d2 d1 theta_k of the inner coefficients
     *  theta_k, so RSS_k = max(RSS*_k - lambda2 / (1 + lambda2) ||theta_k||², 0), the RSS of the naive elastic
     *  net that TSolverENET records, and R²_k = 1 - RSS_k / RSS_0. At lambda2 = 0 the inner values themselves.
     *  One call converts every new step, also after a call of execute_step() that advanced several steps.
     * @param inner The inner solver.
     * @param lambda2 Ridge parameter of the augmented system.
     * @param rss Data-row RSS of the steps converted before; a prefix that does not fit is rebuilt.
     * @param r2 R² of the same steps.
     */
    static void append_data_row_statistics(const TSolverLARS& inner, double lambda2, std::vector<double>& rss,
                                           std::vector<double>& r2);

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
     * @param lambda2 Ridge parameter of the augmented system.
     * @param rss Data-row RSS of the steps converted before (empty on a load); the new steps are appended.
     * @param r2 R² of the same steps.
     * @param dropped The wrapper's drop set; the inner drops it lacks are appended.
     * @param warnings The wrapper's warnings; the inner warnings after the first @p warnings_taken are appended.
     * @param warnings_taken Number of inner warnings already merged.
     * @return The mirror, not yet taken.
     */
    static InnerMirror mirror_of(const TSolverLARS& inner, double lambda2, std::vector<double> rss,
                                 std::vector<double> r2, std::vector<std::size_t> dropped,
                                 std::vector<std::string> warnings, std::size_t warnings_taken);

    /** @brief Move a mirror into the TSolverBase members; moves only, so it does not throw. */
    void take_mirror(InnerMirror&& mirror) noexcept;

    /**
     * @brief Create the inner solver, a reader on the augmented system that starts with the
     * wrapper's drop set and counts the intercept of the centered data blocks (precentered).
     * @param verbose    Passed to the inner solver.
     * @param scaling_mode Passed to the inner solver (inert for a reader).
     * @param tie_seed   Seed of the inner tie-break engine (TSolverOptions::tie_seed).
     * @param n_threads  Thread budget of the inner solver (TSolverOptions::n_threads).
     */
    void build_inner_solver(bool verbose, TSolverScalingMode scaling_mode, long long tie_seed, int n_threads);

public:
    /** @brief The class of the solver in its archive (TSolverBase::archive_class()). */
    const char* archive_class() const noexcept override { return "TSolverENETAug"; }

    // ========================================================================
    // Constructors / destructor
    // ========================================================================

    /**
     * @brief Construct a TSolverENETAug.
     *
     * Standardizes own copies of X, D and y as TSolverENET does in place, builds
     * the augmented system (d1/d2 formula) from them, then creates the inner
     * solver as a reader on it. X, D and y stay unchanged.
     *
     * @param X          Predictor matrix (n × p).
     * @param D          Dummy matrix (n × L).
     * @param y          Response vector (n).
     * @param options    Every other input (TSolverOptions); this solver reads
     *                   lambda2, the ridge (L2) regularisation parameter
     *                   (≥ 0), the preprocessing flags of the copies —
     *                   normalize (columns of X and D scaled to unit norm or
     *                   unit SD, default true), intercept (columns and
     *                   response centered, default true), precentered (the
     *                   caller centered X, D and y, default false) and
     *                   scaling_mode (L2 or z-score column scaling, default
     *                   L2) — verbose (default false), the tolerance, the
     *                   tie seed and the thread budget, and
     *                   tenet_aug_use_lars: if true, the inner
     *                   forward-selection solver is a pure-LARS TSolverLARS
     *                   (never drops variables) instead of the default
     *                   TSolverLASSO, outside the equivalence with TSolverENET.
     *
     * @throws std::invalid_argument on lambda2 < 0 or inconsistent row counts.
     */
    TSolverENETAug(Eigen::Map<Eigen::MatrixXd>& X,
                    Eigen::Map<Eigen::MatrixXd>& D,
                    Eigen::Map<Eigen::VectorXd>& y,
                    const TSolverOptions& options = TSolverOptions{});

    /**
     * @brief Default constructor for Cereal deserialization.
     *
     * @note A load builds the views on the loaded buffers and connects the
     * loaded inner solver to them (see load_state()).
     */
    TSolverENETAug() = default;

    /** @brief Deleted copy constructor. */
    TSolverENETAug(const TSolverENETAug&) = delete;

    /** @brief Deleted copy assignment. */
    TSolverENETAug& operator=(const TSolverENETAug&) = delete;

    /** @brief Default move constructor. */
    TSolverENETAug(TSolverENETAug&&) = default;

    /** @brief Deleted move assignment. */
    TSolverENETAug& operator=(TSolverENETAug&&) = delete;

    /** @brief Virtual destructor. */
    ~TSolverENETAug() override = default;

    // ========================================================================
    // Core solver interface (TSolverBase pure virtuals)
    // ========================================================================

    /**
     * @brief Execute the T-LASSO solution path on the augmented system.
     *
     * Delegates to the inner TSolverLASSO; warm-starting is supported
     * (calling again with a larger T_stop continues the path).
     *
     * @param T_stop    Maximum number of dummy entries allowed in the active set.
     * @param early_stop If true, stop as soon as T_stop dummies have entered.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief Return the solver type as a string. */
    std::string solver_type_to_string() const override { return "TENETAug"; }

    // ========================================================================
    // Solution extraction overrides
    // ========================================================================

    /**
     * @brief Return the sparse coefficient path on the original scale of X and D.
     *
     * The inner LASSO runs in the augmented space where each column is scaled
     * by d₂ = 1/sqrt(1+λ).  Dividing by d₂ (i.e. multiplying by sqrt(1+λ)),
     * then by the column scales under normalize, gives the coefficients of
     * TSolverENET::get_beta_path().
     */
    SparseBetaPath get_beta_path() const override;

    /**
     * @brief Return coefficients at a given step on the original scale of X and D.
     * @param step Step index (-1 = last step).
     * @return Vector (p + L): the inner coefficients divided by d₂, then by the
     *         column scales under normalize.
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

    /**
     * @brief Get elastic net mixing parameter alpha = lambda1 / (lambda1 + lambda2), with lambda1
     * the current level after the last step: the max. absolute correlation of the active columns
     * of the inner solver with its residual (of the inactive ones when none is active).
     * @return Mixing parameter in [0, 1]; 1.0 before the first step or if no regularization.
     */
    double get_alpha() const;

    /** @brief Ridge parameter used. */
    double get_lambda2() const noexcept { return lambda2_; }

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

    /** @brief The owned augmented X, D and y, the wrapper's diagnostic mirror
     *  and statistics, the inner solver object and view objects (heap
     *  allocations of the wrapper) and inner_->get_memory_bytes(); the inner X
     *  and D view the owned copies, so nothing is counted twice. */
    std::size_t get_memory_bytes() const noexcept override;

protected:
    /** @brief The p + L ridge rows after the n data rows of the inner residual (none at lambda2 = 0). */
    Eigen::Index num_penalty_rows() const noexcept override {
        return lambda2_ > 0.0 ? static_cast<Eigen::Index>(p_original_ + num_dummies_) : 0;
    }

public:
    // ========================================================================
    // Cereal serialization
    // ========================================================================

    friend class cereal::access;

    /**
     * @brief Serialize owned buffers, wrapper metadata, the statistics of the standardization and the
     * inner solver state.
     *
     * @details The archive starts with the negative format marker kArchiveFormat (-1, TSolverIENETAug
     * writes -2) in place of the leading lambda2 of the released layout, followed by lambda2, the
     * metadata, the scaling mode, the column means and scales, the mean of y, the drop set and the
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
                    CEREAL_NVP(d2_),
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
     *  of the centered data blocks itself. Such a file at lambda2 > 0 keeps its raw augmented system and
     *  gives the coefficients of its time, divided by d2 alone, and the intercept 0.
     * @param archive Input archive at the state of this solver.
     * @throws std::runtime_error for an unknown archive format (also a file of TSolverIENETAug) and for
     *  statistics, lambda2, d2 or buffers that do not fit the sizes of the archive.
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
        double d2 = 1.0;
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
        archive(cereal::make_nvp("d2_", d2),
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
        if (!(lambda2 >= 0.0) || !(d2 > 0.0 && d2 <= 1.0) || has_buffers != static_cast<bool>(inner) ||
            (has_buffers && (static_cast<std::size_t>(X_aug.cols()) != p_original ||
                             static_cast<std::size_t>(D_aug.cols()) != num_dummies ||
                             D_aug.rows() != X_aug.rows() || y_aug.size() != X_aug.rows()))) {
            throw std::runtime_error(concat_msg(message_tag(), ": load(): lambda2, d2 or the augmented "
                                                "system do not fit the sizes of the archive, so the file is damaged."));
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
            mirror = mirror_of(*inner, lambda2, {}, {}, std::move(dropped), std::move(warnings), taken);
        }

        // Commit: the built inner solver first, while the buffers it views are still its own
        inner_.reset();
        lambda2_ = lambda2;
        d2_ = d2;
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
     * @brief Save the current TENETAug solver state to file (binary serialization).
     * @param filename Output file path.
     */
    void save(const std::string& filename) const;

    /**
     * @brief Load a TENETAug solver state from file (binary serialization).
     *
     * @details The wrapper owns its (augmented) data buffers, so unlike the
     * other solvers no reconnection to the passed maps happens; X and D are
     * only validated against the serialized dimensions for API parity. The
     * check covers p and L, so a file of another n loads.
     *
     * A file of a released version loads as well. At lambda2 = 0 it continues
     * as a file of this version. At lambda2 > 0 its coefficients keep the
     * values of that version, those of its system built from the raw X and D
     * divided by d2, its intercept is 0, and its DoF count the intercept under
     * intercept or precentered. RSS and R² are not stored in the file, so
     * every file gives those of the data rows.
     *
     * @param filename Path to input file.
     * @param X Map to the original feature matrix (dimension check only).
     * @param D Map to the original dummy matrix (dimension check only).
     * @return Deserialized TSolverENETAug.
     * @throws std::runtime_error if the file holds the tie-break engine in the text form of another C++
     *         standard library (TSolverBase), or if it is damaged.
     */
    static TSolverENETAug load(const std::string& filename,
                                Eigen::Map<Eigen::MatrixXd>& X,
                                Eigen::Map<Eigen::MatrixXd>& D);
};

/** @brief Old name of TSolverENETAug.
 *  @deprecated Use TSolverENETAug. */
using TENETAug_Solver [[deprecated("Use TSolverENETAug")]] = TSolverENETAug;

// ============================================================================
} // namespace trex::tsolvers::ad::linear_model::lars_based

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
// The type is registered in tsolver_enet_aug.cpp, so its serialization code is
// compiled once. The macro below links that source into every program that
// includes this header.
#include <cereal/types/polymorphic.hpp>
CEREAL_FORCE_DYNAMIC_INIT(trex_tenet_aug_solver)

#endif /* TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_ENET_AUG_HPP */
