// =============================================================================
// trex_spca.hpp
// ==============================================================================
#ifndef TREX_SELECTOR_METHODS_TREX_SPCA_HPP
#define TREX_SELECTOR_METHODS_TREX_SPCA_HPP
// ==============================================================================
/**
 * @file trex_spca.hpp
 *
 * @brief T-Rex sparse PCA selector (T-Rex+SPCA).
 *
 * @details
 *  The two methods of the paper: the T-Rex PCA (SPCAMode::ACTIVE_SET) and the
 *  T-Rex Thresholded PCA (SPCAMode::THRESHOLDED). A T-Rex+GVS run with the
 *  elastic net selects the variables of each component.
 *
 *  Implementations are in trex_spca.cpp.
 */
// ==============================================================================

// std includes
#include <vector>
#include <optional>

// Eigen includes
#include <Eigen/Dense>

// Centering (stored as member for exception-safe restoration)
#include <ml_methods/scaler_methods/lp_norm_scaler.hpp>

// TRex core (TRexControl)
#include <trex_selector_methods/ad/trex_core/trex.hpp>

// TRex GVS (TRexGVSSelector, TRexGVSControl, GVSType)
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>

// ==============================================================================

namespace trex::trex_selector_methods::ad::trex_spca {

// Namespace aliases
namespace tc         = trex::trex_selector_methods::ad::trex_core;
namespace tg         = trex::trex_selector_methods::ad::trex_gvs;
namespace disp       = trex::trex_selector_methods::ad::utils::solver_dispatch;
namespace std_scaler = trex::ml_methods::scaler_methods;

// ==============================================================================
// Enums
// ==============================================================================

/**
 * @brief Assembly of the sparse loading vector from the selected set A_m.
 */
enum class SPCAMode {
    /** @brief Ridge regression of the component z_m on the selected columns
     *  X_{A_m}, normalized to unit length. The T-Rex PCA of the paper. */
    ACTIVE_SET,

    /** @brief The |A_m| largest ordinary PCA loadings in absolute value,
     *  normalized to unit length. The T-Rex Thresholded PCA of the paper. */
    THRESHOLDED,

    // old names, kept for one release
    ActiveSet [[deprecated("Use ACTIVE_SET")]] = ACTIVE_SET,
    Thresholded [[deprecated("Use THRESHOLDED")]] = THRESHOLDED
};


// ==============================================================================
// Result Structure
// ==============================================================================

/**
 * @brief Result of the T-Rex sparse PCA selector.
 *
 * @details A component without a selected variable has a zero column in V
 *  and Z and the explained variance 0.
 */
struct TRexSPCAResult {
    /** @brief Scores of the sparse components (n x M): column m is the
     *  centered X times column m of V. */
    Eigen::MatrixXd Z;

    /** @brief Sparse loadings (p x M), each column of unit L2 norm.
     *
     *  In ACTIVE_SET mode the non-zero entries of column m are the variables
     *  of active_sets[m]. In THRESHOLDED mode they are the |active_sets[m]|
     *  largest ordinary PCA loadings, which can be other variables. */
    Eigen::MatrixXd V;

    /** @brief Selected variables per component (0-based), the result of the
     *  T-Rex+GVS runs, which aim to control the FDR. In THRESHOLDED
     *  mode they can differ from the non-zero entries of V (see V). */
    std::vector<std::vector<Eigen::Index>> active_sets;

    /** @brief Adjusted explained variance per component (length M):
     *  r_mm^2 / (n - 1), with r_mm the m-th diagonal element of R in the QR
     *  decomposition Z = QR. The adjustment accounts for sparse components
     *  that are not orthogonal. */
    Eigen::VectorXd adjusted_explained_variance;

    /** @brief Cumulative adjusted explained variance as a fraction of the
     *  total variance of the centered X (length M), between 0 and 1. It is
     *  not the PEV of Definition 1 of the paper, whose denominator (signal
     *  EV plus mixed EV) needs the true support. */
    Eigen::VectorXd cumulative_explained_variance;

    /** @brief Mean of the FDP estimate of the selection of each component over the K random
     *  experiments (length M): mean_FDP_hat of the T-Rex+GVS run of the component, the mean of
     *  its jackknife pseudo-values. 0 for a component without a selected variable. Empty
     *  before select(). */
    Eigen::VectorXd mean_FDP_hat;

    /** @brief Standard error of the FDP estimate of each component with respect to the K
     *  random experiments (length M): sd_FDP_hat of the T-Rex+GVS run of the component. It
     *  carries no confidence level. The M components belong to M responses, so the entries
     *  are not pooled. Empty before select(). */
    Eigen::VectorXd sd_FDP_hat;
};


// ==============================================================================
// Control Parameters
// ==============================================================================

/**
 * @brief Control of the T-Rex sparse PCA selector: the settings of the base control, the
 *        ones of the T-Rex+GVS run of each component and the ones of the loading assembly
 *        on one level.
 * @details The selector centers X in every run, so its T-Rex+GVS runs always take centered
 *  data and `precentered` of the base control has no effect here.
 *  `solver_type` is TENET_AUG (the default) or TENET, and any other solver is refused.
 *  Three inherited settings follow a rule of the selector. `gvs_type` must be GVSType::EN
 *  (the default), because the method is defined on the elastic net. `lambda2_method` is
 *  CV_1SE_CCD (the default), CV_MIN_CCD, CV_1SE_SVD or CV_MIN_SVD, and the rules of the
 *  informed elastic net (CV_*_IEN_CCD and CV_*_TIK_SVD) are refused. The L-loop strategies
 *  PERMUTATION and PERMUTATION_SEEDED of `lloop_strategy` are refused.
 */
struct TRexSPCAControl : tg::TRexGVSControl {

    /** @brief A fresh control names `solver_type` TENET_AUG, the elastic net as a LASSO
     *  on row-augmented data, which is the form of the paper. The GVS control names TENET,
     *  which solves the same elastic net problem on the Gram matrix.
     *  `cv_n_lambda` is 1000 here and 100 in the GVS control: a component regresses its
     *  PCA score, a response without noise, so the CV error falls toward the floor of the
     *  grid, and the finer grid keeps the 1SE pick off its last point. `verbose` is false,
     *  and `tFDR` is the target of every component. */
    TRexSPCAControl() {
        solver_type = disp::TSolverType::TENET_AUG;
        cv_n_lambda = 1000;
        verbose     = false;
    }

    // ====================================
    // Components
    // ====================================

    /** @brief Number of sparse principal components, 1 to min(n, p) (default: 2). */
    Eigen::Index M = 2;

    // ====================================
    // Loading Assembly
    // ====================================

    /** @brief Assembly of the sparse loading vectors (default: ACTIVE_SET). */
    SPCAMode spca_mode = SPCAMode::ACTIVE_SET;

    /** @brief Ridge penalty of the loading assembly in ACTIVE_SET mode
     *  (default: 1e-6), in the regression
     *  `(X_A^T X_A + lambda2_ridge_loadings * I)^{-1} X_A^T z_m`.
     *  At least 0, which the constructor of the selector checks in both
     *  modes. Not used in THRESHOLDED mode.
     */
    double lambda2_ridge_loadings = 1e-6;

};

/** @brief Old name of TRexSPCAControl.
 *  @deprecated Use TRexSPCAControl. */
using TRexSPCAControlParameter [[deprecated("Use TRexSPCAControl")]] = TRexSPCAControl;


// ==============================================================================
// TRexSPCASelector
// ==============================================================================

/**
 * @class TRexSPCASelector
 *
 * @brief T-Rex sparse PCA selector (T-Rex+SPCA): sparse principal components
 *        whose non-zero loadings come from selections that aim to control the FDR. Each ordinary
 *        principal component is the response of a T-Rex+GVS run with the
 *        elastic net.
 *
 * @details
 *  Steps:
 *    1. Center X and compute its first M ordinary principal components
 *       z_1, ..., z_M (a PCA of the covariance, the columns are not scaled).
 *    2. For each component m, a T-Rex+GVS run with the elastic net and the
 *       response z_m selects the set A_m at the target FDR.
 *    3. Assemble the sparse loading vector v_m from A_m (see SPCAMode), and
 *       the scores of the sparse component, the centered X times v_m.
 *    4. Adjust the explained variance for components that are not
 *       orthogonal, by the QR decomposition of the scores.
 *
 *  A component without a selected variable has a zero column in V and Z and
 *  the explained variance 0.
 *
 *  L-loop strategies: STANDARD, HCONCAT, SKIPL and SEEDED of the T-Rex+GVS
 *  runs are supported. PERMUTATION and PERMUTATION_SEEDED are refused at
 *  construction, as by the T-Rex+GVS selector.
 *
 *  Warnings: a warning of the T-Rex+GVS run of a component starts with the
 *  name of that run, "TRexGVSSelector: ". The checks at construction speak
 *  under the name of this selector.
 *
 *  Data contract:
 *    - X is centered in place during select() and restored on return, also
 *      when select() ends with an exception. The centering happens under
 *      every scaling mode.
 *    - X is not owned. The Eigen::Map must stay valid for the lifetime of
 *      the object.
 *
 *  References:
 *  -----------
 *   J. Machkour, A. Breloy, M. Muma, D. P. Palomar, and F. Pascal, "Sparse PCA with false discovery rate
 *     controlled variable selection," in Proc. IEEE 49th Int. Conf. Acoust., Speech, Signal Process.
 *     (ICASSP), 2024, pp. 9716–9720, doi: 10.1109/ICASSP48485.2024.10448237.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TRexSPCASelector {
public:

    // ============================================================
    // Constructor / Destructor
    // ============================================================

    /**
     * @brief Construct the T-Rex sparse PCA selector.
     *
     * @param X          Design matrix (n x p), Eigen::Map, not copied. It is
     *                   centered in place during select() and restored on return.
     * @param spca_control  Control parameters: the target FDR level `tFDR` of each
     *                   component, the number of components `M` (1 to min(n, p)), the
     *                   base settings, the settings of the T-Rex+GVS run of each
     *                   component, the ones of the loading assembly, the `seed` and
     *                   the output `verbose`.
     *                   - gvs_type must be EN (the default). The constructor refuses
     *                     IEN, because the method is defined on the elastic net.
     *                   - solver_type: the elastic net solver of the runs, TENET_AUG
     *                     (the default) or TENET. Any other solver is refused.
     *                   - lambda2: a negative value (default: -1) lets the rule
     *                     lambda2_method choose it, 0 is the T-LASSO without the
     *                     ridge part (the constructor warns once), and a positive
     *                     value is used as it is. A
     *                     supplied value refers to the scale of the standardized
     *                     columns. Under ScalingMode::ZSCORE the columns have the
     *                     squared norm n - 1, so the same shrinkage needs the value
     *                     times n - 1.
     *                   - lambda2_method: CV_1SE_CCD (default), CV_MIN_CCD,
     *                     CV_1SE_SVD or CV_MIN_SVD. The constructor refuses the rules
     *                     of the informed elastic net (CV_*_IEN_CCD and CV_*_TIK_SVD).
     *                   - For lloop_strategy see the class documentation.
     *                   - seed: a negative value (default: -1) gives a run that is
     *                     not reproducible. Component m (0-based) runs its T-Rex+GVS
     *                     selection with seed + m, see component_seed().
     *                   - verbose: print one line per component (default: false).
     *                     The T-Rex+GVS runs stay quiet.
     *
     * @throws std::invalid_argument if M is not in 1 to min(n, p), if tFDR is
     *         not in [0, 1], if gvs_type is IEN, if
     *         lambda2_method is a rule of the informed elastic net,
     *         if the L-loop strategy is PERMUTATION or PERMUTATION_SEEDED, for
     *         every other value of the control that a T-Rex+GVS run refuses
     *         (K, the thread options, corr_max, the sizes of the
     *         cross-validation and so on), for a non-finite entry of X and for
     *         a constant column of X. The constructor reads X and does not
     *         change it.
     */
    explicit TRexSPCASelector(Eigen::Map<Eigen::MatrixXd>& X,
                              TRexSPCAControl spca_control = TRexSPCAControl());

    /**
     * @brief The released form, which takes the number of components, the
     *        target, the seed and the output as arguments.
     * @deprecated Use TRexSPCASelector(X, spca_control) with the fields M, tFDR,
     *             seed and verbose of the control. The arguments of the call
     *             overwrite these fields of a copy of spca_control, and a seed or
     *             an output that the call leaves out keeps the value of the
     *             control.
     */
    [[deprecated("Use TRexSPCASelector(X, spca_control) with spca_control.M, .tFDR, .seed and .verbose")]]
    TRexSPCASelector(Eigen::Map<Eigen::MatrixXd>& X,
                     Eigen::Index M,
                     double tFDR,
                     TRexSPCAControl spca_control = TRexSPCAControl(),
                     std::optional<int> seed = std::nullopt,
                     std::optional<bool> verbose = std::nullopt);

    /** @brief Destructor. Restores X if select() was interrupted by an exception. */
    ~TRexSPCASelector();

    /** @brief Deleted copy constructor. */
    TRexSPCASelector(const TRexSPCASelector&) = delete;

    /** @brief Deleted copy assignment operator. */
    TRexSPCASelector& operator=(const TRexSPCASelector&) = delete;

    /** @brief Deleted move constructor. */
    TRexSPCASelector(TRexSPCASelector&&) = delete;

    /** @brief Deleted move assignment operator. */
    TRexSPCASelector& operator=(TRexSPCASelector&&) = delete;


    // ============================================================
    // Main Method
    // ============================================================

    /**
     * @brief Run the T-Rex sparse PCA selection. A selector runs once, as the
     *        selectors of the T-Rex family.
     *
     * @return Const reference to the stored TRexSPCAResult (sparse PCs,
     *         loadings, active sets, explained variance); the bindings wrap
     *         it once instead of copying Z and V twice. A caller
     *         that writes `auto res = spca.select();` still gets its own copy.
     *
     * @throws std::logic_error if the selector has run already, also when
     *         that run ended with an error.
     */
    const TRexSPCAResult& select();

    /**
     * @brief Whether select() can still run. A selector runs once.
     *
     * @return True before a run. False after select(), also one that ended with an exception.
     */
    bool can_select() const noexcept { return !has_run_; }

    /**
     * @brief Retrieve the result of select().
     *
     * @return Const reference to TRexSPCAResult.
     */
    const TRexSPCAResult& get_result() const noexcept { return result_; }

    // The getters below read one field of get_result() each. Before select() they give its defaults.

    /** @brief Scores of the sparse components (n x M). */
    const Eigen::MatrixXd& get_Z() const noexcept { return result_.Z; }

    /** @brief Sparse loadings (p x M), each column of unit L2 norm. */
    const Eigen::MatrixXd& get_V() const noexcept { return result_.V; }

    /** @brief Active set of each component: the 0-based indices of its selected variables. */
    const std::vector<std::vector<Eigen::Index>>& get_active_sets() const noexcept {
        return result_.active_sets;
    }

    /** @brief Adjusted explained variance per component (length M). */
    const Eigen::VectorXd& get_adjusted_explained_variance() const noexcept {
        return result_.adjusted_explained_variance;
    }

    /** @brief Cumulative adjusted explained variance as a fraction of the total variance (length M). */
    const Eigen::VectorXd& get_cumulative_explained_variance() const noexcept {
        return result_.cumulative_explained_variance;
    }

    /** @brief Mean of the FDP estimate of the selection of each component over the K random
     *  experiments (length M, TRexSPCAResult::mean_FDP_hat). Empty before select(). */
    const Eigen::VectorXd& get_mean_FDP_hat() const noexcept { return result_.mean_FDP_hat; }

    /** @brief Standard error of the FDP estimate of each component with respect to the K random
     *  experiments (length M, TRexSPCAResult::sd_FDP_hat). Empty before select(). */
    const Eigen::VectorXd& get_sd_FDP_hat() const noexcept { return result_.sd_FDP_hat; }


protected:

    /**
     * @brief Seed of one component.
     *
     * @details Component m runs its T-Rex+GVS selection with seed + m, so the
     *  components draw independent dummies, as the phenotypes of the biobank
     *  screening do. Component 0 keeps the seed itself. A negative seed is
     *  passed on, so every selection draws its own entropy.
     *
     * @param component_index Index of the component (0-based).
     *
     * @return The seed for that component.
     */
    int component_seed(std::size_t component_index) const;


private:

    // ============================================================
    // Data Members
    // ============================================================

    /** @brief Non-owning pointer to design matrix X (n x p). */
    Eigen::Map<Eigen::MatrixXd>* X_;

    /** @brief Number of sparse PCs to extract (TRexSPCAControl::M). */
    const Eigen::Index M_;

    /** @brief Target false discovery rate (TRexControl::tFDR). */
    const double tFDR_;

    /** @brief Control: base settings, T-Rex+GVS settings and loading assembly. */
    TRexSPCAControl spca_control_;

    /** @brief Random seed (TRexControl::seed). A negative value gives a run that is not
     *  reproducible. Component m runs with seed + m, see component_seed(). */
    const int seed_;

    /** @brief Verbose output flag (TRexControl::verbose). */
    const bool verbose_;

    /** @brief Result from the last select() call. */
    TRexSPCAResult result_;

    /** @brief Centering scaler; stored as member so the destructor can call
     *  inverse_transform_inplace if select() was interrupted by an exception. */
    std_scaler::LpNormScaler scaler_;

    /** @brief True while X is in centered state (between transform and inverse_transform
     *  inside select()). Guards against leaving X permanently mutated on exceptions. */
    bool X_is_centered_{false};

    /** @brief True from the start of the first run. A selector runs once. */
    bool has_run_{false};


    // ============================================================
    // Private Helpers
    // ============================================================

    /**
     * @brief Assemble loadings via Ridge regression on the active set.
     *
     * @param X_ref      Centered design matrix (n x p).
     * @param z_m        Ordinary PC response vector (n x 1).
     * @param active_set Selected variable indices.
     * @param v_out      Output loading vector (p x 1), written in-place.
     */
    void assemble_active_set_loadings(const Eigen::Ref<const Eigen::MatrixXd>& X_ref,
                                   const Eigen::Ref<const Eigen::VectorXd>& z_m,
                                   const std::vector<Eigen::Index>& active_set,
                                   Eigen::Ref<Eigen::VectorXd> v_out) const;

    /**
     * @brief Assemble thresholded loadings: top |A| ordinary loadings, normalized.
     *
     * @param ord_v       Ordinary PCA loading vector (p x 1).
     * @param active_size Cardinality of the active set |A|.
     * @param v_out       Output loading vector (p x 1), written in-place.
     */
    void assemble_thresholded_loadings(const Eigen::Ref<const Eigen::VectorXd>& ord_v,
                                     Eigen::Index active_size,
                                     Eigen::Ref<Eigen::VectorXd> v_out) const;

    /**
     * @brief Compute adjusted explained variance via QR decomposition of Z.
     *
     * @param result  TRexSPCAResult to update (Z must already be assembled).
     * @param X_ref   Centered design matrix (n x p) for total variance computation.
     */
    void adjust_explained_variance(TRexSPCAResult& result,
                                 const Eigen::Ref<const Eigen::MatrixXd>& X_ref) const;
};

/** @brief Old name of TRexSPCASelector.
 *  @deprecated Use TRexSPCASelector. */
using TRexSPCA [[deprecated("Use TRexSPCASelector")]] = TRexSPCASelector;

// ==============================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_spca */
// ==============================================================================
#endif /* End of TREX_SELECTOR_METHODS_TREX_SPCA_HPP */
