// ===================================================================================
// pca.hpp
// ===================================================================================
#ifndef TREX_ML_METHODS_PCA_HPP
#define TREX_ML_METHODS_PCA_HPP
// ===================================================================================
/**
 * @file pca.hpp
 *
 * @brief Principal Component Analysis (PCA) implementation using SVD solver.
 *        Supports independent in-place centering and L2-norm column normalisation
 *        of the data of fit(), which restore() gives back.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <utils/buffer_registry.hpp>
#include <utils/openmp/utils_eigen_threads.hpp>

// ml_methods includes
#include <ml_methods/svd/svd.hpp>


// ===================================================================================

// Namespace declarations and embedding: trex::ml_methods::pca
namespace trex {
namespace ml_methods {
namespace pca {

// ===================================================================================

/** @brief Struct to hold PCA results */
struct PCAResult {
    /** @brief Transformed data (principal components scores) */
    Eigen::MatrixXd Z;

    /** @brief Principal component loadings (right singular vectors, p x M) */
    Eigen::MatrixXd V;

    /** @brief Explained variance per component (eigenvalues of sample covariance) */
    Eigen::VectorXd explained_variance;
};


/**
 * @class PCA
 *
 * @brief Principal Component Analysis with optional in-place centering and
 *        L2-norm column normalisation.
 *
 * @details The object is constructed with its settings, and fit(X, M) takes the
 *          data, as the other ML classes do. fit() centers and normalizes X in
 *          place, runs a truncated SVD through the dimensionality-aware SVD
 *          and returns the result. restore() gives X back, and so do the
 *          destructor and a second fit(), which fits the object on new data.
 *
 *          - center=true    — column means are subtracted from X in-place.
 *          - normalize=true — columns are divided by their L2 norm after centering,
 *                             yielding unit-norm columns. Near-zero norms (< 1e-10)
 *                             are clamped to 1 to avoid division by zero. The bound
 *                             is absolute and fixed, and no getter names such a
 *                             column. The scalers take their bound from the caller
 *                             and name the columns (get_dropped_indices()).
 *          - Both false     — X is taken as it is and is never written.
 *                             fit_read_only() takes a const matrix then.
 *
 * Typical workflow:
 * @code
 *   Eigen::MatrixXd X = ...;
 *   PCA pca;                           // center and normalize
 *   PCAResult result = pca.fit(X, M);  // X is preprocessed in place here
 *   Eigen::MatrixXd Z_new = pca.transform(X_new);
 *   pca.restore();                     // undo the in-place preprocessing
 * @endcode
 *
 * Data that is preprocessed already, or a read-only memory-mapped file:
 * @code
 *   PCA pca(false, false);
 *   PCAResult result = pca.fit_read_only(X_preprocessed, M);
 * @endcode
 *
 *  References:
 *  -----------
 *   G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.
 */
class PCA {

public:

    /**
     * @brief Construct a PCA with its settings. The data go to fit().
     *
     * @param center    If true (default), fit() subtracts the column means in place.
     * @param normalize If true (default), fit() divides the columns by their L2 norm
     *                  after centering, in place.
     * @param n_threads Thread budget of the Eigen products of fit() and transform()
     *                  (>= 1); the library's default budget unless given.
     *
     * @throws std::invalid_argument if n_threads < 1.
     */
    explicit PCA(bool center    = true,
                 bool normalize = true,
                 int n_threads  = ::trex::utils::openmp::get_num_threads())
        : data_ptr_(nullptr),
          writable_ptr_(nullptr),
          outer_stride_(0),
          n_(0),
          p_(0),
          M_(0),
          center_(center),
          normalize_(normalize),
          is_centered_(false),
          is_normalized_(false),
          fitted_(false),
          n_threads_(n_threads)
    {
        if (n_threads < 1) {
            throw std::invalid_argument("PCA: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
    }

    /**
     * @brief Construct a PCA on its data and preprocess X in place at once.
     *
     * @deprecated Use PCA(center, normalize, n_threads) and fit(X, M). This form
     *             stays for one release: fit() without arguments fits it.
     *
     * @param X         Input data matrix (n x p), preprocessed in place here.
     * @param M         Number of principal components, M <= min(n, p).
     * @param center    If true (default), column means are subtracted in place.
     * @param normalize If true (default), columns are divided by their L2 norm.
     * @param n_threads Thread budget (>= 1); the library's default budget unless given.
     *
     * @throws std::invalid_argument if M > min(n, p) or n <= 1.
     */
    [[deprecated("Use PCA(center, normalize, n_threads) and fit(X, M)")]]
    explicit PCA(Eigen::Ref<Eigen::MatrixXd> X,
                 Eigen::Index M,
                 bool center    = true,
                 bool normalize = true,
                 int n_threads  = ::trex::utils::openmp::get_num_threads())
        : PCA(center, normalize, n_threads)
    {
        check_shape_(X.rows(), X.cols(), M);
        bind_(X.data(), X.data(), X.outerStride(), X.rows(), X.cols(), M);
        preprocess_(X);
    }

    /**
     * @brief A PCA on a const matrix, without preprocessing and without a write.
     *
     * @deprecated Use PCA(false, false) and fit_read_only(X, M). This form stays
     *             for one release: fit() without arguments returns its result.
     *
     * @details The SVD runs here, because for a layout that Eigen::Ref converts
     *          (a row-major matrix, an expression) the data of X is a copy that
     *          dies with this call. The object counts as fitted from fit() on.
     *
     * @param X Input data matrix (n x p), read only.
     * @param M Number of principal components, M <= min(n, p).
     */
    [[deprecated("Use PCA(false, false) and fit_read_only(X, M)")]]
    static PCA read_only(Eigen::Ref<const Eigen::MatrixXd> X, Eigen::Index M) {
        PCA out(false, false);
        out.check_shape_(X.rows(), X.cols(), M);
        out.bind_(X.data(), nullptr, X.outerStride(), X.rows(), X.cols(), M);
        out.means_ = Eigen::RowVectorXd::Zero(out.p_);
        out.norms_ = Eigen::RowVectorXd::Ones(out.p_);
        (void)out.compute_();
        out.fitted_ = false;
        out.deferred_fit_ = true;
        return out;
    }

    /** @brief Set the thread budget of the Eigen products of fit() and transform() (>= 1). */
    void set_num_threads(int n_threads) {
        if (n_threads < 1) {
            throw std::invalid_argument("PCA: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        n_threads_ = n_threads;
    }

    /** @brief The thread budget of the Eigen products of fit() and transform(). */
    int get_num_threads() const noexcept { return n_threads_; }

    /**
     * @brief Destructor: writes X back if the in-place preprocessing is still
     *        in effect (the object was never restore()d), then releases.
     *
     * @details The same rule as the T-solvers and the T-Rex selector: the
     *          caller's buffer never stays preprocessed
     *          without an owner. The buffer must still be alive; the bindings
     *          pin it (R: the XPtr protection slot; Python: keep_alive).
     *          A restore()d object and one fitted by fit_read_only() write nothing.
     */
    ~PCA() { write_back_(); }

    // Non-copyable, move-only. The write-back duty travels with a move: the
    // moved-from object must not restore X when it is destroyed.
    /** @brief Copy constructor (deleted) */
    PCA(const PCA&)            = delete;

    /** @brief Copy assignment operator (deleted) */
    PCA& operator=(const PCA&) = delete;

    /** @brief Move constructor: takes over the buffer and the write-back duty. */
    PCA(PCA&& other) noexcept
        : data_ptr_(other.data_ptr_),
          writable_ptr_(other.writable_ptr_),
          outer_stride_(other.outer_stride_),
          n_(other.n_), p_(other.p_), M_(other.M_),
          center_(other.center_), normalize_(other.normalize_),
          is_centered_(other.is_centered_), is_normalized_(other.is_normalized_),
          fitted_(other.fitted_), deferred_fit_(other.deferred_fit_), n_threads_(other.n_threads_),
          means_(std::move(other.means_)), norms_(std::move(other.norms_)),
          loadings_(std::move(other.loadings_)),
          explained_variance_(std::move(other.explained_variance_)),
          scores_(std::move(other.scores_)),
          claim_(std::move(other.claim_))
    {
        other.disarm_();
    }

    /** @brief Move assignment: writes this object's X back first, then takes over. */
    PCA& operator=(PCA&& other) noexcept {
        if (this != &other) {
            write_back_();
            data_ptr_ = other.data_ptr_; writable_ptr_ = other.writable_ptr_;
            outer_stride_ = other.outer_stride_;
            n_ = other.n_; p_ = other.p_; M_ = other.M_;
            center_ = other.center_; normalize_ = other.normalize_;
            is_centered_ = other.is_centered_; is_normalized_ = other.is_normalized_;
            fitted_ = other.fitted_; deferred_fit_ = other.deferred_fit_; n_threads_ = other.n_threads_;
            means_ = std::move(other.means_); norms_ = std::move(other.norms_);
            loadings_ = std::move(other.loadings_);
            explained_variance_ = std::move(other.explained_variance_);
            scores_ = std::move(other.scores_);
            claim_ = std::move(other.claim_);
            other.disarm_();
        }
        return *this;
    }


    /**
     * @brief Preprocess X in place and compute the truncated SVD.
     *
     * @details Centers and normalizes X in place, as the settings of the
     *          constructor say, and stores the loadings, the explained variance
     *          and the scores. X stays preprocessed until restore(), the
     *          destructor or the next fit(), so it must outlive that moment. A
     *          second call gives the matrix of the first call back and fits the
     *          new data.
     *
     * @param X Input data matrix (n x p), preprocessed in place.
     * @param M Number of principal components to retain, 1 <= M <= min(n, p).
     *
     * @return PCAResult with the scores (Z), the loadings (V) and the explained
     *         variance per component.
     *
     * @throws std::invalid_argument if M < 1, M > min(n, p) or n <= 1. X and the
     *         state of an earlier fit are untouched then.
     */
    PCAResult fit(Eigen::Ref<Eigen::MatrixXd> X, Eigen::Index M) {
        check_shape_(X.rows(), X.cols(), M);
        write_back_();
        bind_(X.data(), X.data(), X.outerStride(), X.rows(), X.cols(), M);
        preprocess_(X);
        return compute_();
    }

    /**
     * @brief Compute the truncated SVD of a matrix that is never written.
     *
     * @details Takes a const matrix or a read-only memory-mapped file. The
     *          object must have been constructed with center and normalize off,
     *          because the preprocessing would write X. Use it for data that is
     *          centered and scaled already, or for the plain SVD-based
     *          decomposition. restore() has nothing to undo afterwards.
     *
     * @param X Input data matrix (n x p), read only.
     * @param M Number of principal components to retain, M <= min(n, p).
     *
     * @return PCAResult, as fit() returns it.
     *
     * @throws std::invalid_argument if center or normalize is on, if M < 1,
     *         if M > min(n, p) or if n <= 1.
     */
    PCAResult fit_read_only(Eigen::Ref<const Eigen::MatrixXd> X, Eigen::Index M) {
        if (center_ || normalize_) {
            throw std::invalid_argument(
                "PCA: a read-only X requires center and normalize off, because the "
                "preprocessing writes X in place.");
        }
        check_shape_(X.rows(), X.cols(), M);
        write_back_();
        bind_(X.data(), nullptr, X.outerStride(), X.rows(), X.cols(), M);
        means_ = Eigen::RowVectorXd::Zero(p_);
        norms_ = Eigen::RowVectorXd::Ones(p_);
        return compute_();
    }

    /**
     * @brief Fit an object that was constructed on its data.
     *
     * @deprecated Use fit(X, M). This form stays for one release.
     *
     * @return PCAResult, as fit(X, M) returns it.
     *
     * @throws std::logic_error if the object is fitted already or holds no data.
     */
    [[deprecated("Use fit(X, M)")]]
    PCAResult fit() {
        if (fitted_) {
            throw std::logic_error(
                "PCA: fit() called on an already-fitted instance.");
        }
        if (deferred_fit_) {   // read_only() ran the SVD while its X lived
            deferred_fit_ = false;
            fitted_ = true;
            return stored_result_();
        }
        if (data_ptr_ == nullptr) {
            throw std::logic_error("PCA: fit() has no data. Use fit(X, M).");
        }
        return compute_();
    }


    /**
     * @brief Give X back by reversing the in-place preprocessing of fit().
     *
     * @details Undoes normalisation then centering (reverse of application order):
     *            X.col(j) *= norms_(j)  [if is_normalized_]
     *            X.rowwise() += means_  [if is_centered_]
     *          A second call does nothing, and so does a call on an object that
     *          was not fitted or was fitted by fit_read_only().
     */
    void restore() { write_back_(); }

    /**
     * @brief Give X back, with the matrix named by the caller.
     *
     * @deprecated Use restore(), the object knows its matrix.
     *
     * @param X The matrix that the object preprocessed.
     *
     * @throws std::invalid_argument if X is not that matrix.
     */
    [[deprecated("Use restore()")]]
    void restore(Eigen::Ref<Eigen::MatrixXd> X) {
        if (!is_centered_ && !is_normalized_) { return; }   // nothing to undo
        if (X.rows() != n_ || X.cols() != p_ || X.data() != writable_ptr_) {
            throw std::invalid_argument(
                "PCA: restore(): X is not the matrix this PCA was constructed on.");
        }
        write_back_();
    }


    /**
     * @brief Project new observations onto the fitted principal components.
     *
     * @details Applies the same preprocessing as fit() (centering then normalisation)
     *          before projecting: Z_new = ((X_new - means_) ./ norms_) * V.
     *          norms_ is a ones vector when normalize=false, so this formula holds
     *          unconditionally.
     *
     * @param X_new New data matrix (n_new x p). Must have p columns.
     *
     * @return Score matrix of shape (n_new x M).
     *
     * @throws std::logic_error if called before fit().
     */
    Eigen::MatrixXd transform(const Eigen::Ref<const Eigen::MatrixXd>& X_new) const {
        if (!fitted_) {
            throw std::logic_error("PCA: transform() called before fit().");
        }
        // Eigen's products run on this object's budget for the scope of the call
        ::trex::utils::openmp::EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);
        Eigen::MatrixXd Xc = (X_new.rowwise() - means_).eval();
        Xc.array().rowwise() /= norms_.array();
        return Xc * loadings_;
    }


    // ===================================================================================
    // Getters
    // ===================================================================================

    /**
     * @brief Column means of the fitted X (zero-vector when center=false).
     * @throws std::logic_error if called before the data were preprocessed.
     */
    const Eigen::RowVectorXd& get_means() const {
        if (means_.size() == 0) throw std::logic_error("PCA: get_means() called before fit().");
        return means_;
    }

    /**
     * @brief Column L2 norms of the fitted X (ones-vector when normalize=false).
     * @throws std::logic_error if called before the data were preprocessed.
     */
    const Eigen::RowVectorXd& get_norms() const {
        if (norms_.size() == 0) throw std::logic_error("PCA: get_norms() called before fit().");
        return norms_;
    }

    /**
     * @brief Principal component loadings (p x M right singular vectors).
     * @throws std::logic_error if called before fit().
     */
    const Eigen::MatrixXd& get_loadings() const {
        if (!fitted_) throw std::logic_error("PCA: get_loadings() called before fit().");
        return loadings_;
    }

    /**
     * @brief Explained variance per component (eigenvalues of sample covariance).
     * @throws std::logic_error if called before fit().
     */
    const Eigen::VectorXd& get_explained_variance() const {
        if (!fitted_) throw std::logic_error("PCA: get_explained_variance() called before fit().");
        return explained_variance_;
    }

    /**
     * @brief Principal component scores of the fitted X (n x M), the Z of the result of fit().
     * @throws std::logic_error if called before fit().
     */
    const Eigen::MatrixXd& get_scores() const {
        if (!fitted_) throw std::logic_error("PCA: get_scores() called before fit().");
        return scores_;
    }


private:

    /** @brief Read pointer into X's data buffer for the SVD; null after it ran. */
    const double* data_ptr_;

    /** @brief Write pointer into X's buffer for the write-back (restore(), the
     *  destructor and the next fit()); null for a read-only fit and after the
     *  write-back duty has been handed over by a move. Stays valid after
     *  fit(): the caller's buffer outlives the object (pinned by the
     *  bindings). */
    double* writable_ptr_;

    /** @brief Outer stride of X's buffer (== n_ for contiguous storage, larger for views). */
    Eigen::Index outer_stride_;

    /** @brief Number of rows in X. */
    Eigen::Index n_;

    /** @brief Number of columns in X. */
    Eigen::Index p_;

    /** @brief Number of principal components to compute. */
    Eigen::Index M_;

    /** @brief Intent flag: whether to subtract column means (set at construction). */
    bool center_;

    /** @brief Intent flag: whether to divide columns by their L2 norm (set at construction). */
    bool normalize_;

    /** @brief State flag: true while centering has been applied and not yet restored. */
    bool is_centered_;

    /** @brief State flag: true while normalisation has been applied and not yet restored. */
    bool is_normalized_;

    /** @brief True after the SVD of the bound data ran. */
    bool fitted_;

    /** @brief True between read_only(), which ran the SVD, and the fit() that returns its result. */
    bool deferred_fit_ = false;

    /** @brief Thread budget of the Eigen products of fit() and transform() (>= 1). */
    int n_threads_ = 1;

    /** @brief Column means of the bound X (zero-vector when center=false), empty before. */
    Eigen::RowVectorXd means_;

    /** @brief Column L2 norms of the bound X (ones-vector when normalize=false), empty before. */
    Eigen::RowVectorXd norms_;


    // ===================================================================================
    // Private helpers
    // ===================================================================================

    /** @brief Shape checks of the data of a fit, before anything is written. */
    static void check_shape_(Eigen::Index n, Eigen::Index p, Eigen::Index M) {
        if (M < 1) {
            throw std::invalid_argument("PCA: M must be >= 1. Got: " + std::to_string(M));
        }
        if (M > std::min(n, p)) {
            throw std::invalid_argument("PCA: M must be <= min(n, p). Got: M = " + std::to_string(M) +
                                        ", n = " + std::to_string(n) + ", p = " + std::to_string(p));
        }
        if (n <= 1) {
            throw std::invalid_argument(
                "PCA: the number of rows of X must be >= 2, because the variance needs two samples. Got: " +
                std::to_string(n));
        }
    }

    /** @brief Take a new buffer and drop the results of an earlier fit. The
     *  caller has written the earlier buffer back. */
    void bind_(const double* data, double* writable, Eigen::Index outer_stride,
               Eigen::Index n, Eigen::Index p, Eigen::Index M) {
        data_ptr_ = data;
        writable_ptr_ = writable;
        outer_stride_ = outer_stride;
        n_ = n;
        p_ = p;
        M_ = M;
        is_centered_ = false;
        is_normalized_ = false;
        fitted_ = false;
        deferred_fit_ = false;
        means_.resize(0);
        norms_.resize(0);
        loadings_.resize(0, 0);
        explained_variance_.resize(0);
        scores_.resize(0, 0);
    }

    /** @brief The truncated SVD of the bound, preprocessed data. */
    PCAResult compute_() {
        // Eigen's products run on this object's budget for the scope of the fit
        ::trex::utils::openmp::EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

        // Rebuild the caller's view with its ORIGINAL outer stride: Eigen::Ref
        // accepts non-contiguous column blocks (e.g. X.topRows(k)), so a plain
        // stride-less Map would silently misread such inputs.
        Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> X_map(
            data_ptr_, n_, p_, Eigen::OuterStride<>(outer_stride_));

        svd::SVDResult svd_res = svd::SVD{}.compute(X_map, M_);

        loadings_           = svd_res.V;
        explained_variance_ = svd_res.S.array().square() / static_cast<double>(n_ - 1);
        fitted_             = true;
        data_ptr_           = nullptr;  // release stale pointer

        scores_ = svd_res.U * svd_res.S.asDiagonal();
        return stored_result_();
    }

    /** @brief The stored loadings, scores and explained variance as a PCAResult. */
    PCAResult stored_result_() const {
        PCAResult result;
        result.V                  = loadings_;
        result.Z                  = scores_;
        result.explained_variance = explained_variance_;
        return result;
    }

    /**
     * @brief Undo the in-place preprocessing through the stored write pointer
     *        (reverse order: normalisation first, then centering); idempotent,
     *        a no-op for a read-only, restored or disarmed object. The core of
     *        restore(), of the destructor and of a second fit().
     */
    void write_back_() noexcept {
        if (writable_ptr_ == nullptr || (!is_centered_ && !is_normalized_)) { return; }
        Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> X(
            writable_ptr_, n_, p_, Eigen::OuterStride<>(outer_stride_));
        if (is_normalized_) {
            X.array().rowwise() *= norms_.array();
            is_normalized_ = false;
        }
        if (is_centered_) {
            X.rowwise() += means_;
            is_centered_ = false;
        }
        claim_.release();
    }

    /** @brief Drop the buffer and the write-back duty (moved-from state). */
    void disarm_() noexcept {
        data_ptr_ = nullptr;
        writable_ptr_ = nullptr;
        is_centered_ = false;
        is_normalized_ = false;
        deferred_fit_ = false;
    }

    /**
     * @brief Apply centering and L2-norm normalisation to X in-place.
     *
     * @details Updates means_, norms_, is_centered_ and is_normalized_
     *          according to the center_ and normalize_ intent flags.
     *
     * @param X Data matrix to preprocess, the buffer that bind_() took.
     */
    void preprocess_(Eigen::Ref<Eigen::MatrixXd> X) {
        // A writer claims the range of X, as the T-solvers and the selectors do, before the first write
        if (center_ || normalize_) {
            const auto bytes = static_cast<std::size_t>(
                (X.cols() > 0 ? (X.cols() - 1) * X.outerStride() + X.rows() : 0)) * sizeof(double);
            claim_ = ::trex::utils::buffer_registry::BufferClaim(X.data(), bytes,
                "PCA: fit(): the input matrix X is already held by another live T-Rex selector or T-solver or "
                "by a PCA, which preprocesses X in place, also through a view that shares its memory. Center and "
                "normalize a copy, or restore() that object first.");
        }
        if (center_) {
            means_ = X.colwise().mean();
            X.rowwise() -= means_;
            is_centered_ = true;
        } else {
            means_ = Eigen::RowVectorXd::Zero(p_);
        }

        if (normalize_) {
            norms_.resize(p_);
            constexpr double eps = 1e-10;
            for (Eigen::Index j = 0; j < p_; ++j) {
                const double col_norm = X.col(j).norm();
                norms_(j) = (col_norm < eps) ? 1.0 : col_norm;
                X.col(j) /= norms_(j);
            }
            is_normalized_ = true;
        } else {
            norms_ = Eigen::RowVectorXd::Ones(p_);
        }
    }

    /** @brief Principal component loadings (p x M right singular vectors). */
    Eigen::MatrixXd loadings_;

    /** @brief Explained variance per component (eigenvalues of sample covariance). */
    Eigen::VectorXd explained_variance_;

    /** @brief Principal component scores of the fitted X (n x M). */
    Eigen::MatrixXd scores_;

    /** @brief The claim on the range of X while the in-place preprocessing is in effect. */
    ::trex::utils::buffer_registry::BufferClaim claim_;
};

// ===================================================================================
} /* End of namespace pca */
} /* End of namespace ml_methods */
} /* End of namespace trex */
// ===================================================================================
#endif /* End of TREX_ML_METHODS_PCA_HPP */
