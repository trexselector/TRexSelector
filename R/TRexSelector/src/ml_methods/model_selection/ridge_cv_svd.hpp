// ===================================================================================
// ridge_cv_svd.hpp
// ===================================================================================
#ifndef TREX_ML_METHODS_MODEL_SELECTION_RIDGE_CV_SVD_HPP
#define TREX_ML_METHODS_MODEL_SELECTION_RIDGE_CV_SVD_HPP
// ===================================================================================
/**
 * @file ridge_cv_svd.hpp
 *
 * @brief K-fold cross-validated ridge regression with `lambda.min` and `lambda.1se`
 *        selection rules.  Uses `Eigen::JacobiSVD` directly per fold with inline
 *        preprocessing; no dependency on an external GCV class.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Core>

// utils includes
#include <utils/number_text.hpp>
#include <utils/openmp/utils_eigen_threads.hpp>
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>

// ===================================================================================

// Namespace embedding: trex::ml_methods::model_selection
namespace trex {
namespace ml_methods {
namespace model_selection {

// ===================================================================================

/**
 * @brief K-fold cross-validated ridge regression with `lambda.min` and `lambda.1se`
 *        selection rules, implemented via `Eigen::JacobiSVD` per fold.
 *
 * @details
 *   Uses `Eigen::JacobiSVD` directly on each fold's normalised training matrix
 *   with inline centering and column L2-normalisation.  Fold splitting, MSE
 *   aggregation, and 1-SE selection rule follow standard glmnet conventions.
 *
 *   **Why JacobiSVD?**  `BDCSVD` can silently produce wrong results under aggressive
 *   compiler optimisation (`-O3 -march=native`) with some Eigen versions.
 *   `JacobiSVD` is slower for large matrices but safe at all optimisation levels.
 *
 *   **Lambda grid**: built inline from the full-data centred + L2-normalised
 *   `max_j |(X_{s,c}^T y_c)_j|` anchor (`c_max`).  The secondary SVD-based floor
 *   is omitted — it is only active when `y` is (nearly) orthogonal to `X`, in
 *   which case this class throws.
 *
 *   **Constant columns**: a column whose L2 norm after centering lies below 1e-10
 *   times the largest column norm keeps the scale 1, on the full data and in every
 *   fold, so it is centered and not divided. The bound is relative and fixed, and
 *   no getter names such a column. The scalers take an absolute bound from the
 *   caller and name the columns (get_dropped_indices()).
 *
 *   **Public interface**:
 *   `fit()`, `get_cv_min()`, `get_cv_1se()`, `get_lambdas()`, `get_cv_mse()`, `get_cv_sem()`,
 *   `get_index_min()`, `get_index_1se()`.
 *
 *  References:
 *  -----------
 *   A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems,"
 *     Technometrics, vol. 42, no. 1, pp. 80–86, 2000, doi: 10.1080/00401706.2000.10485983 (Reprint of the
 *     1970 article in the Special 40th Anniversary Issue).
 *   G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.
 */
class RidgeCV {

public:

    /**
     * @brief Choose the fold engine.
     *
     * @param low_memory false (default): each fold gathers and standardises
     *        its training rows and takes a thin Jacobi SVD (about 3-4 copies of
     *        X in flight; bit-identical to every earlier release). true: the
     *        dual (kernel) form — the n_tr x n_tr kernel of the standardised
     *        training fold and the n_test x n_tr cross kernel are accumulated
     *        from column blocks of X read in place (a memory-mapped file
     *        included), eigen-decomposed, and the ridge path is evaluated on
     *        the held-out rows without ever forming p-dimensional
     *        coefficients. Same estimator, same grid, same rank rule; the two
     *        routes agree to numerical precision (the kernel carries the
     *        squared condition number, so on ill-conditioned tall designs the
     *        SVD route is the more accurate one). Memory O(n^2) instead of
     *        O(n p): the route for p >> n.
     * @param n_threads Thread budget (>= 1), the library's default unless given. A fit runs at one
     *        Eigen thread, so its numbers are the same for every budget.
     *
     * @throws std::invalid_argument if n_threads < 1.
     */
    explicit RidgeCV(bool low_memory = false, int n_threads = ::trex::utils::openmp::get_num_threads())
        : low_memory_(low_memory) {
        set_num_threads(n_threads);
    }

    /** @brief Switch the fold engine; takes effect at the next fit(). */
    void set_low_memory(bool low_memory) noexcept { low_memory_ = low_memory; }

    /** @brief Set the thread budget (>= 1), the library's default unless set. A fit runs its products at
     *  one Eigen thread, so its numbers are the same for every budget: the budget changes nothing. */
    void set_num_threads(int n_threads) {
        if (n_threads < 1) {
            throw std::invalid_argument(
                "RidgeCV: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        n_threads_ = n_threads;
    }

    /** @brief The thread budget that set_num_threads() stored. A fit runs at one Eigen thread. */
    int get_num_threads() const noexcept { return n_threads_; }

    /** @brief Whether the kernel (no gathered fold) engine is selected. */
    bool is_low_memory() const noexcept { return low_memory_; }

    /**
     * @brief Fit K-fold cross-validated ridge over a default lambda grid.
     *
     * @param X            Predictor matrix (n x p).
     * @param y            Response vector (n).
     * @param n_folds      Number of CV folds (default 10).
     * @param n_lambda     Number of lambdas on the geometric grid (default 100,
     *                     the glmnet convention; the CV curve is smooth in
     *                     log lambda, so a finer grid resolves nothing).
     * @param lambda_ratio Grid range factor: grid spans
     *                     `[lambda_max / lambda_ratio, lambda_max]` (default 1000.0).
     * @param seed         RNG seed for the fold-index permutation
     *                     (default 0; identical seed → identical folds).
     *
     * @throws std::invalid_argument if X has no column, `n_folds < 2`, `n_folds > n`,
     *                               `n_lambda <= 0`, or `lambda_ratio <= 0`.
     * @throws std::runtime_error    if `y` is (nearly) orthogonal to `X`, or if
     *                               a training fold has numerically zero rank.
     * @return This object, so that calls chain.
     */
    RidgeCV& fit(Eigen::Ref<const Eigen::MatrixXd> X,
                 Eigen::Ref<const Eigen::VectorXd> y,
                 int n_folds           = 10,
                 Eigen::Index n_lambda = 100,
                 double lambda_ratio   = 1000.0,
                 unsigned int seed     = 0) {

        // One Eigen thread: Eigen splits a product by the team size, and the CV numbers are the same for
        // every budget (measured: the budget gave no speed-up here)
        ::trex::utils::openmp::EigenThreadBudgetGuard eigen_thread_budget_guard(1);

        if (X.rows() != y.size()) {
            throw std::invalid_argument(
                "RidgeCV: fit(): y must have one entry per row of X. Got: " + std::to_string(y.size()) +
                " entries and " + std::to_string(X.rows()) + " rows.");
        }
        // the lambda grid is anchored at the largest correlation, which a design without columns lacks
        if (X.cols() < 1) {
            throw std::invalid_argument(
                "RidgeCV: fit(): the number of columns of X must be >= 1. Got: " + std::to_string(X.cols()));
        }
        const Eigen::Index n = X.rows();
        const Eigen::Index p = X.cols();

        if (n_folds < 2) {
            throw std::invalid_argument(
                "RidgeCV: fit(): n_folds must be >= 2. Got: " + std::to_string(n_folds));
        }
        if (static_cast<Eigen::Index>(n_folds) > n) {
            throw std::invalid_argument(
                "RidgeCV: fit(): n_folds must be <= n, the number of rows of X. Got: n_folds = " +
                std::to_string(n_folds) + ", n = " + std::to_string(n));
        }
        if (n_lambda <= 0) {
            throw std::invalid_argument(
                "RidgeCV: fit(): n_lambda must be >= 1. Got: " + std::to_string(n_lambda));
        }
        if (!(lambda_ratio > 0.0)) {
            throw std::invalid_argument(
                "RidgeCV: fit(): lambda_ratio must be > 0. Got: " + ::trex::utils::text::number(lambda_ratio));
        }

        fitted_ = false;   // a fit that throws leaves no indices of an earlier fit

        // ---- Build lambda grid from full-data preprocessing (no full SVD) ------
        //
        // Inline replication of ridge_gcv's centering + L2-normalisation + grid
        // anchor (primary branch only; the SVD-eigenvalue floor is omitted since
        // it requires a full-data SVD and is only active when y ⊥ X).
        //
        //   x_scale_j = ||X_c[:,j]||_2 = sqrt( ||X[:,j]||^2 - n * x_mean_j^2 )
        //   c_max     = max_j |(X_{s,c}^T y_c)_j|   (normalised correlations)
        //   lambda_max = c_max                        (natural anchor for L2-normalised data)

        const Eigen::VectorXd x_mean_full = X.colwise().mean();
        const double          y_mean_full = y.mean();

        Eigen::VectorXd x_scale_full =
            (X.colwise().squaredNorm().transpose()
             - static_cast<double>(n) * x_mean_full.cwiseAbs2()
            ).cwiseMax(0.0).cwiseSqrt();

        // Guard constant columns (zero variance → scale = 1 to avoid division by zero).
        // If ALL columns are constant, maxCoeff() == 0 and a relative tolerance would
        // be 0 too — set every scale to 1; the c_max check below then throws cleanly
        // instead of propagating 0/0 NaNs.
        {
            const double max_scale = x_scale_full.maxCoeff();
            if (max_scale <= 0.0) {
                x_scale_full.setOnes();
            } else {
                const double scale_tol = 1e-10 * max_scale;
                for (Eigen::Index j = 0; j < p; ++j) {
                    if (x_scale_full(j) < scale_tol) x_scale_full(j) = 1.0;
                }
            }
        }

        // X_{s,c}^T y_c  =  D^{-1} X_c^T y_c  =  (X^T y - n*y_mean*x_mean) / x_scale
        Eigen::VectorXd Xsty_c = X.transpose() * y;
        Xsty_c -= static_cast<double>(n) * y_mean_full * x_mean_full;
        Xsty_c = Xsty_c.cwiseQuotient(x_scale_full);
        const double c_max = Xsty_c.cwiseAbs().maxCoeff();

        if (!(c_max > 1e-12) || !std::isfinite(c_max)) {
            throw std::runtime_error(
                "RidgeCV: fit(): the lambda grid anchor is degenerate, "
                "because y is constant or (nearly) orthogonal to X.");
        }

        const double lambda_max = c_max;
        const double log_hi     = std::log10(lambda_max);
        const double log_lo     = std::log10(lambda_max / lambda_ratio);

        lambdas_.resize(n_lambda);
        if (n_lambda == 1) {
            lambdas_(0) = std::pow(10.0, 0.5 * (log_lo + log_hi));
        } else {
            for (Eigen::Index i = 0; i < n_lambda; ++i) {
                lambdas_(i) = std::pow(
                    10.0,
                    log_lo + (log_hi - log_lo) *
                    static_cast<double>(i) / static_cast<double>(n_lambda - 1));
            }
        }

        const Eigen::Index K = lambdas_.size();
        cv_mse_.setZero(K);
        cv_sem_.setZero(K);


        // ---- Build deterministic folds (identical to ridge_cv) ----------------
        std::vector<Eigen::Index> perm(static_cast<std::size_t>(n));
        std::iota(perm.begin(), perm.end(), Eigen::Index{0});
        std::mt19937 rng(seed);
        std::shuffle(perm.begin(), perm.end(), rng);

        std::vector<std::vector<Eigen::Index>> fold_idx(n_folds);
        for (Eigen::Index i = 0; i < n; ++i) {
            const int f = static_cast<int>(i % n_folds);
            fold_idx[static_cast<std::size_t>(f)].push_back(
                perm[static_cast<std::size_t>(i)]);
        }


        // Dimensional regime: with round-robin folds the largest test fold is
        // ceil(n / n_folds), so the smallest training fold is what decides
        // whether the lambda -> 0 end interpolates. See is_interpolating().
        {
            const Eigen::Index n_test_max =
                (n + static_cast<Eigen::Index>(n_folds) - 1) /
                static_cast<Eigen::Index>(n_folds);
            interpolates_ = (p >= n - n_test_max);
        }

        // ---- Per-fold: preprocess → SVD → predict_path → MSE -----------------
        // fold_mse(k, f) = MSE of fold f at lambda k
        Eigen::MatrixXd fold_mse(K, n_folds);
        fold_mse.setZero();

        for (int f = 0; f < n_folds; ++f) {

            const auto& test_idx   = fold_idx[static_cast<std::size_t>(f)];
            const Eigen::Index n_test  = static_cast<Eigen::Index>(test_idx.size());
            const Eigen::Index n_train = n - n_test;

            // Build logical test mask
            std::vector<bool> in_test(static_cast<std::size_t>(n), false);
            for (Eigen::Index t : test_idx) {
                in_test[static_cast<std::size_t>(t)] = true;
            }

            if (low_memory_) {
                fold_mse.col(f) = fold_mse_kernel_(X, y, in_test, n_train, n_test, f);
                continue;
            }

            // Split X, y into training and test halves
            Eigen::MatrixXd X_train(n_train, p);
            Eigen::VectorXd y_train(n_train);
            Eigen::MatrixXd X_test(n_test, p);
            Eigen::VectorXd y_test(n_test);

            {
                Eigen::Index it_tr = 0, it_te = 0;
                for (Eigen::Index i = 0; i < n; ++i) {
                    if (in_test[static_cast<std::size_t>(i)]) {
                        X_test.row(it_te) = X.row(i);
                        y_test(it_te)     = y(i);
                        ++it_te;
                    } else {
                        X_train.row(it_tr) = X.row(i);
                        y_train(it_tr)     = y(i);
                        ++it_tr;
                    }
                }
            }

            // Per-fold centering + L2 normalisation (training fold only) ---------
            //
            // x_scale_tr_j = ||X_c_tr[:,j]||_2
            // X_s_tr       = (X_train - x_mean_tr) / x_scale_tr  (n_train x p)
            // y_c_tr       = y_train - y_mean_tr

            const Eigen::VectorXd x_mean_tr = X_train.colwise().mean();
            const double          y_mean_tr = y_train.mean();

            Eigen::VectorXd x_scale_tr =
                (X_train.colwise().squaredNorm().transpose()
                 - static_cast<double>(n_train) * x_mean_tr.cwiseAbs2()
                ).cwiseMax(0.0).cwiseSqrt();

            {
                // Same all-constant guard as the full-data block: with scales of 1
                // the fold matrix becomes all-zero and the rank check below throws.
                const double max_scale = x_scale_tr.maxCoeff();
                if (max_scale <= 0.0) {
                    x_scale_tr.setOnes();
                } else {
                    const double scale_tol = 1e-10 * max_scale;
                    for (Eigen::Index j = 0; j < p; ++j) {
                        if (x_scale_tr(j) < scale_tol) x_scale_tr(j) = 1.0;
                    }
                }
            }

            // Standardise the gathered training fold IN PLACE: X_train becomes
            // X_s_tr = (X_train - x_mean_tr) / x_scale_tr. The two passes
            // round exactly like the former fused expression into a second
            // matrix (a subtraction, then a division; no fusion possible), so
            // the fold is bit-identical and one n_train x p copy is gone.
            X_train.rowwise() -= x_mean_tr.transpose();
            X_train.array().rowwise() /= x_scale_tr.transpose().array();
            const Eigen::MatrixXd& X_s_tr = X_train;

            const Eigen::VectorXd y_c_tr = y_train.array() - y_mean_tr;

            // Thin JacobiSVD of X_s_tr.
            // JacobiSVD is safe under -O3/-march=native (unlike BDCSVD).
            // Singular values are returned in descending order.
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(
                X_s_tr, Eigen::ComputeThinU | Eigen::ComputeThinV);

            const Eigen::VectorXd& sv = svd.singularValues();

            // Rank truncation: same tolerance formula as ridge_gcv
            const double s_max_fold = (sv.size() > 0) ? sv(0) : 0.0;
            const double rank_tol   = std::numeric_limits<double>::epsilon()
                                    * s_max_fold
                                    * std::sqrt(static_cast<double>(n_train));
            Eigen::Index r = 0;
            for (Eigen::Index i = 0; i < sv.size(); ++i) {
                if (sv(i) > rank_tol) ++r;
                else break;
            }
            if (r == 0) {
                throw std::runtime_error(
                    "RidgeCV: fit(): SVD rank is zero in training fold " +
                    std::to_string(f));
            }

            // Truncated SVD components
            const auto U_r = svd.matrixU().leftCols(r);
            const auto V_r = svd.matrixV().leftCols(r);
            const auto s_r = sv.head(r);

            // U_r^T y_c_tr  (r-vector)
            const Eigen::VectorXd Uty = U_r.transpose() * y_c_tr;

            // Filter matrix D (r x K): D(i,k) = s_i / (s_i^2 + lambda_k)
            Eigen::MatrixXd D(r, K);
            for (Eigen::Index k = 0; k < K; ++k) {
                const double lam = lambdas_(k);
                D.col(k) = s_r.array() / (s_r.array().square() + lam);
            }

            // Coefficient matrix in normalised space B_s (p x K):
            //   B_s[:,k] = V_r * diag(s_i/(s_i^2+lambda_k)) * Uty
            //            = V_r * diag(Uty) * D[:,k]
            // → one DGEMM: (p x r) * (r x K) = (p x K)
            const Eigen::MatrixXd B_s = V_r * (Uty.asDiagonal() * D);

            // Back-scale to original space: Beta(j,k) = B_s(j,k) / x_scale_tr(j)
            const Eigen::MatrixXd Beta =
                B_s.array().colwise() / x_scale_tr.array();

            // Intercepts b0_k = y_mean_tr - x_mean_tr . Beta[:,k]  (1 x K row vector)
            const Eigen::RowVectorXd b0 =
                Eigen::RowVectorXd::Constant(K, y_mean_tr) -
                (x_mean_tr.transpose() * Beta);

            // Predictions (n_test x K): one DGEMM + intercept broadcast
            // Note: X_test is in the original (unprocessed) space — correct, because
            // Beta and b0 are already in the original-space parameterisation.
            const Eigen::MatrixXd preds = (X_test * Beta).rowwise() + b0;

            // Per-lambda MSE for this fold
            fold_mse.col(f) =
                (preds.colwise() - y_test).colwise().squaredNorm().transpose() /
                static_cast<double>(n_test);
        }


        // ---- Aggregate mean + SEM across folds (identical to ridge_cv) --------
        const double inv_F      = 1.0 / static_cast<double>(n_folds);
        const double inv_Fminus = 1.0 / static_cast<double>(n_folds - 1);
        for (Eigen::Index k = 0; k < K; ++k) {
            const double mean = fold_mse.row(k).mean();
            cv_mse_(k) = mean;
            double var = 0.0;
            for (int f = 0; f < n_folds; ++f) {
                const double d = fold_mse(k, f) - mean;
                var += d * d;
            }
            var *= inv_Fminus;
            cv_sem_(k) = std::sqrt(var * inv_F);
        }


        // ---- Selection: lambda.min and lambda.1se (identical to ridge_cv) ------
        Eigen::Index k_min = 0;
        double best = std::numeric_limits<double>::max();
        for (Eigen::Index k = 0; k < K; ++k) {
            if (cv_mse_(k) < best) {
                best = cv_mse_(k);
                k_min = k;
            }
        }
        idx_min_ = k_min;
        const double threshold = cv_mse_(k_min) + cv_sem_(k_min);

        // glmnet semantics: largest lambda whose mean MSE <= threshold.
        // Grid is ascending (low → high lambda), matching default_lambda_grid.
        Eigen::Index k_1se = k_min;
        for (Eigen::Index k = K - 1; k >= 0; --k) {
            if (cv_mse_(k) <= threshold) {
                k_1se = k;
                break;
            }
            if (k == 0) break;
        }
        idx_1se_ = k_1se;

        fitted_ = true;
        return *this;
    }

    // public member accessors
    // ------------------------------------------------------------

    /** @brief Lambda grid that was searched, in ascending order. */
    const Eigen::VectorXd& get_lambdas() const { check_fitted("get_lambdas"); return lambdas_; }

    /** @brief Per-lambda mean CV-MSE across folds. */
    const Eigen::VectorXd& get_cv_mse() const { check_fitted("get_cv_mse"); return cv_mse_; }

    /** @brief Per-lambda standard error of the CV-MSE mean across folds. */
    const Eigen::VectorXd& get_cv_sem() const { check_fitted("get_cv_sem"); return cv_sem_; }

    /** @brief Lambda minimising the mean CV-MSE (glmnet's `lambda.min`), on the scale of the grid
     *  of get_lambdas(). It is not the lambda2 of a T-Rex selector: T-Rex+GVS multiplies the pick
     *  of its rule by p / 2 to get its lambda2, and by n - 1 as well under ScalingMode::ZSCORE. */
    double get_cv_min() const {
        check_fitted("get_cv_min");
        return lambdas_(idx_min_);
    }

    /** @brief Largest lambda whose mean CV-MSE is within one SE of the CV-min
     *         (glmnet's `lambda.1se`), on the scale of get_cv_min().
     */
    double get_cv_1se() const {
        check_fitted("get_cv_1se");
        return lambdas_(idx_1se_);
    }

    /** @brief Index of the lambda minimising mean CV-MSE. */
    Eigen::Index get_index_min() const { check_fitted("get_index_min"); return idx_min_; }

    /** @brief Index of the largest lambda within one SE of the minimum. */
    Eigen::Index get_index_1se() const { check_fitted("get_index_1se"); return idx_1se_; }

    /** @brief True when the ridge fit INTERPOLATES its training folds in the
     *         lambda -> 0 limit, i.e. p >= the smallest training-fold size.
     *
     * @details The dimensional checker of this family. For p >= n_train the
     *  lambda -> 0 end of the grid tends to the minimum-norm interpolator of
     *  the training fold rather than to an ordinary least-squares fit, so the
     *  low-lambda end of the CV curve is an interpolation regime. That is NOT
     *  an error and the curve still has a genuine interior minimum (unlike
     *  `tikhonov_cv_svd::contrast_interpolates()`, where the curve goes flat
     *  and any pick is floor-driven) — but combined with
     *  `is_selection_at_grid_edge()` it tells you whether `get_cv_min()` is a real
     *  minimum or the grid simply running out.
     *
     *  Measured on both regimes of the T-Rex demo designs, the
     *  picks are comfortably interior — idx_min 558/1000 at n=150,p=100 and
     *  179/1000 at n=200,p=500 — so no grid retuning was warranted. This
     *  accessor exists to make that verifiable per run rather than assumed. */
    bool is_interpolating() const { check_fitted("is_interpolating"); return interpolates_; }

    /** @brief True when `get_cv_min()` or `get_cv_1se()` landed on the FIRST or LAST
     *         grid point — the pick is then the grid boundary, not an
     *         optimum, and `lambda_ratio` / `n_lambda` need widening. */
    bool is_selection_at_grid_edge() const {
        check_fitted("is_selection_at_grid_edge");
        const Eigen::Index K = lambdas_.size();
        if (K == 0) { return false; }
        return idx_min_ == 0 || idx_min_ == K - 1 ||
               idx_1se_ == 0 || idx_1se_ == K - 1;
    }


private:

    /** @brief Thread budget of the Eigen products of fit() (>= 1). */
    int n_threads_{::trex::utils::openmp::get_num_threads()};

    // ---- kernel (dual) fold engine -------------------------------------------
    //
    // With X_s = U S V^T the standardised training fold, the SVD route forms
    // B_s = V_r diag(s / (s^2 + lambda)) U_r^T y_c and predicts X_s,te B_s.
    // Since X_s,te V_r = K_te U_r S_r^{-1} with K_te = X_s,te X_s,tr^T, the
    // same predictions are K_te U_r diag(1 / (s^2 + lambda)) U_r^T y_c, and
    // s^2 are the eigenvalues of K_tr = X_s,tr X_s,tr^T. Both kernels are
    // accumulated from column blocks standardised on the fly, so nothing of
    // the size of X is allocated; the rank rule is the SVD route's.
    Eigen::VectorXd fold_mse_kernel_(Eigen::Ref<const Eigen::MatrixXd> X,
                                     Eigen::Ref<const Eigen::VectorXd> y,
                                     const std::vector<bool>& in_test,
                                     Eigen::Index n_train, Eigen::Index n_test,
                                     int f) const
    {
        const Eigen::Index n = X.rows();
        const Eigen::Index p = X.cols();
        const Eigen::Index K = lambdas_.size();

        // Ascending row lists and the 0/1 training mask
        std::vector<Eigen::Index> tr, te;
        tr.reserve(static_cast<std::size_t>(n_train)); te.reserve(static_cast<std::size_t>(n_test));
        Eigen::VectorXd w = Eigen::VectorXd::Zero(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            if (in_test[static_cast<std::size_t>(i)]) { te.push_back(i); } else { tr.push_back(i); w(i) = 1.0; }
        }
        Eigen::VectorXd y_train(n_train), y_test(n_test);
        for (Eigen::Index t = 0; t < n_train; ++t) y_train(t) = y(tr[static_cast<std::size_t>(t)]);
        for (Eigen::Index t = 0; t < n_test;  ++t) y_test(t)  = y(te[static_cast<std::size_t>(t)]);
        const double y_mean_tr = y_train.mean();
        const Eigen::VectorXd y_c_tr = y_train.array() - y_mean_tr;
        const double inv_ntr = 1.0 / static_cast<double>(n_train);

        // Training-fold column statistics: two masked read-only passes
        Eigen::VectorXd x_mean_tr(p), x_scale_tr(p);
        for (Eigen::Index j = 0; j < p; ++j) {
            const auto xj = X.col(j);
            const double m = w.dot(xj) * inv_ntr;
            x_mean_tr(j)  = m;
            x_scale_tr(j) = std::sqrt((w.array() * (xj.array() - m).square()).sum());
        }
        {
            const double max_scale = x_scale_tr.maxCoeff();
            if (max_scale <= 0.0) {
                x_scale_tr.setOnes();
            } else {
                const double scale_tol = 1e-10 * max_scale;
                for (Eigen::Index j = 0; j < p; ++j) {
                    if (x_scale_tr(j) < scale_tol) x_scale_tr(j) = 1.0;
                }
            }
        }

        // Kernels from standardised column blocks (block buffer <= ~32 MB)
        const Eigen::Index bs = std::max<Eigen::Index>(
            16, std::min<Eigen::Index>(512, std::max<Eigen::Index>(1, 4'000'000 / std::max<Eigen::Index>(n, 1))));
        Eigen::MatrixXd K_tr = Eigen::MatrixXd::Zero(n_train, n_train);
        Eigen::MatrixXd K_te = Eigen::MatrixXd::Zero(n_test, n_train);
        Eigen::MatrixXd Btr(n_train, bs), Bte(n_test, bs);
        for (Eigen::Index j0 = 0; j0 < p; j0 += bs) {
            const Eigen::Index nb = std::min(bs, p - j0);
            for (Eigen::Index jj = 0; jj < nb; ++jj) {
                const Eigen::Index j = j0 + jj;
                const double m = x_mean_tr(j), inv_s = 1.0 / x_scale_tr(j);
                for (Eigen::Index t = 0; t < n_train; ++t) {
                    Btr(t, jj) = (X(tr[static_cast<std::size_t>(t)], j) - m) * inv_s;
                }
                for (Eigen::Index t = 0; t < n_test; ++t) {
                    Bte(t, jj) = (X(te[static_cast<std::size_t>(t)], j) - m) * inv_s;
                }
            }
            K_tr.selfadjointView<Eigen::Lower>().rankUpdate(Btr.leftCols(nb));
            K_te.noalias() += Bte.leftCols(nb) * Btr.leftCols(nb).transpose();
        }

        // Eigen-decomposition of the training kernel; s^2 = eigenvalues
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(K_tr);
        if (es.info() != Eigen::Success) {
            throw std::runtime_error(
                "RidgeCV: fit(): eigen-decomposition of the training kernel failed in fold " +
                std::to_string(f));
        }
        const Eigen::VectorXd& ev = es.eigenvalues();      // ascending
        const double s_max = std::sqrt(std::max(0.0, ev(ev.size() - 1)));
        const double rank_tol = std::numeric_limits<double>::epsilon()
                              * s_max * std::sqrt(static_cast<double>(n_train));
        Eigen::Index r = 0;
        for (Eigen::Index i = ev.size() - 1; i >= 0; --i) {
            if (std::sqrt(std::max(0.0, ev(i))) > rank_tol) ++r; else break;
        }
        if (r == 0) {
            throw std::runtime_error(
                "RidgeCV: fit(): SVD rank is zero in training fold " + std::to_string(f));
        }
        const auto U_r  = es.eigenvectors().rightCols(r);   // the r largest
        const auto ev_r = ev.tail(r);

        // A = U_r diag(Uty / (s^2 + lambda_k)) -> n_train x K, then held-out predictions
        const Eigen::VectorXd Uty = U_r.transpose() * y_c_tr;
        Eigen::MatrixXd D(r, K);
        for (Eigen::Index k = 0; k < K; ++k) {
            D.col(k) = 1.0 / (ev_r.array() + lambdas_(k));
        }
        const Eigen::MatrixXd A = U_r * (Uty.asDiagonal() * D);
        Eigen::MatrixXd preds = K_te * A;
        preds.array() += y_mean_tr;

        return (preds.colwise() - y_test).colwise().squaredNorm().transpose()
               / static_cast<double>(n_test);
    }


    // private member functions
    // ------------------------------------------------------------

    /** @brief Check if the model has been fitted. */
    void check_fitted(const char* getter) const {
        if (!fitted_) {
            throw std::logic_error(std::string("RidgeCV: ") + getter + "() called before fit().");
        }
    }

    // private member variables
    // ------------------------------------------------------------

    /** @brief Flag indicating whether the model has been fitted. */
    bool fitted_ = false;

    /** @brief Lambda grid that was searched. */
    Eigen::VectorXd lambdas_;

    /** @brief Per-lambda mean CV-MSE across folds. */
    Eigen::VectorXd cv_mse_;

    /** @brief Per-lambda standard error of the CV-MSE mean across folds. */
    Eigen::VectorXd cv_sem_;

    /** @brief Index of the lambda minimising mean CV-MSE. */
    Eigen::Index idx_min_ = 0;

    /** @brief Index of the largest lambda within one SE of the minimum. */
    Eigen::Index idx_1se_ = 0;
    bool         interpolates_ = false;
    bool         low_memory_   = false;   ///< kernel fold engine
};

/** @brief Old name of RidgeCV.
 *  @deprecated Use RidgeCV. */
using ridge_cv_svd [[deprecated("Use RidgeCV")]] = RidgeCV;

// ===================================================================================
} /* End of namespace model_selection */
} /* End of namespace ml_methods */
} /* End of namespace trex */
// ===================================================================================

#endif /* End of TREX_ML_METHODS_MODEL_SELECTION_RIDGE_CV_SVD_HPP */
