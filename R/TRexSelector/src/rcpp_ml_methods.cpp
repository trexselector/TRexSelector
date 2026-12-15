#include <RcppEigen.h>
#include "rcpp_mem_holders.h"
#include "rcpp_checked_numbers.h"
#include <ml_methods/scaler_methods/z_score_scaler.hpp>
#include <ml_methods/scaler_methods/lp_norm_scaler.hpp>
#include <ml_methods/model_selection/ridge_cv_svd.hpp>
#include <ml_methods/model_selection/enet_cv_ccd.hpp>
#include <ml_methods/svd/svd.hpp>
#include <ml_methods/pca/pca.hpp>
#include <ml_methods/ridge_regression/ridge.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>

// [[Rcpp::plugins(cpp20)]]
// [[Rcpp::depends(RcppEigen)]]

using namespace trex::ml_methods::scaler_methods;
using namespace trex::ml_methods::model_selection;
using namespace trex::ml_methods::svd;
using namespace trex::ml_methods::pca;
using namespace trex::ml_methods::ridge;
using namespace Rcpp;

// The exported ridge_cv_* endpoints keep their names; the backing class is the
// SVD-path implementation (the former ridge_cv and the GCV variant were removed).
using ridge_cv = trex::ml_methods::model_selection::RidgeCV;

// Elastic-net (coordinate-descent) backing classes: ElasticNet is the path
// fit (glmnet-equivalent), ElasticNetCV its K-fold CV lambda selector.
using enet_path = trex::ml_methods::model_selection::ElasticNet;
using enet_cv   = trex::ml_methods::model_selection::ElasticNetCV;

// Memory-mapped matrix handle type shared with the mmap_matrix() utilities in
// rcpp_utils.cpp. The *_mmap endpoints below bind the mapped buffer zero-copy
// through the same Eigen::Map interface that serves in-memory matrices.
using MmapMatrixD = trex::utils::memmap::MemoryMappedMatrix<double>;

/**
 * @brief Read-only zero-copy view of an R double matrix.
 *
 * RcppEigen converts only to a mutable Eigen::Map, so the read-only entry
 * points take the R matrix (REALSXP, no copy; the R6 layer coerces other
 * storage) and build the const map by hand. It binds to the cores'
 * Eigen::Ref<const MatrixXd> without a copy (a `const Eigen::MatrixXd&`
 * parameter would copy X in full on every call).
 */
static Eigen::Map<const Eigen::MatrixXd> const_map(const Rcpp::NumericMatrix& m) {
    return {m.begin(), m.nrow(), m.ncol()};
}

// =================================================================================

/*
 * Note on Roxygen Documentation:
 * All functions exported via Rcpp in this file are documented using standard Roxygen tags
 * but strictly include the `@noRd` tag. These are internal C++ bindings that are wrapped
 * by user-friendly R6 classes and R functions in the package namespace. Generating `.Rd`
 * manuals for these endpoints would clutter the public API.
 */

// Data Standardization: ZScoreScaler
// =================================================================================

//' @title Create ZScoreScaler
//'
//' @param center Center columns to mean 0
//' @param scale Scale columns to unit SD (Bessel; RMS around 0 if not centered)
//' @return XPtr to ZScoreScaler
//' @noRd
// [[Rcpp::export]]
XPtr<ZScoreScaler> zscore_scaler_create(bool center, bool scale, int n_threads) {
    return XPtr<ZScoreScaler>(new ZScoreScaler(center, scale, n_threads));
}

//' @title Fit ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @param X Matrix to fit
//' @param thresh Numerical stability thresh
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_fit(
    XPtr<ZScoreScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    Eigen::Map<Eigen::MatrixXd> X,
    double thresh = 1e-12
) {
    ptr->fit(X, thresh);
}

//' @title Transform Inplace ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @param X Matrix to transform
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_transform_inplace(
    XPtr<ZScoreScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    Eigen::Map<Eigen::MatrixXd> X
) {
    ptr->transform_inplace(X);
}

//' @title Fit and Transform Inplace ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @param X Matrix to fit and transform
//' @param thresh Numerical stability thresh
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_fit_transform_inplace(
    XPtr<ZScoreScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    Eigen::Map<Eigen::MatrixXd> X,
    double thresh = 1e-12
) {
    ptr->fit_transform_inplace(X, thresh);
}

//' @title Inverse Transform Inplace ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @param X Matrix to transform
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_inverse_transform_inplace(
    XPtr<ZScoreScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    Eigen::Map<Eigen::MatrixXd> X
) {
    ptr->inverse_transform_inplace(X);
}

//' @title Check if ZScoreScaler is fitted
//'
//' @param ptr XPtr to ZScoreScaler
//' @return Boolean indicating fit status
//' @noRd
// [[Rcpp::export]]
bool zscore_scaler_is_fitted(
    XPtr<ZScoreScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->is_fitted();
}

//' @title Get dropped indices from ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @return Vector of dropped indices
//' @noRd
// [[Rcpp::export]]
std::vector<std::size_t> zscore_scaler_get_dropped_indices(
    XPtr<ZScoreScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_dropped_indices();
}

//' @title Get center flag from ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @return Boolean center
//' @noRd
// [[Rcpp::export]]
bool zscore_scaler_get_center(
    XPtr<ZScoreScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_center();
}

//' @title Get scale flag from ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @return Boolean scale
//' @noRd
// [[Rcpp::export]]
bool zscore_scaler_get_scale(
    XPtr<ZScoreScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_scale();
}

//' @title Get centers from ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @return Vector of centers
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd zscore_scaler_get_centers(
    XPtr<ZScoreScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_centers();
}

//' @title Get scales from ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @return Vector of scales
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd zscore_scaler_get_scales(
    XPtr<ZScoreScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_scales();
}

//' @title Save ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @param filename Output filename
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_save(
    XPtr<ZScoreScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    const std::string& filename
) {
    ptr->save(filename);
}

//' @title Load ZScoreScaler
//'
//' @param ptr XPtr to ZScoreScaler
//' @param filename Input filename
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_load(
    XPtr<ZScoreScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    const std::string& filename
) {
    ptr->load(filename);
}

//' @title Fit ZScoreScaler on a MemoryMappedMatrix (zero-copy)
//'
//' @param ptr XPtr to ZScoreScaler
//' @param mmap_ptr XPtr to a MemoryMappedMatrix<double> (READ_WRITE mode)
//' @param thresh Numerical stability thresh
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_fit_mmap(
    XPtr<ZScoreScaler> ptr,   // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr, // NOLINT(performance-unnecessary-value-param)
    double thresh = 1e-12
) {
    // Read-only: the const map accepts a "READ_ONLY" mapping.
    const MmapMatrixD& mmap = *mmap_ptr;
    ptr->fit(mmap.get_map(), thresh);
}

//' @title Transform Inplace ZScoreScaler on a MemoryMappedMatrix (zero-copy)
//'
//' @param ptr XPtr to ZScoreScaler
//' @param mmap_ptr XPtr to a MemoryMappedMatrix<double> (READ_WRITE mode)
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_transform_inplace_mmap(
    XPtr<ZScoreScaler> ptr,   // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr // NOLINT(performance-unnecessary-value-param)
) {
    auto map = mmap_ptr->get_map();
    ptr->transform_inplace(map);
}

//' @title Fit and Transform Inplace ZScoreScaler on a MemoryMappedMatrix (zero-copy)
//'
//' @param ptr XPtr to ZScoreScaler
//' @param mmap_ptr XPtr to a MemoryMappedMatrix<double> (READ_WRITE mode)
//' @param thresh Numerical stability thresh
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_fit_transform_inplace_mmap(
    XPtr<ZScoreScaler> ptr,   // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr, // NOLINT(performance-unnecessary-value-param)
    double thresh = 1e-12
) {
    auto map = mmap_ptr->get_map();
    ptr->fit_transform_inplace(map, thresh);
}

//' @title Inverse Transform Inplace ZScoreScaler on a MemoryMappedMatrix (zero-copy)
//'
//' @param ptr XPtr to ZScoreScaler
//' @param mmap_ptr XPtr to a MemoryMappedMatrix<double> (READ_WRITE mode)
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_inverse_transform_inplace_mmap(
    XPtr<ZScoreScaler> ptr,   // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr // NOLINT(performance-unnecessary-value-param)
) {
    auto map = mmap_ptr->get_map();
    ptr->inverse_transform_inplace(map);
}

// =================================================================================
// Data Standardization: LpNormScaler
// =================================================================================

//' @title Create LpNormScaler
//'
//' @param norm_type Type of norm (1 for L1, 2 for L2)
//' @param center Center columns to mean 0
//' @param scale Scale columns to unit Lp norm (around the applied center)
//' @return XPtr to LpNormScaler
//' @noRd
// [[Rcpp::export]]
XPtr<LpNormScaler> lpnorm_scaler_create(int norm_type, bool center, bool scale, int n_threads) {
    LpNormScaler::NormType type = (norm_type == 1) ? LpNormScaler::NormType::L1 : LpNormScaler::NormType::L2;
    return XPtr<LpNormScaler>(new LpNormScaler(type, center, scale, n_threads));
}

//' @title Fit LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @param X Matrix to fit
//' @param thresh Numerical stability thresh
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_fit(
    XPtr<LpNormScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    Eigen::Map<Eigen::MatrixXd> X,
    double thresh = 1e-12
) {
    ptr->fit(X, thresh);
}

//' @title Transform Inplace LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @param X Matrix to transform
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_transform_inplace(
    XPtr<LpNormScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    Eigen::Map<Eigen::MatrixXd> X
) {
    ptr->transform_inplace(X);
}

//' @title Fit and Transform Inplace LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @param X Matrix to fit and transform
//' @param thresh Numerical stability thresh
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_fit_transform_inplace(
    XPtr<LpNormScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    Eigen::Map<Eigen::MatrixXd> X,
    double thresh = 1e-12
) {
    ptr->fit_transform_inplace(X, thresh);
}

//' @title Inverse Transform Inplace LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @param X Matrix to transform
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_inverse_transform_inplace(
    XPtr<LpNormScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    Eigen::Map<Eigen::MatrixXd> X
) {
    ptr->inverse_transform_inplace(X);
}

//' @title Check if LpNormScaler is fitted
//'
//' @param ptr XPtr to LpNormScaler
//' @return Boolean indicating fit status
//' @noRd
// [[Rcpp::export]]
bool lpnorm_scaler_is_fitted(
    XPtr<LpNormScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->is_fitted();
}

//' @title Get dropped indices from LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @return Vector of dropped indices
//' @noRd
// [[Rcpp::export]]
std::vector<std::size_t> lpnorm_scaler_get_dropped_indices(
    XPtr<LpNormScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_dropped_indices();
}

//' @title Get centers from LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @return Vector of centers
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd lpnorm_scaler_get_centers(
    XPtr<LpNormScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_centers();
}

//' @title Get scales from LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @return Vector of scales
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd lpnorm_scaler_get_scales(
    XPtr<LpNormScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_scales();
}

//' @title Get center flag from LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @return Boolean center
//' @noRd
// [[Rcpp::export]]
bool lpnorm_scaler_get_center(
    XPtr<LpNormScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_center();
}

//' @title Get scale flag from LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @return Boolean scale
//' @noRd
// [[Rcpp::export]]
bool lpnorm_scaler_get_scale(
    XPtr<LpNormScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_scale();
}

//' @title Get norm type from LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @return Integer norm type, 1 for L1 and 2 for L2
//' @noRd
// [[Rcpp::export]]
int lpnorm_scaler_get_norm_type(
    XPtr<LpNormScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    // The numbers of the argument norm_type, not the positions of the enumerators
    return ptr->get_norm_type() == LpNormScaler::NormType::L1 ? 1 : 2;
}

//' @title Save LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @param filename Output filename
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_save(
    XPtr<LpNormScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    const std::string& filename
) {
    ptr->save(filename);
}

//' @title Load LpNormScaler
//'
//' @param ptr XPtr to LpNormScaler
//' @param filename Input filename
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_load(
    XPtr<LpNormScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    const std::string& filename
) {
    ptr->load(filename);
}

//' @title Fit LpNormScaler on a MemoryMappedMatrix (zero-copy)
//'
//' @param ptr XPtr to LpNormScaler
//' @param mmap_ptr XPtr to a MemoryMappedMatrix<double> (READ_WRITE mode)
//' @param thresh Numerical stability thresh
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_fit_mmap(
    XPtr<LpNormScaler> ptr,   // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr, // NOLINT(performance-unnecessary-value-param)
    double thresh = 1e-12
) {
    // Read-only: the const map accepts a "READ_ONLY" mapping.
    const MmapMatrixD& mmap = *mmap_ptr;
    ptr->fit(mmap.get_map(), thresh);
}

//' @title Transform Inplace LpNormScaler on a MemoryMappedMatrix (zero-copy)
//'
//' @param ptr XPtr to LpNormScaler
//' @param mmap_ptr XPtr to a MemoryMappedMatrix<double> (READ_WRITE mode)
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_transform_inplace_mmap(
    XPtr<LpNormScaler> ptr,   // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr // NOLINT(performance-unnecessary-value-param)
) {
    auto map = mmap_ptr->get_map();
    ptr->transform_inplace(map);
}

//' @title Fit and Transform Inplace LpNormScaler on a MemoryMappedMatrix (zero-copy)
//'
//' @param ptr XPtr to LpNormScaler
//' @param mmap_ptr XPtr to a MemoryMappedMatrix<double> (READ_WRITE mode)
//' @param thresh Numerical stability thresh
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_fit_transform_inplace_mmap(
    XPtr<LpNormScaler> ptr,   // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr, // NOLINT(performance-unnecessary-value-param)
    double thresh = 1e-12
) {
    auto map = mmap_ptr->get_map();
    ptr->fit_transform_inplace(map, thresh);
}

//' @title Inverse Transform Inplace LpNormScaler on a MemoryMappedMatrix (zero-copy)
//'
//' @param ptr XPtr to LpNormScaler
//' @param mmap_ptr XPtr to a MemoryMappedMatrix<double> (READ_WRITE mode)
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_inverse_transform_inplace_mmap(
    XPtr<LpNormScaler> ptr,   // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr // NOLINT(performance-unnecessary-value-param)
) {
    auto map = mmap_ptr->get_map();
    ptr->inverse_transform_inplace(map);
}

// =================================================================================
// Model Selection: RidgeCV
// =================================================================================

//' @title Create Ridge CV
//'
//' @return XPtr to ridge_cv
//' @noRd
// [[Rcpp::export]]
XPtr<ridge_cv> ridge_cv_create(bool low_memory, int n_threads) {
    // low_memory: the kernel (dual) fold engine, see RidgeCV(bool).
    // n_threads: the budget of the Eigen products of fit().
    auto* cv = new ridge_cv(low_memory);
    cv->set_num_threads(n_threads);
    return XPtr<ridge_cv>(cv);
}

//' @title Fit Ridge CV
//'
//' @param ptr XPtr to ridge_cv
//' @param X Design matrix
//' @param y Response vector
//' @param num_folds Number of folds
//' @param n_lambda Number of lambdas
//' @param lambda_ratio Lambda ratio
//' @param seed Random seed
//' @noRd
// [[Rcpp::export]]
void ridge_cv_fit(
    XPtr<ridge_cv> ptr, // NOLINT(performance-unnecessary-value-param)
    Rcpp::NumericMatrix X,
    const Eigen::VectorXd& y,
    int num_folds,
    int n_lambda,
    double lambda_ratio,
    double seed
) {
    ptr->fit(const_map(X), y, num_folds, n_lambda, lambda_ratio, trex_r::checked_seed(seed, "RidgeCV: fit(): seed"));
}

//' @title Fit RidgeCV on a MemoryMappedMatrix (zero-copy)
//'
//' @details The const map (ConstMapType) binds to fit()'s
//'   Eigen::Ref<const MatrixXd> without copying the full matrix, so
//'   handles opened in "READ_ONLY" mode are accepted as well.
//'
//' @param ptr XPtr to ridge_cv
//' @param mmap_ptr XPtr to a MemoryMappedMatrix<double> holding the design matrix
//' @param y Response vector
//' @param num_folds Number of folds
//' @param n_lambda Number of lambdas
//' @param lambda_ratio Lambda ratio
//' @param seed Random seed
//' @noRd
// [[Rcpp::export]]
void ridge_cv_fit_mmap(
    XPtr<ridge_cv> ptr,       // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr, // NOLINT(performance-unnecessary-value-param)
    const Eigen::VectorXd& y,
    int num_folds,
    int n_lambda,
    double lambda_ratio,
    double seed
) {
    const MmapMatrixD& mmap = *mmap_ptr;   // const overload -> ConstMapType
    ptr->fit(mmap.get_map(), y, num_folds, n_lambda, lambda_ratio, trex_r::checked_seed(seed, "RidgeCV: fit(): seed"));
}

//' @title Get min CV error
//'
//' @param ptr XPtr to ridge_cv
//' @return Min CV error
//' @noRd
// [[Rcpp::export]]
double ridge_cv_min(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_cv_min();
}

//' @title Get 1SE CV error
//'
//' @param ptr XPtr to ridge_cv
//' @return 1SE CV error
//' @noRd
// [[Rcpp::export]]
double ridge_cv_1se(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_cv_1se();
}

//' @title Get min index
//'
//' @param ptr XPtr to ridge_cv
//' @return Index of min CV error
//' @noRd
// [[Rcpp::export]]
int ridge_cv_index_min(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return static_cast<int>(ptr->get_index_min());
}

//' @title Get 1SE index
//'
//' @param ptr XPtr to ridge_cv
//' @return Index of 1SE CV error
//' @noRd
// [[Rcpp::export]]
int ridge_cv_index_1se(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return static_cast<int>(ptr->get_index_1se());
}

//' @title Get Lambdas
//'
//' @param ptr XPtr to ridge_cv
//' @return Vector of lambdas
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd ridge_cv_get_lambdas(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_lambdas();
}

//' @title Get CV Errors
//'
//' @param ptr XPtr to ridge_cv
//' @return Vector of CV errors
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd ridge_cv_get_cv_errors(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_cv_mse();
}

//' @title Get CV Standard Errors
//'
//' @param ptr XPtr to ridge_cv
//' @return Vector of CV standard errors
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd ridge_cv_get_cv_std(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_cv_sem();
}

//' @title Interpolation regime of the smallest training fold
//'
//' @param ptr XPtr to ridge_cv
//' @return TRUE when p >= n_train, so the lambda -> 0 end of the grid interpolates
//' @noRd
// [[Rcpp::export]]
bool ridge_cv_interpolates(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->is_interpolating();
}

//' @title Selection at a grid edge
//'
//' @param ptr XPtr to ridge_cv
//' @return TRUE when get_cv_min() or get_cv_1se() landed on the first or last grid point
//' @noRd
// [[Rcpp::export]]
bool ridge_cv_selection_at_grid_edge(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->is_selection_at_grid_edge();
}

// =================================================================================
// Elastic Net — coordinate-descent path (ElasticNet)
// =================================================================================

//' @title Create Elastic Net path
//' @return XPtr to enet_path
//' @noRd
// [[Rcpp::export]]
XPtr<enet_path> enet_create(bool low_memory, int n_threads) {
    // low_memory: the raw-X engine (no working copy of X; a memory-mapped X
    // is read in place), see ElasticNet(bool).
    // n_threads: the budget of the Eigen products of fit().
    auto* path = new enet_path(low_memory);
    path->set_num_threads(n_threads);
    return XPtr<enet_path>(path);
}

//' @title Fit Elastic Net over an auto-generated glmnet-style grid
//' @noRd
// [[Rcpp::export]]
void enet_fit(
    XPtr<enet_path> ptr, // NOLINT(performance-unnecessary-value-param)
    Rcpp::NumericMatrix X,
    const Eigen::VectorXd& y,
    double alpha,
    int n_lambda,
    double lambda_min_ratio,
    bool standardize,
    bool intercept,
    bool use_strong_rule,
    int max_iter,
    double tol
) {
    ptr->fit(const_map(X), y, alpha, n_lambda, lambda_min_ratio, standardize,
             intercept, use_strong_rule, max_iter, tol);
}

//' @title Fit Elastic Net on a MemoryMappedMatrix (zero-copy, read-only suffices)
//' @noRd
// [[Rcpp::export]]
void enet_fit_mmap(
    XPtr<enet_path> ptr,        // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr, // NOLINT(performance-unnecessary-value-param)
    const Eigen::VectorXd& y,
    double alpha,
    int n_lambda,
    double lambda_min_ratio,
    bool standardize,
    bool intercept,
    bool use_strong_rule,
    int max_iter,
    double tol
) {
    const MmapMatrixD& mmap = *mmap_ptr;   // const overload -> ConstMapType
    ptr->fit(mmap.get_map(), y, alpha, n_lambda, lambda_min_ratio, standardize,
             intercept, use_strong_rule, max_iter, tol);
}

//' @title Fit Elastic Net at an explicit lambda grid
//' @noRd
// [[Rcpp::export]]
void enet_fit_grid(
    XPtr<enet_path> ptr, // NOLINT(performance-unnecessary-value-param)
    Rcpp::NumericMatrix X,
    const Eigen::VectorXd& y,
    const Eigen::VectorXd& lambda_grid,
    double alpha,
    bool standardize,
    bool intercept,
    bool use_strong_rule,
    int max_iter,
    double tol
) {
    ptr->fit_grid(const_map(X), y, lambda_grid, alpha, standardize, intercept,
             use_strong_rule, max_iter, tol);
}

//' @title Fit Elastic Net at an explicit grid on a MemoryMappedMatrix (zero-copy)
//' @noRd
// [[Rcpp::export]]
void enet_fit_grid_mmap(
    XPtr<enet_path> ptr,        // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr, // NOLINT(performance-unnecessary-value-param)
    const Eigen::VectorXd& y,
    const Eigen::VectorXd& lambda_grid,
    double alpha,
    bool standardize,
    bool intercept,
    bool use_strong_rule,
    int max_iter,
    double tol
) {
    const MmapMatrixD& mmap = *mmap_ptr;
    ptr->fit_grid(mmap.get_map(), y, lambda_grid, alpha, standardize, intercept,
                  use_strong_rule, max_iter, tol);
}

//' @title Elastic Net coefficient path (p x n_lambda, original scale)
//' @noRd
// [[Rcpp::export]]
Eigen::MatrixXd enet_get_coef(
    XPtr<enet_path> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_coef();
}

//' @title Elastic Net intercepts per lambda
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd enet_get_intercepts(
    XPtr<enet_path> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_intercepts();
}

//' @title Elastic Net lambda grid (descending)
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd enet_get_lambdas(
    XPtr<enet_path> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_lambdas();
}

//' @title Elastic Net deviance-ratio path (glmnet %Dev)
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd enet_get_dev_ratio(
    XPtr<enet_path> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_dev_ratio();
}

//' @title Whether every lambda converged
//' @noRd
// [[Rcpp::export]]
bool enet_converged(
    XPtr<enet_path> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_converged();
}

//' @title Number of lambdas whose coordinate descent did not converge
//' @noRd
// [[Rcpp::export]]
int enet_n_nonconverged(
    XPtr<enet_path> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_num_nonconverged();
}

//' @title Predictions per lambda for new data
//' @noRd
// [[Rcpp::export]]
Eigen::MatrixXd enet_predict(
    XPtr<enet_path> ptr, // NOLINT(performance-unnecessary-value-param)
    Rcpp::NumericMatrix X_new
) {
    return ptr->predict(const_map(X_new));
}

//' @title Predictions per lambda for new data in a MemoryMappedMatrix (zero-copy)
//' @noRd
// [[Rcpp::export]]
Eigen::MatrixXd enet_predict_mmap(
    XPtr<enet_path> ptr,        // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr  // NOLINT(performance-unnecessary-value-param)
) {
    const MmapMatrixD& mmap = *mmap_ptr;
    return ptr->predict(mmap.get_map());
}

// =================================================================================
// Elastic Net CV — coordinate-descent per fold (ElasticNetCV)
// =================================================================================

//' @title Create Elastic Net CV
//' @return XPtr to enet_cv
//' @noRd
// [[Rcpp::export]]
XPtr<enet_cv> enet_cv_create(bool low_memory, int n_threads) {
    // n_threads: the budget of the Eigen products of fit() and the fold fits.
    auto* cv = new enet_cv(low_memory);
    cv->set_num_threads(n_threads);
    return XPtr<enet_cv>(cv);
}

//' @title Fit Elastic Net CV over a glmnet-style grid
//' @noRd
// [[Rcpp::export]]
void enet_cv_fit(
    XPtr<enet_cv> ptr, // NOLINT(performance-unnecessary-value-param)
    Rcpp::NumericMatrix X,
    const Eigen::VectorXd& y,
    double alpha,
    int n_folds,
    int n_lambda,
    double lambda_min_ratio,
    double seed,
    bool standardize,
    bool intercept,
    int max_iter,
    double tol
) {
    ptr->fit(const_map(X), y, alpha, n_folds, n_lambda, lambda_min_ratio,
             trex_r::checked_seed(seed, "ElasticNetCV: fit(): seed"), standardize, intercept, max_iter, tol);
}

//' @title Fit Elastic Net CV on a MemoryMappedMatrix (zero-copy, read-only suffices)
//' @noRd
// [[Rcpp::export]]
void enet_cv_fit_mmap(
    XPtr<enet_cv> ptr,          // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr, // NOLINT(performance-unnecessary-value-param)
    const Eigen::VectorXd& y,
    double alpha,
    int n_folds,
    int n_lambda,
    double lambda_min_ratio,
    double seed,
    bool standardize,
    bool intercept,
    int max_iter,
    double tol
) {
    const MmapMatrixD& mmap = *mmap_ptr;
    ptr->fit(mmap.get_map(), y, alpha, n_folds, n_lambda, lambda_min_ratio,
             trex_r::checked_seed(seed, "ElasticNetCV: fit(): seed"), standardize, intercept, max_iter, tol);
}

//' @title Elastic Net CV lambda.min
//' @noRd
// [[Rcpp::export]]
double enet_cv_min(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_cv_min();
}

//' @title Elastic Net CV lambda.1se
//' @noRd
// [[Rcpp::export]]
double enet_cv_1se(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_cv_1se();
}

//' @title Elastic Net CV index of lambda.min (0-based)
//' @noRd
// [[Rcpp::export]]
int enet_cv_index_min(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return static_cast<int>(ptr->get_index_min());
}

//' @title Elastic Net CV index of lambda.1se (0-based)
//' @noRd
// [[Rcpp::export]]
int enet_cv_index_1se(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return static_cast<int>(ptr->get_index_1se());
}

//' @title Elastic Net CV lambda grid (descending)
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd enet_cv_get_lambdas(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_lambdas();
}

//' @title Elastic Net CV mean MSE per lambda
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd enet_cv_get_cv_errors(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_cv_mse();
}

//' @title Elastic Net CV standard error per lambda
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd enet_cv_get_cv_std(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_cv_sem();
}

// =================================================================================
// SVD Solver
// =================================================================================

//' @title Compute SVD
//'
//' @description Computes the top-M SVD of a matrix, dispatching between direct,
//'   Gram, and randomized paths based on matrix shape.
//'
//' @param X Numeric matrix (n x p).
//' @param M Integer, number of singular components to compute.
//'
//' @return Named list with elements \code{U} (n x M), \code{S} (M),
//'   and \code{V} (p x M).
//' @noRd
// [[Rcpp::export]]
Rcpp::List svd_compute(Rcpp::NumericMatrix X, int M,
                       double min_dim_thresh, double block_size, int n_threads) {
    // Dispatch thresholds: a lower min_dim_thresh selects the
    // randomized, block-wise (no copy) path for smaller designs.
    // n_threads: the budget of the Eigen products.
    SVD solver{static_cast<Eigen::Index>(min_dim_thresh), static_cast<Eigen::Index>(block_size),
                     n_threads};
    SVDResult res = solver.compute(const_map(X), static_cast<Eigen::Index>(M));
    return Rcpp::List::create(
        Rcpp::Named("U") = res.U,
        Rcpp::Named("S") = res.S,
        Rcpp::Named("V") = res.V
    );
}

//' @title Compute SVD of a MemoryMappedMatrix (zero-copy, read-only suffices)
//' @noRd
// [[Rcpp::export]]
Rcpp::List svd_compute_mmap(
    XPtr<MmapMatrixD> mmap_ptr, // NOLINT(performance-unnecessary-value-param)
    int M,
    double min_dim_thresh,
    double block_size,
    int n_threads
) {
    const MmapMatrixD& mmap = *mmap_ptr;
    SVD solver{static_cast<Eigen::Index>(min_dim_thresh), static_cast<Eigen::Index>(block_size),
                     n_threads};
    SVDResult res = solver.compute(mmap.get_map(), static_cast<Eigen::Index>(M));
    return Rcpp::List::create(
        Rcpp::Named("U") = res.U,
        Rcpp::Named("S") = res.S,
        Rcpp::Named("V") = res.V
    );
}


// =================================================================================
// PCA
// =================================================================================

namespace {

/** @brief The values of a PCAResult as a named list. */
Rcpp::List pca_result_list(const PCAResult& res) {
    return Rcpp::List::create(
        Rcpp::Named("Z")                  = res.Z,
        Rcpp::Named("V")                  = res.V,
        Rcpp::Named("explained_variance") = res.explained_variance
    );
}

/** @brief Give the counts of the tokens in a protection slot back at once. */
void pca_release_held(SEXP held) {
    if (TYPEOF(held) == VECSXP) {
        for (R_xlen_t i = 0; i < Rf_xlength(held); ++i) {
            release_if_token(VECTOR_ELT(held, i));
        }
        return;
    }
    release_if_token(held);
}

/**
 * @brief Run a fit and put its matrix into the protection slot of the PCA object.
 *
 * @details The object keeps a pointer into the matrix of its fit until restore(), a later fit
 *          or its end, so the slot protects that matrix. A fit gives the matrix of an earlier
 *          fit back, which leaves the slot then. After a fit that failed the object may hold
 *          either matrix, so the slot keeps both.
 *
 * @param ptr  The PCA object.
 * @param held The matrix of the fit, or the token of a memory-mapped matrix.
 * @param fit  The call of the fit, which returns the PCAResult.
 */
template <typename Fit>
Rcpp::List pca_fit_held(SEXP ptr, const Rcpp::RObject& held, Fit&& fit) {
    Rcpp::Shield<SEXP> earlier(R_ExternalPtrProtected(ptr));
    PCAResult res;
    try {
        res = fit();
    } catch (...) {
        Rcpp::List both = Rcpp::List::create(static_cast<SEXP>(earlier), held);
        R_SetExternalPtrProtected(ptr, both);
        throw;
    }
    R_SetExternalPtrProtected(ptr, held);
    pca_release_held(earlier);
    return pca_result_list(res);
}

} // namespace

//' @title Create a PCA object
//'
//' @description Constructs a PCA instance with its settings. The data arrive in
//'   \code{pca_fit()}.
//'
//' @param center Logical, whether fit() centers X in-place.
//' @param normalize Logical, whether fit() scales the columns of X in-place.
//' @param n_threads Integer, the budget of the Eigen products of fit() and transform().
//'
//' @return XPtr to a PCA instance.
//' @noRd
// [[Rcpp::export]]
Rcpp::XPtr<PCA> pca_create(
    bool center,
    bool normalize,
    int n_threads
) {
    return writer_xptr<PCA>(new PCA(center, normalize, n_threads), R_NilValue);
}

//' @title Fit PCA
//'
//' @description Centers and normalizes \code{X} in-place and fits the top \code{M}
//'   components. The matrix of an earlier fit is given back first.
//'
//' @param ptr XPtr to PCA.
//' @param X Numeric matrix (n x p). Modified in-place when center/normalize.
//' @param M Integer number of principal components.
//'
//' @return Named list with \code{Z} (n x M scores), \code{V} (p x M loadings),
//'   and \code{explained_variance} (M-vector).
//' @noRd
// [[Rcpp::export]]
Rcpp::List pca_fit(
    Rcpp::XPtr<PCA> ptr, // NOLINT(performance-unnecessary-value-param)
    Rcpp::NumericMatrix X,
    int M
) {
    // Zero-copy view over the R buffer (X is REALSXP by contract). The object keeps a raw
    // pointer into it, and the protection slot pins X from the fit on.
    Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
    return pca_fit_held(ptr, Rcpp::RObject(X), [&] {
        return ptr->fit(X_map, static_cast<Eigen::Index>(M));
    });
}

//' @title Fit PCA on a MemoryMappedMatrix (zero-copy)
//'
//' @description A file opened in "READ_WRITE" mode is centered and normalized IN THE FILE,
//'   and \code{pca_restore()} undoes it. A file opened in "READ_ONLY" mode is fitted without
//'   a write, which requires center and normalize off.
//' @noRd
// [[Rcpp::export]]
Rcpp::List pca_fit_mmap(
    Rcpp::XPtr<PCA> ptr,         // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr,  // NOLINT(performance-unnecessary-value-param)
    int M
) {
    const bool read_only = mmap_ptr->mode() == trex::utils::memmap::AccessMode::READ_ONLY;
    return pca_fit_held(ptr, hold_mmap(mmap_ptr), [&] {
        if (read_only) {
            const MmapMatrixD& reader = *mmap_ptr;
            return ptr->fit_read_only(reader.get_map(), static_cast<Eigen::Index>(M));
        }
        auto X_map = mmap_ptr->get_map();   // mutable map over the file
        return ptr->fit(X_map, static_cast<Eigen::Index>(M));
    });
}

//' @title Restore X after PCA centering/normalization
//'
//' @param ptr XPtr to PCA. The object knows the matrix of its fit.
//' @noRd
// [[Rcpp::export]]
void pca_restore(
    Rcpp::XPtr<PCA> ptr // NOLINT(performance-unnecessary-value-param)
) {
    ptr->restore();
}

//' @title Transform new data with fitted PCA
//'
//' @param ptr XPtr to PCA.
//' @param X_new Numeric matrix (n_new x p).
//'
//' @return Score matrix (n_new x M).
//' @noRd
// [[Rcpp::export]]
Eigen::MatrixXd pca_transform(
    Rcpp::XPtr<PCA> ptr, // NOLINT(performance-unnecessary-value-param)
    Rcpp::NumericMatrix X_new
) {
    return ptr->transform(const_map(X_new));
}

//' @title Transform new data in a MemoryMappedMatrix with a fitted PCA (zero-copy)
//' @noRd
// [[Rcpp::export]]
Eigen::MatrixXd pca_transform_mmap(
    Rcpp::XPtr<PCA> ptr,        // NOLINT(performance-unnecessary-value-param)
    XPtr<MmapMatrixD> mmap_ptr  // NOLINT(performance-unnecessary-value-param)
) {
    const MmapMatrixD& mmap = *mmap_ptr;
    return ptr->transform(mmap.get_map());
}

//' @title Get PCA column means
//'
//' @param ptr XPtr to PCA.
//' @return Vector of column means (zero-vector when center = FALSE).
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd pca_get_means(
    Rcpp::XPtr<PCA> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_means().transpose();
}

//' @title Get PCA column norms
//'
//' @param ptr XPtr to PCA.
//' @return Vector of column scaling factors (ones when normalize = FALSE).
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd pca_get_norms(
    Rcpp::XPtr<PCA> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_norms().transpose();
}

//' @title Get PCA loadings
//'
//' @param ptr XPtr to PCA.
//' @return Loading matrix (p x M).
//' @noRd
// [[Rcpp::export]]
Eigen::MatrixXd pca_get_loadings(
    Rcpp::XPtr<PCA> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_loadings();
}

//' @title Get PCA explained variance
//'
//' @param ptr XPtr to PCA.
//' @return Numeric vector of explained variance per component.
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd pca_get_explained_variance(
    Rcpp::XPtr<PCA> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_explained_variance();
}


// =================================================================================
// Ridge Regression (standalone solver)
// =================================================================================

//' @title Solve Ridge Regression
//'
//' @description Solves \eqn{\min \|y - X\beta\|^2 + \lambda\|\beta\|^2} for a
//'   single regularization value, dispatching between primal (n >= p) and dual
//'   (n < p) Cholesky solvers automatically.
//'
//' @param X Numeric matrix (n x p).
//' @param y Numeric response vector (n).
//' @param lambda Non-negative regularization parameter.
//'
//' @return Coefficient vector of length p.
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd ridge_solve(
    Rcpp::NumericMatrix X,
    const Eigen::VectorXd& y,
    double lambda,
    int n_threads
) {
    return Ridge::solve(const_map(X), y, lambda, n_threads);
}

//' @title Solve Ridge Regression on a MemoryMappedMatrix (zero-copy, read-only suffices)
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd ridge_solve_mmap(
    XPtr<MmapMatrixD> mmap_ptr, // NOLINT(performance-unnecessary-value-param)
    const Eigen::VectorXd& y,
    double lambda,
    int n_threads
) {
    const MmapMatrixD& mmap = *mmap_ptr;
    return Ridge::solve(mmap.get_map(), y, lambda, n_threads);
}


// ========================================================================================
// Thread budgets, memory modes and the flags of the elastic-net CV
// ========================================================================================

//' @title Thread budget of a ZScoreScaler
//' @noRd
// [[Rcpp::export]]
int zscore_scaler_get_num_threads(
    XPtr<ZScoreScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_num_threads();
}

//' @title Set the thread budget of a ZScoreScaler
//' @noRd
// [[Rcpp::export]]
void zscore_scaler_set_num_threads(
    XPtr<ZScoreScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    int n_threads
) {
    ptr->set_num_threads(n_threads);
}

//' @title Thread budget of a LpNormScaler
//' @noRd
// [[Rcpp::export]]
int lpnorm_scaler_get_num_threads(
    XPtr<LpNormScaler> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_num_threads();
}

//' @title Set the thread budget of a LpNormScaler
//' @noRd
// [[Rcpp::export]]
void lpnorm_scaler_set_num_threads(
    XPtr<LpNormScaler> ptr, // NOLINT(performance-unnecessary-value-param)
    int n_threads
) {
    ptr->set_num_threads(n_threads);
}

//' @title Thread budget of a RidgeCV
//' @noRd
// [[Rcpp::export]]
int ridge_cv_get_num_threads(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_num_threads();
}

//' @title Set the thread budget of a RidgeCV
//' @noRd
// [[Rcpp::export]]
void ridge_cv_set_num_threads(
    XPtr<ridge_cv> ptr, // NOLINT(performance-unnecessary-value-param)
    int n_threads
) {
    ptr->set_num_threads(n_threads);
}

//' @title Thread budget of a ElasticNet
//' @noRd
// [[Rcpp::export]]
int enet_get_num_threads(
    XPtr<enet_path> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_num_threads();
}

//' @title Set the thread budget of a ElasticNet
//' @noRd
// [[Rcpp::export]]
void enet_set_num_threads(
    XPtr<enet_path> ptr, // NOLINT(performance-unnecessary-value-param)
    int n_threads
) {
    ptr->set_num_threads(n_threads);
}

//' @title Thread budget of a ElasticNetCV
//' @noRd
// [[Rcpp::export]]
int enet_cv_get_num_threads(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_num_threads();
}

//' @title Set the thread budget of a ElasticNetCV
//' @noRd
// [[Rcpp::export]]
void enet_cv_set_num_threads(
    XPtr<enet_cv> ptr, // NOLINT(performance-unnecessary-value-param)
    int n_threads
) {
    ptr->set_num_threads(n_threads);
}

//' @title Thread budget of a PCA
//' @noRd
// [[Rcpp::export]]
int pca_get_num_threads(
    XPtr<PCA> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->get_num_threads();
}

//' @title Set the thread budget of a PCA
//' @noRd
// [[Rcpp::export]]
void pca_set_num_threads(
    XPtr<PCA> ptr, // NOLINT(performance-unnecessary-value-param)
    int n_threads
) {
    ptr->set_num_threads(n_threads);
}

//' @title Low-memory mode of a RidgeCV
//' @noRd
// [[Rcpp::export]]
bool ridge_cv_is_low_memory(
    XPtr<ridge_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->is_low_memory();
}

//' @title Set the low-memory mode of a RidgeCV
//' @noRd
// [[Rcpp::export]]
void ridge_cv_set_low_memory(
    XPtr<ridge_cv> ptr, // NOLINT(performance-unnecessary-value-param)
    bool low_memory
) {
    ptr->set_low_memory(low_memory);
}

//' @title Low-memory mode of a ElasticNet
//' @noRd
// [[Rcpp::export]]
bool enet_is_low_memory(
    XPtr<enet_path> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->is_low_memory();
}

//' @title Set the low-memory mode of a ElasticNet
//' @noRd
// [[Rcpp::export]]
void enet_set_low_memory(
    XPtr<enet_path> ptr, // NOLINT(performance-unnecessary-value-param)
    bool low_memory
) {
    ptr->set_low_memory(low_memory);
}

//' @title Low-memory mode of a ElasticNetCV
//' @noRd
// [[Rcpp::export]]
bool enet_cv_is_low_memory(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->is_low_memory();
}

//' @title Set the low-memory mode of a ElasticNetCV
//' @noRd
// [[Rcpp::export]]
void enet_cv_set_low_memory(
    XPtr<enet_cv> ptr, // NOLINT(performance-unnecessary-value-param)
    bool low_memory
) {
    ptr->set_low_memory(low_memory);
}

//' @title Whether the deviance rules truncated the grid of an ElasticNetCV
//' @noRd
// [[Rcpp::export]]
bool enet_cv_is_grid_truncated(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->is_grid_truncated();
}

//' @title Whether a pick of an ElasticNetCV is the first or the last grid point
//' @noRd
// [[Rcpp::export]]
bool enet_cv_is_selection_at_grid_edge(
    XPtr<enet_cv> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->is_selection_at_grid_edge();
}
