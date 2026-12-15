"""
Machine learning methods
"""
from __future__ import annotations
import numpy
import numpy.typing
import typing
from . import clustering
__all__: list[str] = ['ElasticNet', 'ElasticNetCV', 'L1', 'L2', 'LpNormScaler', 'NormType', 'PCA', 'PCAResult', 'Ridge', 'RidgeCV', 'SVD', 'SVDResult', 'ZScoreScaler', 'clustering']
class ElasticNet:
    """
    Elastic-net coordinate-descent path (glmnet-equivalent).

    References
    ----------
    H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R.
      Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,
      doi: 10.1111/j.1467-9868.2005.00503.x.
    J. Friedman, T. Hastie, and R. Tibshirani, "Regularization paths for generalized linear
      models via coordinate descent," J. Stat. Softw., vol. 33, no. 1, pp. 1–22, 2010,
      doi: 10.18637/jss.v033.i01.
    """
    def __init__(self, low_memory: bool = False, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        low_memory=False (default): the coordinate descent runs on a centered and standardized working copy of X (one n x p matrix while fitting). low_memory=True: it runs on X itself through the caller's view (a MemoryMappedMatrix.to_numpy() view included) with no allocation of the size of X; same estimator and grid, the two engines agree to rounding (about 1e-12 in the coefficients). n_threads: the thread budget of the fit's matrix products (None: the library's default budget, utils.get_num_threads(), initially 1).
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def fit(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0, n_lambda: typing.SupportsInt | typing.SupportsIndex = 100, lambda_min_ratio: typing.SupportsFloat | typing.SupportsIndex = -1.0, standardize: bool = True, intercept: bool = True, use_strong_rule: bool = False, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> ElasticNet:
        """
        Fit the EN path over an auto-generated glmnet-style lambda grid (alpha: 1 = lasso, 0 = ridge). The matrix is read without a copy and must be a float64 array in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.
        """
    def fit_grid(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], lambda_grid: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0, standardize: bool = True, intercept: bool = True, use_strong_rule: bool = False, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> ElasticNet:
        """
        Fit the EN path at an explicit lambda grid (sorted descending internally); use to evaluate at exactly glmnet's lambda sequence. The matrix is read without a copy and must be a float64 array in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.
        """
    def get_coef(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Coefficient path in original predictor scale (p x n_lambda).
        """
    def get_converged(self) -> bool:
        """
        True if every lambda reached the convergence tolerance.
        """
    def get_dev_ratio(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Fraction of null deviance explained per fitted lambda (glmnet %Dev).
        """
    def get_intercepts(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Intercept per lambda (zero if intercept=False).
        """
    def get_lambdas(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Lambda grid used (descending).
        """
    def get_num_nonconverged(self) -> int:
        """
        Number of lambda points that hit max_iter without converging.
        """
    def get_num_threads(self) -> int:
        """
        The thread budget of the fit's matrix products.
        """
    def is_low_memory(self) -> bool:
        """
        Whether the raw-X (no working copy) engine is selected.
        """
    def predict(self, X_new: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Predictions per lambda: (X_new @ coef) + intercept. The matrix is read without a copy and must be a float64 array in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.
        """
    def set_low_memory(self, low_memory: bool) -> None:
        """
        Switch the engine; takes effect at the next fit().
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the fit's matrix products (>= 1).
        """
class ElasticNetCV:
    """
    K-fold cross-validated elastic net (coordinate-descent per fold).

    References
    ----------
    H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R.
      Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,
      doi: 10.1111/j.1467-9868.2005.00503.x.
    J. Friedman, T. Hastie, and R. Tibshirani, "Regularization paths for generalized linear
      models via coordinate descent," J. Stat. Softw., vol. 33, no. 1, pp. 1–22, 2010,
      doi: 10.18637/jss.v033.i01.
    R. Tibshirani, J. Bien, J. Friedman, T. Hastie, N. Simon, J. Taylor, and R. J.
      Tibshirani, "Strong rules for discarding predictors in lasso-type problems," J. R.
      Stat. Soc. Ser. B Stat. Methodol., vol. 74, no. 2, pp. 245–266, 2012,
      doi: 10.1111/j.1467-9868.2011.01004.x.
    L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, Classification and regression
      trees. Wadsworth, Belmont, CA, 1984.
    """
    def __init__(self, low_memory: bool = False, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        low_memory=True runs the full-data fit and every fold on X itself with a 0/1 training mask (no allocation of the size of X); see ElasticNet. n_threads: the thread budget (None: the library's default budget, utils.get_num_threads(), initially 1). The fit and its folds run their products at one Eigen thread, so the numbers are the same for every budget.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def fit(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], alpha: typing.SupportsFloat | typing.SupportsIndex = 0.0, n_folds: typing.SupportsInt | typing.SupportsIndex = 10, n_lambda: typing.SupportsInt | typing.SupportsIndex = 100, lambda_min_ratio: typing.SupportsFloat | typing.SupportsIndex = -1.0, seed: typing.SupportsInt | typing.SupportsIndex = 0, standardize: bool = True, intercept: bool = True, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> ElasticNetCV:
        """
        Fit K-fold CV over a glmnet-style EN grid (alpha: 1 = lasso, 0 = ridge). The matrix is read without a copy and must be a float64 array in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.
        """
    def get_cv_1se(self) -> float:
        """
        Largest lambda within 1 SE of the min, on the scale of get_cv_min().
        """
    def get_cv_min(self) -> float:
        """
        lambda minimizing mean CV MSE, on the scale of glmnet. At alpha = 0 the same holds as for RidgeCV: it is not the lambda2 of a T-Rex selector, and T-Rex+GVS multiplies the pick of its rule by p / 2 to get its lambda2, and by n - 1 as well under ScalingMode.ZSCORE.
        """
    def get_cv_mse(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Mean CV MSE per lambda.
        """
    def get_cv_sem(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Standard error of the CV MSE per lambda.
        """
    def get_index_1se(self) -> int:
        """
        0-based index of lambda.1se.
        """
    def get_index_min(self) -> int:
        """
        0-based index of lambda.min.
        """
    def get_lambdas(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Lambda grid used (descending).
        """
    def get_num_threads(self) -> int:
        """
        The thread budget that set_num_threads() stored.
        """
    def is_grid_truncated(self) -> bool:
        """
        Whether the deviance rules stopped the path before the requested n_lambda.
        """
    def is_low_memory(self) -> bool:
        """
        Whether the raw-X engine is selected.
        """
    def is_selection_at_grid_edge(self) -> bool:
        """
        Whether lambda.min or lambda.1se sits on the first or last grid point.
        """
    def set_low_memory(self, low_memory: bool) -> None:
        """
        Switch the engine; takes effect at the next fit().
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget (>= 1). The fit and its folds run at one Eigen thread, so the budget changes nothing.
        """
class LpNormScaler:
    """
    Column normalization: center subtracts the column mean, scale divides by the L1 or the
    L2 norm of the column.

    A column whose scale statistic lies below thresh of fit() (an absolute bound, 1e-12
    unless given) keeps the scale 1: it is centered and not divided, and
    get_dropped_indices() names it. PCA and RidgeCV keep a constant column by rules of
    their own, which their classes describe.
    """
    def __init__(self, norm_type: NormType = ..., center: bool = True, scale: bool = True, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        n_threads: the thread budget of the column passes (None: the library's default budget, utils.get_num_threads(), initially 1).
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def fit(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], thresh: typing.SupportsFloat | typing.SupportsIndex = 1e-12) -> LpNormScaler:
        """
        Compute the centers and the norms of the columns of X and return the scaler. The matrix is read without a copy and must be a float64 array in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.
        """
    def fit_transform(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], thresh: typing.SupportsFloat | typing.SupportsIndex = 1e-12) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Fit on X, then return a normalized copy (any memory order; X unchanged).
        """
    def fit_transform_inplace(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], thresh: typing.SupportsFloat | typing.SupportsIndex = 1e-12) -> LpNormScaler:
        """
        Fit on X, then scale it in place, and return the scaler. X is a writeable Fortran-ordered float64 array.
        """
    def get_center(self) -> bool:
        """
        Whether the columns are centered.
        """
    def get_centers(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        The centers of the columns (zeros if center is off). Raises RuntimeError before fit().
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Indices of the degenerate columns, counted from 0 (empty if none): the columns whose scale statistic lies below thresh of fit(). Raises RuntimeError before fit().
        """
    def get_norm_type(self) -> NormType:
        """
        The norm of the scaler, NormType.L1 or NormType.L2.
        """
    def get_num_threads(self) -> int:
        """
        The thread budget of the column passes.
        """
    def get_scale(self) -> bool:
        """
        Whether the columns are scaled.
        """
    def get_scales(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        The norms of the columns (ones if scale is off). Raises RuntimeError before fit().
        """
    def inverse_transform(self, X_scaled: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Return a denormalized copy of X_scaled (any memory order; input unchanged).
        """
    def inverse_transform_inplace(self, X_scaled: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Undo the scaling in place: x = x' * scale + center. X_scaled is a writeable Fortran-ordered float64 array, as transform_inplace() left it.
        """
    def is_fitted(self) -> bool:
        """
        Whether the scaler has been fitted.
        """
    def load(self, filename: str) -> None:
        """
        Load the state of a scaler from a binary file. Raises RuntimeError if the file cannot be opened,
        holds another type of scaler or holds a scaler that is not fitted.
        """
    def save(self, filename: str) -> None:
        """
        Save the state of the scaler to a binary file. Raises RuntimeError if the file cannot be opened.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the column passes (>= 1).
        """
    def transform(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Return a normalized copy of X (any memory order accepted; X unchanged).
        """
    def transform_inplace(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Scale X in place: x' = (x - center) / scale. X is a writeable Fortran-ordered float64 array, and no copy is made.
        """
class NormType:
    """
    Norm of LpNormScaler.

    Members:

      L1 : Sum of the absolute values.

      L2 : Euclidean norm.
    """
    L1: typing.ClassVar[NormType]  # value = <NormType.L1: 0>
    L2: typing.ClassVar[NormType]  # value = <NormType.L2: 1>
    __members__: typing.ClassVar[dict[str, NormType]]  # value = {'L1': <NormType.L1: 0>, 'L2': <NormType.L2: 1>}
    @typing.overload
    def __eq__(self, other: NormType) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: NormType) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class PCA:
    """
    Principal component analysis by a truncated SVD. The constructor takes the settings,
    and fit(X, M) takes the data. fit() centers and normalizes a writable X in place, and
    restore() or the end of the object gives X back.

    With normalize=True a column whose L2 norm after centering lies below 1e-10 keeps the
    norm 1, so it is not divided. The bound is absolute and fixed, and no method names such
    a column. The scalers take their bound from the caller and name the columns.

    References
    ----------
    G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.
    """
    def __init__(self, center: bool = True, normalize: bool = True, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        n_threads: the thread budget of the matrix products of fit() and transform() (None: the library's default budget, utils.get_num_threads(), initially 1).
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @typing.overload
    def fit(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], M: typing.SupportsInt | typing.SupportsIndex) -> PCAResult:
        """
        Fit the top M components of X (n x p, float64, Fortran order). A writable X is centered
        and normalized in place and stays so until restore() or the end of the object. A second
        fit() gives the matrix of the first one back and fits the new data.
        """
    @typing.overload
    def fit(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], M: typing.SupportsInt | typing.SupportsIndex) -> PCAResult:
        """
        A read-only X, such as a memory-mapped array opened for reading, is fitted without a
        write. It requires center=False and normalize=False, and restore() has nothing to undo.
        """
    def get_explained_variance(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Explained variance of each component, the eigenvalues of the sample covariance. Raises
        RuntimeError before fit().
        """
    def get_loadings(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Principal component loadings (p x M), the right singular vectors. Raises RuntimeError before
        fit().
        """
    def get_means(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[1, n]"]:
        """
        Column means of the fitted X (zeros when center is off). Raises RuntimeError before the data
        were preprocessed.
        """
    def get_norms(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[1, n]"]:
        """
        Column L2 norms of the fitted X (ones when normalize is off). Raises RuntimeError before the
        data were preprocessed.
        """
    def get_num_threads(self) -> int:
        """
        The thread budget of the matrix products.
        """
    def get_scores(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Principal component scores of the fitted X (n x M), the Z of the result of fit().
        """
    def restore(self) -> None:
        """
        Give X back by undoing the in-place preprocessing of fit(). A second call does nothing,
        and so does a call before fit() or after the fit of a read-only X.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of fit() and transform() (>= 1).
        """
    def transform(self, X_new: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Scores of new rows (m x p) under the means, norms and loadings of the fit. The matrix is read without a copy and must be a float64 array in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.
        """
class PCAResult:
    """
    Result of PCA.fit(): the scores Z (n x M), the loadings V (p x M) and explained_variance (M).
    """
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def V(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Loadings (p x M), read-only.
        """
    @property
    def Z(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Scores (n x M), read-only.
        """
    @property
    def explained_variance(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Explained variance of each component (M), read-only.
        """
class Ridge:
    """
    Solves ridge regression for a single lambda value.

    References
    ----------
    A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal
      problems," Technometrics, vol. 42, no. 1, pp. 80–86, 2000,
      doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970 article in the Special 40th
      Anniversary Issue).
    """
    @staticmethod
    def solve(X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], lambda_: typing.SupportsFloat | typing.SupportsIndex, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        n_threads: the thread budget of the matrix products (None: the library's default budget, utils.get_num_threads(), initially 1). The matrix is read without a copy and must be a float64 array in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.
        """
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
class RidgeCV:
    """
    K-fold cross-validated ridge regression (SVD path per fold).

    A column whose L2 norm after centering lies below 1e-10 times the largest column norm
    keeps the scale 1, on the full data and in every fold, so it is centered and not
    divided. The bound is relative and fixed, and no method names such a column. The
    scalers take an absolute bound from the caller and name the columns.

    References
    ----------
    A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal
      problems," Technometrics, vol. 42, no. 1, pp. 80–86, 2000,
      doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970 article in the Special 40th
      Anniversary Issue).
    G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.
    """
    def __init__(self, low_memory: bool = False, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        low_memory=True: the dual (kernel) fold engine — n x n kernels accumulated from column blocks of X read in place, no p-dimensional coefficients; same estimator, grid and rank rule, agreement to numerical precision; memory O(n^2) instead of O(n p), the route for p >> n. n_threads: the thread budget (None: the library's default budget, utils.get_num_threads(), initially 1). A fit runs its products at one Eigen thread, so its numbers are the same for every budget.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def fit(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], n_folds: typing.SupportsInt | typing.SupportsIndex = 10, n_lambda: typing.SupportsInt | typing.SupportsIndex = 100, lambda_ratio: typing.SupportsFloat | typing.SupportsIndex = 1000.0, seed: typing.SupportsInt | typing.SupportsIndex = 0) -> RidgeCV:
        """
        Fit K-fold CV over a log-spaced ridge grid. The matrix is read without a copy and must be a float64 array in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.
        """
    def get_cv_1se(self) -> float:
        """
        Largest lambda within 1 SE of the min, on the scale of get_cv_min().
        """
    def get_cv_min(self) -> float:
        """
        lambda minimizing mean CV MSE, on the scale of the grid of get_lambdas(). It is not the lambda2 of a T-Rex selector: T-Rex+GVS multiplies the pick of its rule by p / 2 to get its lambda2, and by n - 1 as well under ScalingMode.ZSCORE.
        """
    def get_cv_mse(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Mean CV MSE per lambda.
        """
    def get_cv_sem(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Standard error of the CV MSE per lambda.
        """
    def get_index_1se(self) -> int:
        """
        0-based index of lambda.1se.
        """
    def get_index_min(self) -> int:
        """
        0-based index of lambda.min.
        """
    def get_lambdas(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Lambda grid used (ascending).
        """
    def get_num_threads(self) -> int:
        """
        The thread budget that set_num_threads() stored.
        """
    def is_interpolating(self) -> bool:
        """
        Whether the smallest training fold has p >= n_train, so the lambda -> 0 end of the grid interpolates.
        """
    def is_low_memory(self) -> bool:
        """
        Whether the kernel fold engine is selected.
        """
    def is_selection_at_grid_edge(self) -> bool:
        """
        Whether lambda.min or lambda.1se sits on the first or last grid point.
        """
    def set_low_memory(self, low_memory: bool) -> None:
        """
        Switch the fold engine; takes effect at the next fit().
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget (>= 1). A fit runs at one Eigen thread, so the budget changes nothing.
        """
class SVD:
    """
    Computes the top-M truncated SVD of a matrix.

    References
    ----------
    G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.
    """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, min_dim_thresh: typing.SupportsInt | typing.SupportsIndex = 10000, block_size: typing.SupportsInt | typing.SupportsIndex = 1024, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        n_threads: the thread budget of the matrix products (None: the library's default budget, utils.get_num_threads(), initially 1). Dispatch thresholds: the direct Jacobi path copies X and computes every singular triplet; when min(n, p) exceeds min_dim_thresh and M < min(n, p) / 10 the randomized path runs two block-wise passes over X (no copy; the route for a memory-mapped X), and p > 2n always takes the Gram path. Lowering min_dim_thresh selects the randomized path for smaller designs; block_size is the column block of the block-wise passes.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def compute(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], M: typing.SupportsInt | typing.SupportsIndex) -> SVDResult:
        """
        The top M singular triplets of X, as an SVDResult. The matrix is read without a copy and must be a float64 array in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.
        """
    def get_num_threads(self) -> int:
        """
        The thread budget of the matrix products.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the matrix products (>= 1).
        """
class SVDResult:
    """
    Truncated SVD of a matrix, the result of SVD.compute(): U (n x M), S (M) and V (p x M).
    """
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def S(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Singular values (M), read-only.
        """
    @property
    def U(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Left singular vectors (n x M), read-only.
        """
    @property
    def V(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Right singular vectors (p x M), read-only.
        """
class ZScoreScaler:
    """
    Column standardization: center subtracts the column mean, scale divides by the
    Bessel-corrected standard deviation (around 0 when center is off).

    A column whose scale statistic lies below thresh of fit() (an absolute bound, 1e-12
    unless given) keeps the scale 1: it is centered and not divided, and
    get_dropped_indices() names it. PCA and RidgeCV keep a constant column by rules of
    their own, which their classes describe.
    """
    def __init__(self, center: bool = True, scale: bool = True, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        n_threads: the thread budget of the column passes (None: the library's default budget, utils.get_num_threads(), initially 1).
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def fit(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], thresh: typing.SupportsFloat | typing.SupportsIndex = 1e-12) -> ZScoreScaler:
        """
        Compute the centers and the scales of the columns of X and return the scaler. The matrix is read without a copy and must be a float64 array in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.
        """
    def fit_transform(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], thresh: typing.SupportsFloat | typing.SupportsIndex = 1e-12) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Fit on X, then return a scaled copy (any memory order; X unchanged).
        """
    def fit_transform_inplace(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], thresh: typing.SupportsFloat | typing.SupportsIndex = 1e-12) -> ZScoreScaler:
        """
        Fit on X, then scale it in place, and return the scaler. X is a writeable Fortran-ordered float64 array.
        """
    def get_center(self) -> bool:
        """
        Whether the columns are centered.
        """
    def get_centers(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        The centers of the columns (zeros if center is off). Raises RuntimeError before fit().
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Indices of the degenerate columns, counted from 0 (empty if none): the columns whose scale statistic lies below thresh of fit(). Raises RuntimeError before fit().
        """
    def get_num_threads(self) -> int:
        """
        The thread budget of the column passes.
        """
    def get_scale(self) -> bool:
        """
        Whether the columns are scaled.
        """
    def get_scales(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        The scale factors of the columns (ones if scale is off). Raises RuntimeError before fit().
        """
    def inverse_transform(self, X_scaled: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Return an unscaled copy of X_scaled (any memory order; input unchanged).
        """
    def inverse_transform_inplace(self, X_scaled: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Undo the scaling in place: x = x' * scale + center. X_scaled is a writeable Fortran-ordered float64 array, as transform_inplace() left it.
        """
    def is_fitted(self) -> bool:
        """
        Whether the scaler has been fitted.
        """
    def load(self, filename: str) -> None:
        """
        Load the state of a scaler from a binary file. Raises RuntimeError if the file cannot be opened,
        holds another type of scaler or holds a scaler that is not fitted.
        """
    def save(self, filename: str) -> None:
        """
        Save the state of the scaler to a binary file. Raises RuntimeError if the file cannot be opened.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the column passes (>= 1).
        """
    def transform(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Return a scaled copy of X (any memory order accepted; X unchanged).
        """
    def transform_inplace(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Scale X in place: x' = (x - center) / scale. X is a writeable Fortran-ordered float64 array, and no copy is made.
        """
L1: NormType  # value = <NormType.L1: 0>
L2: NormType  # value = <NormType.L2: 1>
