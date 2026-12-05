"""
LARS-based T-Solvers
"""
from __future__ import annotations
import numpy
import numpy.typing
import trexselector._core.tsolvers.ad
import typing
__all__: list[str] = ['TSolverENET', 'TSolverENETAug', 'TSolverIENET', 'TSolverIENETAug', 'TSolverLARS', 'TSolverLASSO', 'TSolverStagewise', 'TSolverStepwise', 'TSolverTIKNET']
class TSolverENET:
    """
    Terminating elastic net (T-ENET) solver, computed along the native LARS-EN path. The penalty
    is the L1 norm plus ``lambda2`` times the squared L2 norm, and ``lambda2 = 0`` gives the T-LASSO
    path. ``get_residuals()`` returns the residual of the augmented problem, n + p + L values with
    the observations first, where the other solvers return n values.

    References
    ----------
    H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R.
      Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,
      doi: 10.1111/j.1467-9868.2005.00503.x.
    B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann.
      Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X, D and y; every other input comes from `options` (TSolverOptions). Reads options.lambda2, the secondary L2 penalty (default 0: the lasso path).

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers; a solver resumed with load() is a reader that expects the buffers in the saved state. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], D: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Executes the underlying algorithmic solve mechanics up to constraint `T_stop`. Pass 0 or -1 to calculate the full sequential path.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get indices of active dummy variables at the current step.
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get indices of active predictor (non-dummy) variables at the current step.
        """
    def get_actives(self) -> list[int]:
        """
        Get indices of variables that are active at the current step.
        """
    def get_alpha(self) -> float:
        """
        Get the Elastic Net mixing parameter alpha implied by lambda2.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Retrieves the active regression coefficients (Beta) for a specific step.
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Retrieves a historical path history block containing all calculated Beta coefficients across execution steps.
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Get the estimated Mallow's Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallow's Cp values with provided sigma squared: the all-zero start
        first, then one per step.
        """
    def get_cycling_ratio(self) -> float:
        """
        Get the cycling ratio (removals / additions).
        """
    def get_dof(self) -> list[int]:
        """
        Get the degrees of freedom: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Get indices of variables that were dropped during the execution.
        """
    def get_dummy_start_index(self) -> int:
        """
        Find where dummy variables start within the merged predictor index space.
        """
    def get_inactives(self) -> list[int]:
        """
        Get indices of variables that are inactive at the current step.
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> float:
        """
        Retrieves the calculated model intercept for a specific step.
        """
    def get_lambda(self) -> list[float]:
        """
        Get the regularization parameter sequence: an initial entry followed by the decreasing L1 penalty per step, so its length is the number of steps plus one.
        """
    def get_memory_bytes(self) -> int:
        """
        Heap bytes the solver holds: its copy of y, the residual, correlations, Cholesky factor, coefficient path, diagnostics and reserved capacity. X and D are borrowed and not counted, nor are the temporaries inside a step, so the peak of a step is higher.
        """
    def get_num_actives(self) -> int:
        """
        Calculate how many variables are currently active.
        """
    def get_num_removals(self) -> int:
        """
        Get the total number of variable removals during solution path.
        """
    def get_num_steps(self) -> int:
        """
        Quantify the number of path steps successfully taken thus far.
        """
    def get_num_threads(self) -> int:
        """
        The resolved thread budget of the solver's own passes (at least 1).
        """
    def get_r2(self) -> list[float]:
        """
        Get the coefficient of determination (R^2): the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Get the residual vector at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place, which restore() or garbage collection writes back. It is True for a writer before restore() and False for a reader and after restore().
        """
    def is_connected(self) -> bool:
        """
        Check whether the solver has mapped access to data predictors.
        """
    def load(self, filename: str) -> None:
        """
        Hydrate a solver explicitly from a pre-calculated Cereal output file on disk.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Reconnect the underlying native solver engine to a new batch of underlying Matrices.
        """
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure exchangeability-calibrated stochastic tie-breaking for greedy candidate selection (TOMP/TAFS); alpha <= 0 turns it off.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own passes over the design: 1 serial, a whole number of at least 1 (other values raise). A pass splits only above about a million entries and never inside a parallel region of the caller.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the random seed for reproducible tie-breaking among dummy candidates.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance used for internal numeric comparisons.
        """
    def solver_type_to_string(self) -> str:
        """
        Returns a string descriptor mapping for the underlying wrapped T-Solver.
        """
class TSolverENETAug:
    """
    Terminating elastic net (T-ENET-Aug) solver by row augmentation. The ridge penalty is written
    into an augmented data system of n + p + L rows, which an inner T-LASSO path solves, or a pure
    T-LARS path when ``tenet_aug_use_lars`` is set. The T-Rex+GVS selector of the 1.x versions built
    the elastic net in this way. The solver owns the augmented copies, so its memory grows by
    (n + p + L)(p + L + 1) numbers for ``lambda2 > 0``.

    References
    ----------
    H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R.
      Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,
      doi: 10.1111/j.1467-9868.2005.00503.x.
    B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann.
      Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
    J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for grouped
      variable selection in high-dimensional linear models using the T-Knock filter," in
      Proc. 30th Eur. Signal Process. Conf. (EUSIPCO), 2022, pp. 892–896,
      doi: 10.23919/EUSIPCO55093.2022.9909883.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X, D and y; every other input comes from `options` (TSolverOptions). Reads options.lambda2 and options.tenet_aug_use_lars (pure-LARS inner path).

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers; a solver resumed with load() is a reader that expects the buffers in the saved state. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], D: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Executes the underlying algorithmic solve mechanics up to constraint `T_stop`. Pass 0 or -1 to calculate the full sequential path.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get indices of active dummy variables at the current step.
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get indices of active predictor (non-dummy) variables at the current step.
        """
    def get_actives(self) -> list[int]:
        """
        Get indices of variables that are active at the current step.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Retrieves the active regression coefficients (Beta) for a specific step.
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Retrieves a historical path history block containing all calculated Beta coefficients across execution steps.
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Get the estimated Mallow's Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallow's Cp values with provided sigma squared: the all-zero start
        first, then one per step.
        """
    def get_dof(self) -> list[int]:
        """
        Get the degrees of freedom: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Get indices of variables that were dropped during the execution.
        """
    def get_dummy_start_index(self) -> int:
        """
        Find where dummy variables start within the merged predictor index space.
        """
    def get_inactives(self) -> list[int]:
        """
        Get indices of variables that are inactive at the current step.
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> float:
        """
        Retrieves the calculated model intercept for a specific step.
        """
    def get_memory_bytes(self) -> int:
        """
        Heap bytes the solver holds: its copy of y, the residual, correlations, Cholesky factor, coefficient path, diagnostics and reserved capacity. X and D are borrowed and not counted, nor are the temporaries inside a step, so the peak of a step is higher.
        """
    def get_num_actives(self) -> int:
        """
        Calculate how many variables are currently active.
        """
    def get_num_steps(self) -> int:
        """
        Quantify the number of path steps successfully taken thus far.
        """
    def get_num_threads(self) -> int:
        """
        The resolved thread budget of the solver's own passes (at least 1).
        """
    def get_r2(self) -> list[float]:
        """
        Get the coefficient of determination (R^2): the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Get the residual vector at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place, which restore() or garbage collection writes back. It is True for a writer before restore() and False for a reader and after restore().
        """
    def is_connected(self) -> bool:
        """
        Check whether the solver has mapped access to data predictors.
        """
    def load(self, filename: str) -> None:
        """
        Hydrate a solver explicitly from a pre-calculated Cereal output file on disk.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Reconnect the underlying native solver engine to a new batch of underlying Matrices.
        """
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure exchangeability-calibrated stochastic tie-breaking for greedy candidate selection (TOMP/TAFS); alpha <= 0 turns it off.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own passes over the design: 1 serial, a whole number of at least 1 (other values raise). A pass splits only above about a million entries and never inside a parallel region of the caller.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the random seed for reproducible tie-breaking among dummy candidates.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance used for internal numeric comparisons.
        """
    def solver_type_to_string(self) -> str:
        """
        Returns a string descriptor mapping for the underlying wrapped T-Solver.
        """
class TSolverIENET:
    """
    Terminating informed elastic net (T-IENET) solver, computed along the native LARS-IEN path.
    The ridge part of the penalty acts on the groups of variables (the group-ridge penalty) with
    the weight ``lambda2``, and the solver makes no augmented copy of the data. The T-Rex+GVS
    selector runs it for the type IEN with the solver type TIENET.

    References
    ----------
    J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped
      variable selection and FDR control in genomics research," in Proc. IEEE 9th Int.
      Workshop Comput. Adv. Multi-Sensor Adapt. Process. (CAMSAP), 2023, pp. 466–470,
      doi: 10.1109/CAMSAP58249.2023.10403489.
    H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R.
      Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,
      doi: 10.1111/j.1467-9868.2005.00503.x.
    B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann.
      Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], groups: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X, D and y with a 0-based group id per original variable (`groups`, length p); every other input comes from `options` (TSolverOptions). Reads options.lambda2, the group-ridge penalty.

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers; a solver resumed with load() is a reader that expects the buffers in the saved state. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], D: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], groups: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Executes the underlying algorithmic solve mechanics up to constraint `T_stop`. Pass 0 or -1 to calculate the full sequential path.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get indices of active dummy variables at the current step.
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get indices of active predictor (non-dummy) variables at the current step.
        """
    def get_actives(self) -> list[int]:
        """
        Get indices of variables that are active at the current step.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Retrieves the active regression coefficients (Beta) for a specific step.
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Retrieves a historical path history block containing all calculated Beta coefficients across execution steps.
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Get the estimated Mallow's Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallow's Cp values with provided sigma squared: the all-zero start
        first, then one per step.
        """
    def get_dof(self) -> list[int]:
        """
        Get the degrees of freedom: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Get indices of variables that were dropped during the execution.
        """
    def get_dummy_start_index(self) -> int:
        """
        Find where dummy variables start within the merged predictor index space.
        """
    def get_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Get the 0-based group id per original variable (length p).
        """
    def get_inactives(self) -> list[int]:
        """
        Get indices of variables that are inactive at the current step.
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> float:
        """
        Retrieves the calculated model intercept for a specific step.
        """
    def get_lambda(self) -> list[float]:
        """
        Get the regularization parameter sequence (max correlation per step).
        """
    def get_lambda2(self) -> float:
        """
        Get the group-ridge penalty lambda2 used.
        """
    def get_memory_bytes(self) -> int:
        """
        Heap bytes the solver holds: its copy of y, the residual, correlations, Cholesky factor, coefficient path, diagnostics and reserved capacity. X and D are borrowed and not counted, nor are the temporaries inside a step, so the peak of a step is higher.
        """
    def get_num_actives(self) -> int:
        """
        Calculate how many variables are currently active.
        """
    def get_num_groups(self) -> int:
        """
        Get the number of disjoint groups.
        """
    def get_num_steps(self) -> int:
        """
        Quantify the number of path steps successfully taken thus far.
        """
    def get_num_threads(self) -> int:
        """
        The resolved thread budget of the solver's own passes (at least 1).
        """
    def get_r2(self) -> list[float]:
        """
        Get the coefficient of determination (R^2): the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Get the residual vector at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place, which restore() or garbage collection writes back. It is True for a writer before restore() and False for a reader and after restore().
        """
    def is_connected(self) -> bool:
        """
        Check whether the solver has mapped access to data predictors.
        """
    def load(self, filename: str) -> None:
        """
        Hydrate a solver explicitly from a pre-calculated Cereal output file on disk.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Reconnect the underlying native solver engine to a new batch of underlying Matrices.
        """
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure exchangeability-calibrated stochastic tie-breaking for greedy candidate selection (TOMP/TAFS); alpha <= 0 turns it off.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own passes over the design: 1 serial, a whole number of at least 1 (other values raise). A pass splits only above about a million entries and never inside a parallel region of the caller.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the random seed for reproducible tie-breaking among dummy candidates.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance used for internal numeric comparisons.
        """
    def solver_type_to_string(self) -> str:
        """
        Returns a string descriptor mapping for the underlying wrapped T-Solver.
        """
class TSolverIENETAug:
    """
    Terminating informed elastic net (T-IENET-Aug) solver by row augmentation. The group-ridge
    penalty is written into the data as one augmented row per group, scaled by the square root of
    ``lambda2``, and an inner T-LASSO path solves the augmented system, or a pure T-LARS path when
    ``tenet_aug_use_lars`` is set. The T-Rex+GVS selector runs it for the type IEN with the solver
    type TIENET_AUG.

    References
    ----------
    J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped
      variable selection and FDR control in genomics research," in Proc. IEEE 9th Int.
      Workshop Comput. Adv. Multi-Sensor Adapt. Process. (CAMSAP), 2023, pp. 466–470,
      doi: 10.1109/CAMSAP58249.2023.10403489.
    H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R.
      Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,
      doi: 10.1111/j.1467-9868.2005.00503.x.
    B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann.
      Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], groups: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the augmented-LASSO Informed Elastic Net solver with a 0-based group id per original variable (`groups`, length p); reads options.lambda2 (the group-ridge penalty) and options.tenet_aug_use_lars.

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers; a solver resumed with load() is a reader that expects the buffers in the saved state. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], D: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], groups: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Executes the underlying algorithmic solve mechanics up to constraint `T_stop`. Pass 0 or -1 to calculate the full sequential path.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get indices of active dummy variables at the current step.
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get indices of active predictor (non-dummy) variables at the current step.
        """
    def get_actives(self) -> list[int]:
        """
        Get indices of variables that are active at the current step.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Retrieves the active regression coefficients (Beta) for a specific step.
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Retrieves a historical path history block containing all calculated Beta coefficients across execution steps.
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Get the estimated Mallow's Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallow's Cp values with provided sigma squared: the all-zero start
        first, then one per step.
        """
    def get_dof(self) -> list[int]:
        """
        Get the degrees of freedom: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Get indices of variables that were dropped during the execution.
        """
    def get_dummy_start_index(self) -> int:
        """
        Find where dummy variables start within the merged predictor index space.
        """
    def get_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Get the 0-based group id per original variable (length p).
        """
    def get_inactives(self) -> list[int]:
        """
        Get indices of variables that are inactive at the current step.
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> float:
        """
        Retrieves the calculated model intercept for a specific step.
        """
    def get_lambda2(self) -> float:
        """
        Get the group-ridge penalty lambda2 used.
        """
    def get_memory_bytes(self) -> int:
        """
        Heap bytes the solver holds: its copy of y, the residual, correlations, Cholesky factor, coefficient path, diagnostics and reserved capacity. X and D are borrowed and not counted, nor are the temporaries inside a step, so the peak of a step is higher.
        """
    def get_num_actives(self) -> int:
        """
        Calculate how many variables are currently active.
        """
    def get_num_groups(self) -> int:
        """
        Get the number of disjoint groups.
        """
    def get_num_steps(self) -> int:
        """
        Quantify the number of path steps successfully taken thus far.
        """
    def get_num_threads(self) -> int:
        """
        The resolved thread budget of the solver's own passes (at least 1).
        """
    def get_r2(self) -> list[float]:
        """
        Get the coefficient of determination (R^2): the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Get the residual vector at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place, which restore() or garbage collection writes back. It is True for a writer before restore() and False for a reader and after restore().
        """
    def is_connected(self) -> bool:
        """
        Check whether the solver has mapped access to data predictors.
        """
    def load(self, filename: str) -> None:
        """
        Hydrate a solver explicitly from a pre-calculated Cereal output file on disk.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Reconnect the underlying native solver engine to a new batch of underlying Matrices.
        """
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure exchangeability-calibrated stochastic tie-breaking for greedy candidate selection (TOMP/TAFS); alpha <= 0 turns it off.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own passes over the design: 1 serial, a whole number of at least 1 (other values raise). A pass splits only above about a million entries and never inside a parallel region of the caller.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the random seed for reproducible tie-breaking among dummy candidates.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance used for internal numeric comparisons.
        """
    def solver_type_to_string(self) -> str:
        """
        Returns a string descriptor mapping for the underlying wrapped T-Solver.
        """
class TSolverLARS:
    """
    Terminating least angle regression (T-LARS) solver. The solver follows the least angle
    regression path on the design X and the dummies D and stops when ``T_stop`` dummies are in the
    active set. A variable that entered the active set stays in it. T-LARS is the default solver
    of the T-Rex selector.

    References
    ----------
    B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann.
      Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X, D and y; every other input comes from `options` (TSolverOptions). Plain T-LARS reads no family hyperparameter.

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers; a solver resumed with load() is a reader that expects the buffers in the saved state. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], D: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Executes the underlying algorithmic solve mechanics up to constraint `T_stop`. Pass 0 or -1 to calculate the full sequential path.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get indices of active dummy variables at the current step.
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get indices of active predictor (non-dummy) variables at the current step.
        """
    def get_actives(self) -> list[int]:
        """
        Get indices of variables that are active at the current step.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Retrieves the active regression coefficients (Beta) for a specific step.
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Retrieves a historical path history block containing all calculated Beta coefficients across execution steps.
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Get the estimated Mallow's Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallow's Cp values with provided sigma squared: the all-zero start
        first, then one per step.
        """
    def get_dof(self) -> list[int]:
        """
        Get the degrees of freedom: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Get indices of variables that were dropped during the execution.
        """
    def get_dummy_start_index(self) -> int:
        """
        Find where dummy variables start within the merged predictor index space.
        """
    def get_inactives(self) -> list[int]:
        """
        Get indices of variables that are inactive at the current step.
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> float:
        """
        Retrieves the calculated model intercept for a specific step.
        """
    def get_kahan_refresh_interval(self) -> int:
        """
        Get the current Kahan summation refresh interval.
        """
    def get_lambda(self) -> list[float]:
        """
        Get the regularization parameter sequence (max correlation per step).
        """
    def get_memory_bytes(self) -> int:
        """
        Heap bytes the solver holds: its copy of y, the residual, correlations, Cholesky factor, coefficient path, diagnostics and reserved capacity. X and D are borrowed and not counted, nor are the temporaries inside a step, so the peak of a step is higher.
        """
    def get_num_actives(self) -> int:
        """
        Calculate how many variables are currently active.
        """
    def get_num_steps(self) -> int:
        """
        Quantify the number of path steps successfully taken thus far.
        """
    def get_num_threads(self) -> int:
        """
        The resolved thread budget of the solver's own passes (at least 1).
        """
    def get_r2(self) -> list[float]:
        """
        Get the coefficient of determination (R^2): the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Get the residual vector at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place, which restore() or garbage collection writes back. It is True for a writer before restore() and False for a reader and after restore().
        """
    def is_connected(self) -> bool:
        """
        Check whether the solver has mapped access to data predictors.
        """
    def load(self, filename: str) -> None:
        """
        Hydrate a solver explicitly from a pre-calculated Cereal output file on disk.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Reconnect the underlying native solver engine to a new batch of underlying Matrices.
        """
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure exchangeability-calibrated stochastic tie-breaking for greedy candidate selection (TOMP/TAFS); alpha <= 0 turns it off.
        """
    def set_kahan_refresh_interval(self, interval: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the Kahan summation refresh interval (call before execute_step).
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own passes over the design: 1 serial, a whole number of at least 1 (other values raise). A pass splits only above about a million entries and never inside a parallel region of the caller.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the random seed for reproducible tie-breaking among dummy candidates.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance used for internal numeric comparisons.
        """
    def solver_type_to_string(self) -> str:
        """
        Returns a string descriptor mapping for the underlying wrapped T-Solver.
        """
class TSolverLASSO:
    """
    Terminating LASSO (T-LASSO) solver. The solver follows the LARS-LASSO path, the exact LASSO
    path up to its stop. A variable whose coefficient crosses zero leaves the active set and can
    enter again later. The actions report an entry with a positive index and a removal with a
    negative one.

    References
    ----------
    R. Tibshirani, "Regression shrinkage and selection via the lasso," J. R. Stat. Soc. Ser.
      B Stat. Methodol., vol. 58, no. 1, pp. 267–288, 1996,
      doi: 10.1111/j.2517-6161.1996.tb02080.x.
    B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann.
      Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
    M. R. Osborne, B. Presnell, and B. A. Turlach, "On the LASSO and its dual," J. Comput.
      Graph. Statist., vol. 9, no. 2, pp. 319–337, 2000,
      doi: 10.1080/10618600.2000.10474883.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X, D and y; every other input comes from `options` (TSolverOptions).

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers; a solver resumed with load() is a reader that expects the buffers in the saved state. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], D: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Executes the underlying algorithmic solve mechanics up to constraint `T_stop`. Pass 0 or -1 to calculate the full sequential path.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get indices of active dummy variables at the current step.
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get indices of active predictor (non-dummy) variables at the current step.
        """
    def get_actives(self) -> list[int]:
        """
        Get indices of variables that are active at the current step.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Retrieves the active regression coefficients (Beta) for a specific step.
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Retrieves a historical path history block containing all calculated Beta coefficients across execution steps.
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Get the estimated Mallow's Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallow's Cp values with provided sigma squared: the all-zero start
        first, then one per step.
        """
    def get_cycling_ratio(self) -> float:
        """
        Get the cycling ratio (removals / additions).
        """
    def get_dof(self) -> list[int]:
        """
        Get the degrees of freedom: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Get indices of variables that were dropped during the execution.
        """
    def get_dummy_start_index(self) -> int:
        """
        Find where dummy variables start within the merged predictor index space.
        """
    def get_inactives(self) -> list[int]:
        """
        Get indices of variables that are inactive at the current step.
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> float:
        """
        Retrieves the calculated model intercept for a specific step.
        """
    def get_lambda(self) -> list[float]:
        """
        Get the regularization parameter sequence (max correlation per step).
        """
    def get_memory_bytes(self) -> int:
        """
        Heap bytes the solver holds: its copy of y, the residual, correlations, Cholesky factor, coefficient path, diagnostics and reserved capacity. X and D are borrowed and not counted, nor are the temporaries inside a step, so the peak of a step is higher.
        """
    def get_num_actives(self) -> int:
        """
        Calculate how many variables are currently active.
        """
    def get_num_removals(self) -> int:
        """
        Get the total number of variable removals during solution path.
        """
    def get_num_steps(self) -> int:
        """
        Quantify the number of path steps successfully taken thus far.
        """
    def get_num_threads(self) -> int:
        """
        The resolved thread budget of the solver's own passes (at least 1).
        """
    def get_r2(self) -> list[float]:
        """
        Get the coefficient of determination (R^2): the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Get the residual vector at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place, which restore() or garbage collection writes back. It is True for a writer before restore() and False for a reader and after restore().
        """
    def is_connected(self) -> bool:
        """
        Check whether the solver has mapped access to data predictors.
        """
    def load(self, filename: str) -> None:
        """
        Hydrate a solver explicitly from a pre-calculated Cereal output file on disk.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Reconnect the underlying native solver engine to a new batch of underlying Matrices.
        """
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure exchangeability-calibrated stochastic tie-breaking for greedy candidate selection (TOMP/TAFS); alpha <= 0 turns it off.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own passes over the design: 1 serial, a whole number of at least 1 (other values raise). A pass splits only above about a million entries and never inside a parallel region of the caller.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the random seed for reproducible tie-breaking among dummy candidates.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance used for internal numeric comparisons.
        """
    def solver_type_to_string(self) -> str:
        """
        Returns a string descriptor mapping for the underlying wrapped T-Solver.
        """
class TSolverStagewise:
    """
    Terminating incremental forward stagewise regression (T-Stagewise) solver, computed along the
    LARS-stagewise path. A coefficient moves only in the direction of the sign of its correlation.
    A variable that this rule removes from the active set keeps its coefficient, so the support of
    the coefficient path can be larger than the active set. The selection and the count of dummies
    that stops the path follow the support of the coefficients, and ``get_actives()`` lists the
    active set alone.

    References
    ----------
    B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann.
      Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
    T. Hastie, J. Taylor, R. Tibshirani, and G. Walther, "Forward stagewise regression and
      the monotone lasso," Electron. J. Stat., vol. 1, pp. 1–29, 2007,
      doi: 10.1214/07-EJS004.
    R. J. Tibshirani, "A general framework for fast stagewise algorithms," J. Mach. Learn.
      Res., vol. 16, no. 78, pp. 2543–2588, 2015.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X, D and y; every other input comes from `options` (TSolverOptions).

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers; a solver resumed with load() is a reader that expects the buffers in the saved state. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], D: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Executes the underlying algorithmic solve mechanics up to constraint `T_stop`. Pass 0 or -1 to calculate the full sequential path.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get indices of active dummy variables at the current step.
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get indices of active predictor (non-dummy) variables at the current step.
        """
    def get_actives(self) -> list[int]:
        """
        Get indices of variables that are active at the current step.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Retrieves the active regression coefficients (Beta) for a specific step.
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Retrieves a historical path history block containing all calculated Beta coefficients across execution steps.
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Get the estimated Mallow's Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallow's Cp values with provided sigma squared: the all-zero start
        first, then one per step.
        """
    def get_cycling_ratio(self) -> float:
        """
        Get the cycling ratio (removals / additions).
        """
    def get_dof(self) -> list[int]:
        """
        Get the degrees of freedom: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Get indices of variables that were dropped during the execution.
        """
    def get_dummy_start_index(self) -> int:
        """
        Find where dummy variables start within the merged predictor index space.
        """
    def get_inactives(self) -> list[int]:
        """
        Get indices of variables that are inactive at the current step.
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> float:
        """
        Retrieves the calculated model intercept for a specific step.
        """
    def get_lambda(self) -> list[float]:
        """
        Get the regularization parameter sequence (max correlation per step).
        """
    def get_memory_bytes(self) -> int:
        """
        Heap bytes the solver holds: its copy of y, the residual, correlations, Cholesky factor, coefficient path, diagnostics and reserved capacity. X and D are borrowed and not counted, nor are the temporaries inside a step, so the peak of a step is higher.
        """
    def get_num_actives(self) -> int:
        """
        Calculate how many variables are currently active.
        """
    def get_num_removals(self) -> int:
        """
        Get the total number of coefficient removals.
        """
    def get_num_steps(self) -> int:
        """
        Quantify the number of path steps successfully taken thus far.
        """
    def get_num_threads(self) -> int:
        """
        The resolved thread budget of the solver's own passes (at least 1).
        """
    def get_r2(self) -> list[float]:
        """
        Get the coefficient of determination (R^2): the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Get the residual vector at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place, which restore() or garbage collection writes back. It is True for a writer before restore() and False for a reader and after restore().
        """
    def is_connected(self) -> bool:
        """
        Check whether the solver has mapped access to data predictors.
        """
    def load(self, filename: str) -> None:
        """
        Hydrate a solver explicitly from a pre-calculated Cereal output file on disk.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Reconnect the underlying native solver engine to a new batch of underlying Matrices.
        """
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure exchangeability-calibrated stochastic tie-breaking for greedy candidate selection (TOMP/TAFS); alpha <= 0 turns it off.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own passes over the design: 1 serial, a whole number of at least 1 (other values raise). A pass splits only above about a million entries and never inside a parallel region of the caller.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the random seed for reproducible tie-breaking among dummy candidates.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance used for internal numeric comparisons.
        """
    def solver_type_to_string(self) -> str:
        """
        Returns a string descriptor mapping for the underlying wrapped T-Solver.
        """
class TSolverStepwise:
    """
    Terminating forward stepwise regression (T-Stepwise) solver. Each step adds the variable with
    the largest absolute correlation with the residual and takes the full least-squares step on
    the active set, so the residual is orthogonal to every active variable afterwards. No variable
    leaves the active set.

    References
    ----------
    B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann.
      Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X, D and y; every other input comes from `options` (TSolverOptions).

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers; a solver resumed with load() is a reader that expects the buffers in the saved state. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], D: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Executes the underlying algorithmic solve mechanics up to constraint `T_stop`. Pass 0 or -1 to calculate the full sequential path.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get indices of active dummy variables at the current step.
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get indices of active predictor (non-dummy) variables at the current step.
        """
    def get_actives(self) -> list[int]:
        """
        Get indices of variables that are active at the current step.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Retrieves the active regression coefficients (Beta) for a specific step.
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Retrieves a historical path history block containing all calculated Beta coefficients across execution steps.
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Get the estimated Mallow's Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallow's Cp values with provided sigma squared: the all-zero start
        first, then one per step.
        """
    def get_dof(self) -> list[int]:
        """
        Get the degrees of freedom: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Get indices of variables that were dropped during the execution.
        """
    def get_dummy_start_index(self) -> int:
        """
        Find where dummy variables start within the merged predictor index space.
        """
    def get_inactives(self) -> list[int]:
        """
        Get indices of variables that are inactive at the current step.
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> float:
        """
        Retrieves the calculated model intercept for a specific step.
        """
    def get_lambda(self) -> list[float]:
        """
        Get the regularization parameter sequence (max correlation per step).
        """
    def get_memory_bytes(self) -> int:
        """
        Heap bytes the solver holds: its copy of y, the residual, correlations, Cholesky factor, coefficient path, diagnostics and reserved capacity. X and D are borrowed and not counted, nor are the temporaries inside a step, so the peak of a step is higher.
        """
    def get_num_actives(self) -> int:
        """
        Calculate how many variables are currently active.
        """
    def get_num_steps(self) -> int:
        """
        Quantify the number of path steps successfully taken thus far.
        """
    def get_num_threads(self) -> int:
        """
        The resolved thread budget of the solver's own passes (at least 1).
        """
    def get_r2(self) -> list[float]:
        """
        Get the coefficient of determination (R^2): the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Get the residual vector at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place, which restore() or garbage collection writes back. It is True for a writer before restore() and False for a reader and after restore().
        """
    def is_connected(self) -> bool:
        """
        Check whether the solver has mapped access to data predictors.
        """
    def load(self, filename: str) -> None:
        """
        Hydrate a solver explicitly from a pre-calculated Cereal output file on disk.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Reconnect the underlying native solver engine to a new batch of underlying Matrices.
        """
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure exchangeability-calibrated stochastic tie-breaking for greedy candidate selection (TOMP/TAFS); alpha <= 0 turns it off.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own passes over the design: 1 serial, a whole number of at least 1 (other values raise). A pass splits only above about a million entries and never inside a parallel region of the caller.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the random seed for reproducible tie-breaking among dummy candidates.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance used for internal numeric comparisons.
        """
    def solver_type_to_string(self) -> str:
        """
        Returns a string descriptor mapping for the underlying wrapped T-Solver.
        """
class TSolverTIKNET:
    """
    Terminating Tikhonov net (T-TIKNET) solver, computed along the native LARS-TIK path. The
    penalty is the L1 norm plus the quadratic form ``lambda2 * beta' K beta`` with a sparse positive
    semidefinite matrix K, which is ``K = Gamma' Gamma`` for a regularization operator Gamma. The
    dummies are coupled to the penalty in the folded form alone. The T-Rex+Tikhonov selector runs
    this solver.

    References
    ----------
    A. N. Tikhonov, "Solution of incorrectly formulated problems and the regularization
      method," Soviet Math. Dokl., vol. 4, pp. 1035–1038, 1963 (English translation of Dokl.
      Akad. Nauk SSSR 151 (1963), no. 3, 501–504).
    Y. Park, L. Reichel, G. Rodriguez, and X. Yu, "Parameter determination for Tikhonov
      regularization problems in general form," J. Comput. Appl. Math., vol. 343, pp. 12–25,
      2018, doi: 10.1016/j.cam.2018.04.049.
    A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal
      problems," Technometrics, vol. 42, no. 1, pp. 80–86, 2000,
      doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970 article in the Special 40th
      Anniversary Issue).
    Y. Miche, M. van Heeswijk, P. Bas, O. Simula, and A. Lendasse, "TROP-ELM: A
      double-regularized ELM using LARS and Tikhonov regularization," Neurocomputing,
      vol. 74, pp. 2413–2421, 2011, doi: 10.1016/j.neucom.2010.12.042.
    B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann.
      Statist., vol. 32, no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], tikhonov_K: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X, D and y with the p x p PSD Tikhonov matrix K (a dense array; converted to sparse internally); every other input comes from `options` (TSolverOptions). Reads options.lambda2, the quadratic penalty weight; FOLDED dummy coupling only (D.cols() a multiple of X.cols() when lambda2 > 0).

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers; a solver resumed with load() is a reader that expects the buffers in the saved state. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], D: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], tikhonov_K: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Executes the underlying algorithmic solve mechanics up to constraint `T_stop`. Pass 0 or -1 to calculate the full sequential path.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get indices of active dummy variables at the current step.
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get indices of active predictor (non-dummy) variables at the current step.
        """
    def get_actives(self) -> list[int]:
        """
        Get indices of variables that are active at the current step.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Retrieves the active regression coefficients (Beta) for a specific step.
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Retrieves a historical path history block containing all calculated Beta coefficients across execution steps.
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Get the estimated Mallow's Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallow's Cp values with provided sigma squared: the all-zero start
        first, then one per step.
        """
    def get_dof(self) -> list[int]:
        """
        Get the degrees of freedom: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Get indices of variables that were dropped during the execution.
        """
    def get_dummy_start_index(self) -> int:
        """
        Find where dummy variables start within the merged predictor index space.
        """
    def get_inactives(self) -> list[int]:
        """
        Get indices of variables that are inactive at the current step.
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> float:
        """
        Retrieves the calculated model intercept for a specific step.
        """
    def get_lambda(self) -> list[float]:
        """
        Get the regularization parameter sequence (max correlation per step).
        """
    def get_lambda2(self) -> float:
        """
        Get the quadratic penalty weight lambda2 used.
        """
    def get_memory_bytes(self) -> int:
        """
        Heap bytes the solver holds: its copy of y, the residual, correlations, Cholesky factor, coefficient path, diagnostics and reserved capacity. X and D are borrowed and not counted, nor are the temporaries inside a step, so the peak of a step is higher.
        """
    def get_num_actives(self) -> int:
        """
        Calculate how many variables are currently active.
        """
    def get_num_steps(self) -> int:
        """
        Quantify the number of path steps successfully taken thus far.
        """
    def get_num_threads(self) -> int:
        """
        The resolved thread budget of the solver's own passes (at least 1).
        """
    def get_r2(self) -> list[float]:
        """
        Get the coefficient of determination (R^2): the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Get the residual vector at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_tikhonov_K(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        The Tikhonov matrix K as a dense p x p array.
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place, which restore() or garbage collection writes back. It is True for a writer before restore() and False for a reader and after restore().
        """
    def is_connected(self) -> bool:
        """
        Check whether the solver has mapped access to data predictors.
        """
    def load(self, filename: str) -> None:
        """
        Hydrate a solver explicitly from a pre-calculated Cereal output file on disk.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"]) -> None:
        """
        Reconnect the underlying native solver engine to a new batch of underlying Matrices.
        """
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure exchangeability-calibrated stochastic tie-breaking for greedy candidate selection (TOMP/TAFS); alpha <= 0 turns it off.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own passes over the design: 1 serial, a whole number of at least 1 (other values raise). A pass splits only above about a million entries and never inside a parallel region of the caller.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the random seed for reproducible tie-breaking among dummy candidates.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance used for internal numeric comparisons.
        """
    def solver_type_to_string(self) -> str:
        """
        Returns a string descriptor mapping for the underlying wrapped T-Solver.
        """
