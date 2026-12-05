"""
AFS-based T-Solvers
"""
from __future__ import annotations
import numpy
import numpy.typing
import trexselector._core.tsolvers.ad
import typing
__all__: list[str] = ['TSolverAFS']
class TSolverAFS:
    """
    Terminating adaptive forward stepwise regression (T-AFS) solver. The solver adapts the
    adaptive forward stepwise algorithm of Zhang and Tibshirani. Its shrinkage parameter ``rho_afs``
    in (0, 1] interpolates between forward stepwise regression (``rho_afs = 1``) and the LARS-LASSO
    path (``rho_afs`` towards 0). The reported degrees of freedom count the active set and the
    intercept. With ``rho_afs < 1`` the fit is shrunken and its effective degrees of freedom are
    smaller, so a Cp value on this count penalizes conservatively.

    References
    ----------
    I. Zhang and R. Tibshirani, "Adaptive forward stepwise: A method for high sparsity
      regression," J. Mach. Learn. Res., vol. 27, no. 35, pp. 1–24, 2026.
    F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false
      discovery rate control," in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,
      pp. 2511–2515.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X, D and y; every other input comes from `options` (TSolverOptions). Reads options.rho_afs, the shrinkage step in (0, 1] (1: forward stepwise), and the exchangeable-tie fields.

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
