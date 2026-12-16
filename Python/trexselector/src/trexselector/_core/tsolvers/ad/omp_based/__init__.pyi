"""
OMP-based T-Solvers
"""
from __future__ import annotations
import numpy
import numpy.typing
import trexselector._core.tsolvers.ad
import typing
__all__: list[str] = ['FULLY_CORRECTIVE', 'LINE_SEARCH', 'NCGMPVariant', 'TSolverACGP', 'TSolverGP', 'TSolverMP', 'TSolverNCGMP', 'TSolverOMP', 'TSolverOOLS']
class NCGMPVariant:
    """
    Members:

      LINE_SEARCH : Standard Matching Pursuit (1D projection).

      FULLY_CORRECTIVE : Computes fully corrective projections for all active set members at each step.
    """
    FULLY_CORRECTIVE: typing.ClassVar[NCGMPVariant]  # value = <NCGMPVariant.FULLY_CORRECTIVE: 1>
    LINE_SEARCH: typing.ClassVar[NCGMPVariant]  # value = <NCGMPVariant.LINE_SEARCH: 0>
    __members__: typing.ClassVar[dict[str, NCGMPVariant]]  # value = {'LINE_SEARCH': <NCGMPVariant.LINE_SEARCH: 0>, 'FULLY_CORRECTIVE': <NCGMPVariant.FULLY_CORRECTIVE: 1>}
    @typing.overload
    def __eq__(self, other: NCGMPVariant) -> bool:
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
    def __ne__(self, other: NCGMPVariant) -> bool:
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
class TSolverACGP:
    """
    Terminating approximate conjugate gradient pursuit (T-ACGP) solver. The solver works as T-GP
    and moves along an approximate conjugate gradient direction, after Blumensath and Davies. This
    follows the least-squares refit of T-OMP more closely at the cost per step of T-GP.

    References
    ----------
    T. Blumensath and M. E. Davies, "Gradient pursuits," IEEE Trans. Signal Process.,
      vol. 56, no. 6, pp. 2370–2382, 2008, doi: 10.1109/TSP.2007.916124.
    F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false
      discovery rate control," in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,
      pp. 2511–2515.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions). Reads options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once. The solver copies y, so y may be any array of real numbers.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers. load() expects X and D in the state they were saved in: load into a reader on pre-scaled data, or into a writer constructed with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver until `T_stop` dummies are in the active set. T_stop is a count of 0 or more, and 0 (default) computes the full path. A negative value raises TypeError.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get the indices of the active dummies at the current step, in the merged index space, so they start at get_dummy_start_index() and point at rows of get_beta_path().
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get the indices of the active predictors at the current step (dummies excluded).
        """
    def get_actives(self) -> list[int]:
        """
        Get the indices of the variables that are active at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the estimated Mallows' Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values). Cp = RSS / sigma^2 - n + 2 df, NaN at a step with df >= n,
        with the noise variance sigma^2 = RSS / (n - df) of the last step with n - df > 0 and
        RSS > 0, and NaN in every entry when no step has n - df > 0 and RSS > 0. Every solver takes
        this rule.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallows' Cp values with provided sigma squared: the all-zero start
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
        Get the indices of the variables that are inactive at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the residual vector at the current step, n values (the data rows). The penalty rows
        that TSolverENET, TSolverENETAug and TSolverIENETAug carry internally are left out.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...). A text names a column by its position in the merged index space, counted from 0, and says so with "(0-based)".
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
        Restore the solver state from a binary file created by save(). The loaded solver expects X and D in the state they were saved in. Load into a reader on data in that state, or into a writer built with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError, because it would write its arrays back with the saved statistics. Other sizes of X and D raise ValueError. A file of another solver class raises RuntimeError: a file of this release names its class, and a file of 1.0.3 loads as before. TSolverENETAug and TSolverIENETAug own copies of their data, so they load a state saved on other data with the same numbers of predictors and dummies, also with another n. They also load a file of an earlier release. At lambda2 = 0 it continues as a file of this release. At lambda2 > 0 its coefficients keep the values of that release (TSolverENETAug those of its system built from the raw X and D, TSolverIENETAug those on the standardized scale) and its intercept is 0, while under intercept or precentered its degrees of freedom count the intercept and TSolverIENETAug bounds the active set by n - 1 + M. RSS and R^2 of these two solvers are not stored in the file, so every file gives those of the data rows. A file holds the state of the tie breaker as text in the form of the C++ standard library that wrote it. libstdc++ (GCC: Linux, and R on Windows) writes the 624 words of the state and its position, while libc++ (Clang: macOS) and the Microsoft library (MSVC: Python on Windows) write the 624 words alone. A file of the other form is refused on load with RuntimeError, so R and Python on Windows cannot exchange a file. A damaged file is refused with RuntimeError before its stored sizes are allocated, and the error names the solver and the file. A refused or failed load changes nothing, and the solver keeps its thread budget and tie band.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> None:
        """
        Bind the solver to other arrays X and D of the same sizes, such as the to_numpy() views of a memory-mapped copy of the data. A reader rebinds to any such arrays, also to arrays that are not writable. A writer that holds X and D preprocessed rebinds only to its own, because it writes them back through its views, and restore() gives them back first. A refused call raises ValueError and changes nothing. The solver holds the arrays it is bound to and lets go of the ones of an earlier reconnect(); the arrays of the construction stay held until the solver is deleted. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader. The path stays readable, and execute_step() raises RuntimeError until reconnect() binds arrays in the standardized state of the solver.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        restore() on X and D that are not writable: a no-op for a reader. A writer that holds X and D preprocessed raises ValueError for them. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Exchangeable-tie band of the greedy solvers (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS); alpha <= 0 turns it off. The path solvers, the elastic nets and their augmented twins among them, and the stepwise and stagewise solvers ignore it.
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
        Set the numerical tolerance used for internal numeric comparisons, positive and finite. Another value raises ValueError, and the tolerance stays as it was.
        """
    def solver_type_to_string(self) -> str:
        """
        The tag that the texts of the solver start with: the name of its enumerator of TSolverType, except TENETAug (TENET_AUG), TIENETAug (TIENET_AUG), and TNCGMP_LineSearch or TNCGMP_FullyCorrective (TNCGMP with the variant LINE_SEARCH or FULLY_CORRECTIVE).
        """
class TSolverGP:
    """
    Terminating gradient pursuit (T-GP) solver. Each step selects a variable as T-OMP does and
    then moves the coefficients of the active set along the gradient with the optimal step size,
    in place of the least-squares refit, after Blumensath and Davies. The same variable can be
    selected in several steps.

    References
    ----------
    T. Blumensath and M. E. Davies, "Gradient pursuits," IEEE Trans. Signal Process.,
      vol. 56, no. 6, pp. 2370–2382, 2008, doi: 10.1109/TSP.2007.916124.
    F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false
      discovery rate control," in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,
      pp. 2511–2515.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions). Reads options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once. The solver copies y, so y may be any array of real numbers.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers. load() expects X and D in the state they were saved in: load into a reader on pre-scaled data, or into a writer constructed with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver until `T_stop` dummies are in the active set. T_stop is a count of 0 or more, and 0 (default) computes the full path. A negative value raises TypeError.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get the indices of the active dummies at the current step, in the merged index space, so they start at get_dummy_start_index() and point at rows of get_beta_path().
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get the indices of the active predictors at the current step (dummies excluded).
        """
    def get_actives(self) -> list[int]:
        """
        Get the indices of the variables that are active at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the estimated Mallows' Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values). Cp = RSS / sigma^2 - n + 2 df, NaN at a step with df >= n,
        with the noise variance sigma^2 = RSS / (n - df) of the last step with n - df > 0 and
        RSS > 0, and NaN in every entry when no step has n - df > 0 and RSS > 0. Every solver takes
        this rule.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallows' Cp values with provided sigma squared: the all-zero start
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
        Get the indices of the variables that are inactive at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the residual vector at the current step, n values (the data rows). The penalty rows
        that TSolverENET, TSolverENETAug and TSolverIENETAug carry internally are left out.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...). A text names a column by its position in the merged index space, counted from 0, and says so with "(0-based)".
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
        Restore the solver state from a binary file created by save(). The loaded solver expects X and D in the state they were saved in. Load into a reader on data in that state, or into a writer built with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError, because it would write its arrays back with the saved statistics. Other sizes of X and D raise ValueError. A file of another solver class raises RuntimeError: a file of this release names its class, and a file of 1.0.3 loads as before. TSolverENETAug and TSolverIENETAug own copies of their data, so they load a state saved on other data with the same numbers of predictors and dummies, also with another n. They also load a file of an earlier release. At lambda2 = 0 it continues as a file of this release. At lambda2 > 0 its coefficients keep the values of that release (TSolverENETAug those of its system built from the raw X and D, TSolverIENETAug those on the standardized scale) and its intercept is 0, while under intercept or precentered its degrees of freedom count the intercept and TSolverIENETAug bounds the active set by n - 1 + M. RSS and R^2 of these two solvers are not stored in the file, so every file gives those of the data rows. A file holds the state of the tie breaker as text in the form of the C++ standard library that wrote it. libstdc++ (GCC: Linux, and R on Windows) writes the 624 words of the state and its position, while libc++ (Clang: macOS) and the Microsoft library (MSVC: Python on Windows) write the 624 words alone. A file of the other form is refused on load with RuntimeError, so R and Python on Windows cannot exchange a file. A damaged file is refused with RuntimeError before its stored sizes are allocated, and the error names the solver and the file. A refused or failed load changes nothing, and the solver keeps its thread budget and tie band.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> None:
        """
        Bind the solver to other arrays X and D of the same sizes, such as the to_numpy() views of a memory-mapped copy of the data. A reader rebinds to any such arrays, also to arrays that are not writable. A writer that holds X and D preprocessed rebinds only to its own, because it writes them back through its views, and restore() gives them back first. A refused call raises ValueError and changes nothing. The solver holds the arrays it is bound to and lets go of the ones of an earlier reconnect(); the arrays of the construction stay held until the solver is deleted. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader. The path stays readable, and execute_step() raises RuntimeError until reconnect() binds arrays in the standardized state of the solver.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        restore() on X and D that are not writable: a no-op for a reader. A writer that holds X and D preprocessed raises ValueError for them. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Exchangeable-tie band of the greedy solvers (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS); alpha <= 0 turns it off. The path solvers, the elastic nets and their augmented twins among them, and the stepwise and stagewise solvers ignore it.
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
        Set the numerical tolerance used for internal numeric comparisons, positive and finite. Another value raises ValueError, and the tolerance stays as it was.
        """
    def solver_type_to_string(self) -> str:
        """
        The tag that the texts of the solver start with: the name of its enumerator of TSolverType, except TENETAug (TENET_AUG), TIENETAug (TIENET_AUG), and TNCGMP_LineSearch or TNCGMP_FullyCorrective (TNCGMP with the variant LINE_SEARCH or FULLY_CORRECTIVE).
        """
class TSolverMP:
    """
    Terminating matching pursuit (T-MP) solver. Each step selects the variable with the largest
    absolute correlation with the residual and updates the coefficient of this variable alone,
    after Blumensath and Davies. No least-squares refit takes place, so a step costs one pass over
    the candidates, and the same variable can be selected in several steps.

    References
    ----------
    S. G. Mallat and Z. Zhang, "Matching pursuits with time-frequency dictionaries," IEEE
      Trans. Signal Process., vol. 41, no. 12, pp. 3397–3415, 1993, doi: 10.1109/78.258082.
    F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false
      discovery rate control," in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,
      pp. 2511–2515.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions). Reads options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once. The solver copies y, so y may be any array of real numbers.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers. load() expects X and D in the state they were saved in: load into a reader on pre-scaled data, or into a writer constructed with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver until `T_stop` dummies are in the active set. T_stop is a count of 0 or more, and 0 (default) computes the full path. A negative value raises TypeError.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get the indices of the active dummies at the current step, in the merged index space, so they start at get_dummy_start_index() and point at rows of get_beta_path().
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get the indices of the active predictors at the current step (dummies excluded).
        """
    def get_actives(self) -> list[int]:
        """
        Get the indices of the variables that are active at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the estimated Mallows' Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values). Cp = RSS / sigma^2 - n + 2 df, NaN at a step with df >= n,
        with the noise variance sigma^2 = RSS / (n - df) of the last step with n - df > 0 and
        RSS > 0, and NaN in every entry when no step has n - df > 0 and RSS > 0. Every solver takes
        this rule.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallows' Cp values with provided sigma squared: the all-zero start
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
        Get the indices of the variables that are inactive at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the residual vector at the current step, n values (the data rows). The penalty rows
        that TSolverENET, TSolverENETAug and TSolverIENETAug carry internally are left out.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...). A text names a column by its position in the merged index space, counted from 0, and says so with "(0-based)".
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
        Restore the solver state from a binary file created by save(). The loaded solver expects X and D in the state they were saved in. Load into a reader on data in that state, or into a writer built with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError, because it would write its arrays back with the saved statistics. Other sizes of X and D raise ValueError. A file of another solver class raises RuntimeError: a file of this release names its class, and a file of 1.0.3 loads as before. TSolverENETAug and TSolverIENETAug own copies of their data, so they load a state saved on other data with the same numbers of predictors and dummies, also with another n. They also load a file of an earlier release. At lambda2 = 0 it continues as a file of this release. At lambda2 > 0 its coefficients keep the values of that release (TSolverENETAug those of its system built from the raw X and D, TSolverIENETAug those on the standardized scale) and its intercept is 0, while under intercept or precentered its degrees of freedom count the intercept and TSolverIENETAug bounds the active set by n - 1 + M. RSS and R^2 of these two solvers are not stored in the file, so every file gives those of the data rows. A file holds the state of the tie breaker as text in the form of the C++ standard library that wrote it. libstdc++ (GCC: Linux, and R on Windows) writes the 624 words of the state and its position, while libc++ (Clang: macOS) and the Microsoft library (MSVC: Python on Windows) write the 624 words alone. A file of the other form is refused on load with RuntimeError, so R and Python on Windows cannot exchange a file. A damaged file is refused with RuntimeError before its stored sizes are allocated, and the error names the solver and the file. A refused or failed load changes nothing, and the solver keeps its thread budget and tie band.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> None:
        """
        Bind the solver to other arrays X and D of the same sizes, such as the to_numpy() views of a memory-mapped copy of the data. A reader rebinds to any such arrays, also to arrays that are not writable. A writer that holds X and D preprocessed rebinds only to its own, because it writes them back through its views, and restore() gives them back first. A refused call raises ValueError and changes nothing. The solver holds the arrays it is bound to and lets go of the ones of an earlier reconnect(); the arrays of the construction stay held until the solver is deleted. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader. The path stays readable, and execute_step() raises RuntimeError until reconnect() binds arrays in the standardized state of the solver.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        restore() on X and D that are not writable: a no-op for a reader. A writer that holds X and D preprocessed raises ValueError for them. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Exchangeable-tie band of the greedy solvers (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS); alpha <= 0 turns it off. The path solvers, the elastic nets and their augmented twins among them, and the stepwise and stagewise solvers ignore it.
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
        Set the numerical tolerance used for internal numeric comparisons, positive and finite. Another value raises ValueError, and the tolerance stays as it was.
        """
    def solver_type_to_string(self) -> str:
        """
        The tag that the texts of the solver start with: the name of its enumerator of TSolverType, except TENETAug (TENET_AUG), TIENETAug (TIENET_AUG), and TNCGMP_LineSearch or TNCGMP_FullyCorrective (TNCGMP with the variant LINE_SEARCH or FULLY_CORRECTIVE).
        """
class TSolverNCGMP:
    """
    Terminating norm-corrective generalized matching pursuit (T-NCGMP) solver. The solver
    implements the norm-corrective generalized matching pursuit of Locatello et al. The option
    ``ncgmp_variant`` chooses the update. LINE_SEARCH moves along one variable, and FULLY_CORRECTIVE
    refits the active set by least squares. For the least-squares loss of the linear model the two
    variants give exactly the paths of T-MP and of T-OMP.

    References
    ----------
    F. Locatello, R. Khanna, M. Tschannen, and M. Jaggi, "A unified optimization view on
      generalized matching pursuit and Frank-Wolfe," in Proc. 20th Int. Conf. Artif. Intell.
      Statist. (AISTATS), Proc. Mach. Learn. Res. vol. 54, 2017, pp. 860–868.
    F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false
      discovery rate control," in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,
      pp. 2511–2515.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions). Reads options.ncgmp_variant (LINE_SEARCH or FULLY_CORRECTIVE) and options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once. The solver copies y, so y may be any array of real numbers.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers. load() expects X and D in the state they were saved in: load into a reader on pre-scaled data, or into a writer constructed with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver until `T_stop` dummies are in the active set. T_stop is a count of 0 or more, and 0 (default) computes the full path. A negative value raises TypeError.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get the indices of the active dummies at the current step, in the merged index space, so they start at get_dummy_start_index() and point at rows of get_beta_path().
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get the indices of the active predictors at the current step (dummies excluded).
        """
    def get_actives(self) -> list[int]:
        """
        Get the indices of the variables that are active at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the estimated Mallows' Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values). Cp = RSS / sigma^2 - n + 2 df, NaN at a step with df >= n,
        with the noise variance sigma^2 = RSS / (n - df) of the last step with n - df > 0 and
        RSS > 0, and NaN in every entry when no step has n - df > 0 and RSS > 0. Every solver takes
        this rule.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallows' Cp values with provided sigma squared: the all-zero start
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
        Get the indices of the variables that are inactive at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the residual vector at the current step, n values (the data rows). The penalty rows
        that TSolverENET, TSolverENETAug and TSolverIENETAug carry internally are left out.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...). A text names a column by its position in the merged index space, counted from 0, and says so with "(0-based)".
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
        Restore the solver state from a binary file created by save(). The loaded solver expects X and D in the state they were saved in. Load into a reader on data in that state, or into a writer built with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError, because it would write its arrays back with the saved statistics. Other sizes of X and D raise ValueError. A file of another solver class raises RuntimeError: a file of this release names its class, and a file of 1.0.3 loads as before. TSolverENETAug and TSolverIENETAug own copies of their data, so they load a state saved on other data with the same numbers of predictors and dummies, also with another n. They also load a file of an earlier release. At lambda2 = 0 it continues as a file of this release. At lambda2 > 0 its coefficients keep the values of that release (TSolverENETAug those of its system built from the raw X and D, TSolverIENETAug those on the standardized scale) and its intercept is 0, while under intercept or precentered its degrees of freedom count the intercept and TSolverIENETAug bounds the active set by n - 1 + M. RSS and R^2 of these two solvers are not stored in the file, so every file gives those of the data rows. A file holds the state of the tie breaker as text in the form of the C++ standard library that wrote it. libstdc++ (GCC: Linux, and R on Windows) writes the 624 words of the state and its position, while libc++ (Clang: macOS) and the Microsoft library (MSVC: Python on Windows) write the 624 words alone. A file of the other form is refused on load with RuntimeError, so R and Python on Windows cannot exchange a file. A damaged file is refused with RuntimeError before its stored sizes are allocated, and the error names the solver and the file. A refused or failed load changes nothing, and the solver keeps its thread budget and tie band.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> None:
        """
        Bind the solver to other arrays X and D of the same sizes, such as the to_numpy() views of a memory-mapped copy of the data. A reader rebinds to any such arrays, also to arrays that are not writable. A writer that holds X and D preprocessed rebinds only to its own, because it writes them back through its views, and restore() gives them back first. A refused call raises ValueError and changes nothing. The solver holds the arrays it is bound to and lets go of the ones of an earlier reconnect(); the arrays of the construction stay held until the solver is deleted. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader. The path stays readable, and execute_step() raises RuntimeError until reconnect() binds arrays in the standardized state of the solver.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        restore() on X and D that are not writable: a no-op for a reader. A writer that holds X and D preprocessed raises ValueError for them. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Exchangeable-tie band of the greedy solvers (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS); alpha <= 0 turns it off. The path solvers, the elastic nets and their augmented twins among them, and the stepwise and stagewise solvers ignore it.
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
        Set the numerical tolerance used for internal numeric comparisons, positive and finite. Another value raises ValueError, and the tolerance stays as it was.
        """
    def solver_type_to_string(self) -> str:
        """
        The tag that the texts of the solver start with: the name of its enumerator of TSolverType, except TENETAug (TENET_AUG), TIENETAug (TIENET_AUG), and TNCGMP_LineSearch or TNCGMP_FullyCorrective (TNCGMP with the variant LINE_SEARCH or FULLY_CORRECTIVE).
        """
class TSolverOMP:
    """
    Terminating orthogonal matching pursuit (T-OMP) solver. Each step adds the variable with the
    largest absolute correlation with the residual and refits the coefficients of the active set
    by least squares. No variable leaves the active set.

    References
    ----------
    Y. C. Pati, R. Rezaiifar, and P. S. Krishnaprasad, "Orthogonal matching pursuit:
      Recursive function approximation with applications to wavelet decomposition," in Proc.
      27th Asilomar Conf. Signals, Syst., Comput., 1993, pp. 40–44,
      doi: 10.1109/ACSSC.1993.342465.
    J. A. Tropp, "Greed is good: Algorithmic results for sparse approximation," IEEE Trans.
      Inf. Theory, vol. 50, no. 10, pp. 2231–2242, 2004, doi: 10.1109/TIT.2004.834793.
    T. Blumensath and M. E. Davies, "On the difference between orthogonal matching pursuit
      and orthogonal least squares," unpublished note, draft of March 29, 2007.
    F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false
      discovery rate control," in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,
      pp. 2511–2515.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions). Reads options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once. The solver copies y, so y may be any array of real numbers.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers. load() expects X and D in the state they were saved in: load into a reader on pre-scaled data, or into a writer constructed with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver until `T_stop` dummies are in the active set. T_stop is a count of 0 or more, and 0 (default) computes the full path. A negative value raises TypeError.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get the indices of the active dummies at the current step, in the merged index space, so they start at get_dummy_start_index() and point at rows of get_beta_path().
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get the indices of the active predictors at the current step (dummies excluded).
        """
    def get_actives(self) -> list[int]:
        """
        Get the indices of the variables that are active at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the estimated Mallows' Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values). Cp = RSS / sigma^2 - n + 2 df, NaN at a step with df >= n,
        with the noise variance sigma^2 = RSS / (n - df) of the last step with n - df > 0 and
        RSS > 0, and NaN in every entry when no step has n - df > 0 and RSS > 0. Every solver takes
        this rule.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallows' Cp values with provided sigma squared: the all-zero start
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
        Get the indices of the variables that are inactive at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the residual vector at the current step, n values (the data rows). The penalty rows
        that TSolverENET, TSolverENETAug and TSolverIENETAug carry internally are left out.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...). A text names a column by its position in the merged index space, counted from 0, and says so with "(0-based)".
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
        Restore the solver state from a binary file created by save(). The loaded solver expects X and D in the state they were saved in. Load into a reader on data in that state, or into a writer built with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError, because it would write its arrays back with the saved statistics. Other sizes of X and D raise ValueError. A file of another solver class raises RuntimeError: a file of this release names its class, and a file of 1.0.3 loads as before. TSolverENETAug and TSolverIENETAug own copies of their data, so they load a state saved on other data with the same numbers of predictors and dummies, also with another n. They also load a file of an earlier release. At lambda2 = 0 it continues as a file of this release. At lambda2 > 0 its coefficients keep the values of that release (TSolverENETAug those of its system built from the raw X and D, TSolverIENETAug those on the standardized scale) and its intercept is 0, while under intercept or precentered its degrees of freedom count the intercept and TSolverIENETAug bounds the active set by n - 1 + M. RSS and R^2 of these two solvers are not stored in the file, so every file gives those of the data rows. A file holds the state of the tie breaker as text in the form of the C++ standard library that wrote it. libstdc++ (GCC: Linux, and R on Windows) writes the 624 words of the state and its position, while libc++ (Clang: macOS) and the Microsoft library (MSVC: Python on Windows) write the 624 words alone. A file of the other form is refused on load with RuntimeError, so R and Python on Windows cannot exchange a file. A damaged file is refused with RuntimeError before its stored sizes are allocated, and the error names the solver and the file. A refused or failed load changes nothing, and the solver keeps its thread budget and tie band.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> None:
        """
        Bind the solver to other arrays X and D of the same sizes, such as the to_numpy() views of a memory-mapped copy of the data. A reader rebinds to any such arrays, also to arrays that are not writable. A writer that holds X and D preprocessed rebinds only to its own, because it writes them back through its views, and restore() gives them back first. A refused call raises ValueError and changes nothing. The solver holds the arrays it is bound to and lets go of the ones of an earlier reconnect(); the arrays of the construction stay held until the solver is deleted. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader. The path stays readable, and execute_step() raises RuntimeError until reconnect() binds arrays in the standardized state of the solver.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        restore() on X and D that are not writable: a no-op for a reader. A writer that holds X and D preprocessed raises ValueError for them. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Exchangeable-tie band of the greedy solvers (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS); alpha <= 0 turns it off. The path solvers, the elastic nets and their augmented twins among them, and the stepwise and stagewise solvers ignore it.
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
        Set the numerical tolerance used for internal numeric comparisons, positive and finite. Another value raises ValueError, and the tolerance stays as it was.
        """
    def solver_type_to_string(self) -> str:
        """
        The tag that the texts of the solver start with: the name of its enumerator of TSolverType, except TENETAug (TENET_AUG), TIENETAug (TIENET_AUG), and TNCGMP_LineSearch or TNCGMP_FullyCorrective (TNCGMP with the variant LINE_SEARCH or FULLY_CORRECTIVE).
        """
class TSolverOOLS:
    """
    Terminating orthogonal least squares (T-OLS) solver. The solver works as T-OMP with another
    selection rule. The correlation of a candidate with the residual is divided by the norm of the
    part of the candidate that is orthogonal to the active set. A step costs one pass over the
    candidates, as for T-OMP.

    References
    ----------
    S. Chen, S. A. Billings, and W. Luo, "Orthogonal least squares methods and their
      application to non-linear system identification," Int. J. Control, vol. 50, no. 5,
      pp. 1873–1896, 1989, doi: 10.1080/00207178908953472.
    T. Blumensath and M. E. Davies, "On the difference between orthogonal matching pursuit
      and orthogonal least squares," unpublished note, draft of March 29, 2007.
    F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false
      discovery rate control," in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026,
      pp. 2511–2515.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions). Reads options.exch_tie_alpha / exch_tie_floor, the exchangeable-tie band.

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once. The solver copies y, so y may be any array of real numbers.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers. load() expects X and D in the state they were saved in: load into a reader on pre-scaled data, or into a writer constructed with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays and are accessed zero-copy. A solver with normalize=True or intercept=True standardizes X and D in place, which needs writable arrays. With normalize=False and intercept=False it only reads them and accepts arrays that are not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver until `T_stop` dummies are in the active set. T_stop is a count of 0 or more, and 0 (default) computes the full path. A negative value raises TypeError.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Get the integer codes for actions taken at each step. Entries follow the R lars convention: 1-based signed indices, +(j+1) for the addition and -(j+1) for the removal of 0-based variable j (decode with abs(a) - 1).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Get the indices of the active dummies at the current step, in the merged index space, so they start at get_dummy_start_index() and point at rows of get_beta_path().
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Get the indices of the active predictors at the current step (dummies excluded).
        """
    def get_actives(self) -> list[int]:
        """
        Get the indices of the variables that are active at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the estimated Mallows' Cp values: the all-zero start first, then one per step
        (get_num_steps() + 1 values). Cp = RSS / sigma^2 - n + 2 df, NaN at a step with df >= n,
        with the noise variance sigma^2 = RSS / (n - df) of the last step with n - df > 0 and
        RSS > 0, and NaN in every entry when no step has n - df > 0 and RSS > 0. Every solver takes
        this rule.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Get the estimated Mallows' Cp values with provided sigma squared: the all-zero start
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
        Get the indices of the variables that are inactive at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
        Get the residual vector at the current step, n values (the data rows). The penalty rows
        that TSolverENET, TSolverENETAug and TSolverIENETAug carry internally are left out.
        """
    def get_rss(self) -> list[float]:
        """
        Get the residual sum of squares: the all-zero start first, then one per step
        (get_num_steps() + 1 values).
        """
    def get_warnings(self) -> list[str]:
        """
        Get all recorded warnings (dropped columns, collinear rejections, ...). A text names a column by its position in the merged index space, counted from 0, and says so with "(0-based)".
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
        Restore the solver state from a binary file created by save(). The loaded solver expects X and D in the state they were saved in. Load into a reader on data in that state, or into a writer built with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError, because it would write its arrays back with the saved statistics. Other sizes of X and D raise ValueError. A file of another solver class raises RuntimeError: a file of this release names its class, and a file of 1.0.3 loads as before. TSolverENETAug and TSolverIENETAug own copies of their data, so they load a state saved on other data with the same numbers of predictors and dummies, also with another n. They also load a file of an earlier release. At lambda2 = 0 it continues as a file of this release. At lambda2 > 0 its coefficients keep the values of that release (TSolverENETAug those of its system built from the raw X and D, TSolverIENETAug those on the standardized scale) and its intercept is 0, while under intercept or precentered its degrees of freedom count the intercept and TSolverIENETAug bounds the active set by n - 1 + M. RSS and R^2 of these two solvers are not stored in the file, so every file gives those of the data rows. A file holds the state of the tie breaker as text in the form of the C++ standard library that wrote it. libstdc++ (GCC: Linux, and R on Windows) writes the 624 words of the state and its position, while libc++ (Clang: macOS) and the Microsoft library (MSVC: Python on Windows) write the 624 words alone. A file of the other form is refused on load with RuntimeError, so R and Python on Windows cannot exchange a file. A damaged file is refused with RuntimeError before its stored sizes are allocated, and the error names the solver and the file. A refused or failed load changes nothing, and the solver keeps its thread budget and tie band.
        """
    def reconnect(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"]) -> None:
        """
        Bind the solver to other arrays X and D of the same sizes, such as the to_numpy() views of a memory-mapped copy of the data. A reader rebinds to any such arrays, also to arrays that are not writable. A writer that holds X and D preprocessed rebinds only to its own, because it writes them back through its views, and restore() gives them back first. A refused call raises ValueError and changes nothing. The solver holds the arrays it is bound to and lets go of the ones of an earlier reconnect(); the arrays of the construction stay held until the solver is deleted. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        Undo the solver's in-place centering/scaling of X and D (a writer, see the constructor) and release its claim on the buffers, so that a later writer may take them; y is not modified. No-op for a reader. The path stays readable, and execute_step() raises RuntimeError until reconnect() binds arrays in the standardized state of the solver.
        """
    @typing.overload
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]) -> None:
        """
        restore() on X and D that are not writable: a no-op for a reader. A writer that holds X and D preprocessed raises ValueError for them. An array of another layout or type raises TypeError, and numpy.asfortranarray() converts it once.
        """
    def save(self, filename: str) -> None:
        """
        Serialize calculation state directly to disk utilizing Cereal.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Exchangeable-tie band of the greedy solvers (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS); alpha <= 0 turns it off. The path solvers, the elastic nets and their augmented twins among them, and the stepwise and stagewise solvers ignore it.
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
        Set the numerical tolerance used for internal numeric comparisons, positive and finite. Another value raises ValueError, and the tolerance stays as it was.
        """
    def solver_type_to_string(self) -> str:
        """
        The tag that the texts of the solver start with: the name of its enumerator of TSolverType, except TENETAug (TENET_AUG), TIENETAug (TIENET_AUG), and TNCGMP_LineSearch or TNCGMP_FullyCorrective (TNCGMP with the variant LINE_SEARCH or FULLY_CORRECTIVE).
        """
FULLY_CORRECTIVE: NCGMPVariant  # value = <NCGMPVariant.FULLY_CORRECTIVE: 1>
LINE_SEARCH: NCGMPVariant  # value = <NCGMPVariant.LINE_SEARCH: 0>
