"""
LARS-based T-Solvers
"""
from __future__ import annotations
import numpy
import numpy.typing
import scipy.sparse
import trexselector._core.tsolvers.ad
import typing
__all__: list[str] = ['TSolverENET', 'TSolverENETAug', 'TSolverIENET', 'TSolverIENETAug', 'TSolverLARS', 'TSolverLASSO', 'TSolverStagewise', 'TSolverStepwise', 'TSolverTIKNET']
class TSolverENET:
    """
    Terminating elastic net (T-ENET) solver, computed along the native LARS-EN path. The penalty
    is the L1 norm plus ``lambda2`` times the squared L2 norm, and ``lambda2 = 0`` gives the T-LASSO
    path. RSS, R^2 and ``get_residuals()`` count the n data rows, the fit of the naive elastic net,
    and Mallows' Cp takes the rule of ``get_cp()`` that every solver takes.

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
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions). Reads options.lambda2, the secondary L2 penalty (default 0: the lasso path).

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
    def get_alpha(self) -> float:
        """
        Get the elastic net mixing parameter alpha = lambda1 / (lambda1 + lambda2), with lambda1 the current level after the last step (1 before the first step).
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
    def get_cycling_ratio(self) -> float:
        """
        Get the cycling ratio (removals / additions), 0 before the first addition.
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
    def get_lambda(self) -> list[float]:
        """
        Get the regularization parameter sequence, one value per step: the knot at its start, the max correlation that the step uses.
        """
    def get_lambda2(self) -> float:
        """
        Get the ridge penalty lambda2 used.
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
        Get the total number of variable removals during the solution path.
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
class TSolverENETAug:
    """
    Terminating elastic net (T-ENET-Aug) solver by row augmentation. The ridge penalty is written
    into an augmented data system of n + p + L rows, which an inner T-LASSO path solves, or a pure
    T-LARS path when ``tenet_aug_use_lars`` is set. The T-Rex+GVS selector of the 1.x versions built
    the elastic net in this way. The solver owns the augmented copies, so its memory grows by
    (n + p + L)(p + L + 1) numbers for ``lambda2 > 0``.

    The solver standardizes its own copies of X, D and y as TSolverENET does in place (``normalize``,
    ``intercept``, ``scaling_mode``), counts the intercept under ``intercept`` or ``precentered`` as
    TSolverENET does, keeps the dropped columns out of the inner path and gives the coefficients and
    the intercept on the original scale of X and D. RSS, R^2, Cp and ``get_residuals()`` count the n
    data rows, not the ridge rows, as TSolverENET does. The solver logs the drop warnings of the
    standardization, but not the warning on already preprocessed X or D, because it never writes the
    caller's X, D or y. Its path equals that of TSolverENET in exact arithmetic when ``precentered``
    is set only on centered X, D and y, and numerically on data without ties or collinearity inside
    the tolerance. The pure-LARS inner path stays outside this equivalence. X, D and y stay
    unchanged.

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
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on copies of X, D and y; every other input comes from `options` (TSolverOptions). Reads options.lambda2, the preprocessing flags (normalize, intercept, scaling_mode) of its own copies, options.precentered, and options.tenet_aug_use_lars (pure-LARS inner path).

        X and D are Fortran-ordered float64 arrays. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once. The solver copies X, D and y, standardizes its own copies under normalize and intercept, and never writes X, D or y, so restore() has nothing to give back. X and D that are not writable are accepted with normalize=False and intercept=False only, and ValueError is raised otherwise. load() accepts a state saved on other data with the same numbers of predictors and dummies, also with another n.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays. TSolverENETAug and TSolverIENETAug standardize copies of X and D and never write them. They accept arrays that are not writable with normalize=False and intercept=False. Otherwise ValueError is raised.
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
    def get_alpha(self) -> float:
        """
        Get the elastic net mixing parameter alpha = lambda1 / (lambda1 + lambda2), with lambda1 the current level after the last step, the max correlation of the active columns of the inner solver (1 before the first step).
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
    def get_lambda(self) -> list[float]:
        """
        Get the regularization parameter sequence, one value per step: the knot at its start, the max correlation that the step of the inner solver uses.
        """
    def get_lambda2(self) -> float:
        """
        Get the ridge penalty lambda2 used.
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
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], groups: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y with a 0-based group id per original variable (`groups`, length p); every other input comes from `options` (TSolverOptions). Reads options.lambda2, the group-ridge penalty.

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once. The solver copies y, so y may be any array of real numbers.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers. load() expects X and D in the state they were saved in: load into a reader on pre-scaled data, or into a writer constructed with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], groups: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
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
    def get_cycling_ratio(self) -> float:
        """
        Get the cycling ratio (removals / additions), 0 before the first addition.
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
        Get the indices of the variables that are inactive at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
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
    def get_num_removals(self) -> int:
        """
        Get the total number of variable removals during the solution path.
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
    def set_kahan_refresh_interval(self, interval: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the Kahan summation refresh interval (call before execute_step), at least 1. An interval of 0 raises ValueError, and the interval stays as it was. An interval above 100 is taken with a warning.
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
class TSolverIENETAug:
    """
    Terminating informed elastic net (T-IENET-Aug) solver by row augmentation. The group-ridge
    penalty is written into the data as one augmented row per group, scaled by the square root of
    ``lambda2``, and an inner T-LASSO path solves the augmented system, or a pure T-LARS path when
    ``tenet_aug_use_lars`` is set. The T-Rex+GVS selector runs it for the type IEN with the solver
    type TIENET_AUG.

    The solver standardizes its own copies of X, D and y as TSolverIENET does in place
    (``normalize``, ``intercept``, ``scaling_mode``), keeps the dropped columns out of the inner path
    and gives the coefficients and the intercept on the original scale of X and D. It bounds the
    active set by n - 1 + M under ``intercept`` or ``precentered`` and by n + M without them (n - 1
    or n at ``lambda2 = 0``), as TSolverIENET does. RSS, R^2, Cp and ``get_residuals()`` count the n
    data rows, not the group-ridge rows, as TSolverIENET does. The solver logs the drop warnings of
    the standardization, but not the warning on already preprocessed X or D, because it never writes
    the caller's X, D or y. Its path equals that of TSolverIENET in exact arithmetic when
    ``precentered`` is set only on centered X, D and y, and numerically on data without ties or
    collinearity inside the tolerance. The pure-LARS inner path stays outside this equivalence. X, D
    and y stay unchanged.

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
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], groups: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the augmented-LASSO Informed Elastic Net solver on copies of X, D and y with a 0-based group id per original variable (`groups`, length p); reads options.lambda2 (the group-ridge penalty), the preprocessing flags (normalize, intercept, scaling_mode) of its own copies, options.precentered, and options.tenet_aug_use_lars.

        X and D are Fortran-ordered float64 arrays. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once. The solver copies X, D and y, standardizes its own copies under normalize and intercept, and never writes X, D or y, so restore() has nothing to give back. X and D that are not writable are accepted with normalize=False and intercept=False only, and ValueError is raised otherwise. load() accepts a state saved on other data with the same numbers of predictors and dummies, also with another n.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], groups: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver on X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Both must be Fortran-contiguous float64 arrays. TSolverENETAug and TSolverIENETAug standardize copies of X and D and never write them. They accept arrays that are not writable with normalize=False and intercept=False. Otherwise ValueError is raised.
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
    def get_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Get the 0-based group id per original variable (length p).
        """
    def get_inactives(self) -> list[int]:
        """
        Get the indices of the variables that are inactive at the current step, predictors and dummies, in the merged index space. The dummies start at get_dummy_start_index().
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> float:
        """
        Retrieves the calculated model intercept for a specific step.
        """
    def get_lambda(self) -> list[float]:
        """
        Get the regularization parameter sequence, one value per step: the knot at its start, the max correlation that the step of the inner solver uses.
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
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions). Plain T-LARS reads no family hyperparameter.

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
    def set_kahan_refresh_interval(self, interval: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the Kahan summation refresh interval (call before execute_step), at least 1. An interval of 0 raises ValueError, and the interval stays as it was. An interval above 100 is taken with a warning.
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
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions).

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
    def get_cycling_ratio(self) -> float:
        """
        Get the cycling ratio (removals / additions), 0 before the first addition.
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
    def get_num_removals(self) -> int:
        """
        Get the total number of variable removals during the solution path.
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
    def set_kahan_refresh_interval(self, interval: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the Kahan summation refresh interval (call before execute_step), at least 1. An interval of 0 raises ValueError, and the interval stays as it was. An interval above 100 is taken with a warning.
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
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions).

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
    def get_cycling_ratio(self) -> float:
        """
        Get the cycling ratio (removals / additions), 0 before the first addition.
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
    def set_kahan_refresh_interval(self, interval: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the Kahan summation refresh interval (call before execute_step), at least 1. An interval of 0 raises ValueError, and the interval stays as it was. An interval above 100 is taken with a warning.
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
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y; every other input comes from `options` (TSolverOptions).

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
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], tikhonov_K: scipy.sparse.csc_matrix, options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
        """
        Initializes the solver via zero-copy views of X and D and a copy of y with the p x p PSD Tikhonov matrix K (a scipy.sparse matrix or a dense array, which is converted to a sparse matrix); every other input comes from `options` (TSolverOptions). Reads options.lambda2, the quadratic penalty weight; FOLDED dummy coupling only (D.cols() a multiple of X.cols() when lambda2 > 0).

        X and D are Fortran-ordered float64 arrays, which the solver shares without a copy. An array of another layout or type is refused with TypeError, and numpy.asfortranarray() converts it once. The solver copies y, so y may be any array of real numbers.

        In-place contract: with normalize=True or intercept=True the solver is a WRITER. It centers/scales the columns of X and D IN PLACE through the views, keeps the statistics itself and holds a claim on both buffers until restore() or destruction, both of which write X and D back (restore() is idempotent and must be given the same arrays); constructing a second writer (T-solver or T-Rex selector) on a claimed buffer raises RuntimeError, because a second in-place transformation moves the data by rounding. With normalize=False and intercept=False the solver is a READER: it runs as constructed and never touches the buffers. A pipeline with several solvers on one buffer should pre-scale once in front (LpNormScaler) and construct the solvers as readers. load() expects X and D in the state they were saved in: load into a reader on pre-scaled data, or into a writer constructed with the same options on the same data, which keeps the duty to write back. A writer on other data or with other options raises RuntimeError. y is never written (the solver centers an internal copy). A READER also accepts X and D that are not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY (Fortran-contiguous float64, zero-copy); a WRITER raises ValueError for them.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], tikhonov_K: scipy.sparse.csc_matrix, options: trexselector._core.tsolvers.ad.TSolverOptions = ...) -> None:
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
    def get_cycling_ratio(self) -> float:
        """
        Get the cycling ratio (removals / additions), 0 before the first addition.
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
    def get_kahan_refresh_interval(self) -> int:
        """
        Get the current Kahan summation refresh interval.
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
    def get_num_removals(self) -> int:
        """
        Get the total number of variable removals during the solution path.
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
    def get_tikhonov_K(self) -> scipy.sparse.csc_matrix:
        """
        The Tikhonov matrix K as a sparse p x p matrix (scipy.sparse.csc_matrix).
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
    def set_kahan_refresh_interval(self, interval: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the Kahan summation refresh interval (call before execute_step), at least 1. An interval of 0 raises ValueError, and the interval stays as it was. An interval above 100 is taken with a warning.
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
