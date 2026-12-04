from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import inspect
import warnings

from importlib.metadata import PackageNotFoundError, version as _pkg_version

import numpy as np

try:
    __version__ = _pkg_version("trexselector")
except PackageNotFoundError:  # Running from a source tree without install
    __version__ = "0+unknown"

from . import metrics
from . import ml_methods
from . import tsolvers
from . import utils

# The controls, results, enumerations and helper functions are those of the compiled
# extension, exported by trex_selector_methods.ad. The vd / sd families, once bound, stay
# under trex_selector_methods.vd / .sd.
from . import trex_selector_methods
from .trex_selector_methods.ad import (
    LLoopStrategy, ScalingMode, TRexControl, TRexResult,
    TRexDAControl, DAMethod, BTSelectionMode, TRexDAResult,
    TRexGVSControl, GVSType, ENSolverType, GVSLambda2Method, TRexGVSResult,
    TRexScreeningControl, ScreeningMethod, TRexScreeningResult,
    TRexBiobankScreeningControl, TRexBiobankScreeningResult, TRexBiobankScreeningStatistics,
    TSolverType, TSolverParams, DummyDistribution,
    SPCAMode, TRexSPCAControl, TRexSPCAResult,
    Lambda2CVDiagnostics,
    TikhonovLambda2Method, PilotStatistic, TikhonovPenaltyStructure,
    Lambda2PickInfo, Lambda2PilotResult, Lambda2Probe, Lambda2PowerRuleResult, DummyClusters,
    TRexTikhonovControl, TRexTikhonovResult,
    gamma_to_K, build_group_centering_K, default_lambda2_grid,
    normalize_design, NormalizedDesign, NormalizationParams,
)
# The selector classes and the two power rules of the extension are private. The classes and
# functions of this module wrap them and are the public ones, also under trex_selector_methods.ad.
from ._core.trex_selector_methods.ad import (
    TRexSelector as PyTRexSelector,
    TRexDASelector as PyTRexDASelector,
    TRexGVSSelector as PyTRexGVSSelector,
    TRexScreeningSelector as PyTRexScreeningSelector,
    TRexBiobankScreeningSelector as PyBiobankScreeningSelector,
    TRexSPCASelector as PyTRexSPCASelector,
    TRexTikhonovSelector as PyTRexTikhonovSelector,
    tikhonov_lambda2_power_rule as _tikhonov_lambda2_power_rule,
    gvs_lambda2_power_rule as _gvs_lambda2_power_rule,
)
from ._deprecation import (alias_keywords, refuse_arguments, refuse_earlier_order, refuse_old_call,
                           removed_keywords, required_arguments)


def _one_control(keyword: str):
    """Decorator that refuses the call of 1.0, which passed a base control behind the control of the
    method. It also catches the call with every argument, which has one more than the function takes."""
    return refuse_earlier_order("seed", TRexControl,
                                f"the fields of {keyword}, such as {keyword}.K, and pass the seed behind {keyword}")


def _validate_core_solver_type(trex_control: "TRexControl") -> None:
    """Reject solver types the core dispatch cannot serve, at construction.

    The shared C++ dispatch throws the same guidance at SELECT time, but from
    inside the OpenMP experiment loop, where the exception cannot cross the
    region boundary and terminates the process instead of raising. Used by
    the plain/DA/screening/biobank wrappers; the GVS wrapper deliberately
    bypasses it (the IEN family is exactly its vocabulary).
    """
    st = trex_control.solver_type
    if st == TSolverType.TIENET:
        raise ValueError(
            'solver_type = TIENET is a GVS-only solver (needs a group '
            'assignment); use TRexGVSSelector with gvs_type = IEN.')
    if st == TSolverType.TIENET_AUG:
        raise ValueError(
            'solver_type = TIENET_AUG is a GVS-only solver; use '
            'TRexGVSSelector with gvs_type = IEN.')
    if st == TSolverType.TIKNET:
        raise ValueError(
            'solver_type = TIKNET needs a Tikhonov penalty matrix; use '
            'TRexTikhonovSelector.')


def _with_core_notes(core_cls):
    """Class decorator: append the notes and the references of the core class.

    The binding docstring of the core class holds the notes of a selector and
    its rendered reference list. The selector of the package root takes both
    from there, so the text has one source.
    """
    def decorate(cls):
        own = inspect.cleandoc(cls.__doc__ or "")
        lines = inspect.cleandoc(core_cls.__doc__ or "").splitlines()
        # First section heading: a title line above a line of dashes
        start = next((i for i in range(len(lines) - 1)
                      if lines[i].strip() and lines[i + 1].strip()
                      and set(lines[i + 1].strip()) == {"-"}), None)
        if own and start is not None:
            cls.__doc__ = own + "\n\n" + "\n".join(lines[start:]) + "\n"
        return cls
    return decorate


@_with_core_notes(PyTRexSelector)
class TRexSelector:
    """
    T-Rex Selector: FDR-controlled variable selection via dummy comparison.

    X is used without a copy when it is a Fortran-contiguous float64 array, for
    example the ``to_numpy()`` view of a ``MemoryMappedMatrix``. The selector
    standardizes X in place and restores it, so X must be writable. Under
    ``ScalingMode.NONE`` it writes nothing into X and accepts an array that is not
    writable, for example the view of a file opened with ``AccessMode.READ_ONLY``.
    The selectors derived from this class follow the same rule.

    Parameters
    ----------
    X : numpy.ndarray of shape (n, p)
        Design matrix.
    y : numpy.ndarray of shape (n,)
        Response vector. The selector works on a copy of it.
    tFDR : float, default 0.1
        Target FDR level in [0, 1].
    trex_control : TRexControl, optional
        Control parameters of the T-Rex selector. The defaults apply when it
        is omitted.
    seed : int, default -1
        Random seed. A seed of 0 or more makes the run deterministic and
        reproducible: the same seed draws the same dummies. A negative seed
        draws them from the hardware entropy source, and the run is not
        reproducible bit by bit. A Monte Carlo study gives every trial a seed
        of its own, or uses -1.
    verbose : bool, default True
        Whether to print progress.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, tFDR: float = 0.1,
                 trex_control: TRexControl | None = None,
                 seed: int = -1, verbose: bool = True):

        # Validate data types and ensure Fortran contiguity for Eigen
        # Eigen Map defaults to ColumnMajor (Fortran order)
        self.X = np.asfortranarray(X, dtype=np.float64)
        self.y = np.asfortranarray(y, dtype=np.float64)

        if trex_control is None:
            trex_control = TRexControl()
        _validate_core_solver_type(trex_control)

        self._selector = PyTRexSelector(self.X, self.y, tFDR, trex_control, seed, verbose)

    def select(self) -> TRexResult:
        """
        Executes the T-Rex selector algorithm.
        Releases the GIL to allow underlying C++ OpenMP multithreading to run in parallel.

        A selector runs once: ``select()`` gives ``X`` back when it ends, so a
        second call raises ``RuntimeError`` instead of running on a design that
        is no longer standardized. Construct a new selector to run again. A
        ``select()`` that ends with an error gives ``X`` back at once (original
        scale) and retires the selector as well.

        The T-loop raises the stopping time until the FDP estimate at the
        highest voting level exceeds ``tFDR``, or until its bound or the
        stagnation stop ends it, and ``T_stop`` is where it stopped. The selection
        is the cell with the largest number of selected
        variables among the stopping times 1 to ``T_stop - 1`` (the stopping
        time 1 for ``T_stop = 1``) and the voting levels whose FDP estimate
        does not exceed ``tFDR``. Among equal counts the highest voting level
        wins, then the latest stopping time. The voting level of that cell is
        ``v_thresh`` and its stopping time is ``T_star``, which is therefore
        below ``T_stop``, mostly by one and sometimes by more. When no cell
        satisfies the constraint the selection is empty, ``v_thresh`` is 1
        and ``T_star`` is 0.

        Returns
        -------
        TRexResult
            The selected variables and the matrices of the calibration.
        """
        return self._selector.select()

    def get_result(self) -> TRexResult:
        """
        The result of the run, as ``select()`` returned it.

        The result is assembled from the state of the selector at every call,
        so keep the returned object when it is read more than once. Before
        ``select()`` the matrices are empty and ``T_stop`` and ``T_star`` are 0.
        A derived selector returns its own result type.

        Returns
        -------
        TRexResult
            The selected variables and the matrices of the calibration.
        """
        return self._selector.get_result()

    def restore(self) -> None:
        """
        Give X back before select(): undo the in-place normalization applied at
        construction and release the buffer claim.

        Idempotent, and a no-op after select() (which restores X itself). A
        restored selector cannot run: select() then raises RuntimeError,
        construct a new one. Without it, an unselected selector gives X back
        only when it is garbage-collected.
        """
        self._selector.restore()

    @property
    def tFDR(self) -> float:
        """Target FDR level."""
        return self._selector.get_tFDR()

    @property
    def K(self) -> int:
        """Number of random experiments."""
        return self._selector.get_K()

    @property
    def max_dummy_multiplier(self) -> int:
        """Cap of the dummy multiplier that the selector runs with, a multiplier and
        not a number of dummies."""
        return self._selector.get_max_dummy_multiplier()

    @property
    def use_max_T_stop(self) -> bool:
        """Whether the bound on the stopping time is on: the T-loop then ends at
        ceiling(n / 2) at the latest. The value is a flag, not a stopping time."""
        return self._selector.get_use_max_T_stop()

    @property
    def tloop_stagnation_stop(self) -> bool:
        """Whether the stagnation stop of the T-loop is on. A control that leaves it
        open is resolved by the solver family at construction, so the value is
        always definite."""
        return self._selector.get_tloop_stagnation_stop()

    @property
    def num_dummies(self) -> int:
        """Number of dummies used by the last select() (the L-loop's calibration)."""
        return self._selector.get_num_dummies()

    @property
    def num_selected(self) -> int:
        """Number of selected variables."""
        return self._selector.get_num_selected()

    @property
    def T_stop(self) -> int:
        """Stopping time: the number of included dummies at which the T-loop stopped,
        so the random experiments ran until ``T_stop`` dummies were included. For
        ``T_stop > 1`` it is not the stopping time of the selection, which is
        ``T_star``."""
        return self._selector.get_T_stop()

    @property
    def T_star(self) -> int:
        """Stopping time T* of the selection: the selected variables are those whose
        relative occurrence at ``T_star`` dummies exceeds ``v_thresh``. It lies
        between 1 and ``max(T_stop - 1, 1)``, mostly at ``T_stop - 1`` and
        sometimes earlier (see ``select()``). 0 before a run and when no cell
        satisfies the FDP constraint."""
        return self._selector.get_T_star()

    @property
    def dummy_multiplier_L(self) -> int:
        """Calibrated dummy multiplier L (the selector uses L * p dummies)."""
        return self._selector.get_dummy_multiplier_L()

    @property
    def v_thresh(self) -> float:
        """Voting threshold of the selection."""
        return self._selector.get_v_thresh()

    @property
    def voting_grid(self) -> np.ndarray:
        """Voting levels 0.5, 0.5 + 1/K, ... below 1, closed by 1 - eps, that the
        selection searches."""
        return self._selector.get_voting_grid()

    @property
    def FDP_hat_mat(self) -> np.ndarray:
        """Estimated FDP per stopping time (rows) and voting level (columns),
        ``T_stop`` rows."""
        return self._selector.get_FDP_hat_mat()

    @property
    def Phi_mat(self) -> np.ndarray:
        """Relative occurrences of the variables over the K random experiments per
        stopping time (rows), ``T_stop`` rows."""
        return self._selector.get_Phi_mat()

    @property
    def R_mat(self) -> np.ndarray:
        """Number of selected variables per stopping time (rows) and voting level
        (columns). It has ``T_stop - 1`` rows, the stopping time ``T_stop`` is not
        part of it, and one row for ``T_stop = 1``."""
        return self._selector.get_R_mat()

    @property
    def Phi_prime(self) -> np.ndarray:
        """Calibrated relative occurrences that enter the FDP estimate (length p),
        at most 1 and possibly negative."""
        return self._selector.get_Phi_prime()

    @property
    def X_means(self) -> np.ndarray:
        """Column means of ``X`` that the selector subtracted (zeros under
        ``ScalingMode.NONE``)."""
        return self._selector.get_X_means()

    @property
    def X_scales(self) -> np.ndarray:
        """Scale divisors of the columns of ``X``: the L2 norms of the centered columns
        under ``ScalingMode.L2``, the sample standard deviations under ``ZSCORE``,
        ones under ``NONE``."""
        return self._selector.get_X_scales()

    @property
    def y_mean(self) -> float:
        """Mean of ``y`` that the selector subtracted (0 under ``ScalingMode.NONE``)."""
        return self._selector.get_y_mean()

    @property
    def selected_var(self) -> np.ndarray:
        """Selection indicator (length p, 1 = selected)."""
        return self._selector.get_selected_var()

    @property
    def selected_indices(self) -> list[int]:
        """0-based indices of the selected variables."""
        return self._selector.get_selected_indices()


@_with_core_notes(PyTRexDASelector)
class TRexDASelector(TRexSelector):
    """
    Dependency-aware T-Rex selector (T-Rex+DA): FDR-controlled variable
    selection for dependent variables.

    Parameters
    ----------
    X : numpy.ndarray of shape (n, p)
        Design matrix, used as described for ``TRexSelector``.
    y : numpy.ndarray of shape (n,)
        Response vector.
    tFDR : float, default 0.1
        Target FDR level.
    da_control : TRexDAControl, optional
        Control parameters: the settings of ``TRexControl`` and those of the
        dependency-aware correction, on one level. The defaults apply when it
        is omitted.
    seed : int, default -1
        Random seed. A negative value gives a run that is not reproducible.
    verbose : bool, default True
        Whether to print progress.
    """
    @removed_keywords(trex_control="the fields of da_control, such as da_control.K")
    @_one_control("da_control")
    def __init__(self, X: np.ndarray, y: np.ndarray, tFDR: float = 0.1,
                 da_control: TRexDAControl | None = None,
                 seed: int = -1, verbose: bool = True):

        self.X = np.asfortranarray(X, dtype=np.float64)
        self.y = np.asfortranarray(y, dtype=np.float64)

        if da_control is None:
            da_control = TRexDAControl()
        _validate_core_solver_type(da_control)

        self._selector: PyTRexDASelector = PyTRexDASelector(self.X, self.y, tFDR,
                                                            da_control,
                                                            seed, verbose)

    def select(self) -> TRexDAResult:
        """
        Run the selector. A selector runs once: a second call raises
        ``RuntimeError``, see ``TRexSelector.select``.

        Returns
        -------
        TRexDAResult
            The selection with the record of the dependency estimation.
        """
        self._selector.select()
        return self._selector.get_result()

    def get_result(self) -> TRexDAResult:
        """The ``TRexDAResult`` of the last ``select()``: the ``TRexResult`` with the
        record of the dependency estimation."""
        return self._selector.get_result()

    @property
    def da_method_used(self) -> DAMethod:
        """Dependency-aware method of the last run, ``PRIOR_GROUPS`` when prior groups were
        supplied. The field of the same name of ``TRexDAResult``, as the six that follow."""
        return self._selector.get_da_method_used()

    @property
    def corr_coef_used(self) -> float:
        """Correlation coefficient of AR1 and EQUI in the last run: the supplied value, or
        the estimate from the data when -2 requested it."""
        return self._selector.get_corr_coef_used()

    @property
    def rho_grid(self) -> np.ndarray:
        """Grid of correlation thresholds of BT, NN and PRIOR_GROUPS. Empty for AR1 and EQUI."""
        return self._selector.get_rho_grid()

    @property
    def rho_thresh(self) -> float:
        """Correlation threshold of the selected cell of the calibration grid. -2 for AR1
        and EQUI and when no cell meets the target."""
        return self._selector.get_rho_thresh()

    @property
    def FDP_hat_array_bt(self) -> list[np.ndarray]:
        """FDP estimates of BT, NN and PRIOR_GROUPS: one matrix per correlation threshold.
        Empty for AR1 and EQUI."""
        return self._selector.get_FDP_hat_array_bt()

    @property
    def Phi_array_bt(self) -> list[np.ndarray]:
        """Dependency-aware relative occurrences of BT, NN and PRIOR_GROUPS: one matrix per
        correlation threshold. Empty for AR1 and EQUI."""
        return self._selector.get_Phi_array_bt()

    @property
    def R_array_bt(self) -> list[np.ndarray]:
        """Numbers of selected variables of BT, NN and PRIOR_GROUPS: one matrix per
        correlation threshold. Empty for AR1 and EQUI."""
        return self._selector.get_R_array_bt()


@_with_core_notes(PyTRexGVSSelector)
class TRexGVSSelector(TRexSelector):
    """
    T-Rex selector for grouped variable selection (T-Rex+GVS): FDR-controlled
    variable selection for groups of highly correlated variables.

    The solver follows the penalty. On the EN track ``gvs_control.en_solver_type``
    chooses it, ``TENET`` by default. On the IEN track ``gvs_control.solver_type``
    names it, ``TSolverType.TIENET`` or ``TIENET_AUG``, so ``gvs_type = IEN``
    needs one of them. Every other solver raises ``ValueError``, also
    ``TLARS``, the default of ``TRexControl``.

    Parameters
    ----------
    X : numpy.ndarray of shape (n, p)
        Design matrix, used as described for ``TRexSelector``.
    y : numpy.ndarray of shape (n,)
        Response vector.
    tFDR : float, default 0.1
        Target FDR level.
    gvs_control : TRexGVSControl, optional
        Control parameters: the settings of ``TRexControl`` and those of the
        grouped variable selection, on one level. The defaults apply when it
        is omitted, and a fresh control names the solver ``TENET``. On the EN
        track ``solver_type`` must be ``TENET`` or the solver of
        ``en_solver_type``, on the IEN track ``TIENET`` or ``TIENET_AUG``.
    seed : int, default -1
        Random seed. A negative value gives a run that is not reproducible.
    verbose : bool, default True
        Whether to print progress.
    """
    @removed_keywords(trex_control="the fields of gvs_control, such as gvs_control.K")
    @_one_control("gvs_control")
    def __init__(self, X: np.ndarray, y: np.ndarray, tFDR: float = 0.1,
                 gvs_control: TRexGVSControl | None = None,
                 seed: int = -1, verbose: bool = True):

        self.X = np.asfortranarray(X, dtype=np.float64)
        self.y = np.asfortranarray(y, dtype=np.float64)

        if gvs_control is None:
            gvs_control = TRexGVSControl()

        # The core validates the solver of the control.

        # lambda2_method resolves by track in the C++ constructor: the struct
        # default CV_1SE_CCD becomes CV_1SE_IEN_CCD on the IEN track, and the
        # IEN-geometry tuners are refused on the EN track (ValueError).

        # lambda2 == 0 is the degenerate no-ridge case (pure T-LASSO), NOT
        # automatic CV (the sentinel for that is lambda2 < 0). Warn so a user
        # who passed exactly 0 expecting CV is not silently given no ridge.
        if gvs_control.lambda2 == 0.0:
            warnings.warn(
                "gvs_control.lambda2 = 0 is the degenerate no-ridge case "
                "(pure T-LASSO), not automatic cross-validation. Use "
                "lambda2 < 0 (e.g. -1) to auto-determine lambda2 via CV.",
                UserWarning,
                stacklevel=2,
            )
        self._selector: PyTRexGVSSelector = PyTRexGVSSelector(self.X, self.y, tFDR,
                                                              gvs_control,
                                                              seed, verbose)

    def select(self) -> TRexGVSResult:
        """
        Run the selector. A selector runs once: a second call raises
        ``RuntimeError``, see ``TRexSelector.select``.

        Returns
        -------
        TRexGVSResult
            The selection with the GVS-specific fields.
        """
        self._selector.select()
        return self._selector.get_result()

    def get_result(self) -> TRexGVSResult:
        """The ``TRexGVSResult`` of the last ``select()``: the ``TRexResult`` with the
        GVS-specific fields."""
        return self._selector.get_result()

    @property
    def gvs_type(self) -> GVSType:
        """Penalty of the grouped selection that the last run applied. The field of the
        same name of ``TRexGVSResult``, as the five that follow."""
        return self._selector.get_gvs_type()

    @property
    def lambda2_used(self) -> float:
        """lambda2 of the last run: the supplied value, or the pick of the rule
        ``lambda2_method``."""
        return self._selector.get_lambda2_used()

    @property
    def num_groups(self) -> int:
        """Number of groups M of the last run, supplied or found by the clustering."""
        return self._selector.get_num_groups()

    @property
    def hc_linkage_used(self) -> str:
        """Origin of the groups of the last run: ``"prior"`` when they were supplied, else
        the linkage of the clustering."""
        return self._selector.get_hc_linkage_used()

    @property
    def assigned_groups(self) -> np.ndarray:
        """0-based group of each variable in the last run (length p)."""
        return self._selector.get_assigned_groups()

    @property
    def group_labels(self) -> list[str]:
        """Labels of the groups. Empty when none were supplied."""
        return self._selector.get_group_labels()

    @property
    def lambda2_cv_diagnostics(self) -> Lambda2CVDiagnostics:
        """Health record of the lambda2 tuner of the last select().

        A Lambda2CVDiagnostics: ``ran`` (a tuner ran; False when
        lambda2 came from the caller), ``seconds``, ``num_profile_at_edge``
        (lambda2 values whose profiled lambda_1 optimum sat on a
        truncation edge; 0 is healthy), ``support_cap`` (-1 = disabled),
        ``dfmax_ratio`` (IEN tuner: the ``cv_dfmax_ratio`` it was called
        with; 0 when no IEN-geometry tuner ran), ``low_dimensional``, and
        the boundary-pick guard fields ``grid_index`` / ``grid_size``
        (0-based position of the returned lambda2 on the tuner's grid),
        ``at_grid_edge`` (first or last grid point: the grid boundary, not a
        CV optimum), ``profile_at_edge`` (IEN tuner: the chosen lambda2's
        profiled lambda_1 optimum sat on the truncation edge),
        ``profile_at_support_cap`` (that edge is the support cap; raise
        ``cv_dfmax_ratio`` to move it) and ``boundary_pick`` (at_grid_edge
        or profile_at_edge; the selector warned once and returned the pick
        unchanged). The same record is carried in
        ``TRexGVSResult.lambda2_cv_diagnostics``.
        """
        return self._selector.get_lambda2_cv_diagnostics()


@_with_core_notes(PyTRexTikhonovSelector)
class TRexTikhonovSelector(TRexSelector):
    """
    T-Rex selector with a general Tikhonov penalty (T-Rex+Tikhonov):
    FDR-controlled variable selection with the penalty
    (lambda2 / 2) * beta^T K beta, whose positive semi-definite matrix K
    carries the structure among the variables.

    The penalty comes from ``tikhonov_control``: a p x p PSD matrix
    ``tikhonov_K`` (``penalty_structure = SPARSE_GENERAL``), a scipy.sparse
    matrix or a dense array, or ``GROUP_CENTERING``, built from
    ``prior_groups``. With ``lambda2 < 0`` the rule ``lambda2_method`` of the
    control chooses the weight, the pilot rule by default.

    The solver is TIKNET, the homotopy solver, and a fresh
    ``TRexTikhonovControl`` names it. Any other solver raises ``ValueError``,
    also ``TLARS``, the default of ``TRexControl``.

    Parameters
    ----------
    X : numpy.ndarray of shape (n, p)
        Design matrix, used as described for ``TRexSelector``.
    y : numpy.ndarray of shape (n,)
        Response vector.
    tFDR : float, default 0.1
        Target FDR level.
    tikhonov_control : TRexTikhonovControl
        Control parameters: the settings of ``TRexControl`` and those of the
        Tikhonov selector, on one level. Required, because it carries the
        penalty matrix ``tikhonov_K`` or the penalty structure. Its
        ``solver_type`` must be ``TSolverType.TIKNET``, the default.
    seed : int, default -1
        Random seed. A negative value gives a run that is not reproducible.
    verbose : bool, default True
        Whether to print progress.
    """
    @alias_keywords(tik_control="tikhonov_control")
    @removed_keywords(trex_control="the fields of tikhonov_control, such as tikhonov_control.K")
    @_one_control("tikhonov_control")
    def __init__(self, X: np.ndarray, y: np.ndarray, tFDR: float = 0.1,
                 tikhonov_control: TRexTikhonovControl | None = None,
                 seed: int = -1, verbose: bool = True):

        self.X = np.asfortranarray(X, dtype=np.float64)
        self.y = np.asfortranarray(y, dtype=np.float64)

        if tikhonov_control is None:
            raise ValueError(
                "tikhonov_control is required (a TRexTikhonovControl; it "
                "carries the penalty matrix tikhonov_K or the penalty structure).")
        # The core validates the control.
        self._selector: PyTRexTikhonovSelector = PyTRexTikhonovSelector(
            self.X, self.y, tFDR, tikhonov_control, seed, verbose)

    def select(self) -> TRexTikhonovResult:
        """
        Run the selector. A selector runs once: a second call raises
        ``RuntimeError``, see ``TRexSelector.select``.

        Returns
        -------
        TRexTikhonovResult
            The selection with the three records of the penalty weight:
            ``lambda2_used``, ``lambda2_cv_diagnostics`` and ``lambda2_pilot``.
        """
        self._selector.select()
        return self._selector.get_result()

    def get_result(self) -> TRexTikhonovResult:
        """The ``TRexTikhonovResult`` of the run: the ``TRexResult`` with
        ``lambda2_used``, ``lambda2_cv_diagnostics`` and ``lambda2_pilot``. It is
        assembled from the state of the selector at every call, so keep the
        returned object when it is read more than once."""
        return self._selector.get_result()

    @property
    def lambda2_used(self) -> float:
        """The lambda2 the last run used: the supplied value, or the pick of the pilot rule or of a
        cross-validation rule, on the scale of a supplied value. -1 before a run."""
        return self._selector.get_lambda2_used()

    @property
    def lambda2_cv_diagnostics(self) -> Lambda2CVDiagnostics:
        """Health record of the rule that chose lambda2 in the last run (Lambda2CVDiagnostics). ``ran`` is
        False when the value was supplied."""
        return self._selector.get_lambda2_cv_diagnostics()

    @property
    def lambda2_pilot(self) -> Lambda2PilotResult:
        """Record of the lambda2 pilot of the last run (Lambda2PilotResult): the grid, the counts, the pick
        and the size of the pilot. ``ran`` is False unless the pilot rule chose lambda2."""
        return self._selector.get_lambda2_pilot()

    @property
    def dummy_clusters(self) -> DummyClusters:
        """The clusters the dummies of the last run were drawn for (DummyClusters): ``assigned_groups``, the
        cluster of each variable, ``num_groups`` and ``hc_linkage_used``. The record is empty before a run
        and with ``cluster_dummies = False``."""
        return self._selector.get_dummy_clusters()

    def run_pilot_only(self) -> Lambda2PilotResult:
        """
        Run only the lambda2 pilot, without the selection.

        The pilot builds the cluster model, runs the pilot experiments and
        picks lambda2, and X is given back. It is for a caller who wants the
        pick alone. It needs ``lambda2 < 0`` and
        ``lambda2_method = TikhonovLambda2Method.PILOT_KNEE`` in ``tikhonov_control``
        (``ValueError`` otherwise).

        A selector runs once: after ``run_pilot_only()`` a call of ``select()``
        or of ``run_pilot_only()`` raises ``RuntimeError``, and so does
        ``run_pilot_only()`` after ``select()``.

        Returns
        -------
        Lambda2PilotResult
            The record of the pilot, as ``lambda2_pilot`` holds it afterwards.
        """
        return self._selector.run_pilot_only()


@alias_keywords(tik_control="tikhonov_control")
@removed_keywords(trex_control="the fields of tikhonov_control, such as tikhonov_control.K")
@_one_control("tikhonov_control")
def tikhonov_lambda2_power_rule(X: np.ndarray, y: np.ndarray, tFDR: float = 0.1,
                                tikhonov_control: TRexTikhonovControl | None = None,
                                seed: int = 0,
                                grid: "list[float] | np.ndarray | None" = None,
                                knee_tolerance: float = 1.0,
                                verbose: bool = False) -> Lambda2PowerRuleResult:
    """
    The knee of the full lambda2 profile of the Tikhonov selector.

    Runs one FDR-controlled selection of ``TRexTikhonovSelector`` per value of ``grid`` with
    the same seed, so the probes share their dummies and differ by the penalty
    weight alone, and picks the smallest lambda2 whose selection is within
    ``knee_tolerance`` selections of the largest (the knee of the profile; 0
    reads the largest selection, ties toward the smallest lambda2). This is
    the reference rule behind the default ``TikhonovLambda2Method.PILOT_KNEE``,
    which reads the same knee off a few random experiments per grid value at a
    fraction of the cost; the full profile costs one selection per grid value
    and returns every probe's selection (``Lambda2PowerRuleResult``). The pick
    depends on y and lies outside the fixed-lambda2 FDR guarantee that each
    probe carries.

    Without ``grid`` the default grid of the pilot rule is used,
    ``default_lambda2_grid()``: 0, 1, 3, 10, 30, 100, 300, 1000, 3000.
    ``grid`` is stated for columns of unit norm. Under ``ScalingMode.ZSCORE``
    the probes run at its values times n - 1, as the pilot rule does, and the
    pick is reported on that working scale (``grid_scale`` of the result holds
    the factor).

    ``X`` and ``y`` are converted to Fortran-ordered float64 arrays once (no
    copy when they already are) and accessed zero-copy: every probe normalizes
    X in place and hands it back, so X is unchanged on return.
    ``tikhonov_control`` is required and taken as by ``TRexTikhonovSelector``.
    Its ``lambda2`` is overwritten per probe. A negative seed would draw fresh
    dummies per probe and is refused.
    """
    if tikhonov_control is None:
        raise ValueError(
            "tikhonov_control is required (a TRexTikhonovControl; it "
            "carries the penalty matrix tikhonov_K or the penalty structure).")
    if seed < 0:
        raise ValueError("seed must be non-negative: the probes share their dummies.")
    X = np.asfortranarray(X, dtype=np.float64)
    y = np.asfortranarray(y, dtype=np.float64)
    grid = default_lambda2_grid() if grid is None else [float(v) for v in grid]
    return _tikhonov_lambda2_power_rule(X, y, tFDR, tikhonov_control, int(seed),
                                        grid, float(knee_tolerance), verbose)


@removed_keywords(trex_control="the fields of gvs_control, such as gvs_control.K")
@_one_control("gvs_control")
def gvs_lambda2_power_rule(X: np.ndarray, y: np.ndarray, tFDR: float = 0.1,
                           gvs_control: TRexGVSControl | None = None,
                           seed: int = 0,
                           grid: "list[float] | np.ndarray | None" = None,
                           knee_tolerance: float = 1.0,
                           verbose: bool = False) -> Lambda2PowerRuleResult:
    """
    The knee of the full lambda2 profile of the GVS selector.

    Runs one FDR-controlled selection of ``TRexGVSSelector`` per value of
    ``grid`` for ``lambda2``, the ridge part of the elastic net or of the
    informed elastic net, with the same seed, so the probes share their
    dummies and differ by the penalty weight alone. The pick is the smallest
    lambda2 whose selection is within ``knee_tolerance`` selections of the
    largest (0 reads the largest selection, ties toward the smallest
    lambda2). The result holds every probe's selection
    (``Lambda2PowerRuleResult``). The pick depends on y and lies outside the
    fixed-lambda2 FDR guarantee that each probe carries.

    Without ``grid`` the default grid is used, ``default_lambda2_grid()``.
    ``grid`` is stated for columns of unit norm. Under ``ScalingMode.ZSCORE``
    the probes run at its values times n - 1, and the pick is reported on that
    working scale (``grid_scale`` of the result holds the factor).

    ``gvs_control`` is taken as by ``TRexGVSSelector``, and its ``lambda2``
    is replaced per probe. ``X`` and ``y``
    are converted to Fortran-ordered float64 arrays once (no copy when they
    already are): every probe normalizes X in place and hands it back, so X is
    unchanged on return. A negative seed would draw fresh dummies per probe
    and is refused.
    """
    if gvs_control is None:
        gvs_control = TRexGVSControl()
    if seed < 0:
        raise ValueError("seed must be non-negative: the probes share their dummies.")
    X = np.asfortranarray(X, dtype=np.float64)
    y = np.asfortranarray(y, dtype=np.float64)
    grid = default_lambda2_grid() if grid is None else [float(v) for v in grid]
    return _gvs_lambda2_power_rule(X, y, tFDR, gvs_control, int(seed),
                                   grid, float(knee_tolerance), verbose)


@_with_core_notes(PyTRexScreeningSelector)
class TRexScreeningSelector(TRexSelector):
    """
    T-Rex screening selector (T-Rex+Screening): fast FDR-controlled variable
    screening in one pass of the random experiments, until one dummy is
    included (T = 1), with as many dummies as variables (L = p).

    Parameters
    ----------
    X : numpy.ndarray of shape (n, p)
        Design matrix, used as described for ``TRexSelector``.
    y : numpy.ndarray of shape (n,)
        Response vector.
    screening_control : TRexScreeningControl, optional
        Control parameters: the settings of ``TRexControl`` and those of the
        screening, on one level. The defaults apply when it is omitted.
    seed : int, default -1
        Random seed. A negative value gives a run that is not reproducible.
    verbose : bool, default True
        Whether to print progress.
    """
    @alias_keywords(screen_control="screening_control")
    @removed_keywords(trex_control="the fields of screening_control, such as screening_control.K")
    @_one_control("screening_control")
    def __init__(self, X: np.ndarray, y: np.ndarray,
                 screening_control: TRexScreeningControl | None = None,
                 seed: int = -1, verbose: bool = True):

        self.X = np.asfortranarray(X, dtype=np.float64)
        self.y = np.asfortranarray(y, dtype=np.float64)

        if screening_control is None:
            screening_control = TRexScreeningControl()

        # The core validates the L-loop strategy. The control is passed on as it is.
        _validate_core_solver_type(screening_control)

        self._selector: PyTRexScreeningSelector = PyTRexScreeningSelector(self.X, self.y,
                                                                          screening_control,
                                                                          seed, verbose)

    def select(self) -> TRexScreeningResult:
        """
        Run the selector. A selector runs once: a second call raises
        ``RuntimeError``, see ``TRexSelector.select``.

        Returns
        -------
        TRexScreeningResult
            The selection with the screening-specific fields.
        """
        self._selector.select()
        return self._selector.get_result()

    def get_result(self) -> TRexScreeningResult:
        """The ``TRexScreeningResult`` of the last ``select()``: the ``TRexResult``
        with the screening-specific fields."""
        return self._selector.get_result()

    @property
    def estimated_FDR(self) -> float:
        """Estimated FDR of the last run, 1 / max(1, R) with R selected variables, so an
        empty selection reports 1. The field of the same name of ``TRexScreeningResult``,
        as the five that follow."""
        return self._selector.get_estimated_FDR()

    @property
    def bootstrap_used(self) -> bool:
        """Whether the confidence-based screening (bootstrap) made the selection of the
        last run."""
        return self._selector.get_bootstrap_used()

    @property
    def confidence_level(self) -> float:
        """Confidence level that the grid search of the bootstrap picked. 0 without the
        bootstrap."""
        return self._selector.get_confidence_level()

    @property
    def corr_coef_used(self) -> float:
        """Correlation coefficient of the dependency-aware variants in the last run: the
        supplied value, or the estimate from the data. 0 for ``TREX``."""
        return self._selector.get_corr_coef_used()

    @property
    def avg_beta(self) -> np.ndarray:
        """Coefficients of the variables, averaged over the K experiments (length p)."""
        return self._selector.get_avg_beta()

    @property
    def dummy_betas(self) -> np.ndarray:
        """Non-zero coefficients of the dummies, collected over the K experiments. They are
        the sample of the bootstrap."""
        return self._selector.get_dummy_betas()


@_with_core_notes(PyBiobankScreeningSelector)
class TRexBiobankScreeningSelector:
    """
    Biobank screening with the T-Rex selector: per phenotype the fast screening
    (T-Rex+Screening), and the T-Rex selector as fallback when no FDR estimate
    of the screening lies in the accepted range.

    ``select()`` returns one result for a response vector and a list of
    results, one per column, for a response matrix.

    The inner selectors standardize X in place and restore it, so X must be
    writable. Under ``ScalingMode.NONE`` they write nothing into X and accept an
    array that is not writable, for example the ``to_numpy()`` view of a
    ``MemoryMappedMatrix`` opened with ``AccessMode.READ_ONLY``. A response
    matrix Y is only read, so it may be such an array under every scaling mode.

    Parameters
    ----------
    X : numpy.ndarray of shape (n, p)
        Design matrix.
    Y : numpy.ndarray of shape (n,) or (n, m)
        Response vector of one phenotype, or a matrix with one column per
        phenotype.
    tFDR : float, default 0.1
        Target FDR level of the fallback T-Rex selector.
    biobank_screening_control : TRexBiobankScreeningControl, optional
        Control parameters: the settings of ``TRexControl``, those of
        ``TRexScreeningControl`` for the screening runs, and the two FDR
        bounds, on one level. The defaults apply when it is omitted.
    seed : int, default -1
        Random seed. A negative value gives a run that is not reproducible.
        With several phenotypes, phenotype i (0-based) runs with seed + i.
    verbose : bool, default False
        Whether to print progress.
    """

    @alias_keywords(bio_ctrl="biobank_screening_control")
    def __init__(self, X: np.ndarray, Y, tFDR: float = 0.1,
                 biobank_screening_control: TRexBiobankScreeningControl | None = None,
                 seed: int = -1, verbose: bool = False):

        # The call of 1.0 passed the control where the target stands now
        refuse_old_call("TRexBiobankScreeningSelector", tFDR, TRexControl, "tFDR",
                        "the argument tFDR for the target of the fallback selector, and pass "
                        "biobank_screening_control behind it")
        self.X = np.asfortranarray(X, dtype=np.float64)
        if biobank_screening_control is None:
            biobank_screening_control = TRexBiobankScreeningControl()

        _validate_core_solver_type(biobank_screening_control)

        Y = np.asarray(Y, dtype=np.float64)
        self._is_mD = Y.ndim > 1
        self._Y = np.asfortranarray(Y)
        self._selector = PyBiobankScreeningSelector(self.X, self._Y, tFDR,
                                                    biobank_screening_control,
                                                    seed, verbose)

    def select(self) -> TRexBiobankScreeningResult | list[TRexBiobankScreeningResult]:
        """
        Run Biobank screening.

        Returns
        -------
        TRexBiobankScreeningResult
            For a 1-D response (single phenotype).
        list[TRexBiobankScreeningResult]
            For a m-D response (multiple phenotypes).
        """
        if self._is_mD:
            return self._selector.screen_phenotypes()
        return self._selector.screen_phenotype()

    def get_statistics(
        self, results: TRexBiobankScreeningResult | list[TRexBiobankScreeningResult]
    ) -> TRexBiobankScreeningStatistics:
        """
        Summary statistics of results of ``select()``, as ``get_statistics()`` of the C++ library
        computes them.

        Parameters
        ----------
        results : TRexBiobankScreeningResult or list[TRexBiobankScreeningResult]
            What ``select()`` returned.

        Returns
        -------
        TRexBiobankScreeningStatistics
            The number of phenotypes, how many results came from the ordinary screening, the
            bootstrap screening and the fallback selector, and the averages of ``estimated_FDR``
            and of the number of selected variables.
        """
        if isinstance(results, TRexBiobankScreeningResult):
            results = [results]
        return self._selector.get_statistics(list(results))


# The call of the SPCA selector, named by the errors for the call shape of an earlier version
_SPCA_CALL = "TRexSPCASelector(X, M, tFDR, spca_control) and select() without arguments"


@_with_core_notes(PyTRexSPCASelector)
class TRexSPCASelector:
    """
    T-Rex sparse PCA selector (T-Rex+SPCA): sparse principal components whose
    non-zero loadings are selected with FDR control. Each ordinary principal
    component is the response of a T-Rex+GVS run with the elastic net.

    X is used without a copy when it is a Fortran-contiguous float64 array, for
    example the ``to_numpy()`` view of a ``MemoryMappedMatrix``. The selector
    centers X in place during ``select()`` and restores it on return. The
    centering happens under every scaling mode, so an array that is not
    writable, for example the view of a file opened with
    ``AccessMode.READ_ONLY``, raises ``ValueError`` at construction. Any other
    array is copied at construction, and the array of the caller is not
    touched.

    Parameters
    ----------
    X : numpy.ndarray of shape (n, p)
        Design matrix.
    M : int
        Number of sparse principal components, 1 to min(n, p).
    tFDR : float
        Target FDR level of each component, in [0, 1].
    spca_control : TRexSPCAControl, optional
        Control parameters: the settings of ``TRexControl``, those of
        ``TRexGVSControl`` for the T-Rex+GVS runs, and the loading assembly,
        on one level. The defaults apply when it is omitted. The selector takes
        the control as it is at construction. A control that the selector
        refuses (``GVSType.IEN``, a rule of the informed elastic net, a
        permutation strategy) raises ``ValueError`` at construction, as a value
        of ``M`` or ``tFDR`` outside its range does. ``lambda2 = 0`` gives a
        ``UserWarning``: it is the T-LASSO without the ridge part, not the
        automatic choice.
    seed : int, default -1
        Random seed. A negative value gives a run that is not reproducible.
        Each component runs with its own seed derived from it.
    verbose : bool, default False
        Whether to print one line per component. The T-Rex+GVS runs stay
        quiet.
    """

    @alias_keywords(spca_ctrl="spca_control", ctrl="spca_control")
    @required_arguments("M", "tFDR", reason="an earlier version passed M and tFDR to select()", use=_SPCA_CALL,
                        earlier_kinds=TRexSPCAControl)
    def __init__(self,
                 X: np.ndarray,
                 M: int,
                 tFDR: float,
                 spca_control: TRexSPCAControl | None = None,
                 seed: int = -1,
                 verbose: bool = False):
        self.X = np.asfortranarray(X, dtype=np.float64)
        if spca_control is None:
            spca_control = TRexSPCAControl()

        # lambda2 == 0 is the T-LASSO without the ridge part, not the
        # automatic choice (a negative lambda2). The warning is for a user who
        # set 0 and expected the cross-validation.
        if spca_control.lambda2 == 0.0:
            warnings.warn(
                "spca_control.lambda2 = 0 is the degenerate no-ridge "
                "case (pure T-LASSO), not automatic cross-validation. Use "
                "lambda2 < 0 (e.g. -1) to auto-determine lambda2 via CV.",
                UserWarning,
                stacklevel=2,
            )

        # The core validates M, tFDR and the control.
        self._selector = PyTRexSPCASelector(self.X, M, tFDR, spca_control, seed, verbose)
        self._result: TRexSPCAResult | None = None

    @refuse_arguments(reason="M and tFDR are arguments of the constructor", use=_SPCA_CALL)
    def select(self) -> TRexSPCAResult:
        """
        Run the T-Rex sparse PCA selection.

        Returns
        -------
        TRexSPCAResult
            The scores ``Z``, the sparse loadings ``V``, the ``active_sets`` and
            the two explained variances. The properties of the selector hold
            the same values.
        """
        self._selector.select()
        self._result = self._selector.get_result()
        return self._result

    def get_result(self) -> TRexSPCAResult:
        """The ``TRexSPCAResult`` of the last ``select()``: the scores, the sparse
        loadings, the active sets and the two explained variances."""
        if self._result is None:
            raise RuntimeError("Call select() first.")
        return self._result

    @property
    def Z(self) -> np.ndarray:
        """Scores of the sparse components (n x M): column m is the centered X
        times column m of ``V``."""
        if self._result is None:
            raise RuntimeError("Call select() first.")
        return self._result.Z

    @property
    def V(self) -> np.ndarray:
        """Sparse loadings (p x M), each column of unit L2 norm. In ACTIVE_SET
        mode the non-zero entries of column m are the variables of
        ``active_sets[m]``. In THRESHOLDED mode they are the largest ordinary
        PCA loadings, as many as ``active_sets[m]`` has entries, which can be
        other variables."""
        if self._result is None:
            raise RuntimeError("Call select() first.")
        return self._result.V

    @property
    def active_sets(self) -> list[list[int]]:
        """Selected variables per component (list of M index lists, 0-based),
        the result of the T-Rex+GVS runs. The FDR control holds for these sets.
        In THRESHOLDED mode they can differ from the non-zero entries of
        ``V``."""
        if self._result is None:
            raise RuntimeError("Call select() first.")
        return self._result.active_sets

    @property
    def adjusted_explained_variance(self) -> np.ndarray:
        """Adjusted explained variance per component (length M):
        r_mm^2 / (n - 1), with r_mm the m-th diagonal element of R in the QR
        decomposition Z = QR. The adjustment accounts for sparse components
        that are not orthogonal."""
        if self._result is None:
            raise RuntimeError("Call select() first.")
        return self._result.adjusted_explained_variance

    @property
    def cumulative_explained_variance(self) -> np.ndarray:
        """Cumulative adjusted explained variance as a fraction of the total
        variance of the centered X (length M), between 0 and 1. It is not the
        PEV of Definition 1 of the paper, whose denominator (signal EV plus
        mixed EV) needs the true support."""
        if self._result is None:
            raise RuntimeError("Call select() first.")
        return self._result.cumulative_explained_variance


__all__ = [
    "LLoopStrategy",
    "ScalingMode",
    "normalize_design",
    "NormalizedDesign",
    "NormalizationParams",
    "TSolverType",
    "TSolverParams",
    "DummyDistribution",
    "TRexControl",
    "TRexResult",
    "TRexSelector",
    "TRexDASelector",
    "TRexDAControl",
    "DAMethod",
    "BTSelectionMode",
    "TRexDAResult",
    "TRexGVSSelector",
    "TRexGVSControl",
    "GVSType",
    "ENSolverType",
    "GVSLambda2Method",
    "TRexGVSResult",
    "TRexScreeningSelector",
    "TRexScreeningControl",
    "ScreeningMethod",
    "TRexScreeningResult",
    "TRexBiobankScreeningSelector",
    "TRexBiobankScreeningControl",
    "TRexBiobankScreeningResult",
    "TRexBiobankScreeningStatistics",
    "SPCAMode",
    "TRexSPCAControl",
    "TRexSPCAResult",
    "TRexSPCASelector",
    "Lambda2CVDiagnostics",
    "TikhonovLambda2Method",
    "PilotStatistic",
    "TikhonovPenaltyStructure",
    "Lambda2PickInfo",
    "Lambda2PilotResult",
    "TRexTikhonovControl",
    "TRexTikhonovResult",
    "TRexTikhonovSelector",
    "gamma_to_K",
    "build_group_centering_K",
    "Lambda2Probe",
    "Lambda2PowerRuleResult",
    "tikhonov_lambda2_power_rule",
    "gvs_lambda2_power_rule",
    "default_lambda2_grid",
    "DummyClusters",
    # Submodules
    "metrics",
    "ml_methods",
    "tsolvers",
    "trex_selector_methods",
    "utils",
]

# One public object per name: trex_selector_methods.ad exports the selector classes and the two
# power rules of this module, the same objects
for _name in trex_selector_methods.ad._ROOT_NAMES:
    setattr(trex_selector_methods.ad, _name, globals()[_name])
del _name

# The old names of the package stay for one release and warn (see _aliases.py)
from . import _aliases
_aliases.install()
