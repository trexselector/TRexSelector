"""
Tests for TRexSPCASelector (trexselector.TRexSPCASelector).
"""
import copy
import pickle
import warnings

import numpy as np
import pytest
import trexselector
from trexselector import (
    GVSType,
    LLoopStrategy,
    SPCAMode,
    TSolverType,
    TRexSPCAControl,
    TRexSPCASelector,
)
from trexselector.trex_selector_methods.ad import GVSLambda2Method


# ---------------------------------------------------------------------------
# Shared fixture — small dataset to keep tests fast
# ---------------------------------------------------------------------------

@pytest.fixture
def spca_fixture():
    rng = np.random.default_rng(42)
    n, p = 30, 10
    X = np.asfortranarray(rng.standard_normal((n, p)))
    return X, n, p


M    = 2
TFDR = 0.2


def make_ctrl(**kwargs):
    ctrl = TRexSPCAControl()
    ctrl.K = kwargs.get("K", 3)
    ctrl.max_dummy_multiplier = kwargs.get("max_dummy_multiplier", 3)
    ctrl.spca_mode = kwargs.get("mode", SPCAMode.ACTIVE_SET)
    if "lambda2_ridge_loadings" in kwargs:
        ctrl.lambda2_ridge_loadings = kwargs["lambda2_ridge_loadings"]
    if "gvs_type" in kwargs:
        ctrl.gvs_type = kwargs["gvs_type"]
    if "lambda2" in kwargs:
        ctrl.lambda2 = kwargs["lambda2"]
    return ctrl


# ---------------------------------------------------------------------------
# Group 1: TRexSPCAControl defaults
# ---------------------------------------------------------------------------

def test_spca_control_default_mode():
    ctrl = TRexSPCAControl()
    assert ctrl.spca_mode == SPCAMode.ACTIVE_SET


def test_spca_control_default_lambda2_ridge_loadings():
    ctrl = TRexSPCAControl()
    assert np.isclose(ctrl.lambda2_ridge_loadings, 1e-6)


def test_spca_control_default_gvs_type():
    ctrl = TRexSPCAControl()
    assert ctrl.gvs_type == GVSType.EN


def test_spca_control_default_cv_n_lambda():
    """1000 grid points against 100 of the GVS control: a component's response has no noise."""
    assert TRexSPCAControl().cv_n_lambda == 1000
    assert trexselector.TRexGVSControl().cv_n_lambda == 100


def test_spca_control_holds_the_gvs_and_the_base_settings():
    """The control derives from the GVS control, and a fresh one names the elastic net of the paper."""
    ctrl = TRexSPCAControl()
    assert isinstance(ctrl, trexselector.TRexGVSControl)
    assert isinstance(ctrl, trexselector.TRexControl)
    assert ctrl.solver_type == TSolverType.TENET_AUG
    assert trexselector.TRexGVSControl().solver_type == TSolverType.TENET
    assert ctrl.K == trexselector.TRexControl().K


def test_spca_control_default_lambda_2():
    ctrl = TRexSPCAControl()
    # -1.0 is the "not supplied" sentinel that triggers auto-selection of lambda2.
    assert ctrl.lambda2 == -1.0


def test_spca_control_thresholded_mode():
    ctrl = TRexSPCAControl()
    ctrl.spca_mode = SPCAMode.THRESHOLDED
    assert ctrl.spca_mode == SPCAMode.THRESHOLDED


# ---------------------------------------------------------------------------
# Group 2: Basic execution
# ---------------------------------------------------------------------------

def test_spca_select_runs_activeset_en(spca_fixture):
    X, _, _ = spca_fixture
    ctrl = make_ctrl()
    ctrl.tFDR = TFDR
    ctrl.M = M
    ctrl.seed = 1
    sel = TRexSPCASelector(X, ctrl)
    sel.select()  # must not raise


def test_spca_select_runs_thresholded_en(spca_fixture):
    X, _, _ = spca_fixture
    ctrl = make_ctrl(mode=SPCAMode.THRESHOLDED)
    ctrl.tFDR = TFDR
    ctrl.M = M
    ctrl.seed = 1
    sel = TRexSPCASelector(X, ctrl)
    sel.select()  # must not raise


def test_spca_rejects_ien(spca_fixture):
    # T-Rex+SPCA is defined on the elastic net: IEN raises at construction instead of running EN
    X, _, _ = spca_fixture
    ctrl = make_ctrl(gvs_type=GVSType.IEN)
    with pytest.raises(ValueError, match="gvs_type must be EN"):
        ctrl.tFDR = TFDR
        ctrl.M = M
        ctrl.seed = 1
        TRexSPCASelector(X, ctrl)


def test_spca_warns_once_on_lambda2_zero(spca_fixture, capfd, warning_texts):
    # lambda2 = 0 is the T-LASSO without the ridge part: one UserWarning of the library, nothing on stderr
    X, _, _ = spca_fixture
    ctrl = make_ctrl(lambda2=0.0)
    ctrl.M = M
    ctrl.tFDR = TFDR
    ctrl.seed = 1
    sel, texts = warning_texts(lambda: TRexSPCASelector(X, ctrl))
    _, more = warning_texts(sel.select)
    texts = [t for t in texts + more if "lambda2 = 0" in t]
    assert len(texts) == 1 and "TRexSPCASelector: lambda2 = 0 is the degenerate no-ridge case" in texts[0], texts
    assert "lambda2 = 0 is the degenerate" not in capfd.readouterr().err


def test_spca_select_runs_with_lambda_2_bypass(spca_fixture):
    X, _, _ = spca_fixture
    ctrl = make_ctrl(lambda2=0.01)
    ctrl.tFDR = TFDR
    ctrl.M = M
    ctrl.seed = 1
    sel = TRexSPCASelector(X, ctrl)
    sel.select()  # must not raise


# ---------------------------------------------------------------------------
# Group 3: Output dimensions
# ---------------------------------------------------------------------------

def test_spca_Z_shape(spca_fixture):
    X, n, _ = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    assert sel.Z.shape == (n, M)


def test_spca_V_shape(spca_fixture):
    X, _, p = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    assert sel.V.shape == (p, M)


def test_spca_active_sets_length(spca_fixture):
    X, _, _ = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    assert len(sel.active_sets) == M


def test_spca_explained_variance_length(spca_fixture):
    X, _, _ = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    assert sel.adjusted_explained_variance.shape == (M,)
    assert sel.cumulative_explained_variance.shape == (M,)


def test_spca_M1_shapes(spca_fixture):
    X, n, p = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = 1
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    assert sel.Z.shape == (n, 1)
    assert sel.V.shape == (p, 1)
    assert len(sel.active_sets) == 1


# ---------------------------------------------------------------------------
# Group 4: Active set bounds (0-based indices)
# ---------------------------------------------------------------------------

def test_spca_active_set_indices_in_range(spca_fixture):
    X, _, p = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    for as_m in sel.active_sets:
        for idx in as_m:
            assert 0 <= idx < p


# ---------------------------------------------------------------------------
# Group 5: Explained variance properties
# ---------------------------------------------------------------------------

def test_spca_adjusted_ev_non_negative(spca_fixture):
    X, _, _ = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    assert np.all(sel.adjusted_explained_variance >= 0)


def test_spca_cumulative_ev_non_decreasing(spca_fixture):
    X, _, _ = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    assert np.all(np.diff(sel.cumulative_explained_variance) >= -1e-10)


def test_spca_cumulative_ev_in_unit_interval(spca_fixture):
    X, _, _ = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    assert np.all(sel.cumulative_explained_variance >= 0)
    assert np.all(sel.cumulative_explained_variance <= 1.0 + 1e-10)


# ---------------------------------------------------------------------------
# Group 6: Data integrity — X restored after select()
# ---------------------------------------------------------------------------

def test_spca_X_restored_after_select(spca_fixture):
    X, _, _ = spca_fixture
    X_orig = X.copy()  # genuine deep copy
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    assert np.allclose(X, X_orig, atol=1e-12)


# ---------------------------------------------------------------------------
# Group 7: Input validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_M", [0, -1, 11])
def test_spca_rejects_M_outside_its_range(spca_fixture, bad_M):
    """The core refuses M below 1 and above min(n, p) = 10."""
    X, _, _ = spca_fixture
    with pytest.raises(ValueError, match="M must"):
        selector_control = make_ctrl()
        selector_control.tFDR = TFDR
        selector_control.M = bad_M
        TRexSPCASelector(X, selector_control)


@pytest.mark.parametrize("bad_tFDR", [-0.1, 1.5, float("nan")])
def test_spca_rejects_tFDR_outside_the_unit_interval(spca_fixture, bad_tFDR):
    X, _, _ = spca_fixture
    with pytest.raises(ValueError, match=r"tFDR must be in \[0, 1\]"):
        selector_control = make_ctrl()
        selector_control.tFDR = bad_tFDR
        selector_control.M = M
        TRexSPCASelector(X, selector_control)


@pytest.mark.parametrize("end", [0.0, 1.0])
def test_spca_takes_the_two_ends_of_tFDR(spca_fixture, end):
    """0 and 1 are valid targets, as for the other selectors."""
    X, _, _ = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = end
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    sel.select()
    assert len(sel.active_sets) == M


def test_spca_properties_are_empty_before_select(spca_fixture):
    # As every other selector and as the C++ library: the default of the result, no error
    X, _, _ = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    sel = TRexSPCASelector(X, selector_control)
    assert sel.Z.size == 0


# ---------------------------------------------------------------------------
# Group 8: Documented behaviour of the control and the result
# ---------------------------------------------------------------------------

def test_spca_verbose_prints_one_line_per_component(spca_fixture, capfd):
    """The root class is quiet by default and passes verbose on."""
    import ctypes
    import sys
    X, _, _ = spca_fixture

    def c_stdout():
        # The lines are written by the C++ core, so the C stdio buffer is flushed before
        # reading. CDLL(None) is the running process on POSIX. Windows has no such handle,
        # and the UCRT shared by CPython and the extension is loaded by name.
        libc = ctypes.CDLL("ucrtbase" if sys.platform == "win32" else None)
        libc.fflush(None)
        return capfd.readouterr().out

    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    TRexSPCASelector(X, selector_control).select()
    assert "Processing PC" not in c_stdout()
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    selector_control.verbose = True
    TRexSPCASelector(X, selector_control).select()
    assert c_stdout().count("Processing PC") == M


def test_spca_solver_type_is_the_elastic_net_of_the_runs(spca_fixture):
    """solver_type names the elastic net of the T-Rex+GVS runs: TENET_AUG and TENET, the twins, select alike,
    and a solver outside the elastic net raises ValueError."""
    X, _, _ = spca_fixture
    plain = make_ctrl(lambda2=1.0)
    gram = make_ctrl(lambda2=1.0)
    gram.solver_type = TSolverType.TENET
    plain.tFDR = TFDR
    plain.M = M
    plain.seed = 1
    a = TRexSPCASelector(X, plain).select()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gram.tFDR = TFDR
        gram.M = M
        gram.seed = 1
        b = TRexSPCASelector(X, gram).select()
    assert a.active_sets == b.active_sets

    other = make_ctrl(lambda2=1.0)
    other.solver_type = TSolverType.TLASSO
    with pytest.raises(ValueError, match="solver_type must be TENET_AUG"):
        other.tFDR = TFDR
        other.M = M
        other.seed = 1
        TRexSPCASelector(X, other)


@pytest.mark.parametrize("rule", ["CV_1SE_IEN_CCD", "CV_MIN_IEN_CCD", "CV_1SE_TIK_SVD", "CV_MIN_TIK_SVD"])
def test_spca_rejects_the_rules_of_the_informed_elastic_net(spca_fixture, rule):
    X, _, _ = spca_fixture
    ctrl = make_ctrl()
    ctrl.lambda2_method = getattr(GVSLambda2Method, rule)
    with pytest.raises(ValueError, match="^TRexSPCASelector: lambda2_method must be CV_1SE_CCD, CV_MIN_CCD, "
                                         "CV_1SE_SVD or CV_MIN_SVD"):
        ctrl.tFDR = TFDR
        ctrl.M = M
        ctrl.seed = 1
        TRexSPCASelector(X, ctrl)


@pytest.mark.parametrize("strategy", ["PERMUTATION", "PERMUTATION_SEEDED"])
def test_spca_rejects_the_permutation_strategies(spca_fixture, strategy):
    X, _, _ = spca_fixture
    ctrl = make_ctrl()
    ctrl.lloop_strategy = getattr(LLoopStrategy, strategy)
    with pytest.raises(ValueError, match="PERMUTATION"):
        ctrl.tFDR = TFDR
        ctrl.M = M
        ctrl.seed = 1
        TRexSPCASelector(X, ctrl)


@pytest.mark.parametrize("strategy", ["STANDARD", "HCONCAT", "SKIPL", "SEEDED"])
def test_spca_runs_the_strategies_of_the_gvs_selector(spca_fixture, strategy):
    X, _, _ = spca_fixture
    ctrl = make_ctrl()
    ctrl.lloop_strategy = getattr(LLoopStrategy, strategy)
    ctrl.tFDR = TFDR
    ctrl.M = M
    ctrl.seed = 1
    sel = TRexSPCASelector(X, ctrl).select()
    assert len(sel.active_sets) == M


def test_spca_cumulative_ev_is_a_fraction_of_the_total_variance(spca_fixture):
    X, n, _ = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control).select()
    Xc = X - X.mean(axis=0)
    total_variance = np.sum(Xc ** 2) / (n - 1)
    assert np.allclose(sel.cumulative_explained_variance,
                       np.cumsum(sel.adjusted_explained_variance) / total_variance, rtol=1e-12)
    assert np.allclose(sel.Z, Xc @ sel.V, atol=1e-10)


def test_spca_component_without_selection_is_zero(spca_fixture):
    """The rule holds for every component, whatever is selected."""
    X, _, _ = spca_fixture
    for target in (0.0, 0.05, 0.2):
        selector_control = make_ctrl()
        selector_control.tFDR = target
        selector_control.M = 3
        selector_control.seed = 1
        sel = TRexSPCASelector(X, selector_control).select()
        previous = 0.0
        for m in range(3):
            if len(sel.active_sets[m]) == 0:
                assert not sel.V[:, m].any()
                assert not sel.Z[:, m].any()
                assert sel.adjusted_explained_variance[m] == 0.0
                assert sel.cumulative_explained_variance[m] == previous
                assert sel.mean_FDP_hat[m] == 0.0 and sel.sd_FDP_hat[m] == 0.0
            else:
                assert np.isclose(np.linalg.norm(sel.V[:, m]), 1.0, atol=1e-12)
            previous = sel.cumulative_explained_variance[m]


def test_spca_thresholded_keeps_as_many_loadings_as_selected(spca_fixture):
    X, _, _ = spca_fixture
    selector_control = make_ctrl(mode=SPCAMode.THRESHOLDED)
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control).select()
    assert [int(np.count_nonzero(sel.V[:, m])) for m in range(M)] == [len(a) for a in sel.active_sets]


def test_spca_refuses_an_array_that_is_not_fortran_ordered(spca_fixture):
    """A design is taken as it is: a Fortran-ordered float64 array is shared, and another one is refused."""
    X, _, _ = spca_fixture
    X_c = np.ascontiguousarray(X)
    before = X_c.copy()
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    with pytest.raises(TypeError, match="Got: an array of dtype float64 in C order"):
        TRexSPCASelector(X_c, selector_control)
    assert np.array_equal(X_c, before)

    X_f = np.asfortranarray(X)
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    assert np.shares_memory(TRexSPCASelector(X_f, selector_control).X, X_f)


def test_spca_get_result_gives_the_result_of_the_last_select(spca_fixture):
    X, _, _ = spca_fixture
    selector_control = make_ctrl(lambda2=1.0)
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    spca = TRexSPCASelector(X, selector_control)
    before = spca.get_result()
    assert isinstance(before, trexselector.TRexSPCAResult) and before.V.size == 0
    spca.select()
    result = spca.get_result()
    assert isinstance(result, trexselector.TRexSPCAResult)
    assert np.array_equal(result.V, spca.V) and np.array_equal(result.Z, spca.Z)
    assert result.active_sets == spca.active_sets


# ---------------------------------------------------------------------------
# The jackknife of the FDP estimate per component: mean_FDP_hat and sd_FDP_hat
# ---------------------------------------------------------------------------

def _same_vector(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def test_spca_gives_the_mean_and_the_standard_error_of_the_FDP_estimate_per_component(spca_fixture, warning_texts):
    """One entry per component: finite, the mean in [0, 1], a standard error that is not negative, and 0 in
    both for a component without a selected variable. The result, get_result(), the properties, a pickle
    and a second seeded run hold the same vectors. lambda2 is supplied, so no rule of lambda2 runs that
    could warn, and the runs of the test hold a component that selects."""
    X, _, _ = spca_fixture
    components = 3

    def selector(target):
        control = make_ctrl(K=6, lambda2=1.0)
        control.tFDR = target
        control.M = components
        control.seed = 1
        return TRexSPCASelector(X.copy(order="F"), control)

    selecting = 0
    for target in (0.0, 0.05, 0.2):
        sel = selector(target)
        res, texts = warning_texts(sel.select)
        assert texts == [], (target, texts)

        mean, se = res.mean_FDP_hat, res.sd_FDP_hat
        for vector in (mean, se):
            assert isinstance(vector, np.ndarray) and vector.dtype == np.float64
            assert vector.shape == (components,) and not vector.flags.writeable
            assert np.all(np.isfinite(vector)), (target, vector)
        assert np.all(mean >= 0.0) and np.all(mean <= 1.0) and np.all(se >= 0.0), (target, mean, se)
        for m in range(components):
            if res.active_sets[m]:
                selecting += 1
            else:
                assert mean[m] == 0.0 and se[m] == 0.0, (target, m)

        again = selector(target).select()
        for holder in (sel, sel.get_result(), pickle.loads(pickle.dumps(res)), copy.deepcopy(res), again):
            assert _same_vector(holder.mean_FDP_hat, mean), target
            assert _same_vector(holder.sd_FDP_hat, se), target
        with pytest.raises(AttributeError):
            res.mean_FDP_hat = np.zeros(components)
        with pytest.raises(AttributeError):
            sel.sd_FDP_hat = np.zeros(components)
    assert selecting > 0


# ---------------------------------------------------------------------------
# The state of the selector before select()
# ---------------------------------------------------------------------------

def test_spca_fields_are_empty_before_select(spca_fixture):
    """Before select() the result and the seven properties are empty, as for every other selector and
    as the C++ library gives them. After it the properties hold the fields of the result."""
    X, n, p = spca_fixture
    selector_control = make_ctrl()
    selector_control.tFDR = TFDR
    selector_control.M = M
    selector_control.seed = 1
    sel = TRexSPCASelector(X, selector_control)
    before = sel.get_result()
    assert before.Z.size == 0 and before.V.size == 0 and before.active_sets == []
    assert before.mean_FDP_hat.shape == (0,) and before.sd_FDP_hat.shape == (0,)
    assert sel.Z.size == 0 and sel.V.size == 0
    assert sel.active_sets == []
    assert sel.adjusted_explained_variance.size == 0 and sel.cumulative_explained_variance.size == 0
    assert sel.mean_FDP_hat.shape == (0,) and sel.sd_FDP_hat.shape == (0,)

    res = sel.select()
    assert sel.Z.shape == (n, M) and sel.V.shape == (p, M)
    np.testing.assert_array_equal(sel.Z, res.Z)
    np.testing.assert_array_equal(sel.V, res.V)
    assert sel.active_sets == res.active_sets
    np.testing.assert_array_equal(sel.adjusted_explained_variance, res.adjusted_explained_variance)
    np.testing.assert_array_equal(sel.cumulative_explained_variance, res.cumulative_explained_variance)
    assert sel.mean_FDP_hat.shape == (M,) and sel.sd_FDP_hat.shape == (M,)
    np.testing.assert_array_equal(sel.mean_FDP_hat, res.mean_FDP_hat)
    np.testing.assert_array_equal(sel.sd_FDP_hat, res.sd_FDP_hat)


def test_the_result_is_a_copy_that_python_owns(spca_fixture):
    # The result reaches Python as a copy with read-only fields, as the results of the other selectors. Its
    # arrays stay valid when a call of 1.0.3 builds a new selector, and nothing reaches back into the selector
    X, n, p = spca_fixture
    sel = TRexSPCASelector(X, TRexSPCAControl(M=2, K=5, seed=1))
    first = sel.select()
    Z_view = first.Z
    Z_kept = Z_view.copy()
    V_kept = first.V.copy()
    assert not Z_view.flags.writeable
    with pytest.raises(AttributeError):
        first.V = np.zeros_like(V_kept)
    np.testing.assert_array_equal(sel.V, V_kept)

    with pytest.raises(RuntimeError, match="has run already"):
        sel.select()                               # a selector runs once
    assert sel.get_result() is first
    with pytest.warns(FutureWarning, match="The argument M of select"):
        second = sel.select(M=2)                   # the call of 1.0.3 builds a new selector and frees the first
    assert second is not first
    np.testing.assert_array_equal(Z_view, Z_kept)
    np.testing.assert_array_equal(first.Z, Z_kept)
    np.testing.assert_array_equal(sel.Z, second.Z)
    assert sel.get_result() is second


@pytest.mark.parametrize("mode", [SPCAMode.ACTIVE_SET, SPCAMode.THRESHOLDED])
@pytest.mark.parametrize("bad", [-1.0, float("nan")])
def test_the_selector_refuses_a_negative_ridge_penalty_of_the_loadings(mode, bad):
    # The control takes the number, and the constructor checks its range in both modes, as in C++ and R
    rng = np.random.default_rng(5)
    X = np.asfortranarray(rng.standard_normal((40, 8)))
    before = X.copy()
    control = TRexSPCAControl(M=2, K=3, spca_mode=mode, lambda2_ridge_loadings=bad)
    with pytest.raises(ValueError, match=r"^TRexSPCASelector: lambda2_ridge_loadings must be >= 0\. Got: "):
        TRexSPCASelector(X, control)
    assert np.array_equal(X, before)
    TRexSPCASelector(X, TRexSPCAControl(M=2, K=3, spca_mode=mode, lambda2_ridge_loadings=0.0))
