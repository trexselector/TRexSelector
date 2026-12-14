"""
Tests for TRexDASelector.
"""
import warnings

import numpy as np
import pytest
import trexselector


# ---------------------------------------------------------------------------
# Instantiation
# ---------------------------------------------------------------------------

def test_instantiation(signal_data, fast):
    X, y, n, p = signal_data
    sel = trexselector.TRexDASelector(X, y, fast(trexselector.TRexDAControl(verbose=False)))
    assert sel is not None


def test_dimension_mismatch_raises(signal_data, fast):
    X, y, n, p = signal_data
    y_bad = np.random.randn(n + 10)
    with pytest.raises(Exception):
        trexselector.TRexDASelector(X, y_bad, fast(trexselector.TRexDAControl(verbose=False)))


# ---------------------------------------------------------------------------
# Execution and result fields
# ---------------------------------------------------------------------------

def test_execution_and_result(signal_data, fast):
    X, y, n, p = signal_data
    sel = trexselector.TRexDASelector(X, y, fast(trexselector.TRexDAControl(verbose=False)))
    res = sel.select()

    assert res is not None
    assert isinstance(sel.selected_var, np.ndarray)
    assert isinstance(sel.selected_indices, list)

    # 0-based indices in range
    if sel.selected_indices:
        assert all(0 <= i < p for i in sel.selected_indices)


def test_da_result_fields(signal_data, fast):
    X, y, n, p = signal_data
    sel = trexselector.TRexDASelector(X, y, fast(trexselector.TRexDAControl(verbose=False)))
    da_res = sel.select()
    assert da_res is not None
    assert isinstance(da_res.rho_thresh, float)
    assert isinstance(da_res.rho_grid, np.ndarray)
    assert isinstance(da_res.da_method_used, trexselector.DAMethod)
    assert isinstance(da_res.corr_coef_used, float)

    # BT arrays may be empty (depends on method) but must be list-like
    assert isinstance(da_res.FDP_hat_array_bt, list)
    assert isinstance(da_res.Phi_array_bt, list)


def test_da_control_parameter_fields():
    ctrl = trexselector.TRexDAControl()
    ctrl.rho_thresh_da = 0.5
    assert ctrl.rho_thresh_da == pytest.approx(0.5)

    # bt_selection_mode
    ctrl.bt_selection_mode = trexselector.BTSelectionMode.RFaithful
    assert ctrl.bt_selection_mode == trexselector.BTSelectionMode.RFaithful


def test_r_faithful_is_deprecated(signal_data, fast):
    """The deprecated selection mode still runs, and it warns when it reaches the selector."""
    X, y, n, p = signal_data

    def build(mode=None):
        ctrl = trexselector.TRexDAControl()
        if mode is not None:
            ctrl.bt_selection_mode = mode
        selector_control = fast(ctrl)
        selector_control.seed = 7
        selector_control.verbose = False
        return trexselector.TRexDASelector(X.copy(order="F"), y.copy(), selector_control)

    # The default, an explicit FeasibleOnly and a control that is only set stay silent
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        default = build().select()
        feasible = build(trexselector.BTSelectionMode.FeasibleOnly).select()
        trexselector.TRexDAControl().bt_selection_mode = trexselector.BTSelectionMode.RFaithful
    assert np.array_equal(default.selected_var, feasible.selected_var)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        selector = build(trexselector.BTSelectionMode.RFaithful)
    future = [w for w in record if issubclass(w.category, FutureWarning)]
    assert len(future) == 1
    assert str(future[0].message) == ("BTSelectionMode.RFaithful is deprecated. "
                                      "Use the default BTSelectionMode.FeasibleOnly.")
    assert future[0].filename == __file__
    assert len(selector.select().selected_var) == p


# ---------------------------------------------------------------------------
# Properties inherited from TRexSelector base
# ---------------------------------------------------------------------------

def test_base_properties(signal_data, fast):
    X, y, n, p = signal_data
    sel = trexselector.TRexDASelector(X, y, fast(trexselector.TRexDAControl(verbose=False)))
    sel.select()

    assert isinstance(sel.tFDR, float)
    assert isinstance(sel.T_stop, int)
    assert isinstance(sel.dummy_multiplier_L, int)
    assert isinstance(sel.FDP_hat_mat, np.ndarray)
    assert isinstance(sel.Phi_mat, np.ndarray)


# ---------------------------------------------------------------------------
# DAMethod variants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", [
    trexselector.DAMethod.AR1,
    trexselector.DAMethod.EQUI,
    trexselector.DAMethod.BT,
])
def test_da_method_variants(signal_data, method):
    X, y, n, p = signal_data
    da_ctrl = trexselector.TRexDAControl()
    da_ctrl.K = 3
    da_ctrl.da_method = method
    da_ctrl.verbose = False
    sel = trexselector.TRexDASelector(X, y, da_ctrl)
    res = sel.select()
    assert res is not None
    assert res.da_method_used == method


def test_da_method_bt_r_array(signal_data):
    """Bootstrap method populates R_array_bt."""
    X, y, n, p = signal_data
    da_ctrl = trexselector.TRexDAControl()
    da_ctrl.K = 3
    da_ctrl.da_method = trexselector.DAMethod.BT
    da_ctrl.verbose = False
    sel = trexselector.TRexDASelector(X, y, da_ctrl)
    res = sel.select()
    assert res is not None
    # R_array_bt should be a non-None array when BT method is used
    assert res.R_array_bt is not None


def test_da_prior_groups(signal_data):
    """PRIOR_GROUPS runs constrained sub-clustering within the given groups."""
    X, y, n, p = signal_data
    da_ctrl = trexselector.TRexDAControl()
    da_ctrl.K = 3
    da_ctrl.da_method = trexselector.DAMethod.PRIOR_GROUPS
    # p=20 predictors; assign them to 4 groups
    da_ctrl.prior_groups = [[i % 4 for i in range(p)]]  # one constraint level, 4 groups
    da_ctrl.verbose = False
    sel = trexselector.TRexDASelector(X, y, da_ctrl)
    res = sel.select()
    assert res is not None
    # Data-driven rho grid: hc_grid_length points (default min(20, p) = 20),
    # ascending and terminated by the conservative rho = 1 singleton anchor.
    rho_grid = np.asarray(res.rho_grid).ravel()
    assert rho_grid.size == min(20, p)
    assert np.all(np.diff(rho_grid) >= 0)
    assert rho_grid[-1] == pytest.approx(1.0)


def test_da_ar1_uses_coefficient_magnitude(signal_data, fast):
    """The AR1 window follows abs(corr_coef): -0.5 and 0.5 give the same result."""
    X, y, n, p = signal_data

    def run(corr_coef):
        da_ctrl = trexselector.TRexDAControl()
        da_ctrl.da_method = trexselector.DAMethod.AR1
        da_ctrl.corr_coef = corr_coef
        selector_control = fast(da_ctrl)
        selector_control.seed = 7
        selector_control.verbose = False
        sel = trexselector.TRexDASelector(X.copy(order="F"), y.copy(), selector_control)
        return sel.select()

    neg, pos = run(-0.5), run(0.5)
    assert np.array_equal(neg.selected_var, pos.selected_var)
    np.testing.assert_allclose(neg.Phi_prime, pos.Phi_prime)
    np.testing.assert_allclose(neg.Phi_mat, pos.Phi_mat)
    # The field reports the coefficient as supplied
    assert neg.corr_coef_used == pytest.approx(-0.5)


def test_da_rejects_ward_linkage(signal_data, fast):
    """Ward needs squared Euclidean distances, and the correlation distance is not Euclidean."""
    from trexselector.ml_methods.clustering import LinkageMethod

    X, y, n, p = signal_data
    da_ctrl = trexselector.TRexDAControl()
    da_ctrl.hc_linkage = LinkageMethod.WARD
    with pytest.raises(ValueError, match=r"^TRexDASelector: hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA\.$"):
        selector_control = fast(da_ctrl)
        selector_control.verbose = False
        sel = trexselector.TRexDASelector(X, y, selector_control)
        sel.select()


def test_da_ar1_penalty_of_the_last_step_keeps_the_history_monotone():
    """AR1 deflates every step with the penalty of the last step.

    The deflated history is then non-decreasing, so the calibrated occurrences Phi' of the FDP
    estimator never exceed the deflated occurrences of the last step. A penalty per step breaks
    this in about every second run of this design. The design is tall (p < n / 2 - 1), so no
    random experiment exhausts its path within the T-loop.
    """
    n, p, rho = 150, 60, 0.7
    for seed in range(1, 7):
        rng = np.random.default_rng(seed)
        X = np.zeros((n, p), order="F")
        X[:, 0] = rng.standard_normal(n)
        for j in range(1, p):
            X[:, j] = rho * X[:, j - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
        beta = np.zeros(p)
        beta[[9, 29, 49]] = 2.0
        y = X @ beta + rng.standard_normal(n)

        da_ctrl = trexselector.TRexDAControl()
        da_ctrl.K = 10
        da_ctrl.da_method = trexselector.DAMethod.AR1
        da_ctrl.tFDR = 0.2
        da_ctrl.seed = seed
        da_ctrl.verbose = False
        sel = trexselector.TRexDASelector(X, y, da_ctrl)
        sel.select()

        phi_da = np.asarray(sel.Phi_mat)[-1]
        Phi_prime = np.asarray(sel.Phi_prime).ravel()
        assert np.all(Phi_prime <= phi_da + 1e-12), f"Phi' above the deflated Phi, seed {seed}"


@pytest.mark.parametrize("method", [trexselector.DAMethod.AR1, trexselector.DAMethod.EQUI])
def test_da_unusable_coefficient_is_estimated(signal_data, fast, method, warning_texts):
    """A corr_coef outside [-1, 1] is replaced by the estimate, with a UserWarning."""
    X, y, n, p = signal_data

    def run(corr_coef):
        da_ctrl = trexselector.TRexDAControl()
        da_ctrl.da_method = method
        da_ctrl.corr_coef = corr_coef
        selector_control = fast(da_ctrl)
        selector_control.seed = 7
        selector_control.verbose = False
        sel = trexselector.TRexDASelector(X.copy(order="F"), y.copy(), selector_control)
        result, texts = warning_texts(sel.select)
        return result.corr_coef_used, " ".join(texts)

    estimated, warning = run(-2.0)
    assert "corr_coef" not in warning
    for unusable in (-1.5, 1.5, -2.5, float("nan")):
        coefficient, warning = run(unusable)
        assert coefficient == pytest.approx(estimated)
        assert "corr_coef" in warning

    coefficient, warning = run(-0.5)
    assert coefficient == pytest.approx(-0.5)
    assert "corr_coef" not in warning


def test_da_ar1_rejects_unit_threshold(signal_data):
    """AR1 takes thresholds in [0, 1): at 1 the window holds no neighbor. EQUI accepts 1."""
    X, y, n, p = signal_data
    da_ctrl = trexselector.TRexDAControl()
    da_ctrl.da_method = trexselector.DAMethod.AR1
    da_ctrl.rho_thresh_da = 1.0
    with pytest.raises(ValueError, match="rho_thresh_da"):
        da_ctrl.verbose = False
        trexselector.TRexDASelector(X, y, da_ctrl)

    da_ctrl.da_method = trexselector.DAMethod.EQUI
    da_ctrl.verbose = False
    trexselector.TRexDASelector(X, y, da_ctrl)


def test_da_prior_groups_rejects_negative_labels(signal_data):
    """Negative prior-group labels are rejected at validation."""
    X, y, n, p = signal_data
    da_ctrl = trexselector.TRexDAControl()
    da_ctrl.da_method = trexselector.DAMethod.PRIOR_GROUPS
    da_ctrl.prior_groups = [[-1] + [i % 4 for i in range(p - 1)]]
    with pytest.raises(ValueError, match=r"^TRexDASelector: the labels of prior_groups must be >= 0\. Got: -1$"):
        da_ctrl.verbose = False
        trexselector.TRexDASelector(X, y, da_ctrl).select()


def test_da_prior_groups_method_needs_groups(signal_data):
    """PRIOR_GROUPS without prior_groups is rejected at construction."""
    X, y, n, p = signal_data
    da_ctrl = trexselector.TRexDAControl()
    da_ctrl.da_method = trexselector.DAMethod.PRIOR_GROUPS
    with pytest.raises(ValueError, match="^TRexDASelector: da_method = PRIOR_GROUPS needs prior_groups"):
        da_ctrl.verbose = False
        trexselector.TRexDASelector(X, y, da_ctrl)


@pytest.mark.parametrize("method", [trexselector.DAMethod.BT, trexselector.DAMethod.NN])
def test_da_grid_methods_report_the_reference_threshold(method):
    """The matrices of the selector belong to the reference threshold of the grid."""
    rng = np.random.default_rng(42)
    n, p = 100, 40
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = 5.0 * X[:, 0] - 4.0 * X[:, 1] + 3.0 * X[:, 2] + rng.standard_normal(n)

    da_ctrl = trexselector.TRexDAControl()
    da_ctrl.da_method = method
    da_ctrl.K = 5
    da_ctrl.tFDR = 0.2
    da_ctrl.seed = 42
    da_ctrl.verbose = False
    sel = trexselector.TRexDASelector(X, y, da_ctrl)
    res = sel.select()

    # Grid of 20 thresholds, reference element 15 (index 14)
    assert res.rho_grid.size == 20
    assert np.array_equal(sel.FDP_hat_mat, res.FDP_hat_array_bt[14])
    assert np.array_equal(sel.Phi_mat, res.Phi_array_bt[14])

    # The result holds the arrays, its two base matrices stay empty
    assert res.FDP_hat_mat.size == 0
    assert res.Phi_mat.size == 0

    # One row per stopping time, one less for the selection counts
    assert res.FDP_hat_array_bt[14].shape[0] == sel.T_stop
    assert res.R_array_bt[14].shape[0] == max(sel.T_stop - 1, 1)

    # The selection counts of the selector belong to the selected threshold
    if res.rho_thresh >= 0:
        grid = res.rho_grid.ravel()
        assert any(np.array_equal(sel.R_mat, res.R_array_bt[r])
                   for r in range(grid.size) if grid[r] == res.rho_thresh)


@pytest.mark.parametrize("method", [trexselector.DAMethod.AR1, trexselector.DAMethod.EQUI])
def test_da_window_methods_report_no_grid(signal_data, fast, method):
    """AR1 and EQUI report -2 as rho_thresh, an empty grid and empty arrays."""
    X, y, n, p = signal_data
    da_ctrl = trexselector.TRexDAControl()
    da_ctrl.da_method = method
    selector_control = fast(da_ctrl)
    selector_control.verbose = False
    sel = trexselector.TRexDASelector(X, y, selector_control)
    res = sel.select()
    assert res.da_method_used == method
    assert res.rho_thresh == -2.0
    assert res.rho_grid.size == 0
    assert len(res.FDP_hat_array_bt) == 0


def test_da_prior_groups_set_the_method(signal_data, fast):
    """Supplied prior groups make PRIOR_GROUPS the method of the run."""
    X, y, n, p = signal_data
    da_ctrl = trexselector.TRexDAControl()
    assert da_ctrl.da_method == trexselector.DAMethod.BT
    da_ctrl.prior_groups = [[i % 4 for i in range(p)]]
    selector_control = fast(da_ctrl)
    selector_control.verbose = False
    sel = trexselector.TRexDASelector(X, y, selector_control)
    res = sel.select()
    assert res.da_method_used == trexselector.DAMethod.PRIOR_GROUPS


# ---------------------------------------------------------------------------
# The exchangeable-tie band: the default leaves the choice to the selector
# ---------------------------------------------------------------------------

def _clustered_design():
    """Ten clusters of four nearly equal columns, the signal in the first three."""
    rng = np.random.default_rng(11)
    n = 120
    bases = rng.standard_normal((n, 10))
    X = np.repeat(bases, 4, axis=1) + 0.1 * rng.standard_normal((n, 40))
    y = 3.0 * bases[:, :3].sum(axis=1) + rng.standard_normal(n)
    return np.asfortranarray(X), y


def _band_run(selector_class, alpha=None):
    X, y = _clustered_design()
    # The same base settings on the control of either selector
    with_da = selector_class is trexselector.TRexDASelector
    ctrl = trexselector.TRexDAControl() if with_da else trexselector.TRexControl()
    ctrl.K = 50
    ctrl.max_dummy_multiplier = 2
    ctrl.solver_type = trexselector.TSolverType.TOMP
    if alpha is not None:
        ctrl.solver_params.exch_tie_alpha = alpha
    ctrl.tFDR = 0.2
    ctrl.seed = 5
    ctrl.verbose = False
    if with_da:
        ctrl.da_method = trexselector.DAMethod.BT
    selector = selector_class(X, y, ctrl)
    selector.select()
    # The occurrences of the selector: for BT they belong to the reference threshold
    return np.asarray(selector.selected_indices).copy(), np.asarray(selector.Phi_mat).copy()


def _differ(a, b):
    """Two runs differ when the T-loops ended at different steps or an occurrence differs."""
    return a[1].shape != b[1].shape or bool(np.any(a[1] != b[1]))


def test_band_left_to_the_selector_runs_with_the_da_width():
    """T-Rex+DA runs a greedy solver with a band of 0.25 by default, and 0 switches it off."""
    assert trexselector.TRexControl().solver_params.exch_tie_alpha == -1.0
    by_default = _band_run(trexselector.TRexDASelector)
    with_width = _band_run(trexselector.TRexDASelector, 0.25)
    without = _band_run(trexselector.TRexDASelector, 0.0)
    assert np.array_equal(by_default[0], with_width[0])
    assert not _differ(by_default, with_width)
    assert _differ(by_default, without)


def test_band_left_to_the_selector_is_off_for_the_plain_selector():
    """The plain selector runs without the band unless the control sets it."""
    by_default = _band_run(trexselector.TRexSelector)
    without = _band_run(trexselector.TRexSelector, 0.0)
    with_width = _band_run(trexselector.TRexSelector, 0.25)
    assert np.array_equal(by_default[0], without[0])
    assert not _differ(by_default, without)
    assert _differ(by_default, with_width)


# ---------------------------------------------------------------------------
# The state of the selector object
# ---------------------------------------------------------------------------

_DA_STATE = ("da_method_used", "corr_coef_used", "rho_grid", "rho_thresh", "FDP_hat_array_bt", "Phi_array_bt",
             "R_array_bt")


def _same(a, b):
    """Whether two values of a state field are the same, arrays and lists of arrays included."""
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return np.array_equal(np.asarray(a), np.asarray(b)) if isinstance(a, np.ndarray) else a == b


@pytest.mark.parametrize("method", ["BT", "AR1"])
def test_the_selector_has_the_fields_of_its_result_as_properties(signal_data, fast, method):
    """Each field of the dependency record is a property of the selector, as in R: the defaults of the
    result before select(), and the values of the run after it."""
    X, y, n, p = signal_data
    control = fast(trexselector.TRexDAControl())
    control.da_method = getattr(trexselector.DAMethod, method)
    control.seed = 7
    control.verbose = False
    sel = trexselector.TRexDASelector(X, y, control)

    fresh = sel.get_result()
    for name in _DA_STATE:
        assert _same(getattr(sel, name), getattr(fresh, name)), name
    assert len(sel.rho_grid) == 0 and sel.FDP_hat_array_bt == []

    res = sel.select()
    for name in _DA_STATE:
        assert _same(getattr(sel, name), getattr(res, name)), name
    assert sel.da_method_used == getattr(trexselector.DAMethod, method)
    assert isinstance(sel.corr_coef_used, float) and isinstance(sel.rho_thresh, float)
    # BT has the grid and its arrays, AR1 has none
    assert (len(sel.rho_grid) > 0) == (method == "BT")
    assert (len(sel.FDP_hat_array_bt) > 0) == (method == "BT")
    with pytest.raises(AttributeError):
        sel.da_method_used = trexselector.DAMethod.NN
