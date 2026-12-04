"""
Tests for TRexScreeningSelector.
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
    sel = trexselector.TRexScreeningSelector(X, y, screening_control=fast(trexselector.TRexScreeningControl()),
                                             verbose=False)
    assert sel is not None


def test_dimension_mismatch_raises(signal_data, fast):
    X, y, n, p = signal_data
    y_bad = np.random.randn(n + 10)
    with pytest.raises(Exception):
        trexselector.TRexScreeningSelector(X, y_bad, screening_control=fast(trexselector.TRexScreeningControl()),
                                           verbose=False)


# ---------------------------------------------------------------------------
# Execution and result fields
# ---------------------------------------------------------------------------

def test_execution_and_result(signal_data, fast):
    X, y, n, p = signal_data
    sel = trexselector.TRexScreeningSelector(X, y, screening_control=fast(trexselector.TRexScreeningControl()),
                                             verbose=False)
    res = sel.select()

    assert res is not None
    assert isinstance(sel.selected_var, np.ndarray)
    assert isinstance(sel.selected_indices, list)

    if sel.selected_indices:
        assert all(0 <= i < p for i in sel.selected_indices)


def test_screen_result_fields(signal_data, fast):
    X, y, n, p = signal_data
    sel = trexselector.TRexScreeningSelector(X, y, screening_control=fast(trexselector.TRexScreeningControl()),
                                             verbose=False)
    screen_res = sel.select()
    assert screen_res is not None
    assert isinstance(screen_res.estimated_FDR, float)
    assert isinstance(screen_res.bootstrap_used, bool)
    assert isinstance(screen_res.confidence_level, float)
    assert isinstance(screen_res.avg_beta, np.ndarray)
    assert isinstance(screen_res.dummy_betas, np.ndarray)
    assert isinstance(screen_res.corr_coef_used, float)


# ---------------------------------------------------------------------------
# Screen control parameter fields
# ---------------------------------------------------------------------------

def test_screen_control_n_blocks():
    ctrl = trexselector.TRexScreeningControl()
    ctrl.n_blocks = 5
    assert ctrl.n_blocks == 5


def test_screen_control_fields():
    ctrl = trexselector.TRexScreeningControl()
    ctrl.use_bootstrap_ci = False
    ctrl.R_boot = 50
    ctrl.corr_coef = 0.5
    assert ctrl.use_bootstrap_ci is False
    assert ctrl.R_boot == 50
    assert ctrl.corr_coef == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Properties inherited from TRexSelector base
# ---------------------------------------------------------------------------

def test_base_properties(signal_data, fast):
    X, y, n, p = signal_data
    sel = trexselector.TRexScreeningSelector(X, y, screening_control=fast(trexselector.TRexScreeningControl()),
                                             verbose=False)
    sel.select()

    assert isinstance(sel.tFDR, float)
    assert isinstance(sel.T_stop, int)
    assert isinstance(sel.FDP_hat_mat, np.ndarray)


# ---------------------------------------------------------------------------
# ScreeningMethod variants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", [
    trexselector.ScreeningMethod.TREX,
    trexselector.ScreeningMethod.TREX_DA_AR1,
    trexselector.ScreeningMethod.TREX_DA_EQUI,
    trexselector.ScreeningMethod.TREX_DA_BLOCK_EQUI,
    trexselector.ScreeningMethod.TREX_DA_NN,
])
def test_screen_method_variants(signal_data, method):
    X, y, n, p = signal_data
    screen_ctrl = trexselector.TRexScreeningControl()
    screen_ctrl.K = 3
    screen_ctrl.screening_method = method
    if method == trexselector.ScreeningMethod.TREX_DA_BLOCK_EQUI:
        screen_ctrl.n_blocks = 2
    sel = trexselector.TRexScreeningSelector(X, y, screening_control=screen_ctrl, verbose=False)
    res = sel.select()
    assert res is not None
    assert isinstance(res.estimated_FDR, float)
    assert 0.0 <= res.estimated_FDR <= 1.0


@pytest.mark.parametrize("method, rho_thr", [
    (trexselector.ScreeningMethod.TREX, 1.5),
    (trexselector.ScreeningMethod.TREX_DA_EQUI, -0.5),
    (trexselector.ScreeningMethod.TREX_DA_EQUI, float("nan")),
    (trexselector.ScreeningMethod.TREX_DA_AR1, 1.0),
    (trexselector.ScreeningMethod.TREX_DA_NN, 1.0),
])
def test_screen_rejects_invalid_rho_threshold(signal_data, method, rho_thr):
    """rho_thresh_da is checked at construction: [0, 1], and [0, 1) for TREX_DA_AR1."""
    X, y, n, p = signal_data
    screen_ctrl = trexselector.TRexScreeningControl()
    screen_ctrl.screening_method = method
    screen_ctrl.rho_thresh_da = rho_thr
    with pytest.raises(ValueError, match="rho_thresh_da"):
        trexselector.TRexScreeningSelector(X, y, screening_control=screen_ctrl, verbose=False)


@pytest.mark.parametrize("n_blocks", [0, 21])
def test_screen_rejects_invalid_block_count(signal_data, n_blocks):
    """TREX_DA_BLOCK_EQUI takes between 1 and p blocks (p = 20)."""
    X, y, n, p = signal_data
    screen_ctrl = trexselector.TRexScreeningControl()
    screen_ctrl.screening_method = trexselector.ScreeningMethod.TREX_DA_BLOCK_EQUI
    screen_ctrl.n_blocks = n_blocks
    with pytest.raises(ValueError, match="n_blocks"):
        trexselector.TRexScreeningSelector(X, y, screening_control=screen_ctrl, verbose=False)


def test_screen_ar1_window_edges(signal_data):
    """TREX_DA_AR1: the window follows abs(corr_coef), and a zero threshold is the full window."""
    X, y, n, p = signal_data
    screen_ctrl = trexselector.TRexScreeningControl()
    screen_ctrl.K = 10

    def run(corr_coef, rho_thr):
        screen_ctrl.screening_method = trexselector.ScreeningMethod.TREX_DA_AR1
        screen_ctrl.corr_coef = corr_coef
        screen_ctrl.rho_thresh_da = rho_thr
        sel = trexselector.TRexScreeningSelector(X.copy(order="F"), y.copy(), screening_control=screen_ctrl, seed=7,
                                                 verbose=False)
        return sel.select()

    neg, pos = run(-0.5, 0.02), run(0.5, 0.02)
    assert np.array_equal(neg.selected_var, pos.selected_var)
    np.testing.assert_allclose(neg.Phi_mat, pos.Phi_mat)

    full, unit = run(0.5, 0.0), run(1.0, 0.02)
    assert np.all(np.isfinite(full.Phi_mat))
    np.testing.assert_allclose(full.Phi_mat, unit.Phi_mat)


@pytest.mark.parametrize("method", [
    trexselector.ScreeningMethod.TREX_DA_AR1,
    trexselector.ScreeningMethod.TREX_DA_EQUI,
    trexselector.ScreeningMethod.TREX_DA_BLOCK_EQUI,
    trexselector.ScreeningMethod.TREX_DA_NN,
])
def test_screen_unusable_coefficient_is_estimated(signal_data, method, capfd):
    """A corr_coef outside [-1, 1] is replaced by the estimate, with a warning on stderr."""
    X, y, n, p = signal_data
    screen_ctrl = trexselector.TRexScreeningControl()
    screen_ctrl.K = 5

    def run(corr_coef):
        screen_ctrl.screening_method = method
        screen_ctrl.corr_coef = corr_coef
        sel = trexselector.TRexScreeningSelector(X.copy(order="F"), y.copy(), screening_control=screen_ctrl, seed=7,
                                                 verbose=False)
        capfd.readouterr()
        coefficient = sel.select().corr_coef_used
        return coefficient, capfd.readouterr().err

    estimated, warning = run(-2.0)
    assert "corr_coef" not in warning
    for unusable in (-1.5, 1.5, -2.5, float("nan")):
        coefficient, warning = run(unusable)
        assert coefficient == pytest.approx(estimated)
        assert "corr_coef" in warning

    coefficient, warning = run(-0.5)
    assert coefficient == pytest.approx(-0.5)
    assert "corr_coef" not in warning


@pytest.mark.parametrize("field, value", [
    ("R_boot", 0),
    ("R_boot", 1),
    ("ci_grid_step", 0.0),
    ("ci_grid_step", -0.01),
    ("ci_grid_step", 1.5),
    ("ci_grid_step", float("nan")),
])
@pytest.mark.parametrize("use_bootstrap", [False, True])
def test_screen_rejects_invalid_bootstrap_parameters(signal_data, field, value, use_bootstrap):
    """R_boot is at least 2 and ci_grid_step lies in (0, 1], whether or not the bootstrap is on."""
    X, y, n, p = signal_data
    screen_ctrl = trexselector.TRexScreeningControl()
    screen_ctrl.use_bootstrap_ci = use_bootstrap
    setattr(screen_ctrl, field, value)
    with pytest.raises(ValueError, match=field):
        trexselector.TRexScreeningSelector(X, y, screening_control=screen_ctrl, verbose=False)


@pytest.mark.parametrize("use_bootstrap", [False, True])
def test_screen_empty_selection_reports_one(use_bootstrap):
    """The estimated FDR is one over the number of selected variables, and 1 for an empty selection."""
    rng = np.random.default_rng(21)
    n, p = 80, 40
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y_noise = rng.standard_normal(n)

    # A response orthogonal to the design and to the intercept leaves every variable behind
    # the first dummy, so nothing is selected
    basis = np.column_stack([np.ones(n), X])
    y_orth = y_noise - basis @ np.linalg.lstsq(basis, y_noise, rcond=None)[0]

    screen_ctrl = trexselector.TRexScreeningControl()
    screen_ctrl.use_bootstrap_ci = use_bootstrap
    screen_ctrl.R_boot = 100
    res = trexselector.TRexScreeningSelector(X.copy(order="F"), y_orth, screening_control=screen_ctrl,
                                             seed=5, verbose=False).select()
    assert np.asarray(res.selected_var).sum() == 0
    assert res.estimated_FDR == pytest.approx(1.0)

    y_signal = 5 * X[:, 1] - 5 * X[:, 9] + 5 * X[:, 20] + 0.1 * y_noise
    res = trexselector.TRexScreeningSelector(X.copy(order="F"), y_signal, seed=5, verbose=False).select()
    selected = np.asarray(res.selected_var).sum()
    assert selected > 0
    assert res.estimated_FDR == pytest.approx(1.0 / selected)


def test_screen_nn_groups_and_empty_group(signal_data):
    """TREX_DA_NN: a zero threshold keeps every neighbor (equals TREX_DA_AR1), and a variable
    without a correlated neighbor keeps its relative occurrence (equals plain screening)."""
    X, y, n, p = signal_data
    screen_ctrl = trexselector.TRexScreeningControl()
    screen_ctrl.K = 10

    def run(X_run, y_run, method, rho_thr):
        screen_ctrl.screening_method = method
        screen_ctrl.corr_coef = 0.5
        screen_ctrl.rho_thresh_da = rho_thr
        sel = trexselector.TRexScreeningSelector(X_run.copy(order="F"), y_run.copy(), screening_control=screen_ctrl,
                                                 seed=7, verbose=False)
        return sel.select()

    method = trexselector.ScreeningMethod
    nn_all, ar1_all = run(X, y, method.TREX_DA_NN, 0.0), run(X, y, method.TREX_DA_AR1, 0.0)
    assert np.array_equal(nn_all.selected_var, ar1_all.selected_var)
    np.testing.assert_allclose(nn_all.Phi_mat, ar1_all.Phi_mat)

    # Centered orthonormal columns have no correlated neighbor
    rng = np.random.default_rng(5)
    centered = rng.standard_normal((n, p))
    centered -= centered.mean(axis=0)
    X_orth = np.linalg.qr(centered)[0]
    y_orth = X_orth[:, 0] * 5 - X_orth[:, 7] * 4 + X_orth[:, 15] * 3 + 0.01 * rng.standard_normal(n)
    nn_none, plain = run(X_orth, y_orth, method.TREX_DA_NN, 0.5), run(X_orth, y_orth, method.TREX, 0.5)
    assert np.array_equal(nn_none.selected_var, plain.selected_var)
    np.testing.assert_allclose(nn_none.Phi_mat, plain.Phi_mat)
    # A penalty of one half for an empty group would select nothing
    assert np.asarray(nn_none.selected_var).sum() > 0


def test_screen_auto_estimate_cor(signal_data):
    """corr_coef = -2.0 triggers auto-estimation of the correlation coefficient."""
    X, y, n, p = signal_data
    screen_ctrl = trexselector.TRexScreeningControl()
    screen_ctrl.K = 3
    screen_ctrl.screening_method = trexselector.ScreeningMethod.TREX_DA_AR1
    screen_ctrl.corr_coef = -2.0  # sentinel: auto-estimate
    sel = trexselector.TRexScreeningSelector(X, y, screening_control=screen_ctrl, verbose=False)
    res = sel.select()
    assert res is not None
    # corr_coef_used should have been filled in
    assert isinstance(res.corr_coef_used, float)


def _screen_design():
    rng = np.random.default_rng(11)
    n, p = 100, 60
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = X[:, :5] @ np.full(5, 3.0) + rng.standard_normal(n)
    return X, y, n, p


def _screen_phi(X, y, strategy, seed=3):
    ctrl = trexselector.TRexScreeningControl()
    ctrl.K = 10
    ctrl.lloop_strategy = getattr(trexselector.LLoopStrategy, strategy)
    sel = trexselector.TRexScreeningSelector(X, y, screening_control=ctrl, seed=seed, verbose=False)
    sel.select()
    return np.asarray(sel.Phi_mat).copy(), ctrl


def test_screen_takes_the_four_strategies_of_the_core():
    """The strategy of the control reaches the selector, and each strategy equals its seeded twin."""
    X, y, n, p = _screen_design()

    def differ(seed):
        return not np.array_equal(_screen_phi(X, y, "PERMUTATION", seed)[0], _screen_phi(X, y, "STANDARD", seed)[0])

    # The relative occurrences of the two draws coincide for some seeds, so the test takes the
    # first seed at which they differ.
    seed = next((s for s in range(3, 203) if differ(s)), None)
    assert seed is not None, "200 seeds in a row gave equal occurrences"
    standard, _ = _screen_phi(X, y, "STANDARD", seed)
    permutation, _ = _screen_phi(X, y, "PERMUTATION", seed)
    assert np.array_equal(_screen_phi(X, y, "SEEDED", seed)[0], standard)
    assert np.array_equal(_screen_phi(X, y, "PERMUTATION_SEEDED", seed)[0], permutation)


@pytest.mark.parametrize("strategy", ["HCONCAT", "SKIPL"])
def test_screen_refuses_the_growth_strategies(strategy):
    """The screening is one pass at L = p. The root class neither remaps nor changes the control."""
    X, y, n, p = _screen_design()
    ctrl = trexselector.TRexScreeningControl()
    ctrl.lloop_strategy = getattr(trexselector.LLoopStrategy, strategy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="only the STANDARD, SEEDED, PERMUTATION, and PERMUTATION_SEEDED"):
            trexselector.TRexScreeningSelector(X, y, screening_control=ctrl, verbose=False)
    assert ctrl.lloop_strategy == getattr(trexselector.LLoopStrategy, strategy)


def test_screen_base_attributes_hold_the_fixed_values_of_a_screening_run():
    """One pass at T = 1 and L = p, without a target and without a calibration."""
    X, y, n, p = _screen_design()
    ctrl = trexselector.TRexScreeningControl()
    ctrl.K = 10
    sel = trexselector.TRexScreeningSelector(X, y, screening_control=ctrl, seed=3, verbose=False)
    res = sel.select()
    n_selected = len(sel.selected_indices)

    assert sel.T_stop == 1
    assert sel.dummy_multiplier_L == 1
    assert sel.num_dummies == p
    assert sel.v_thresh == 0.5
    assert sel.tFDR == 0.0
    assert np.asarray(sel.R_mat).shape == (1, 1)
    assert np.asarray(sel.R_mat)[0, 0] == n_selected
    assert np.asarray(sel.FDP_hat_mat).shape == (1, 1)
    assert np.asarray(sel.FDP_hat_mat)[0, 0] == 0.0
    assert np.array_equal(np.asarray(sel.Phi_prime).ravel(), np.asarray(sel.Phi_mat).ravel())
    assert res.estimated_FDR == 1.0 / max(1, n_selected)

    # The fields of the screening without bootstrap and without a filter
    assert not res.bootstrap_used
    assert res.confidence_level == 0.0
    assert res.corr_coef_used == 0.0
    assert np.asarray(res.avg_beta).shape == (p,)
    assert np.asarray(res.dummy_betas).size > 0
    assert np.all(np.asarray(res.dummy_betas) != 0.0)

    # A supplied coefficient of a dependency-aware variant is reported as it is
    # The control of the first run, with a dependency-aware variant
    ctrl.screening_method = trexselector.ScreeningMethod.TREX_DA_AR1
    ctrl.corr_coef = 0.5
    filtered = trexselector.TRexScreeningSelector(X, y, screening_control=ctrl, seed=3, verbose=False)
    assert filtered.select().corr_coef_used == 0.5


# ---------------------------------------------------------------------------
# The state of the selector object
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bootstrap", [False, True])
def test_the_selector_has_the_fields_of_its_result_as_properties(signal_data, fast, bootstrap):
    """Each screening field of the result is a property of the selector, as in R: the defaults of the
    result before select(), and the values of the run after it."""
    X, y, n, p = signal_data
    names = ("estimated_FDR", "bootstrap_used", "confidence_level", "corr_coef_used", "avg_beta", "dummy_betas")
    control = fast(trexselector.TRexScreeningControl())
    control.use_bootstrap_ci = bootstrap
    sel = trexselector.TRexScreeningSelector(X, y, screening_control=control, seed=7, verbose=False)

    fresh = sel.get_result()
    for name in names:
        assert np.array_equal(np.asarray(getattr(sel, name)), np.asarray(getattr(fresh, name))), name
    assert len(sel.avg_beta) == 0 and sel.bootstrap_used is False

    res = sel.select()
    for name in names:
        assert np.array_equal(np.asarray(getattr(sel, name)), np.asarray(getattr(res, name))), name
    assert sel.estimated_FDR > 0
    assert len(sel.avg_beta) == p
    assert isinstance(sel.bootstrap_used, bool) and isinstance(sel.confidence_level, float)
    with pytest.raises(AttributeError):
        sel.estimated_FDR = 0.5
