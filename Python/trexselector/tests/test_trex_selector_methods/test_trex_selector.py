"""
Tests for TRexSelector: properties, type checks, and consistency.
"""
import copy
import math
import pickle
import re

import numpy as np
import pytest
import trexselector
from trexselector import DummyDistribution, TSolverType, TSolverParams


# ---------------------------------------------------------------------------
# Instantiation
# ---------------------------------------------------------------------------

def test_instantiation(signal_data, fast_control):
    X, y, n, p = signal_data
    fast_control.verbose = False
    sel = trexselector.TRexSelector(X, y, fast_control)
    assert sel is not None


def test_a_stagnation_window_of_zero_steps_is_refused(signal_data, fast_control):
    X, y, _, _ = signal_data
    fast_control.tloop_max_stagnant_steps = 0
    with pytest.raises(ValueError, match="tloop_max_stagnant_steps must be >= 1"):
        fast_control.seed = 1
        fast_control.verbose = False
        trexselector.TRexSelector(X, y, fast_control)
    fast_control.tloop_max_stagnant_steps = 1
    fast_control.seed = 1
    fast_control.verbose = False
    trexselector.TRexSelector(X, y, fast_control).restore()


def test_dimension_mismatch_raises(signal_data, fast_control):
    X, y, n, p = signal_data
    y_bad = np.random.randn(n + 10)
    with pytest.raises(Exception):
        fast_control.verbose = False
        trexselector.TRexSelector(X, y_bad, fast_control)


# ---------------------------------------------------------------------------
# Post-selection property types and shapes
# ---------------------------------------------------------------------------

def test_properties_after_selection(signal_data, fast_control):
    X, y, n, p = signal_data
    fast_control.verbose = False
    sel = trexselector.TRexSelector(X, y, fast_control)
    sel.select()

    # Scalar properties
    assert isinstance(sel.tFDR, float)
    assert isinstance(sel.v_thresh, float)
    assert isinstance(sel.y_mean, float)
    assert isinstance(sel.K, int)
    assert isinstance(sel.T_stop, int)
    assert isinstance(sel.dummy_multiplier_L, int)
    assert isinstance(sel.num_selected, int)

    # Vector properties
    assert isinstance(sel.selected_var, np.ndarray)
    assert sel.selected_var.shape == (p,)
    assert isinstance(sel.selected_indices, list)

    assert isinstance(sel.X_means, np.ndarray)
    assert sel.X_means.shape == (p,)
    assert isinstance(sel.X_scales, np.ndarray)
    assert sel.X_scales.shape == (p,)

    assert isinstance(sel.voting_grid, np.ndarray)
    assert isinstance(sel.Phi_prime, np.ndarray)
    assert sel.Phi_prime.shape == (p,)

    # Matrix properties
    assert isinstance(sel.FDP_hat_mat, np.ndarray)
    assert sel.FDP_hat_mat.ndim == 2
    assert isinstance(sel.Phi_mat, np.ndarray)
    assert sel.Phi_mat.ndim == 2
    assert isinstance(sel.R_mat, np.ndarray)
    assert sel.R_mat.ndim == 2


# ---------------------------------------------------------------------------
# Consistency checks
# ---------------------------------------------------------------------------

def test_selected_var_indices_consistent(signal_data, fast_control):
    X, y, n, p = signal_data
    fast_control.verbose = False
    sel = trexselector.TRexSelector(X, y, fast_control)
    sel.select()

    sv = sel.selected_var
    idx = sel.selected_indices

    assert len(sv) == p
    assert all(v in (0, 1) for v in sv)
    assert sel.num_selected == int(sv.sum())

    # Indices are 0-based and within [0, p)
    if idx:
        assert all(0 <= i < p for i in idx)

    # Consistency: selected_var[i] == 1 iff i in selected_indices
    for i in idx:
        assert sv[i] == 1


# ---------------------------------------------------------------------------
# TRexControl new fields
# ---------------------------------------------------------------------------

def test_trex_control_new_fields():
    ctrl = trexselector.TRexControl()

    # Threading
    ctrl.max_outer_threads = 2
    ctrl.max_inner_threads = 2
    assert ctrl.max_outer_threads == 2
    assert ctrl.max_inner_threads == 2

    # Memory mapping
    ctrl.use_memory_mapping = False
    assert ctrl.use_memory_mapping is False

    # Solver type
    ctrl.solver_type = trexselector.TSolverType.TLASSO
    assert ctrl.solver_type == trexselector.TSolverType.TLASSO

    # Solver hyperparameters
    hp = trexselector.TSolverParams()
    hp.lambda2 = 0.05
    hp.tol = 1e-8
    ctrl.solver_params = hp
    assert ctrl.solver_params.lambda2 == pytest.approx(0.05)

    # Dummy distribution
    ctrl.dummy_distribution = trexselector.DummyDistribution.student_t(df=5.0)
    assert ctrl.dummy_distribution.get_type() == trexselector.DummyDistribution.Type.STUDENT_T

    # Scaling mode
    ctrl.scaling_mode = trexselector.ScalingMode.ZSCORE
    assert ctrl.scaling_mode == trexselector.ScalingMode.ZSCORE


def test_trex_control_with_tlasso_solver(signal_data):
    X, y, n, p = signal_data
    ctrl = trexselector.TRexControl()
    ctrl.K = 3
    ctrl.solver_type = trexselector.TSolverType.TLASSO
    ctrl.verbose = False
    sel = trexselector.TRexSelector(X, y, ctrl)
    res = sel.select()
    assert res is not None


# ---------------------------------------------------------------------------
# TRexResult fields
# ---------------------------------------------------------------------------

def test_selection_result_fields(signal_data, fast_control):
    X, y, n, p = signal_data
    fast_control.verbose = False
    sel = trexselector.TRexSelector(X, y, fast_control)
    res = sel.select()

    assert isinstance(res.selected_var, np.ndarray)
    assert isinstance(res.v_thresh, float)
    assert isinstance(res.T_stop, int)
    assert isinstance(res.num_dummies, int)
    assert isinstance(res.dummy_multiplier_L, int)
    assert isinstance(res.FDP_hat_mat, np.ndarray)
    assert isinstance(res.Phi_mat, np.ndarray)
    assert isinstance(res.Phi_prime, np.ndarray)
    assert isinstance(res.R_mat, np.ndarray)
    assert isinstance(res.voting_grid, np.ndarray)


# ---------------------------------------------------------------------------
# LLoopStrategy variants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", [
    trexselector.LLoopStrategy.SKIPL,
    trexselector.LLoopStrategy.STANDARD,
    trexselector.LLoopStrategy.HCONCAT,
    trexselector.LLoopStrategy.PERMUTATION,
    trexselector.LLoopStrategy.PERMUTATION_SEEDED,
    trexselector.LLoopStrategy.SEEDED,
])
def test_lloop_strategy_variants(signal_data, warning_texts, strategy):
    X, y, n, p = signal_data
    ctrl = trexselector.TRexControl()
    ctrl.K = 3
    ctrl.lloop_strategy = strategy
    ctrl.verbose = False
    sel, texts = warning_texts(lambda: trexselector.TRexSelector(X, y, trex_control=ctrl))
    # SKIPL with the default budget and no stagnation stop says so (test_skipl_large_budget_without_stop_warns)
    skipl = strategy == trexselector.LLoopStrategy.SKIPL
    assert [t.startswith("TRexSelector: lloop_strategy = SKIPL with max_dummy_multiplier >= 10") for t in texts] == (
        [True] if skipl else [])
    res = sel.select()
    assert res is not None


@pytest.mark.parametrize("strategy,multiplier,stop,expected", [
    (trexselector.LLoopStrategy.SKIPL, 10, None, True),
    (trexselector.LLoopStrategy.SKIPL, 5, None, False),
    (trexselector.LLoopStrategy.SKIPL, 20, True, False),
    (trexselector.LLoopStrategy.STANDARD, 20, None, False),
])
def test_skipl_large_budget_without_stop_warns(signal_data, warning_texts, strategy, multiplier, stop, expected):
    X, y, n, p = signal_data
    ctrl = trexselector.TRexControl()
    ctrl.K = 3
    ctrl.solver_type = TSolverType.TLARS
    ctrl.lloop_strategy = strategy
    ctrl.max_dummy_multiplier = multiplier
    ctrl.tloop_stagnation_stop = stop
    ctrl.verbose = False
    _, texts = warning_texts(lambda: trexselector.TRexSelector(X, y, trex_control=ctrl))
    assert any(t.startswith("TRexSelector: lloop_strategy = SKIPL") for t in texts) == expected


# ---------------------------------------------------------------------------
# DummyDistribution integration
# ---------------------------------------------------------------------------

def test_dummy_rademacher_runs(signal_data):
    X, y, n, p = signal_data
    ctrl = trexselector.TRexControl()
    ctrl.K = 3
    ctrl.dummy_distribution = trexselector.DummyDistribution.rademacher()
    ctrl.verbose = False
    sel = trexselector.TRexSelector(X, y, ctrl)
    res = sel.select()
    assert res is not None


def test_a_dummy_column_without_scale_is_named_with_its_base(warning_texts):
    """Two rows: a Rademacher dummy is constant with probability 1/2 and has no scale after centering. The
    warning names the first such column and says that it counts from 0, which R turns into a count from 1."""
    rng = np.random.default_rng(4)
    X = np.asfortranarray(rng.standard_normal((2, 6)))
    y = rng.standard_normal(2)
    ctrl = trexselector.TRexControl()
    ctrl.dummy_distribution = trexselector.DummyDistribution.rademacher()
    ctrl.seed = 3
    ctrl.verbose = False
    _, texts = warning_texts(lambda: trexselector.TRexSelector(X, y, ctrl).select())
    without_scale = [text for text in texts if "scale near zero" in text]
    assert without_scale
    for text in without_scale:
        assert re.fullmatch(r"TRex data normalizer: [0-9]+ dummy column\(s\) have a scale near zero and are not "
                            r"normalized\. The first is column [0-9]+ \(0-based\)\.( \([0-9]+ times\))?", text), text


def test_dummy_uniform_runs(signal_data):
    X, y, n, p = signal_data
    ctrl = trexselector.TRexControl()
    ctrl.K = 3
    ctrl.dummy_distribution = trexselector.DummyDistribution.uniform(a=1.5)
    ctrl.verbose = False
    sel = trexselector.TRexSelector(X, y, ctrl)
    res = sel.select()
    assert res is not None


# ---------------------------------------------------------------------------
# TSolverType variants (TOMP)
# ---------------------------------------------------------------------------

def test_solver_type_tomp(signal_data):
    X, y, n, p = signal_data
    ctrl = trexselector.TRexControl()
    ctrl.K = 3
    ctrl.solver_type = trexselector.TSolverType.TOMP
    ctrl.verbose = False
    sel = trexselector.TRexSelector(X, y, ctrl)
    res = sel.select()
    assert res is not None


# ---------------------------------------------------------------------------
# DummyDistribution — factory methods and parameter assertions
# ---------------------------------------------------------------------------

class TestDummyDistributionFactories:
    def test_normal(self):
        d = DummyDistribution.normal()
        assert d.get_type() == DummyDistribution.Type.NORMAL

    def test_rademacher(self):
        d = DummyDistribution.rademacher()
        assert d.get_type() == DummyDistribution.Type.RADEMACHER

    def test_mammen_default(self):
        d = DummyDistribution.mammen()
        assert d.get_type() == DummyDistribution.Type.MAMMEN

    def test_mammen_custom(self):
        d = DummyDistribution.mammen(p1=0.7, p2=0.3)
        assert d.get_type() == DummyDistribution.Type.MAMMEN
        assert d.mammen_param_p1 == pytest.approx(0.7)
        assert d.mammen_param_p2 == pytest.approx(0.3)

    def test_uniform(self):
        d = DummyDistribution.uniform(a=2.0)
        assert d.get_type() == DummyDistribution.Type.UNIFORM
        assert d.uniform_a == pytest.approx(2.0)

    def test_student_t(self):
        d = DummyDistribution.student_t(df=10.0)
        assert d.get_type() == DummyDistribution.Type.STUDENT_T
        assert d.student_t_df == pytest.approx(10.0)

    def test_laplace(self):
        d = DummyDistribution.laplace(location=0.0, scale=0.5)
        assert d.get_type() == DummyDistribution.Type.LAPLACE
        assert d.laplace_location == pytest.approx(0.0)
        assert d.laplace_scale == pytest.approx(0.5)

    def test_gumbel(self):
        d = DummyDistribution.gumbel(location=1.0, scale=2.0)
        assert d.get_type() == DummyDistribution.Type.GUMBEL
        assert d.gumbel_location == pytest.approx(1.0)
        assert d.gumbel_scale == pytest.approx(2.0)

    def test_triangle(self):
        d = DummyDistribution.triangle(a=-1.0, b=0.0, c=1.0)
        assert d.get_type() == DummyDistribution.Type.TRIANGLE
        assert d.triangle_a == pytest.approx(-1.0)
        assert d.triangle_b == pytest.approx(0.0)
        assert d.triangle_c == pytest.approx(1.0)

    def test_uniform_sphere(self):
        d = DummyDistribution.uniform_sphere(dim=4)
        assert d.get_type() == DummyDistribution.Type.UNIFORM_SPHERE
        assert d.sphere_dim == 4

    def test_constrained_sparse_rademacher(self):
        d = DummyDistribution.constrained_sparse_rademacher(s=0.5)
        assert d.get_type() == DummyDistribution.Type.CONSTRAINED_SPARSE_RADEMACHER
        assert d.constrained_sparse_rademacher_s == pytest.approx(0.5)
        # the sparsity parameter defaults to 0.1, as in C++ and R
        assert DummyDistribution.constrained_sparse_rademacher().constrained_sparse_rademacher_s == pytest.approx(0.1)

    def test_logistic(self):
        d = DummyDistribution.logistic(location=0.0, scale=0.55)
        assert d.get_type() == DummyDistribution.Type.LOGISTIC
        assert d.logistic_location == pytest.approx(0.0)
        assert d.logistic_scale == pytest.approx(0.55)

    def test_default_constructor_is_normal(self):
        d = DummyDistribution()
        assert d.get_type() == DummyDistribution.Type.NORMAL


class TestDummyDistributionWritableFields:
    def test_student_t_df_writable(self):
        d = DummyDistribution.student_t(df=5.0)
        d.student_t_df = 10.0
        assert d.student_t_df == pytest.approx(10.0)

    def test_laplace_scale_writable(self):
        d = DummyDistribution.laplace()
        d.laplace_scale = 2.0
        assert d.laplace_scale == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# TSolverType — all enum values accessible
# ---------------------------------------------------------------------------

class TestSolverTypeForTRex:
    _all_values = [
        "TLARS", "TLASSO", "TENET", "TSTEPWISE", "TSTAGEWISE",
        "TOMP", "TGP", "TACGP", "TMP", "TNCGMP", "TOOLS", "TAFS",
    ]

    @pytest.mark.parametrize("name", _all_values)
    def test_enum_accessible(self, name):
        val = getattr(TSolverType, name)
        assert val is not None

    def test_enum_inequality(self):
        assert TSolverType.TLARS != TSolverType.TLASSO


# ---------------------------------------------------------------------------
# TSolverParams
# ---------------------------------------------------------------------------

class TestSolverHyperparameters:
    def test_default_constructor(self):
        hp = TSolverParams()
        assert hp is not None

    def test_field_assignment(self):
        hp = TSolverParams()
        hp.lambda2 = 0.01
        hp.rho_afs = 0.5
        hp.ncgmp_variant = 1
        hp.tol = 1e-6
        assert hp.lambda2 == pytest.approx(0.01)
        assert hp.rho_afs == pytest.approx(0.5)
        assert hp.ncgmp_variant == 1
        assert hp.tol == pytest.approx(1e-6)

    def test_exchangeable_tie_fields(self):
        hp = TSolverParams()
        # Defaults: off, floor 0.5.
        assert hp.exch_tie_alpha == pytest.approx(-1.0)  # left to the selector
        assert hp.exch_tie_floor == pytest.approx(0.5)
        hp.exch_tie_alpha = 0.25
        hp.exch_tie_floor = 0.7
        assert hp.exch_tie_alpha == pytest.approx(0.25)
        assert hp.exch_tie_floor == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# The augmented elastic net + construction gates (bindings-parity additions)
# ---------------------------------------------------------------------------

def test_aug_solver_runs(signal_data):
    X, y, n, p = signal_data
    ctrl = trexselector.TRexControl()
    ctrl.K = 3
    ctrl.solver_type = trexselector.TSolverType.TENET_AUG
    ctrl.seed = 42
    ctrl.verbose = False
    sel = trexselector.TRexSelector(X, y, ctrl)
    res = sel.select()
    assert res is not None


def test_tenet_aug_use_lars_bound():
    hp = trexselector.TSolverParams()
    assert hp.tenet_aug_use_lars is False
    hp.tenet_aug_use_lars = True
    assert hp.tenet_aug_use_lars is True


@pytest.mark.parametrize("solver", ["TIENET", "TIENET_AUG"])
def test_ien_family_gated_at_construction(signal_data, solver):
    X, y, n, p = signal_data
    ctrl = trexselector.TRexControl()
    ctrl.K = 3
    ctrl.solver_type = getattr(trexselector.TSolverType, solver)
    with pytest.raises(ValueError, match=f"TRexSelector: solver_type = {solver} needs a group assignment"):
        ctrl.verbose = False
        trexselector.TRexSelector(X, y, ctrl)


def test_tikhonov_solver_gated_at_construction(signal_data):
    X, y, n, p = signal_data
    ctrl = trexselector.TRexControl()
    ctrl.K = 3
    ctrl.solver_type = trexselector.TSolverType.TIKNET
    with pytest.raises(ValueError, match="TRexSelector: solver_type = TIKNET needs a Tikhonov penalty matrix"):
        ctrl.verbose = False
        trexselector.TRexSelector(X, y, ctrl)


# ---------------------------------------------------------------------------
# ScalingMode.NONE (user-managed design) and input rejection
# ---------------------------------------------------------------------------

def _unit_l2_columns(X):
    return X / np.linalg.norm(X, axis=0, keepdims=True)


def _planted_design(seed=5, n=300, p=60):
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = 5.0 * X[:, 1] - 3.0 * X[:, 2] + 2.0 * X[:, 3] + rng.standard_normal(n)
    return X, y


def _control(mode, K=20):
    ctrl = trexselector.TRexControl()
    ctrl.K = K
    ctrl.scaling_mode = mode
    return ctrl


def test_scaling_mode_none_is_exposed():
    assert trexselector.ScalingMode.NONE is not None
    ctrl = trexselector.TRexControl()
    assert ctrl.scaling_mode == trexselector.ScalingMode.L2  # default unchanged
    ctrl.scaling_mode = trexselector.ScalingMode.NONE
    assert ctrl.scaling_mode == trexselector.ScalingMode.NONE


def test_normalize_design_reproduces_the_selector_preprocessing():
    X, y = _planted_design(n=40, p=6)
    X0, y0 = X.copy(order="F"), y.copy()

    d = trexselector.normalize_design(X, y)  # L2 default
    np.testing.assert_array_equal(X, X0)  # inputs untouched
    np.testing.assert_array_equal(y, y0)
    np.testing.assert_allclose(d.X.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(d.X, axis=0), 1.0, rtol=1e-12)
    np.testing.assert_allclose(d.params.X_means, X.mean(axis=0))
    np.testing.assert_allclose(d.params.X_scales, np.linalg.norm(X - X.mean(axis=0), axis=0))
    assert d.params.y_mean == pytest.approx(y.mean())
    np.testing.assert_allclose(d.y, y - y.mean())

    z = trexselector.normalize_design(X, y, trexselector.ScalingMode.ZSCORE)
    np.testing.assert_allclose(np.linalg.norm(z.X, axis=0), np.sqrt(39.0), rtol=1e-12)
    np.testing.assert_allclose(z.params.X_scales, X.std(axis=0, ddof=1))

    # The columns of X have an L2 norm near sqrt(39), outside the band of the unit-L2 dummies
    with pytest.warns(UserWarning, match=r"^TRex data normalizer: under ScalingMode::NONE, 6 of 6 design columns "
                                         r"have an L2 norm outside \[0\.25, 4\]"):
        none = trexselector.normalize_design(X, y, trexselector.ScalingMode.NONE)
    np.testing.assert_array_equal(none.X, X0)
    np.testing.assert_array_equal(none.y, y0)
    assert np.all(none.params.X_means == 0.0)
    assert np.all(none.params.X_scales == 1.0)
    assert none.params.y_mean == 0.0


def test_normalize_design_returns_the_copies_and_their_parameters():
    X, y = _planted_design(n=40, p=6)
    d = trexselector.normalize_design(X, y, trexselector.ScalingMode.ZSCORE)
    assert isinstance(d, trexselector.NormalizedDesign)
    assert isinstance(d.params, trexselector.NormalizationParams)
    assert d.params.scaling_mode == trexselector.ScalingMode.ZSCORE
    # X and y are writable views of the object, ready for a selector
    assert d.X.flags.writeable and d.X.flags.f_contiguous and d.y.flags.writeable
    assert d.X is not X and not np.shares_memory(d.X, X)
    with pytest.raises(ValueError, match=r"^normalize_design: y must have one entry per row of X\. Got: 39 "
                                         r"entries and 40 rows\.$"):
        trexselector.normalize_design(X, y[:39])


def test_none_with_precentered_on_prenormalized_design_equals_l2_on_raw_design():
    X, y = _planted_design()

    selector_control = _control(trexselector.ScalingMode.L2)
    selector_control.tFDR = 0.2
    selector_control.seed = 11
    selector_control.verbose = False
    sel_l2 = trexselector.TRexSelector(X.copy(order="F"), y.copy(), selector_control)
    r_l2 = sel_l2.select()

    d = trexselector.normalize_design(X, y)
    none_control = _control(trexselector.ScalingMode.NONE)
    none_control.precentered = True
    none_control.tFDR = 0.2
    none_control.seed = 11
    none_control.verbose = False
    sel_none = trexselector.TRexSelector(d.X, d.y, none_control)
    r_none = sel_none.select()

    assert r_l2.T_stop == r_none.T_stop
    np.testing.assert_array_equal(r_l2.selected_var, r_none.selected_var)
    np.testing.assert_array_equal(r_l2.Phi_prime, r_none.Phi_prime)  # bitwise
    selected = np.flatnonzero(r_l2.selected_var)
    assert selected.size > 0
    assert set(selected).issubset({1, 2, 3})


def test_none_leaves_x_untouched_and_reports_identity_parameters():
    X, y = _planted_design(n=80, p=20)
    X = np.asfortranarray(_unit_l2_columns(X))
    X0, y0 = X.copy(order="F"), y.copy()

    selector_control = _control(trexselector.ScalingMode.NONE, K=5)
    selector_control.tFDR = 0.2
    selector_control.seed = 3
    selector_control.verbose = False
    sel = trexselector.TRexSelector(X, y, selector_control)
    np.testing.assert_array_equal(sel.X, X0)  # the wrapper's buffer is the C++ buffer
    sel.select()
    np.testing.assert_array_equal(sel.X, X0)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
    assert np.all(sel.X_means == 0.0)
    assert np.all(sel.X_scales == 1.0)
    assert sel.y_mean == 0.0


@pytest.mark.parametrize("mode", ["L2", "ZSCORE", "NONE"])
def test_non_finite_input_is_rejected_in_every_mode(mode):
    X, y = _planted_design(n=40, p=8)
    X = _unit_l2_columns(X)
    scaling_mode = getattr(trexselector.ScalingMode, mode)

    Xn = X.copy(order="F")
    Xn[2, 3] = np.nan
    with pytest.raises(ValueError, match=r"X\(2, 3\)"):
        selector_control = _control(scaling_mode, K=3)
        selector_control.verbose = False
        trexselector.TRexSelector(Xn, y, selector_control)
    with pytest.raises(ValueError, match=r"X\(2, 3\)"):
        trexselector.normalize_design(Xn, y, scaling_mode)

    yi = y.copy()
    yi[1] = np.inf
    # The selector's parameter validation catches y first (its own message);
    # the normalizer names the entry when called directly.
    with pytest.raises(ValueError, match="NaN or Inf"):
        selector_control = _control(scaling_mode, K=3)
        selector_control.verbose = False
        trexselector.TRexSelector(X, yi, selector_control)
    with pytest.raises(ValueError, match=r"y\(1\)"):
        trexselector.normalize_design(X, yi, scaling_mode)


def test_constant_column_is_rejected_under_l2_and_a_constant_atom_passes_under_none():
    X, y = _planted_design(n=40, p=8)
    X[:, 4] = 3.5
    with pytest.raises(ValueError, match="column 4.*constant"):
        selector_control = _control(trexselector.ScalingMode.L2, K=3)
        selector_control.verbose = False
        trexselector.TRexSelector(X, y, selector_control)
    with pytest.raises(ValueError, match="column 4"):
        trexselector.normalize_design(X, y, trexselector.ScalingMode.ZSCORE)

    # Intercept-free dictionary: a unit-L2 constant (DC) atom is legitimate
    # under NONE, and an all-zero column is not.
    Xd = _unit_l2_columns(_planted_design(n=40, p=8)[0])
    Xd[:, 4] = 1.0 / np.sqrt(40.0)
    selector_control = _control(trexselector.ScalingMode.NONE, K=3)
    selector_control.verbose = False
    sel = trexselector.TRexSelector(Xd, y, selector_control)
    assert sel.select() is not None
    Xz = Xd.copy(order="F")
    Xz[:, 4] = 0.0
    with pytest.raises(ValueError, match="column 4"):
        selector_control = _control(trexselector.ScalingMode.NONE, K=3)
        selector_control.verbose = False
        trexselector.TRexSelector(Xz, y, selector_control)


# ---------------------------------------------------------------------------
# restore(): give X back before select()
# ---------------------------------------------------------------------------

def test_restore_before_select_gives_x_back(fast_control):
    rng = np.random.default_rng(77)
    n, p = 50, 30
    X = np.asfortranarray(rng.standard_normal((n, p)))   # shared, not copied
    y = X[:, 0] * 2.0 + rng.standard_normal(n)
    X0 = X.copy(order="F")
    fast_control.verbose = False
    sel = trexselector.TRexSelector(X, y, fast_control)
    assert not np.allclose(X, X0)                        # normalized in place at construction
    sel.restore()
    assert np.allclose(X, X0, atol=1e-12)
    sel.restore()                                        # idempotent
    assert np.allclose(X, X0, atol=1e-12)
    with pytest.raises(RuntimeError, match="restore"):
        sel.select()
    fast_control.verbose = False
    sel2 = trexselector.TRexSelector(X, y, fast_control)
    sel2.select()                                        # a fresh selector runs and restores X itself
    assert np.allclose(X, X0, atol=1e-12)
    sel2.restore()                                       # no-op after select()
    assert np.allclose(X, X0, atol=1e-12)


def test_a_selector_runs_once(fast_control):
    """A second select() raises instead of running on a design that is no longer standardized."""
    rng = np.random.default_rng(79)
    n, p = 50, 30
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = X[:, 0] * 2.0 + rng.standard_normal(n)
    X0 = X.copy(order="F")
    fast_control.tFDR = 0.2
    fast_control.seed = 3
    fast_control.verbose = False
    sel = trexselector.TRexSelector(X, y, fast_control)
    first = np.array(sel.select().selected_var)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="has run already"):
            sel.select()
    assert np.allclose(X, X0, atol=1e-12)
    # A new selector on the same array repeats the run.
    fast_control.tFDR = 0.2
    fast_control.seed = 3
    fast_control.verbose = False
    again = trexselector.TRexSelector(X, y, fast_control)
    assert np.array_equal(np.array(again.select().selected_var), first)


def test_the_derived_selectors_run_once(fast):
    rng = np.random.default_rng(80)
    n, p = 60, 20
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = X[:, 1] * 2.0 + rng.standard_normal(n)
    X0 = X.copy(order="F")

    def gvs():
        ctrl = fast(trexselector.TRexGVSControl())
        ctrl.lambda2 = 1.0
        ctrl.tFDR = 0.2
        ctrl.seed = 3
        ctrl.verbose = False
        return trexselector.TRexGVSSelector(X, y, ctrl)

    def tikhonov():
        ctrl = fast(trexselector.TRexTikhonovControl())
        ctrl.tikhonov_K = np.eye(p)
        ctrl.lambda2 = 1.0
        ctrl.tFDR = 0.2
        ctrl.seed = 3
        ctrl.verbose = False
        return trexselector.TRexTikhonovSelector(X, y, ctrl)

    makers = {
        "screening": lambda: trexselector.TRexScreeningSelector(
            X, y, trexselector.TRexScreeningControl(seed=3, verbose=False)),
        "da": lambda: trexselector.TRexDASelector(
            X, y, fast(trexselector.TRexDAControl(tFDR=0.2, seed=3, verbose=False))),
        "gvs": gvs,
        "tikhonov": tikhonov,
    }
    for name, make in makers.items():
        sel = make()
        sel.select()
        with pytest.raises(RuntimeError, match="has run already"):
            sel.select()
        assert np.allclose(X, X0, atol=1e-12), name


def test_a_target_that_is_not_a_number_is_refused(fast_control):
    rng = np.random.default_rng(81)
    X = np.asfortranarray(rng.standard_normal((40, 10)))
    y = X[:, 0] + rng.standard_normal(40)
    with pytest.raises(ValueError, match=r"tFDR must be in \[0, 1\]"):
        fast_control.tFDR = float("nan")
        fast_control.verbose = False
        trexselector.TRexSelector(X, y, fast_control)


def test_num_dummies_is_exposed(fast_control):
    rng = np.random.default_rng(78)
    n, p = 40, 20
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = X[:, 0] * 2.0 + rng.standard_normal(n)
    fast_control.verbose = False
    sel = trexselector.TRexSelector(X, y, fast_control)
    sel.select()
    assert sel.num_dummies >= p


def test_an_error_inside_the_experiments_raises_and_gives_the_design_back():
    """The trigger is an option that the solver checks and the selector does not: TAFS refuses a
    shrinkage step of 0 when it is constructed inside the random experiments.

    select() ends with the error of the solver, the design is given back at once and the selector is
    retired.
    """
    rng = np.random.default_rng(2718)
    n, p = 60, 20
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = X[:, :3].sum(axis=1) + rng.standard_normal(n)
    X0 = X.copy(order="F")

    ctrl = trexselector.TRexControl()
    ctrl.K = 5
    ctrl.solver_type = trexselector.TSolverType.TAFS
    ctrl.solver_params.rho_afs = 0.0
    ctrl.seed = 4
    ctrl.verbose = False
    sel = trexselector.TRexSelector(X, y, ctrl)
    assert not np.allclose(X, X0)                     # standardized in place
    with pytest.raises(ValueError, match=r"TAFS: rho_afs must be in \(0, 1\]. Got: 0$"):
        sel.select()
    np.testing.assert_allclose(X, X0, atol=1e-10)     # given back
    with pytest.raises(RuntimeError, match="can no longer run"):
        sel.select()                                  # retired


# ---------------------------------------------------------------------------
# The result: T_star, get_result() and the state of the run
# ---------------------------------------------------------------------------

def _run_data(seed=42, n=100, p=60):
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.standard_normal((n, p)))
    beta = np.zeros(p)
    beta[:5] = [5.0, -4.0, 4.0, -3.0, 3.0]
    return X, X @ beta + rng.standard_normal(n)


def _same_result(a, b):
    assert np.array_equal(a.selected_var, b.selected_var)
    assert a.v_thresh == b.v_thresh
    assert (a.T_stop, a.T_star, a.num_dummies, a.dummy_multiplier_L) == \
        (b.T_stop, b.T_star, b.num_dummies, b.dummy_multiplier_L)
    for name in ("R_mat", "FDP_hat_mat", "Phi_mat", "Phi_prime", "voting_grid"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


def _selection_is_read_at_T_star(result):
    """The winning cell lies among the stopping times 1 to T_stop - 1, and it gives the selection."""
    assert 1 <= result.T_star <= max(result.T_stop - 1, 1)
    row = np.asarray(result.Phi_mat)[result.T_star - 1]
    assert np.array_equal(np.asarray(result.selected_var) == 1, row > result.v_thresh)


def test_get_result_is_the_result_of_select_and_T_star_names_its_row():
    X, y = _run_data()
    ctrl = trexselector.TRexControl()
    ctrl.K = 10
    ctrl.tFDR = 0.2
    ctrl.seed = 42
    ctrl.verbose = False
    sel = trexselector.TRexSelector(X, y, ctrl)

    before = sel.get_result()
    assert before.T_stop == 0 and before.T_star == 0 and sel.T_star == 0
    assert np.asarray(before.Phi_mat).size == 0 and np.asarray(before.selected_var).size == 0

    returned = sel.select()
    _same_result(sel.get_result(), returned)
    assert sel.T_star == returned.T_star
    assert returned.T_stop > 1, "the run has to pass the first stopping time"
    assert np.asarray(returned.selected_var).sum() > 0
    _selection_is_read_at_T_star(returned)


def test_the_state_properties_report_the_control_of_the_run():
    X, y = _run_data()
    ctrl = trexselector.TRexControl()
    ctrl.K = 4
    ctrl.max_dummy_multiplier = 3
    ctrl.use_max_T_stop = False
    ctrl.tloop_stagnation_stop = True
    ctrl.verbose = False
    sel = trexselector.TRexSelector(X, y, ctrl)
    assert sel.K == 4
    assert sel.max_dummy_multiplier == 3
    assert sel.use_max_T_stop is False
    assert sel.tloop_stagnation_stop is True
    # A control that leaves the stagnation stop open is resolved at construction
    open_ctrl = trexselector.TRexControl()
    assert open_ctrl.tloop_stagnation_stop is None
    open_ctrl.verbose = False
    resolved = trexselector.TRexSelector(X.copy(order="F"), y.copy(), open_ctrl)
    assert resolved.tloop_stagnation_stop in (True, False)
    assert resolved.max_dummy_multiplier == open_ctrl.max_dummy_multiplier
    assert resolved.use_max_T_stop == open_ctrl.use_max_T_stop


def test_the_derived_selectors_return_their_own_result_from_get_result(fast):
    X, y = _run_data(seed=80, n=60, p=20)

    da = trexselector.TRexDASelector(X.copy(order="F"), y.copy(),
                                     fast(trexselector.TRexDAControl(tFDR=0.2, seed=3, verbose=False)))
    da_result = da.select()
    assert isinstance(da_result, trexselector.TRexDAResult)
    assert isinstance(da.get_result(), trexselector.TRexDAResult)
    assert da.get_result().T_star == da_result.T_star == da.T_star

    gvs_ctrl = fast(trexselector.TRexGVSControl())
    gvs_ctrl.lambda2 = 1.0
    gvs_ctrl.tFDR = 0.2
    gvs_ctrl.seed = 3
    gvs_ctrl.verbose = False
    gvs = trexselector.TRexGVSSelector(X.copy(order="F"), y.copy(), gvs_ctrl)
    gvs_result = gvs.select()
    assert isinstance(gvs.get_result(), trexselector.TRexGVSResult)
    assert gvs.get_result().T_star == gvs_result.T_star == gvs.T_star
    assert gvs.get_result().lambda2_used == gvs_result.lambda2_used == 1.0

    screening = trexselector.TRexScreeningSelector(X.copy(order="F"), y.copy(),
                                                   trexselector.TRexScreeningControl(seed=3, verbose=False))
    screening_result = screening.select()
    assert isinstance(screening.get_result(), trexselector.TRexScreeningResult)
    assert screening.get_result().T_star == screening_result.T_star == screening.T_star == 1
    assert screening.max_dummy_multiplier == 1          # pinned by the screening


def test_voting_grid_ends_at_the_last_point_below_one(signal_data):
    """0.5 in steps of 1/K up to the last point below 1, as in the T-Rex paper; v_thresh is
    a point of the grid, or exactly 1 for the empty selection."""
    X, y, n, p = signal_data
    for K in (20, 5):
        control = trexselector.TRexControl()
        control.K = K
        control.tFDR = 0.2
        control.seed = 4
        control.verbose = False
        sel = trexselector.TRexSelector(X.copy(order="F"), y.copy(), control)
        sel.select()
        grid = np.asarray(sel.voting_grid).ravel()
        expected = np.array([(K + 2 * i) / (2 * K) for i in range((K + 1) // 2)])
        assert np.array_equal(grid, expected)
        assert sel.FDP_hat_mat.shape[1] == grid.size
        assert sel.v_thresh in grid or (sel.v_thresh == 1.0 and sel.T_star == 0)


# ---------------------------------------------------------------------------
# The jackknife of the FDP estimate: mean_FDP_hat and sd_FDP_hat
# ---------------------------------------------------------------------------

def _jackknife_selector(name, X, y, K=10, tFDR=0.2, seed=42):
    """A selector of the family on its own copy of the data, with K random experiments and no output."""
    fields = {"K": K, "seed": seed, "verbose": False}
    if name != "TRexScreeningSelector":
        fields["tFDR"] = tFDR
    if name == "TRexGVSSelector":
        fields["lambda2"] = 1.0
    if name == "TRexTikhonovSelector":
        fields.update(tikhonov_K=np.eye(X.shape[1]), lambda2=1.0)
    control = getattr(trexselector, name.removesuffix("Selector") + "Control")(**fields)
    return getattr(trexselector, name)(X.copy(order="F"), y.copy(), control)


def _both_nan(holder):
    """Whether the two numbers of a selector or of a result are floats that are NaN."""
    values = (holder.mean_FDP_hat, holder.sd_FDP_hat)
    return all(isinstance(value, float) and math.isnan(value) for value in values)


@pytest.mark.parametrize("name", ["TRexSelector", "TRexDASelector", "TRexGVSSelector", "TRexTikhonovSelector",
                                  "TRexScreeningSelector"])
def test_the_mean_and_the_standard_error_of_the_FDP_estimate_are_nan_before_select(name):
    X, y = _run_data()
    sel = _jackknife_selector(name, X, y)
    assert _both_nan(sel)
    assert _both_nan(sel.get_result())
    # A selector that gave X back without a run has computed nothing either
    sel.restore()
    assert _both_nan(sel)
    assert _both_nan(sel.get_result())


@pytest.mark.parametrize("name", ["TRexSelector", "TRexGVSSelector", "TRexTikhonovSelector"])
def test_select_gives_the_mean_and_the_standard_error_of_the_FDP_estimate(name):
    """Every run gives finite numbers, the mean in [0, 1] and a standard error that is not negative. Three
    seeds draw three sets of dummies, and the runs of the test hold a run that selects, so that the two
    numbers come from the jackknife there and not from an empty selection."""
    X, y = _run_data()
    selecting_runs = 0
    for seed in (42, 43, 44):
        sel = _jackknife_selector(name, X, y, seed=seed)
        returned = sel.select()
        if returned.selected_indices:
            assert returned.T_star > 0, seed
            selecting_runs += 1
        else:
            assert (sel.mean_FDP_hat, sel.sd_FDP_hat) == (0.0, 0.0), seed

        assert isinstance(sel.mean_FDP_hat, float) and isinstance(sel.sd_FDP_hat, float)
        assert math.isfinite(sel.mean_FDP_hat) and math.isfinite(sel.sd_FDP_hat), seed
        assert 0.0 <= sel.mean_FDP_hat <= 1.0, seed
        assert sel.sd_FDP_hat >= 0.0, seed
        # The result of select(), get_result() and the properties carry the same two numbers
        for result in (returned, sel.get_result()):
            assert result.mean_FDP_hat == sel.mean_FDP_hat, seed
            assert result.sd_FDP_hat == sel.sd_FDP_hat, seed

        # A seeded run repeats the two numbers bit for bit
        again = _jackknife_selector(name, X, y, seed=seed)
        again.select()
        assert (again.mean_FDP_hat, again.sd_FDP_hat) == (sel.mean_FDP_hat, sel.sd_FDP_hat), seed
    assert selecting_runs > 0


def test_the_mean_and_the_standard_error_do_not_depend_on_the_threads_of_the_experiments():
    """The jackknife leaves the experiments out in their order, so a run with two or four threads of the
    K-loop gives the two numbers of the serial run bit for bit, beside the same result."""
    X, y = _run_data()

    def run(threads):
        ctrl = trexselector.TRexControl(K=10, tFDR=0.2, seed=42, verbose=False)
        if threads > 1:
            ctrl.parallel_rnd_experiments = True
            ctrl.max_outer_threads = threads
        return trexselector.TRexSelector(X.copy(order="F"), y.copy(), ctrl).select()

    serial = run(1)
    assert math.isfinite(serial.mean_FDP_hat) and math.isfinite(serial.sd_FDP_hat)
    for threads in (2, 4):
        threaded = run(threads)
        _same_result(serial, threaded)
        assert (threaded.mean_FDP_hat, threaded.sd_FDP_hat) == (serial.mean_FDP_hat, serial.sd_FDP_hat), threads


def test_an_empty_selection_reports_zero_for_the_mean_and_the_standard_error():
    """A response of pure noise at a low target: every run with an empty selection reports 0 and 0, and
    the runs of the test hold such a run."""
    empty_runs = 0
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        X = np.asfortranarray(rng.standard_normal((100, 80)))
        y = rng.standard_normal(100)
        sel = trexselector.TRexSelector(X, y, trexselector.TRexControl(K=20, tFDR=0.01, seed=seed, verbose=False))
        result = sel.select()
        assert math.isfinite(result.mean_FDP_hat) and math.isfinite(result.sd_FDP_hat)
        if not result.selected_indices:
            empty_runs += 1
            assert (result.mean_FDP_hat, result.sd_FDP_hat) == (0.0, 0.0)
            assert (sel.mean_FDP_hat, sel.sd_FDP_hat) == (0.0, 0.0)
    assert empty_runs > 0


def test_the_screening_reports_nan_for_the_mean_and_the_standard_error_after_a_run():
    """The estimate of T-Rex+Screening is 1 / R at one stopping time, so the two numbers are not computed."""
    X, y = _run_data()
    sel = _jackknife_selector("TRexScreeningSelector", X, y)
    returned = sel.select()
    assert returned.T_stop == 1 and sel.can_select() is False       # the run took place
    assert _both_nan(returned)
    assert _both_nan(sel.get_result())
    assert _both_nan(sel)


def _ar1_design(seed, n=150, p=60, rho=0.7):
    """A design whose neighboring columns are correlated, AR(1), with three active variables far apart."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, p), order="F")
    X[:, 0] = rng.standard_normal(n)
    for j in range(1, p):
        X[:, j] = rho * X[:, j - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    beta = np.zeros(p)
    beta[[9, 29, 49]] = 2.0
    return X, X @ beta + rng.standard_normal(n)


@pytest.mark.parametrize("method", ["BT", "AR1"])
def test_the_dependency_aware_selector_gives_the_two_numbers_at_its_selected_cell(method, warning_texts):
    """T-Rex+DA with its default method BT and with AR1 at a supplied coefficient above rho_thresh_da: every
    run gives finite numbers, the same in the result, in get_result(), in the properties and behind a
    pickle. A run with an empty selection reports 0 and 0, and the runs of the test hold a run that selects."""
    def selector(X, y, seed):
        fields = {"K": 10, "tFDR": 0.2, "seed": seed, "verbose": False}
        if method == "AR1":
            fields.update(da_method=trexselector.DAMethod.AR1, corr_coef=0.7)
            assert fields["corr_coef"] > trexselector.TRexDAControl().rho_thresh_da
        return trexselector.TRexDASelector(X.copy(order="F"), y.copy(), trexselector.TRexDAControl(**fields))

    designs = [(seed, *_ar1_design(seed)) for seed in range(1, 7)] + [(42, *_run_data())]
    selecting_runs = 0
    for seed, X, y in designs:
        sel = selector(X, y, seed)
        returned, texts = warning_texts(sel.select)
        assert texts == [], (seed, texts)
        assert sel.da_method_used == getattr(trexselector.DAMethod, method)

        numbers = (sel.mean_FDP_hat, sel.sd_FDP_hat)
        assert all(isinstance(number, float) and math.isfinite(number) for number in numbers), (seed, numbers)
        assert 0.0 <= sel.mean_FDP_hat <= 1.0 and sel.sd_FDP_hat >= 0.0, (seed, numbers)
        for result in (returned, sel.get_result(), pickle.loads(pickle.dumps(returned)), copy.deepcopy(returned)):
            assert isinstance(result, trexselector.TRexDAResult)
            assert (result.mean_FDP_hat, result.sd_FDP_hat) == numbers, seed
        if returned.selected_indices:
            selecting_runs += 1
        else:
            assert numbers == (0.0, 0.0), seed

        # A seeded run repeats the two numbers bit for bit
        again = selector(X, y, seed)
        again.select()
        assert (again.mean_FDP_hat, again.sd_FDP_hat) == numbers, seed
    assert selecting_runs > 0


def test_the_mean_and_the_standard_error_of_the_FDP_estimate_are_read_only():
    X, y = _run_data()
    sel = _jackknife_selector("TRexSelector", X, y)
    result = sel.select()
    for holder in (sel, result):
        kept = (holder.mean_FDP_hat, holder.sd_FDP_hat)
        assert all(math.isfinite(value) for value in kept)
        for field in ("mean_FDP_hat", "sd_FDP_hat"):
            with pytest.raises(AttributeError):
                setattr(holder, field, 0.5)
        assert (holder.mean_FDP_hat, holder.sd_FDP_hat) == kept


@pytest.mark.parametrize("name", ["TRexControl", "TRexDAControl", "TRexGVSControl", "TRexScreeningControl",
                                  "TRexBiobankScreeningControl", "TRexTikhonovControl", "TRexSPCAControl"])
def test_every_control_carries_precentered(name):
    ctrl = getattr(trexselector, name)()
    assert ctrl.precentered is False
    ctrl.precentered = True
    assert ctrl.precentered is True


def test_precentered_reaches_every_selector(capfd, warning_texts):
    """Under NONE on data that are not centered every selector warns once with precentered=True, as a
    UserWarning and not on stderr, and stays silent without it. TRexSPCASelector centers X itself, so its
    runs never warn."""
    X, y = _planted_design(n=60, p=12)
    NONE = trexselector.ScalingMode.NONE

    def control(cls, precentered, **fields):
        ctrl = getattr(trexselector, cls)()
        ctrl.K = 5
        ctrl.scaling_mode = NONE
        ctrl.precentered = precentered
        for key, value in fields.items():
            setattr(ctrl, key, value)
        return ctrl

    def make(name, pc):
        Xc = X.copy(order="F")
        yc = y.copy()
        if name == "base":
            selector_control = control("TRexControl", pc)
            selector_control.tFDR = 0.2
            selector_control.seed = 11
            selector_control.verbose = False
            return trexselector.TRexSelector(Xc, yc, selector_control)
        if name == "da":
            selector_control = control("TRexDAControl", pc)
            selector_control.tFDR = 0.2
            selector_control.seed = 11
            selector_control.verbose = False
            return trexselector.TRexDASelector(Xc, yc, selector_control)
        if name == "gvs":
            selector_control = control("TRexGVSControl", pc, lambda2=0.5)
            selector_control.tFDR = 0.2
            selector_control.seed = 11
            selector_control.verbose = False
            return trexselector.TRexGVSSelector(Xc, yc, selector_control)
        if name == "tikhonov":
            selector_control = control("TRexTikhonovControl", pc, tikhonov_K=np.eye(12), lambda2=0.5)
            selector_control.tFDR = 0.2
            selector_control.seed = 11
            selector_control.verbose = False
            return trexselector.TRexTikhonovSelector(Xc, yc, selector_control)
        if name == "screening":
            selector_control = control("TRexScreeningControl", pc)
            selector_control.seed = 11
            selector_control.verbose = False
            return trexselector.TRexScreeningSelector(Xc, yc, selector_control)
        selector_control = control("TRexBiobankScreeningControl", pc)
        selector_control.tFDR = 0.2
        selector_control.seed = 11
        return trexselector.TRexBiobankScreeningSelector(Xc, yc, selector_control)

    def texts_of(name, pc):
        _, texts = warning_texts(lambda: make(name, pc).select())
        return [t for t in texts if "with precentered" in t]

    for name in ["base", "da", "gvs", "tikhonov", "screening", "biobank"]:
        capfd.readouterr()
        texts = texts_of(name, True)
        assert len(texts) == 1 and "ScalingMode::NONE with precentered" in texts[0], (name, texts)
        assert "with precentered" not in capfd.readouterr().err, name
        assert texts_of(name, False) == [], name

    spca_control = control("TRexSPCAControl", True, lambda2=0.5, M=1, tFDR=0.2, seed=11)
    _, texts = warning_texts(lambda: trexselector.TRexSPCASelector(X.copy(order="F"), spca_control).select())
    assert not any("with precentered" in t for t in texts)


def test_the_arrays_of_normalize_design_cannot_be_set_and_an_empty_design_is_refused():
    """X and y of the result are writable views that cannot be replaced: a set of another shape would free the
    buffer of a view taken before. A design without rows is refused before the mean of an empty y is taken."""
    X, y = _planted_design(n=40, p=6)
    d = trexselector.normalize_design(X, y)
    view = d.X
    view[0, 0] = view[0, 0]   # the views stay writable
    with pytest.raises(AttributeError):
        d.X = np.zeros((2, 2), order="F")
    with pytest.raises(AttributeError):
        d.y = np.zeros(2)
    assert np.shares_memory(view, d.X)
    with pytest.raises(ValueError, match="X must have at least one row and one column. Got: 0 x 5"):
        trexselector.normalize_design(np.zeros((0, 5), order="F"), np.zeros(0))
