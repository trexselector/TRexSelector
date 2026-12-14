"""
Tests for TRexGVSSelector.
"""
import gc
import warnings

import numpy as np
import pytest
import trexselector

TENET = trexselector.TSolverType.TENET
TIENET = trexselector.TSolverType.TIENET


def _fast(control=None, solver=TENET, K=3):
    """The base settings of the tests on a GVS control: few random experiments and the solver of the track."""
    control = trexselector.TRexGVSControl() if control is None else control
    control.solver_type = solver
    control.K = K
    return control

# ---------------------------------------------------------------------------
# Instantiation
# ---------------------------------------------------------------------------

def test_instantiation(signal_data):
    X, y, n, p = signal_data
    selector_control = _fast()
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    assert sel is not None


def test_dimension_mismatch_raises(signal_data):
    X, y, n, p = signal_data
    y_bad = np.random.randn(n + 10)
    with pytest.raises(Exception):
        selector_control = _fast()
        selector_control.verbose = False
        trexselector.TRexGVSSelector(X, y_bad, selector_control)


# ---------------------------------------------------------------------------
# Execution and result fields
# ---------------------------------------------------------------------------

def test_execution_and_result(signal_data):
    X, y, n, p = signal_data
    selector_control = _fast()
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    res = sel.select()

    assert res is not None
    assert isinstance(sel.selected_var, np.ndarray)
    assert isinstance(sel.selected_indices, list)

    if sel.selected_indices:
        assert all(0 <= i < p for i in sel.selected_indices)


# ---------------------------------------------------------------------------
# GVS control parameter fields
# ---------------------------------------------------------------------------

def test_gvs_control_new_fields():
    gvs_ctrl = trexselector.TRexGVSControl()

    # corr_max
    gvs_ctrl.corr_max = 0.7
    assert gvs_ctrl.corr_max == pytest.approx(0.7)

    # hc_linkage — just check assignment doesn't raise
    from trexselector._core.ml_methods.clustering import LinkageMethod
    gvs_ctrl.hc_linkage = LinkageMethod.COMPLETE
    assert gvs_ctrl.hc_linkage == LinkageMethod.COMPLETE
    # lambda2
    gvs_ctrl.lambda2 = 0.01
    assert gvs_ctrl.lambda2 == pytest.approx(0.01)


def test_gvs_control_solver_and_cv_fields():
    gvs_ctrl = trexselector.TRexGVSControl()

    # solver_type
    assert gvs_ctrl.solver_type == trexselector.TSolverType.TENET
    gvs_ctrl.solver_type = trexselector.TSolverType.TENET_AUG
    assert gvs_ctrl.solver_type == trexselector.TSolverType.TENET_AUG

    # lambda2_method
    gvs_ctrl.lambda2_method = trexselector.GVSLambda2Method.CV_MIN_CCD
    assert gvs_ctrl.lambda2_method == trexselector.GVSLambda2Method.CV_MIN_CCD

    # CV knobs
    gvs_ctrl.cv_n_folds = 5
    gvs_ctrl.cv_n_lambda = 250
    gvs_ctrl.cv_seed = 7
    assert gvs_ctrl.cv_n_folds == 5
    assert gvs_ctrl.cv_n_lambda == 250
    assert gvs_ctrl.cv_seed == 7

    # tenet_aug_use_lars
    gvs_ctrl.tenet_aug_use_lars = True
    assert gvs_ctrl.tenet_aug_use_lars is True


def test_gvs_en_tenet_aug_runs(signal_data):
    X, y, n, p = signal_data
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.gvs_type = trexselector.GVSType.EN
    selector_control = _fast(gvs_ctrl, trexselector.TSolverType.TENET_AUG)
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    res = sel.select()
    assert res is not None
    assert res.gvs_type == trexselector.GVSType.EN


def test_gvs_prior_groups(signal_data):
    X, y, n, p = signal_data

    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.prior_groups = [i % 4 for i in range(p)]  # 5 groups of 4

    selector_control = _fast(gvs_ctrl)
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    res = sel.select()
    assert res is not None


def test_gvs_result_fields(signal_data):
    X, y, n, p = signal_data
    selector_control = _fast()
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    gvs_res = sel.select()
    assert gvs_res is not None
    assert isinstance(gvs_res.gvs_type, trexselector.GVSType)


# ---------------------------------------------------------------------------
# Properties inherited from TRexSelector base
# ---------------------------------------------------------------------------

def test_base_properties(signal_data):
    X, y, n, p = signal_data
    selector_control = _fast()
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    sel.select()

    assert isinstance(sel.tFDR, float)
    assert isinstance(sel.T_stop, int)
    assert isinstance(sel.dummy_multiplier_L, int)
    assert isinstance(sel.FDP_hat_mat, np.ndarray)


# ---------------------------------------------------------------------------
# GVSType variants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gvs_type, solver", [
    (trexselector.GVSType.EN, TENET),
    (trexselector.GVSType.IEN, TIENET),
])
def test_gvs_type_variants(signal_data, gvs_type, solver):
    X, y, n, p = signal_data
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.gvs_type = gvs_type
    selector_control = _fast(gvs_ctrl, solver)
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    res = sel.select()
    assert res is not None
    assert res.gvs_type == gvs_type


def test_gvs_lambda2_used(signal_data):
    X, y, n, p = signal_data
    selector_control = _fast()
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    res = sel.select()
    assert isinstance(res.lambda2_used, float)
    assert res.lambda2_used > 0.0


# ---------------------------------------------------------------------------
# The solver of the control
# ---------------------------------------------------------------------------

def _gvs(gvs_type):
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.gvs_type = gvs_type
    gvs_ctrl.lambda2 = 1.0
    return gvs_ctrl


@pytest.mark.parametrize("solver", ["TLARS", "TOMP", "TLASSO", "TIENET", "TIKNET"])
def test_gvs_en_refuses_a_solver_outside_the_elastic_net(signal_data, solver):
    """EN: C++ refuses every solver outside the elastic net, TLARS among them. The binding changes nothing."""
    X, y, n, p = signal_data
    X0 = X.copy(order="F")
    ctrl = _fast(_gvs(trexselector.GVSType.EN), getattr(trexselector.TSolverType, solver))
    with pytest.raises(ValueError, match="^TRexGVSSelector: solver_type must be TENET .* for gvs_type = EN"):
        ctrl.verbose = False
        trexselector.TRexGVSSelector(X, y, ctrl)
    with pytest.raises(ValueError, match="^TRexGVSSelector: solver_type must be TENET .* for gvs_type = EN"):
        ctrl.seed = 1
        ctrl.verbose = False
        trexselector.gvs_lambda2_power_rule(X, y, ctrl, trexselector.Lambda2PowerRuleControl(grid=[0.0, 1.0]))
    assert ctrl.solver_type == getattr(trexselector.TSolverType, solver)   # the control is not changed
    np.testing.assert_allclose(X, X0, atol=1e-12)                                # a refused control leaves X alone


def test_gvs_solver_type_names_the_solver_of_the_en_track(signal_data):
    """EN: solver_type names TENET or TENET_AUG, and both run without a warning."""
    X, y, n, p = signal_data
    en = trexselector.GVSType.EN
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for solver in (trexselector.TSolverType.TENET, trexselector.TSolverType.TENET_AUG):
            selector_control = _fast(_gvs(en), solver)
            selector_control.verbose = False
            trexselector.TRexGVSSelector(X.copy(order="F"), y, selector_control)


@pytest.mark.parametrize("solver", ["TLARS", "TOMP", "TENET_AUG", "TIKNET"])
def test_gvs_ien_refuses_a_solver_outside_its_family(signal_data, solver):
    """IEN: solver_type has to name TIENET or TIENET_AUG, or be the default TENET, as in C++."""
    X, y, n, p = signal_data
    ctrl = _fast(_gvs(trexselector.GVSType.IEN), getattr(trexselector.TSolverType, solver))
    with pytest.raises(ValueError, match="^TRexGVSSelector: solver_type must be TIENET .* for gvs_type = IEN"):
        ctrl.verbose = False
        trexselector.TRexGVSSelector(X, y, ctrl)
    with pytest.raises(ValueError, match="^TRexGVSSelector: solver_type must be TIENET .* for gvs_type = IEN"):
        ctrl.seed = 1
        ctrl.verbose = False
        trexselector.gvs_lambda2_power_rule(X, y, ctrl, trexselector.Lambda2PowerRuleControl(grid=[0.0, 1.0]))
    assert ctrl.solver_type == getattr(trexselector.TSolverType, solver)


def test_gvs_ien_runs_tienet_for_the_default(signal_data):
    """IEN: the default TENET of a fresh control stands for TIENET and selects as TIENET does, and a named
    solver runs."""
    X, y, n, p = signal_data
    ien = trexselector.GVSType.IEN
    selector_control = _fast(_gvs(ien))
    selector_control.seed = 3
    selector_control.verbose = False
    by_default = trexselector.TRexGVSSelector(X.copy(order="F"), y, selector_control).select()
    selector_control = _fast(_gvs(ien), TIENET)
    selector_control.seed = 3
    selector_control.verbose = False
    named = trexselector.TRexGVSSelector(X.copy(order="F"), y, selector_control).select()
    assert np.array_equal(by_default.selected_var, named.selected_var)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for solver in (TIENET, trexselector.TSolverType.TIENET_AUG):
            selector_control = _fast(_gvs(ien), solver)
            selector_control.seed = 3
            selector_control.verbose = False
            sel = trexselector.TRexGVSSelector(X.copy(order="F"), y, selector_control)
            assert sel.K == 3
            assert sel.select().gvs_type == ien


def test_gvs_base_settings_are_fields_of_the_control(signal_data):
    """The base settings of the GVS control are those of the run, and a fresh control names TENET."""
    X, y, n, p = signal_data
    gvs_ctrl = _gvs(trexselector.GVSType.EN)
    assert isinstance(gvs_ctrl, trexselector.TRexControl)
    assert gvs_ctrl.solver_type == TENET
    assert trexselector.TRexControl().solver_type == trexselector.TSolverType.TLARS
    gvs_ctrl.K = 7

    gvs_ctrl.seed = 1
    gvs_ctrl.verbose = False
    sel = trexselector.TRexGVSSelector(X.copy(order="F"), y, gvs_ctrl)
    assert sel.K == 7
    sel.select()
    assert gvs_ctrl.K == 7                              # the control is not changed by the selector


def test_library_warning_obeys_the_error_filter_and_gives_X_back(signal_data):
    """A filter that turns warnings into errors raises the warning of the library as an exception, and the
    selector that the error leaves behind gives the design back."""
    X, y, n, p = signal_data
    X1 = np.asfortranarray(X.copy())
    X0 = X1.copy()
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.lambda2 = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="lambda2 = 0 is the degenerate no-ridge case"):
            gvs_ctrl.verbose = False
            trexselector.TRexGVSSelector(X1, y.copy(), gvs_ctrl)
    gc.collect()
    np.testing.assert_allclose(X1, X0, rtol=0, atol=1e-12)


def test_gvs_warns_on_lambda2_zero(signal_data, capfd):
    """lambda2 == 0 is the degenerate no-ridge case, not automatic CV; the
    wrapper must warn so users don't silently get pure T-LASSO."""
    X, y, n, p = signal_data
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.lambda2 = 0.0
    with pytest.warns(UserWarning, match="TRexGVSSelector: lambda2 = 0 is the degenerate no-ridge case"):
        gvs_ctrl.verbose = False
        trexselector.TRexGVSSelector(X, y, gvs_ctrl)
    # the warning comes once, as a UserWarning, and not on stderr
    assert "TRexGVSSelector: lambda2 = 0" not in capfd.readouterr().err


def test_gvs_no_lambda2_warning_for_auto_or_positive(signal_data):
    """lambda2 < 0 (auto/CV) and lambda2 > 0 (fixed) must not warn."""
    X, y, n, p = signal_data
    for lam in (-1.0, 0.05):
        gvs_ctrl = trexselector.TRexGVSControl()
        gvs_ctrl.lambda2 = lam
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            gvs_ctrl.verbose = False
            trexselector.TRexGVSSelector(X, y, gvs_ctrl)


# ---------------------------------------------------------------------------
# LinkageMethod variants (non-Ward only — Ward requires Euclidean)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("linkage", [
    pytest.param("AVERAGE", id="AVERAGE"),
    pytest.param("COMPLETE", id="COMPLETE"),
    pytest.param("SINGLE", id="SINGLE"),
])
def test_gvs_linkage_methods(signal_data, linkage):
    from trexselector._core.ml_methods.clustering import LinkageMethod
    X, y, n, p = signal_data
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.hc_linkage = getattr(LinkageMethod, linkage)
    selector_control = _fast(gvs_ctrl)
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    res = sel.select()
    assert res is not None


# ---------------------------------------------------------------------------
# IEN-geometry lambda2 tuners (bindings-parity additions)
# ---------------------------------------------------------------------------

def test_lambda2_method_ien_entries_exist():
    m = trexselector.GVSLambda2Method
    for name in ("CV_1SE_IEN_CCD", "CV_MIN_IEN_CCD",
                 "CV_1SE_TIK_SVD", "CV_MIN_TIK_SVD"):
        assert hasattr(m, name)


def test_lambda2_method_track_resolution_and_restore(signal_data):
    X, y, n, p = signal_data
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.gvs_type = trexselector.GVSType.IEN
    gvs_ctrl.lambda2 = 1.0
    assert gvs_ctrl.lambda2_method == trexselector.GVSLambda2Method.CV_1SE_CCD
    selector_control = _fast(gvs_ctrl, TIENET)
    selector_control.verbose = False
    trexselector.TRexGVSSelector(X, y, selector_control)
    # The C++ constructor resolves the default to the IEN-geometry tuner on
    # its own copy; the caller's object stays as set.
    assert gvs_ctrl.lambda2_method == trexselector.GVSLambda2Method.CV_1SE_CCD


def test_lambda2_method_ien_tuner_rejected_on_en_track(signal_data):
    X, y, n, p = signal_data
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.gvs_type = trexselector.GVSType.EN
    gvs_ctrl.lambda2_method = trexselector.GVSLambda2Method.CV_1SE_IEN_CCD
    with pytest.raises(ValueError, match="^TRexGVSSelector: lambda2_method must be CV_1SE_CCD, .* gvs_type = IEN"):
        gvs_ctrl.verbose = False
        trexselector.TRexGVSSelector(X, y, gvs_ctrl)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_gvs_non_finite_cv_dfmax_ratio_raises(signal_data, bad):
    X, y, n, p = signal_data
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.gvs_type = trexselector.GVSType.IEN
    gvs_ctrl.cv_dfmax_ratio = bad
    with pytest.raises(ValueError, match="cv_dfmax_ratio must be finite"):
        selector_control = _fast(gvs_ctrl, TIENET)
        selector_control.verbose = False
        trexselector.TRexGVSSelector(X, y, selector_control)


def test_gvs_ien_tuner_grids_and_diagnostics(signal_data):
    X, y, n, p = signal_data

    # Fixed lambda2: no tuner ran.
    fixed = _fast(solver=TIENET)
    fixed.gvs_type = trexselector.GVSType.IEN
    fixed.lambda2 = 1.0
    fixed.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, fixed)
    res = sel.select()
    assert res.lambda2_cv_diagnostics.ran is False
    assert sel.lambda2_cv_diagnostics.ran is False
    assert res.lambda2_cv_diagnostics.dfmax_ratio == 0.0     # no IEN-geometry tuner ran

    # IEN-geometry CV with reduced grids: the tuner ran and is reported.
    gvs_ctrl = _fast(solver=TIENET)
    gvs_ctrl.gvs_type = trexselector.GVSType.IEN
    gvs_ctrl.lambda2 = -1.0
    gvs_ctrl.cv_n_lambda1 = 20
    gvs_ctrl.cv_n_lambda2 = 10
    assert gvs_ctrl.cv_n_lambda1 == 20 and gvs_ctrl.cv_n_lambda2 == 10
    assert gvs_ctrl.cv_dfmax_ratio == pytest.approx(0.8)   # default
    gvs_ctrl.cv_dfmax_ratio = 0.9
    assert gvs_ctrl.cv_dfmax_ratio == pytest.approx(0.9)
    gvs_ctrl.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, gvs_ctrl)
    res = sel.select()
    diag = res.lambda2_cv_diagnostics
    assert diag.ran is True
    assert diag.seconds >= 0.0
    assert diag.num_profile_at_edge >= 0
    assert res.lambda2_used > 0

    # The support-cap ratio reached the tuner and is recorded as passed.
    assert diag.dfmax_ratio == pytest.approx(0.9)
    assert isinstance(diag.profile_at_support_cap, bool)
    assert diag.profile_at_edge or not diag.profile_at_support_cap

    # Boundary-pick guard fields: the chosen pick on its grid.
    assert diag.grid_size == 10
    assert 0 <= diag.grid_index < diag.grid_size
    assert isinstance(diag.at_grid_edge, bool) and isinstance(diag.profile_at_edge, bool)
    assert diag.boundary_pick == (diag.at_grid_edge or diag.profile_at_edge)
    assert diag.at_grid_edge == (diag.grid_index in (0, diag.grid_size - 1))


def test_gvs_result_names_the_origin_of_the_groups(signal_data):
    """Supplied groups give "prior", their number and their names, and the supplied lambda2."""
    X, y, n, p = signal_data
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.prior_groups = [i % 4 for i in range(p)]
    gvs_ctrl.group_labels = ["a", "b", "c", "d"]
    gvs_ctrl.lambda2 = 1.0
    selector_control = _fast(gvs_ctrl)
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    res = sel.select()
    assert res.hc_linkage_used == "prior"
    assert res.num_groups == 4
    assert res.group_labels == ["a", "b", "c", "d"]
    assert res.lambda2_used == 1.0
    assert not res.lambda2_cv_diagnostics.ran


@pytest.mark.parametrize("linkage", ["SINGLE", "COMPLETE", "AVERAGE", "WPGMA"])
def test_gvs_result_names_the_linkage_in_lower_case(signal_data, linkage):
    """Without groups hc_linkage_used holds the linkage of the clustering in lower case."""
    from trexselector.ml_methods.clustering import LinkageMethod

    X, y, n, p = signal_data
    gvs_ctrl = trexselector.TRexGVSControl()
    gvs_ctrl.hc_linkage = getattr(LinkageMethod, linkage)
    gvs_ctrl.lambda2 = 1.0
    selector_control = _fast(gvs_ctrl)
    selector_control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, selector_control)
    res = sel.select()
    assert res.hc_linkage_used == linkage.lower()
    assert res.group_labels == []


@pytest.mark.parametrize("strategy", ["PERMUTATION", "PERMUTATION_SEEDED"])
def test_gvs_refuses_the_permutation_strategies(signal_data, strategy):
    """A row permutation destroys the covariance of the dummies within a cluster."""
    X, y, n, p = signal_data
    ctrl = _fast()
    ctrl.lloop_strategy = getattr(trexselector.LLoopStrategy, strategy)
    with pytest.raises(ValueError, match=f"^TRexGVSSelector: lloop_strategy must be STANDARD, .* Got: {strategy}$"):
        ctrl.verbose = False
        sel = trexselector.TRexGVSSelector(X, y, ctrl)
        sel.select()


# ---------------------------------------------------------------------------
# The state of the selector object
# ---------------------------------------------------------------------------

def test_the_selector_has_the_fields_of_its_result_as_properties(signal_data):
    """Each GVS field of the result is a property of the selector, as in R: the defaults of the result
    before select(), and the values of the run after it."""
    X, y, n, p = signal_data
    names = ("gvs_type", "lambda2_used", "num_groups", "hc_linkage_used", "assigned_groups", "group_labels")
    control = _fast()
    control.lambda2 = 0.5
    control.tFDR = 0.2
    control.seed = 7
    control.verbose = False
    sel = trexselector.TRexGVSSelector(X, y, control)

    fresh = sel.get_result()
    for name in names:
        assert np.array_equal(np.asarray(getattr(sel, name)), np.asarray(getattr(fresh, name))), name
    assert sel.num_groups == 0 and sel.hc_linkage_used == "" and len(sel.assigned_groups) == 0

    res = sel.select()
    for name in names:
        assert np.array_equal(np.asarray(getattr(sel, name)), np.asarray(getattr(res, name))), name
    assert sel.gvs_type == trexselector.GVSType.EN
    assert sel.lambda2_used == 0.5
    assert sel.num_groups > 0 and sel.hc_linkage_used != ""
    assert len(sel.assigned_groups) == p
    assert isinstance(sel.group_labels, list)
    with pytest.raises(AttributeError):
        sel.num_groups = 3
