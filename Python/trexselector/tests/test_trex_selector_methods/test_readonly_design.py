"""
Tests for a design that is not writable: the view of a memory-mapped file opened
read-only is accepted where nothing is written into it and refused elsewhere.
"""
import hashlib

import numpy as np
import pytest
import trexselector as tsn
from trexselector._core.trex_selector_methods import ad
from trexselector.utils import AccessMode, MemoryMappedMatrix


def _control(mode, K=10, control=None):
    """The base settings of the tests on a control: a base control, or the control of a method."""
    ctrl = tsn.TRexControl() if control is None else control
    ctrl.K = K
    ctrl.scaling_mode = mode
    return ctrl


def _md5(path):
    with open(path, "rb") as handle:
        return hashlib.md5(handle.read()).hexdigest()


@pytest.fixture
def readonly_design(tmp_path):
    """A pre-normalized design, written to a file and reopened read-only."""
    rng = np.random.default_rng(5)
    n, p = 120, 40
    X = rng.standard_normal((n, p))
    y = 5.0 * X[:, 1] - 3.0 * X[:, 2] + 2.0 * X[:, 3] + rng.standard_normal(n)
    d = tsn.normalize_design(X, y)
    X_pre = np.asfortranarray(d.X)
    filename = str(tmp_path / "design.bin")
    MemoryMappedMatrix.from_array(X_pre, filename)
    mapped = MemoryMappedMatrix(filename, n, p, AccessMode.READ_ONLY)
    return {"X": X_pre, "y": np.asarray(d.y), "view": mapped.to_numpy(), "file": filename, "p": p}


def test_readonly_view_serves_every_selector_under_none(readonly_design):
    d = readonly_design
    view, y = d["view"], d["y"]
    md5 = _md5(d["file"])
    none = _control(tsn.ScalingMode.NONE)
    assert not view.flags.writeable

    # The run on the file equals the run in memory.
    none.tFDR = 0.2
    none.seed = 11
    none.verbose = False
    ref = tsn.TRexSelector(d["X"].copy(order="F"), y, none).select()
    none.tFDR = 0.2
    none.seed = 11
    none.verbose = False
    sel = tsn.TRexSelector(view, y, none)
    assert np.shares_memory(sel.X, view)  # no copy on the way in
    res = sel.select()
    np.testing.assert_array_equal(res.selected_var, ref.selected_var)
    np.testing.assert_array_equal(res.Phi_prime, ref.Phi_prime)
    assert np.flatnonzero(ref.selected_var).size > 0

    none_of = lambda control: _control(tsn.ScalingMode.NONE, control=control)   # noqa: E731
    tsn.TRexDASelector(view, y, none_of(tsn.TRexDAControl(tFDR=0.2, seed=11, verbose=False))).select()
    tsn.TRexGVSSelector(view, y, none_of(tsn.TRexGVSControl(tFDR=0.2, seed=11, verbose=False))).select()
    tik_ctrl = tsn.TRexTikhonovControl()
    tik_ctrl.tikhonov_K = np.eye(d["p"])
    tik_ctrl.lambda2 = 0.5
    tik_ctrl.scaling_mode = tsn.ScalingMode.NONE
    tik_ctrl.tFDR = 0.2
    tik_ctrl.seed = 11
    tik_ctrl.verbose = False
    tsn.TRexTikhonovSelector(view, y, tik_ctrl).select()
    tsn.TRexScreeningSelector(view, y, none_of(tsn.TRexScreeningControl(seed=11, verbose=False))).select()

    bio_ctrl = tsn.TRexBiobankScreeningControl()
    bio_ctrl.K = 10
    bio_ctrl.scaling_mode = tsn.ScalingMode.NONE
    bio_ctrl.seed = 11
    tsn.TRexBiobankScreeningSelector(view, y, bio_ctrl).select()
    Y = np.column_stack([y, y[::-1]])
    bio_ctrl.seed = 11
    results = tsn.TRexBiobankScreeningSelector(view, Y, bio_ctrl).select()
    assert len(results) == 2

    # The file is as it was.
    np.testing.assert_array_equal(view, d["X"])
    assert _md5(d["file"]) == md5


@pytest.mark.parametrize("mode", [tsn.ScalingMode.L2, tsn.ScalingMode.ZSCORE])
def test_readonly_view_is_refused_where_the_design_is_written(readonly_design, mode):
    d = readonly_design
    view, y = d["view"], d["y"]
    md5 = _md5(d["file"])
    ctrl = _control(mode)

    # The message names the way out.
    with pytest.raises(ValueError, match="not writable.*ScalingMode.NONE"):
        ctrl.verbose = False
        tsn.TRexSelector(view, y, ctrl)
    with pytest.raises(ValueError, match="not writable"):
        tsn.TRexDASelector(view, y, _control(mode, control=tsn.TRexDAControl(verbose=False)))
    with pytest.raises(ValueError, match="not writable"):
        tsn.TRexGVSSelector(view, y, _control(mode, control=tsn.TRexGVSControl(verbose=False)))
    tik_ctrl = tsn.TRexTikhonovControl()
    tik_ctrl.tikhonov_K = np.eye(d["p"])
    tik_ctrl.scaling_mode = mode
    with pytest.raises(ValueError, match="not writable"):
        tik_ctrl.verbose = False
        tsn.TRexTikhonovSelector(view, y, tik_ctrl)
    with pytest.raises(ValueError, match="not writable"):
        tsn.TRexScreeningSelector(view, y, _control(mode, control=tsn.TRexScreeningControl(verbose=False)))

    bio_ctrl = tsn.TRexBiobankScreeningControl()
    bio_ctrl.scaling_mode = mode
    with pytest.raises(ValueError, match="not writable"):
        tsn.TRexBiobankScreeningSelector(view, y, biobank_screening_control=bio_ctrl)
    with pytest.raises(ValueError, match="not writable"):
        tsn.TRexBiobankScreeningSelector(view, np.column_stack([y, y]), biobank_screening_control=bio_ctrl)

    assert _md5(d["file"]) == md5


def test_sparse_pca_refuses_a_readonly_view(readonly_design):
    d = readonly_design
    md5 = _md5(d["file"])
    # The sparse PCA selector centers the design in every run.
    with pytest.raises(ValueError, match="not writable.*centers the design"):
        tsn.TRexSPCASelector(d["view"], tsn.TRexSPCAControl(tFDR=0.2, seed=5))
    assert _md5(d["file"]) == md5


def test_compiled_selectors_take_the_readonly_view(readonly_design):
    """The compiled classes of the extension, which the classes of the package root wrap, follow the same rule."""
    d = readonly_design
    view, y = d["view"], d["y"]
    selector_control = _control(tsn.ScalingMode.NONE)
    selector_control.tFDR = 0.2
    selector_control.seed = 11
    selector_control.verbose = False
    sel = ad.TRexSelector(view, y, selector_control)
    selector_control = _control(tsn.ScalingMode.NONE)
    selector_control.tFDR = 0.2
    selector_control.seed = 11
    selector_control.verbose = False
    ref = ad.TRexSelector(d["X"].copy(order="F"), y, selector_control)
    np.testing.assert_array_equal(sel.select().selected_var, ref.select().selected_var)
    with pytest.raises(ValueError, match="not writable"):
        selector_control = _control(tsn.ScalingMode.L2)
        selector_control.tFDR = 0.2
        selector_control.seed = 11
        selector_control.verbose = False
        ad.TRexSelector(view, y, selector_control)


def test_any_array_that_is_not_writable_follows_the_rule():
    """The rule reads the array's write flag, whatever the source of the array."""
    rng = np.random.default_rng(5)
    X = rng.standard_normal((120, 40))
    y = 5.0 * X[:, 1] - 3.0 * X[:, 2] + rng.standard_normal(120)
    d = tsn.normalize_design(X, y)
    X_pre = np.asfortranarray(d.X)
    X0 = X_pre.copy(order="F")
    y_pre = np.asarray(d.y)
    X_pre.setflags(write=False)

    selector_control = _control(tsn.ScalingMode.NONE)
    selector_control.tFDR = 0.2
    selector_control.seed = 11
    selector_control.verbose = False
    ref = tsn.TRexSelector(X0.copy(order="F"), y_pre, selector_control).select()
    selector_control = _control(tsn.ScalingMode.NONE)
    selector_control.tFDR = 0.2
    selector_control.seed = 11
    selector_control.verbose = False
    res = tsn.TRexSelector(X_pre, y_pre, selector_control).select()
    np.testing.assert_array_equal(res.selected_var, ref.selected_var)
    np.testing.assert_array_equal(X_pre, X0)
    with pytest.raises(ValueError, match="not writable"):
        selector_control = _control(tsn.ScalingMode.L2)
        selector_control.verbose = False
        tsn.TRexSelector(X_pre, y_pre, selector_control)


def test_biobank_reads_a_response_matrix_that_is_not_writable(tmp_path):
    """The biobank screening only reads Y, so Y may be the view of a file opened read-only."""
    rng = np.random.default_rng(73)
    n, p, q = 80, 40, 4
    X = np.asfortranarray(rng.standard_normal((n, p)))
    Y = np.asfortranarray(np.column_stack(
        [4.0 * X[:, k] - 3.0 * X[:, k + 10] + rng.standard_normal(n) for k in range(q)]))
    filename = str(tmp_path / "responses.bin")
    MemoryMappedMatrix.from_array(Y, filename)
    Y_view = MemoryMappedMatrix(filename, n, q, AccessMode.READ_ONLY).to_numpy()
    md5 = _md5(filename)
    assert not Y_view.flags.writeable

    ctrl = tsn.TRexBiobankScreeningControl()
    ctrl.R_boot = 100
    ctrl.K = 10

    def run(design, response, control=ctrl):
        control.seed = 9
        return tsn.TRexBiobankScreeningSelector(design, response, control).select()

    expected = run(X.copy(order="F"), Y.copy(order="F"))
    results = run(X.copy(order="F"), Y_view)   # the default scaling, X writable
    assert len(results) == q
    for res, ref in zip(results, expected):
        assert res.selected_indices == ref.selected_indices
        assert res.method_used == ref.method_used

    # X and Y both not writable, under NONE
    d = tsn.normalize_design(X, Y[:, 0])
    X_pre = np.asfortranarray(d.X)
    X_pre.setflags(write=False)
    none = tsn.TRexBiobankScreeningControl()
    none.R_boot = 100
    none.K = 10
    none.scaling_mode = tsn.ScalingMode.NONE
    assert len(run(X_pre, Y_view, none)) == q

    # A response vector that is not writable is taken, because the selector copies it
    y_view = Y_view[:, 0]
    single = run(X.copy(order="F"), y_view)
    assert single.selected_indices == run(X.copy(order="F"), Y[:, 0].copy()).selected_indices

    np.testing.assert_array_equal(Y_view, Y)
    assert _md5(filename) == md5


def test_the_power_rules_take_a_readonly_design_under_none_and_every_entry_a_readonly_response(readonly_design):
    """The power rules take the view of a READ_ONLY file under ScalingMode.NONE, as the selectors do, and refuse
    it under L2 with ValueError. Every selector and power rule takes a response that is not writable, which they
    copy."""
    d = readonly_design
    view = d["view"]
    y_ro = np.array(d["y"], dtype=np.float64)
    y_ro.setflags(write=False)
    rule = tsn.Lambda2PowerRuleControl(grid=[0.0, 1.0])

    gvs = _control(tsn.ScalingMode.NONE, K=5, control=tsn.TRexGVSControl(tFDR=0.2, seed=11, verbose=False))
    on_file = tsn.gvs_lambda2_power_rule(view, y_ro, gvs, rule)
    gvs = _control(tsn.ScalingMode.NONE, K=5, control=tsn.TRexGVSControl(tFDR=0.2, seed=11, verbose=False))
    in_memory = tsn.gvs_lambda2_power_rule(d["X"].copy(order="F"), d["y"].copy(), gvs, rule)
    assert on_file.lambda2 == in_memory.lambda2

    tik = tsn.TRexTikhonovControl(tFDR=0.2, seed=11, verbose=False)
    tik.tikhonov_K = np.eye(d["p"])
    tik.K = 5
    tik.scaling_mode = tsn.ScalingMode.NONE
    tsn.tikhonov_lambda2_power_rule(view, y_ro, tik, rule)

    l2 = _control(tsn.ScalingMode.L2, K=5, control=tsn.TRexGVSControl(tFDR=0.2, seed=11, verbose=False))
    with pytest.raises(ValueError, match="X is not writable"):
        tsn.gvs_lambda2_power_rule(view, y_ro, l2, rule)

    # A response that is not writable, on a design in memory under L2
    X = d["X"].copy(order="F")
    for build in (lambda: tsn.TRexSelector(X, y_ro, tsn.TRexControl(K=5, seed=1, verbose=False)),
                  lambda: tsn.TRexDASelector(X, y_ro, tsn.TRexDAControl(K=5, seed=1, verbose=False)),
                  lambda: tsn.TRexScreeningSelector(X, y_ro, tsn.TRexScreeningControl(K=5, seed=1, verbose=False)),
                  lambda: tsn.TRexBiobankScreeningSelector(X, y_ro, tsn.TRexBiobankScreeningControl(seed=1))):
        build().select()
