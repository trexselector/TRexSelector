"""
Tests for TRexBiobankScreeningSelector.
"""
import numpy as np
import pytest
from trexselector import (
    TRexBiobankScreeningSelector,
    TRexBiobankScreeningControl,
    TRexBiobankScreeningResult,
    TRexBiobankScreeningStatistics,
)


# ---------------------------------------------------------------------------
# TRexBiobankScreeningControl defaults
# ---------------------------------------------------------------------------

def test_biobank_control_defaults():
    ctrl = TRexBiobankScreeningControl()
    assert isinstance(ctrl.lower_bound_FDR, float)
    assert isinstance(ctrl.upper_bound_FDR, float)
    assert ctrl.lower_bound_FDR <= ctrl.upper_bound_FDR


def test_biobank_control_assignment():
    ctrl = TRexBiobankScreeningControl()
    ctrl.lower_bound_FDR = 0.01
    ctrl.upper_bound_FDR = 0.2
    assert ctrl.lower_bound_FDR == pytest.approx(0.01)
    assert ctrl.upper_bound_FDR == pytest.approx(0.2)


def test_biobank_control_holds_the_screening_and_the_base_settings():
    """The settings of the screening runs and the base settings are fields of the control."""
    import trexselector

    ctrl = TRexBiobankScreeningControl()
    assert isinstance(ctrl, trexselector.TRexScreeningControl)
    assert isinstance(ctrl, trexselector.TRexControl)
    ctrl.K = 7
    ctrl.use_bootstrap_ci = True
    assert ctrl.K == 7
    assert ctrl.use_bootstrap_ci is True


def test_biobank_control_keyword(signal_data):
    """The control argument is named biobank_screening_control, as in C++, and the target is tFDR."""
    X, y, n, p = signal_data
    ctrl = TRexBiobankScreeningControl()
    ctrl.K = 5
    ctrl.tFDR = 0.2
    sel = TRexBiobankScreeningSelector(X, y, ctrl)
    assert sel is not None


# ---------------------------------------------------------------------------
# Single phenotype (1-D y): select() returns one result
# ---------------------------------------------------------------------------

def test_instantiation_1d(signal_data):
    X, y, n, p = signal_data
    sel = TRexBiobankScreeningSelector(X, y)
    assert sel is not None


def test_select_returns_result(signal_data):
    X, y, n, p = signal_data
    sel = TRexBiobankScreeningSelector(X, y)
    res = sel.select()
    assert res is not None
    assert isinstance(res, TRexBiobankScreeningResult)


def test_result_phenotype_index(signal_data):
    X, y, n, p = signal_data
    sel = TRexBiobankScreeningSelector(X, y)
    res = sel.select()
    assert isinstance(res, TRexBiobankScreeningResult)
    assert res.phenotype_index == 0


def test_result_selected_indices(signal_data):
    X, y, n, p = signal_data
    sel = TRexBiobankScreeningSelector(X, y)
    res = sel.select()
    assert isinstance(res, TRexBiobankScreeningResult)
    assert isinstance(res.selected_indices, list)
    if res.selected_indices:
        assert all(0 <= i < p for i in res.selected_indices)


def test_result_estimated_fdr(signal_data):
    X, y, n, p = signal_data
    sel = TRexBiobankScreeningSelector(X, y)
    res = sel.select()
    assert isinstance(res, TRexBiobankScreeningResult)
    assert isinstance(res.estimated_FDR, float)
    assert 0.0 <= res.estimated_FDR <= 1.0


def test_result_method_used(signal_data):
    X, y, n, p = signal_data
    sel = TRexBiobankScreeningSelector(X, y)
    res = sel.select()
    assert isinstance(res, TRexBiobankScreeningResult)
    assert isinstance(res.method_used, str)
    assert len(res.method_used) > 0


def test_result_used_fallback_trex(signal_data):
    X, y, n, p = signal_data
    sel = TRexBiobankScreeningSelector(X, y)
    res = sel.select()
    assert isinstance(res, TRexBiobankScreeningResult)
    assert isinstance(res.fallback_used, bool)


def test_result_auxiliary_index_lists(signal_data):
    X, y, n, p = signal_data
    sel = TRexBiobankScreeningSelector(X, y)
    res = sel.select()
    assert isinstance(res, TRexBiobankScreeningResult)
    assert isinstance(res.selected_indices_ordinary, list)
    assert isinstance(res.selected_indices_bootstrap, list)


# ---------------------------------------------------------------------------
# Multiple phenotypes (2-D Y): select() returns a list
# ---------------------------------------------------------------------------

def test_instantiation_2d(signal_data):
    X, y, n, p = signal_data
    Y = np.column_stack([y, y])
    sel = TRexBiobankScreeningSelector(X, Y)
    assert sel is not None


def test_select_2d_returns_list(signal_data):
    X, y, n, p = signal_data
    Y = np.column_stack([y, y])
    sel = TRexBiobankScreeningSelector(X, Y)
    results = sel.select()
    assert isinstance(results, list)
    assert len(results) == 2


def test_select_2d_phenotype_indices(signal_data):
    X, y, n, p = signal_data
    Y = np.column_stack([y, y])
    sel = TRexBiobankScreeningSelector(X, Y)
    results = sel.select()
    assert isinstance(results, list)
    indices = [r.phenotype_index for r in results]
    assert sorted(indices) == [0, 1]


def test_select_2d_result_types(signal_data):
    X, y, n, p = signal_data
    Y = np.column_stack([y, y])
    sel = TRexBiobankScreeningSelector(X, Y)
    results = sel.select()
    assert isinstance(results, list)
    for res in results:
        assert isinstance(res, TRexBiobankScreeningResult)
        assert isinstance(res.selected_indices, list)
        assert isinstance(res.estimated_FDR, float)
        assert 0.0 <= res.estimated_FDR <= 1.0


def test_fallback_result_reports_the_target(signal_data):
    """A fallback result reports the target level, the flag marks it, and the screening
    estimates stay in their own fields."""
    X, y, n, p = signal_data
    ctrl = TRexBiobankScreeningControl()
    ctrl.lower_bound_FDR = 0.0001   # an acceptance window no estimate 1 / R can meet
    ctrl.upper_bound_FDR = 0.0002
    ctrl.tFDR = 0.2
    ctrl.seed = 3
    res = TRexBiobankScreeningSelector(X.copy(order="F"), y.copy(), ctrl).select()

    assert res.fallback_used is True
    assert res.method_used == "T-Rex (fallback)"
    assert res.estimated_FDR == pytest.approx(0.2)
    assert 0.0 < res.estimated_FDR_ordinary <= 1.0
    assert 0.0 < res.estimated_FDR_bootstrap <= 1.0


def test_phenotypes_use_independent_seeds():
    """Phenotype i runs with seed + i, and a single-phenotype run with that seed reproduces it."""
    rng = np.random.default_rng(31)
    n, p, seed = 80, 40, 11
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y_noise = rng.standard_normal(n)
    ctrl = TRexBiobankScreeningControl()
    ctrl.R_boot = 100
    ctrl.K = 10
    fields = ("selected_indices", "selected_indices_ordinary", "selected_indices_bootstrap",
              "estimated_FDR_ordinary", "estimated_FDR_bootstrap", "method_used")

    def single(run_seed):
        ctrl.seed = run_seed
        res = TRexBiobankScreeningSelector(X.copy(order="F"), y_noise.copy(), ctrl).select()
        return tuple(getattr(res, field) for field in fields)

    # The dummy draw has to show in the result. The screening of this noise response has few
    # outcomes, and most seeds give the same one, so no fixed number of seeds is sure to show a
    # second one. The single-phenotype runs go on until a seed changes the result.
    limit = 1000
    singles = [single(seed)]
    while len(singles) < limit and singles[-1] == singles[0]:
        singles.append(single(seed + len(singles)))
    copies = len(singles)
    assert singles[-1] != singles[0], "1,000 seeds in a row gave one result"

    # Copies of the response: phenotype i runs with seed + i, and the single-phenotype run with
    # that seed reproduces it. With one shared dummy draw the last copy would equal the first.
    Y = np.asfortranarray(np.tile(y_noise[:, None], (1, copies)))
    ctrl.seed = seed
    multi = TRexBiobankScreeningSelector(X.copy(order="F"), Y, ctrl).select()
    assert len(multi) == copies
    for i, res in enumerate(multi):
        for field, expected in zip(fields, singles[i]):
            assert getattr(res, field) == expected, (i, field)


def _biobank_design():
    rng = np.random.default_rng(11)
    n, p = 100, 60
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = X[:, :5] @ np.full(5, 3.0) + rng.standard_normal(n)
    return X, y


def _biobank_run(X, y, lower, upper, use_bootstrap_ci=False):
    ctrl = TRexBiobankScreeningControl()
    ctrl.lower_bound_FDR = lower
    ctrl.upper_bound_FDR = upper
    ctrl.use_bootstrap_ci = use_bootstrap_ci
    ctrl.K = 10
    ctrl.seed = 3
    return TRexBiobankScreeningSelector(X, y, ctrl).select()


@pytest.mark.parametrize("lower, upper", [(0.01, 0.05), (0.05, 0.15), (0.1, 0.25), (0.15, 0.3), (0.2, 1.0),
                                           (0.3, 0.5)])
def test_biobank_follows_the_documented_decision_rule(lower, upper):
    """A variant is accepted inside the bounds, the larger accepted estimate wins, the bootstrap on a tie."""
    X, y = _biobank_design()
    res = _biobank_run(X, y, lower, upper)
    ordinary, bootstrap = res.estimated_FDR_ordinary, res.estimated_FDR_bootstrap
    ok_ordinary = lower <= ordinary <= upper
    ok_bootstrap = lower <= bootstrap <= upper
    if ok_bootstrap and (not ok_ordinary or bootstrap >= ordinary):
        expected = "Screen-TRex (bootstrap-CI)"
    elif ok_ordinary:
        expected = "Screen-TRex (ordinary)"
    else:
        expected = "T-Rex (fallback)"
    assert res.method_used == expected
    assert res.fallback_used == (expected == "T-Rex (fallback)")


def test_biobank_computes_both_variants_whatever_use_bootstrap_ci_says():
    """use_bootstrap_ci of the nested screening control has no effect in the biobank screening."""
    X, y = _biobank_design()
    off = _biobank_run(X, y, 0.05, 0.15, use_bootstrap_ci=False)
    on = _biobank_run(X, y, 0.05, 0.15, use_bootstrap_ci=True)
    for field in ("selected_indices", "estimated_FDR", "method_used", "estimated_FDR_ordinary",
                  "estimated_FDR_bootstrap", "selected_indices_ordinary",
                  "selected_indices_bootstrap", "fallback_used"):
        assert getattr(off, field) == getattr(on, field)


def test_get_statistics_sums_up_the_results(signal_data):
    """The statistics count the results by their method and average the estimate and the selection size."""
    X, y, n, p = signal_data
    rng = np.random.default_rng(7)
    Y = np.column_stack([y, -y, rng.standard_normal(n)])
    ctrl = TRexBiobankScreeningControl()
    ctrl.K = 3
    ctrl.tFDR = 0.2
    ctrl.seed = 2
    sel = TRexBiobankScreeningSelector(X, Y, ctrl)
    results = sel.select()
    stats = sel.get_statistics(results)
    assert isinstance(stats, TRexBiobankScreeningStatistics)
    fallback = [r.fallback_used for r in results]
    bootstrap = [not f and "bootstrap" in r.method_used for r, f in zip(results, fallback)]
    assert stats.num_phenotypes == 3
    assert stats.num_trex_used == sum(fallback)
    assert stats.num_bootstrap_used == sum(bootstrap)
    assert stats.num_ordinary_used == 3 - sum(fallback) - sum(bootstrap)
    assert stats.avg_estimated_FDR == pytest.approx(np.mean([r.estimated_FDR for r in results]))
    assert stats.avg_num_selected == pytest.approx(np.mean([len(r.selected_indices) for r in results]))
    # One result counts as a list of one
    assert sel.get_statistics(results[0]).num_phenotypes == 1


def test_a_response_matrix_of_one_column_gives_a_list_of_one_result(signal_data):
    """A response matrix of one column is a matrix: select() returns a list of one result, as for more columns
    and as R does, and the result equals the run on the vector."""
    X, y, n, p = signal_data
    Y = np.asfortranarray(y.reshape(n, 1))
    results = TRexBiobankScreeningSelector(X.copy(order="F"), Y, TRexBiobankScreeningControl(seed=3)).select()
    assert isinstance(results, list) and len(results) == 1
    single = TRexBiobankScreeningSelector(X.copy(order="F"), y.copy(), TRexBiobankScreeningControl(seed=3)).select()
    assert list(results[0].selected_indices) == list(single.selected_indices)


@pytest.mark.parametrize("lower, upper", [(0.0, 0.15), (0.0, 1.0), (0.05, 0.15)])
def test_empty_screening_falls_back(lower, upper):
    """An empty screening result reports an estimated FDR of 0, and the workflow never accepts it: an empty set
    that its window accepts goes to the T-Rex selector (step 2.3 of Algorithm 1), as does one outside the
    window. The windows from 0 accept the estimate 0, the default one does not."""
    rng = np.random.default_rng(23)
    n, p = 80, 40
    X = np.asfortranarray(rng.standard_normal((n, p)))
    noise = rng.standard_normal(n)
    # A response orthogonal to the design and to the intercept leaves every variable behind the first dummy
    basis = np.column_stack([np.ones(n), X])
    y = noise - basis @ np.linalg.lstsq(basis, noise, rcond=None)[0]

    ctrl = TRexBiobankScreeningControl()
    ctrl.lower_bound_FDR = lower
    ctrl.upper_bound_FDR = upper
    ctrl.R_boot = 100
    ctrl.K = 5
    ctrl.seed = 5
    res = TRexBiobankScreeningSelector(X.copy(order="F"), y.copy(), ctrl).select()
    assert res.selected_indices_ordinary == [] and res.selected_indices_bootstrap == []
    assert res.estimated_FDR_ordinary == 0.0 and res.estimated_FDR_bootstrap == 0.0
    assert res.fallback_used is True
    assert res.method_used == "T-Rex (fallback)"
    assert res.estimated_FDR == pytest.approx(ctrl.tFDR)   # a fallback result reports the target level
