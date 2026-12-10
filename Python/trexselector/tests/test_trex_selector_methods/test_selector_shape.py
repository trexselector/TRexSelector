"""The shape of the selectors: data and one control, the target, the seed and the output as fields of the
control. The defaults per class, the keyword constructor and the copy of the controls, the calls of 1.0.3
that run for one release, and the seed and the output of the power rules."""
import copy
import warnings

import numpy as np
import pytest

import trexselector as tsn

CONTROLS = ["TRexControl", "TRexDAControl", "TRexGVSControl", "TRexScreeningControl", "TRexTikhonovControl",
            "TRexBiobankScreeningControl", "TRexSPCAControl"]


def _data(seed=5, n=60, p=12):
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = X[:, :3] @ np.array([4.0, -3.0, 3.0]) + rng.standard_normal(n)
    return X, y


def _future_warnings(fn):
    """The value of fn and the texts of its FutureWarnings."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        value = fn()
    return value, [str(w.message) for w in record if issubclass(w.category, FutureWarning)]


@pytest.mark.parametrize("name", CONTROLS)
def test_the_defaults_of_the_three_fields_are_those_of_cpp(name):
    control = getattr(tsn, name)()
    assert control.tFDR == 0.1
    assert control.seed == -1
    assert control.verbose is (name not in ("TRexBiobankScreeningControl", "TRexSPCAControl"))
    if name == "TRexSPCAControl":
        assert control.M == 2


@pytest.mark.parametrize("name", CONTROLS + ["Lambda2PowerRuleControl"])
def test_a_control_takes_its_fields_as_keywords_and_copies(name):
    cls = getattr(tsn, name)
    if name == "Lambda2PowerRuleControl":
        control = cls(grid=[0.0, 1.0], knee_tolerance=0.0)
        assert (list(control.grid), control.knee_tolerance) == ([0.0, 1.0], 0.0)
    else:
        control = cls(tFDR=0.2, K=7, seed=42, verbose=False)
        assert (control.tFDR, control.K, control.seed, control.verbose) == (0.2, 7, 42, False)
        control.tFDR = 0.3                       # the fields stay writable
        assert control.tFDR == 0.3
    twin = copy.copy(control)
    deep = copy.deepcopy(control)
    assert type(twin) is cls and type(deep) is cls
    if name != "Lambda2PowerRuleControl":
        twin.seed = 1
        assert control.seed == 42                # an independent copy
    with pytest.raises(TypeError, match=f"{name}\\(\\) got an unexpected keyword argument 'foo'"):
        cls(foo=1)


def test_an_old_field_name_works_as_a_keyword_and_warns():
    control, texts = _future_warnings(lambda: tsn.TRexBiobankScreeningControl(target_FDR_trex=0.2))
    assert control.tFDR == 0.2
    assert texts == ["TRexBiobankScreeningControl.target_FDR_trex is deprecated. Use tFDR."]


def test_the_calls_of_1_0_3_warn_per_argument_and_select_as_the_calls_of_today():
    X, y = _data()

    def run(cls, *args, **kwargs):
        return cls(X.copy(order="F"), y.copy(), *args, **kwargs).select()

    cases = [
        (tsn.TRexSelector, tsn.TRexControl, "trex_control"),
        (tsn.TRexDASelector, tsn.TRexDAControl, "da_control"),
        (tsn.TRexGVSSelector, lambda **kw: tsn.TRexGVSControl(lambda2=1.0, **kw), "gvs_control"),
    ]
    for cls, make, keyword in cases:
        today = run(cls, make(K=5, tFDR=0.2, seed=3, verbose=False))
        assert np.asarray(today.selected_var).sum() > 0, keyword
        control = make(K=5)
        old, texts = _future_warnings(lambda: run(cls, 0.2, control, 3, False))
        assert texts == [f"The argument {f} is deprecated. Use {keyword}.{f}." for f in ("tFDR", "seed", "verbose")]
        assert np.array_equal(old.selected_var, today.selected_var), keyword
        assert (control.tFDR, control.seed, control.verbose) == (0.1, -1, True)   # the caller's control
        by_keyword, _ = _future_warnings(lambda: run(cls, tFDR=0.2, seed=3, verbose=False, **{keyword: make(K=5)}))
        assert np.array_equal(by_keyword.selected_var, today.selected_var), keyword

    screening_today = run(tsn.TRexScreeningSelector, tsn.TRexScreeningControl(K=5, seed=3, verbose=False))
    screening, texts = _future_warnings(lambda: run(tsn.TRexScreeningSelector, tsn.TRexScreeningControl(K=5), 3,
                                                    False))
    assert texts == ["The argument seed is deprecated. Use screening_control.seed.",
                     "The argument verbose is deprecated. Use screening_control.verbose."]
    assert np.array_equal(screening.selected_var, screening_today.selected_var)
    assert screening.estimated_FDR == screening_today.estimated_FDR


def test_the_power_rules_of_1_0_3_keep_their_seed_and_their_quiet_run():
    X, y = _data()
    rule_control = tsn.Lambda2PowerRuleControl(grid=[0.0, 1.0])
    control = tsn.TRexGVSControl(K=5)
    today = tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, tsn.TRexGVSControl(K=5, tFDR=0.2, seed=0, verbose=False),
                                       rule_control)
    old, texts = _future_warnings(lambda: tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, 0.2, control,
                                                                      grid=[0.0, 1.0]))
    assert texts == ["The argument tFDR is deprecated. Use gvs_control.tFDR.",
                     "The argument grid is deprecated. Use rule_control.grid."]
    assert old.seed == today.seed == 0           # the seed 0 of 1.0.3 when the call names none
    assert list(old.counts()) == list(today.counts())
    assert control.seed == -1                    # the caller's control


def test_a_power_rule_draws_one_seed_and_reports_it():
    # The one line per grid value under verbose is pinned in C++ and R: the output of C++ goes to the
    # stream of the process, which pytest does not capture in its order
    X, y = _data()
    rule_control = tsn.Lambda2PowerRuleControl(grid=[0.0, 1.0, 10.0])
    drawn = tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, tsn.TRexGVSControl(K=5, verbose=False), rule_control)
    assert drawn.seed >= 0
    again = tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, tsn.TRexGVSControl(K=5, seed=drawn.seed, verbose=False),
                                       rule_control)
    assert again.seed == drawn.seed
    assert [list(p.selected_indices) for p in again.probes] == [list(p.selected_indices) for p in drawn.probes]


def test_screening_does_not_use_the_target():
    X, y = _data()
    runs = [tsn.TRexScreeningSelector(X.copy(order="F"), y.copy(),
                                      tsn.TRexScreeningControl(K=5, tFDR=t, seed=7, verbose=False)).select()
            for t in (0.1, 0.5)]
    assert np.array_equal(runs[0].selected_var, runs[1].selected_var)
    assert runs[0].estimated_FDR == runs[1].estimated_FDR


def test_an_object_in_the_place_of_the_control_that_is_none_is_refused():
    X, y = _data()
    with pytest.raises(TypeError, match="TRexSPCASelector\\(\\) got a int in the place of spca_control"):
        tsn.TRexSPCASelector(X.copy(order="F"), 2, 0.2)
