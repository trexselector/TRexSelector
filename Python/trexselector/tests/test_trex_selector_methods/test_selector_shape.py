"""The shape of the selectors: data and one control, the target, the seed and the output as fields of the
control. The defaults per class, the keyword constructor and the copy of the controls, the calls of 1.0.3
that run for one release, and the seed and the output of the power rules."""
import copy
import re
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

    # The order of 1.0.3: the derived selectors had the base control trex_control in front of the seed
    cases = [
        (tsn.TRexSelector, tsn.TRexControl, "trex_control", ()),
        (tsn.TRexDASelector, tsn.TRexDAControl, "da_control", (None,)),
        (tsn.TRexGVSSelector, lambda **kw: tsn.TRexGVSControl(lambda2=1.0, **kw), "gvs_control", (None,)),
    ]
    expected = [f"The argument {f} is deprecated. Use {{}}.{f}." for f in ("tFDR", "seed", "verbose")]
    for cls, make, keyword, base in cases:
        today = run(cls, make(K=5, tFDR=0.2, seed=3, verbose=False))
        assert np.asarray(today.selected_var).sum() > 0, keyword
        control = make(K=5)
        old, texts = _future_warnings(lambda: run(cls, 0.2, control, *base, 3, False))
        assert texts == [text.format(keyword) for text in expected]
        assert np.array_equal(old.selected_var, today.selected_var), keyword
        assert (control.tFDR, control.seed, control.verbose) == (0.1, -1, True)   # the caller's control
        by_keyword, texts = _future_warnings(lambda: run(cls, tFDR=0.2, seed=3, verbose=False,
                                                         **{keyword: make(K=5)}))
        assert texts == [text.format(keyword) for text in expected]
        assert np.array_equal(by_keyword.selected_var, today.selected_var), keyword

    screening_today = run(tsn.TRexScreeningSelector, tsn.TRexScreeningControl(K=5, seed=3, verbose=False))
    screening, texts = _future_warnings(lambda: run(tsn.TRexScreeningSelector, tsn.TRexScreeningControl(K=5), None,
                                                    3, False))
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
    with pytest.raises(TypeError, match="TRexSPCASelector\\(\\) got an int in the place of spca_control"):
        tsn.TRexSPCASelector(X.copy(order="F"), 2, 0.2)



def test_the_base_control_of_1_0_3_has_its_place():
    X, y = _data()

    def run(*args, **kwargs):
        return tsn.TRexDASelector(X.copy(order="F"), y.copy(), *args, **kwargs)

    gone = re.escape("The argument trex_control of TRexDASelector() is gone. Use the fields of da_control")
    with pytest.raises(TypeError, match=gone):
        _future_warnings(lambda: run(0.2, tsn.TRexDAControl(K=5), tsn.TRexControl(), 3, False))
    with pytest.raises(TypeError, match=gone):
        run(tsn.TRexDAControl(K=5), trex_control=tsn.TRexControl())
    # None, the default of 1.0.3, passes in silence, by position and by keyword
    _, texts = _future_warnings(lambda: run(tsn.TRexDAControl(K=5), trex_control=None))
    assert texts == []
    with pytest.raises(TypeError, match="takes 8 positional arguments in the order of 1.0.3, but 9 were given"):
        _future_warnings(lambda: run(0.2, tsn.TRexDAControl(K=5), None, 3, False, 1))


def test_the_tikhonov_calls_of_1_0_3_select_as_the_calls_of_today():
    X, y = _data()
    groups = [j // 3 for j in range(12)]

    def control(**kw):
        return tsn.TRexTikhonovControl(K=5, penalty_structure=tsn.TikhonovPenaltyStructure.GROUP_CENTERING,
                                       prior_groups=groups, lambda2=1.0, **kw)

    today = tsn.TRexTikhonovSelector(X.copy(order="F"), y.copy(), control(tFDR=0.2, seed=3, verbose=False)).select()
    assert np.asarray(today.selected_var).sum() > 0
    old, texts = _future_warnings(lambda: tsn.TRexTikhonovSelector(X.copy(order="F"), y.copy(), 0.2, control(), None,
                                                                   3, False).select())
    assert len(texts) == 3
    assert np.array_equal(old.selected_var, today.selected_var)

    rule_control = tsn.Lambda2PowerRuleControl(grid=[0.0, 1.0])
    rule_today = tsn.tikhonov_lambda2_power_rule(X.copy(order="F"), y, control(tFDR=0.2, seed=0, verbose=False),
                                                 rule_control)
    rule_old, texts = _future_warnings(lambda: tsn.tikhonov_lambda2_power_rule(X.copy(order="F"), y, 0.2, control(),
                                                                               None, 0, [0.0, 1.0]))
    assert texts == ["The argument tFDR is deprecated. Use tikhonov_control.tFDR.",
                     "The argument seed is deprecated. Use tikhonov_control.seed.",
                     "The argument grid is deprecated. Use rule_control.grid."]
    assert rule_old.seed == rule_today.seed == 0
    assert list(rule_old.counts()) == list(rule_today.counts())


def test_a_power_rule_with_an_argument_of_1_0_3_keeps_the_seed_of_its_control():
    X, y = _data()
    control, texts = _future_warnings(lambda: tsn.gvs_lambda2_power_rule(
        X.copy(order="F"), y, tsn.TRexGVSControl(K=5, seed=42, verbose=False), grid=[0.0, 1.0]))
    assert control.seed == 42
    assert texts == ["The argument grid is deprecated. Use rule_control.grid."]
    rule_control = tsn.Lambda2PowerRuleControl(grid=[0.0, 1.0])
    with pytest.raises(TypeError, match="got multiple values for argument 'rule_control'"):
        tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, tsn.TRexGVSControl(K=5), rule_control,
                                   rule_control=rule_control)


def test_a_control_of_another_class_is_refused_with_the_text_of_the_package():
    X, y = _data()
    with pytest.raises(TypeError) as error:
        tsn.TRexDASelector(X.copy(order="F"), y.copy(), tsn.TRexGVSControl())
    assert str(error.value) == ("TRexDASelector() got a TRexGVSControl in the place of da_control. "
                                "Use TRexDASelector(<data>, da_control) with the fields of the control.")
    with pytest.raises(TypeError, match="unexpected keyword argument 'M'"):
        tsn.TRexSelector(X.copy(order="F"), y.copy(), M=2)


@pytest.mark.parametrize("name", CONTROLS + ["Lambda2PowerRuleControl"])
def test_the_keyword_constructor_lists_the_fields(name):
    cls = getattr(tsn, name)
    listed = cls.__init__.__doc__.split("Fields: ")[1].split(".")[0].split(", ")
    assert listed and all(listed), name
    control = cls()
    for field in listed:                         # each listed name is a field of the control
        setattr(control, field, getattr(control, field))
    if name == "Lambda2PowerRuleControl":
        assert listed == ["grid", "knee_tolerance"]


def test_the_keyword_constructor_refuses_a_field_given_twice():
    doc = tsn.TRexDAControl.__init__.__doc__
    assert "da_method" in doc and "tFDR" in doc and "seed" in doc
    assert "cor_coef" not in doc                 # an old name is no field
    with pytest.warns(FutureWarning), pytest.raises(TypeError) as error:
        tsn.TRexBiobankScreeningControl(target_FDR_trex=0.2, tFDR=0.3)
    assert str(error.value) == "TRexBiobankScreeningControl() got the field 'tFDR' and its old name 'target_FDR_trex'"


def test_tik_control_marks_a_call_of_1_0_3_of_the_tikhonov_rule():
    X, y = _data()
    groups = [j // 3 for j in range(12)]
    control = tsn.TRexTikhonovControl(K=5, penalty_structure=tsn.TikhonovPenaltyStructure.GROUP_CENTERING,
                                      prior_groups=groups)
    rule_control = tsn.Lambda2PowerRuleControl(grid=[0.0, 1.0])
    old, texts = _future_warnings(lambda: tsn.tikhonov_lambda2_power_rule(X.copy(order="F"), y, tik_control=control,
                                                                           rule_control=rule_control))
    assert texts == ["The argument tik_control is deprecated. Use tikhonov_control."]
    assert old.seed == 0                         # the seed 0 of 1.0.3, and quiet, as in R
    assert control.seed == -1 and control.verbose  # the caller's control
    with pytest.raises(TypeError, match="got the argument 'tikhonov_control' and its old name 'tik_control'"):
        tsn.tikhonov_lambda2_power_rule(X.copy(order="F"), y, tikhonov_control=control, tik_control=control)


def test_texts_of_a_rule_control_and_of_a_value_in_the_place_of_the_base_control():
    X, y = _data()
    with pytest.raises(TypeError) as error:
        tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, tsn.Lambda2PowerRuleControl())
    assert str(error.value) == ("gvs_lambda2_power_rule() got a Lambda2PowerRuleControl in the place of gvs_control. "
                                "Use gvs_lambda2_power_rule(<data>, gvs_control) with the fields of the control.")
    with pytest.raises(TypeError) as error:
        _future_warnings(lambda: tsn.TRexDASelector(X.copy(order="F"), y.copy(), 0.3, tsn.TRexDAControl(K=5), 11))
    assert str(error.value) == ("TRexDASelector() got an int in the place of trex_control, the base control of 1.0.3, "
                                "in the order TRexDASelector(X, y, tFDR, da_control, trex_control, seed, verbose). "
                                "Pass None there, or pass the arguments by keyword.")


def test_a_control_of_a_derived_selector_is_refused_with_its_selector():
    X, y = _data()
    cases = [
        (lambda: tsn.TRexSelector(X.copy(order="F"), y.copy(), tsn.TRexGVSControl()),
         "TRexSelector() takes a TRexControl. A TRexGVSControl belongs to TRexGVSSelector."),
        (lambda: tsn.TRexGVSSelector(X.copy(order="F"), y.copy(), tsn.TRexSPCAControl()),
         "TRexGVSSelector() takes a TRexGVSControl. A TRexSPCAControl belongs to TRexSPCASelector."),
        (lambda: tsn.TRexScreeningSelector(X.copy(order="F"), y.copy(), tsn.TRexBiobankScreeningControl()),
         "TRexScreeningSelector() takes a TRexScreeningControl. A TRexBiobankScreeningControl belongs to "
         "TRexBiobankScreeningSelector."),
        (lambda: tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, tsn.TRexSPCAControl()),
         "gvs_lambda2_power_rule() takes a TRexGVSControl. A TRexSPCAControl belongs to TRexSPCASelector."),
    ]
    for call, text in cases:
        with pytest.raises(TypeError) as error:
            call()
        assert str(error.value) == text


def test_the_progress_lines_reach_sys_stdout_in_their_order(capsys):
    # The library writes its progress lines through sys.stdout, so a notebook shows them, print() keeps its
    # order with them, and pytest captures them
    X, y = _data()
    print("before")
    tsn.TRexSelector(X.copy(order="F"), y.copy(), tsn.TRexControl(K=5, seed=3, verbose=True)).select()
    print("after")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "before" and lines[-1] == "after"
    assert any(line.startswith("[T-Rex Selector] L-loop") for line in lines)


def test_a_power_rule_prints_one_line_per_grid_point(capsys):
    X, y = _data()
    tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, tsn.TRexGVSControl(K=5, seed=3),
                               tsn.Lambda2PowerRuleControl(grid=[0.0, 1.0, 10.0]))
    lines = [line for line in capsys.readouterr().out.splitlines() if line]
    assert len(lines) == 3
    assert all(line.startswith("[lambda2 power rule] grid point ") for line in lines)
