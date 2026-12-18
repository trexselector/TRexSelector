"""The shape of the selectors: data and one control, the target, the seed and the output as fields of the
control. The defaults per class, the keyword constructor and the copy of the controls, the calls of 1.0.3
that run for one release, and the seed and the output of the power rules."""
import contextlib
import copy
import functools
import re
import signal
import sys
import threading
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


def test_a_derived_control_is_refused_with_its_selector():
    # By position, by keyword and in the order of 1.0.3, before any warning of that order
    X, y = _data()
    base = "TRexSelector() takes a TRexControl. A TRexGVSControl belongs to TRexGVSSelector."
    gvs = "TRexGVSSelector() takes a TRexGVSControl. A TRexSPCAControl belongs to TRexSPCASelector."
    screening = ("TRexScreeningSelector() takes a TRexScreeningControl. A TRexBiobankScreeningControl belongs to "
                 "TRexBiobankScreeningSelector.")
    rule = "gvs_lambda2_power_rule() takes a TRexGVSControl. A TRexSPCAControl belongs to TRexSPCASelector."
    cases = [
        (lambda: tsn.TRexSelector(X.copy(order="F"), y.copy(), tsn.TRexGVSControl()), base),
        (lambda: tsn.TRexSelector(X.copy(order="F"), y.copy(), trex_control=tsn.TRexGVSControl()), base),
        (lambda: tsn.TRexSelector(X.copy(order="F"), y.copy(), 0.2, tsn.TRexGVSControl()), base),
        (lambda: tsn.TRexGVSSelector(X.copy(order="F"), y.copy(), tsn.TRexSPCAControl()), gvs),
        (lambda: tsn.TRexGVSSelector(X.copy(order="F"), y.copy(), gvs_control=tsn.TRexSPCAControl()), gvs),
        (lambda: tsn.TRexScreeningSelector(X.copy(order="F"), y.copy(), tsn.TRexBiobankScreeningControl()),
         screening),
        (lambda: tsn.TRexScreeningSelector(X.copy(order="F"), y.copy(),
                                           screening_control=tsn.TRexBiobankScreeningControl()), screening),
        (lambda: tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, tsn.TRexSPCAControl()), rule),
        (lambda: tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, gvs_control=tsn.TRexSPCAControl()), rule),
    ]
    for call, text in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(TypeError) as error:
                call()
        assert str(error.value) == text


def test_a_subclass_of_a_control_counts_as_its_class_of_the_package():
    # A subclass that a user wrote adds no field of the library, so it passes where its class passes
    class StudyControl(tsn.TRexControl):
        pass

    class StudyGVSControl(tsn.TRexGVSControl):
        pass

    X, y = _data()

    def selected(control):
        return tsn.TRexSelector(X.copy(order="F"), y.copy(), control).select().selected_var.copy()

    np.testing.assert_array_equal(selected(StudyControl(K=5, seed=3, verbose=False)),
                                  selected(tsn.TRexControl(K=5, seed=3, verbose=False)))
    tsn.TRexGVSSelector(X.copy(order="F"), y.copy(), StudyGVSControl(K=5, seed=3, lambda2=1.0, verbose=False))
    with pytest.raises(TypeError) as error:
        tsn.TRexSelector(X.copy(order="F"), y.copy(), StudyGVSControl())
    assert str(error.value) == "TRexSelector() takes a TRexControl. A TRexGVSControl belongs to TRexGVSSelector."
    with pytest.raises(TypeError) as error:
        tsn.TRexGVSSelector(X.copy(order="F"), y.copy(), StudyControl())
    assert str(error.value) == ("TRexGVSSelector() got a StudyControl in the place of gvs_control. Use "
                                "TRexGVSSelector(<data>, gvs_control) with the fields of the control.")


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


class _Stream:
    """A sys.stdout of Python level, as a notebook has one. act(n) runs inside the n-th write() before the
    line is kept, after(n) behind it."""

    def __init__(self, act=None, after=None):
        self.act, self.after, self.calls, self.lines = act, after, 0, []

    def write(self, text):
        self.calls += 1
        if self.act is not None:
            self.act(self.calls)
        self.lines.append(text)
        if self.after is not None:
            self.after(self.calls)
        return len(text)

    def flush(self):
        pass


def _verbose_run(stream, monkeypatch):
    """A verbose run of the base selector with ``stream`` as sys.stdout. Returns the selection."""
    X, y = _data()
    monkeypatch.setattr(sys, "stdout", stream)
    selector = tsn.TRexSelector(X.copy(order="F"), y.copy(), tsn.TRexControl(K=5, seed=3, verbose=True))
    return selector.select().selected_var.copy()


@pytest.fixture
def interrupt_handler():
    """Python's handler of SIGINT for the time of a test. A process that starts with the signal ignored, a
    background job of a shell for example, has none, and no KeyboardInterrupt would rise."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def test_an_interrupt_inside_the_write_of_a_line_rises_when_the_call_ends(monkeypatch, interrupt_handler):
    # The handler of SIGINT runs inside write() and raises there. The receiver keeps the KeyboardInterrupt,
    # the later lines are written, and the call ends with it
    quiet = _Stream()
    _verbose_run(quiet, monkeypatch)
    assert quiet.calls > 4

    def interrupt(call):
        if call == 3:
            signal.raise_signal(signal.SIGINT)

    stream = _Stream(interrupt)
    with pytest.raises(KeyboardInterrupt):
        _verbose_run(stream, monkeypatch)
    assert stream.calls == quiet.calls
    assert stream.lines == quiet.lines[:2] + quiet.lines[3:]


def _signal_behind_the_first_line(number):
    """A stream and a thread: the thread raises the signal once the first line is written. Under
    _no_forced_thread_switch() it runs only while the library runs or behind its call."""
    written = threading.Event()

    def mark(call):
        if call == 1:
            written.set()

    def send():
        written.wait(30)
        signal.raise_signal(number)

    return _Stream(after=mark), threading.Thread(target=send)


@contextlib.contextmanager
def _no_forced_thread_switch():
    """The calling thread keeps the GIL until it gives it up, which it does while the library runs. So a
    second thread never runs inside a write() of the calling thread."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(30.0)
    try:
        yield
    finally:
        sys.setswitchinterval(interval)


def test_an_interrupt_while_the_library_runs_rises_when_the_call_ends(monkeypatch, interrupt_handler):
    # The signal waits when the next line comes. The receiver handles it before the write, so no line is
    # lost, and the KeyboardInterrupt rises when the call ends
    quiet = _Stream()
    _verbose_run(quiet, monkeypatch)
    stream, sender = _signal_behind_the_first_line(signal.SIGINT)
    with _no_forced_thread_switch(), pytest.raises(KeyboardInterrupt):
        sender.start()
        _verbose_run(stream, monkeypatch)
        sender.join(30)
        for _ in range(1000):
            pass
    sender.join(30)
    assert stream.lines == quiet.lines


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="the platform has no SIGALRM")
def test_the_exception_of_any_signal_handler_rises_when_the_call_ends(monkeypatch):
    # A timeout by SIGALRM whose handler raises: kept at the next line as the interrupt is
    def timeout(number, frame):
        raise TimeoutError("the timeout of the test")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        stream, sender = _signal_behind_the_first_line(signal.SIGALRM)
        with _no_forced_thread_switch(), pytest.raises(TimeoutError, match="the timeout of the test"):
            sender.start()
            _verbose_run(stream, monkeypatch)
            sender.join(30)
            for _ in range(1000):
                pass
        sender.join(30)
    finally:
        signal.signal(signal.SIGALRM, previous)


def _timeout(number, frame):
    raise TimeoutError("the timeout of the test")


class _TimeoutHandler:
    """A handler of a signal that is a method, and one that is an object with __call__."""

    def method(self, number, frame):
        raise TimeoutError("the timeout of the test")

    def __call__(self, number, frame):
        raise TimeoutError("the timeout of the test")


_HANDLERS = {
    "a function": _timeout,
    "a bound method": _TimeoutHandler().method,
    "an object with __call__": _TimeoutHandler(),
    "a partial": functools.partial(lambda prefix, number, frame: _timeout(number, frame), "bound"),
}


@contextlib.contextmanager
def _alarm_handler(handler):
    previous = signal.signal(signal.SIGALRM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="the platform has no SIGALRM")
@pytest.mark.parametrize("kind", list(_HANDLERS))
def test_a_timeout_inside_the_write_of_a_line_rises_when_the_call_ends(monkeypatch, kind):
    # The handler of SIGALRM runs inside write() and raises an Exception there, which a failing write does as
    # well. Its traceback holds a frame of the handler, so the receiver keeps it, and the run goes on
    quiet = _Stream()
    _verbose_run(quiet, monkeypatch)

    def alarm(call):
        if call == 3:
            signal.raise_signal(signal.SIGALRM)

    with _alarm_handler(_HANDLERS[kind]):
        stream = _Stream(alarm)
        with pytest.raises(TimeoutError, match="the timeout of the test"):
            _verbose_run(stream, monkeypatch)
        assert stream.calls == quiet.calls
        assert stream.lines == quiet.lines[:2] + quiet.lines[3:]

        # With the handler installed, a write that fails with the same class is still a failing write
        def fail(call):
            if call == 3:
                raise TimeoutError("a write that fails")

        failing = _Stream(fail)
        _verbose_run(failing, monkeypatch)
        assert failing.lines == quiet.lines[:2] + quiet.lines[3:]


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="the platform has no SIGALRM")
def test_an_interrupt_behind_a_kept_exception_takes_its_place(monkeypatch, interrupt_handler):
    # A timeout is kept at line 2 and the run goes on. The interrupt at line 4 ends the call, and the timeout
    # is its context, so the traceback shows both, as two signals do in plain Python
    def signals(first, second):
        def act(call):
            if call == 2:
                signal.raise_signal(first)
            if call == 4:
                signal.raise_signal(second)
        return _Stream(act)

    with _alarm_handler(_timeout):
        with pytest.raises(KeyboardInterrupt) as error:
            _verbose_run(signals(signal.SIGALRM, signal.SIGINT), monkeypatch)
        context = error.value.__context__
        assert isinstance(context, TimeoutError) and str(context) == "the timeout of the test"
        assert context.__traceback__ is not None
        # The other order: the interrupt stays, and the later timeout is dropped as before
        with pytest.raises(KeyboardInterrupt) as error:
            _verbose_run(signals(signal.SIGINT, signal.SIGALRM), monkeypatch)
        assert error.value.__context__ is None
        # Of two timeouts the first one stays
        with pytest.raises(TimeoutError) as error:
            _verbose_run(signals(signal.SIGALRM, signal.SIGALRM), monkeypatch)
        assert error.value.__context__ is None
    # Nothing is left for the next call
    _verbose_run(_Stream(), monkeypatch)


def _solver_data(seed, n=40, p=6):
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.standard_normal((n, p)))
    D = np.asfortranarray(rng.standard_normal((n, p)))
    return X, D, X[:, 0] * 3.0 - X[:, 1] * 2.0 + rng.standard_normal(n) * 0.5


def _interrupt_at_line(number):
    def interrupt(call):
        if call == number:
            signal.raise_signal(signal.SIGINT)
    return _Stream(interrupt)


def test_a_refused_load_of_a_solver_ends_with_the_exception_kept_at_its_first_line(tmp_path, monkeypatch,
                                                                                    interrupt_handler):
    # load() checks a copy of the saved state first, and a verbose state prints from that copy. An interrupt
    # at that line ends this call, also when the call refuses, and it does not wait for the next call
    from trexselector.tsolvers.ad import TSolverOptions
    from trexselector.tsolvers.ad.lars_based import TSolverLARS

    filename = str(tmp_path / "saved.bin")
    monkeypatch.setattr(sys, "stdout", _Stream())
    Xa, Da, y = _solver_data(7)
    saver = TSolverLARS(Xa, Da, y, TSolverOptions(verbose=True))
    saver.execute_step(2)
    saver.save(filename)
    Xb, Db, _ = _solver_data(8)
    writer = TSolverLARS(Xb, Db, y)   # a writer on other data refuses the state
    stream = _interrupt_at_line(1)
    monkeypatch.setattr(sys, "stdout", stream)
    with pytest.raises(KeyboardInterrupt):
        writer.load(filename)
    assert stream.calls == 1
    # Without the signal the call ends with its refusal, and no exception is left behind either way
    monkeypatch.setattr(sys, "stdout", _Stream())
    with pytest.raises(RuntimeError, match="built on other data or with other options"):
        writer.load(filename)
    _verbose_run(_Stream(), monkeypatch)


def test_reconnect_hands_its_views_over_before_a_kept_exception_ends_the_call(tmp_path, monkeypatch,
                                                                               interrupt_handler):
    # A verbose solver prints the line of reconnect(). An interrupt at that line ends the call after the solver
    # is bound to the new arrays, and the wrapper has them too: a later load() keeps the solver on them
    from trexselector.tsolvers.ad import TSolverOptions
    from trexselector.tsolvers.ad.lars_based import TSolverLARS

    filename = str(tmp_path / "state.bin")
    X1, D1, y = _solver_data(7)
    X2, D2, _ = _solver_data(8)

    def path(stream):
        """The path of a solver built on X1, D1 behind save() and load(), with a reconnect() to X2, D2 in
        front of them when a stream for its line is given."""
        monkeypatch.setattr(sys, "stdout", _Stream())
        solver = TSolverLARS(X1, D1, y, TSolverOptions(normalize=False, intercept=False, verbose=True))
        if stream is not None:
            monkeypatch.setattr(sys, "stdout", stream)
            if stream.act is None:
                solver.reconnect(X2, D2)
            else:
                with pytest.raises(KeyboardInterrupt):
                    solver.reconnect(X2, D2)
            assert stream.calls == 1
            monkeypatch.setattr(sys, "stdout", _Stream())
        solver.save(filename)
        solver.load(filename)
        solver.execute_step(4)
        return solver.get_beta_path()

    reconnected = path(_Stream())
    assert not np.array_equal(reconnected, path(None))
    assert np.array_equal(path(_interrupt_at_line(1)), reconnected)


def test_a_failing_write_drops_the_line_and_the_run_goes_on(monkeypatch):
    X, y = _data()
    quiet = tsn.TRexSelector(X.copy(order="F"), y.copy(), tsn.TRexControl(K=5, seed=3, verbose=False))
    expected = quiet.select().selected_var.copy()

    def fail(call):
        if call == 2:
            raise ValueError("I/O operation on closed file")

    stream = _Stream(fail)
    np.testing.assert_array_equal(_verbose_run(stream, monkeypatch), expected)
    assert stream.calls == len(stream.lines) + 1
    # Without a sys.stdout the lines are dropped
    monkeypatch.setattr(sys, "stdout", None)
    selector = tsn.TRexSelector(X.copy(order="F"), y.copy(), tsn.TRexControl(K=5, seed=3, verbose=True))
    np.testing.assert_array_equal(selector.select().selected_var, expected)


def _lines(capsys, run):
    run()
    return capsys.readouterr().out.splitlines()


def test_no_progress_line_has_an_empty_line_behind_it_but_the_end_of_a_phase(capsys):
    # The base selector and T-Rex+GVS: an empty line only behind the L-loop, the T-loop and the last line
    X, y = _data()
    runs = [lambda: tsn.TRexSelector(X.copy(order="F"), y.copy(), tsn.TRexControl(K=5, seed=3)).select(),
            lambda: tsn.TRexGVSSelector(X.copy(order="F"), y.copy(),
                                        tsn.TRexGVSControl(K=5, seed=3, lambda2=1.0)).select()]
    for run in runs:
        lines = _lines(capsys, run)
        assert len(lines) > 4
        for before, line in zip(lines, lines[1:]):
            assert line or "converged" in before or "Denormalizing" in before, before


@pytest.mark.parametrize("method", ["TREX", "TREX_DA_AR1", "TREX_DA_EQUI", "TREX_DA_BLOCK_EQUI", "TREX_DA_NN"])
def test_the_screening_lines_are_ascii(capsys, method):
    # A stream that cannot encode a line would lose it, so the lines hold no symbol beyond ASCII
    X, y = _data()
    control = tsn.TRexScreeningControl(K=5, seed=3, screening_method=getattr(tsn.ScreeningMethod, method))
    lines = _lines(capsys, lambda: tsn.TRexScreeningSelector(X.copy(order="F"), y.copy(), control).select())
    assert len(lines) >= 2
    assert all(line and line.isascii() for line in lines)


def test_the_biobank_block_prints_its_estimates_with_four_digits(capsys):
    X, y = _data()
    Y = np.asfortranarray(np.column_stack([y, -y]))
    control = tsn.TRexBiobankScreeningControl(K=5, R_boot=100, seed=3, verbose=True)
    lines = _lines(capsys, lambda: tsn.TRexBiobankScreeningSelector(X.copy(order="F"), Y, control)
                   .select())
    assert all(line.isascii() for line in lines)
    for start in (" Est. FDR: ", "  alpha_hat (ordinary): ", "  alpha_hat_C (bootstrap): "):
        numbers = [line[len(start):] for line in lines if line.startswith(start)]
        assert len(numbers) == 2, start
        assert all(re.fullmatch(r"[0-9]+\.[0-9]{4}", number) for number in numbers), numbers


@pytest.mark.parametrize("name", ["TRexSelector", "TRexDASelector", "TRexGVSSelector", "TRexScreeningSelector"])
def test_the_numbers_of_a_result_are_zero_before_select(name):
    X, y = _data()
    # Use the heap first, so that a field without a value would not meet fresh zero pages by luck
    filler = [np.full(4096, 7.0) for _ in range(64)]
    del filler
    control = getattr(tsn, name.removesuffix("Selector") + "Control")(K=5, verbose=False)
    result = getattr(tsn, name)(X.copy(order="F"), y.copy(), control).get_result()
    assert (result.T_stop, result.T_star, result.num_dummies, result.dummy_multiplier_L) == (0, 0, 0, 0)
    assert result.v_thresh == 0.0
    # The mean and the standard error of the FDP estimate are "not computed" before a run
    assert np.isnan(result.mean_FDP_hat) and np.isnan(result.sd_FDP_hat)


@pytest.mark.parametrize("tol", [0.0, -1e-6, float("nan"), float("inf")])
def test_the_tolerance_of_a_selector_is_positive_and_finite(tol):
    X, y = _data()
    control = tsn.TRexControl(K=5, verbose=False)
    control.solver_params.tol = tol
    with pytest.raises(ValueError, match="^TRexSelector: tol must be positive and finite. Got: "):
        tsn.TRexSelector(X.copy(order="F"), y.copy(), control)


def test_a_nan_is_refused_where_a_range_is_checked():
    X, y = _data()
    nan = float("nan")
    with pytest.raises(ValueError, match="opt_thresh must be in"):
        tsn.TRexSelector(X.copy(order="F"), y.copy(), tsn.TRexControl(K=5, opt_thresh=nan, verbose=False))
    control = tsn.TRexControl(K=5, verbose=False)
    control.solver_params.lambda2 = nan
    with pytest.raises(ValueError, match="lambda2 must be"):
        tsn.TRexSelector(X.copy(order="F"), y.copy(), control)
    control = tsn.TRexControl(K=5, verbose=False)
    control.solver_params.rho_afs = nan
    with pytest.raises(ValueError, match="rho_afs must be"):
        tsn.TRexSelector(X.copy(order="F"), y.copy(), control)
