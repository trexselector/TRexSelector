"""The results of the selectors: their fields, their printed form, their pickling and the state of a selector."""
import contextlib
import copy
import math
import pickle
import subprocess
import sys
import threading

import numpy as np
import pytest

import trexselector as tsn
from trexselector import _printing

sparse = pytest.importorskip("scipy.sparse")

N, P = 60, 12


def _data(seed=5):
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.standard_normal((N, P)))
    y = X[:, 0] * 3.0 - X[:, 1] * 2.0 + X[:, 2] + rng.standard_normal(N) * 0.5
    return X, y


def _quiet(control_class, **fields):
    return control_class(K=5, seed=3, verbose=False, **fields)


def _tikhonov_control(**fields):
    return _quiet(tsn.TRexTikhonovControl, tikhonov_K=sparse.identity(P, format="csc"), **fields)


# One selector of each class of the family, on data of its own
FAMILY = {
    "TRexSelector": lambda X, y: tsn.TRexSelector(X, y, _quiet(tsn.TRexControl)),
    "TRexDASelector": lambda X, y: tsn.TRexDASelector(X, y, _quiet(tsn.TRexDAControl)),
    "TRexGVSSelector": lambda X, y: tsn.TRexGVSSelector(X, y, _quiet(tsn.TRexGVSControl)),
    "TRexScreeningSelector": lambda X, y: tsn.TRexScreeningSelector(X, y, _quiet(tsn.TRexScreeningControl)),
    "TRexTikhonovSelector": lambda X, y: tsn.TRexTikhonovSelector(X, y, _tikhonov_control()),
}


def _same(a, b):
    """Equality of two fields: arrays with their type and shape, lists entry by entry, records field by field."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, z) for x, z in zip(a, b))
    if type(a).__name__ in _printing.RECORD_CLASSES:
        return all(_same(getattr(a, name), getattr(b, name)) for name in _printing.record_fields(type(a)))
    if isinstance(a, float):
        return a == b or (a != a and b != b)
    return a == b


def _records(seen, record):
    """A record and the records that its fields hold, by class."""
    seen.setdefault(type(record).__name__, record)
    for name in _printing.record_fields(type(record)):
        value = getattr(record, name)
        for item in value if isinstance(value, list) else [value]:
            if type(item).__name__ in _printing.RECORD_CLASSES:
                _records(seen, item)
    return seen


@pytest.fixture(scope="module")
def records():
    """One record of each of the fourteen result and record classes, from short runs."""
    X, y = _data()
    seen = {}
    for make in FAMILY.values():
        _records(seen, make(X.copy(order="F"), y).select())
    spca = tsn.TRexSPCASelector(X.copy(order="F"), tsn.TRexSPCAControl(M=2, K=3, seed=3, max_dummy_multiplier=2))
    _records(seen, spca.select())
    Y = np.asfortranarray(np.column_stack([y, X[:, 3] * 2.0 + y]))
    biobank = tsn.TRexBiobankScreeningSelector(X.copy(order="F"), Y, _quiet(tsn.TRexBiobankScreeningControl))
    per_phenotype = biobank.select()
    _records(seen, per_phenotype[0])
    _records(seen, biobank.get_statistics(per_phenotype))
    rule = tsn.Lambda2PowerRuleControl(grid=[0.0, 1.0])
    _records(seen, tsn.gvs_lambda2_power_rule(X.copy(order="F"), y, _quiet(tsn.TRexGVSControl), rule))
    return seen


def test_the_runs_of_the_tests_give_one_record_of_every_class(records):
    assert sorted(records) == sorted(_printing.RECORD_CLASSES)


@pytest.mark.parametrize("name", list(FAMILY))
def test_a_result_holds_the_indices_of_its_selection(name):
    X, y = _data()
    selector = FAMILY[name](X.copy(order="F"), y)
    before = selector.get_result()
    assert before.selected_indices == [] and before.selected_var.size == 0
    returned = selector.select()
    expected = [int(index) for index in np.flatnonzero(returned.selected_var)]
    assert len(expected) > 0
    assert returned.selected_indices == expected
    assert selector.get_result().selected_indices == expected
    assert selector.selected_indices == expected
    # The fields of the base result come first, in the order of the C++ structure
    assert _printing.record_fields(type(returned))[:3] == ["selected_var", "selected_indices", "v_thresh"]


@pytest.mark.parametrize("name", sorted(_printing.RECORD_CLASSES))
def test_a_record_survives_pickling_field_by_field(records, name):
    record = records[name]
    fields = _printing.record_fields(type(record))
    assert fields, name
    for back in (pickle.loads(pickle.dumps(record)), copy.deepcopy(record), copy.copy(record)):
        assert type(back) is type(record)
        for field in fields:
            assert _same(getattr(back, field), getattr(record, field)), f"{name}.{field}"
    # The state is the tuple of the fields, so another number of fields is refused
    function, arguments, state = record.__reduce_ex__(pickle.HIGHEST_PROTOCOL)[:3]
    assert isinstance(state, tuple) and len(state) == len(fields)
    with pytest.raises(RuntimeError, match="another number of fields"):
        type(record).__new__(type(record)).__setstate__(state[:-1])


# The fields of TRexResult in the order of the C++ structure, with which its four derived results start
BASE_FIELDS = ["selected_var", "selected_indices", "v_thresh", "R_mat", "T_stop", "T_star", "num_dummies",
               "dummy_multiplier_L", "FDP_hat_mat", "Phi_mat", "Phi_prime", "voting_grid", "mean_FDP_hat",
               "sd_FDP_hat"]


@pytest.mark.parametrize("name", ["TRexResult", "TRexDAResult", "TRexGVSResult", "TRexScreeningResult",
                                  "TRexTikhonovResult"])
def test_the_base_fields_end_with_the_two_numbers_of_the_FDP_estimate_and_a_pickle_keeps_them(records, name):
    """The mean and the standard error of the FDP estimate close the base fields, in the print and in the
    state of the pickle, and a pickle or a copy gives them back as they were, a NaN as a NaN."""
    record = records[name]
    assert _printing.record_fields(type(record))[:len(BASE_FIELDS)] == BASE_FIELDS
    numbers = (record.mean_FDP_hat, record.sd_FDP_hat)
    state = record.__reduce_ex__(pickle.HIGHEST_PROTOCOL)[2]
    assert _same(state[len(BASE_FIELDS) - 2:len(BASE_FIELDS)], numbers)
    for back in (pickle.loads(pickle.dumps(record)), copy.deepcopy(record), copy.copy(record)):
        assert _same((back.mean_FDP_hat, back.sd_FDP_hat), numbers)
    # T-Rex+Screening computes no such numbers. The other four selectors give finite ones after every run
    if name == "TRexScreeningResult":
        assert all(math.isnan(number) for number in numbers)
    else:
        assert all(math.isfinite(number) for number in numbers)
        assert 0.0 <= record.mean_FDP_hat <= 1.0 and record.sd_FDP_hat >= 0.0


def test_the_two_old_pickle_protocols_end_no_process():
    """pybind11 builds a bound object by the route of protocol 2 and higher. The package sends the protocols 0
    and 1 that route, where they ended the process. The calls run in a process of their own."""
    code = """
import pickle
import numpy as np
import trexselector as tsn

rng = np.random.default_rng(1)
X = np.asfortranarray(rng.standard_normal((30, 6)))
control = tsn.TRexControl(K=3, seed=1, verbose=False)
result = tsn.TRexSelector(X, 3.0 * X[:, 0], control).select()
for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
    back = pickle.loads(pickle.dumps(result, protocol=protocol))
    assert list(back.selected_indices) == list(result.selected_indices), protocol
    assert back.T_stop == result.T_stop and back.v_thresh == result.v_thresh, protocol
    assert pickle.loads(pickle.dumps(tsn.ScalingMode.ZSCORE, protocol=protocol)) == tsn.ScalingMode.ZSCORE
    try:
        pickle.dumps(control, protocol=protocol)       # a class without pickling
    except TypeError as error:
        assert "cannot pickle" in str(error), error
    else:
        raise AssertionError(f"a control pickled under protocol {protocol}")
print("every protocol ran")
"""
    run = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-600:]
    assert run.stdout.strip() == "every protocol ran"


def test_a_pickled_result_does_not_share_memory_with_its_origin(records):
    result = records["TRexResult"]
    back = pickle.loads(pickle.dumps(result))
    assert not np.shares_memory(back.Phi_mat, result.Phi_mat)
    assert back.Phi_mat.flags.owndata or back.Phi_mat.base is not None


@pytest.mark.parametrize("name", sorted(_printing.RECORD_CLASSES))
def test_a_record_prints_its_class_and_one_line_per_field(records, name):
    record = records[name]
    fields = _printing.record_fields(type(record))
    lines = repr(record).splitlines()
    assert lines[0] == f"<{name}>"
    assert [line.split()[0] for line in lines[1:]] == fields
    width = max(len(field) for field in fields)
    assert all(line.startswith("  ") and line[2 + width:2 + width + 2] == "  " for line in lines[1:])
    # An old name of a field, which stays for one release, is no field: reading the print warns about nothing
    assert all("Deprecated" not in (getattr(type(record), field).__doc__ or "") for field in fields)


def test_the_print_of_a_result_shows_numbers_shapes_and_first_entries(records):
    result = records["TRexResult"]
    lines = dict(line.split(None, 1) for line in repr(result).splitlines()[1:])
    assert lines["T_stop"] == str(result.T_stop)
    assert lines["v_thresh"] == format(result.v_thresh, ".4g")
    rows, columns = result.Phi_mat.shape
    assert lines["Phi_mat"] == f"float64 [{rows} x {columns}]"
    assert lines["selected_var"].startswith(f"int32 [{P}] ")
    assert lines["selected_indices"].startswith(f"list [{len(result.selected_indices)}] ")
    gvs = dict(line.split(None, 1) for line in repr(records["TRexGVSResult"]).splitlines()[1:])
    assert gvs["lambda2_cv_diagnostics"] == "<Lambda2CVDiagnostics>"
    assert gvs["gvs_type"] == records["TRexGVSResult"].gvs_type.name


WAITING = "Not run yet: call select()."
SPENT = "No selection, and this selector can no longer run. Construct a new one."


@pytest.mark.parametrize("name", list(FAMILY))
def test_can_select_tells_whether_a_selector_can_still_run_and_the_print_reads_it(name):
    X, y = _data()
    selector = FAMILY[name](X.copy(order="F"), y)
    label = _printing.SELECTOR_LABELS[name]
    target = "" if name == "TRexScreeningSelector" else ", tFDR = 0.1"
    header = f"<{name}> {label}, n = {N}, p = {P}{target}"
    assert selector.can_select() is True
    assert repr(selector).splitlines() == [header, WAITING]
    selector.select()
    assert selector.can_select() is False
    lines = repr(selector).splitlines()
    shown = ", ".join(str(index) for index in selector.selected_indices[:10])
    assert lines[:2] == [header, f"Selected {selector.num_selected} of {P} variables: {shown}"]
    if name == "TRexScreeningSelector":
        assert lines[2] == f"Estimated FDR = {selector.estimated_FDR:.4g}, K = 5"
    else:
        assert lines[2] == (f"T_stop = {selector.T_stop}, T_star = {selector.T_star}, "
                            f"L = {selector.dummy_multiplier_L}, v_thresh = {selector.v_thresh:.4g}, K = 5")
    with pytest.raises(RuntimeError, match="can no longer run"):
        selector.select()

    # restore() gives X back, so the selector can no longer run and has no selection
    restored = FAMILY[name](X.copy(order="F"), y)
    restored.restore()
    assert restored.can_select() is False
    assert repr(restored).splitlines() == [header, SPENT]


def test_the_pilot_alone_is_a_run_and_the_two_other_selectors_run_once():
    X, y = _data()
    pilot = tsn.TRexTikhonovSelector(X.copy(order="F"), y, _tikhonov_control())
    pilot.run_pilot_only()
    assert pilot.can_select() is False
    assert repr(pilot).splitlines()[1] == SPENT

    spca = tsn.TRexSPCASelector(X.copy(order="F"), tsn.TRexSPCAControl(M=2, K=3, seed=3, max_dummy_multiplier=2))
    header = f"<TRexSPCASelector> T-Rex+SPCA selector, n = {N}, p = {P}, M = 2, tFDR = 0.1"
    assert spca.can_select() is True
    assert repr(spca).splitlines() == [header, WAITING]
    result = spca.select()
    assert spca.can_select() is False
    sizes = ", ".join(str(len(active_set)) for active_set in result.active_sets)
    assert repr(spca).splitlines() == [
        header, f"Active sets of {sizes} variables, cumulative explained variance "
                f"{result.cumulative_explained_variance[-1]:.3g}"]

    Y = np.asfortranarray(np.column_stack([y, -y]))
    biobank = tsn.TRexBiobankScreeningSelector(X.copy(order="F"), Y, _quiet(tsn.TRexBiobankScreeningControl))
    assert biobank.can_select() is True
    assert repr(biobank).splitlines() == [
        f"<TRexBiobankScreeningSelector> biobank screening selector, n = {N}, p = {P}, phenotypes = 2, tFDR = 0.1",
        "select() returns one record per phenotype, get_statistics() sums them up."]
    biobank.select()
    assert biobank.can_select() is False


def test_a_field_that_is_not_set_has_one_value_in_the_sibling_results():
    X, y = _data()
    gvs = tsn.TRexGVSSelector(X.copy(order="F"), y, _quiet(tsn.TRexGVSControl))
    assert gvs.lambda2_used == -1.0 and gvs.get_result().lambda2_used == -1.0
    assert tsn.TRexTikhonovSelector(X.copy(order="F"), y, _tikhonov_control()).get_result().lambda2_used == -1.0

    def coefficient(method, run):
        control = _quiet(tsn.TRexDAControl, da_method=method, corr_coef=0.4)
        selector = tsn.TRexDASelector(X.copy(order="F"), y, control)
        if run:
            selector.select()
        assert selector.get_result().corr_coef_used == selector.corr_coef_used
        return selector.corr_coef_used

    for method in (tsn.DAMethod.BT, tsn.DAMethod.NN, tsn.DAMethod.AR1, tsn.DAMethod.EQUI):
        assert coefficient(method, False) == 0.0
    # BT and NN use no coefficient and report 0, also when the control holds one
    assert coefficient(tsn.DAMethod.BT, True) == 0.0
    assert coefficient(tsn.DAMethod.NN, True) == 0.0
    assert coefficient(tsn.DAMethod.AR1, True) == 0.4
    assert coefficient(tsn.DAMethod.EQUI, True) == 0.4
    screening = tsn.TRexScreeningSelector(X.copy(order="F"), y, _quiet(tsn.TRexScreeningControl))
    assert screening.get_result().corr_coef_used == 0.0


def test_the_first_component_of_spca_runs_with_the_seed_and_a_seeded_run_repeats():
    X, _ = _data()

    def active_sets(M, seed):
        control = tsn.TRexSPCAControl(M=M, K=3, seed=seed, max_dummy_multiplier=2)
        return tsn.TRexSPCASelector(X.copy(order="F"), control).select().active_sets

    two = active_sets(2, 11)
    assert len(two) == 2
    assert active_sets(1, 11)[0] == two[0]
    assert active_sets(2, 11) == two


@contextlib.contextmanager
def _no_forced_thread_switch():
    """The calling thread keeps the GIL until it gives it up, so a second thread runs only while a call of the
    library has released it."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(30.0)
    try:
        yield
    finally:
        sys.setswitchinterval(interval)


def _base_select(X, y):
    return tsn.TRexSelector(X, y, _quiet(tsn.TRexControl)).select


def _spca_select(X, y):
    return tsn.TRexSPCASelector(X, tsn.TRexSPCAControl(M=2, K=3, seed=3, max_dummy_multiplier=2)).select


def _gvs_rule(X, y):
    control, rule = _quiet(tsn.TRexGVSControl), tsn.Lambda2PowerRuleControl(grid=[0.0, 1.0])
    return lambda: tsn.gvs_lambda2_power_rule(X, y, control, rule)


def _tikhonov_rule(X, y):
    control, rule = _tikhonov_control(), tsn.Lambda2PowerRuleControl(grid=[0.0, 1.0])
    return lambda: tsn.tikhonov_lambda2_power_rule(X, y, control, rule)


@pytest.mark.parametrize("prepare", [_base_select, _spca_select, _gvs_rule, _tikhonov_rule],
                         ids=["TRexSelector.select", "TRexSPCASelector.select", "gvs_lambda2_power_rule",
                              "tikhonov_lambda2_power_rule"])
def test_a_run_releases_the_gil(prepare):
    # The second thread waits for the GIL from the moment of go.set(). The calling thread is not forced to
    # switch, so the second thread runs only if the call of the library gives the GIL up. The selector and the
    # controls are built in front of that moment, so nothing but the run stands between the two checks
    X, y = _data()
    run = prepare(X.copy(order="F"), y)
    go, ran = threading.Event(), threading.Event()

    def other():
        go.wait(30)
        ran.set()

    thread = threading.Thread(target=other)
    thread.start()
    try:
        with _no_forced_thread_switch():
            go.set()
            held = not ran.is_set()
            run()
            released = ran.is_set()
    finally:
        thread.join(30)
    assert held and released


def test_a_power_rule_runs_on_the_controls_of_the_moment_of_the_call():
    """A power rule copies its two controls while it holds the GIL and runs without it on the copies. A second
    thread that writes the controls of the caller during the run changes nothing of the call."""
    rng = np.random.default_rng(0)
    n, n_groups, members = 150, 8, 8
    Z = rng.standard_normal((n, n_groups))
    X = np.asfortranarray(np.repeat(Z, members, axis=1) * 0.95 + rng.standard_normal((n, n_groups * members)) * 0.3)
    y = X[:, :2 * members].sum(axis=1) * 0.3 + rng.standard_normal(n) * 2.0
    grid = [0.0, 1.0, 10.0, 100.0, 1000.0]

    def control_of_the_call():
        return tsn.TRexGVSControl(K=10, seed=3, verbose=False)

    def run(control, rule_control):
        return tsn.gvs_lambda2_power_rule(X.copy(order="F"), y.copy(), control, rule_control)

    # On these data the tolerance decides the pick
    tight = run(control_of_the_call(), tsn.Lambda2PowerRuleControl(grid=list(grid), knee_tolerance=0))
    loose = run(control_of_the_call(), tsn.Lambda2PowerRuleControl(grid=list(grid), knee_tolerance=1000))
    assert tight.index != loose.index

    control = control_of_the_call()
    rule_control = tsn.Lambda2PowerRuleControl(grid=list(grid), knee_tolerance=0)
    design, response = X.copy(order="F"), y.copy()
    go, wrote = threading.Event(), threading.Event()

    def other():
        go.wait(30)
        rule_control.knee_tolerance = 1000      # the rule reads the tolerance behind its last probe
        rule_control.grid = [0.0, 5.0]
        control.seed = 99
        wrote.set()

    thread = threading.Thread(target=other)
    thread.start()
    try:
        with _no_forced_thread_switch():
            go.set()
            result = tsn.gvs_lambda2_power_rule(design, response, control, rule_control)
            inside = wrote.is_set()
    finally:
        thread.join(30)
    assert inside                                # the second thread wrote while the rule ran
    assert result.index == tight.index
    assert len(result.probes) == len(grid)
    assert result.seed == 3


def test_a_subclass_of_a_bound_class_raises_typeerror_under_every_protocol():
    """A class that a user derives from a bound class takes the route of protocol 2 under every protocol, so
    protocol 0 and 1 raise TypeError as protocol 2 does, instead of ending the process. Run in a fresh process,
    because that route used to end it."""
    code = (
        "import pickle\n"
        "import trexselector as tsn\n"
        "class MyControl(tsn.TRexControl):\n"
        "    pass\n"
        "for protocol in (0, 1, 2):\n"
        "    try:\n"
        "        pickle.dumps(MyControl(), protocol=protocol)\n"
        "    except TypeError:\n"
        "        pass\n"
        "    else:\n"
        "        raise SystemExit(f'protocol {protocol} pickled')\n"
        "print('ok')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
