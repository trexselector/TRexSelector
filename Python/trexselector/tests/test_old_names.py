"""
The old names of the package stay for one release.

Every old name of the tables in ``trexselector._aliases`` still works: it warns with one
FutureWarning that names the new name and points at the caller, and it gives what the new name gives.
The tests walk the tables, so a name that joins a table is tested without a line here.

One kind of name is gone without an alias: the nested controls and the second control argument of a
selector. The last section checks that each of them raises an error that names what to use.
"""
import functools
import importlib
import inspect
import json
import os
import pathlib
import re
import warnings

import numpy as np
import pytest

import trexselector
from trexselector import _aliases


def _one_warning(fn, message):
    """Run fn, check that it raised exactly one FutureWarning with this text at this file, return its value."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        value = fn()
    found = [w for w in record if issubclass(w.category, FutureWarning)]
    assert [str(w.message) for w in found] == [message]
    assert found[0].filename == __file__
    return value


def _class(module_name, class_name):
    return functools.reduce(getattr, class_name.split("."), importlib.import_module(module_name))


MODULE_NAMES = [(module, old, new) for module, names in _aliases.MODULE_NAMES.items() for old, new in names.items()]
ENUMERATORS = [(module, cls, old, new) for (module, cls), names in _aliases.ENUMERATORS.items()
               for old, new in names.items()]


def test_the_migration_data_of_the_repository_agrees_with_the_package():
    """tools/migration/names_python.json, the source of the Python part of MIGRATION.md, is exported from
    the package by tools/migration/export_names_python.py. The file and the package have to agree."""
    import migration_data

    path = pathlib.Path(__file__).resolve().parents[3] / "tools" / "migration" / "names_python.json"
    if not path.is_file():
        pytest.skip("this copy of the tests has no tools/migration beside it")
    data = migration_data.build()
    assert json.loads(path.read_text(encoding="utf-8")) == data, \
        "run tools/migration/export_names_python.py and then tools/migration/make_migration.py"
    # the data holds every kind of old name, and the selectors with a control of their own lost trex_control
    assert len(data["classes"]) == 39 and len(data["moved_functions"]) == 10 and len(data["getters"]) == 25
    assert {entry["owner"] for entry in data["gone_keywords"]} == {
        "TRexDASelector", "TRexGVSSelector", "TRexScreeningSelector", "TRexTikhonovSelector",
        "tikhonov_lambda2_power_rule", "gvs_lambda2_power_rule"}
    assert all(entry["old"] != entry["new"] or "old_module" in entry
               for kind in ("classes", "functions", "moved_functions", "methods", "getters", "fields", "keywords")
               for entry in data[kind])


def test_the_tables_are_not_empty_and_every_target_exists():
    assert len(MODULE_NAMES) > 100
    assert len(ENUMERATORS) > 30
    assert _aliases.missing_targets() == []


@pytest.mark.parametrize("module_name, old, new", MODULE_NAMES, ids=[f"{m}.{o}" for m, o, _ in MODULE_NAMES])
def test_old_module_name_gives_the_new_object(module_name, old, new):
    module = importlib.import_module(module_name)
    value = _one_warning(lambda: getattr(module, old), f"{old} is deprecated. Use {new}.")
    assert value is getattr(module, new) or value == getattr(module, new)
    assert old not in getattr(module, "__all__", [])
    assert old not in vars(module)


@pytest.mark.parametrize("module_name, class_name, old, new", ENUMERATORS,
                         ids=[f"{c}.{o}" for _, c, o, _ in ENUMERATORS])
def test_old_enumerator_gives_the_new_enumerator(module_name, class_name, old, new):
    cls = _class(module_name, class_name)
    short = class_name.split(".")[-1]
    value = _one_warning(lambda: getattr(cls, old), f"{short}.{old} is deprecated. Use {short}.{new}.")
    assert value == getattr(cls, new)
    assert value.name == new
    assert old not in getattr(cls, "__members__", {})


def test_new_names_are_exported_by_the_modules_of_the_package():
    for module_name, names in _aliases.MODULE_NAMES.items():
        module = importlib.import_module(module_name)
        exported = getattr(module, "__all__", None)
        if exported is None:
            continue                       # a module of the extension has no __all__
        for new in names.values():
            assert new in exported, f"{module_name}.{new}"


# ---------------------------------------------------------------------------------------------------
# Old names whose new name lives in another module: the metrics
# ---------------------------------------------------------------------------------------------------

MOVED_NAMES = [(module, new_module, old, new) for (module, new_module), names in _aliases.MOVED_NAMES.items()
               for old, new in names.items()]


def test_the_table_of_the_moved_names_holds_the_ten_metrics_of_utils():
    assert set(_aliases.MOVED_NAMES) == {("trexselector.utils", "trexselector.metrics"),
                                         ("trexselector._core.utils", "trexselector._core.metrics")}
    for names in _aliases.MOVED_NAMES.values():
        assert len(names) == 10
        # every function of the module metrics but the two new ones has its old name
        assert sorted(names.values()) == sorted(set(trexselector.metrics.__all__)
                                                - {"MetricsSummary", "f1", "summary"})


@pytest.mark.parametrize("module_name, new_module_name, old, new", MOVED_NAMES,
                         ids=[f"{m}.{o}" for m, _, o, _ in MOVED_NAMES])
def test_old_name_of_a_moved_function_gives_the_function_of_the_new_module(module_name, new_module_name, old, new):
    module = importlib.import_module(module_name)
    new_module = importlib.import_module(new_module_name)
    # the text names the modules as a user imports them, also for a module of the extension
    text = f"trexselector.utils.{old} is deprecated. Use trexselector.metrics.{new}."
    assert _one_warning(lambda: getattr(module, old), text) is getattr(new_module, new)
    assert old not in getattr(module, "__all__", [])
    assert old not in vars(module)
    assert new in getattr(new_module, "__all__", [new])


def test_an_old_metric_can_be_imported_and_gives_what_the_new_one_gives():
    from trexselector import metrics

    def import_old():
        from trexselector.utils import compute_fdp, compute_tpp_dense, true_positives_count
        return compute_fdp, compute_tpp_dense, true_positives_count

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        old_fdp, old_tpp_dense, old_count = import_old()
    assert [str(w.message) for w in record] == [
        "trexselector.utils.compute_fdp is deprecated. Use trexselector.metrics.fdp.",
        "trexselector.utils.compute_tpp_dense is deprecated. Use trexselector.metrics.tpp_dense.",
        "trexselector.utils.true_positives_count is deprecated. Use trexselector.metrics.true_positives.",
    ]
    assert all(w.filename == __file__ for w in record)
    assert old_fdp([0, 2], [0, 1]) == metrics.fdp([0, 2], [0, 1]) == 0.5
    assert old_tpp_dense([2.5, 0.0, 1.0], [3.0, -2.0, 0.0]) == metrics.tpp_dense([2.5, 0.0, 1.0], [3.0, -2.0, 0.0])
    assert old_count([0, 1, 5], [0, 1, 2]) == 2


def test_the_old_f1_score_of_utils_is_the_f1_score_of_two_values():
    from trexselector import metrics, utils
    text = "trexselector.utils.f1_score is deprecated. Use trexselector.metrics.f1_score."
    old = _one_warning(lambda: utils.f1_score, text)
    assert old is metrics.f1_score
    assert old(0.5, 1.0) == pytest.approx(2.0 / 3.0)
    # f1() is the other function: it takes the index sets
    assert metrics.f1([1, 2, 5], [1, 3, 5, 7]) == pytest.approx(4.0 / 7.0)


# ---------------------------------------------------------------------------------------------------
# Old functions whose replacement is called in another way: the converters of the memory-mapped matrix
# ---------------------------------------------------------------------------------------------------

FORWARDED = [(module, old, use) for module, functions in _aliases.FORWARDED_FUNCTIONS.items()
             for old, (_, use) in functions.items()]


def test_the_table_of_the_forwarded_functions_holds_the_two_converters():
    assert sorted((module, old) for module, old, _ in FORWARDED) == [
        ("trexselector._core.utils", "convert_to_memory_mapped"),
        ("trexselector.utils", "convert_to_memory_mapped"),
        ("trexselector.utils", "numpy_to_memmap"),
    ]
    assert {use for _, _, use in FORWARDED} == {"MemoryMappedMatrix.from_array(data, filename)"}


@pytest.mark.parametrize("module_name, old, use", FORWARDED, ids=[f"{m}.{o}" for m, o, _ in FORWARDED])
def test_old_converter_warns_with_the_call_to_write_now(module_name, old, use):
    module = importlib.import_module(module_name)
    function = _one_warning(lambda: getattr(module, old), f"{old} is deprecated. Use {use}.")
    assert callable(function)
    assert function.__name__ == old
    assert old not in getattr(module, "__all__", [])
    assert old not in vars(module)


def test_numpy_to_memmap_takes_the_filename_first_and_returns_the_matrix(tmp_path):
    from trexselector import utils
    X = np.arange(12.0).reshape(3, 4)
    filename = str(tmp_path / "old_order.bin")

    def import_old():
        from trexselector.utils import numpy_to_memmap
        return numpy_to_memmap

    text = "numpy_to_memmap is deprecated. Use MemoryMappedMatrix.from_array(data, filename)."
    old = _one_warning(import_old, text)
    m = old(filename, X)
    assert isinstance(m, utils.MemoryMappedMatrix)
    assert m.is_open()
    assert m.filename() == filename
    np.testing.assert_array_equal(m.to_numpy(), X)
    by_keyword = old(filename=str(tmp_path / "keywords.bin"), data=X)
    np.testing.assert_array_equal(by_keyword.to_numpy(), X)
    with pytest.raises(ValueError, match="must be a two-dimensional array"):
        old(str(tmp_path / "bad.bin"), np.array([1.0, 2.0]))


def test_convert_to_memory_mapped_writes_the_file_and_returns_nothing(tmp_path):
    from trexselector import utils
    X = np.asfortranarray(np.arange(12.0).reshape(3, 4))
    filename = str(tmp_path / "converted.bin")
    text = "convert_to_memory_mapped is deprecated. Use MemoryMappedMatrix.from_array(data, filename)."
    old = _one_warning(lambda: utils.convert_to_memory_mapped, text)
    assert old(X, filename) is None
    assert os.path.getsize(filename) == X.size * 8
    reader = utils.MemoryMappedMatrix(filename, 3, 4, utils.AccessMode.READ_ONLY)
    np.testing.assert_array_equal(reader.to_numpy(), X)
    assert old(array=X, filename=str(tmp_path / "keywords.bin")) is None


def test_an_old_class_name_can_be_imported_and_is_the_new_class():
    def import_old():
        from trexselector import TRexControlParameter
        return TRexControlParameter

    old = _one_warning(import_old, "TRexControlParameter is deprecated. Use TRexControl.")
    assert old is trexselector.TRexControl
    assert isinstance(trexselector.TRexControl(), old)

    def import_old_solver():
        from trexselector.tsolvers.ad.lars_based import TLARS_Solver
        return TLARS_Solver

    from trexselector.tsolvers.ad.lars_based import TSolverLARS
    assert _one_warning(import_old_solver, "TLARS_Solver is deprecated. Use TSolverLARS.") is TSolverLARS


def test_the_class_carries_its_new_name():
    assert trexselector.TRexControl.__name__ == "TRexControl"
    assert trexselector.TRexResult.__name__ == "TRexResult"
    from trexselector.tsolvers.ad import TSolverOptions, TSolverScalingMode
    assert TSolverOptions.__name__ == "TSolverOptions"
    assert TSolverScalingMode.__name__ == "TSolverScalingMode"
    # The scaling mode of the selectors keeps its name and is another enumeration
    assert trexselector.ScalingMode.__name__ == "ScalingMode"
    assert trexselector.ScalingMode is not TSolverScalingMode


def test_an_old_enumerator_compares_equal_to_the_new_one_in_user_code():
    from trexselector.utils import AccessMode
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        assert AccessMode.ReadOnly == AccessMode.READ_ONLY
        assert trexselector.SPCAMode.ActiveSet == trexselector.SPCAMode.ACTIVE_SET
        assert trexselector.DummyDistribution.Normal == trexselector.DummyDistribution.NORMAL
        assert trexselector.DummyDistribution.Type.StudentT == trexselector.DummyDistribution.Type.STUDENT_T


# ---------------------------------------------------------------------------------------------------
# Old method names
# ---------------------------------------------------------------------------------------------------

SHARED_METHODS = [(module, cls, old, new) for (module, cls), names in _aliases.METHODS_WHERE_PRESENT.items()
                  for old, new in names.items()]


def _same(a, b):
    """Equality that also holds for arrays, sparse matrices and lists of arrays."""
    import numpy as np
    if hasattr(a, "toarray"):
        a, b = a.toarray(), b.toarray()
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def _check_the_old_getters(obj, names, at_least, new_here=frozenset()):
    """Every old name of the table that the object has gives what the new name gives, with one warning.
    A method that needs an argument is left to the test of its own, and a method that the class gained in
    1.1.0 (``new_here``) has no old name."""
    cls = type(obj)
    compared = 0
    for old, new in names.items():
        if not hasattr(cls, new) or new in new_here:
            assert not hasattr(cls, old), f"{cls.__name__}.{old} without a released {new}"
            continue
        assert "Deprecated" in cls.__dict__[old].__doc__
        try:
            expected = getattr(obj, new)()
        except TypeError:
            continue
        message = f"{cls.__name__}.{old}() is deprecated. Use {new}()."
        assert _same(_one_warning(lambda: getattr(obj, old)(), message), expected), f"{cls.__name__}.{old}"
        compared += 1
    assert compared >= at_least, f"{cls.__name__}: {compared} old getters compared"


def test_the_shared_method_tables_cover_their_classes():
    classes = {(module, cls) for module, cls, _, _ in SHARED_METHODS}
    assert len(classes) == 21                       # 16 T-solvers and 5 ML classes
    for module_name, class_name in classes:
        cls = _class(module_name, class_name)
        names = _aliases.METHODS_WHERE_PRESENT[(module_name, class_name)]
        present = _aliases.present_methods(module_name, class_name, cls, names)
        assert present, f"{class_name} has none of its table"
        for old in present:
            assert callable(cls.__dict__[old]) and cls.__dict__[old].__name__ == old


def test_a_method_new_in_1_1_0_has_no_old_name_on_its_class():
    from trexselector.tsolvers.ad.lars_based import TSolverENET, TSolverENETAug, TSolverIENETAug

    assert _aliases.NEW_METHODS
    for (module_name, class_name), new_names in _aliases.NEW_METHODS.items():
        cls = _class(module_name, class_name)
        names = _aliases.METHODS_WHERE_PRESENT[(module_name, class_name)]
        for old, new in names.items():
            if new in new_names:
                assert hasattr(cls, new) and old not in cls.__dict__, f"{class_name}.{old}"
    for old in ("getLambda", "getAlpha"):
        assert not hasattr(TSolverENETAug, old)
        assert callable(TSolverENET.__dict__[old])
    assert not hasattr(TSolverIENETAug, "getLambda")


def test_old_methods_of_a_tsolver_give_what_the_new_ones_give(solver_data):
    from trexselector.tsolvers.ad.lars_based import TSolverENET, TSolverLARS

    X, D, y, n, p = solver_data
    for solver_class, at_least in ((TSolverLARS, 25), (TSolverENET, 25)):
        solver = solver_class(X.copy(order="F"), D.copy(order="F"), y.copy())
        solver.execute_step(2, False)
        key = (solver_class.__module__, solver_class.__name__)
        _check_the_old_getters(solver, _aliases.METHODS_WHERE_PRESENT[key], at_least,
                               _aliases.NEW_METHODS.get(key, frozenset()))

    # Methods with an argument: the old names run a step and set a value as the new ones do
    old_style = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y.copy())
    new_style = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y.copy())
    _one_warning(lambda: old_style.executeStep(2, False),
                 "TSolverLARS.executeStep() is deprecated. Use execute_step().")
    new_style.execute_step(2, False)
    assert _same(old_style.get_beta(), new_style.get_beta())
    assert old_style.get_num_steps() == new_style.get_num_steps()
    _one_warning(lambda: old_style.setTolerance(1e-9), "TSolverLARS.setTolerance() is deprecated. Use set_tolerance().")

    # The two old Cp methods are one method now, with and without the noise variance
    with_sigma = _one_warning(lambda: old_style.getCpWithSigma(1.0),
                              "TSolverLARS.getCpWithSigma() is deprecated. Use get_cp().")
    assert _same(with_sigma, old_style.get_cp(1.0))
    assert _same(_one_warning(lambda: old_style.getCp(), "TSolverLARS.getCp() is deprecated. Use get_cp()."),
                 old_style.get_cp())


def test_old_methods_of_the_ml_classes_give_what_the_new_ones_give():
    import numpy as np
    from trexselector.ml_methods import PCA, SVD, ElasticNet, ElasticNetCV, RidgeCV

    rng = np.random.default_rng(84)
    X = np.asfortranarray(rng.standard_normal((60, 12)))
    y = X[:, 0] * 2.0 + rng.standard_normal(60)
    names = _aliases.METHODS_WHERE_PRESENT[(ElasticNet.__module__, "ElasticNet")]

    enet = ElasticNet()
    enet.fit(X, y, 0.7, 20, -1.0, True, True, False, 100000, 1e-9)
    _check_the_old_getters(enet, names, 7)

    ridge_cv = RidgeCV()
    ridge_cv.fit(X, y, 5, 20, 1000.0, 4)
    _check_the_old_getters(ridge_cv, names, 9)

    _check_the_old_getters(ElasticNetCV(), {"low_memory": "is_low_memory", "num_threads": "get_num_threads"}, 2)
    _check_the_old_getters(SVD(n_threads=2), {"num_threads": "get_num_threads"}, 1)
    assert "Deprecated" in PCA.__dict__["get_mean"].__doc__


# ---------------------------------------------------------------------------------------------------
# Old names of fields and properties
# ---------------------------------------------------------------------------------------------------

PROPERTIES = [(module, cls, old, new) for (module, cls), names in _aliases.PROPERTIES.items()
              for old, new in names.items()]
CONTROLS = ("TRexControl", "TRexDAControl", "TRexGVSControl", "TRexScreeningControl", "TRexSPCAControl",
            "TRexTikhonovControl", "TRexBiobankScreeningControl")


@pytest.mark.parametrize("module_name, class_name, old, new", PROPERTIES,
                         ids=[f"{c}.{o}" for _, c, o, _ in PROPERTIES])
def test_old_field_name_is_a_deprecated_property_beside_the_new_one(module_name, class_name, old, new):
    cls = _class(module_name, class_name)
    assert isinstance(cls.__dict__[old], property)
    assert cls.__dict__[old].__doc__ == f"Deprecated. Use ``{new}``."
    assert isinstance(getattr(cls, new), property)


def test_the_property_table_holds_the_fields_and_the_root_properties():
    assert len(PROPERTIES) == 54                    # 45 fields of the extension and 9 root properties
    assert {cls for module, cls, _, _ in PROPERTIES if module == "trexselector"} == {"TRexSelector",
                                                                                     "TRexSPCASelector"}


ITEMS = [(module, cls, old, new) for (module, cls), names in _aliases.ITEMS.items() for old, new in names.items()]


@pytest.mark.parametrize("module_name, class_name, old, new", ITEMS, ids=[f"{c}[{o}]" for _, c, o, _ in ITEMS])
def test_old_read_by_key_warns_and_gives_the_attribute(module_name, class_name, old, new):
    rng = np.random.default_rng(3)
    X = rng.standard_normal((20, 4))
    y = rng.standard_normal(20)
    d = trexselector.normalize_design(X, y)
    assert type(d).__name__ == class_name
    value = _one_warning(lambda: d[old], f'{class_name}["{old}"] is deprecated. Use {class_name}.{new}.')
    np.testing.assert_array_equal(value, functools.reduce(getattr, new.split("."), d))


def test_a_key_that_the_dict_did_not_have_raises_key_error():
    d = trexselector.normalize_design(np.eye(3) + 1.0, np.arange(3.0))
    with pytest.raises(KeyError):
        d["scaling_mode"]


@pytest.mark.parametrize("class_name", CONTROLS)
def test_old_field_of_a_control_reads_and_writes_the_new_field(class_name):
    names = _aliases.PROPERTIES[("trexselector._core.trex_selector_methods.ad", class_name)]
    control = getattr(trexselector, class_name)()
    for old, new in names.items():
        message = f"{class_name}.{old} is deprecated. Use {new}."
        value = getattr(control, new)
        assert _one_warning(lambda: getattr(control, old), message) == value
        _one_warning(lambda: setattr(control, old, value), message)
        assert getattr(control, new) == value

    # A value written under the old name is the value of the new field
    gvs_control = trexselector.TRexGVSControl()
    _one_warning(lambda: setattr(gvs_control, "lambda_2", 0.25), "TRexGVSControl.lambda_2 is deprecated. Use lambda2.")
    assert gvs_control.lambda2 == 0.25
    da_control = trexselector.TRexDAControl()
    _one_warning(lambda: setattr(da_control, "method", trexselector.DAMethod.AR1),
                 "TRexDAControl.method is deprecated. Use da_method.")
    assert da_control.da_method == trexselector.DAMethod.AR1


def _check_the_old_fields(obj, class_name, module_name="trexselector._core.trex_selector_methods.ad"):
    """Every old field of the class gives what the new field gives, with one warning. Returns the count."""
    names = _aliases.PROPERTIES[(module_name, class_name)]
    for old, new in names.items():
        message = f"{class_name}.{old} is deprecated. Use {new}."
        assert _same(_one_warning(lambda: getattr(obj, old), message), getattr(obj, new)), f"{class_name}.{old}"
    return len(names)


def test_old_fields_of_the_results_give_what_the_new_ones_give(signal_data, fast):
    import numpy as np

    X, y, n, p = signal_data
    seen = set()

    def run(selector_class, control):
        control = fast(control)
        control.tFDR = 0.2
        control.seed = 3
        control.verbose = False
        return selector_class(X.copy(order="F"), y.copy(), control)

    # T-Rex: the result and the properties of the selector
    selector = run(trexselector.TRexSelector, trexselector.TRexControl())
    result = selector.select()
    assert _check_the_old_fields(result, "TRexResult") == 5
    assert _check_the_old_fields(selector, "TRexSelector", "trexselector") == 7
    seen |= {"TRexResult", "TRexSelector"}

    # DA: its own fields, and the old names of the base result on the derived one
    da_control = trexselector.TRexDAControl()
    da_control.da_method = trexselector.DAMethod.AR1
    da_selector = run(trexselector.TRexDASelector, da_control)
    da_result = da_selector.select()
    assert _check_the_old_fields(da_result, "TRexDAResult") == 5
    assert _same(_one_warning(lambda: da_result.phi_mat, "TRexResult.phi_mat is deprecated. Use Phi_mat."),
                 da_result.Phi_mat)
    assert _one_warning(lambda: da_selector.L, "TRexSelector.L is deprecated. Use dummy_multiplier_L.") \
        == da_selector.dummy_multiplier_L
    seen.add("TRexDAResult")

    # GVS: the result, its health record and the old getter of the selector
    gvs_control = trexselector.TRexGVSControl()
    gvs_control.lambda2 = 1.0
    gvs_control.tFDR = 0.2
    gvs_control.seed = 3
    gvs_control.verbose = False
    gvs_selector = trexselector.TRexGVSSelector(X.copy(order="F"), y.copy(), gvs_control)
    gvs_result = gvs_selector.select()
    assert _check_the_old_fields(gvs_result, "TRexGVSResult") == 4
    assert _check_the_old_fields(gvs_result.lambda2_cv_diagnostics, "Lambda2CVDiagnostics") == 1
    record = _one_warning(lambda: gvs_selector.getLambda2CVDiagnostics(),
                          "TRexGVSSelector.getLambda2CVDiagnostics() is deprecated. Use lambda2_cv_diagnostics.")
    assert record.ran == gvs_selector.lambda2_cv_diagnostics.ran
    seen |= {"TRexGVSResult", "Lambda2CVDiagnostics"}

    # Screening and biobank screening
    screening = trexselector.TRexScreeningSelector(X.copy(order="F"), y.copy(),
                                                   trexselector.TRexScreeningControl(seed=3, verbose=False))
    assert _check_the_old_fields(screening.select(), "TRexScreeningResult") == 3
    biobank = trexselector.TRexBiobankScreeningSelector(X.copy(order="F"), y.copy(),
                                                        trexselector.TRexBiobankScreeningControl(seed=3))
    assert _check_the_old_fields(biobank.select(), "TRexBiobankScreeningResult") == 5
    seen |= {"TRexScreeningResult", "TRexBiobankScreeningResult"}

    # SPCA: the result of the extension and the properties of the selector
    spca_control = trexselector.TRexSPCAControl()
    spca_control.K = 3
    spca_control.lambda2 = 1.0
    spca_control.tFDR = 0.2
    spca_control.seed = 3
    spca = trexselector.TRexSPCASelector(X.copy(order="F"), spca_control)
    assert _check_the_old_fields(spca.select(), "TRexSPCAResult") == 2
    assert _check_the_old_fields(spca, "TRexSPCASelector", "trexselector") == 2
    seen |= {"TRexSPCAResult", "TRexSPCASelector"}

    # Tikhonov: the cluster record, and the pick and the probes of the power rule
    groups = [j // 4 for j in range(p)]
    tikhonov_control = trexselector.TRexTikhonovControl()
    tikhonov_control.penalty_structure = trexselector.TikhonovPenaltyStructure.GROUP_CENTERING
    tikhonov_control.prior_groups = groups
    tikhonov_control.lambda2 = 1.0
    tikhonov_control.K = 3
    tikhonov_control.tFDR = 0.2
    tikhonov_control.seed = 3
    tikhonov_control.verbose = False
    tikhonov = trexselector.TRexTikhonovSelector(X.copy(order="F"), y.copy(), tikhonov_control)
    tikhonov.select()
    assert _check_the_old_fields(tikhonov.dummy_clusters, "DummyClusters") == 3
    profile = trexselector.tikhonov_lambda2_power_rule(np.asfortranarray(X.copy()), y.copy(), tikhonov_control,
                                                       trexselector.Lambda2PowerRuleControl(grid=[0.0, 1.0]))
    assert _check_the_old_fields(profile.pick, "Lambda2PickInfo") == 2
    assert _check_the_old_fields(profile.probes[0], "Lambda2Probe") == 1
    seen |= {"DummyClusters", "Lambda2PickInfo", "Lambda2Probe"}

    # Every class of the table was looked at: a control above, a result or a record here
    assert seen | set(CONTROLS) == {cls for _, cls, _, _ in PROPERTIES}


# ---------------------------------------------------------------------------------------------------
# The old methods of the selector classes. The compiled classes carried them and were public under
# trex_selector_methods.ad, where the classes of the package root stand now.
# ---------------------------------------------------------------------------------------------------

def test_the_tables_hold_the_32_old_methods_of_the_selector_classes():
    getters = {cls: len(names) for (module, cls), names in _aliases.GETTERS.items() if module == "trexselector"}
    methods = {cls: len(names) for (module, cls), names in _aliases.METHODS.items() if module == "trexselector"}
    assert getters == {"TRexSelector": 20, "TRexGVSSelector": 1, "TRexTikhonovSelector": 4}
    assert methods == {"TRexDASelector": 1, "TRexGVSSelector": 1, "TRexScreeningSelector": 1,
                       "TRexSPCASelector": 1, "TRexBiobankScreeningSelector": 2, "TRexTikhonovSelector": 1}
    assert sum(getters.values()) + sum(methods.values()) == 32


def test_old_getters_of_the_selectors_give_what_the_properties_give(signal_data, fast):
    X, y, n, p = signal_data
    selector = trexselector.TRexSelector(X.copy(order="F"), y.copy(),
                                         fast(trexselector.TRexControl(tFDR=0.2, seed=3, verbose=False)))
    selector.select()
    names = _aliases.GETTERS[("trexselector", "TRexSelector")]
    for old, new in names.items():
        value = _one_warning(lambda: getattr(selector, old)(), f"TRexSelector.{old}() is deprecated. Use {new}.")
        assert _same(value, getattr(selector, new)), old
    assert selector.getTFDR.__doc__ == "Deprecated. Use ``tFDR``."

    # a derived selector takes the old getters of the base with it
    da = trexselector.TRexDASelector(X.copy(order="F"), y.copy(),
                                     fast(trexselector.TRexDAControl(tFDR=0.2, seed=3, verbose=False)))
    assert _one_warning(lambda: da.getK(), "TRexSelector.getK() is deprecated. Use K.") == 3

    # the Tikhonov selector has four getters of its own
    tikhonov_control = fast(trexselector.TRexTikhonovControl())
    tikhonov_control.penalty_structure = trexselector.TikhonovPenaltyStructure.GROUP_CENTERING
    tikhonov_control.prior_groups = [j // 4 for j in range(p)]
    tikhonov_control.lambda2 = 1.0
    tikhonov_control.tFDR = 0.2
    tikhonov_control.seed = 3
    tikhonov_control.verbose = False
    tikhonov = trexselector.TRexTikhonovSelector(X.copy(order="F"), y.copy(), tikhonov_control)
    tikhonov.select()
    text = "TRexTikhonovSelector.{}() is deprecated. Use {}."
    assert _one_warning(lambda: tikhonov.getLambda2Used(), text.format("getLambda2Used", "lambda2_used")) == 1.0
    clusters = _one_warning(lambda: tikhonov.getDummyClusters(), text.format("getDummyClusters", "dummy_clusters"))
    assert clusters.num_groups == tikhonov.dummy_clusters.num_groups
    record = _one_warning(lambda: tikhonov.getLambda2CVDiagnostics(),
                          text.format("getLambda2CVDiagnostics", "lambda2_cv_diagnostics"))
    assert record.ran == tikhonov.lambda2_cv_diagnostics.ran
    pilot = _one_warning(lambda: tikhonov.getLambda2PilotResult(),
                         text.format("getLambda2PilotResult", "lambda2_pilot"))
    assert pilot.ran == tikhonov.lambda2_pilot.ran


def test_old_result_getters_and_run_methods_of_the_selectors(signal_data, fast):
    X, y, n, p = signal_data

    da_control = fast(trexselector.TRexDAControl())
    da_control.tFDR = 0.2
    da_control.seed = 3
    da_control.verbose = False
    da = trexselector.TRexDASelector(X.copy(order="F"), y.copy(), da_control)
    da_result = da.select()
    old = _one_warning(lambda: da.getDAResult(), "TRexDASelector.getDAResult() is deprecated. Use get_result().")
    assert isinstance(old, trexselector.TRexDAResult)
    assert _same(old.selected_var, da_result.selected_var)

    gvs_control = fast(trexselector.TRexGVSControl())
    gvs_control.lambda2 = 1.0
    gvs_control.tFDR = 0.2
    gvs_control.seed = 3
    gvs_control.verbose = False
    gvs = trexselector.TRexGVSSelector(X.copy(order="F"), y.copy(), gvs_control)
    gvs_result = gvs.select()
    old = _one_warning(lambda: gvs.getGVSResult(), "TRexGVSSelector.getGVSResult() is deprecated. Use get_result().")
    assert isinstance(old, trexselector.TRexGVSResult)
    assert _same(old.selected_var, gvs_result.selected_var)

    screening = trexselector.TRexScreeningSelector(X.copy(order="F"), y.copy(),
                                                   trexselector.TRexScreeningControl(seed=3, verbose=False))
    screening_result = screening.select()
    old = _one_warning(lambda: screening.getScreenResult(),
                       "TRexScreeningSelector.getScreenResult() is deprecated. Use get_result().")
    assert isinstance(old, trexselector.TRexScreeningResult)
    assert _same(old.selected_var, screening_result.selected_var)

    # biobank screening: both old run methods are select(), which reads the shape of the response
    one = trexselector.TRexBiobankScreeningSelector(X.copy(order="F"), y.copy(),
                                                    trexselector.TRexBiobankScreeningControl(seed=3))
    result = _one_warning(lambda: one.screenPhenotype(),
                          "TRexBiobankScreeningSelector.screenPhenotype() is deprecated. Use select().")
    assert isinstance(result, trexselector.TRexBiobankScreeningResult)
    several = trexselector.TRexBiobankScreeningSelector(X.copy(order="F"), np.column_stack([y, -y]),
                                                        trexselector.TRexBiobankScreeningControl(seed=3))
    results = _one_warning(lambda: several.screenPhenotypes(),
                           "TRexBiobankScreeningSelector.screenPhenotypes() is deprecated. Use select().")
    assert isinstance(results, list) and len(results) == 2

    spca_control = fast(trexselector.TRexSPCAControl())
    spca_control.lambda2 = 1.0
    spca_control.tFDR = 0.2
    spca_control.seed = 3
    spca = trexselector.TRexSPCASelector(X.copy(order="F"), spca_control)
    spca_result = spca.select()
    old = _one_warning(lambda: spca.getResult(), "TRexSPCASelector.getResult() is deprecated. Use get_result().")
    assert old is spca_result

    # the pilot run alone
    tikhonov_control = fast(trexselector.TRexTikhonovControl())
    tikhonov_control.penalty_structure = trexselector.TikhonovPenaltyStructure.GROUP_CENTERING
    tikhonov_control.prior_groups = [j // 4 for j in range(p)]
    tikhonov_control.pilot_grid = [0.0, 1.0]
    tikhonov_control.pilot_K = 2
    tikhonov_control.tFDR = 0.2
    tikhonov_control.seed = 3
    tikhonov_control.verbose = False
    tikhonov = trexselector.TRexTikhonovSelector(X.copy(order="F"), y.copy(), tikhonov_control)
    record = _one_warning(lambda: tikhonov.runPilotOnly(),
                          "TRexTikhonovSelector.runPilotOnly() is deprecated. Use run_pilot_only().")
    assert isinstance(record, trexselector.Lambda2PilotResult)
    assert record.ran


def test_a_class_of_the_selector_module_carries_the_old_methods_of_the_compiled_class(signal_data, fast):
    """Code that used the compiled class of trex_selector_methods.ad runs on the class of the root."""
    from trexselector.trex_selector_methods import ad
    X, y, n, p = signal_data
    selector = ad.TRexSelector(X.copy(order="F"), y.copy(), fast(ad.TRexControl(tFDR=0.2, seed=3, verbose=False)))
    result = selector.select()
    assert _one_warning(lambda: selector.getNumSelected(),
                        "TRexSelector.getNumSelected() is deprecated. Use num_selected.") == selector.num_selected
    assert _same(_one_warning(lambda: selector.getSelectedVar(),
                              "TRexSelector.getSelectedVar() is deprecated. Use selected_var."),
                 result.selected_var)


# ---------------------------------------------------------------------------------------------------
# The call shape of the SPCA selector: M and tFDR moved from select() to the constructor
# ---------------------------------------------------------------------------------------------------



def test_the_call_of_1_0_3_of_the_spca_selector_warns_and_gives_the_run_of_today(signal_data, fast):
    """TRexSPCASelector(X, spca_ctrl, seed, verbose).select(M, tFDR) of 1.0.3 runs for one release: each argument
    warns and goes into a copy of the control, and the run is the one of today."""
    X, y, n, p = signal_data
    X = np.asfortranarray(X.copy())
    control = fast(trexselector.TRexSPCAControl(lambda2=1.0))
    today_control = fast(trexselector.TRexSPCAControl(M=3, tFDR=0.2, lambda2=1.0, seed=3))
    today = trexselector.TRexSPCASelector(X.copy(order="F"), today_control).select()

    expected = ["The argument seed is deprecated. Use spca_control.seed.",
                "The argument M of select() is deprecated. Use spca_control.M.",
                "The argument tFDR of select() is deprecated. Use spca_control.tFDR."]
    for call in (lambda: trexselector.TRexSPCASelector(X.copy(order="F"), control, 3).select(3, 0.2),
                 lambda: trexselector.TRexSPCASelector(X.copy(order="F"), control, seed=3).select(M=3, tFDR=0.2)):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            old = call()
        assert [str(w.message) for w in record if issubclass(w.category, FutureWarning)] == expected
        assert old.active_sets == today.active_sets
        assert np.array_equal(old.V, today.V)
    assert (control.M, control.tFDR, control.seed) == (2, 0.1, -1)   # the control of the caller is not changed
    with pytest.raises(TypeError, match="select\\(\\) got an unexpected keyword argument 'K'"):
        trexselector.TRexSPCASelector(X.copy(order="F"), control).select(K=3)

    # the call of today returns the result, and the selector holds the same values
    selector = trexselector.TRexSPCASelector(X.copy(order="F"), today_control)
    result = selector.select()
    assert isinstance(result, trexselector.TRexSPCAResult)
    assert result is selector.get_result()
    assert result.active_sets == selector.active_sets
    assert list(inspect.signature(trexselector.TRexSPCASelector.__init__).parameters) == ["self", "X", "spca_control"]


def test_the_old_keywords_of_the_spca_control_warn_and_give_the_same_run(signal_data, fast):
    X, y, n, p = signal_data
    control = fast(trexselector.TRexSPCAControl(M=2, tFDR=0.2, lambda2=1.0, seed=3))

    def run(**keyword):
        return trexselector.TRexSPCASelector(X.copy(order="F"), **keyword).select()

    new = run(spca_control=control)
    for old_keyword in ("spca_ctrl", "ctrl"):
        old = _one_warning(lambda: run(**{old_keyword: control}),
                           f"The argument {old_keyword} is deprecated. Use spca_control.")
        assert old.active_sets == new.active_sets
        assert np.array_equal(old.V, new.V)
    with pytest.raises(TypeError, match="got the argument 'spca_control' and its old name 'spca_ctrl'"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            trexselector.TRexSPCASelector(X.copy(order="F"), spca_control=control, spca_ctrl=control)

    # an unknown keyword is worded by Python
    with pytest.raises(TypeError, match="unexpected keyword argument 'spca'"):
        trexselector.TRexSPCASelector(X.copy(order="F"), spca=control)


# ---------------------------------------------------------------------------------------------------
# Old keywords of functions and methods of the extension
# ---------------------------------------------------------------------------------------------------

KEYWORDS = [(module, name, old, new) for (module, name), names in _aliases.KEYWORDS.items()
            for old, new in names.items()]


def test_the_table_of_the_old_keywords():
    # use_mmap, num_orig_objs, num_clusters, num_threads, filepath of save() and load() of 16 T-solvers,
    # threshold of three methods of two scalers, X_normed of two methods, and lambda_val of Ridge.solve()
    assert len(KEYWORDS) == 4 + 2 * 16 + 3 * 2 + 2 + 1
    assert {old for _, _, old, _ in KEYWORDS} == {"use_mmap", "num_orig_objs", "num_clusters", "num_threads",
                                                  "filepath", "threshold", "X_normed", "lambda_val"}


def test_old_keywords_of_the_clustering_and_of_the_thread_budget(cluster_data):
    import numpy as np
    from trexselector.ml_methods.clustering import LinkageMethod, agglomerative_cluster, cut_tree
    from trexselector.utils import get_num_threads, set_num_threads

    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, LinkageMethod.SINGLE, use_memory_mapping=False)
    old = _one_warning(lambda: agglomerative_cluster(X, LinkageMethod.SINGLE, use_mmap=False),
                       "The argument use_mmap is deprecated. Use use_memory_mapping.")
    assert np.array_equal(old, linkage)

    labels = cut_tree(linkage, n_objects=n, n_clusters=3)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        old = cut_tree(linkage, num_orig_objs=n, num_clusters=3)
    assert [str(w.message) for w in record] == ["The argument num_orig_objs is deprecated. Use n_objects.",
                                                "The argument num_clusters is deprecated. Use n_clusters."]
    assert list(old) == list(labels)

    budget = get_num_threads()
    try:
        assert _one_warning(lambda: set_num_threads(num_threads=1),
                            "The argument num_threads is deprecated. Use n_threads.") == budget
        assert set_num_threads(n_threads=budget) == 1
    finally:
        set_num_threads(budget)


def test_old_keyword_of_save_and_load_of_a_tsolver(solver_data, tmp_path):
    import numpy as np
    from trexselector.tsolvers.ad.lars_based import TSolverLARS

    X, D, y, n, p = solver_data

    def solver():
        s = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y.copy())
        s.execute_step(2, False)
        return s

    new_file, old_file = str(tmp_path / "new.bin"), str(tmp_path / "old.bin")
    first = solver()
    first.save(filename=new_file)
    _one_warning(lambda: first.save(filepath=old_file), "The argument filepath is deprecated. Use filename.")
    assert (tmp_path / "new.bin").read_bytes() == (tmp_path / "old.bin").read_bytes()

    second = solver()
    _one_warning(lambda: second.load(filepath=old_file), "The argument filepath is deprecated. Use filename.")
    assert np.array_equal(second.get_beta(), first.get_beta())


def test_old_keywords_of_the_scalers_and_of_the_ridge_solver(solver_data):
    import numpy as np
    from trexselector.ml_methods import LpNormScaler, Ridge, ZScoreScaler

    X, _, y, n, p = solver_data
    X = X.copy(order="F")
    X[:, 0] = 1.0 + 1e-6 * X[:, 1]             # a column that a large threshold drops and the default keeps
    message = "The argument threshold is deprecated. Use thresh."
    for scaler_class in (ZScoreScaler, LpNormScaler):
        new = scaler_class().fit(X, thresh=1e-3)
        assert list(new.get_dropped_indices()) == [0] and list(scaler_class().fit(X).get_dropped_indices()) == []
        old = scaler_class()
        assert _one_warning(lambda: old.fit(X, threshold=1e-3), message) is old     # fit() returns the scaler
        assert list(old.get_dropped_indices()) == [0]
        copy = _one_warning(lambda: scaler_class().fit_transform(X, threshold=1e-3), message)
        assert np.array_equal(copy, scaler_class().fit_transform(X, thresh=1e-3))
        in_place, expected = X.copy(order="F"), X.copy(order="F")
        _one_warning(lambda: scaler_class().fit_transform_inplace(in_place, threshold=1e-3), message)
        scaler_class().fit_transform_inplace(expected, thresh=1e-3)
        assert np.array_equal(in_place, expected)
        # the old and the new keyword in one call
        with pytest.raises(TypeError, match="got the argument 'thresh' and its old name 'threshold'"):
            scaler_class().fit(X, thresh=1e-3, threshold=1e-3)

    scaler = LpNormScaler().fit(X)
    scaled = scaler.transform(X)
    message = "The argument X_normed is deprecated. Use X_scaled."
    assert np.array_equal(_one_warning(lambda: scaler.inverse_transform(X_normed=scaled), message),
                          scaler.inverse_transform(X_scaled=scaled))
    back, expected = scaled.copy(order="F"), scaled.copy(order="F")
    _one_warning(lambda: scaler.inverse_transform_inplace(X_normed=back), message)
    scaler.inverse_transform_inplace(X_scaled=expected)
    assert np.array_equal(back, expected) and np.allclose(back, X)
    # the two scalers name the argument alike
    z = ZScoreScaler().fit(X)
    assert np.allclose(z.inverse_transform(X_scaled=z.transform(X)), X)

    # the ridge solver is a static method: called on the class and on an object
    message = "The argument lambda_val is deprecated. Use lambda_."
    beta = Ridge.solve(X, y, lambda_=0.5)
    assert np.array_equal(_one_warning(lambda: Ridge.solve(X, y, lambda_val=0.5), message), beta)
    assert np.array_equal(Ridge().solve(X, y, lambda_=0.5), beta)
    assert np.array_equal(Ridge.solve(X, y, 0.5), beta)


# ---------------------------------------------------------------------------------------------------
# Names that are gone: the nested controls and the second control argument of a selector
# ---------------------------------------------------------------------------------------------------

GONE = [(cls, old, use) for (_, cls), names in _aliases.REMOVED_PROPERTIES.items() for old, use in names.items()]


def test_the_table_of_the_fields_that_are_gone():
    # trex_ctrl of four controls, gvs_ctrl and trex_screen_ctrl. target_FDR_trex is an old name of tFDR again.
    assert len(GONE) == 6
    assert {old for _, old, _ in GONE} == {"trex_ctrl", "gvs_ctrl", "trex_screen_ctrl"}


@pytest.mark.parametrize("class_name, old, use", GONE, ids=[f"{cls}.{old}" for cls, old, _ in GONE])
def test_a_field_that_is_gone_raises_with_what_to_use(class_name, old, use):
    control = getattr(trexselector, class_name)()
    message = re.escape(f"{class_name}.{old} is gone. Use {use}.")
    with pytest.raises(AttributeError, match=message):
        getattr(control, old)
    with pytest.raises(AttributeError, match=message):
        setattr(control, old, 1)
    assert not hasattr(control, old)


def test_a_derived_control_names_itself_in_the_error():
    """The SPCA control derives from the GVS control and the biobank control from the screening control."""
    with pytest.raises(AttributeError, match="TRexSPCAControl.trex_ctrl is gone"):
        trexselector.TRexSPCAControl().trex_ctrl
    with pytest.raises(AttributeError, match="TRexBiobankScreeningControl.trex_ctrl is gone"):
        trexselector.TRexBiobankScreeningControl().trex_ctrl


def _tikhonov_control(p):
    import numpy as np

    control = trexselector.TRexTikhonovControl()
    control.tikhonov_K = np.eye(p)
    control.lambda2 = 1.0
    return control


def test_the_argument_trex_control_is_gone(signal_data):
    X, y, n, p = signal_data
    base = trexselector.TRexControl()
    tikhonov = _tikhonov_control(p)
    calls = {
        ("TRexDASelector", "da_control"): lambda **kw: trexselector.TRexDASelector(X, y, **kw),
        ("TRexGVSSelector", "gvs_control"): lambda **kw: trexselector.TRexGVSSelector(X, y, **kw),
        ("TRexScreeningSelector", "screening_control"): lambda **kw: trexselector.TRexScreeningSelector(X, y, **kw),
        ("TRexTikhonovSelector", "tikhonov_control"):
            lambda **kw: trexselector.TRexTikhonovSelector(X, y, tikhonov_control=tikhonov, **kw),
        ("tikhonov_lambda2_power_rule", "tikhonov_control"):
            lambda **kw: trexselector.tikhonov_lambda2_power_rule(X, y, tikhonov_control=tikhonov, **kw),
        ("gvs_lambda2_power_rule", "gvs_control"): lambda **kw: trexselector.gvs_lambda2_power_rule(X, y, **kw),
    }
    for (owner, keyword), call in calls.items():
        message = (f"The argument trex_control of {owner}() is gone. Use the fields of {keyword}, such as "
                   f"{keyword}.K.")
        with pytest.raises(TypeError, match=re.escape(message)):
            call(trex_control=base)


def test_a_call_in_the_old_argument_order_is_refused(signal_data):
    """1.0 passed the base control behind the control of the method, which is gone: a control in its place
    stops with what to use. The biobank call of 1.0.3, with its control third, runs with a warning on its
    seed."""
    X, y, n, p = signal_data
    base = trexselector.TRexControl()
    tikhonov = _tikhonov_control(p)
    behind = {
        ("TRexDASelector", "da_control"):
            lambda: trexselector.TRexDASelector(X, y, 0.1, trexselector.TRexDAControl(), base, 42),
        ("TRexGVSSelector", "gvs_control"):
            lambda: trexselector.TRexGVSSelector(X, y, 0.1, trexselector.TRexGVSControl(), base, 42),
        ("TRexScreeningSelector", "screening_control"):
            lambda: trexselector.TRexScreeningSelector(X, y, trexselector.TRexScreeningControl(), base, 42),
        ("TRexTikhonovSelector", "tikhonov_control"):
            lambda: trexselector.TRexTikhonovSelector(X, y, 0.1, tikhonov, base, 42),
        ("tikhonov_lambda2_power_rule", "tikhonov_control"):
            lambda: trexselector.tikhonov_lambda2_power_rule(X, y, 0.1, tikhonov, base, 3),
        ("gvs_lambda2_power_rule", "gvs_control"):
            lambda: trexselector.gvs_lambda2_power_rule(X, y, 0.1, trexselector.TRexGVSControl(), base, 3),
    }
    # The same calls with every argument of 1.0 get the same error.
    grid = [0.0, 1.0]
    in_full = {
        ("TRexDASelector", "da_control"):
            lambda: trexselector.TRexDASelector(X, y, 0.1, trexselector.TRexDAControl(), base, 42, False),
        ("TRexGVSSelector", "gvs_control"):
            lambda: trexselector.TRexGVSSelector(X, y, 0.1, trexselector.TRexGVSControl(), base, 42, False),
        ("TRexScreeningSelector", "screening_control"):
            lambda: trexselector.TRexScreeningSelector(X, y, trexselector.TRexScreeningControl(), base, 42, False),
        ("TRexTikhonovSelector", "tikhonov_control"):
            lambda: trexselector.TRexTikhonovSelector(X, y, 0.1, tikhonov, base, 42, False),
        ("tikhonov_lambda2_power_rule", "tikhonov_control"):
            lambda: trexselector.tikhonov_lambda2_power_rule(X, y, 0.1, tikhonov, base, 3, grid, 1.0, False),
        ("gvs_lambda2_power_rule", "gvs_control"):
            lambda: trexselector.gvs_lambda2_power_rule(X, y, 0.1, trexselector.TRexGVSControl(), base, 3, grid,
                                                        1.0, False),
    }
    assert set(in_full) == set(behind)
    for calls in (behind, in_full):
        for (owner, keyword), call in calls.items():
            message = (f"The argument trex_control of {owner}() is gone. Use the fields of {keyword}, such as "
                       f"{keyword}.K and {keyword}.seed.")
            with pytest.raises(TypeError, match=re.escape(message)):
                call()
    # a seed passed by its keyword is checked as well, and a call of today runs
    with pytest.raises(TypeError, match="in the place of seed"):
        trexselector.TRexDASelector(X, y, 0.1, trexselector.TRexDAControl(), seed=base)
    today = trexselector.TRexDAControl(seed=42, verbose=False)
    assert trexselector.TRexDASelector(X.copy(order="F"), y.copy(), today).K == base.K

    control = trexselector.TRexBiobankScreeningControl(K=3)
    old = _one_warning(lambda: trexselector.TRexBiobankScreeningSelector(X.copy(order="F"), y.copy(), control, 42),
                       "The argument seed is deprecated. Use biobank_screening_control.seed.")
    control.seed = 42
    new = trexselector.TRexBiobankScreeningSelector(X.copy(order="F"), y.copy(), control)
    assert old.select().selected_indices == new.select().selected_indices


def test_a_renamed_control_keyword_warns_and_gives_the_same_run(signal_data, fast):
    import numpy as np

    X, y, n, p = signal_data

    def same(a, b):
        return np.array_equal(np.asarray(a), np.asarray(b))

    def screening(**kw):
        return trexselector.TRexScreeningSelector(X.copy(order="F"), y.copy(), **kw).select().selected_var

    control = fast(trexselector.TRexScreeningControl(seed=3, verbose=False))
    old = _one_warning(lambda: screening(screen_control=control),
                       "The argument screen_control is deprecated. Use screening_control.")
    assert same(old, screening(screening_control=control))

    def tikhonov(**kw):
        return trexselector.TRexTikhonovSelector(X.copy(order="F"), y.copy(), **kw).select().selected_var

    control = fast(_tikhonov_control(p))
    control.tFDR = 0.2
    control.seed = 3
    control.verbose = False
    old = _one_warning(lambda: tikhonov(tik_control=control),
                       "The argument tik_control is deprecated. Use tikhonov_control.")
    assert same(old, tikhonov(tikhonov_control=control))

    def rule(**kw):
        return trexselector.tikhonov_lambda2_power_rule(
            X.copy(order="F"), y.copy(), rule_control=trexselector.Lambda2PowerRuleControl(grid=[0.0, 1.0]),
            **kw).counts()

    old = _one_warning(lambda: rule(tik_control=control),
                       "The argument tik_control is deprecated. Use tikhonov_control.")
    assert same(old, rule(tikhonov_control=control))

    def biobank(**kw):
        return trexselector.TRexBiobankScreeningSelector(X.copy(order="F"), y.copy(), **kw).select().selected_indices

    control = fast(trexselector.TRexBiobankScreeningControl(seed=3))
    old = _one_warning(lambda: biobank(bio_ctrl=control),
                       "The argument bio_ctrl is deprecated. Use biobank_screening_control.")
    assert old == biobank(biobank_screening_control=control)

    # The old and the new keyword in one call
    control = fast(trexselector.TRexScreeningControl(seed=3, verbose=False))
    with pytest.raises(TypeError, match="screening_control.*screen_control"):
        screening(screen_control=control, screening_control=control)


def test_the_old_solver_field_of_the_spca_control_warns_and_sets_the_new_one():
    """en_solver was a field of the SPCA control. It is solver_type of the GVS control it derives from."""
    control = trexselector.TRexSPCAControl()
    tenet = trexselector.TSolverType.TENET
    _one_warning(lambda: setattr(control, "en_solver", tenet),
                 "TRexGVSControl.en_solver is deprecated. Use solver_type.")
    assert control.solver_type == tenet


def test_the_old_solver_enumeration_of_the_en_track_is_tsolvertype():
    """ENSolverType was the solver enumeration of the EN track. It is TSolverType now, with the same values."""
    old = _one_warning(lambda: trexselector.ENSolverType, "ENSolverType is deprecated. Use TSolverType.")
    assert old is trexselector.TSolverType
    assert old.TENET_AUG == trexselector.TSolverType.TENET_AUG
