"""
The old names of the package stay for one release.

Every old name of the tables in ``trexselector._aliases`` still works: it warns with one
FutureWarning that names the new name and points at the caller, and it gives what the new name gives.
The tests walk the tables, so a name that joins a table is tested without a line here.
"""
import functools
import importlib
import warnings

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


def _check_the_old_getters(obj, names, at_least):
    """Every old name of the table that the object has gives what the new name gives, with one warning.
    A method that needs an argument is left to the test of its own."""
    cls = type(obj)
    compared = 0
    for old, new in names.items():
        if not hasattr(cls, new):
            assert not hasattr(cls, old), f"{cls.__name__}.{old} without {new}"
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
        present = [old for old, new in names.items() if hasattr(cls, new)]
        assert present, f"{class_name} has none of its table"
        for old in present:
            assert callable(cls.__dict__[old]) and cls.__dict__[old].__name__ == old


def test_old_methods_of_a_tsolver_give_what_the_new_ones_give(solver_data):
    from trexselector.tsolvers.ad.lars_based import TSolverENET, TSolverLARS

    X, D, y, n, p = solver_data
    for solver_class, at_least in ((TSolverLARS, 25), (TSolverENET, 25)):
        solver = solver_class(X.copy(order="F"), D.copy(order="F"), y.copy())
        solver.execute_step(2, False)
        names = _aliases.METHODS_WHERE_PRESENT[(solver_class.__module__, solver_class.__name__)]
        _check_the_old_getters(solver, names, at_least)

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
