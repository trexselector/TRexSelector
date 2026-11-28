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
