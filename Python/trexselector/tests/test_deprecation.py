"""
The deprecation warning of the package and the old names that stay for one release.

``trexselector._deprecation.warn_deprecated`` raises one FutureWarning that names the old name and
its replacement, and it attributes the warning to the first caller outside the package. The helpers
``alias_module_names``, ``alias_method``, ``alias_getter``, ``alias_property``, ``alias_enumerator`` and
``alias_keywords`` leave an old name in its place: it warns and then does what the new name does.
``trexselector._aliases`` holds the tables of the old names and puts them in place at import.
"""
import importlib
import inspect
import types
import warnings

import pytest

import trexselector
from trexselector import _aliases
from trexselector._core import utils as core_utils
from trexselector._deprecation import (
    alias_enumerator,
    alias_getter,
    alias_keywords,
    alias_method,
    alias_module_functions,
    alias_module_names,
    alias_property,
    keyword_records,
    public_module_name,
    refuse_earlier_order,
    removed_keywords,
    warn_deprecated,
)
from trexselector.ml_methods import ZScoreScaler


def _deprecations(fn):
    """Run fn and return the FutureWarnings it raised."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fn()
    return [w for w in record if issubclass(w.category, FutureWarning)]


def test_warning_names_the_old_name_and_the_replacement():
    record = _deprecations(lambda: warn_deprecated("old_name", "new_name"))
    assert len(record) == 1
    assert str(record[0].message) == "old_name is deprecated. Use new_name."


def test_warning_is_attributed_to_the_caller_outside_the_package():
    record = _deprecations(lambda: warn_deprecated("old_name", "new_name"))
    assert record[0].filename == __file__


def test_warning_turned_into_an_error_raises():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(FutureWarning, match="old_name is deprecated"):
            warn_deprecated("old_name", "new_name")


# ---------------------------------------------------------------------------------------------------
# Old names that stay for one release
# ---------------------------------------------------------------------------------------------------

def _one_warning(fn, message):
    """Run fn, check that it raised exactly one FutureWarning with this text at this file, return its value."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        value = fn()
    found = [w for w in record if issubclass(w.category, FutureWarning)]
    assert [str(w.message) for w in found] == [message]
    assert found[0].filename == __file__
    return value


def _silent(fn):
    """Run fn, check that it raised no FutureWarning, return its value."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        value = fn()
    assert not [w for w in record if issubclass(w.category, FutureWarning)]
    return value


def test_module_alias_gives_the_object_of_the_new_name():
    module = types.ModuleType("demo_module")
    module.NewName = object()
    alias_module_names(module, {"OldName": "NewName"})

    assert _one_warning(lambda: module.OldName, "OldName is deprecated. Use NewName.") is module.NewName
    assert _silent(lambda: module.NewName) is module.NewName
    assert "OldName" not in dir(module)
    with pytest.raises(AttributeError, match="module 'demo_module' has no attribute 'Missing'"):
        module.Missing


def test_module_alias_keeps_an_earlier_one():
    module = types.ModuleType("demo_module")
    module.A, module.B = object(), object()
    alias_module_names(module, {"OldA": "A"})
    alias_module_names(module, {"OldB": "B"})

    assert _one_warning(lambda: module.OldA, "OldA is deprecated. Use A.") is module.A
    assert _one_warning(lambda: module.OldB, "OldB is deprecated. Use B.") is module.B


def test_module_alias_of_a_name_that_moved_names_both_modules():
    old_home = types.ModuleType("demo_package._core.utils")
    new_home = types.ModuleType("demo_package._core.metrics")
    new_home.new_name = object()
    old_home.kept = object()
    alias_module_names(old_home, {"old_name": "new_name"}, moved_to=new_home)

    text = "demo_package.utils.old_name is deprecated. Use demo_package.metrics.new_name."
    assert _one_warning(lambda: old_home.old_name, text) is new_home.new_name
    assert _silent(lambda: old_home.kept) is old_home.kept
    assert "old_name" not in dir(old_home)
    assert not hasattr(old_home, "new_name")
    assert public_module_name("demo_package._core.utils") == "demo_package.utils"
    assert public_module_name("demo_package.metrics") == "demo_package.metrics"


def test_an_import_of_an_old_name_warns_once_when_aliases_are_chained(monkeypatch):
    # The import system looks twice at a name of `from package import name`: first whether the name
    # exists, then the import statement reads it. The first look has to stay silent also when it
    # reaches the alias through the ones that were put on the module later. Only a package gets the
    # first look, so the module of this test has a __path__.
    module = types.ModuleType("trexselector._alias_demo")
    module.__path__ = []
    module.NewName = object()
    monkeypatch.setitem(importlib.sys.modules, module.__name__, module)
    alias_module_names(module, {"InnerName": "NewName"})
    alias_module_names(module, {"MiddleName": "NewName"})
    alias_module_functions(module, {"outer_function": (len, "len()")})

    def import_inner():
        from trexselector._alias_demo import InnerName
        return InnerName

    def import_all():
        from trexselector._alias_demo import InnerName, MiddleName, outer_function
        return InnerName, MiddleName, outer_function

    assert _one_warning(import_inner, "InnerName is deprecated. Use NewName.") is module.NewName
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert import_all() == (module.NewName, module.NewName, len)
    assert [str(w.message) for w in record] == ["InnerName is deprecated. Use NewName.",
                                                "MiddleName is deprecated. Use NewName.",
                                                "outer_function is deprecated. Use len()."]
    # an attribute read through the chain warns once as well
    assert _one_warning(lambda: module.InnerName, "InnerName is deprecated. Use NewName.") is module.NewName


def test_module_function_alias_warns_with_the_call_to_write_now():
    module = types.ModuleType("demo_module")
    module.NewName = object()

    def stand_in(a, b):
        return b, a

    alias_module_names(module, {"OldName": "NewName"})
    alias_module_functions(module, {"old_function": (stand_in, "Demo.new(b, a)")})

    text = "old_function is deprecated. Use Demo.new(b, a)."
    function = _one_warning(lambda: module.old_function, text)
    assert function is stand_in
    assert _silent(lambda: function(1, 2)) == (2, 1)
    assert "old_function" not in dir(module)
    # the earlier alias of the module stays
    assert _one_warning(lambda: module.OldName, "OldName is deprecated. Use NewName.") is module.NewName
    with pytest.raises(AttributeError, match="module 'demo_module' has no attribute 'Missing'"):
        module.Missing


def test_module_alias_works_for_a_module_of_the_extension_and_for_an_import():
    saved = core_utils.__dict__.get("__getattr__")
    try:
        alias_module_names(core_utils, {"OldAccessMode": "AccessMode"})

        def import_old():
            from trexselector._core.utils import OldAccessMode
            return OldAccessMode

        assert _one_warning(import_old, "OldAccessMode is deprecated. Use AccessMode.") is core_utils.AccessMode
        assert importlib.import_module("trexselector._core.utils") is core_utils
    finally:
        if saved is None:
            del core_utils.__getattr__
        else:
            core_utils.__getattr__ = saved


def test_method_alias_calls_the_new_method():
    class Demo:
        def new_name(self, a, b=2):
            return ("new", a, b)

        @staticmethod
        def make(value):
            return ("made", value)

    alias_method(Demo, "oldName", "new_name")
    alias_method(Demo, "Make", "make", static=True)
    demo = Demo()

    assert _one_warning(lambda: demo.oldName(1, b=5), "Demo.oldName() is deprecated. Use new_name().") == ("new", 1, 5)
    assert _silent(lambda: demo.new_name(1)) == ("new", 1, 2)
    assert _one_warning(lambda: Demo.Make(3), "Demo.Make() is deprecated. Use Demo.make().") == ("made", 3)
    assert Demo.oldName.__name__ == "oldName"
    assert "Deprecated" in Demo.oldName.__doc__


def test_method_alias_works_on_a_class_of_the_extension():
    try:
        alias_method(ZScoreScaler, "oldIsFitted", "is_fitted")
        scaler = ZScoreScaler()
        message = "ZScoreScaler.oldIsFitted() is deprecated. Use is_fitted()."
        assert _one_warning(lambda: scaler.oldIsFitted(), message) is False
        assert _silent(lambda: scaler.is_fitted()) is False
    finally:
        del ZScoreScaler.oldIsFitted


def test_getter_alias_gives_the_value_of_the_property():
    class Demo:
        @property
        def new_field(self):
            return 4

    alias_getter(Demo, "getNewField", "new_field")
    demo = Demo()

    assert _one_warning(lambda: demo.getNewField(), "Demo.getNewField() is deprecated. Use new_field.") == 4
    assert _silent(lambda: demo.new_field) == 4
    assert Demo.getNewField.__name__ == "getNewField"
    assert "Deprecated" in Demo.getNewField.__doc__


def test_property_alias_reads_and_writes_the_new_property():
    class Demo:
        new_field = 1

    alias_property(Demo, "old_field", "new_field")
    demo = Demo()
    message = "Demo.old_field is deprecated. Use new_field."

    assert _one_warning(lambda: demo.old_field, message) == 1
    _one_warning(lambda: setattr(demo, "old_field", 7), message)
    assert _silent(lambda: demo.new_field) == 7


def test_property_alias_works_on_a_control_of_the_extension():
    control_class = trexselector.TRexControl
    try:
        alias_property(control_class, "old_K", "K")
        control = control_class()
        message = f"{control_class.__name__}.old_K is deprecated. Use K."
        _one_warning(lambda: setattr(control, "old_K", 7), message)
        assert _silent(lambda: control.K) == 7
        assert _one_warning(lambda: control.old_K, message) == 7
    finally:
        del control_class.old_K


def test_enumerator_alias_gives_the_new_enumerator():
    access_mode = core_utils.AccessMode
    first = next(iter(access_mode.__members__))
    try:
        alias_enumerator(access_mode, "OldSpelling", first)
        message = f"AccessMode.OldSpelling is deprecated. Use AccessMode.{first}."
        assert _one_warning(lambda: access_mode.OldSpelling, message) == getattr(access_mode, first)
        assert "OldSpelling" not in access_mode.__members__
        assert _silent(lambda: getattr(access_mode, first)).name == first
    finally:
        del access_mode.OldSpelling


def test_keyword_alias_passes_the_value_on_under_the_new_name():
    @alias_keywords(old_control="new_control", old_seed="seed")
    def run(X, new_control=None, seed=-1):
        return (X, new_control, seed)

    assert _one_warning(lambda: run(1, old_control="c"), "The argument old_control is deprecated. Use new_control.") \
        == (1, "c", -1)
    assert _silent(lambda: run(1, new_control="c", seed=3)) == (1, "c", 3)
    assert _silent(lambda: run(1, "c", 3)) == (1, "c", 3)
    assert run.__name__ == "run"
    with pytest.raises(TypeError, match="got the argument 'new_control' and its old name 'old_control'"):
        run(1, new_control="a", old_control="b")


def test_the_keyword_decorators_record_their_keywords():
    @alias_keywords(old_a="a")
    @removed_keywords(gone_b="the argument b")
    @alias_keywords(old_c="c")
    def function(a=1, b=2, c=3):
        return a, b, c

    assert keyword_records(function) == ({"old_a": "a", "old_c": "c"}, {"gone_b": "the argument b"})
    assert keyword_records(len) == ({}, {})
    # the records describe what the decorators do
    assert _one_warning(lambda: function(old_c=9), "The argument old_c is deprecated. Use c.") == (1, 2, 9)
    with pytest.raises(TypeError, match="The argument gone_b of .*function\\(\\) is gone. Use the argument b."):
        function(gone_b=5)


def test_an_earlier_argument_order_is_refused_before_python_counts_the_arguments():
    class Control:
        pass

    @refuse_earlier_order("seed", Control, "the fields of the control")
    def function(data, control=None, seed=-1):
        return data, seed

    text = ".*function\\(\\) got a Control in the place of seed, the argument order of an earlier version. " \
           "Use the fields of the control."
    for call in (lambda: function(1, Control(), Control()),            # the earlier order
                 lambda: function(1, Control(), Control(), 7),         # with one argument more than today
                 lambda: function(1, seed=Control())):
        with pytest.raises(TypeError, match=text):
            call()
    assert function(1, Control(), 7) == (1, 7)
    assert function(1) == (1, -1)
    # any other wrong call is worded by Python
    with pytest.raises(TypeError, match="positional arguments but 4 were given"):
        function(1, Control(), 7, 8)
    assert list(inspect.signature(function).parameters) == ["data", "control", "seed"]


def test_every_old_name_of_the_tables_has_its_target():
    assert _aliases.missing_targets() == []


def test_install_puts_the_tables_in_place_and_can_be_switched_off(monkeypatch):
    module = types.ModuleType("trexselector._alias_demo")

    class Demo:
        def new_name(self):
            return "new"

        new_field = 1

    module.Demo, module.NewName = Demo, object()
    monkeypatch.setitem(importlib.sys.modules, module.__name__, module)
    for table, names in ((_aliases.MODULE_NAMES, {module.__name__: {"OldName": "NewName"}}),
                         (_aliases.METHODS, {(module.__name__, "Demo"): {"oldName": "new_name"}}),
                         (_aliases.PROPERTIES, {(module.__name__, "Demo"): {"old_field": "new_field"}})):
        for key, value in names.items():
            monkeypatch.setitem(table, key, value)

    monkeypatch.setenv(_aliases.SKIP_VARIABLE, "1")
    _aliases.install()
    assert not hasattr(Demo, "oldName")
    assert not hasattr(module, "__getattr__")

    monkeypatch.delenv(_aliases.SKIP_VARIABLE)
    assert _aliases.missing_targets() == []
    _aliases.install()
    assert _one_warning(lambda: module.OldName, "OldName is deprecated. Use NewName.") is module.NewName
    assert _one_warning(lambda: Demo().oldName(), "Demo.oldName() is deprecated. Use new_name().") == "new"
    assert _one_warning(lambda: Demo().old_field, "Demo.old_field is deprecated. Use new_field.") == 1

    monkeypatch.setitem(_aliases.METHODS, (module.__name__, "Demo"), {"oldName": "gone"})
    assert _aliases.missing_targets() == ["trexselector._alias_demo.Demo.gone"]
