"""The old names of the package and what each one is called now.

The naming pass gives the package the names that C++ and R carry as well. Every old name stays for
one release: it warns with a ``FutureWarning`` that names the new name, and then it does what the new
name does. The tables of this module hold the old names, and ``install()`` puts them in place when
the package is imported.

A table is keyed by the module of the new name, and for the members of a class by ``(module, class)``.
"""
from __future__ import annotations

import importlib
import os

from ._deprecation import alias_enumerator, alias_method, alias_module_names, alias_property

# module -> {old name: new name}: classes, enumerations and functions of a module
MODULE_NAMES: dict[str, dict[str, str]] = {}

# (module, class) -> {old name: new name}
METHODS: dict[tuple[str, str], dict[str, str]] = {}
STATIC_METHODS: dict[tuple[str, str], dict[str, str]] = {}
PROPERTIES: dict[tuple[str, str], dict[str, str]] = {}
ENUMERATORS: dict[tuple[str, str], dict[str, str]] = {}

# The stub generator reads the classes as they are at run time. With this variable set the old names are
# left out, so the stubs describe the new names alone and a type checker points at every old name.
SKIP_VARIABLE = "TREXSELECTOR_NO_OLD_NAMES"


def install() -> None:
    """Put every old name of the tables in place. Called once, at the end of the package import."""
    if os.environ.get(SKIP_VARIABLE):
        return
    for module_name, names in MODULE_NAMES.items():
        alias_module_names(importlib.import_module(module_name), names)
    for table, alias in ((METHODS, alias_method), (PROPERTIES, alias_property), (ENUMERATORS, alias_enumerator)):
        for (module_name, class_name), names in table.items():
            cls = getattr(importlib.import_module(module_name), class_name)
            for old, new in names.items():
                alias(cls, old, new)
    for (module_name, class_name), names in STATIC_METHODS.items():
        cls = getattr(importlib.import_module(module_name), class_name)
        for old, new in names.items():
            alias_method(cls, old, new, static=True)


def missing_targets() -> list[str]:
    """The new names of the tables that do not exist. An empty list when every old name has its target."""
    missing = []
    for module_name, names in MODULE_NAMES.items():
        module = importlib.import_module(module_name)
        missing += [f"{module_name}.{new}" for new in names.values() if not hasattr(module, new)]
    for table in (METHODS, STATIC_METHODS, PROPERTIES, ENUMERATORS):
        for (module_name, class_name), names in table.items():
            cls = getattr(importlib.import_module(module_name), class_name, None)
            if cls is None:
                missing.append(f"{module_name}.{class_name}")
                continue
            missing += [f"{module_name}.{class_name}.{new}" for new in names.values() if not hasattr(cls, new)]
    return missing
