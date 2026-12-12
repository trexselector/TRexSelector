"""The route that pickle takes through a class of the compiled extension.

pybind11 builds an object of a bound class by the route of pickle protocol 2 and higher. For the protocols 0
and 1 Python calls the base type of the extension itself, which ends the process. ``install()`` registers a
reduction for every bound class in ``copyreg``, where ``pickle`` and ``copy`` look first, and the reduction
takes the route of protocol 2. So a class with pickling pickles under every protocol, and a class without it
raises ``TypeError`` under every protocol. The classes themselves stay as the extension defines them.
"""
from __future__ import annotations

import copyreg
import inspect

from . import _core


def _reduce(bound):
    """The reduction of a bound object, by the route of protocol 2."""
    return bound.__reduce_ex__(2)


def bound_classes(module=_core, seen=None) -> list[type]:
    """The classes that the extension binds, in this module and in the modules below it."""
    seen = set() if seen is None else seen
    classes = []
    for _, member in inspect.getmembers(module):
        if inspect.ismodule(member):
            if member.__name__.startswith(_core.__name__) and member.__name__ not in seen:
                seen.add(member.__name__)
                classes.extend(bound_classes(member, seen))
        elif inspect.isclass(member) and type(member).__name__ == "pybind11_type":
            classes.append(member)
    # A class that two modules export counts once
    return list(dict.fromkeys(classes))


def install() -> None:
    """Register the reduction above for every bound class."""
    for cls in bound_classes():
        copyreg.pickle(cls, _reduce)
