"""The route that pickle takes through a class of the compiled extension.

pybind11 builds an object of a bound class by the route of pickle protocol 2 and higher. For the protocols 0
and 1 Python calls the base type of the extension itself, which ends the process. ``install()`` gives every
bound class a ``__reduce_ex__`` that takes the route of protocol 2 for every protocol, and a subclass that a
user writes inherits it. So a class with pickling pickles under every protocol, and a class without it raises
``TypeError`` under every protocol. A subclass that a user writes raises ``TypeError`` under every protocol, as
under protocol 2, where it ended the process under protocol 0 and 1 before.
"""
from __future__ import annotations

import inspect

from . import _core


def _reduce_ex(self, protocol):
    """The reduction by the route of protocol 2 or higher, which pybind11 builds an object by."""
    return object.__reduce_ex__(self, max(protocol, 2))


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
    """Give every bound class the reduction above, which its subclasses inherit."""
    for cls in bound_classes():
        cls.__reduce_ex__ = _reduce_ex
