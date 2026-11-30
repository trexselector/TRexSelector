"""Deprecation warnings of the package."""
from __future__ import annotations

import functools
import sys
import warnings

_PACKAGE = __name__.partition(".")[0]


def warn_deprecated(old: str, new: str) -> None:
    """Raise the ``FutureWarning`` that ``old`` is deprecated in favour of ``new``.

    The warning is attributed to the first caller outside the package, so it
    points at the user's line also when a wrapper of the package sits between.
    """
    level = 2
    frame = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__", "").partition(".")[0] == _PACKAGE:
        frame = frame.f_back
        level += 1
    warnings.warn(
        f"{old} is deprecated. Use {new}.",
        FutureWarning,
        stacklevel=level,
    )


# ---------------------------------------------------------------------------------------------------
# Old names that stay for one release. Each helper leaves an old name in its place. The old name
# warns with warn_deprecated() and then does what the new name does.
# ---------------------------------------------------------------------------------------------------

def alias_module_names(module, aliases: dict) -> None:
    """Keep old names of a module: reading ``module.old`` warns and gives the object of the new name.

    ``aliases`` maps each old name to its new name in the same module. The function works for a
    module of the package and for a module of the compiled extension. An import of an old name
    (``from module import old``) warns in the same way. The old names stay out of ``dir(module)``.
    """
    aliases = dict(aliases)
    previous = module.__dict__.get("__getattr__")
    module_name = module.__name__

    def __getattr__(name):
        new = aliases.get(name)
        if new is not None:
            # `from package import old` asks twice: the import system first looks whether the name
            # exists, then the import statement reads it. The first look stays silent.
            if sys._getframe(1).f_code.co_name != "_handle_fromlist":
                warn_deprecated(name, new)
            return getattr(module, new)
        if previous is not None:
            return previous(name)
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    module.__getattr__ = __getattr__


def alias_method(cls, old: str, new: str, static: bool = False) -> None:
    """Keep an old method name of a class: ``obj.old(...)`` warns and calls ``obj.new(...)``.

    With ``static`` the old name is a static method, called on the class.
    """
    if static:
        def method(*args, **kwargs):
            warn_deprecated(f"{cls.__name__}.{old}()", f"{cls.__name__}.{new}()")
            return getattr(cls, new)(*args, **kwargs)
    else:
        def method(self, *args, **kwargs):
            warn_deprecated(f"{cls.__name__}.{old}()", f"{new}()")
            return getattr(self, new)(*args, **kwargs)
    method.__name__ = old
    method.__qualname__ = f"{cls.__qualname__}.{old}"
    method.__doc__ = f"Deprecated. Use ``{new}()``."
    setattr(cls, old, staticmethod(method) if static else method)


def alias_property(cls, old: str, new: str) -> None:
    """Keep an old property or field name of a class: reading and writing ``obj.old`` warns and
    reads or writes ``obj.new``."""
    def fget(self):
        warn_deprecated(f"{cls.__name__}.{old}", new)
        return getattr(self, new)

    def fset(self, value):
        warn_deprecated(f"{cls.__name__}.{old}", new)
        setattr(self, new, value)

    setattr(cls, old, property(fget, fset, doc=f"Deprecated. Use ``{new}``."))


def alias_getter(cls, old: str, new: str) -> None:
    """Keep an old getter method of a class whose value is a property now: ``obj.old()`` warns and
    gives ``obj.new``."""
    def method(self):
        warn_deprecated(f"{cls.__name__}.{old}()", new)
        return getattr(self, new)

    method.__name__ = old
    method.__qualname__ = f"{cls.__qualname__}.{old}"
    method.__doc__ = f"Deprecated. Use ``{new}``."
    setattr(cls, old, method)


class _EnumeratorAlias:
    """Descriptor of an old enumerator: reading it on the enumeration warns and gives the new one."""

    def __init__(self, old: str, new: str) -> None:
        self._old = old
        self._new = new
        self.__doc__ = f"Deprecated. Use ``{new}``."

    def __get__(self, obj, objtype=None):
        owner = objtype if objtype is not None else type(obj)
        warn_deprecated(f"{owner.__name__}.{self._old}", f"{owner.__name__}.{self._new}")
        return getattr(owner, self._new)


def alias_enumerator(enum_cls, old: str, new: str) -> None:
    """Keep an old enumerator of an enumeration: ``Enum.old`` warns and gives ``Enum.new``.

    The old spelling is no member of the enumeration: it is absent from ``__members__``, and the
    value it gives carries the new name.
    """
    setattr(enum_cls, old, _EnumeratorAlias(old, new))


def alias_keywords(**old_to_new):
    """Decorator that keeps old keyword names of a function or of ``__init__``.

    ``@alias_keywords(tik_control="tikhonov_control")`` accepts ``tik_control=...`` with a
    warning and passes the value on as ``tikhonov_control``. Giving the old and the new keyword
    in one call is a ``TypeError``.
    """
    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            for old, new in old_to_new.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(f"{function.__qualname__}() got the argument {new!r} and its old name "
                                        f"{old!r}")
                    warn_deprecated(f"The argument {old}", new)
                    kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)

        return wrapper

    return decorate
