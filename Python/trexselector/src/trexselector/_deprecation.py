"""Deprecation warnings of the package."""
from __future__ import annotations

import functools
import inspect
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

def alias_module_names(module, aliases: dict, moved_to=None) -> None:
    """Keep old names of a module: reading ``module.old`` warns and gives the object of the new name.

    ``aliases`` maps each old name to its new name in the same module. The function works for a
    module of the package and for a module of the compiled extension. An import of an old name
    (``from module import old``) warns in the same way. The old names stay out of ``dir(module)``.

    With ``moved_to``, a module, the new names live there. The warning then names both with their
    public module, ``package.utils.old`` and ``package.metrics.new``.
    """
    aliases = dict(aliases)
    target = module if moved_to is None else moved_to
    old_prefix = "" if moved_to is None else public_module_name(module.__name__) + "."
    new_prefix = "" if moved_to is None else public_module_name(moved_to.__name__) + "."

    def resolve(name):
        new = aliases.get(name)
        if new is None:
            return None
        return old_prefix + name, new_prefix + new, getattr(target, new)

    _chain_module_getattr(module, resolve)


def alias_module_functions(module, functions: dict) -> None:
    """Keep old functions of a module whose replacement is called in another way.

    ``functions`` maps each old name to ``(function, use)``. Reading ``module.old`` warns that the
    old name is deprecated in favour of ``use``, the call to write now, and gives ``function``,
    which takes the old arguments and forwards them. The old names stay out of ``dir(module)``.
    """
    functions = dict(functions)

    def resolve(name):
        entry = functions.get(name)
        if entry is None:
            return None
        function, use = entry
        return name, use, function

    _chain_module_getattr(module, resolve)


def _chain_module_getattr(module, resolve) -> None:
    """Put a ``__getattr__`` on a module, in front of an earlier one.

    ``resolve(name)`` gives ``(old text, new text, object)`` for an old name and ``None`` for any
    other name, which then goes to the earlier ``__getattr__`` or raises ``AttributeError``.
    """
    previous = module.__dict__.get("__getattr__")
    module_name = module.__name__

    def __getattr__(name):
        found = resolve(name)
        if found is not None:
            old_text, new_text, value = found
            # `from package import old` asks twice: the import system first looks whether the name
            # exists, then the import statement reads it. The first look stays silent. It may
            # arrive through an alias that was put on the module later, so those frames are passed.
            caller = sys._getframe(1)
            while caller.f_code is __getattr__.__code__ and caller.f_back is not None:
                caller = caller.f_back
            if caller.f_code.co_name != "_handle_fromlist":
                warn_deprecated(old_text, new_text)
            return value
        if previous is not None:
            return previous(name)
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    module.__getattr__ = __getattr__


def public_module_name(module_name: str) -> str:
    """The name under which a user imports a module: a module of the compiled extension is named by
    the module of the package that exports it (``package._core.utils`` is ``package.utils``)."""
    return module_name.replace("._core", "", 1)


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

    # The keyword constructor of a control reads the field of an old name here
    fget.__alias_of__ = new
    setattr(cls, old, property(fget, fset, doc=f"Deprecated. Use ``{new}``."))


def alias_items(cls, items: dict) -> None:
    """Keep the old dict reads of a result that was a dict: ``obj["old"]`` warns and gives the value at
    the new place, a dotted path of attributes such as ``params.X_means``. A key that the dict did not
    have raises ``KeyError``."""
    def getitem(self, key):
        if key not in items:
            raise KeyError(key)
        path = items[key]
        warn_deprecated(f'{cls.__name__}["{key}"]', f"{cls.__name__}.{path}")
        return functools.reduce(getattr, path.split("."), self)

    cls.__getitem__ = getitem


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

        wrapper.__old_keywords__ = dict(old_to_new)
        return wrapper

    return decorate


def alias_keywords_of(owner, name: str, old_to_new: dict) -> None:
    """Keep old keyword names of ``owner.name``, a function of a module or a method of a class.

    The function is replaced by a wrapper that accepts an old keyword with a warning. A module of the
    package that holds the same function under the same name gets the wrapper as well. A static
    method of a class stays a static method.
    """
    original = getattr(owner, name)
    wrapper = alias_keywords(**old_to_new)(original)
    static = isinstance(owner, type) and isinstance(inspect.getattr_static(owner, name), staticmethod)
    setattr(owner, name, staticmethod(wrapper) if static else wrapper)
    if isinstance(owner, type(sys)):
        for module_name, module in list(sys.modules.items()):
            if module_name.partition(".")[0] == _PACKAGE and module.__dict__.get(name) is original:
                setattr(module, name, wrapper)


# ---------------------------------------------------------------------------------------------------
# Names that are gone. A name whose way of use left with it has no alias. It raises an error that
# names what to use.
# ---------------------------------------------------------------------------------------------------

def gone_text(old: str, use: str) -> str:
    """The text of the error for a name that is gone."""
    return f"{old} is gone. Use {use}."


def removed_property(cls, old: str, use: str) -> None:
    """Mark a field of a class as gone: reading or writing ``obj.old`` raises ``AttributeError``
    with what to use. The text names the class of the object, also a derived one."""
    def refuse(self, *value):
        raise AttributeError(gone_text(f"{type(self).__name__}.{old}", use))

    setattr(cls, old, property(refuse, refuse, doc=f"Gone. Use {use}."))


def removed_keywords(**old_to_use):
    """Decorator for keywords of a function or of ``__init__`` that are gone.

    ``@removed_keywords(trex_control="the fields of da_control")`` raises ``TypeError`` with what
    to use when a call passes ``trex_control=...``. ``None``, the default of 1.0.3, passes in silence.
    """
    def decorate(function):
        owner = function.__qualname__.removesuffix(".__init__")

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            for old, use in old_to_use.items():
                if old in kwargs:
                    if kwargs[old] is not None:
                        raise TypeError(gone_text(f"The argument {old} of {owner}()", use))
                    del kwargs[old]
            return function(*args, **kwargs)

        wrapper.__gone_keywords__ = dict(old_to_use)
        return wrapper

    return decorate


def keyword_records(function) -> tuple[dict, dict]:
    """The old keywords of a function or of ``__init__``: those that warn, ``{old: new}``, and those
    that are gone, ``{old: what to use}``, as the decorators of this module recorded them."""
    aliases, gone = {}, {}
    while function is not None:
        aliases.update(getattr(function, "__old_keywords__", {}))
        gone.update(getattr(function, "__gone_keywords__", {}))
        function = getattr(function, "__wrapped__", None)
    return aliases, gone


def refuse_earlier_order(place: str, kinds, use: str):
    """Decorator that refuses a call in an earlier argument order with ``TypeError``.

    The earlier order is recognized by an object of ``kinds`` in the place of the argument
    ``place``, for example a control where the seed stands now. The check runs before Python
    counts the arguments, so a call of an earlier version that passes one argument more than the
    function takes today gets the same error and not the count.
    """
    def decorate(function):
        owner = function.__qualname__.removesuffix(".__init__")
        index = list(inspect.signature(function).parameters).index(place)

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if len(args) > index:
                refuse_old_call(owner, args[index], kinds, place, use)
            elif place in kwargs:
                refuse_old_call(owner, kwargs[place], kinds, place, use)
            return function(*args, **kwargs)

        return wrapper

    return decorate


def required_arguments(*names, reason: str, use: str, earlier_kinds=()):
    """Decorator for arguments that a function or ``__init__`` requires since this release.

    A call without one of ``names`` raises ``TypeError`` with ``reason`` and what to use, where
    Python would only name the missing arguments. So does a call that passes an object of
    ``earlier_kinds`` in the place of one of them, the argument order of an earlier version. Any
    other wrong call is worded by Python.
    """
    def decorate(function):
        owner = function.__qualname__.removesuffix(".__init__")
        signature = inspect.signature(function)

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            try:
                given = signature.bind_partial(*args, **kwargs).arguments
            except TypeError:
                return function(*args, **kwargs)
            for name in names:
                if name in given:
                    refuse_old_call(owner, given[name], earlier_kinds, name, use)
            missing = [name for name in names if name not in given]
            if missing:
                raise TypeError(f"{owner}() got no {' and no '.join(missing)}: {reason}. Use {use}.")
            return function(*args, **kwargs)

        return wrapper

    return decorate


def refuse_arguments(reason: str, use: str):
    """Decorator for a method that takes no arguments any more: a call with arguments raises
    ``TypeError`` with ``reason`` and what to use."""
    def decorate(function):
        @functools.wraps(function)
        def wrapper(self, *args, **kwargs):
            if args or kwargs:
                raise TypeError(f"{function.__qualname__}() takes no arguments: {reason}. Use {use}.")
            return function(self)

        return wrapper

    return decorate


def refuse_old_call(owner: str, value, kinds, place: str, use: str) -> None:
    """Refuse a call of an old argument order with ``TypeError``.

    The old order is recognized by ``value``, the argument in the place of ``place``, when it is an
    object of one of ``kinds``, for example a control where the seed stands now.
    """
    if isinstance(value, kinds):
        raise TypeError(f"{owner}() got {_article(type(value).__name__)} {type(value).__name__} in the place of "
                        f"{place}, the argument order of an earlier version. Use {use}.")


def _article(word: str) -> str:
    """'a' or 'an' before a word."""
    return "an" if word[:1].lower() in "aeiou" else "a"


def _package_class(kind: type) -> type:
    """The class of the package that ``kind`` counts as: itself, or for a subclass that a user wrote the
    nearest base that the package defines. A class without such a base counts as itself."""
    package = __name__.partition(".")[0]
    for base in kind.__mro__:
        if (getattr(base, "__module__", None) or "").partition(".")[0] == package:
            return base
    return kind


# ---------------------------------------------------------------------------------------------------
# The calls of 1.0.3 that took the target, the seed and the output as arguments
# ---------------------------------------------------------------------------------------------------

# The arguments of 1.0.3 that are fields of the control now, and those of the rule control
RUN_FIELDS = ("tFDR", "M", "seed", "verbose")
RULE_FIELDS = ("grid", "knee_tolerance")


def run_arguments(control: str, released: tuple, make_control, control_kinds, *, n_data: int = 2,
                  rule: tuple | None = None, released_missing: dict | None = None, base_slot: str | None = None,
                  base_use: str = "", released_keyword: str | None = None):
    """Decorator for a selector or a power rule of today, which takes the data and one control (and a
    power rule its rule control): the call of 1.0.3 runs for one release.

    ``released`` is the order of the arguments of 1.0.3 behind the data, the name ``control`` included.
    A call whose first argument behind the data is a control, or ``None``, or that has none, is a call
    of today. Every other call is read in the order of 1.0.3. Each argument of ``RUN_FIELDS`` (and of
    ``RULE_FIELDS`` for a power rule) warns with ``FutureWarning`` and goes into a copy of the control
    of the call, or of ``make_control()``, so the control of the caller stays unchanged. ``M`` counts
    only for a control that has it. ``base_slot`` is the place of the base control of 1.0.3 in
    ``released``, which is gone: ``None`` there passes, a control raises ``TypeError`` with
    ``base_use``. ``released_missing`` holds the values a call of 1.0.3 had without the argument, where
    they differ from the control (the power rules ran with seed 0 and quiet). Such a value goes only
    into a field that the control has at its default, so a seed that the control sets stays. ``rule``
    is ``(name, rule_kind)`` of the rule control. ``released_keyword`` is the old keyword of the control,
    which marks a call of 1.0.3: it warns, gives the control, and the call keeps ``released_missing``.
    """
    import copy

    kinds = control_kinds if isinstance(control_kinds, tuple) else (control_kinds,)
    run_fields = tuple(name for name in RUN_FIELDS if name != "M" or hasattr(kinds[0], "M"))
    fields = run_fields + (RULE_FIELDS if rule else ())
    data = ("X", "y")[:n_data]

    def decorate(function):
        owner = function.__qualname__.removesuffix(".__init__")
        is_method = function.__qualname__.endswith(".__init__")
        order = f"{owner}({', '.join(data + tuple(released))})"

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            lead = 1 if is_method else 0
            head = args[:lead + n_data]
            rest = list(args[lead + n_data:])
            values = {}
            given_control = kwargs.pop(control, None)
            given_rule = kwargs.pop(rule[0], None) if rule else None
            released_call = False
            if released_keyword is not None and released_keyword in kwargs:
                if given_control is not None:
                    raise TypeError(f"{owner}() got the argument {control!r} and its old name {released_keyword!r}")
                warn_deprecated(f"The argument {released_keyword}", control)
                given_control = kwargs.pop(released_keyword)
                released_call = True
            # Every control has the field tFDR, so a control of a wrong class is a call of today and
            # gets the text of the class below, and so does a rule control in the place of the control
            today = not rest or ((rest[0] is None or hasattr(type(rest[0]), "tFDR")
                                  or (rule is not None and isinstance(rest[0], rule[1])))
                                 and len(rest) <= (2 if rule else 1)
                                 and (len(rest) < 2 or rest[1] is None or isinstance(rest[1], rule[1])))
            if today:
                if rest and given_control is not None:
                    raise TypeError(f"{owner}() got multiple values for argument '{control}'")
                if len(rest) > 1 and given_rule is not None:
                    raise TypeError(f"{owner}() got multiple values for argument '{rule[0]}'")
                given_control = rest[0] if rest else given_control
                given_rule = rest[1] if len(rest) > 1 else given_rule
            else:
                if len(rest) > len(released):
                    raise TypeError(f"{owner}() takes {lead + n_data + len(released)} positional arguments "
                                    f"in the order of 1.0.3, but {lead + n_data + len(rest)} were given")
                for name, value in zip(released, rest):
                    if name == control:
                        if given_control is not None:
                            raise TypeError(f"{owner}() got multiple values for argument '{control}'")
                        given_control = value
                    elif name == base_slot:
                        if value is not None and hasattr(type(value), "tFDR"):
                            raise TypeError(gone_text(f"The argument {base_slot} of {owner}()", base_use))
                        if value is not None:
                            kind = type(value).__name__
                            raise TypeError(f"{owner}() got {_article(kind)} {kind} in the place of {base_slot}, the "
                                            f"base control of 1.0.3, in the order {order}. Pass None there, or "
                                            f"pass the arguments by keyword.")
                    else:
                        values[name] = value
            for name in list(kwargs):
                if name in fields:
                    values[name] = kwargs.pop(name)
            seed = values.get("seed")
            if base_slot is not None and seed is not None and hasattr(type(seed), "tFDR"):
                kind = type(seed).__name__
                raise TypeError(f"{owner}() got {_article(kind)} {kind} in the place of seed, the argument order "
                                f"of an earlier version. Use {base_use}.")
            # A subclass that a user wrote counts as its class of the package: it adds no field of the library
            counted = _package_class(type(given_control))
            if given_control is not None and counted not in kinds:
                if issubclass(counted, kinds):
                    # A derived control: the selector would drop its own fields
                    kind = counted.__name__
                    raise TypeError(f"{owner}() takes {_article(kinds[0].__name__)} {kinds[0].__name__}. "
                                    f"{_article(kind).capitalize()} {kind} belongs to "
                                    f"{kind.removesuffix('Control')}Selector.")
                kind = type(given_control).__name__
                raise TypeError(f"{owner}() got {_article(kind)} {kind} in the place of {control}. "
                                f"Use {owner}(<data>, {control}) with the fields of the control.")
            if not values and not released_call:
                if rule:
                    kwargs[rule[0]] = given_rule
                return function(*head, **{control: given_control}, **kwargs)
            for name in values:
                where = f"{rule[0]}.{name}" if name in RULE_FIELDS else f"{control}.{name}"
                warn_deprecated(f"The argument {name}", where)
            run = copy.copy(given_control if given_control is not None else make_control())
            default = _package_class(type(run))() if released_missing else None
            for name in run_fields:
                if name in values:
                    setattr(run, name, values[name])
                elif released_missing and name in released_missing \
                        and getattr(run, name) == getattr(default, name):
                    setattr(run, name, released_missing[name])
            if rule:
                rule_control = copy.copy(given_rule) if given_rule is not None else rule[1]()
                for name in RULE_FIELDS:
                    if values.get(name) is not None:
                        value = values[name]
                        setattr(rule_control, name, [float(v) for v in value] if name == "grid" else float(value))
                kwargs[rule[0]] = rule_control
            return function(*head, **{control: run}, **kwargs)

        return wrapper

    return decorate
