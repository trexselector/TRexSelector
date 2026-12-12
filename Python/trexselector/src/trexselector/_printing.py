"""The printed form of the selectors, the results and the records.

A selector prints its kind, the size of its data and, after a run, its selection. A result or a record prints
its fields in the order of the C++ structure, one line each, as the R package prints them.
"""
from __future__ import annotations

import numpy as np

SELECTOR_LABELS = {
    "TRexSelector": "T-Rex selector",
    "TRexDASelector": "T-Rex+DA selector",
    "TRexGVSSelector": "T-Rex+GVS selector",
    "TRexScreeningSelector": "T-Rex+Screening selector",
    "TRexTikhonovSelector": "T-Rex+Tikhonov selector",
    "TRexSPCASelector": "T-Rex+SPCA selector",
    "TRexBiobankScreeningSelector": "biobank screening selector",
}

NOT_RUN_YET = "Not run yet: call select()."
NO_LONGER_RUNS = "No selection, and this selector can no longer run: construct a new one."


def selector_header(selector, shape, *parts: str) -> str:
    """The first line of the print of a selector: its class, its kind and the size of its data."""
    label = next(SELECTOR_LABELS[cls.__name__] for cls in type(selector).__mro__ if cls.__name__ in SELECTOR_LABELS)
    sizes = [f"n = {shape[0]}", f"p = {shape[1]}", *parts]
    return f"<{type(selector).__name__}> {label}, {', '.join(sizes)}"


def no_selection_line(selector) -> str:
    """The line of a selector without a selection: it waits for its run, or it can no longer run."""
    return NOT_RUN_YET if selector.can_select() else NO_LONGER_RUNS


def selection_line(selected, p: int) -> str:
    """The selected variables, the first ten of them by index (0-based)."""
    selected = list(selected)
    if not selected:
        return f"Selected none of the {p} variables"
    shown = ", ".join(str(index) for index in selected[:10])
    return f"Selected {len(selected)} of {p} variables: {shown}{', ...' if len(selected) > 10 else ''}"


def _number(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return format(float(value), ".4g")


def format_element(value) -> str:
    """One field of a record in a line: a number, the shape and the first entries of an array, the kind of a list."""
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, (bool, np.bool_, int, float, np.integer, np.floating)):
        return _number(value)
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            return f"{value.dtype} [{' x '.join(str(size) for size in value.shape)}]"
        shown = " ".join(_number(entry) for entry in value[:5])
        return f"{value.dtype} [{value.size}] {shown}{' ...' if value.size > 5 else ''}".rstrip()
    if isinstance(value, (list, tuple)):
        if not value:
            return "list of 0"
        if all(isinstance(entry, (bool, int, float, np.integer, np.floating)) for entry in value):
            shown = " ".join(_number(entry) for entry in value[:5])
            return f"list [{len(value)}] {shown}{' ...' if len(value) > 5 else ''}"
        kinds = {"array" if isinstance(entry, np.ndarray) else "list" if isinstance(entry, (list, tuple))
                 else type(entry).__name__ for entry in value}
        return f"list of {len(value)}" + (f" {kinds.pop()}s" if len(kinds) == 1 else "")
    if hasattr(value, "name") and hasattr(type(value), "__members__"):
        return value.name                                   # an enumerator
    if type(value).__name__ in RECORD_CLASSES:
        return f"<{type(value).__name__}>"
    return repr(value)


_FIELDS: dict[type, list[str]] = {}


def record_fields(cls) -> list[str]:
    """The fields of a result or record class, the base class first, each class in the order of its definition.
    The old names of a field, which the package adds for one release, are no fields."""
    for owner in cls.__mro__:
        if owner in _FIELDS:
            return _FIELDS[owner]
    return []


def _bound_fields(cls) -> list[str]:
    names: list[str] = []
    for owner in reversed(cls.__mro__):
        names += [name for name, member in vars(owner).items()
                  if isinstance(member, property) and not name.startswith("_") and name not in names]
    return names


def record_repr(record) -> str:
    """The class of a record and one line per field."""
    names = record_fields(type(record))
    width = max((len(name) for name in names), default=0)
    lines = [f"<{type(record).__name__}>"]
    lines += [f"  {name.ljust(width)}  {format_element(getattr(record, name))}" for name in names]
    return "\n".join(lines)


RECORD_CLASSES = (
    "TRexResult", "TRexDAResult", "TRexGVSResult", "TRexScreeningResult", "TRexTikhonovResult", "TRexSPCAResult",
    "TRexBiobankScreeningResult", "TRexBiobankScreeningStatistics", "Lambda2CVDiagnostics", "Lambda2PickInfo",
    "Lambda2Probe", "Lambda2PowerRuleResult", "Lambda2PilotResult", "DummyClusters",
)


def install() -> None:
    """Give the result and record classes of the core their printed form. It runs before the old names are put
    in place, so the fields of a class are the ones that the core binds."""
    from ._core.trex_selector_methods import ad
    for name in RECORD_CLASSES:
        cls = getattr(ad, name)
        _FIELDS[cls] = _bound_fields(cls)
        cls.__repr__ = record_repr
