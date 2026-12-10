"""
The Python data of MIGRATION.md, built from the package.

``build()`` reads the alias tables of ``trexselector._aliases`` and the keyword decorators of the
package root, the sources of every old name, and adds the calls with a new shape, which are written
here. ``tools/migration/export_names_python.py`` writes the result to
``tools/migration/names_python.json``, and ``test_old_names.py`` compares that file with the package.
"""
import importlib
import inspect

import trexselector
from trexselector import _aliases as A
from trexselector._deprecation import keyword_records

# Calls with a new shape: the signatures of the released 1.0 versions and the calls of today. Each old
# shape runs for one release with a FutureWarning, and the base control trex_control raises a TypeError.
_FIELDS = "`tFDR`, `seed` and `verbose` are fields of `{}`."
_BASE = "`tFDR`, `seed`, `verbose` and the settings of `trex_control` are fields of `{}`."
_RULE = "The arguments are fields of the two controls, and the old shape keeps the seed 0 and stays quiet."
CALL_SHAPES = [
    {"old": "TRexSelector(X, y, tFDR, trex_control, seed, verbose)",
     "new": "TRexSelector(X, y, trex_control)",
     "note": _FIELDS.format("trex_control")},
    {"old": "TRexDASelector(X, y, tFDR, da_control, trex_control, seed, verbose)",
     "new": "TRexDASelector(X, y, da_control)",
     "note": _BASE.format("da_control")},
    {"old": "TRexGVSSelector(X, y, tFDR, gvs_control, trex_control, seed, verbose)",
     "new": "TRexGVSSelector(X, y, gvs_control)",
     "note": _BASE.format("gvs_control")},
    {"old": "TRexTikhonovSelector(X, y, tFDR, tik_control, trex_control, seed, verbose)",
     "new": "TRexTikhonovSelector(X, y, tikhonov_control)",
     "note": _BASE.format("tikhonov_control")},
    {"old": "TRexScreeningSelector(X, y, screen_control, trex_control, seed, verbose)",
     "new": "TRexScreeningSelector(X, y, screening_control)",
     "note": "`seed`, `verbose` and the settings of `trex_control` are fields of `screening_control`."},
    {"old": "TRexBiobankScreeningSelector(X, Y, bio_ctrl, seed, verbose)",
     "new": "TRexBiobankScreeningSelector(X, Y, biobank_screening_control)",
     "note": "`tFDR` (old name `target_FDR_trex`), `seed` and `verbose` are fields of the control."},
    {"old": "TRexSPCASelector(X, spca_ctrl, seed, verbose).select(M, tFDR)",
     "new": "TRexSPCASelector(X, spca_control).select()",
     "note": "`M` (default 2) and `tFDR` are fields of the control, and `select()` returns the `TRexSPCAResult`."},
    {"old": "tikhonov_lambda2_power_rule(X, y, tFDR, tik_control, trex_control, seed, grid, knee_tolerance, verbose)",
     "new": "tikhonov_lambda2_power_rule(X, y, tikhonov_control, rule_control)",
     "note": _RULE},
    {"old": "gvs_lambda2_power_rule(X, y, tFDR, gvs_control, trex_control, seed, grid, knee_tolerance, verbose)",
     "new": "gvs_lambda2_power_rule(X, y, gvs_control, rule_control)",
     "note": _RULE},
]


# What differs between an old function and the call that replaces it
FORWARDED_NOTES = {
    "numpy_to_memmap": "the data comes first",
    "convert_to_memory_mapped": "returns the open matrix, where the old function returned nothing",
}


def _public(module_name):
    return "._core" not in module_name


def _shortest(modules):
    return sorted(modules, key=lambda m: (m.count("."), m))[0]


def _group(module_name):
    """The family of a class with old method names: T-solvers, ML classes or selectors."""
    if ".tsolvers." in module_name:
        return "tsolvers"
    return "ml" if ".ml_methods" in module_name else "selectors"


def build():
    """The data of the Python section of MIGRATION.md, as plain lists and dictionaries."""
    # classes, enumeration types and renamed functions of the public modules
    by_name = {}
    for module_name, names in A.MODULE_NAMES.items():
        if _public(module_name):
            for old, new in names.items():
                by_name.setdefault((old, new), []).append(module_name)
    classes, functions = [], []
    for (old, new), modules in by_name.items():
        target = getattr(importlib.import_module(modules[0]), new)
        entry = {"old": old, "new": new, "module": _shortest(modules)}
        (classes if inspect.isclass(target) else functions).append(entry)

    moved = [{"old": old, "new": new, "old_module": old_module, "new_module": new_module}
             for (old_module, new_module), names in A.MOVED_NAMES.items() if _public(old_module)
             for old, new in names.items()]
    forwarded = [{"old": old, "use": use, "module": module_name, "note": FORWARDED_NOTES[old]}
                 for module_name, entries in A.FORWARDED_FUNCTIONS.items() if _public(module_name)
                 for old, (_, use) in entries.items()]
    enumerators = [{"enum": cls, "old": old, "new": new}
                   for (_, cls), names in A.ENUMERATORS.items() for old, new in names.items()]

    # methods: a shared table is listed once, with the classes that have the new method
    by_method = {}
    for table in (A.METHODS, A.METHODS_WHERE_PRESENT, A.STATIC_METHODS):
        for (module_name, class_name), names in table.items():
            cls = A._class(module_name, class_name)
            for old, new in A.present_methods(module_name, class_name, cls, names).items():
                by_method.setdefault((_group(module_name), old, new), []).append(class_name)
    methods = [{"group": group, "old": old, "new": new, "classes": owners}
               for (group, old, new), owners in by_method.items()]
    getters = [{"class": cls, "old": old, "new": new}
               for (_, cls), names in A.GETTERS.items() for old, new in names.items()]
    fields = [{"class": cls, "old": old, "new": new}
              for (_, cls), names in A.PROPERTIES.items() for old, new in names.items()]
    items = [{"class": cls, "old": old, "new": new}
             for (_, cls), names in A.ITEMS.items() for old, new in names.items()]

    # keywords: of the functions and methods of the extension, and of the callables of the package root
    by_keyword, gone_keywords = {}, []
    for (_, name), names in A.KEYWORDS.items():
        for old, new in names.items():
            by_keyword.setdefault((old, new), []).append(name)
    for name in trexselector.__all__:
        obj = getattr(trexselector, name)
        if not callable(obj) or getattr(obj, "__module__", "") != "trexselector":
            continue
        aliases, gone = keyword_records(obj.__init__ if inspect.isclass(obj) else obj)
        for old, new in aliases.items():
            by_keyword.setdefault((old, new), []).append(name)
        gone_keywords += [{"owner": name, "old": old, "use": use} for old, use in gone.items()]
    keywords = [{"old": old, "new": new, "owners": owners} for (old, new), owners in by_keyword.items()]

    gone_fields = [{"class": cls, "old": old, "use": use}
                   for (_, cls), names in A.REMOVED_PROPERTIES.items() for old, use in names.items()]

    return {
        "comment": "The names of Python that changed. Exported from the package, see tools/migration/README.md.",
        "from_version": "1.0.3",
        "to_version": "1.1.0",
        "classes": sorted(classes, key=lambda e: (e["module"], e["new"])),
        "enumerators": enumerators,
        "functions": functions,
        "moved_functions": moved,
        "forwarded_functions": forwarded,
        "methods": methods,
        "getters": getters,
        "fields": fields,
        "items": items,
        "keywords": keywords,
        "gone_fields": gone_fields,
        "gone_keywords": gone_keywords,
        "call_shapes": CALL_SHAPES,
    }
