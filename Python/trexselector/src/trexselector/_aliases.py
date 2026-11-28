"""The old names of the package and what each one is called now.

The naming pass gives the package the names that C++ and R carry as well. Every old name stays for
one release: it warns with a ``FutureWarning`` that names the new name, and then it does what the new
name does. The tables of this module hold the old names, and ``install()`` puts them in place when
the package is imported.

A table is keyed by the module of the new name, and for the members of a class by ``(module, class)``.
"""
from __future__ import annotations

import functools
import importlib
import os

from ._deprecation import alias_enumerator, alias_method, alias_module_names, alias_property

_CORE = "trexselector._core"

# ---- classes and enumeration types ----
_SELECTOR_TYPES = {
    "TRexControlParameter": "TRexControl",
    "SelectionResult": "TRexResult",
    "TRexDAControlParameter": "TRexDAControl",
    "DASelectionResult": "TRexDAResult",
    "TRexGVSControlParameter": "TRexGVSControl",
    "GVSSelectionResult": "TRexGVSResult",
    "ScreenTRexControlParameter": "TRexScreeningControl",
    "ScreenTRexSelectionResult": "TRexScreeningResult",
    "ScreenTRexMethod": "ScreeningMethod",
    "BiobankScreenTRexControl": "TRexBiobankScreeningControl",
    "BiobankScreenTRexResult": "TRexBiobankScreeningResult",
    "TRexSPCAControlParameter": "TRexSPCAControl",
    "TRexTikhonovControlParameter": "TRexTikhonovControl",
    "SolverTypeForTRex": "TSolverType",
    "SolverHyperparameters": "TSolverParams",
    "LambdaSelectionMethod": "GVSLambda2Method",
    "TikLambda2Method": "TikhonovLambda2Method",
    "TikPenaltyStructure": "TikhonovPenaltyStructure",
}
# the scaling mode of the T-solvers alone: the one of the selectors keeps its name
_TSOLVER_TYPES = {"SolverOptions": "TSolverOptions", "ScalingMode": "TSolverScalingMode"}
_LARS_SOLVERS = {
    "TLARS_Solver": "TSolverLARS",
    "TLASSO_Solver": "TSolverLASSO",
    "TSTEPWISE_Solver": "TSolverStepwise",
    "TSTAGEWISE_Solver": "TSolverStagewise",
    "TENET_Solver": "TSolverENET",
    "TENETAug_Solver": "TSolverENETAug",
    "TIENET_Solver": "TSolverIENET",
    "TIENETAug_Solver": "TSolverIENETAug",
    "TIKNET_Solver": "TSolverTIKNET",
}
_OMP_SOLVERS = {
    "TOMP_Solver": "TSolverOMP",
    "TOOLS_Solver": "TSolverOOLS",
    "TGP_Solver": "TSolverGP",
    "TACGP_Solver": "TSolverACGP",
    "TMP_Solver": "TSolverMP",
    "TNCGMP_Solver": "TSolverNCGMP",
}
_AFS_SOLVERS = {"TAFS_Solver": "TSolverAFS"}
_ML_TYPES = {"SVDSolver": "SVD", "RidgeSolver": "Ridge"}

# ---- enumerators: written in capitals with underscores ----
_ACCESS_MODE = {"ReadOnly": "READ_ONLY", "ReadWrite": "READ_WRITE"}
_LINKAGE_METHOD = {"Ward": "WARD", "Average": "AVERAGE", "Complete": "COMPLETE", "Single": "SINGLE",
                   "Median": "MEDIAN", "Centroid": "CENTROID"}
_DISTANCE_METRIC = {"Euclidean": "EUCLIDEAN", "Correlation": "CORRELATION", "Manhattan": "MANHATTAN",
                    "Correlation_LSH_Filter": "CORRELATION_LSH_FILTER",
                    "Correlation_LSH_Approx": "CORRELATION_LSH_APPROX"}
_SPCA_MODE = {"ActiveSet": "ACTIVE_SET", "Thresholded": "THRESHOLDED"}
_NCGMP_VARIANT = {"LineSearch": "LINE_SEARCH", "FullyCorrective": "FULLY_CORRECTIVE"}
_DISTRIBUTION_TYPE = {"Normal": "NORMAL", "Uniform": "UNIFORM", "Rademacher": "RADEMACHER", "StudentT": "STUDENT_T",
                      "Laplace": "LAPLACE", "Gumbel": "GUMBEL", "Triangle": "TRIANGLE",
                      "UniformSphere": "UNIFORM_SPHERE", "Mammen": "MAMMEN",
                      "ConstrainedSparseRademacher": "CONSTRAINED_SPARSE_RADEMACHER", "Logistic": "LOGISTIC"}

# module -> {old name: new name}: classes, enumerations and functions of a module. A module of the
# extension also exports the enumerators of its enumerations, so their old spellings stand here too.
MODULE_NAMES: dict[str, dict[str, str]] = {
    "trexselector": _SELECTOR_TYPES,
    "trexselector.trex_selector_methods.ad": _SELECTOR_TYPES,
    f"{_CORE}.trex_selector_methods.ad": {**_SELECTOR_TYPES, **_SPCA_MODE},
    "trexselector.tsolvers.ad": _TSOLVER_TYPES,
    f"{_CORE}.tsolvers.ad": _TSOLVER_TYPES,
    "trexselector.tsolvers.ad.lars_based": _LARS_SOLVERS,
    f"{_CORE}.tsolvers.ad.lars_based": _LARS_SOLVERS,
    "trexselector.tsolvers.ad.omp_based": _OMP_SOLVERS,
    f"{_CORE}.tsolvers.ad.omp_based": {**_OMP_SOLVERS, **_NCGMP_VARIANT},
    "trexselector.tsolvers.ad.afs_based": _AFS_SOLVERS,
    f"{_CORE}.tsolvers.ad.afs_based": _AFS_SOLVERS,
    "trexselector.ml_methods": _ML_TYPES,
    f"{_CORE}.ml_methods": _ML_TYPES,
    f"{_CORE}.ml_methods.clustering": {**_LINKAGE_METHOD, **_DISTANCE_METRIC},
    f"{_CORE}.utils": _ACCESS_MODE,
}

# (module, class) -> {old name: new name}. A class inside a class is written with a dot.
METHODS: dict[tuple[str, str], dict[str, str]] = {}
STATIC_METHODS: dict[tuple[str, str], dict[str, str]] = {}
PROPERTIES: dict[tuple[str, str], dict[str, str]] = {}
ENUMERATORS: dict[tuple[str, str], dict[str, str]] = {
    (f"{_CORE}.utils", "AccessMode"): _ACCESS_MODE,
    (f"{_CORE}.ml_methods.clustering", "LinkageMethod"): _LINKAGE_METHOD,
    (f"{_CORE}.ml_methods.clustering", "DistanceMetric"): _DISTANCE_METRIC,
    (f"{_CORE}.trex_selector_methods.ad", "SPCAMode"): _SPCA_MODE,
    (f"{_CORE}.tsolvers.ad.omp_based", "NCGMPVariant"): _NCGMP_VARIANT,
    (f"{_CORE}.trex_selector_methods.ad", "DummyDistribution.Type"): _DISTRIBUTION_TYPE,
    # the class of the dummy distributions exports the enumerators of its Type
    (f"{_CORE}.trex_selector_methods.ad", "DummyDistribution"): _DISTRIBUTION_TYPE,
}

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
            cls = _class(module_name, class_name)
            for old, new in names.items():
                alias(cls, old, new)
    for (module_name, class_name), names in STATIC_METHODS.items():
        cls = _class(module_name, class_name)
        for old, new in names.items():
            alias_method(cls, old, new, static=True)


def _class(module_name: str, class_name: str):
    """The class of a table key. ``Outer.Inner`` names a class inside a class."""
    return functools.reduce(getattr, class_name.split("."), importlib.import_module(module_name))


def missing_targets() -> list[str]:
    """The new names of the tables that do not exist. An empty list when every old name has its target."""
    missing = []
    for module_name, names in MODULE_NAMES.items():
        module = importlib.import_module(module_name)
        missing += [f"{module_name}.{new}" for new in names.values() if not hasattr(module, new)]
    for table in (METHODS, STATIC_METHODS, PROPERTIES, ENUMERATORS):
        for (module_name, class_name), names in table.items():
            try:
                cls = _class(module_name, class_name)
            except AttributeError:
                missing.append(f"{module_name}.{class_name}")
                continue
            missing += [f"{module_name}.{class_name}.{new}" for new in names.values() if not hasattr(cls, new)]
    return missing
