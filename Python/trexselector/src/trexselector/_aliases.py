"""The old names of the package and what each one is called now.

The naming pass gives the package the names that C++ and R carry as well. Every old name stays for
one release: it warns with a ``FutureWarning`` that names the new name, and then it does what the new
name does. The tables of this module hold the old names, and ``install()`` puts them in place when
the package is imported.

One kind of name has no alias: the nested controls and the second control argument of a selector. A
control holds every setting on one level since 1.1.0, so these names are gone, and using one raises an
error that names what to use (``REMOVED_PROPERTIES`` here, ``removed_keywords`` at the selectors).

A table is keyed by the module of the new name, and for the members of a class by ``(module, class)``.
A name that moved to another module stands in ``MOVED_NAMES`` under ``(old module, new module)``.
A function whose replacement takes other arguments stands in ``FORWARDED_FUNCTIONS`` with a function
that takes the old ones.
"""
from __future__ import annotations

import functools
import importlib
import os

from ._deprecation import (alias_enumerator, alias_getter, alias_items, alias_keywords_of, alias_method,
                           alias_module_functions, alias_module_names, alias_property, removed_property)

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
    "ENSolverType": "TSolverType",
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

# ---- functions: the symbol K is written in upper case ----
_K_FUNCTIONS = {"gamma_to_k": "gamma_to_K", "build_group_centering_k": "build_group_centering_K"}

# module -> {old name: new name}: classes, enumerations and functions of a module. A module of the
# extension also exports the enumerators of its enumerations, so their old spellings stand here too.
MODULE_NAMES: dict[str, dict[str, str]] = {
    "trexselector": {**_SELECTOR_TYPES, **_K_FUNCTIONS},
    "trexselector.trex_selector_methods.ad": {**_SELECTOR_TYPES, **_K_FUNCTIONS},
    f"{_CORE}.trex_selector_methods.ad": {**_SELECTOR_TYPES, **_SPCA_MODE, **_K_FUNCTIONS},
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

# ---- functions that moved: the metrics have a module of their own and the names of trex::metrics ----
_METRICS = {
    "compute_fdp": "fdp",
    "compute_tpp": "tpp",
    "compute_fdp_dense": "fdp_dense",
    "compute_tpp_dense": "tpp_dense",
    "compute_precision": "precision",
    "compute_recall": "recall",
    "true_positives_count": "true_positives",
    "false_positives_count": "false_positives",
    "false_negatives_count": "false_negatives",
    # the F1 score of two given values keeps its name and moves with the others
    "f1_score": "f1_score",
}
# (old module, new module) -> {old name: new name}: the old name warns with both module paths
MOVED_NAMES: dict[tuple[str, str], dict[str, str]] = {
    ("trexselector.utils", "trexselector.metrics"): _METRICS,
    (f"{_CORE}.utils", f"{_CORE}.metrics"): _METRICS,
}

# ---- functions whose replacement is called in another way: the converters of the memory-mapped matrix ----
def numpy_to_memmap(filename, data):
    """Deprecated. Use ``MemoryMappedMatrix.from_array(data, filename)``, which takes the data first."""
    from .utils import MemoryMappedMatrix
    return MemoryMappedMatrix.from_array(data, filename)


def convert_to_memory_mapped(array, filename):
    """Deprecated. Use ``MemoryMappedMatrix.from_array(data, filename)``, which returns the open matrix."""
    from .utils import MemoryMappedMatrix
    MemoryMappedMatrix.from_array(array, filename).close()


_FROM_ARRAY = "MemoryMappedMatrix.from_array(data, filename)"
# module -> {old name: (function that takes the old arguments, the call to write now)}
FORWARDED_FUNCTIONS: dict[str, dict[str, tuple]] = {
    "trexselector.utils": {"numpy_to_memmap": (numpy_to_memmap, _FROM_ARRAY),
                           "convert_to_memory_mapped": (convert_to_memory_mapped, _FROM_ARRAY)},
    f"{_CORE}.utils": {"convert_to_memory_mapped": (convert_to_memory_mapped, _FROM_ARRAY)},
}

# ---- methods: snake_case, and an accessor of the ML classes starts with get_ or is_ ----
_TSOLVER_METHODS = {
    "clearWarnings": "clear_warnings",
    "executeStep": "execute_step",
    "getActions": "get_actions",
    "getActiveDummyIndices": "get_active_dummy_indices",
    "getActivePredictorIndices": "get_active_predictor_indices",
    "getActives": "get_actives",
    "getAlpha": "get_alpha",
    "getBeta": "get_beta",
    "getBetaPath": "get_beta_path",
    "getCp": "get_cp",
    "getCpWithSigma": "get_cp",
    "getCyclingRatio": "get_cycling_ratio",
    "getDoF": "get_dof",
    "getDroppedIndices": "get_dropped_indices",
    "getDummyStartIndex": "get_dummy_start_index",
    "getGroups": "get_groups",
    "getInactives": "get_inactives",
    "getIntercept": "get_intercept",
    "getKahanRefreshInterval": "get_kahan_refresh_interval",
    "getLambda": "get_lambda",
    "getLambda2": "get_lambda2",
    "getMemoryBytes": "get_memory_bytes",
    "getNumActives": "get_num_actives",
    "getNumGroups": "get_num_groups",
    "getNumRemovals": "get_num_removals",
    "getNumSteps": "get_num_steps",
    "getNumThreads": "get_num_threads",
    "getR2": "get_r2",
    "getResiduals": "get_residuals",
    "getRSS": "get_rss",
    "getTikhonovK": "get_tikhonov_K",
    "getWarnings": "get_warnings",
    "isConnected": "is_connected",
    "setExchangeableTie": "set_exchangeable_tie",
    "setKahanRefreshInterval": "set_kahan_refresh_interval",
    "setNumThreads": "set_num_threads",
    "setTieSeed": "set_tie_seed",
    "setTolerance": "set_tolerance",
    "solverTypeToString": "solver_type_to_string",
}
_ML_METHODS = {
    "num_threads": "get_num_threads",
    "get_mean": "get_means",
    "cv_1se": "get_cv_1se",
    "cv_min": "get_cv_min",
    "cv_mse": "get_cv_mse",
    "cv_sem": "get_cv_sem",
    "index_1se": "get_index_1se",
    "index_min": "get_index_min",
    "lambdas": "get_lambdas",
    "interpolates": "is_interpolating",
    "low_memory": "is_low_memory",
    "selection_at_grid_edge": "is_selection_at_grid_edge",
    "coef": "get_coef",
    "converged": "get_converged",
    "dev_ratio": "get_dev_ratio",
    "intercepts": "get_intercepts",
    "n_nonconverged": "get_num_nonconverged",
    "grid_truncated": "is_grid_truncated",
}

# (module, class) -> {old name: new name}. A class inside a class is written with a dot.
# The selector classes of the package root carry the old method names of the compiled selector classes,
# which were public under trex_selector_methods.ad, where the classes of the root stand now.
METHODS: dict[tuple[str, str], dict[str, str]] = {
    ("trexselector", "TRexDASelector"): {"getDAResult": "get_result"},
    ("trexselector", "TRexGVSSelector"): {"getGVSResult": "get_result"},
    ("trexselector", "TRexScreeningSelector"): {"getScreenResult": "get_result"},
    ("trexselector", "TRexSPCASelector"): {"getResult": "get_result"},
    ("trexselector", "TRexBiobankScreeningSelector"): {"screenPhenotype": "select", "screenPhenotypes": "select"},
    ("trexselector", "TRexTikhonovSelector"): {"runPilotOnly": "run_pilot_only"},
}
# The same, for a family of classes that share one table: an old name is put in place where the class has
# the new one. A T-solver has between 29 and 33 of the 39 methods, and an ML class a part of its table.
METHODS_WHERE_PRESENT: dict[tuple[str, str], dict[str, str]] = {
    **{(f"{_CORE}.tsolvers.ad.lars_based", new): _TSOLVER_METHODS for new in _LARS_SOLVERS.values()},
    **{(f"{_CORE}.tsolvers.ad.omp_based", new): _TSOLVER_METHODS for new in _OMP_SOLVERS.values()},
    **{(f"{_CORE}.tsolvers.ad.afs_based", new): _TSOLVER_METHODS for new in _AFS_SOLVERS.values()},
    **{(f"{_CORE}.ml_methods", name): _ML_METHODS for name in ("RidgeCV", "ElasticNet", "ElasticNetCV", "SVD", "PCA")},
}
# Methods that a class of a shared table gained in 1.1.0: no old name existed for them, so none is put in place.
_KAHAN_PAIR = frozenset({"get_kahan_refresh_interval", "set_kahan_refresh_interval"})
_REMOVAL_COUNTERS = frozenset({"get_num_removals", "get_cycling_ratio"})
NEW_METHODS: dict[tuple[str, str], frozenset[str]] = {
    (f"{_CORE}.tsolvers.ad.lars_based", "TSolverLASSO"): _KAHAN_PAIR,
    (f"{_CORE}.tsolvers.ad.lars_based", "TSolverStagewise"): _KAHAN_PAIR,
    (f"{_CORE}.tsolvers.ad.lars_based", "TSolverENET"): frozenset({"get_lambda2"}),
    (f"{_CORE}.tsolvers.ad.lars_based", "TSolverENETAug"): frozenset({"get_lambda", "get_alpha", "get_lambda2"}),
    (f"{_CORE}.tsolvers.ad.lars_based", "TSolverIENETAug"): frozenset({"get_lambda"}),
    (f"{_CORE}.tsolvers.ad.lars_based", "TSolverIENET"): _KAHAN_PAIR | _REMOVAL_COUNTERS,
    (f"{_CORE}.tsolvers.ad.lars_based", "TSolverTIKNET"): _KAHAN_PAIR | _REMOVAL_COUNTERS,
}
STATIC_METHODS: dict[tuple[str, str], dict[str, str]] = {}

# ---- fields of the controls and results, and properties of the selectors ----
_AD = f"{_CORE}.trex_selector_methods.ad"
_PAPER_SYMBOLS = {"fdp_hat_mat": "FDP_hat_mat", "phi_mat": "Phi_mat", "phi_prime": "Phi_prime", "r_mat": "R_mat"}
_CLUSTER_RECORD = {"groups_vec": "assigned_groups", "max_clusters": "num_groups",
                   "hc_method_used": "hc_linkage_used"}
PROPERTIES: dict[tuple[str, str], dict[str, str]] = {
    (_AD, "TRexControl"): {"opt_threshold": "opt_thresh"},
    # the results of DA, GVS and screening derive from TRexResult and take its old names with it
    (_AD, "TRexResult"): {**_PAPER_SYMBOLS, "dummy_factor_L": "dummy_multiplier_L"},
    (_AD, "TRexDAControl"): {"method": "da_method", "cor_coef": "corr_coef", "rho_thr_DA": "rho_thresh_da"},
    (_AD, "TRexDAResult"): {"method": "da_method_used", "cor_coef": "corr_coef_used",
                            "fdp_hat_array_bt": "FDP_hat_array_bt", "phi_array_bt": "Phi_array_bt",
                            "r_array_bt": "R_array_bt"},
    (_AD, "Lambda2CVDiagnostics"): {"n_profile_at_edge": "num_profile_at_edge"},
    (_AD, "TRexGVSControl"): {"en_solver": "solver_type", "lambda_2": "lambda2"},
    (_AD, "TRexGVSResult"): {**_CLUSTER_RECORD, "lambda2_cv": "lambda2_cv_diagnostics"},
    (_AD, "TRexScreeningControl"): {"use_bootstrap_CI": "use_bootstrap_ci", "trex_method": "screening_method",
                                    "rho_thr_DA": "rho_thresh_da", "cor_coef": "corr_coef"},
    (_AD, "TRexScreeningResult"): {"used_bootstrap": "bootstrap_used", "beta_mat": "avg_beta",
                                   "estimated_correlation": "corr_coef_used"},
    (_AD, "TRexBiobankScreeningResult"): {
        "estimated_FDR_screen_ordinary": "estimated_FDR_ordinary",
        "estimated_FDR_screen_bootstrap": "estimated_FDR_bootstrap",
        "selected_indices_screen_ordinary": "selected_indices_ordinary",
        "selected_indices_screen_bootstrap": "selected_indices_bootstrap",
        "used_fallback_trex": "fallback_used",
    },
    (_AD, "TRexSPCAControl"): {"mode": "spca_mode"},
    # the target of the fallback selector, in the control again as in 1.0.3
    (_AD, "TRexBiobankScreeningControl"): {"target_FDR_trex": "tFDR"},
    (_AD, "TRexSPCAResult"): {"adjusted_ev": "adjusted_explained_variance",
                              "cumulative_ev": "cumulative_explained_variance"},
    (_AD, "Lambda2PickInfo"): {"max_selected": "max_num_selected", "n_ties": "num_ties"},
    (_AD, "Lambda2Probe"): {"selected": "selected_indices"},
    (_AD, "DummyClusters"): _CLUSTER_RECORD,
    (_AD, "TRexTikhonovControl"): {"lambda_2": "lambda2", "pilot_L_multiplier": "pilot_dummy_multiplier"},
    # the selectors of the package root, whose subclasses take the old names with them
    ("trexselector", "TRexSelector"): {**_PAPER_SYMBOLS, "L": "dummy_multiplier_L", "x_means": "X_means",
                                       "x_l2_norms": "X_scales"},
    ("trexselector", "TRexSPCASelector"): {"adjusted_ev": "adjusted_explained_variance",
                                           "cumulative_ev": "cumulative_explained_variance"},
}
# Old keywords of functions and methods of the extension: (module, function or Class.method) -> {old: new}
_SAVE_AND_LOAD = {"filepath": "filename"}
_SCALER_FIT = {"threshold": "thresh"}
KEYWORDS: dict[tuple[str, str], dict[str, str]] = {
    (f"{_CORE}.ml_methods.clustering", "agglomerative_cluster"): {"use_mmap": "use_memory_mapping"},
    (f"{_CORE}.ml_methods.clustering", "cut_tree"): {"num_orig_objs": "n_objects", "num_clusters": "n_clusters"},
    (f"{_CORE}.utils", "set_num_threads"): {"num_threads": "n_threads"},
    **{(module, f"{cls}.{method}"): _SAVE_AND_LOAD
       for module, classes in ((f"{_CORE}.tsolvers.ad.lars_based", _LARS_SOLVERS),
                               (f"{_CORE}.tsolvers.ad.omp_based", _OMP_SOLVERS),
                               (f"{_CORE}.tsolvers.ad.afs_based", _AFS_SOLVERS))
       for cls in classes.values() for method in ("save", "load")},
    # the scalers: the word of the list for a threshold, and one name for the matrix that transform() returned
    **{(f"{_CORE}.ml_methods", f"{cls}.{method}"): _SCALER_FIT
       for cls in ("ZScoreScaler", "LpNormScaler") for method in ("fit", "fit_transform", "fit_transform_inplace")},
    **{(f"{_CORE}.ml_methods", f"LpNormScaler.{method}"): {"X_normed": "X_scaled"}
       for method in ("inverse_transform", "inverse_transform_inplace")},
    # the ridge weight: lambda is a keyword of Python
    (f"{_CORE}.ml_methods", "Ridge.solve"): {"lambda_val": "lambda_"},
}

# Fields that are gone, with what to use. A control holds every setting on one level, so the nested
# controls left. A derived control takes the entries of its base class with it.
_OWN_FIELDS = "the fields of the control itself, such as {}"
REMOVED_PROPERTIES: dict[tuple[str, str], dict[str, str]] = {
    (_AD, "TRexDAControl"): {"trex_ctrl": _OWN_FIELDS.format("K")},
    (_AD, "TRexGVSControl"): {"trex_ctrl": _OWN_FIELDS.format("K")},
    (_AD, "TRexScreeningControl"): {"trex_ctrl": _OWN_FIELDS.format("K")},
    (_AD, "TRexTikhonovControl"): {"trex_ctrl": _OWN_FIELDS.format("K")},
    (_AD, "TRexSPCAControl"): {"gvs_ctrl": _OWN_FIELDS.format("lambda2")},
    (_AD, "TRexBiobankScreeningControl"): {"trex_screen_ctrl": _OWN_FIELDS.format("screening_method")},
}
# a result that was a dict: the old keys and the place of their value now
ITEMS: dict[tuple[str, str], dict[str, str]] = {
    (_AD, "NormalizedDesign"): {"X": "X", "y": "y", "X_means": "params.X_means", "X_scales": "params.X_scales",
                                "y_mean": "params.y_mean"},
}
# an old getter method whose value is a property now
_SELECTOR_GETTERS = {
    "getTFDR": "tFDR",
    "getK": "K",
    "getMaxNumDummies": "max_dummy_multiplier",
    "getMaxTStop": "use_max_T_stop",
    "getStagnationCheck": "tloop_stagnation_stop",
    "getNumDummies": "num_dummies",
    "getNumSelected": "num_selected",
    "getTStop": "T_stop",
    "getDummyMultiplierL": "dummy_multiplier_L",
    "getVotingThreshold": "v_thresh",
    "getVotingGrid": "voting_grid",
    "getFDPHatMat": "FDP_hat_mat",
    "getPhiMat": "Phi_mat",
    "getRMat": "R_mat",
    "getPhiPrime": "Phi_prime",
    "getXMeans": "X_means",
    "getXL2Norms": "X_scales",
    "getYMean": "y_mean",
    "getSelectedVar": "selected_var",
    "getSelectedIndices": "selected_indices",
}
GETTERS: dict[tuple[str, str], dict[str, str]] = {
    # the selectors derived from TRexSelector take its old getters with them
    ("trexselector", "TRexSelector"): _SELECTOR_GETTERS,
    ("trexselector", "TRexGVSSelector"): {"getLambda2CVDiagnostics": "lambda2_cv_diagnostics"},
    ("trexselector", "TRexTikhonovSelector"): {"getLambda2Used": "lambda2_used",
                                               "getLambda2CVDiagnostics": "lambda2_cv_diagnostics",
                                               "getLambda2PilotResult": "lambda2_pilot",
                                               "getDummyClusters": "dummy_clusters"},
}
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
    for (module_name, new_module_name), names in MOVED_NAMES.items():
        alias_module_names(importlib.import_module(module_name), names,
                           moved_to=importlib.import_module(new_module_name))
    for module_name, functions in FORWARDED_FUNCTIONS.items():
        alias_module_functions(importlib.import_module(module_name), functions)
    for table, alias in ((METHODS, alias_method), (PROPERTIES, alias_property), (GETTERS, alias_getter),
                         (ENUMERATORS, alias_enumerator)):
        for (module_name, class_name), names in table.items():
            cls = _class(module_name, class_name)
            for old, new in names.items():
                alias(cls, old, new)
    for (module_name, class_name), names in STATIC_METHODS.items():
        cls = _class(module_name, class_name)
        for old, new in names.items():
            alias_method(cls, old, new, static=True)
    for (module_name, class_name), names in REMOVED_PROPERTIES.items():
        cls = _class(module_name, class_name)
        for old, use in names.items():
            removed_property(cls, old, use)
    for (module_name, class_name), items in ITEMS.items():
        alias_items(_class(module_name, class_name), items)
    for (module_name, name), names in KEYWORDS.items():
        owner, _, attribute = name.rpartition(".")
        module = importlib.import_module(module_name)
        alias_keywords_of(_class(module_name, owner) if owner else module, attribute, names)
    for (module_name, class_name), names in METHODS_WHERE_PRESENT.items():
        cls = _class(module_name, class_name)
        for old, new in present_methods(module_name, class_name, cls, names).items():
            alias_method(cls, old, new)


def _class(module_name: str, class_name: str):
    """The class of a table key. ``Outer.Inner`` names a class inside a class."""
    return functools.reduce(getattr, class_name.split("."), importlib.import_module(module_name))


def present_methods(module_name: str, class_name: str, cls, names: dict[str, str]) -> dict[str, str]:
    """The old names of a shared table that a class carries: its new name exists and is not in ``NEW_METHODS``."""
    new_here = NEW_METHODS.get((module_name, class_name), frozenset())
    return {old: new for old, new in names.items() if hasattr(cls, new) and new not in new_here}


def missing_targets() -> list[str]:
    """The new names of the tables that do not exist. An empty list when every old name has its target."""
    missing = []
    for module_name, names in MODULE_NAMES.items():
        module = importlib.import_module(module_name)
        missing += [f"{module_name}.{new}" for new in names.values() if not hasattr(module, new)]
    for (_, new_module_name), names in MOVED_NAMES.items():
        module = importlib.import_module(new_module_name)
        missing += [f"{new_module_name}.{new}" for new in names.values() if not hasattr(module, new)]
    for table in (METHODS, STATIC_METHODS, PROPERTIES, GETTERS, ENUMERATORS):
        for (module_name, class_name), names in table.items():
            try:
                cls = _class(module_name, class_name)
            except AttributeError:
                missing.append(f"{module_name}.{class_name}")
                continue
            missing += [f"{module_name}.{class_name}.{new}" for new in names.values() if not hasattr(cls, new)]
    for (module_name, class_name), items in ITEMS.items():
        cls = _class(module_name, class_name)
        missing += [f"{module_name}.{class_name}.{path}" for path in items.values()
                    if not hasattr(cls, path.partition(".")[0])]
    for (module_name, name) in KEYWORDS:
        try:
            _class(module_name, name)
        except AttributeError:
            missing.append(f"{module_name}.{name}")
    used = set()
    for (module_name, class_name), names in METHODS_WHERE_PRESENT.items():
        try:
            cls = _class(module_name, class_name)
        except AttributeError:
            missing.append(f"{module_name}.{class_name}")
            continue
        used |= {(id(names), new) for new in present_methods(module_name, class_name, cls, names).values()}
    for names in {id(names): names for names in METHODS_WHERE_PRESENT.values()}.values():
        missing += [f"a shared table: {new}" for new in names.values() if (id(names), new) not in used]
    # An entry of NEW_METHODS names a method of its class
    for (module_name, class_name), new_names in NEW_METHODS.items():
        try:
            cls = _class(module_name, class_name)
        except AttributeError:
            missing.append(f"{module_name}.{class_name}")
            continue
        missing += [f"{module_name}.{class_name}.{new}" for new in sorted(new_names) if not hasattr(cls, new)]
    return missing
