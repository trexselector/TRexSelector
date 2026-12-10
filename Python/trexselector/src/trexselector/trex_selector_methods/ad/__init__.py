"""The augmented-dummy (AD) T-Rex selectors with their controls, results and enumerations.

The seven selector classes and the two power rules are those of the package root, the same objects:
the package puts them here when it is imported. The controls, results, enumerations and the other
functions are those of the compiled extension, whose selector classes are private.
"""
from typing import TYPE_CHECKING

from ..._core.trex_selector_methods.ad import (
    LLoopStrategy,
    ScalingMode,
    normalize_design,
    NormalizedDesign,
    NormalizationParams,
    TSolverType,
    TSolverParams,
    DummyDistribution,
    TRexControl,
    TRexResult,
    # T-Rex+DA
    DAMethod,
    BTSelectionMode,
    TRexDAControl,
    TRexDAResult,
    # T-Rex+GVS
    GVSType,
    GVSLambda2Method,
    TRexGVSControl,
    TRexGVSResult,
    # T-Rex+Screening
    ScreeningMethod,
    TRexScreeningControl,
    TRexScreeningResult,
    # Biobank screening
    TRexBiobankScreeningControl,
    TRexBiobankScreeningResult,
    TRexBiobankScreeningStatistics,
    # SPCA-TRex
    SPCAMode,
    TRexSPCAControl,
    TRexSPCAResult,
    # lambda2 tuner health record (GVS and Tikhonov)
    Lambda2CVDiagnostics,
    # Tikhonov-TRex
    TikhonovLambda2Method,
    PilotStatistic,
    TikhonovPenaltyStructure,
    Lambda2PickInfo,
    Lambda2PilotResult,
    Lambda2Probe,
    Lambda2PowerRuleControl,
    Lambda2PowerRuleResult,
    TRexTikhonovControl,
    TRexTikhonovResult,
    DummyClusters,
    gamma_to_K,
    build_group_centering_K,
    default_lambda2_grid,
)

# The names that the package root defines and exports here as well
_ROOT_NAMES = (
    "TRexSelector",
    "TRexDASelector",
    "TRexGVSSelector",
    "TRexScreeningSelector",
    "TRexBiobankScreeningSelector",
    "TRexSPCASelector",
    "TRexTikhonovSelector",
    "tikhonov_lambda2_power_rule",
    "gvs_lambda2_power_rule",
)

if TYPE_CHECKING:
    from ... import (TRexBiobankScreeningSelector, TRexDASelector, TRexGVSSelector, TRexScreeningSelector,
                     TRexSelector, TRexSPCASelector, TRexTikhonovSelector, gvs_lambda2_power_rule,
                     tikhonov_lambda2_power_rule)

__all__ = [
    "LLoopStrategy",
    "ScalingMode",
    "normalize_design",
    "NormalizedDesign",
    "NormalizationParams",
    "TSolverType",
    "TSolverParams",
    "DummyDistribution",
    "TRexControl",
    "TRexResult",
    "TRexSelector",
    "DAMethod",
    "BTSelectionMode",
    "TRexDAControl",
    "TRexDAResult",
    "TRexDASelector",
    "GVSType",
    "GVSLambda2Method",
    "TRexGVSControl",
    "TRexGVSResult",
    "TRexGVSSelector",
    "ScreeningMethod",
    "TRexScreeningControl",
    "TRexScreeningResult",
    "TRexScreeningSelector",
    "TRexBiobankScreeningControl",
    "TRexBiobankScreeningResult",
    "TRexBiobankScreeningStatistics",
    "TRexBiobankScreeningSelector",
    "SPCAMode",
    "TRexSPCAControl",
    "TRexSPCAResult",
    "TRexSPCASelector",
    "Lambda2CVDiagnostics",
    "TikhonovLambda2Method",
    "PilotStatistic",
    "TikhonovPenaltyStructure",
    "Lambda2PickInfo",
    "Lambda2PilotResult",
    "Lambda2Probe",
    "Lambda2PowerRuleControl",
    "Lambda2PowerRuleResult",
    "TRexTikhonovControl",
    "TRexTikhonovResult",
    "TRexTikhonovSelector",
    "DummyClusters",
    "gamma_to_K",
    "build_group_centering_K",
    "default_lambda2_grid",
    "tikhonov_lambda2_power_rule",
    "gvs_lambda2_power_rule",
]
