"""
Tests that all public symbols declared in __all__ are importable and non-None.
"""
import importlib

import numpy as np
import pytest

import trexselector


MODULES_TO_CHECK = [
    "trexselector",
    "trexselector.metrics",
    "trexselector.ml_methods",
    "trexselector.ml_methods.clustering",
    "trexselector.tsolvers",
    "trexselector.tsolvers.ad",
    "trexselector.tsolvers.ad.lars_based",
    "trexselector.tsolvers.ad.omp_based",
    "trexselector.tsolvers.ad.afs_based",
    "trexselector.trex_selector_methods",
    "trexselector.trex_selector_methods.ad",
    "trexselector.utils",
]


@pytest.mark.parametrize("module_name", MODULES_TO_CHECK)
def test_all_symbols_importable(module_name):
    mod = importlib.import_module(module_name)
    all_list = getattr(mod, "__all__", [])
    assert len(all_list) > 0, f"{module_name}.__all__ is empty"
    for name in all_list:
        obj = getattr(mod, name, None)
        assert obj is not None, f"{module_name}.{name} is None or missing"


def test_top_level_submodules_accessible():
    import trexselector
    assert trexselector.metrics is not None
    assert trexselector.ml_methods is not None
    assert trexselector.tsolvers is not None
    assert trexselector.utils is not None


def test_top_level_classes_importable():
    from trexselector import (
        LLoopStrategy,
        TSolverType,
        TSolverParams,
        DummyDistribution,
        TRexControl,
        TRexResult,
        TRexSelector,
        TRexDASelector,
        TRexDAControl,
        DAMethod,
        TRexDAResult,
        TRexGVSSelector,
        TRexGVSControl,
        GVSType,
        TRexGVSResult,
        TRexScreeningSelector,
        TRexScreeningControl,
        ScreeningMethod,
        TRexScreeningResult,
        TRexBiobankScreeningSelector,
        TRexBiobankScreeningControl,
        TRexBiobankScreeningResult,
    )

    # Spot-check
    assert callable(TRexSelector)
    assert callable(TRexDASelector)
    assert callable(TRexGVSSelector)
    assert callable(TRexScreeningSelector)
    assert callable(TRexBiobankScreeningSelector)
    assert callable(DummyDistribution)
    assert callable(LLoopStrategy)
    assert callable(TSolverType)
    assert callable(TSolverParams)
    assert callable(TRexControl)
    assert callable(TRexResult)
    assert callable(TRexDAControl)
    assert callable(DAMethod)
    assert callable(TRexDAResult)
    assert callable(TRexGVSControl)
    assert callable(GVSType)
    assert callable(TRexGVSResult)
    assert callable(TRexScreeningControl)
    assert callable(ScreeningMethod)
    assert callable(TRexScreeningResult)
    assert callable(TRexBiobankScreeningControl)
    assert callable(TRexBiobankScreeningResult)


def test_utils_symbols_importable():
    from trexselector.utils import (
        AccessMode,
        MemoryMappedMatrix,
        MemoryMappedMatrixInfo,
        get_max_threads,
        get_num_threads,
        set_num_threads,
    )
    assert callable(get_max_threads)
    assert callable(get_num_threads)
    assert callable(set_num_threads)
    assert callable(MemoryMappedMatrix)
    for helper in ("from_array", "create", "info", "close", "unlink", "filename", "is_open", "mode"):
        assert callable(getattr(MemoryMappedMatrix, helper)), helper
    assert MemoryMappedMatrixInfo.__name__ == "MemoryMappedMatrixInfo"
    assert AccessMode.READ_ONLY is not None
    assert AccessMode.READ_WRITE is not None


def test_metrics_symbols_importable():
    from trexselector.metrics import (
        MetricsSummary,
        true_positives,
        false_positives,
        false_negatives,
        fdp,
        tpp,
        fdp_dense,
        tpp_dense,
        precision,
        recall,
        f1_score,
        f1,
        summary,
    )
    for function in (true_positives, false_positives, false_negatives, fdp, tpp, fdp_dense, tpp_dense, precision,
                     recall, f1_score, f1, summary):
        assert callable(function)
    assert isinstance(summary([0], [0]), MetricsSummary)


def test_tsolver_symbols_importable():
    from trexselector.tsolvers.ad import TSolverScalingMode
    from trexselector.tsolvers.ad.lars_based import (
        TSolverLARS,
        TSolverLASSO,
        TSolverStepwise,
        TSolverStagewise,
        TSolverENET,
        TSolverENETAug,
        TSolverIENETAug,
    )
    from trexselector.tsolvers.ad.omp_based import (
        TSolverOMP,
        TSolverGP,
        TSolverACGP,
        TSolverMP,
        TSolverOOLS,
        TSolverNCGMP,
        NCGMPVariant,
    )
    from trexselector.tsolvers.ad.afs_based import TSolverAFS

    for cls in (TSolverLARS, TSolverLASSO, TSolverStepwise, TSolverStagewise,
                TSolverENET, TSolverENETAug, TSolverIENETAug, TSolverOMP,
                TSolverGP, TSolverACGP, TSolverMP, TSolverOOLS,
                TSolverNCGMP, TSolverAFS):
        assert callable(cls)
    assert TSolverScalingMode.L2 is not None
    assert TSolverScalingMode.ZSCORE is not None
    from trexselector.tsolvers.ad import TSolverOptions
    from trexselector.tsolvers.ad.lars_based import TSolverIENET, TSolverTIKNET
    for cls in (TSolverIENET, TSolverTIKNET):
        assert callable(cls)
    # One default inside a selector and in the stand-alone solver; the tolerances differ on purpose
    opts = TSolverOptions()
    params = trexselector.TRexControl().solver_params
    assert (opts.lambda2, opts.rho_afs) == (0.1, 0.3)
    assert (params.lambda2, params.rho_afs) == (opts.lambda2, opts.rho_afs)
    assert params.tol == 1e-6 and opts.tol == np.finfo(float).eps
    assert NCGMPVariant.LINE_SEARCH is not None


def test_ml_methods_symbols_importable():
    from trexselector.ml_methods import (
        ZScoreScaler,
        LpNormScaler,
        NormType,
    )
    assert callable(ZScoreScaler)
    assert callable(LpNormScaler)
    assert NormType.L1 is not None
    assert NormType.L2 is not None


def test_clustering_symbols_importable():
    from trexselector.ml_methods.clustering import (
        LinkageMethod,
        DistanceMetric,
        agglomerative_cluster,
        cut_tree,
    )
    assert callable(agglomerative_cluster)
    assert callable(cut_tree)
    assert LinkageMethod.WARD is not None
    assert DistanceMetric.EUCLIDEAN is not None


def test_dummy_mechanism_levels():
    """One subpackage per dummy mechanism, mirroring cpp/src/{tsolvers,trex_selector_methods}/ad."""
    import trexselector
    from trexselector.tsolvers import ad as tsolvers_ad
    from trexselector.trex_selector_methods import ad as selectors_ad
    assert trexselector.tsolvers.__all__ == ["ad"]
    assert trexselector.trex_selector_methods.__all__ == ["ad"]
    assert tsolvers_ad.lars_based.TSolverLARS is not None
    assert tsolvers_ad.TSolverOptions is not None
    # the root re-exports the AD selectors as the everyday spelling
    assert trexselector.TRexControl is selectors_ad.TRexControl
    assert trexselector.TSolverType is selectors_ad.TSolverType
    # the compiled extension carries the same level
    from trexselector._core.tsolvers.ad.lars_based import TSolverTIKNET
    from trexselector._core.trex_selector_methods.ad import TRexTikhonovSelector
    assert callable(TSolverTIKNET) and callable(TRexTikhonovSelector)


def test_tikhonov_symbols_importable():
    from trexselector import (
        TRexTikhonovSelector,
        TRexTikhonovControl,
        TikhonovLambda2Method,
        PilotStatistic,
        TikhonovPenaltyStructure,
        Lambda2PickInfo,
        Lambda2PilotResult,
        Lambda2CVDiagnostics,
        gamma_to_K,
        build_group_centering_K,
    )
    for obj in (TRexTikhonovSelector, TRexTikhonovControl, TikhonovLambda2Method,
                PilotStatistic, TikhonovPenaltyStructure, Lambda2PickInfo, Lambda2PilotResult,
                Lambda2CVDiagnostics, gamma_to_K, build_group_centering_K):
        assert callable(obj)
    assert TikhonovLambda2Method.CV_1SE_IEN_CCD is not None
    assert TikhonovPenaltyStructure.GROUP_CENTERING is not None
