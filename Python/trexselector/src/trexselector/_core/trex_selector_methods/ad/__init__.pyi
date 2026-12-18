"""
Augmented-dummy (AD) T-Rex selectors: classical, DA, GVS, screening, SPCA, Tikhonov
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import scipy.sparse
import typing
__all__: list[str] = ['ACTIVE_SET', 'AR1', 'BT', 'BTSelectionMode', 'CALIBRATED', 'CV_1SE_CCD', 'CV_1SE_IEN_CCD', 'CV_1SE_SVD', 'CV_1SE_TIK_SVD', 'CV_MIN_CCD', 'CV_MIN_IEN_CCD', 'CV_MIN_SVD', 'CV_MIN_TIK_SVD', 'DAMethod', 'DummyClusters', 'DummyDistribution', 'EN', 'EQUI', 'FeasibleOnly', 'GROUP_CENTERING', 'GROUP_MAJORITY', 'GVSLambda2Method', 'GVSType', 'HCONCAT', 'IEN', 'L2', 'LLoopStrategy', 'Lambda2CVDiagnostics', 'Lambda2PickInfo', 'Lambda2PilotResult', 'Lambda2PowerRuleControl', 'Lambda2PowerRuleResult', 'Lambda2Probe', 'MAJORITY', 'NN', 'NONE', 'NormalizationParams', 'NormalizedDesign', 'PERMUTATION', 'PERMUTATION_SEEDED', 'PILOT_KNEE', 'PRIOR_GROUPS', 'PilotStatistic', 'RFaithful', 'SEEDED', 'SKIPL', 'SPARSE_GENERAL', 'SPCAMode', 'STANDARD', 'ScalingMode', 'ScreeningMethod', 'TACGP', 'TAFS', 'TENET', 'TENET_AUG', 'TGP', 'THRESHOLDED', 'TIENET', 'TIENET_AUG', 'TIKNET', 'TLARS', 'TLASSO', 'TMP', 'TNCGMP', 'TOMP', 'TOOLS', 'TREX', 'TREX_DA_AR1', 'TREX_DA_BLOCK_EQUI', 'TREX_DA_EQUI', 'TREX_DA_NN', 'TRexBiobankScreeningControl', 'TRexBiobankScreeningResult', 'TRexBiobankScreeningSelector', 'TRexBiobankScreeningStatistics', 'TRexControl', 'TRexDAControl', 'TRexDAResult', 'TRexDASelector', 'TRexGVSControl', 'TRexGVSResult', 'TRexGVSSelector', 'TRexResult', 'TRexSPCAControl', 'TRexSPCAResult', 'TRexSPCASelector', 'TRexScreeningControl', 'TRexScreeningResult', 'TRexScreeningSelector', 'TRexSelector', 'TRexTikhonovControl', 'TRexTikhonovResult', 'TRexTikhonovSelector', 'TSTAGEWISE', 'TSTEPWISE', 'TSolverParams', 'TSolverType', 'TikhonovLambda2Method', 'TikhonovPenaltyStructure', 'ZSCORE', 'build_group_centering_K', 'default_lambda2_grid', 'gamma_to_K', 'gvs_lambda2_power_rule', 'normalize_design', 'tikhonov_lambda2_power_rule']
class BTSelectionMode:
    """
    Deprecated. Which cells of the calibration grid may win the selection of the methods BT, NN and PRIOR_GROUPS. Ignored by AR1 and EQUI.

    Members:

      FeasibleOnly : Only cells whose FDP estimate holds the target (default). This is the rule of Algorithm 1 of the dependency-aware T-Rex selector.

      RFaithful : Deprecated. Every cell with the largest selection count, also one whose FDP estimate exceeds the target, as the 1.x versions of the R package do. It is not the rule of Algorithm 1, and the theory of the paper does not cover it. It raises the realized FDR and lowers the power, most with NN at low correlation, where it exceeds the target.
    """
    FeasibleOnly: typing.ClassVar[BTSelectionMode]  # value = <BTSelectionMode.FeasibleOnly: 0>
    RFaithful: typing.ClassVar[BTSelectionMode]  # value = <BTSelectionMode.RFaithful: 1>
    __members__: typing.ClassVar[dict[str, BTSelectionMode]]  # value = {'FeasibleOnly': <BTSelectionMode.FeasibleOnly: 0>, 'RFaithful': <BTSelectionMode.RFaithful: 1>}
    @typing.overload
    def __eq__(self, other: BTSelectionMode) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: BTSelectionMode) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class DAMethod:
    """
    Dependency-aware (DA) methods.

    Members:

      AR1 : Made for a first-order autoregressive dependency across the columns. A variable is compared with a window of neighboring variables.

      EQUI : Made for variables that all share one correlation. A variable is compared with all other variables.

      BT : Binary tree, made for disjoint groups of highly correlated variables. The groups come from a hierarchical clustering.

      NN : Nearest neighbors, made for overlapping groups of highly correlated variables. The groups come from a sweep of correlation thresholds.

      PRIOR_GROUPS : Groups supplied by the user, clustered within each group. The selector sets this method itself when prior_groups is supplied. Choosing it without prior_groups raises ValueError at construction.
    """
    AR1: typing.ClassVar[DAMethod]  # value = <DAMethod.AR1: 0>
    BT: typing.ClassVar[DAMethod]  # value = <DAMethod.BT: 2>
    EQUI: typing.ClassVar[DAMethod]  # value = <DAMethod.EQUI: 1>
    NN: typing.ClassVar[DAMethod]  # value = <DAMethod.NN: 3>
    PRIOR_GROUPS: typing.ClassVar[DAMethod]  # value = <DAMethod.PRIOR_GROUPS: 4>
    __members__: typing.ClassVar[dict[str, DAMethod]]  # value = {'AR1': <DAMethod.AR1: 0>, 'EQUI': <DAMethod.EQUI: 1>, 'BT': <DAMethod.BT: 2>, 'NN': <DAMethod.NN: 3>, 'PRIOR_GROUPS': <DAMethod.PRIOR_GROUPS: 4>}
    @typing.overload
    def __eq__(self, other: DAMethod) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: DAMethod) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class DummyClusters:
    """
    The clusters of the variables for which the dummies of a run were drawn. The fields have the names of the GVS result. It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"], int, str]:
        ...
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def assigned_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Cluster of each variable (0-based, length p). Empty when the dummies are not drawn per cluster or no run was made.
        """
    @property
    def hc_linkage_used(self) -> str:
        """
        Origin of the clusters: "prior" when prior_groups was supplied, else the linkage of the clustering, "single", "complete", "average" or "wpgma". Empty when there are no clusters.
        """
    @property
    def num_groups(self) -> int:
        """
        Number of clusters (0 when there are none).
        """
class DummyDistribution:
    """
    Specification of the dummy variable distribution injected by T-Rex.

    References
    ----------
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    E. Mammen, "Bootstrap and wild bootstrap for high dimensional linear models," Ann.
      Statist., vol. 21, no. 1, pp. 255–285, 1993, doi: 10.1214/aos/1176349025.
    """
    class Type:
        """
        Dummy distribution type enumeration.

        Members:

          NORMAL

          UNIFORM

          RADEMACHER

          STUDENT_T

          LAPLACE

          GUMBEL

          TRIANGLE

          UNIFORM_SPHERE

          MAMMEN

          CONSTRAINED_SPARSE_RADEMACHER

          LOGISTIC
        """
        CONSTRAINED_SPARSE_RADEMACHER: typing.ClassVar[DummyDistribution.Type]  # value = <Type.CONSTRAINED_SPARSE_RADEMACHER: 9>
        GUMBEL: typing.ClassVar[DummyDistribution.Type]  # value = <Type.GUMBEL: 5>
        LAPLACE: typing.ClassVar[DummyDistribution.Type]  # value = <Type.LAPLACE: 4>
        LOGISTIC: typing.ClassVar[DummyDistribution.Type]  # value = <Type.LOGISTIC: 10>
        MAMMEN: typing.ClassVar[DummyDistribution.Type]  # value = <Type.MAMMEN: 8>
        NORMAL: typing.ClassVar[DummyDistribution.Type]  # value = <Type.NORMAL: 0>
        RADEMACHER: typing.ClassVar[DummyDistribution.Type]  # value = <Type.RADEMACHER: 2>
        STUDENT_T: typing.ClassVar[DummyDistribution.Type]  # value = <Type.STUDENT_T: 3>
        TRIANGLE: typing.ClassVar[DummyDistribution.Type]  # value = <Type.TRIANGLE: 6>
        UNIFORM: typing.ClassVar[DummyDistribution.Type]  # value = <Type.UNIFORM: 1>
        UNIFORM_SPHERE: typing.ClassVar[DummyDistribution.Type]  # value = <Type.UNIFORM_SPHERE: 7>
        __members__: typing.ClassVar[dict[str, DummyDistribution.Type]]  # value = {'NORMAL': <Type.NORMAL: 0>, 'UNIFORM': <Type.UNIFORM: 1>, 'RADEMACHER': <Type.RADEMACHER: 2>, 'STUDENT_T': <Type.STUDENT_T: 3>, 'LAPLACE': <Type.LAPLACE: 4>, 'GUMBEL': <Type.GUMBEL: 5>, 'TRIANGLE': <Type.TRIANGLE: 6>, 'UNIFORM_SPHERE': <Type.UNIFORM_SPHERE: 7>, 'MAMMEN': <Type.MAMMEN: 8>, 'CONSTRAINED_SPARSE_RADEMACHER': <Type.CONSTRAINED_SPARSE_RADEMACHER: 9>, 'LOGISTIC': <Type.LOGISTIC: 10>}
        @typing.overload
        def __eq__(self, other: DummyDistribution.Type) -> bool:
            ...
        @typing.overload
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        @typing.overload
        def __ne__(self, other: DummyDistribution.Type) -> bool:
            ...
        @typing.overload
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    CONSTRAINED_SPARSE_RADEMACHER: typing.ClassVar[DummyDistribution.Type]  # value = <Type.CONSTRAINED_SPARSE_RADEMACHER: 9>
    GUMBEL: typing.ClassVar[DummyDistribution.Type]  # value = <Type.GUMBEL: 5>
    LAPLACE: typing.ClassVar[DummyDistribution.Type]  # value = <Type.LAPLACE: 4>
    LOGISTIC: typing.ClassVar[DummyDistribution.Type]  # value = <Type.LOGISTIC: 10>
    MAMMEN: typing.ClassVar[DummyDistribution.Type]  # value = <Type.MAMMEN: 8>
    NORMAL: typing.ClassVar[DummyDistribution.Type]  # value = <Type.NORMAL: 0>
    RADEMACHER: typing.ClassVar[DummyDistribution.Type]  # value = <Type.RADEMACHER: 2>
    STUDENT_T: typing.ClassVar[DummyDistribution.Type]  # value = <Type.STUDENT_T: 3>
    TRIANGLE: typing.ClassVar[DummyDistribution.Type]  # value = <Type.TRIANGLE: 6>
    UNIFORM: typing.ClassVar[DummyDistribution.Type]  # value = <Type.UNIFORM: 1>
    UNIFORM_SPHERE: typing.ClassVar[DummyDistribution.Type]  # value = <Type.UNIFORM_SPHERE: 7>
    @staticmethod
    def constrained_sparse_rademacher(s: typing.SupportsFloat | typing.SupportsIndex = 0.1) -> DummyDistribution:
        """
        Create Constrained Sparse Rademacher distribution: an entry is +1 or -1 with probability s / 2 each and 0 otherwise, s in (0, 1] (default 0.1), and s = 1 gives the Rademacher distribution.
        """
    @staticmethod
    def gumbel(location: typing.SupportsFloat | typing.SupportsIndex = 0.0, scale: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> DummyDistribution:
        """
        Create Gumbel distribution.
        """
    @staticmethod
    def laplace(location: typing.SupportsFloat | typing.SupportsIndex = 0.0, scale: typing.SupportsFloat | typing.SupportsIndex = 0.7071067811865475) -> DummyDistribution:
        """
        Create Laplace distribution.
        """
    @staticmethod
    def logistic(location: typing.SupportsFloat | typing.SupportsIndex = 0.0, scale: typing.SupportsFloat | typing.SupportsIndex = 0.5513288954217921) -> DummyDistribution:
        """
        Create Logistic distribution.
        """
    @staticmethod
    def mammen(p1: typing.SupportsFloat | typing.SupportsIndex = 0.7236067977499789, p2: typing.SupportsFloat | typing.SupportsIndex = 0.27639320225002106) -> DummyDistribution:
        """
        Create Mammen two-point distribution.
        """
    @staticmethod
    def normal() -> DummyDistribution:
        """
        Create Normal distribution.
        """
    @staticmethod
    def rademacher() -> DummyDistribution:
        """
        Create Rademacher distribution.
        """
    @staticmethod
    def student_t(df: typing.SupportsFloat | typing.SupportsIndex = 5.0) -> DummyDistribution:
        """
        Create Student's t-distribution.
        """
    @staticmethod
    def triangle(a: typing.SupportsFloat | typing.SupportsIndex = -2.449489742783178, b: typing.SupportsFloat | typing.SupportsIndex = 0.0, c: typing.SupportsFloat | typing.SupportsIndex = 2.449489742783178) -> DummyDistribution:
        """
        Create Triangle distribution.
        """
    @staticmethod
    def uniform(a: typing.SupportsFloat | typing.SupportsIndex = 1.7320508075688772) -> DummyDistribution:
        """
        Create Uniform U(-a, a) distribution.
        """
    @staticmethod
    def uniform_sphere(dim: typing.SupportsInt | typing.SupportsIndex = 3) -> DummyDistribution:
        """
        Create Uniform distribution on the unit d-sphere.
        """
    def __init__(self) -> None:
        """
        Default constructor: Normal distribution.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def get_type(self) -> DummyDistribution.Type:
        """
        Get the distribution type.
        """
    @property
    def constrained_sparse_rademacher_s(self) -> float:
        """
        Sparsity parameter s of the constrained sparse Rademacher distribution in (0, 1] (default 0.1).
        """
    @constrained_sparse_rademacher_s.setter
    def constrained_sparse_rademacher_s(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gumbel_location(self) -> float:
        """
        Location of the Gumbel distribution (default 0).
        """
    @gumbel_location.setter
    def gumbel_location(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gumbel_scale(self) -> float:
        """
        Scale of the Gumbel distribution (default 1).
        """
    @gumbel_scale.setter
    def gumbel_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def laplace_location(self) -> float:
        """
        Location of the Laplace distribution (default 0).
        """
    @laplace_location.setter
    def laplace_location(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def laplace_scale(self) -> float:
        """
        Scale of the Laplace distribution (default 1 / sqrt(2)).
        """
    @laplace_scale.setter
    def laplace_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def logistic_location(self) -> float:
        """
        Location of the logistic distribution (default 0).
        """
    @logistic_location.setter
    def logistic_location(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def logistic_scale(self) -> float:
        """
        Scale of the logistic distribution (default sqrt(3) / pi).
        """
    @logistic_scale.setter
    def logistic_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def mammen_param_p1(self) -> float:
        """
        Probability of the point -(sqrt(5) - 1) / 2 of the Mammen distribution.
        """
    @mammen_param_p1.setter
    def mammen_param_p1(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def mammen_param_p2(self) -> float:
        """
        Probability of the point (sqrt(5) + 1) / 2 of the Mammen distribution.
        """
    @mammen_param_p2.setter
    def mammen_param_p2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sphere_dim(self) -> int:
        """
        Dimension of the sphere of the uniform sphere distribution (default 3).
        """
    @sphere_dim.setter
    def sphere_dim(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def student_t_df(self) -> float:
        """
        Degrees of freedom of Student's t-distribution (default 5).
        """
    @student_t_df.setter
    def student_t_df(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def triangle_a(self) -> float:
        """
        Lower bound of the triangle distribution (default -sqrt(6)).
        """
    @triangle_a.setter
    def triangle_a(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def triangle_b(self) -> float:
        """
        Mode of the triangle distribution (default 0).
        """
    @triangle_b.setter
    def triangle_b(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def triangle_c(self) -> float:
        """
        Upper bound of the triangle distribution (default sqrt(6)).
        """
    @triangle_c.setter
    def triangle_c(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def uniform_a(self) -> float:
        """
        Half-range of the uniform distribution U(-a, a) (default sqrt(3)).
        """
    @uniform_a.setter
    def uniform_a(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class GVSLambda2Method:
    """
    Rule for auto-selecting the ridge parameter lambda2 when lambda2 < 0.

    Members:

      CV_1SE_SVD : JacobiSVD ridge CV, 1-SE rule.

      CV_MIN_SVD : JacobiSVD ridge CV, minimum-CV-error rule.

      CV_1SE_CCD : Coordinate-descent ridge CV, glmnet-faithful 1-SE rule (default).

      CV_MIN_CCD : Coordinate-descent ridge CV, glmnet-faithful minimum rule.

      CV_1SE_IEN_CCD : IEN-geometry coordinate-descent CV (lambda1 profiled, group-consuming), 1-SE rule. IEN default.

      CV_MIN_IEN_CCD : IEN-geometry coordinate-descent CV (lambda1 profiled, group-consuming), minimum rule.

      CV_1SE_TIK_SVD : Generalized-Tikhonov SVD ridge CV (IEN geometry), 1-SE rule.

      CV_MIN_TIK_SVD : Generalized-Tikhonov SVD ridge CV (IEN geometry), minimum rule.
    """
    CV_1SE_CCD: typing.ClassVar[GVSLambda2Method]  # value = <GVSLambda2Method.CV_1SE_CCD: 2>
    CV_1SE_IEN_CCD: typing.ClassVar[GVSLambda2Method]  # value = <GVSLambda2Method.CV_1SE_IEN_CCD: 4>
    CV_1SE_SVD: typing.ClassVar[GVSLambda2Method]  # value = <GVSLambda2Method.CV_1SE_SVD: 0>
    CV_1SE_TIK_SVD: typing.ClassVar[GVSLambda2Method]  # value = <GVSLambda2Method.CV_1SE_TIK_SVD: 6>
    CV_MIN_CCD: typing.ClassVar[GVSLambda2Method]  # value = <GVSLambda2Method.CV_MIN_CCD: 3>
    CV_MIN_IEN_CCD: typing.ClassVar[GVSLambda2Method]  # value = <GVSLambda2Method.CV_MIN_IEN_CCD: 5>
    CV_MIN_SVD: typing.ClassVar[GVSLambda2Method]  # value = <GVSLambda2Method.CV_MIN_SVD: 1>
    CV_MIN_TIK_SVD: typing.ClassVar[GVSLambda2Method]  # value = <GVSLambda2Method.CV_MIN_TIK_SVD: 7>
    __members__: typing.ClassVar[dict[str, GVSLambda2Method]]  # value = {'CV_1SE_SVD': <GVSLambda2Method.CV_1SE_SVD: 0>, 'CV_MIN_SVD': <GVSLambda2Method.CV_MIN_SVD: 1>, 'CV_1SE_CCD': <GVSLambda2Method.CV_1SE_CCD: 2>, 'CV_MIN_CCD': <GVSLambda2Method.CV_MIN_CCD: 3>, 'CV_1SE_IEN_CCD': <GVSLambda2Method.CV_1SE_IEN_CCD: 4>, 'CV_MIN_IEN_CCD': <GVSLambda2Method.CV_MIN_IEN_CCD: 5>, 'CV_1SE_TIK_SVD': <GVSLambda2Method.CV_1SE_TIK_SVD: 6>, 'CV_MIN_TIK_SVD': <GVSLambda2Method.CV_MIN_TIK_SVD: 7>}
    @typing.overload
    def __eq__(self, other: GVSLambda2Method) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: GVSLambda2Method) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GVSType:
    """
    Penalty of the grouped selection of T-Rex+GVS.

    Members:

      EN : Elastic net (solver_type of the control: TENET or TENET_AUG).

      IEN : Informed elastic net, with the groups in the penalty (solver_type of the control: TIENET or TIENET_AUG, and the default TENET stands for TIENET).
    """
    EN: typing.ClassVar[GVSType]  # value = <GVSType.EN: 0>
    IEN: typing.ClassVar[GVSType]  # value = <GVSType.IEN: 1>
    __members__: typing.ClassVar[dict[str, GVSType]]  # value = {'EN': <GVSType.EN: 0>, 'IEN': <GVSType.IEN: 1>}
    @typing.overload
    def __eq__(self, other: GVSType) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: GVSType) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class LLoopStrategy:
    """
    L-loop strategy controlling how dummy variables are constructed in each experiment.

    Members:

      SKIPL : Stored, one-shot: fixed dummies = max_dummy_multiplier * p.

      STANDARD : Stored; fresh dummies at each L-loop iteration (default).

      HCONCAT : Stored; the dummy matrices grow by p columns per L step (faster, nearly the same FDR in simulations, not the same selection as STANDARD).

      PERMUTATION : Stored base dummy matrix + deterministic row permutations per experiment.

      PERMUTATION_SEEDED : Seed-derived base + row permutations per experiment; nothing stored.

      SEEDED : The storage-free twin of STANDARD: fresh dummies at every L step, re-derived from the seed per experiment and bit-identical to STANDARD for the same seed; nothing stored.
    """
    HCONCAT: typing.ClassVar[LLoopStrategy]  # value = <LLoopStrategy.HCONCAT: 2>
    PERMUTATION: typing.ClassVar[LLoopStrategy]  # value = <LLoopStrategy.PERMUTATION: 3>
    PERMUTATION_SEEDED: typing.ClassVar[LLoopStrategy]  # value = <LLoopStrategy.PERMUTATION_SEEDED: 4>
    SEEDED: typing.ClassVar[LLoopStrategy]  # value = <LLoopStrategy.SEEDED: 5>
    SKIPL: typing.ClassVar[LLoopStrategy]  # value = <LLoopStrategy.SKIPL: 0>
    STANDARD: typing.ClassVar[LLoopStrategy]  # value = <LLoopStrategy.STANDARD: 1>
    __members__: typing.ClassVar[dict[str, LLoopStrategy]]  # value = {'SKIPL': <LLoopStrategy.SKIPL: 0>, 'STANDARD': <LLoopStrategy.STANDARD: 1>, 'HCONCAT': <LLoopStrategy.HCONCAT: 2>, 'PERMUTATION': <LLoopStrategy.PERMUTATION: 3>, 'PERMUTATION_SEEDED': <LLoopStrategy.PERMUTATION_SEEDED: 4>, 'SEEDED': <LLoopStrategy.SEEDED: 5>}
    @typing.overload
    def __eq__(self, other: LLoopStrategy) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: LLoopStrategy) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Lambda2CVDiagnostics:
    """
    Health record of a lambda2 tuner run: whether it ran, its cost, the truncation-edge count, and the boundary-pick guard fields for the returned pick (grid_index / grid_size, at_grid_edge, profile_at_edge, boundary_pick). It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[bool, float, int, int, float, bool, int, int, bool, bool, bool, bool]:
        ...
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def at_grid_edge(self) -> bool:
        """
        The returned lambda2 is the first or last grid point: the grid boundary, not a CV optimum.
        """
    @property
    def boundary_pick(self) -> bool:
        """
        at_grid_edge or profile_at_edge: the selector warned once and returned the pick unchanged.
        """
    @property
    def dfmax_ratio(self) -> float:
        """
        IEN tuner: the support-cap ratio it was called with (cv_dfmax_ratio, as passed; <= 0 disabled the cap). 0 when no IEN-geometry tuner ran.
        """
    @property
    def grid_index(self) -> int:
        """
        0-based index of the returned lambda2 on the tuner's grid (-1: no tuner ran).
        """
    @property
    def grid_size(self) -> int:
        """
        Number of lambda2 grid points searched (0: no tuner ran).
        """
    @property
    def low_dimensional(self) -> bool:
        """
        p <= cap: the cap was inert.
        """
    @property
    def num_profile_at_edge(self) -> int:
        """
        lambda2 values whose profiled lambda_1 optimum landed on a truncation edge (0 = healthy).
        """
    @property
    def profile_at_edge(self) -> bool:
        """
        IEN tuner: the profiled lambda_1 optimum of the chosen lambda2 sat on the truncation edge of the lambda_1 path.
        """
    @property
    def profile_at_support_cap(self) -> bool:
        """
        IEN tuner: profile_at_edge, and that edge is the support cap (raise cv_dfmax_ratio to move it).
        """
    @property
    def ran(self) -> bool:
        """
        A tuner ran (False: lambda2 came from the caller).
        """
    @property
    def seconds(self) -> float:
        """
        Wall-clock seconds spent resolving lambda2.
        """
    @property
    def support_cap(self) -> int:
        """
        Support cap (glmnet dfmax) applied, or -1 when disabled.
        """
class Lambda2PickInfo:
    """
    How the knee was read off a selection-count profile (the pilot rule and the power rule). It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[int, int, int]:
        ...
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def index(self) -> int:
        """
        0-based index of the pick on the grid.
        """
    @property
    def max_num_selected(self) -> int:
        """
        Largest selection count on the grid.
        """
    @property
    def num_ties(self) -> int:
        """
        Grid values within the tolerance of the maximum (at tolerance 0: the values attaining it).
        """
class Lambda2PilotResult:
    """
    What the lambda2 pilot of the last select() or run_pilot_only() did: the grid, the counts and curves per grid value, the pick and the size of the pilot. It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[bool, list[float], float, list[int], list[list[int]], list[list[float]], list[int], list[int], list[int], list[float], Lambda2PickInfo, int, float, bool, bool, int, int, int, int, float]:
        ...
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def K_pilot(self) -> int:
        """
        Pilot experiments per grid value that ran: pilot_K, capped at K.
        """
    @property
    def L_0(self) -> int:
        """
        Number of pilot dummies, pilot_dummy_multiplier times p.
        """
    @property
    def T_pilot(self) -> int:
        """
        Stopping time of the pilot paths that was used: pilot_T, capped at min(L_0, ceil(n / 2)).
        """
    @property
    def at_lower_end(self) -> bool:
        """
        The pick sits on the first grid value.
        """
    @property
    def at_upper_end(self) -> bool:
        """
        The pick sits on the last grid value: widen the grid before trusting it.
        """
    @property
    def calibrated(self) -> list[int]:
        """
        The calibrated pilot selection count per grid value.
        """
    @property
    def counts(self) -> list[int]:
        """
        The count the pick was read off, per grid value: the count of pilot_statistic.
        """
    @property
    def curve_majority(self) -> list[list[int]]:
        """
        The majority count per grid value and pilot stopping time t = 1 .. T_pilot.
        """
    @property
    def curve_soft(self) -> list[list[float]]:
        """
        The mean number of variables ahead of the t-th dummy, per grid value and t (a diagnostic).
        """
    @property
    def dummy_tag(self) -> int:
        """
        Seed tag under which the pilot dummies were drawn.
        """
    @property
    def grid(self) -> list[float]:
        """
        The lambda2 values the pilot ran at, ascending and without duplicates: pilot_grid times grid_scale.
        """
    @property
    def grid_scale(self) -> float:
        """
        The factor between pilot_grid and grid: n - 1 under ScalingMode.ZSCORE, 1 otherwise.
        """
    @property
    def group_majority(self) -> list[int]:
        """
        The group-majority count per grid value: the members ahead, summed over the groups that reach pilot_group_fraction. Zeros without prior_groups.
        """
    @property
    def groups_qualifying(self) -> list[int]:
        """
        The number of groups that reach pilot_group_fraction, per grid value. Zeros without prior_groups.
        """
    @property
    def index(self) -> int:
        """
        0-based index of the pick into grid.
        """
    @property
    def lambda2(self) -> float:
        """
        The picked lambda2, grid[index], on the working scale.
        """
    @property
    def pick(self) -> Lambda2PickInfo:
        """
        Lambda2PickInfo of the pick.
        """
    @property
    def probe_seconds(self) -> list[float]:
        """
        Wall-clock seconds per grid value.
        """
    @property
    def ran(self) -> bool:
        """
        A pilot ran (False: lambda2 came from the caller or a cross-validation rule).
        """
    @property
    def seconds(self) -> float:
        """
        Wall-clock seconds of the whole pilot.
        """
class Lambda2PowerRuleControl:
    """
    The control of the lambda2 power rules: the grid and the knee. The control of the selector, the other input of a rule, holds everything the probes share. Construct it with keywords, Lambda2PowerRuleControl(grid=[0, 1, 10], knee_tolerance=0), or set the fields.
    """
    def __copy__(self) -> Lambda2PowerRuleControl:
        """
        An independent copy of the control.
        """
    def __deepcopy__(self, memo: dict) -> Lambda2PowerRuleControl:
        """
        An independent copy of the control.
        """
    @typing.overload
    def __init__(self) -> None:
        """
        The defaults: the grid of the pilot rule and the knee tolerance 1.
        """
    @typing.overload
    def __init__(self, **kwargs) -> None:
        """
        Keyword constructor: every keyword names a field, and a field that the call leaves out keeps its default. The fields stay writable afterwards.

        Fields: grid, knee_tolerance.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def grid(self) -> list[float]:
        """
        lambda2 candidates (>= 0, finite), stated for columns of unit L2 norm. The rule sorts them and drops duplicates. Under ScalingMode.ZSCORE the probes run at these values times n - 1. Default: default_lambda2_grid(), the grid of the pilot rule. Keep 0 on the grid so that no penalty is an admissible answer.
        """
    @grid.setter
    def grid(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def knee_tolerance(self) -> float:
        """
        How many selections below the largest count still count as on the plateau. Default 1, and 0 reads the largest selection, ties toward the smallest lambda2.
        """
    @knee_tolerance.setter
    def knee_tolerance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Lambda2PowerRuleResult:
    """
    The full lambda2 profile and its knee: every grid value's selection, the pick and the boundary flags. It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[float, float, int, int, list[Lambda2Probe], Lambda2PickInfo, bool, bool, float]:
        ...
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    def counts(self) -> list[int]:
        """
        The selection counts, ascending in lambda2.
        """
    def selection(self) -> list[int]:
        """
        The selection at the chosen lambda2 (0-based, ascending).
        """
    @property
    def at_lower_end(self) -> bool:
        """
        The pick sits on the first grid value.
        """
    @property
    def at_upper_end(self) -> bool:
        """
        The pick sits on the last grid value, a boundary solution: widen the grid before trusting it.
        """
    @property
    def grid_scale(self) -> float:
        """
        The factor between the supplied grid and the values the probes ran at: n - 1 under ScalingMode.ZSCORE, 1 otherwise.
        """
    @property
    def index(self) -> int:
        """
        0-based index of the pick into probes.
        """
    @property
    def lambda2(self) -> float:
        """
        The chosen lambda2, on the working scale of the runs. Supplied as lambda2, it reproduces the selection at the pick.
        """
    @property
    def pick(self) -> Lambda2PickInfo:
        """
        Lambda2PickInfo of the pick.
        """
    @property
    def probes(self) -> list[Lambda2Probe]:
        """
        Every grid value's selection, ascending in lambda2.
        """
    @property
    def seconds(self) -> float:
        """
        Wall-clock seconds of the whole profile.
        """
    @property
    def seed(self) -> int:
        """
        The seed of every probe: the seed of the control, or the one drawn for a negative seed. A control with this seed repeats the profile.
        """
class Lambda2Probe:
    """
    One grid value's selection in the full lambda2 profile of tikhonov_lambda2_power_rule(). It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[float, list[int], int, float]:
        ...
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def T_stop(self) -> int:
        """
        The calibrated stopping time of the run.
        """
    @property
    def lambda2(self) -> float:
        """
        The lambda2 this probe ran at: the grid value times grid_scale of the result.
        """
    @property
    def seconds(self) -> float:
        """
        Wall-clock seconds of the run.
        """
    @property
    def selected_indices(self) -> list[int]:
        """
        The selected variables (0-based, ascending).
        """
class NormalizationParams:
    """
    The parameters of the selectors' normalization of a design: scaling_mode, X_means, X_scales (the per-column divisors: L2 norms for L2, sample SDs for ZSCORE, ones for NONE) and y_mean.
    """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def X_means(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        The column means of X (zeros under NONE).
        """
    @property
    def X_scales(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        The per-column divisors of X (ones under NONE).
        """
    @property
    def scaling_mode(self) -> ScalingMode:
        """
        The mode of the normalization.
        """
    @property
    def y_mean(self) -> float:
        """
        The mean of y (0 under NONE).
        """
class NormalizedDesign:
    """
    The result of normalize_design(): the normalized copies X and y and their NormalizationParams params.
    """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def X(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        The normalized copy of X (a writable, Fortran-ordered view of the object). The attribute cannot be set, so the buffer lives as long as the object.
        """
    @property
    def params(self) -> NormalizationParams:
        """
        The parameters of the normalization (NormalizationParams).
        """
    @property
    def y(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        The centered copy of y (a writable view of the object). The attribute cannot be set.
        """
class PilotStatistic:
    """
    The count the pilot rule picks on, per value of the grid. The record holds all three.

    Members:

      MAJORITY : The number of variables ahead of the T_pilot-th dummy in more than half of the pilot experiments, the count of the T-Rex selector at the voting level 1/2. Zero under the global null.

      CALIBRATED : The T-Rex selection rule applied to the pilot data: the largest selection whose estimated FDP stays within tFDR. Coarser at a small pilot_K.

      GROUP_MAJORITY : The MAJORITY count restricted to the groups of prior_groups in which at least pilot_group_fraction of the members are ahead. A group that enters as a whole counts with its members, a group that enters as a minority counts nothing. It needs prior_groups.
    """
    CALIBRATED: typing.ClassVar[PilotStatistic]  # value = <PilotStatistic.CALIBRATED: 1>
    GROUP_MAJORITY: typing.ClassVar[PilotStatistic]  # value = <PilotStatistic.GROUP_MAJORITY: 2>
    MAJORITY: typing.ClassVar[PilotStatistic]  # value = <PilotStatistic.MAJORITY: 0>
    __members__: typing.ClassVar[dict[str, PilotStatistic]]  # value = {'MAJORITY': <PilotStatistic.MAJORITY: 0>, 'CALIBRATED': <PilotStatistic.CALIBRATED: 1>, 'GROUP_MAJORITY': <PilotStatistic.GROUP_MAJORITY: 2>}
    @typing.overload
    def __eq__(self, other: PilotStatistic) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: PilotStatistic) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class SPCAMode:
    """
    Assembly of the sparse loading vector from the selected set.

    Members:

      ACTIVE_SET : Ridge regression of the component on the selected variables, normalized to unit length. The T-Rex PCA of the paper.

      THRESHOLDED : The largest ordinary PCA loadings in absolute value, as many as variables were selected, normalized to unit length. The T-Rex Thresholded PCA of the paper.
    """
    ACTIVE_SET: typing.ClassVar[SPCAMode]  # value = <SPCAMode.ACTIVE_SET: 0>
    THRESHOLDED: typing.ClassVar[SPCAMode]  # value = <SPCAMode.THRESHOLDED: 1>
    __members__: typing.ClassVar[dict[str, SPCAMode]]  # value = {'ACTIVE_SET': <SPCAMode.ACTIVE_SET: 0>, 'THRESHOLDED': <SPCAMode.THRESHOLDED: 1>}
    @typing.overload
    def __eq__(self, other: SPCAMode) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: SPCAMode) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class ScalingMode:
    """
    Working-design convention of the T-Rex selectors. L2 and ZSCORE center X and y and scale the columns of X (dummies follow); NONE leaves X and y exactly as supplied (user-managed centering and scaling, e.g. a pre-normalized design or an intercept-free dictionary), with the dummies kept on the unit-L2 standard.

    Members:

      L2 : Divide each centered column by its L2 norm (unit L2 norm).

      ZSCORE : Divide each centered column by its sample SD (n-1); glmnet standardize=TRUE convention.

      NONE : Leave X and y untouched (no centering, no scaling); the design should be unit-L2-commensurate since the dummies keep the unit-L2 standard. A design pre-normalized with normalize_design() selects under NONE with precentered=True exactly what the raw design selects under L2.
    """
    L2: typing.ClassVar[ScalingMode]  # value = <ScalingMode.L2: 0>
    NONE: typing.ClassVar[ScalingMode]  # value = <ScalingMode.NONE: 2>
    ZSCORE: typing.ClassVar[ScalingMode]  # value = <ScalingMode.ZSCORE: 1>
    __members__: typing.ClassVar[dict[str, ScalingMode]]  # value = {'L2': <ScalingMode.L2: 0>, 'ZSCORE': <ScalingMode.ZSCORE: 1>, 'NONE': <ScalingMode.NONE: 2>}
    @typing.overload
    def __eq__(self, other: ScalingMode) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: ScalingMode) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class ScreeningMethod:
    """
    Variants of the screening: without or with a dependency-aware filter on the relative occurrences.

    Members:

      TREX : Screening without a dependency-aware filter.

      TREX_DA_AR1 : Screening with the dependency-aware filter for a first-order autoregressive dependency: a variable is compared with the neighbors inside the AR(1) window.

      TREX_DA_EQUI : Screening with the dependency-aware filter for equi-correlated variables: a variable is compared with all other variables.

      TREX_DA_BLOCK_EQUI : Screening with the dependency-aware filter for block equi-correlated variables: the same comparison inside contiguous blocks.

      TREX_DA_NN : Screening with the dependency-aware filter of the nearest neighbors: a variable is compared with the neighbors inside the AR(1) window whose sample correlation reaches rho_thresh_da, and a variable without such a neighbor keeps its relative occurrence. With a threshold at or above the correlation of the data no neighbor is left, and the variant selects as TREX.
    """
    TREX: typing.ClassVar[ScreeningMethod]  # value = <ScreeningMethod.TREX: 0>
    TREX_DA_AR1: typing.ClassVar[ScreeningMethod]  # value = <ScreeningMethod.TREX_DA_AR1: 1>
    TREX_DA_BLOCK_EQUI: typing.ClassVar[ScreeningMethod]  # value = <ScreeningMethod.TREX_DA_BLOCK_EQUI: 3>
    TREX_DA_EQUI: typing.ClassVar[ScreeningMethod]  # value = <ScreeningMethod.TREX_DA_EQUI: 2>
    TREX_DA_NN: typing.ClassVar[ScreeningMethod]  # value = <ScreeningMethod.TREX_DA_NN: 4>
    __members__: typing.ClassVar[dict[str, ScreeningMethod]]  # value = {'TREX': <ScreeningMethod.TREX: 0>, 'TREX_DA_AR1': <ScreeningMethod.TREX_DA_AR1: 1>, 'TREX_DA_EQUI': <ScreeningMethod.TREX_DA_EQUI: 2>, 'TREX_DA_BLOCK_EQUI': <ScreeningMethod.TREX_DA_BLOCK_EQUI: 3>, 'TREX_DA_NN': <ScreeningMethod.TREX_DA_NN: 4>}
    @typing.overload
    def __eq__(self, other: ScreeningMethod) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: ScreeningMethod) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class TRexBiobankScreeningControl(TRexScreeningControl):
    """
    Control parameters for TRexBiobankScreeningSelector: the settings of TRexControl, those of TRexScreeningControl for the screening runs, and the two FDR bounds, on one level. The base settings serve the screening runs and the fallback T-Rex selector. use_bootstrap_ci has no effect, because the biobank screening computes the ordinary and the bootstrap variant for every phenotype. The L-loop strategies HCONCAT and SKIPL are refused, as by TRexScreeningSelector.
    """
    def __copy__(self) -> TRexBiobankScreeningControl:
        """
        An independent copy of the control.
        """
    def __deepcopy__(self, memo: dict) -> TRexBiobankScreeningControl:
        """
        An independent copy of the control.
        """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, **kwargs) -> None:
        """
        Keyword constructor: every keyword names a field, and a field that the call leaves out keeps its default. The fields stay writable afterwards.

        Fields: K, R_boot, ci_grid_step, corr_coef, dummy_distribution, lloop_strategy, lower_bound_FDR, max_dummy_multiplier, max_inner_threads, max_outer_threads, n_blocks, opt_thresh, parallel_rnd_experiments, precentered, rho_thresh_da, scaling_mode, screening_method, seed, solver_params, solver_type, tFDR, tloop_max_stagnant_steps, tloop_stagnation_stop, upper_bound_FDR, use_bootstrap_ci, use_max_T_stop, use_memory_mapping, verbose.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def lower_bound_FDR(self) -> float:
        """
        Lower bound of the accepted range of the FDR estimate of the screening (default 0.05). An estimate below it suggests too little power.
        """
    @lower_bound_FDR.setter
    def lower_bound_FDR(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def upper_bound_FDR(self) -> float:
        """
        Upper bound of the accepted range of the FDR estimate of the screening (default 0.15). An estimate above it suggests too many false discoveries. The selector refuses bounds outside 0 <= lower_bound_FDR <= upper_bound_FDR <= 1.
        """
    @upper_bound_FDR.setter
    def upper_bound_FDR(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class TRexBiobankScreeningResult:
    """
    Result of screening a single phenotype. select() returns one for a response vector and a list of them for a response matrix. It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[int, list[int], float, str, float, float, list[int], list[int], bool]:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def estimated_FDR(self) -> float:
        """
        FDR level of the final selection: the estimate of the accepted screening variant, or, for a fallback result, the target level tFDR, at which the T-Rex selector aims to control the FDR. An estimate can equal the target, so fallback_used tells the two cases apart.
        """
    @property
    def estimated_FDR_bootstrap(self) -> float:
        """
        Estimated FDR of the bootstrap screening, stored for every phenotype, a fallback result included.
        """
    @property
    def estimated_FDR_ordinary(self) -> float:
        """
        Estimated FDR of the ordinary screening, stored for every phenotype, a fallback result included.
        """
    @property
    def fallback_used(self) -> bool:
        """
        True if the fallback T-Rex selector gave the final selection. estimated_FDR then holds the target level and not an estimate.
        """
    @property
    def method_used(self) -> str:
        """
        Method that gave the final selection: 'Screen-TRex (ordinary)', 'Screen-TRex (bootstrap-CI)' or 'T-Rex (fallback)'.
        """
    @property
    def phenotype_index(self) -> int:
        """
        0-based column index of the screened phenotype.
        """
    @property
    def selected_indices(self) -> list[int]:
        """
        0-based indices of selected predictors.
        """
    @property
    def selected_indices_bootstrap(self) -> list[int]:
        """
        Selected indices of the bootstrap screening (0-based), stored for every phenotype, also when another method gave the final selection.
        """
    @property
    def selected_indices_ordinary(self) -> list[int]:
        """
        Selected indices of the ordinary screening (0-based), stored for every phenotype, also when another method gave the final selection.
        """
class TRexBiobankScreeningSelector:
    """
    Biobank screening with the T-Rex selector: per phenotype the fast screening
    (T-Rex+Screening), and the T-Rex selector as fallback when no FDR estimate of the
    screening lies in the accepted range or the accepted selection is empty.

    Notes
    -----
    Decision rule per phenotype. The screening gives two FDR estimates, the one of its
    ordinary variant and the one of its bootstrap variant. A variant is accepted when its
    estimate lies in [lower_bound_FDR, upper_bound_FDR]. Of two accepted variants the one
    with the larger estimate is taken, and the bootstrap variant on a tie. With no accepted
    variant the T-Rex selector runs at the target tFDR of the control, and so it does when the
    taken variant selected nothing (step 2.3 of Algorithm 1). The estimate of an empty
    selection is 0.

    Both estimates come from one set of K experiments. The screening runs once, and the
    bootstrap variant is derived from its coefficients.

    L-loop strategies. STANDARD (default), SEEDED, PERMUTATION and PERMUTATION_SEEDED, as for
    TRexScreeningSelector. HCONCAT and SKIPL are refused.

    Warnings. A warning of a run that the screening builds starts with the name of that
    run, "TRexScreeningSelector: " for the screening of a phenotype and "TRexSelector: "
    for the fallback. The checks at construction speak under the name of this selector.

    References
    ----------
    J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for fast
      screening of large-scale genomics biobanks," in Proc. 22nd IEEE Statist. Signal
      Process. Workshop (SSP), 2023, pp. 666–670, doi: 10.1109/SSP53291.2023.10207957.
    F. Scheidt, J. Machkour, and M. Muma, "Solving FDR-controlled sparse regression problems
      with five million variables on a laptop," in Proc. IEEE 9th Int. Workshop Comput. Adv.
      Multi-Sensor Adapt. Process. (CAMSAP), 2023, pp. 116–120,
      doi: 10.1109/CAMSAP58249.2023.10403478.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], biobank_screening_control: TRexBiobankScreeningControl = ...) -> None:
        """
        Construct for a single phenotype (1-D y). X and y are accessed zero-copy. A negative seed of the control (default: -1) gives a run that is not reproducible. tFDR of the control is the target of the fallback T-Rex selector.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], Y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], biobank_screening_control: TRexBiobankScreeningControl = ...) -> None:
        """
        Construct for multiple phenotypes (2-D Y). X and Y are accessed zero-copy. Phenotype i (0-based) runs with seed + i, so the phenotypes draw independent dummies and a single phenotype is reproduced by a single-phenotype run with that seed.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], biobank_screening_control: TRexBiobankScreeningControl = ...) -> None:
        """
        Single phenotype (1-D y). Construct on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. X must be a Fortran-contiguous float64 array and is accessed zero-copy. The selector standardizes the design in place and restores it under ScalingMode.L2 and ScalingMode.ZSCORE, which needs a writable array. Under ScalingMode.NONE it writes nothing and accepts an array that is not writable. Otherwise ValueError is raised.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], Y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], biobank_screening_control: TRexBiobankScreeningControl = ...) -> None:
        """
        Multiple phenotypes (2-D Y). Construct on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. X must be a Fortran-contiguous float64 array and is accessed zero-copy. The selector standardizes the design in place and restores it under ScalingMode.L2 and ScalingMode.ZSCORE, which needs a writable array. Under ScalingMode.NONE it writes nothing and accepts an array that is not writable. Otherwise ValueError is raised.
        """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], Y: numpy.typing.NDArray[numpy.float64], biobank_screening_control: TRexBiobankScreeningControl = ...) -> None:
        """
        Multiple phenotypes (2-D Y) with a response matrix that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. Y must be a Fortran-contiguous float64 array and is accessed zero-copy. The selector only reads Y.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], Y: numpy.typing.NDArray[numpy.float64], biobank_screening_control: TRexBiobankScreeningControl = ...) -> None:
        """
        Multiple phenotypes (2-D Y) with X and Y that are not writable. The selector only reads Y. Construct on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. X must be a Fortran-contiguous float64 array and is accessed zero-copy. The selector standardizes the design in place and restores it under ScalingMode.L2 and ScalingMode.ZSCORE, which needs a writable array. Under ScalingMode.NONE it writes nothing and accepts an array that is not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def can_select(self) -> bool:
        """
        Whether select() can still run. A selector runs once: True before a run, False after select(), also one that ended with an error.
        """
    def get_statistics(self, results: collections.abc.Sequence[TRexBiobankScreeningResult]) -> TRexBiobankScreeningStatistics:
        """
        Summary statistics of results of select() (a list of TRexBiobankScreeningResult), as get_statistics() of the C++ library computes them.
        """
    def screen_phenotype(self) -> TRexBiobankScreeningResult:
        """
        Run screening for the single loaded phenotype.
        """
    def screen_phenotypes(self) -> list[TRexBiobankScreeningResult]:
        """
        Run screening for all loaded phenotypes.
        """
class TRexBiobankScreeningStatistics:
    """
    Summary statistics of results of the biobank screening, from get_statistics(). It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[int, int, int, int, float, float]:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def avg_estimated_FDR(self) -> float:
        """
        Average of estimated_FDR over the phenotypes: the estimates of the screening results and the target level of the fallback results.
        """
    @property
    def avg_num_selected(self) -> float:
        """
        Average number of selected variables over the phenotypes.
        """
    @property
    def num_bootstrap_used(self) -> int:
        """
        Phenotypes whose result came from the bootstrap screening.
        """
    @property
    def num_ordinary_used(self) -> int:
        """
        Phenotypes whose result came from the ordinary screening.
        """
    @property
    def num_phenotypes(self) -> int:
        """
        Number of phenotypes.
        """
    @property
    def num_trex_used(self) -> int:
        """
        Phenotypes whose result came from the fallback T-Rex selector.
        """
class TRexControl:
    """
    Control of the T-Rex selector: the target FDR level tFDR, the settings of the algorithm, the seed and the output verbose. Every selector takes its data and one control, which derives from this one. Construct it with keywords, TRexControl(tFDR=0.2, K=50, seed=42), or set the fields.
    """
    def __copy__(self) -> TRexControl:
        """
        An independent copy of the control.
        """
    def __deepcopy__(self, memo: dict) -> TRexControl:
        """
        An independent copy of the control.
        """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, **kwargs) -> None:
        """
        Keyword constructor: every keyword names a field, and a field that the call leaves out keeps its default. The fields stay writable afterwards.

        Fields: K, dummy_distribution, lloop_strategy, max_dummy_multiplier, max_inner_threads, max_outer_threads, opt_thresh, parallel_rnd_experiments, precentered, scaling_mode, seed, solver_params, solver_type, tFDR, tloop_max_stagnant_steps, tloop_stagnation_stop, use_max_T_stop, use_memory_mapping, verbose.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def K(self) -> int:
        """
        Number of random experiments (default 20, at least 2).
        """
    @K.setter
    def K(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def dummy_distribution(self) -> DummyDistribution:
        """
        Distribution used to generate dummy variables (default: DummyDistribution.normal(), the standard normal).
        """
    @dummy_distribution.setter
    def dummy_distribution(self, arg0: DummyDistribution) -> None:
        ...
    @property
    def lloop_strategy(self) -> LLoopStrategy:
        """
        L-loop strategy (default STANDARD). STANDARD draws fresh dummies at every L step, as the 1.x versions do. HCONCAT keeps the dummies of the earlier steps and appends p columns per step, which is faster. The two gave nearly the same FDR in simulations and can select differently. See LLoopStrategy for the others.
        """
    @lloop_strategy.setter
    def lloop_strategy(self, arg0: LLoopStrategy) -> None:
        ...
    @property
    def max_dummy_multiplier(self) -> int:
        """
        Cap of the dummy multiplier L: the L-loop adds dummies up to this multiple of p (default 10).
        """
    @max_dummy_multiplier.setter
    def max_dummy_multiplier(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_inner_threads(self) -> int:
        """
        Thread budget of the solvers' own passes over the design (default 1, serial; a whole number of at least 1). Live when the experiments run in sequence; inside a parallel run the solvers stay serial. A pass splits only above about a million entries.
        """
    @max_inner_threads.setter
    def max_inner_threads(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_outer_threads(self) -> int:
        """
        Threads of the parallel K-loop (default 1; a whole number of at least 1), capped at K. Ignored while parallel_rnd_experiments is False.
        """
    @max_outer_threads.setter
    def max_outer_threads(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def opt_thresh(self) -> float:
        """
        Reference voting level of the L-loop (default 0.75, in [0, 1]). The L-loop raises L until the FDP estimate at the largest voting level that does not exceed opt_thresh is at or below tFDR.
        """
    @opt_thresh.setter
    def opt_thresh(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def parallel_rnd_experiments(self) -> bool:
        """
        Run the K random experiments in parallel (default False: in sequence). Inside a parallel run every solver runs serially; the lean L-loop strategies (SEEDED, PERMUTATION, PERMUTATION_SEEDED) always run their experiments in sequence.
        """
    @parallel_rnd_experiments.setter
    def parallel_rnd_experiments(self, arg0: bool) -> None:
        ...
    @property
    def precentered(self) -> bool:
        """
        Under ScalingMode.NONE: the caller centered X and y (default False). The solvers then count the intercept, so the active set is capped at n - 1 as under L2 and ZSCORE, and a design pre-normalized with normalize_design() selects exactly what the raw design selects under L2. The selector warns once if a column of X or y is not centered. False takes X and y as supplied, for example a dictionary whose columns must not be centered. Under L2 and ZSCORE the selector centers itself and the field has no effect, and TRexSPCASelector centers X in every run.
        """
    @precentered.setter
    def precentered(self, arg0: bool) -> None:
        ...
    @property
    def scaling_mode(self) -> ScalingMode:
        """
        Working-design convention: L2 (default) or ZSCORE center X and y and scale X; NONE leaves X and y as supplied (user-managed; dummies keep the unit-L2 standard). Non-finite entries and dead columns are rejected in every mode (ValueError). L2 and ZSCORE standardize X in place and restore it, so X must be writable. NONE writes nothing into X, so an array that is not writable serves (the view of a READ_ONLY MemoryMappedMatrix).
        """
    @scaling_mode.setter
    def scaling_mode(self, arg0: ScalingMode) -> None:
        ...
    @property
    def seed(self) -> int:
        """
        Random seed (default -1). A seed of 0 or more makes the run deterministic and reproducible: the same seed draws the same dummies. A negative seed draws them from the hardware entropy source, and the run is not reproducible bit by bit. A Monte Carlo study gives every trial a seed of its own, or uses -1.
        """
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def solver_params(self) -> TSolverParams:
        """
        Hyperparameters for the selected solver.
        """
    @solver_params.setter
    def solver_params(self, arg0: TSolverParams) -> None:
        ...
    @property
    def solver_type(self) -> TSolverType:
        """
        Solver of the random experiments (default TLARS). The plain selector takes every solver of TSolverType but three: TIENET and TIENET_AUG run in TRexGVSSelector with GVSType.IEN alone, and TIKNET runs in TRexTikhonovSelector alone. The other selectors refuse the three at construction.
        """
    @solver_type.setter
    def solver_type(self, arg0: TSolverType) -> None:
        ...
    @property
    def tFDR(self) -> float:
        """
        Target FDR level in [0, 1] (default 0.1). T-Rex+Screening estimates the FDR and does not use it.
        """
    @tFDR.setter
    def tFDR(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def tloop_max_stagnant_steps(self) -> int:
        """
        Number of T steps in a row without a growing selection that ends the T-loop under the stagnation stop (default 5, at least 1). The selection is counted at the highest voting level whose FDP estimate does not exceed tFDR.
        """
    @tloop_max_stagnant_steps.setter
    def tloop_max_stagnant_steps(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def tloop_stagnation_stop(self) -> bool | None:
        """
        T-loop early stopping when the selection stagnates. None (default) resolves by solver family: off for the path solvers (TLARS, TLASSO, TENET, TENET_AUG, TIENET, TIENET_AUG and TIKNET), which terminate on their own, as in the 1.x versions and the T-Rex paper, and on for the greedy solvers (TSTEPWISE, TSTAGEWISE, TOMP, TGP, TACGP, TMP, TNCGMP, TOOLS, TAFS), which otherwise run into a noise trap. Set True or False to override.
        """
    @tloop_stagnation_stop.setter
    def tloop_stagnation_stop(self, arg0: bool | None) -> None:
        ...
    @property
    def use_max_T_stop(self) -> bool:
        """
        If true (default), the T-loop ends at ceil(n / 2) at the latest. If false, it can run up to the number of dummies.
        """
    @use_max_T_stop.setter
    def use_max_T_stop(self, arg0: bool) -> None:
        ...
    @property
    def use_memory_mapping(self) -> bool:
        """
        Keep the dummy matrices in memory-mapped files instead of in memory (default False).
        """
    @use_memory_mapping.setter
    def use_memory_mapping(self, arg0: bool) -> None:
        ...
    @property
    def verbose(self) -> bool:
        """
        Whether to print progress (default True, False for the biobank screening and T-Rex+SPCA). The lines go to sys.stdout, so a notebook shows them and print() keeps its order with them.
        """
    @verbose.setter
    def verbose(self, arg0: bool) -> None:
        ...
class TRexDAControl(TRexControl):
    """
    Control parameters for TRexDASelector: the settings of TRexControl and the dependency-aware settings on one level. T-Rex+DA puts no restriction on a base setting.
    """
    def __copy__(self) -> TRexDAControl:
        """
        An independent copy of the control.
        """
    def __deepcopy__(self, memo: dict) -> TRexDAControl:
        """
        An independent copy of the control.
        """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, **kwargs) -> None:
        """
        Keyword constructor: every keyword names a field, and a field that the call leaves out keeps its default. The fields stay writable afterwards.

        Fields: K, bt_selection_mode, corr_coef, da_method, dummy_distribution, hc_grid_length, hc_linkage, lloop_strategy, max_dummy_multiplier, max_inner_threads, max_outer_threads, opt_thresh, parallel_rnd_experiments, precentered, prior_groups, rho_thresh_da, scaling_mode, seed, solver_params, solver_type, tFDR, tloop_max_stagnant_steps, tloop_stagnation_stop, use_max_T_stop, use_memory_mapping, verbose.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def bt_selection_mode(self) -> BTSelectionMode:
        """
        Deprecated. Which cells of the calibration grid may win the selection of the methods BT, NN and PRIOR_GROUPS: FeasibleOnly (default) or RFaithful, which is deprecated and raises a FutureWarning in TRexDASelector. Ignored by AR1 and EQUI.
        """
    @bt_selection_mode.setter
    def bt_selection_mode(self, arg0: BTSelectionMode) -> None:
        ...
    @property
    def corr_coef(self) -> float:
        """
        Correlation coefficient of the AR1 and EQUI methods; -2 (default) estimates it from the data. The estimate is the magnitude of the mean lag-1 Yule-Walker autocorrelation of the rows for AR1 and the mean pairwise correlation of the variables for EQUI. Both methods use the magnitude of a supplied coefficient. Any other value outside [-1, 1] gives a warning and is replaced by the estimate.
        """
    @corr_coef.setter
    def corr_coef(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def da_method(self) -> DAMethod:
        """
        Dependency-aware method (default: BT). Ignored
        when prior_groups is set.
        """
    @da_method.setter
    def da_method(self, arg0: DAMethod) -> None:
        ...
    @property
    def hc_grid_length(self) -> int:
        """
        Number of correlation thresholds on the calibration grid of BT, NN and prior groups, between 1 and p. 0 (default) takes min(20, p). The full grid of BT and of prior groups has p thresholds, so the selector refuses a longer one for these three methods.
        """
    @hc_grid_length.setter
    def hc_grid_length(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def hc_linkage(self) -> ...:
        """
        Linkage of the hierarchical clustering: SINGLE (default), COMPLETE, AVERAGE or WPGMA. Used by BT
        and by prior groups. Ward is rejected, because the correlation distance 1 - |cor| is not Euclidean. The centroid and median linkages are rejected as well, because they are not reducible.
        """
    @hc_linkage.setter
    def hc_linkage(self, arg0: ...) -> None:
        ...
    @property
    def prior_groups(self) -> list[list[int]]:
        """
        Prior grouping constraints (label vectors of length p); sub-clustering runs within their finest common refinement. The labels are non-negative, and gaps are allowed. prior_groups of TRexGVSControl and TRexTikhonovControl has another form, one vector of group numbers 0 to M - 1 without gaps.
        """
    @prior_groups.setter
    def prior_groups(self, arg0: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]]) -> None:
        ...
    @property
    def rho_thresh_da(self) -> float:
        """
        Correlation threshold of the AR1 and EQUI methods (default 0.02). AR1: the window around a variable reaches ceil(log(rho_thresh_da) / log(abs(corr_coef))) columns to each side, up to the first lag whose correlation abs(corr_coef)**lag has fallen to the threshold, range [0, 1). EQUI: the correction is skipped when abs(corr_coef) does not exceed the threshold, range [0, 1].
        """
    @rho_thresh_da.setter
    def rho_thresh_da(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class TRexDAResult(TRexResult):
    """
    Result of T-Rex+DA: the TRexResult with the record of the dependency estimation. It can be pickled, and the pickle loads in the version of the package that wrote it.

    mean_FDP_hat and sd_FDP_hat belong to the deflated FDP estimate of the selected cell. In the jackknife each leave-one-out history gets its own deflation factors, and the deflated occurrences of the full run hold the selection. With EQUI every variable is compared with all others, so a selection is rare, and where one exists sd_FDP_hat of a single run is 0 in most runs and says little.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"], list[int], float, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], int, int, int, int, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], float, float, float, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], DAMethod, float, list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]], list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]], list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]]:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def FDP_hat_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        FDP estimates of the methods BT, NN and PRIOR_GROUPS: one matrix per correlation threshold (rho_grid), with one row per stopping time (T_stop) and one column per voting level (voting_grid). Empty for AR1 and EQUI.
        """
    @property
    def Phi_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Dependency-aware relative occurrences of the methods BT, NN and PRIOR_GROUPS: one matrix per correlation threshold (rho_grid), with one row per stopping time (T_stop) and one column per variable. Empty for AR1 and EQUI.
        """
    @property
    def R_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Numbers of selected variables of the methods BT, NN and PRIOR_GROUPS: one matrix per correlation threshold (rho_grid), with one row per stopping time that can be selected (T_stop - 1) and one column per voting level (voting_grid). Empty for AR1 and EQUI.
        """
    @property
    def corr_coef_used(self) -> float:
        """
        Correlation coefficient of the methods AR1 and EQUI: the supplied value, or the estimate from the data when -2 requested it. 0 for the other methods, which use no coefficient, and before a run.
        """
    @property
    def da_method_used(self) -> DAMethod:
        """
        Dependency-aware method of the run. PRIOR_GROUPS when prior groups were supplied.
        """
    @property
    def rho_grid(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Grid of correlation thresholds of BT, NN and PRIOR_GROUPS: hc_grid_length ascending values. BT and PRIOR_GROUPS take them from the merge heights of the dendrogram (1 - height) and end at 1, NN spaces them equally on [0, 1]. Empty for AR1 and EQUI.
        """
    @property
    def rho_thresh(self) -> float:
        """
        Correlation threshold of the selected cell of the calibration grid (BT, NN and PRIOR_GROUPS). -2 for AR1 and EQUI and when no cell meets the target.
        """
class TRexDASelector(TRexSelector):
    """
    Dependency-aware T-Rex selector (T-Rex+DA): variable selection for dependent variables that
    aims to control the FDR, with a correlation-structure model (AR1, EQUI, BT, NN or PRIOR_GROUPS) that
    accounts for the dependencies among the variables.

    Notes
    -----
    The penalty of the last step. The dependency-aware relative occurrences of variable j at
    step t of the T-loop are

        Phi^DA_t(j) = Psi_T(j) * Phi_t(j),   t = 1, ..., T,
        Psi_T(j)    = 1 / (2 - min_j' |Phi_T(j) - Phi_T(j')|),

    where T is the last step of the evaluated path and j' runs over the variables that j is
    compared with (its group, its window or all other variables). A variable without a group
    gets Psi_T(j) = 1/2.

    This is a deliberate deviation from the papers below. Read literally, they recompute the
    penalty at every step, Psi_t(j) from Phi_t. The selector takes the penalty of the last
    step for all steps, with all five methods. The reason is the FDP estimator. It sums over
    the increments Phi^DA_t(j) - Phi^DA_(t-1)(j) and counts expected false discoveries only
    while no increment is negative. One penalty per variable keeps the increments
    non-negative. A penalty per step does not, because the penalty of a variable changes from
    step to step, and the FDP estimate then becomes too small.

    A Monte Carlo comparison of the two constructions (1,000 runs per setting on block, AR(1)
    and independent designs) supports the choice. With the method NN the per-step penalty
    exceeded a target FDR of 0.1, with 0.15 on an independent design and 0.13 on a block
    design, where the last-step penalty gave 0.00 and 0.03. No setting had the last-step
    penalty above the target and the per-step penalty below it. The per-step penalty selected
    more variables only where its estimate was invalid, and on AR(1) designs the last-step
    penalty had the higher true positive rate.

    The methods AR1 and EQUI used the per-step penalty up to trexselector 1.0.0, so their
    selections can differ slightly from earlier versions. BT, NN and PRIOR_GROUPS have always
    used the penalty of the last step.

    The reference threshold. The methods BT, NN and PRIOR_GROUPS evaluate every step on the
    whole grid of correlation thresholds (rho_grid). The L-loop and the T-loop read the FDP
    estimate at one of them, the reference threshold, which sits at three quarters of the
    grid: element 0.75 times its length counted from 1, a half rounded up (element 15 of the
    default 20). The 1.x versions of the R package round a half to the even number and take
    one element lower for the grid lengths 6, 14, 22, 30 and so on. The selection then
    searches all cells of stopping time, voting level and threshold, and rho_thresh is the
    threshold of the cell it takes. The matrices of FDP estimates and relative occurrences of
    the selector and its Phi' therefore hold the values at the reference threshold, while its
    matrix of selection counts, the voting threshold and the selection belong to rho_thresh.
    The values at every threshold are in FDP_hat_array_bt, Phi_array_bt and R_array_bt of the
    result, whose FDP_hat_mat and Phi_mat are empty for these methods.

    FDR limitation of BT, NN and PRIOR_GROUPS. At a very high correlation within the groups
    (about 0.9 and above) and with no independent ("white") predictors, the selector can
    exceed the target FDR, because the true signal and its collinear shadows become
    statistically exchangeable. This is inherent to the method, and it also appears in the
    1.x versions of the R package. A greedy solver (TOMP) lowers the excess slightly in such
    designs and does not remove it.

    Greedy solvers and the exchangeable-tie band. A greedy solver (TOMP, TOOLS, TGP, TACGP,
    TMP, TNCGMP, TAFS) picks the top candidate of a correlated cluster deterministically,
    which removes the spread of occurrences within the cluster that the penalty relies on.
    The selector therefore runs a greedy solver with the exchangeable-tie band at 0.25 when
    solver_params.exch_tie_alpha of the control is left at its default of -1. A value of
    0 switches the band off, and a positive value sets its width. The path solvers and the
    stepwise and stagewise solvers ignore the band. Evidence: a Monte Carlo study on AR(1)
    designs (1,000 runs per setting, target FDR 0.2, method AR1, November 2026). At a
    correlation of 0.9 each of the seven greedy solvers had an FDR of 0.21 to 0.27 without
    the band and of 0.13 to 0.17 with it, at a true positive rate lower by 0.07 to 0.13. At
    correlations up to 0.8 the target held without the band as well. The study shows the
    control up to a correlation of 0.9. At 0.95 the target no longer held (500 runs per
    setting), with an FDR of up to 0.23 for the path solver TLARS and of up to 0.30 for TOMP
    with the band.

    References
    ----------
    J. Machkour, M. Muma, and D. P. Palomar, "High-dimensional false discovery rate control
      for dependent variables," Signal Process., vol. 234, Art. no. 109990, 2025,
      doi: 10.1016/j.sigpro.2025.109990.
    J. Machkour, D. P. Palomar, and M. Muma, "FDR-controlled portfolio optimization for
      sparse financial index tracking," in Proc. IEEE Int. Conf. Acoust., Speech, Signal
      Process. (ICASSP), 2025, pp. 1–5, doi: 10.1109/ICASSP49660.2025.10890629.
    J. Machkour, M. Muma, and D. P. Palomar, "FDR-controlled sparse index tracking with
      autoregressive stock dependency models," in Proc. Eur. Signal Process. Conf.
      (EUSIPCO), 2024, pp. 2662–2666, doi: 10.23919/EUSIPCO63174.2024.10715329.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], da_control: TRexDAControl = ...) -> None:
        """
        Construct the DA selector. X and y are accessed zero-copy via Eigen::Map. A negative seed of
        the control (default: -1) gives a run that is not reproducible.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], da_control: TRexDAControl = ...) -> None:
        """
        Construct on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. X must be a Fortran-contiguous float64 array and is accessed zero-copy. The selector standardizes the design in place and restores it under ScalingMode.L2 and ScalingMode.ZSCORE, which needs a writable array. Under ScalingMode.NONE it writes nothing and accepts an array that is not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def get_FDP_hat_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        FDP estimates of BT, NN and PRIOR_GROUPS, one matrix per correlation threshold.
        """
    def get_Phi_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Dependency-aware relative occurrences of BT, NN and PRIOR_GROUPS, one matrix per threshold.
        """
    def get_R_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Numbers of selected variables of BT, NN and PRIOR_GROUPS, one matrix per threshold.
        """
    def get_corr_coef_used(self) -> float:
        """
        Correlation coefficient of AR1 and EQUI in the last run: the supplied value or the estimate.
        """
    def get_da_method_used(self) -> DAMethod:
        """
        Dependency-aware method of the last run, PRIOR_GROUPS when prior groups were supplied.
        """
    def get_result(self) -> TRexDAResult:
        """
        Return the TRexDAResult of the last select(), the TRexResult with the record of the dependency estimation.
        """
    def get_rho_grid(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Grid of correlation thresholds of BT, NN and PRIOR_GROUPS, empty for AR1 and EQUI.
        """
    def get_rho_thresh(self) -> float:
        """
        Correlation threshold of the selected cell of the calibration grid, -2 for AR1 and EQUI.
        """
class TRexGVSControl(TRexControl):
    """
    Control parameters for TRexGVSSelector: the settings of TRexControl and the group settings on one level. A fresh control names the solver TENET, where TRexControl names TLARS. Two base settings follow a rule of the selector: solver_type names TENET or TENET_AUG with gvs_type EN and TIENET or TIENET_AUG with IEN, where the default TENET stands for TIENET, and the L-loop strategies PERMUTATION and PERMUTATION_SEEDED are refused.
    """
    def __copy__(self) -> TRexGVSControl:
        """
        An independent copy of the control.
        """
    def __deepcopy__(self, memo: dict) -> TRexGVSControl:
        """
        An independent copy of the control.
        """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, **kwargs) -> None:
        """
        Keyword constructor: every keyword names a field, and a field that the call leaves out keeps its default. The fields stay writable afterwards.

        Fields: K, corr_max, cv_dfmax_ratio, cv_n_folds, cv_n_lambda, cv_n_lambda1, cv_n_lambda2, cv_seed, dummy_distribution, group_labels, gvs_type, hc_linkage, lambda2, lambda2_method, lloop_strategy, max_dummy_multiplier, max_inner_threads, max_outer_threads, opt_thresh, parallel_rnd_experiments, precentered, prior_groups, scaling_mode, seed, solver_params, solver_type, tFDR, tenet_aug_use_lars, tloop_max_stagnant_steps, tloop_stagnation_stop, use_max_T_stop, use_memory_mapping, verbose.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def corr_max(self) -> float:
        """
        Correlation threshold of the automatic clustering (default 0.5, in [0, 1]). The dendrogram is cut at the height 1 - corr_max. With Single linkage (default) no two variables of different clusters correlate above corr_max. With Complete linkage every two variables of one cluster correlate at least at corr_max, and variables of different clusters can exceed it.
        """
    @corr_max.setter
    def corr_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_dfmax_ratio(self) -> float:
        """
        IEN-geometry CD tuners (CV_*_IEN_CCD): support cap as a fraction of the smallest fold's training size (default 0.8; <= 0 disables the cap; larger values allow larger supports at a higher tuner cost; must be finite).
        """
    @cv_dfmax_ratio.setter
    def cv_dfmax_ratio(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_folds(self) -> int:
        """
        Number of folds for cross-validated lambda2 selection, 2 to n (default 10). When a rule will choose lambda2, the selector checks the folds and the grid sizes of the rule at construction.
        """
    @cv_n_folds.setter
    def cv_n_folds(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda(self) -> int:
        """
        Number of points on the lambda2 grid of the rules CV_*_SVD, CV_*_CCD and CV_*_TIK_SVD (default 100, as in cv.glmnet, and 1000 in TRexSPCAControl). The rules CV_*_IEN_CCD use cv_n_lambda2.
        """
    @cv_n_lambda.setter
    def cv_n_lambda(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda1(self) -> int:
        """
        IEN-geometry CD tuners (CV_*_IEN_CCD): points on the profiled lambda_1 path per lambda2 value (default 40).
        """
    @cv_n_lambda1.setter
    def cv_n_lambda1(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda2(self) -> int:
        """
        IEN-geometry CD tuners: points on the lambda2 grid (default 100).
        """
    @cv_n_lambda2.setter
    def cv_n_lambda2(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_seed(self) -> int:
        """
        Seed for the CV fold-permutation RNG (-1, the default, derives it from the T-Rex seed, and a value >= 0 replaces it for the folds only).
        """
    @cv_seed.setter
    def cv_seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def group_labels(self) -> list[str]:
        """
        Optional human-readable cluster names (size must equal number of clusters).
        """
    @group_labels.setter
    def group_labels(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def gvs_type(self) -> GVSType:
        """
        Penalty of the grouped selection: EN (elastic net, default) or IEN (informed elastic net).
        """
    @gvs_type.setter
    def gvs_type(self, arg0: GVSType) -> None:
        ...
    @property
    def hc_linkage(self) -> ...:
        """
        Linkage of the hierarchical clustering: SINGLE (default), COMPLETE, AVERAGE or WPGMA. Used when no
        groups are supplied. Ward is rejected, because the correlation distance 1 - |cor| is not Euclidean. The centroid and median linkages are rejected as well, because they are not reducible.
        """
    @hc_linkage.setter
    def hc_linkage(self, arg0: ...) -> None:
        ...
    @property
    def lambda2(self) -> float:
        """
        Ridge L2 penalty (default -1; < 0 = auto-select, 0 = pure TLASSO with a warning, > 0 = fixed). The value must be finite. A supplied value refers to the scale of the standardized columns. Under ScalingMode.ZSCORE the columns have the squared norm n - 1, so the same shrinkage needs the value times n - 1.
        """
    @lambda2.setter
    def lambda2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lambda2_method(self) -> GVSLambda2Method:
        """
        Rule for auto-selecting lambda2 when lambda2 < 0 (default CV_1SE_CCD). On the IEN track the constructor turns this default into CV_1SE_IEN_CCD, and the IEN-geometry rules (CV_*_IEN_CCD, CV_*_TIK_SVD) are refused on the EN track.
        """
    @lambda2_method.setter
    def lambda2_method(self, arg0: GVSLambda2Method) -> None:
        ...
    @property
    def prior_groups(self) -> list[int]:
        """
        Manually specified group assignments: one entry per variable, numbered 0 to M - 1 without gaps. Empty (default) clusters the variables. prior_groups of TRexDAControl has another form, a list of label vectors.
        """
    @prior_groups.setter
    def prior_groups(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def tenet_aug_use_lars(self) -> bool:
        """
        For the augmented solvers, solver_type TENET_AUG or TIENET_AUG: use a pure-LARS inner solver that never drops variables, as trex(type = "lar") of the 1.x versions of the R package does (default False). Ignored for TENET and TIENET.
        """
    @tenet_aug_use_lars.setter
    def tenet_aug_use_lars(self, arg0: bool) -> None:
        ...
class TRexGVSResult(TRexResult):
    """
    TRexResult extended with GVS-specific fields. It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"], list[int], float, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], int, int, int, int, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], float, float, float, GVSType, int, str, typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"], list[str], Lambda2CVDiagnostics]:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def assigned_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Group assignment vector (0-based group index per predictor).
        """
    @property
    def group_labels(self) -> list[str]:
        """
        Names of the groups (length num_groups), or an empty list when none were supplied.
        """
    @property
    def gvs_type(self) -> GVSType:
        """
        Penalty of the grouped selection that was applied, EN or IEN.
        """
    @property
    def hc_linkage_used(self) -> str:
        """
        Origin of the groups: "prior" when they were supplied, else the linkage of the clustering, "single", "complete", "average" or "wpgma".
        """
    @property
    def lambda2_cv_diagnostics(self) -> Lambda2CVDiagnostics:
        """
        Health record of the lambda2 tuner (Lambda2CVDiagnostics).
        """
    @property
    def lambda2_used(self) -> float:
        """
        lambda2 of the last select(): the supplied value, or the pick of the cross-validation rule lambda2_method. -1 before a run.
        """
    @property
    def num_groups(self) -> int:
        """
        Number of groups M, supplied or found by the clustering.
        """
class TRexGVSSelector(TRexSelector):
    """
    T-Rex selector for grouped variable selection (T-Rex+GVS): variable selection for groups of
    highly correlated variables that aims to control the FDR.

    Notes
    -----
    The solver. solver_type of the control names it on both tracks: TENET (default) or TENET_AUG
    on the EN track, TIENET or TIENET_AUG on the IEN track, where the default TENET stands for
    TIENET. Every other solver is refused at construction, also TLARS, the default of TRexControl.

    L-loop strategies. The selector supports STANDARD, HCONCAT, SKIPL and SEEDED, and SEEDED
    equals STANDARD here. PERMUTATION and PERMUTATION_SEEDED are refused, because a row
    permutation destroys the covariance of the dummies within a cluster.

    References
    ----------
    J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for grouped
      variable selection in high-dimensional linear models using the T-Knock filter," in
      Proc. 30th Eur. Signal Process. Conf. (EUSIPCO), 2022, pp. 892–896,
      doi: 10.23919/EUSIPCO55093.2022.9909883.
    J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped
      variable selection and FDR control in genomics research," in Proc. IEEE 9th Int.
      Workshop Comput. Adv. Multi-Sensor Adapt. Process. (CAMSAP), 2023, pp. 466–470,
      doi: 10.1109/CAMSAP58249.2023.10403489.
    H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R.
      Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,
      doi: 10.1111/j.1467-9868.2005.00503.x.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], gvs_control: TRexGVSControl = ...) -> None:
        """
        Construct the GVS selector. X and y are accessed zero-copy via Eigen::Map. A solver that does not
        fit the track raises ValueError. A negative seed of the control (default: -1) gives a run that
        is not reproducible.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], gvs_control: TRexGVSControl = ...) -> None:
        """
        Construct on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. X must be a Fortran-contiguous float64 array and is accessed zero-copy. The selector standardizes the design in place and restores it under ScalingMode.L2 and ScalingMode.ZSCORE, which needs a writable array. Under ScalingMode.NONE it writes nothing and accepts an array that is not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def get_assigned_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        0-based group of each variable in the last run (length p).
        """
    def get_group_labels(self) -> list[str]:
        """
        Labels of the groups, empty when none were supplied.
        """
    def get_gvs_type(self) -> GVSType:
        """
        Penalty of the grouped selection that the last run applied.
        """
    def get_hc_linkage_used(self) -> str:
        """
        Origin of the groups of the last run: 'prior' or the linkage of the clustering.
        """
    def get_lambda2_cv_diagnostics(self) -> Lambda2CVDiagnostics:
        """
        Return the lambda2 tuner health record of the last select().
        """
    def get_lambda2_used(self) -> float:
        """
        lambda2 of the last run: the supplied value or the pick of the rule lambda2_method.
        """
    def get_num_groups(self) -> int:
        """
        Number of groups M of the last run, supplied or found by the clustering.
        """
    def get_result(self) -> TRexGVSResult:
        """
        Return the TRexGVSResult of the last select().
        """
class TRexResult:
    """
    Return value of TRexSelector.select(): selected variables and diagnostic matrices. It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"], list[int], float, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], int, int, int, int, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], float, float]:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def FDP_hat_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Estimated FDP per stopping time (rows) and voting level (columns), T_stop x len(voting_grid).
        """
    @property
    def Phi_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Relative occurrences of the variables over the K random experiments per stopping time (rows), T_stop x p.
        """
    @property
    def Phi_prime(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Calibrated relative occurrences that enter the FDP estimate (length p), at most 1 and possibly negative.
        """
    @property
    def R_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Number of selected variables per stopping time (rows) and voting level (columns), (T_stop - 1) x len(voting_grid). The stopping time T_stop is not part of it. One row for T_stop = 1.
        """
    @property
    def T_star(self) -> int:
        """
        Stopping time T* of the selection: the selected variables are those whose relative occurrence at T_star dummies exceeds v_thresh. It is the stopping time of the cell (v*, T*) that the calibration picks, between 1 and max(T_stop - 1, 1), mostly T_stop - 1 and sometimes an earlier one (see select()). 0 when no cell satisfies the FDP constraint: the selection is then empty and v_thresh is 1.
        """
    @property
    def T_stop(self) -> int:
        """
        Stopping time T_stop: the number of included dummies at which the T-loop stopped, so the random experiments ran until T_stop dummies were included. For T_stop > 1 it is not the stopping time of the selection, which is T_star.
        """
    @property
    def dummy_multiplier_L(self) -> int:
        """
        Dummy multiplier L determined by the L-loop.
        """
    @property
    def mean_FDP_hat(self) -> float:
        """
        Mean of the FDP estimate of the selection over the K random experiments: the mean of the K jackknife pseudo-values at the cell (v_thresh, T_star), cut to [0, 1]. Each pseudo-value leaves one experiment out and keeps the selection of the run. 0 for an empty selection. It is no part of the selection rule and can lie above tFDR. NaN before select() and in a selector that does not compute it (T-Rex+Screening).
        """
    @property
    def num_dummies(self) -> int:
        """
        Total number of dummy variables used (L * p).
        """
    @property
    def sd_FDP_hat(self) -> float:
        """
        Standard error of the FDP estimate of the selection with respect to the K random experiments: the standard deviation of the pseudo-values over sqrt(K). It describes the influence of the dummies on the estimate and carries no confidence level. It rests on K - 1 degrees of freedom. Under the permutation strategies of the L-loop the experiments share one base matrix, and it covers the permutations only. It is 0 when no left-out experiment moves the estimate, also for a selection that is not empty. 0 for an empty selection, and NaN where mean_FDP_hat is NaN.
        """
    @property
    def selected_indices(self) -> list[int]:
        """
        Indices of the selected variables (0-based, rising): the positions of the ones of selected_var.
        """
    @property
    def selected_var(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Selection indicator vector (length p; 1 = selected, 0 = not selected).
        """
    @property
    def v_thresh(self) -> float:
        """
        Voting threshold applied to the relative occurrences to obtain the selection.
        """
    @property
    def voting_grid(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Voting levels 0.5, 0.5 + 1/K, ... up to the last level below 1 (1 - 1/K for an even K).
        """
class TRexSPCAControl(TRexGVSControl):
    """
    Control parameters of the T-Rex sparse PCA selector: the settings of TRexControl, those of TRexGVSControl for the T-Rex+GVS run of each component, and the loading assembly, on one level.

    A fresh control names solver_type TENET_AUG, the elastic net as a LASSO on row-augmented data, which is the form of the paper. TENET is the elastic net on the Gram matrix. The two solve the same elastic net problem and select the same variables, and any other solver raises ValueError.

    Three inherited settings follow a rule of the selector. gvs_type must be GVSType.EN (the default), and IEN raises ValueError, because the method is defined on the elastic net. lambda2_method is CV_1SE_CCD (default), CV_MIN_CCD, CV_1SE_SVD or CV_MIN_SVD, and the rules of the informed elastic net (CV_*_IEN_CCD and CV_*_TIK_SVD) raise ValueError. The L-loop strategies PERMUTATION and PERMUTATION_SEEDED are refused.

    lambda2: a negative value (default: -1) lets the rule lambda2_method choose it, 0 is the T-LASSO without the ridge part (the selector warns once), and a positive value is used as it is. A supplied value refers to the scale of the standardized columns. Under ScalingMode.ZSCORE the columns have the squared norm n - 1, so the same shrinkage needs the value times n - 1.

    cv_n_lambda is 1000 here and 100 in TRexGVSControl: a component regresses its PCA score, a response without noise, so the CV error falls toward the floor of the grid, and the finer grid keeps the 1SE pick off its last point.
    """
    def __copy__(self) -> TRexSPCAControl:
        """
        An independent copy of the control.
        """
    def __deepcopy__(self, memo: dict) -> TRexSPCAControl:
        """
        An independent copy of the control.
        """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, **kwargs) -> None:
        """
        Keyword constructor: every keyword names a field, and a field that the call leaves out keeps its default. The fields stay writable afterwards.

        Fields: K, M, corr_max, cv_dfmax_ratio, cv_n_folds, cv_n_lambda, cv_n_lambda1, cv_n_lambda2, cv_seed, dummy_distribution, group_labels, gvs_type, hc_linkage, lambda2, lambda2_method, lambda2_ridge_loadings, lloop_strategy, max_dummy_multiplier, max_inner_threads, max_outer_threads, opt_thresh, parallel_rnd_experiments, precentered, prior_groups, scaling_mode, seed, solver_params, solver_type, spca_mode, tFDR, tenet_aug_use_lars, tloop_max_stagnant_steps, tloop_stagnation_stop, use_max_T_stop, use_memory_mapping, verbose.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def M(self) -> int:
        """
        Number of sparse principal components, 1 to min(n, p) (default: 2).
        """
    @M.setter
    def M(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def lambda2_ridge_loadings(self) -> float:
        """
        Ridge penalty of the loading assembly in ACTIVE_SET mode (default: 1e-6), at least 0. The selector refuses a negative value in both modes. Not used in THRESHOLDED mode.
        """
    @lambda2_ridge_loadings.setter
    def lambda2_ridge_loadings(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def spca_mode(self) -> SPCAMode:
        """
        Assembly of the sparse loading vectors (default: ACTIVE_SET).
        """
    @spca_mode.setter
    def spca_mode(self, arg0: SPCAMode) -> None:
        ...
class TRexSPCAResult:
    """
    Result of the T-Rex sparse PCA selector. A component without a selected variable has a zero column in V and Z and the explained variance 0. The fields are read-only. It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], list[list[int]], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]]:
        ...
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def V(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Sparse loadings (p x M), each column of unit L2 norm. In ACTIVE_SET mode the non-zero entries of column m are the variables of active_sets[m]. In THRESHOLDED mode they are the largest ordinary PCA loadings, as many as active_sets[m] has entries, which can be other variables.
        """
    @property
    def Z(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Scores of the sparse components (n x M): column m is the centered X times column m of V.
        """
    @property
    def active_sets(self) -> list[list[int]]:
        """
        Selected variables per component (list of M index lists, 0-based), the result of the T-Rex+GVS runs, which aim to control the FDR. In THRESHOLDED mode they can differ from the non-zero entries of V.
        """
    @property
    def adjusted_explained_variance(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Adjusted explained variance per component (length M): r_mm^2 / (n - 1), with r_mm the m-th diagonal element of R in the QR decomposition Z = QR. The adjustment accounts for sparse components that are not orthogonal.
        """
    @property
    def cumulative_explained_variance(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Cumulative adjusted explained variance as a fraction of the total variance of the centered X (length M), between 0 and 1. It is not the PEV of Definition 1 of the paper, whose denominator (signal EV plus mixed EV) needs the true support.
        """
    @property
    def mean_FDP_hat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Mean of the FDP estimate of the selection of each component over the K random experiments (length M): mean_FDP_hat of the T-Rex+GVS run of the component, the mean of its jackknife pseudo-values. 0 for a component without a selected variable. Empty before select().
        """
    @property
    def sd_FDP_hat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Standard error of the FDP estimate of each component with respect to the K random experiments (length M): sd_FDP_hat of the T-Rex+GVS run of the component. It carries no confidence level. The M components belong to M responses, so the entries are not pooled. Empty before select().
        """
class TRexSPCASelector:
    """
    T-Rex sparse PCA selector (T-Rex+SPCA): sparse principal components whose non-zero
    loadings come from selections that aim to control the FDR. Each ordinary principal component is
    the response of a T-Rex+GVS run with the elastic net.

    Notes
    -----
    Steps. (1) X is centered and its first M ordinary principal components are computed (a
    PCA of the covariance, the columns are not scaled). (2) For each component, a T-Rex+GVS
    run with the elastic net and the component as response selects its variables at the
    target FDR. (3) The sparse loading vector is assembled from the selected set (see
    SPCAMode), and the scores of the sparse component are the centered X times the loading
    vector. (4) The explained variance is adjusted for components that are not orthogonal,
    by the QR decomposition of the scores.

    A component without a selected variable has a zero column in V and Z and the explained
    variance 0.

    L-loop strategies. STANDARD, HCONCAT, SKIPL and SEEDED of the T-Rex+GVS runs are
    supported. PERMUTATION and PERMUTATION_SEEDED are refused at construction, as by the
    T-Rex+GVS selector.

    Warnings. A warning of the T-Rex+GVS run of a component starts with the name of that
    run, "TRexGVSSelector: ". The checks at construction speak under the name of this
    selector.

    References
    ----------
    J. Machkour, A. Breloy, M. Muma, D. P. Palomar, and F. Pascal, "Sparse PCA with false
      discovery rate controlled variable selection," in Proc. IEEE 49th Int. Conf. Acoust.,
      Speech, Signal Process. (ICASSP), 2024, pp. 9716–9720,
      doi: 10.1109/ICASSP48485.2024.10448237.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], spca_control: TRexSPCAControl = ...) -> None:
        """
        Construct the selector. X (n x p) is used without a copy and is centered in place during select() and restored on return. The control holds M, the number of sparse principal components, 1 to min(n, p), and tFDR, the target FDR level of each component, in [0, 1]. A negative seed of the control (default: -1) gives a run that is not reproducible, and component m (0-based) runs its T-Rex+GVS selection with seed + m. verbose prints one line per component (default: False), and the T-Rex+GVS runs stay quiet.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], spca_control: TRexSPCAControl = ...) -> None:
        """
        A design that is not writable is refused with ValueError: the selector centers the design in place and restores it on return, whatever the scaling mode.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def can_select(self) -> bool:
        """
        Whether select() can still run. A selector runs once: True before a run, False after select(), also one that ended with an error.
        """
    def get_result(self) -> TRexSPCAResult:
        """
        The TRexSPCAResult of the last select(), as a copy that Python owns: its arrays stay valid when the selector runs again or is gone, and nothing reaches back into the selector.
        """
    def select(self) -> None:
        """
        Run the T-Rex sparse PCA selection. The GIL is released while it runs.
        """
class TRexScreeningControl(TRexControl):
    """
    Control parameters for TRexScreeningSelector: the settings of TRexControl and the screening settings on one level. Three base settings follow a rule of the selector: max_dummy_multiplier is pinned to 1, because the screening runs with exactly L = p dummies, the L-loop strategies HCONCAT and SKIPL are refused, and tFDR has no effect, because the screening estimates the FDR.
    """
    def __copy__(self) -> TRexScreeningControl:
        """
        An independent copy of the control.
        """
    def __deepcopy__(self, memo: dict) -> TRexScreeningControl:
        """
        An independent copy of the control.
        """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, **kwargs) -> None:
        """
        Keyword constructor: every keyword names a field, and a field that the call leaves out keeps its default. The fields stay writable afterwards.

        Fields: K, R_boot, ci_grid_step, corr_coef, dummy_distribution, lloop_strategy, max_dummy_multiplier, max_inner_threads, max_outer_threads, n_blocks, opt_thresh, parallel_rnd_experiments, precentered, rho_thresh_da, scaling_mode, screening_method, seed, solver_params, solver_type, tFDR, tloop_max_stagnant_steps, tloop_stagnation_stop, use_bootstrap_ci, use_max_T_stop, use_memory_mapping, verbose.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def R_boot(self) -> int:
        """
        Number of bootstrap resamples, at least 2 (default 1000).
        """
    @R_boot.setter
    def R_boot(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def ci_grid_step(self) -> float:
        """
        Step of the grid over the confidence level, in (0, 1] (default 0.001).
        """
    @ci_grid_step.setter
    def ci_grid_step(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def corr_coef(self) -> float:
        """
        Correlation coefficient of the dependency-aware variants; -2 (default) estimates it from the data. The variants use the magnitude of a supplied coefficient. Any other value outside [-1, 1] gives a warning and is replaced by the estimate.
        """
    @corr_coef.setter
    def corr_coef(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_blocks(self) -> int:
        """
        Number of blocks of TREX_DA_BLOCK_EQUI, between 1 and the number of variables (default 5).
        """
    @n_blocks.setter
    def n_blocks(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def rho_thresh_da(self) -> float:
        """
        Correlation threshold of the dependency-aware variants (default 0.02). TREX_DA_AR1: the window around a variable reaches ceil(log(rho_thresh_da) / log(abs(corr_coef))) columns to each side, up to the first lag whose correlation abs(corr_coef)**lag has fallen to the threshold, range [0, 1). TREX_DA_NN: the same window, of which the variables stay whose sample correlation with the variable reaches the threshold, range [0, 1). A threshold at or above the correlation of the data leaves no neighbor, the variant then selects as TREX and the filter protects no longer, so the threshold stays below the correlation that the filter is meant to guard against. At the default the variant selected as TREX_DA_AR1 in simulations. TREX_DA_EQUI and TREX_DA_BLOCK_EQUI: the filter is skipped when abs(corr_coef) does not exceed the threshold, range [0, 1].
        """
    @rho_thresh_da.setter
    def rho_thresh_da(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def screening_method(self) -> ScreeningMethod:
        """
        Variant of the screening (default TREX). See ScreeningMethod.
        """
    @screening_method.setter
    def screening_method(self, arg0: ScreeningMethod) -> None:
        ...
    @property
    def use_bootstrap_ci(self) -> bool:
        """
        Whether the confidence-based screening (bootstrap) makes the selection (default False). The FDR estimate stays one over the number of selected variables. With a dependency-aware variant it mostly selects nothing: the filter lowers the ordinary count that the confidence level has to reach, and in simulations no level reached it in 90 % to 100 % of the runs.
        """
    @use_bootstrap_ci.setter
    def use_bootstrap_ci(self, arg0: bool) -> None:
        ...
class TRexScreeningResult(TRexResult):
    """
    TRexResult extended with screening-specific fields. It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"], list[int], float, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], int, int, int, int, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], float, float, float, bool, float, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], float]:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def avg_beta(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Coefficients of the variables, averaged over the K experiments (one per variable).
        """
    @property
    def bootstrap_used(self) -> bool:
        """
        Whether the confidence-based screening (bootstrap) made the selection.
        """
    @property
    def confidence_level(self) -> float:
        """
        Confidence level that the grid search of the bootstrap picked. 0 without the bootstrap.
        """
    @property
    def corr_coef_used(self) -> float:
        """
        Correlation coefficient of the dependency-aware variants: the supplied value, or the estimate from the data. 0 for TREX.
        """
    @property
    def dummy_betas(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Non-zero coefficients of the dummies, collected over the K experiments. They are the sample of the bootstrap.
        """
    @property
    def estimated_FDR(self) -> float:
        """
        Estimated false discovery rate, one over the number of selected variables, and 0 for an empty selection, which makes no false discovery. It rests on the expected number of false discoveries, about one, and is no bound on the FDP of a run (see the notes of TRexScreeningSelector).
        """
class TRexScreeningSelector(TRexSelector):
    """
    T-Rex screening selector (T-Rex+Screening): fast variable screening with an FDR estimate, in one
    pass of the random experiments, until one dummy is included (T = 1), with as many dummies
    as variables.

    Notes
    -----
    Attributes of the base class after a screening run. The screening has no target FDR and
    no calibration, so the attributes of TRexSelector hold fixed values: T_stop is 1,
    dummy_multiplier_L is 1,
    num_dummies is p, v_thresh is 0.5 and tFDR is 0. R_mat is a 1 x 1 matrix with the number
    of selected variables, Phi_prime equals the relative occurrences, and FDP_hat_mat is a
    1 x 1 matrix with 0, because no FDP is estimated per voting level. The FDR estimate of the
    run is estimated_FDR of the result. mean_FDP_hat and sd_FDP_hat are NaN: the estimate
    1 / R cannot move over the random experiments once the selection is held, so no
    jackknife runs.

    A response without signal. The screening stops at the first dummy, so about one null
    variable is expected to enter before it. On a response of pure noise it selected at least
    one variable in a quarter to a half of the runs in simulations, with fewer than one
    selected variable on average. A small selection is therefore no evidence of a signal. The
    estimate, one over the number of selected variables, rests on that expected number of
    false discoveries and is no bound on the FDP of a run: with two or more variables selected
    on noise it is 0.5 or less, while every one of them is false. TRexBiobankScreeningSelector
    accepts a screening result only when the estimate lies in its window and the selection is
    not empty, and runs the T-Rex selector otherwise, which selected nothing on noise in about
    99 % of the runs.

    L-loop strategies. The screening takes the strategies STANDARD (default), SEEDED,
    PERMUTATION and PERMUTATION_SEEDED. SEEDED gives the results of STANDARD and keeps one
    dummy matrix in memory at a time. PERMUTATION_SEEDED gives the results of PERMUTATION
    without storing the base dummy matrix. HCONCAT and SKIPL are refused, because they
    describe the growth of the dummy matrix over the L-loop, and the screening is one pass
    at L = p.

    References
    ----------
    J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for fast
      screening of large-scale genomics biobanks," in Proc. 22nd IEEE Statist. Signal
      Process. Workshop (SSP), 2023, pp. 666–670, doi: 10.1109/SSP53291.2023.10207957.
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], screening_control: TRexScreeningControl = ...) -> None:
        """
        Construct the screening selector. X and y are accessed zero-copy via Eigen::Map. A negative
        seed of the control (default: -1) gives a run that is not reproducible. tFDR of the control has
        no effect, because the screening estimates the FDR.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], screening_control: TRexScreeningControl = ...) -> None:
        """
        Construct on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. X must be a Fortran-contiguous float64 array and is accessed zero-copy. The selector standardizes the design in place and restores it under ScalingMode.L2 and ScalingMode.ZSCORE, which needs a writable array. Under ScalingMode.NONE it writes nothing and accepts an array that is not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def get_avg_beta(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Coefficients of the variables, averaged over the K experiments (length p).
        """
    def get_bootstrap_used(self) -> bool:
        """
        Whether the confidence-based screening (bootstrap) made the selection of the last run.
        """
    def get_confidence_level(self) -> float:
        """
        Confidence level that the grid search of the bootstrap picked, 0 without the bootstrap.
        """
    def get_corr_coef_used(self) -> float:
        """
        Correlation coefficient of the dependency-aware variants in the last run, 0 for TREX.
        """
    def get_dummy_betas(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Non-zero coefficients of the dummies, collected over the K experiments.
        """
    def get_estimated_FDR(self) -> float:
        """
        Estimated FDR of the last run, 1 / R with R selected variables, and 0 for an empty selection.
        """
    def get_result(self) -> TRexScreeningResult:
        """
        Return the TRexScreeningResult of the last select().
        """
class TRexSelector:
    """
    T-Rex Selector: variable selection via dummy comparison that aims to control the FDR.

    References
    ----------
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], trex_control: TRexControl = ...) -> None:
        """
        Construct the selector. X is used without a copy, y is copied by the selector.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], trex_control: TRexControl = ...) -> None:
        """
        Construct on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. X must be a Fortran-contiguous float64 array and is accessed zero-copy. The selector standardizes the design in place and restores it under ScalingMode.L2 and ScalingMode.ZSCORE, which needs a writable array. Under ScalingMode.NONE it writes nothing and accepts an array that is not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def can_select(self) -> bool:
        """
        Whether select() can still run. A selector runs once: True before a run, False after select(), also one that ended with an error, and after restore() gave X back. For T-Rex+Tikhonov also False after run_pilot_only().
        """
    def get_FDP_hat_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Return the estimated FDP per stopping time (rows) and voting level (columns).
        """
    def get_K(self) -> int:
        """
        Return K: the number of random experiments.
        """
    def get_Phi_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Return the relative occurrences of the variables per stopping time (rows).
        """
    def get_Phi_prime(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Return the calibrated relative occurrences that enter the FDP estimate, at most 1 and possibly negative.
        """
    def get_R_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Return the number of selected variables per stopping time (rows) and voting level (columns), see TRexResult.R_mat.
        """
    def get_T_star(self) -> int:
        """
        Return T_star, the stopping time of the selection, see TRexResult.T_star.
        """
    def get_T_stop(self) -> int:
        """
        Return T_stop, the stopping time at which the T-loop stopped. The selection is taken from an earlier one, see TRexResult.T_stop.
        """
    def get_X_means(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Return the column means of X that the selector subtracted (zeros under NONE).
        """
    def get_X_scales(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Return the scale divisors of the columns of X: the L2 norms of the centered columns under L2, the sample standard deviations under ZSCORE, ones under NONE.
        """
    def get_dummy_multiplier_L(self) -> int:
        """
        Return L: the dummy multiplier used.
        """
    def get_max_dummy_multiplier(self) -> int:
        """
        Return the cap of the dummy multiplier (max_dummy_multiplier), a multiplier and not a number of dummies.
        """
    def get_mean_FDP_hat(self) -> float:
        """
        Return mean_FDP_hat, the mean of the FDP estimate of the selection over the K random experiments, see TRexResult.mean_FDP_hat.
        """
    def get_num_dummies(self) -> int:
        """
        Number of dummies used by the last select() (the L-loop's calibration).
        """
    def get_num_selected(self) -> int:
        """
        Return the number of selected variables.
        """
    def get_result(self) -> TRexResult:
        """
        Return the result of the run, as select() returned it. It is assembled from the state of the selector at every call, so keep the returned object when it is read more than once. Before select() the matrices are empty, T_stop and T_star are 0, and mean_FDP_hat and sd_FDP_hat are NaN.
        """
    def get_sd_FDP_hat(self) -> float:
        """
        Return sd_FDP_hat, the standard error of the FDP estimate of the selection with respect to the K random experiments, see TRexResult.sd_FDP_hat.
        """
    def get_selected_indices(self) -> list[int]:
        """
        Return the 0-based indices of the selected variables.
        """
    def get_selected_var(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Return the binary selection indicator vector (1 = selected).
        """
    def get_tFDR(self) -> float:
        """
        Return the target FDR.
        """
    def get_tloop_stagnation_stop(self) -> bool:
        """
        Return whether T-loop stagnation stopping is active.
        """
    def get_use_max_T_stop(self) -> bool:
        """
        Return whether use_max_T_stop is active.
        """
    def get_v_thresh(self) -> float:
        """
        Return the voting threshold of the selection.
        """
    def get_voting_grid(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Return the voting levels 0.5, 0.5 + 1/K, ... up to the last level below 1 (1 - 1/K for an even K).
        """
    def get_y_mean(self) -> float:
        """
        Return the mean of y that the selector subtracted (0 under NONE).
        """
    def restore(self) -> None:
        """
        Give X back before select(): undo the in-place normalization applied at construction and release the buffer claim (idempotent; a no-op after select(), which restores X itself). A restored selector cannot run: select() then raises, construct a new one. Without it, an unselected selector gives X back only when it is garbage-collected.
        """
    def select(self) -> TRexResult:
        """
        Run the T-Rex algorithm and return a TRexResult. A selector runs once: select() gives X back when it ends, so a second call raises RuntimeError instead of running on a design that is no longer standardized. Construct a new selector to run again. A select() that ends with an error gives X back at once (original scale) and retires the selector as well.

        The T-loop raises the stopping time until the FDP estimate at the highest voting level exceeds tFDR, or until its bound or the stagnation stop ends it, and T_stop is where it stopped. The selection is the cell with the largest number of selected variables among the stopping times 1 to T_stop - 1 (the stopping time 1 for T_stop = 1) and the voting levels whose FDP estimate does not exceed tFDR. Among equal counts the highest voting level wins, then the latest stopping time. The stopping time of the selection is therefore below T_stop, mostly by one and sometimes by more.

        After the selection a jackknife over the K random experiments gives mean_FDP_hat and sd_FDP_hat: each experiment is left out once, and the FDP estimate of the selected cell is formed again from the others with the selection held. The step reads the outcomes of the experiments and changes no other result.
        """
class TRexTikhonovControl(TRexControl):
    """
    Control parameters of the Tikhonov selector: the settings of TRexControl, the penalty (a p x p PSD matrix tikhonov_K, sparse or dense, or GROUP_CENTERING built from groups), the rule for lambda2, and the dummies, on one level. A fresh control names the solver TIKNET, where TRexControl names TLARS. Two base settings follow a rule of the selector: solver_type has to be TIKNET, and the L-loop strategies PERMUTATION and PERMUTATION_SEEDED are refused while cluster_dummies is on.
    """
    def __copy__(self) -> TRexTikhonovControl:
        """
        An independent copy of the control.
        """
    def __deepcopy__(self, memo: dict) -> TRexTikhonovControl:
        """
        An independent copy of the control.
        """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, **kwargs) -> None:
        """
        Keyword constructor: every keyword names a field, and a field that the call leaves out keeps its default. The fields stay writable afterwards.

        Fields: K, cluster_dummies, corr_max, cv_dfmax_ratio, cv_n_folds, cv_n_lambda, cv_n_lambda1, cv_n_lambda2, cv_seed, dummy_distribution, hc_linkage, lambda2, lambda2_method, lloop_strategy, max_dummy_multiplier, max_inner_threads, max_outer_threads, opt_thresh, parallel_rnd_experiments, penalty_structure, pilot_K, pilot_T, pilot_dummy_multiplier, pilot_grid, pilot_group_fraction, pilot_knee_tolerance, pilot_shared_dummies, pilot_statistic, precentered, prior_groups, scaling_mode, seed, solver_params, solver_type, tFDR, tikhonov_K, tloop_max_stagnant_steps, tloop_stagnation_stop, use_max_T_stop, use_memory_mapping, verbose.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def cluster_dummies(self) -> bool:
        """
        Draw the dummies per cluster of correlated variables, as in TRexGVSSelector (default True). False gives i.i.d. dummies, for validation runs only: with an informed K they deform the exchangeability of dummies and null variables that the FDR calibration relies on.
        """
    @cluster_dummies.setter
    def cluster_dummies(self, arg0: bool) -> None:
        ...
    @property
    def corr_max(self) -> float:
        """
        Correlation threshold of the automatic clustering (default 0.5, in [0, 1]). The dendrogram is cut at the height 1 - corr_max. With Single linkage (default) no two variables of different clusters correlate above corr_max. With Complete linkage every two variables of one cluster correlate at least at corr_max, and variables of different clusters can exceed it. Ignored when prior_groups is set or cluster_dummies is False.
        """
    @corr_max.setter
    def corr_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_dfmax_ratio(self) -> float:
        """
        CV_*_IEN_CCD: support cap as a fraction of the smallest fold's training size (default 0.8). A value <= 0 disables the cap, larger values allow larger supports at a higher cost. It must be finite.
        """
    @cv_dfmax_ratio.setter
    def cv_dfmax_ratio(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_folds(self) -> int:
        """
        Folds of the cross-validation rules, 2 to n (default 10).
        """
    @cv_n_folds.setter
    def cv_n_folds(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda(self) -> int:
        """
        CV_*_TIK_SVD: points on the lambda2 grid (default 100).
        """
    @cv_n_lambda.setter
    def cv_n_lambda(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda1(self) -> int:
        """
        CV_*_IEN_CCD: points on the profiled lambda_1 path per lambda2 value (default 40).
        """
    @cv_n_lambda1.setter
    def cv_n_lambda1(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda2(self) -> int:
        """
        CV_*_IEN_CCD: points on the lambda2 grid (default 100).
        """
    @cv_n_lambda2.setter
    def cv_n_lambda2(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_seed(self) -> int:
        """
        Seed of the fold permutation of the cross-validation rules. -1 (default) derives it from the seed of the selector, a value >= 0 replaces it for the folds only.
        """
    @cv_seed.setter
    def cv_seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def hc_linkage(self) -> ...:
        """
        Linkage of the hierarchical clustering (ml_methods.clustering.LinkageMethod, default SINGLE). Supported: SINGLE, COMPLETE, AVERAGE, WPGMA. Ward is rejected, because its update is valid for squared Euclidean distances only and the correlation distance 1 - abs(cor) is not Euclidean. The centroid and median linkages are rejected as well, because they are not reducible. Ignored when prior_groups is set or cluster_dummies is False.
        """
    @hc_linkage.setter
    def hc_linkage(self, arg0: ...) -> None:
        ...
    @property
    def lambda2(self) -> float:
        """
        Weight of the penalty. A negative value (default -1) lets lambda2_method choose it, 0 is no penalty (the lasso path of the solver), and a positive value is used as it is. It must be finite. A supplied value refers to the scale of the standardized columns: under ScalingMode.ZSCORE the columns have the squared norm n - 1, so the same shrinkage needs the value times n - 1. The rules report their pick on this scale.
        """
    @lambda2.setter
    def lambda2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lambda2_method(self) -> TikhonovLambda2Method:
        """
        Rule that chooses lambda2 when lambda2 < 0 (default PILOT_KNEE, the pilot rule; the cross-validation rules are the alternatives).
        """
    @lambda2_method.setter
    def lambda2_method(self, arg0: TikhonovLambda2Method) -> None:
        ...
    @property
    def penalty_structure(self) -> TikhonovPenaltyStructure:
        """
        Structural form of the penalty: SPARSE_GENERAL (default, tikhonov_K is the penalty) or GROUP_CENTERING (K from prior_groups, which it requires).
        """
    @penalty_structure.setter
    def penalty_structure(self, arg0: TikhonovPenaltyStructure) -> None:
        ...
    @property
    def pilot_K(self) -> int:
        """
        Pilot experiments per grid value (default 10; at least 2, capped at K).
        """
    @pilot_K.setter
    def pilot_K(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def pilot_T(self) -> int:
        """
        Stopping time of the pilot paths (default 5; at least 1, capped at min(L_0, ceil(n / 2))).
        """
    @pilot_T.setter
    def pilot_T(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def pilot_dummy_multiplier(self) -> int:
        """
        Pilot dummies L_0 = pilot_dummy_multiplier times p (default 1; in [1, max_dummy_multiplier] of the base control).
        """
    @pilot_dummy_multiplier.setter
    def pilot_dummy_multiplier(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def pilot_grid(self) -> list[float]:
        """
        lambda2 grid of the pilot rule, stated for columns of unit norm. Under ScalingMode.ZSCORE the pilot runs at these values times n - 1, as the CV tuners return their pick, so one grid means the same shrinkage under every scaling mode. The pick is reported on the working scale and can be supplied as lambda2. Keep 0 on the grid so that no penalty is an admissible answer. Default: default_lambda2_grid().
        """
    @pilot_grid.setter
    def pilot_grid(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def pilot_group_fraction(self) -> float:
        """
        GROUP_MAJORITY: the share of a group's members that must be ahead for the group to count, in (0, 1] (default 0.5).
        """
    @pilot_group_fraction.setter
    def pilot_group_fraction(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pilot_knee_tolerance(self) -> float:
        """
        Pilot rule: selections below the largest count that still count as on the plateau (default 1; 0 reads the largest count).
        """
    @pilot_knee_tolerance.setter
    def pilot_knee_tolerance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pilot_shared_dummies(self) -> bool:
        """
        False (default): the pilot draws its dummies from a seed stream of its own, so the dummies of the main run do not depend on the pick. True: the pilot uses the first dummy block of the main strategy (not with the PERMUTATION strategies).
        """
    @pilot_shared_dummies.setter
    def pilot_shared_dummies(self, arg0: bool) -> None:
        ...
    @property
    def pilot_statistic(self) -> PilotStatistic:
        """
        The count the pilot rule picks on: MAJORITY (default), CALIBRATED or GROUP_MAJORITY.
        """
    @pilot_statistic.setter
    def pilot_statistic(self, arg0: PilotStatistic) -> None:
        ...
    @property
    def prior_groups(self) -> list[int]:
        """
        Groups of the variables: a 0-based group ID per variable (length p, IDs without gaps). They define the clusters of the dummies (with cluster_dummies), the penalty under GROUP_CENTERING and the count GROUP_MAJORITY of the pilot rule. Empty (default): the clusters of the dummies are found by clustering the correlations with corr_max and hc_linkage. prior_groups of TRexDAControl has another form, a list of label vectors.
        """
    @prior_groups.setter
    def prior_groups(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def tikhonov_K(self) -> scipy.sparse.csc_matrix:
        """
        The p x p PSD penalty matrix K. It is held sparse: assign a scipy.sparse matrix of any format, or a dense array, which is converted. It is read back as a scipy.sparse.csc_matrix. Required under SPARSE_GENERAL, where the selector checks its content at construction (finite entries, symmetry, positive semi-definiteness). Optional under GROUP_CENTERING, where the selector builds the centering matrix from prior_groups when it is left out. A supplied matrix is compared with that matrix, and another matrix raises ValueError.
        """
    @tikhonov_K.setter
    def tikhonov_K(self, arg1: scipy.sparse.csc_matrix) -> None:
        ...
class TRexTikhonovResult(TRexResult):
    """
    Result of T-Rex+Tikhonov: the TRexResult with the three records of the penalty weight and the clusters of the dummies. It can be pickled, and the pickle loads in the version of the package that wrote it.
    """
    @staticmethod
    def __repr__(record) -> str:
        """
        The class of a record and one line per field.
        """
    def __getstate__(self) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"], list[int], float, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], int, int, int, int, typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], float, float, float, Lambda2CVDiagnostics, Lambda2PilotResult, DummyClusters]:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __setstate__(self, arg0: tuple) -> None:
        ...
    @property
    def dummy_clusters(self) -> DummyClusters:
        """
        The clusters the dummies of the run were drawn for (DummyClusters), as the selector's dummy_clusters reports them.
        """
    @property
    def lambda2_cv_diagnostics(self) -> Lambda2CVDiagnostics:
        """
        Health record of the lambda2 resolution of the run (Lambda2CVDiagnostics). ran is False when the value came from the caller.
        """
    @property
    def lambda2_pilot(self) -> Lambda2PilotResult:
        """
        What the pilot rule of the run did (Lambda2PilotResult). ran is False when no pilot executed.
        """
    @property
    def lambda2_used(self) -> float:
        """
        The lambda2 that the run used: the supplied value, or the pick of the pilot rule or of a cross-validation rule, on the scale of a supplied value. -1 before a run.
        """
class TRexTikhonovSelector(TRexSelector):
    """
    T-Rex selector with a general Tikhonov penalty (T-Rex+Tikhonov): variable selection that aims to
    control the FDR, with the penalty (lambda2 / 2) * beta^T K beta, whose positive semi-definite
    matrix K carries the structure among the variables.

    Notes
    -----
    The penalty. K = Gamma^T Gamma (p x p) for a regularization operator Gamma, see gamma_to_K().
    Special cases: K = I is the ridge part of the elastic net. The group-mean matrix is the penalty of
    the informed elastic net of TRexGVSSelector. The group-centering matrix
    (TikhonovPenaltyStructure.GROUP_CENTERING) makes the members of a group share a coefficient. A banded
    matrix or a graph Laplacian makes neighboring coefficients smooth.

    The solver. TIKNET, the homotopy solver, is the one solver of the selector and the default of
    TRexTikhonovControl. Every other solver is refused.

    The dummies. By default they are drawn per cluster of correlated variables, as in TRexGVSSelector
    (cluster_dummies): the clusters are prior_groups, or come from a hierarchical clustering of the
    correlations (corr_max, hc_linkage). dummy_clusters reports them. In the penalty every dummy takes
    the place of the variable it was drawn for (the folded coupling), so dummies and null variables
    stay exchangeable for every K.

    L-loop strategies. With cluster dummies STANDARD, HCONCAT, SKIPL and SEEDED are supported, and
    SEEDED equals STANDARD. PERMUTATION and PERMUTATION_SEEDED are refused, because a row permutation
    destroys the covariance of the dummies within a cluster. With cluster_dummies = False the two run
    as well.

    lambda2. A supplied value is used as it is. Otherwise lambda2_method chooses it before the L-loop.
    PILOT_KNEE (default), the pilot rule: for every value of pilot_grid, pilot_K random experiments run
    to the stopping time pilot_T on one set of dummies, and the variables ahead of the dummies in more
    than half of the experiments are counted. The pick is the smallest lambda2 whose count is within
    pilot_knee_tolerance of the largest. The pilot dummies come from a seed stream of their own, so the
    main run is a T-Rex run at a fixed lambda2 whose dummies do not depend on the pick. The pick
    itself depends on y and lies outside the setting of a fixed lambda2. In simulations the pick
    cost nothing under the global null and at most 0.02 of true positive rate against the best fixed
    value under the alternatives. The record is lambda2_pilot, and tikhonov_lambda2_power_rule() runs
    the same rule on full selections. The rules CV_*_IEN_CCD cross-validate with the lambda_1 path
    profiled out and are well-posed for every p and n. The rules CV_*_TIK_SVD are an analytic ridge
    cross-validation, exact for n > p.

    The scale. A supplied lambda2 refers to the scale of the standardized columns: under
    ScalingMode.ZSCORE the columns have the squared norm n - 1, so the same shrinkage needs the value
    times n - 1. pilot_grid is stated for columns of unit norm, and the pilot rule and the
    cross-validation rules apply the factor n - 1 themselves. Every rule reports its pick on the scale
    of a supplied value (lambda2_used).

    A selector runs once: select() and run_pilot_only() exclude each other.

    References
    ----------
    A. N. Tikhonov, "Solution of incorrectly formulated problems and the regularization
      method," Soviet Math. Dokl., vol. 4, pp. 1035–1038, 1963 (English translation of Dokl.
      Akad. Nauk SSSR 151 (1963), no. 3, 501–504).
    Y. Park, L. Reichel, G. Rodriguez, and X. Yu, "Parameter determination for Tikhonov
      regularization problems in general form," J. Comput. Appl. Math., vol. 343, pp. 12–25,
      2018, doi: 10.1016/j.cam.2018.04.049.
    A. J. Smola and R. Kondor, "Kernels and regularization on graphs," in Learning Theory
      and Kernel Machines (COLT/Kernel 2003), Lecture Notes in Artificial Intelligence
      vol. 2777, 2003, pp. 144–158, doi: 10.1007/978-3-540-45167-9_12.
    F. R. K. Chung, Spectral graph theory. CBMS Regional Conference Series in Mathematics,
      no. 92. American Mathematical Society, 1997.
    A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal
      problems," Technometrics, vol. 42, no. 1, pp. 80–86, 2000,
      doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970 article in the Special 40th
      Anniversary Issue).
    J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector:
      Fast high-dimensional variable selection with false discovery rate control," Signal
      Process., vol. 231, Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
    """
    @typing.overload
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], tikhonov_control: TRexTikhonovControl = ...) -> None:
        """
        Construct the Tikhonov selector. X and y are accessed zero-copy via Eigen::Map. solver_type of the control must be TIKNET, its default: any other solver, TLARS included, raises ValueError.
        """
    @typing.overload
    def __init__(self, X: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], tikhonov_control: TRexTikhonovControl = ...) -> None:
        """
        Construct on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY. X must be a Fortran-contiguous float64 array and is accessed zero-copy. The selector standardizes the design in place and restores it under ScalingMode.L2 and ScalingMode.ZSCORE, which needs a writable array. Under ScalingMode.NONE it writes nothing and accepts an array that is not writable. Otherwise ValueError is raised.
        """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def get_dummy_clusters(self) -> DummyClusters:
        """
        Return the DummyClusters of the last run: the clusters the dummies were drawn for.
        """
    def get_lambda2_cv_diagnostics(self) -> Lambda2CVDiagnostics:
        """
        Return the lambda2 tuner health record of the last select().
        """
    def get_lambda2_pilot(self) -> Lambda2PilotResult:
        """
        Return the lambda2 pilot record of the last select().
        """
    def get_lambda2_used(self) -> float:
        """
        The lambda2 the last run used: the supplied value, or the pick of the pilot rule or of a cross-validation rule, on the scale of a supplied value. -1 before a run.
        """
    def get_result(self) -> TRexTikhonovResult:
        """
        Return the TRexTikhonovResult of the run: the TRexResult with lambda2_used, lambda2_cv_diagnostics, lambda2_pilot and dummy_clusters. It is assembled from the state of the selector at every call, so keep the returned object when it is read more than once.
        """
    def run_pilot_only(self) -> Lambda2PilotResult:
        """
        Run only the lambda2 pilot (the cluster model, the pilot experiments and the pick), give X back and return the Lambda2PilotResult. It needs lambda2 < 0 and lambda2_method = PILOT_KNEE (RuntimeError otherwise). A selector runs once: after it select() and run_pilot_only() raise RuntimeError, and so does run_pilot_only() after select().
        """
class TSolverParams:
    """
    Hyperparameters for the selected T-Rex solver.
    """
    def __init__(self) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @property
    def exch_tie_alpha(self) -> float:
        """
        Exchangeable-tie band width of the greedy solvers (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS) in pairwise ranking-noise sd units. -1 (default): the selector decides. TRexDASelector runs with 0.25, every other selector without the band. 0 = off, also under T-Rex+DA. The path solvers and the stepwise and stagewise solvers ignore the option.
        """
    @exch_tie_alpha.setter
    def exch_tie_alpha(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def exch_tie_floor(self) -> float:
        """
        Minimum |correlation| for exchangeable-tie candidates in [0, 1) (default 0.5), and a value outside it is clamped into the range; ignored unless exch_tie_alpha > 0.
        """
    @exch_tie_floor.setter
    def exch_tie_floor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lambda2(self) -> float:
        """
        L2 penalty for ENET-type solvers (default 0.1). T-Rex+GVS, T-Rex+SPCA and T-Rex+Tikhonov read the lambda2 of their own control and not this one, which they do not check. The other selectors refuse a negative value and NaN.
        """
    @lambda2.setter
    def lambda2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ncgmp_variant(self) -> int:
        """
        NCGMP variant: 0 = LINE_SEARCH (default), 1 = FULLY_CORRECTIVE.
        """
    @ncgmp_variant.setter
    def ncgmp_variant(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def rho_afs(self) -> float:
        """
        Shrinkage step size for AFS solver in (0, 1] (default 0.3).
        """
    @rho_afs.setter
    def rho_afs(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def tenet_aug_use_lars(self) -> bool:
        """
        TENET_AUG: False (default) = standard LASSO inner path; True = optional pure-LARS inner path that never drops variables. T-Rex+GVS and T-Rex+SPCA read the field of their own control and not this one.
        """
    @tenet_aug_use_lars.setter
    def tenet_aug_use_lars(self, arg0: bool) -> None:
        ...
    @property
    def tol(self) -> float:
        """
        Numerical tolerance of the selector (default 1e-6), positive and finite: the threshold of its own comparisons and the tolerance of the solvers in its random experiments. A stand-alone solver defaults to machine epsilon (TSolverOptions.tol). The two tolerances serve different purposes and differ on purpose.
        """
    @tol.setter
    def tol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class TSolverType:
    """
    Solver algorithm variants available for T-Rex.

    Members:

      TLARS : Terminating LARS.

      TLASSO : Terminating LASSO.

      TENET : Terminating Elastic Net.

      TSTEPWISE : Terminating Stepwise.

      TSTAGEWISE : Terminating Stagewise.

      TOMP : Terminating OMP.

      TGP : Terminating Gradient Pursuit.

      TACGP : Terminating Approximate Conjugate Gradient Pursuit.

      TMP : Terminating Matching Pursuit.

      TNCGMP : Terminating Norm-Corrected Generalized Matching Pursuit.

      TOOLS : Terminating Orthogonal Least Squares.

      TAFS : Terminating AFS.

      TENET_AUG : Terminating Elastic Net via augmented LASSO; accepted wherever TENET runs (LASSO inner path standard, LARS via tenet_aug_use_lars).

      TIENET : Terminating Informed Elastic Net, native pathwise (GVS-only, gvs_type=IEN; IEN default).

      TIENET_AUG : Terminating Informed Elastic Net via augmented LASSO (GVS-only, gvs_type=IEN).

      TIKNET : Terminating Tikhonov Net, native pathwise (sparse-K, FOLDED; TRexTikhonovSelector only).
    """
    TACGP: typing.ClassVar[TSolverType]  # value = <TSolverType.TACGP: 11>
    TAFS: typing.ClassVar[TSolverType]  # value = <TSolverType.TAFS: 15>
    TENET: typing.ClassVar[TSolverType]  # value = <TSolverType.TENET: 2>
    TENET_AUG: typing.ClassVar[TSolverType]  # value = <TSolverType.TENET_AUG: 3>
    TGP: typing.ClassVar[TSolverType]  # value = <TSolverType.TGP: 10>
    TIENET: typing.ClassVar[TSolverType]  # value = <TSolverType.TIENET: 4>
    TIENET_AUG: typing.ClassVar[TSolverType]  # value = <TSolverType.TIENET_AUG: 5>
    TIKNET: typing.ClassVar[TSolverType]  # value = <TSolverType.TIKNET: 6>
    TLARS: typing.ClassVar[TSolverType]  # value = <TSolverType.TLARS: 0>
    TLASSO: typing.ClassVar[TSolverType]  # value = <TSolverType.TLASSO: 1>
    TMP: typing.ClassVar[TSolverType]  # value = <TSolverType.TMP: 12>
    TNCGMP: typing.ClassVar[TSolverType]  # value = <TSolverType.TNCGMP: 13>
    TOMP: typing.ClassVar[TSolverType]  # value = <TSolverType.TOMP: 9>
    TOOLS: typing.ClassVar[TSolverType]  # value = <TSolverType.TOOLS: 14>
    TSTAGEWISE: typing.ClassVar[TSolverType]  # value = <TSolverType.TSTAGEWISE: 8>
    TSTEPWISE: typing.ClassVar[TSolverType]  # value = <TSolverType.TSTEPWISE: 7>
    __members__: typing.ClassVar[dict[str, TSolverType]]  # value = {'TLARS': <TSolverType.TLARS: 0>, 'TLASSO': <TSolverType.TLASSO: 1>, 'TENET': <TSolverType.TENET: 2>, 'TSTEPWISE': <TSolverType.TSTEPWISE: 7>, 'TSTAGEWISE': <TSolverType.TSTAGEWISE: 8>, 'TOMP': <TSolverType.TOMP: 9>, 'TGP': <TSolverType.TGP: 10>, 'TACGP': <TSolverType.TACGP: 11>, 'TMP': <TSolverType.TMP: 12>, 'TNCGMP': <TSolverType.TNCGMP: 13>, 'TOOLS': <TSolverType.TOOLS: 14>, 'TAFS': <TSolverType.TAFS: 15>, 'TENET_AUG': <TSolverType.TENET_AUG: 3>, 'TIENET': <TSolverType.TIENET: 4>, 'TIENET_AUG': <TSolverType.TIENET_AUG: 5>, 'TIKNET': <TSolverType.TIKNET: 6>}
    @typing.overload
    def __eq__(self, other: TSolverType) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: TSolverType) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class TikhonovLambda2Method:
    """
    Rule that chooses lambda2 when no value is supplied (lambda2 < 0). The pilot rule reads it off a few random experiments per value of pilot_grid. The four cross-validation rules tune on the normalized data before the random experiments. Every rule reports its pick on the working scale of the run. The knee of the full selection profile is tikhonov_lambda2_power_rule().

    Members:

      CV_1SE_IEN_CCD : Cross-validation with the lambda_1 path profiled out per lambda2 candidate, 1-SE rule. Well-posed for every p and n.

      CV_MIN_IEN_CCD : Cross-validation with the lambda_1 path profiled out, minimum rule.

      CV_1SE_TIK_SVD : Analytic ridge cross-validation (lambda_1 = 0), 1-SE rule. Exact for n > p, refused when the unpenalized null space interpolates the training folds.

      CV_MIN_TIK_SVD : Analytic ridge cross-validation (lambda_1 = 0), minimum rule.

      PILOT_KNEE : The pilot rule (default): a few random experiments per value of pilot_grid, then the smallest lambda2 whose count is within pilot_knee_tolerance of the largest.
    """
    CV_1SE_IEN_CCD: typing.ClassVar[TikhonovLambda2Method]  # value = <TikhonovLambda2Method.CV_1SE_IEN_CCD: 0>
    CV_1SE_TIK_SVD: typing.ClassVar[TikhonovLambda2Method]  # value = <TikhonovLambda2Method.CV_1SE_TIK_SVD: 2>
    CV_MIN_IEN_CCD: typing.ClassVar[TikhonovLambda2Method]  # value = <TikhonovLambda2Method.CV_MIN_IEN_CCD: 1>
    CV_MIN_TIK_SVD: typing.ClassVar[TikhonovLambda2Method]  # value = <TikhonovLambda2Method.CV_MIN_TIK_SVD: 3>
    PILOT_KNEE: typing.ClassVar[TikhonovLambda2Method]  # value = <TikhonovLambda2Method.PILOT_KNEE: 4>
    __members__: typing.ClassVar[dict[str, TikhonovLambda2Method]]  # value = {'CV_1SE_IEN_CCD': <TikhonovLambda2Method.CV_1SE_IEN_CCD: 0>, 'CV_MIN_IEN_CCD': <TikhonovLambda2Method.CV_MIN_IEN_CCD: 1>, 'CV_1SE_TIK_SVD': <TikhonovLambda2Method.CV_1SE_TIK_SVD: 2>, 'CV_MIN_TIK_SVD': <TikhonovLambda2Method.CV_MIN_TIK_SVD: 3>, 'PILOT_KNEE': <TikhonovLambda2Method.PILOT_KNEE: 4>}
    @typing.overload
    def __eq__(self, other: TikhonovLambda2Method) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: TikhonovLambda2Method) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class TikhonovPenaltyStructure:
    """
    Structural form of the Tikhonov penalty.

    Members:

      SPARSE_GENERAL : tikhonov_K of the control is the p x p PSD penalty matrix (a scipy.sparse matrix or a dense array).

      GROUP_CENTERING : K = blockdiag(I - J/p_m) over prior_groups: the members of a group share a coefficient. The groups are required, and tikhonov_K may be left out.
    """
    GROUP_CENTERING: typing.ClassVar[TikhonovPenaltyStructure]  # value = <TikhonovPenaltyStructure.GROUP_CENTERING: 1>
    SPARSE_GENERAL: typing.ClassVar[TikhonovPenaltyStructure]  # value = <TikhonovPenaltyStructure.SPARSE_GENERAL: 0>
    __members__: typing.ClassVar[dict[str, TikhonovPenaltyStructure]]  # value = {'SPARSE_GENERAL': <TikhonovPenaltyStructure.SPARSE_GENERAL: 0>, 'GROUP_CENTERING': <TikhonovPenaltyStructure.GROUP_CENTERING: 1>}
    @typing.overload
    def __eq__(self, other: TikhonovPenaltyStructure) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: TikhonovPenaltyStructure) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
def build_group_centering_K(prior_groups: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> scipy.sparse.csc_matrix:
    """
    Build the GROUP_CENTERING penalty K = blockdiag(I - J/p_m) from a 0-based group assignment. Returns a scipy.sparse.csc_matrix (p x p). The ids run from 0 to M - 1 without gaps, as a selector takes prior_groups: a negative id, an id beyond p - 1 or a gap raises ValueError.
    """
def default_lambda2_grid() -> list[float]:
    """
    The default lambda2 grid of the pilot rule and of the power rule: 0, 1, 3, 10, 30, 100, 300, 1000, 3000. It holds 0, so that no penalty is an admissible answer.
    """
def gamma_to_K(gamma: scipy.sparse.csc_matrix) -> scipy.sparse.csc_matrix:
    """
    Build the penalty matrix K = Gamma^T Gamma from a (q x p) Tikhonov operator Gamma, a scipy.sparse matrix or a dense array. Returns a scipy.sparse.csc_matrix (p x p).
    """
@typing.overload
def gvs_lambda2_power_rule(X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], gvs_control: TRexGVSControl = ..., rule_control: Lambda2PowerRuleControl = ...) -> Lambda2PowerRuleResult:
    """
    The power rule on the GVS selector: one selection per value of the grid of rule_control for lambda2, the ridge part of the elastic net or of the informed elastic net, with one seed (common dummies), then the smallest lambda2 whose selection is within knee_tolerance selections of the largest. The grid is stated for columns of unit norm, and under ScalingMode.ZSCORE the probes run at its values times n - 1. gvs_control is taken as by TRexGVSSelector, and its lambda2 is replaced per probe. Its tFDR and seed are those of every probe, a negative seed draws one, which the result reports, and its verbose prints one line per grid value while the probes run quiet. X (F-contiguous float64) and y are accessed zero-copy: every probe normalizes X in place and hands it back. The pick depends on y and lies outside the setting of a fixed lambda2, in which each probe aims to control the FDR.
    """
@typing.overload
def gvs_lambda2_power_rule(X: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], gvs_control: TRexGVSControl = ..., rule_control: Lambda2PowerRuleControl = ...) -> Lambda2PowerRuleResult:
    """
    The rule on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY: X must be a Fortran-contiguous float64 array and is accessed zero-copy. Every probe is a selector, which standardizes the design in place under ScalingMode.L2 and ScalingMode.ZSCORE and writes nothing under ScalingMode.NONE, where an array that is not writable is taken. Otherwise ValueError is raised.
    """
def normalize_design(X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], scaling_mode: ScalingMode = ..., eps: typing.SupportsFloat | typing.SupportsIndex = 1e-06, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> NormalizedDesign:
    """
    Apply the selectors' data normalization to copies of X and y and return a NormalizedDesign with the normalized copies X and y and their parameters params (scaling_mode, X_means, X_scales, y_mean). Under ScalingMode.NONE the copies equal the inputs and the parameters are the identity. X and y stay unchanged. eps is the dead-column threshold on the working L2 norm (the selectors use the solver tolerance, default 1e-6). n_threads is the thread budget of the column passes (None: the library's default budget, utils.get_num_threads(), initially 1). Raises ValueError when X and y differ in their number of rows, on a non-finite entry or a dead column (constant under L2 / ZSCORE, all-zero under NONE), naming the column (0-based).
    """
@typing.overload
def tikhonov_lambda2_power_rule(X: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], tikhonov_control: TRexTikhonovControl = ..., rule_control: Lambda2PowerRuleControl = ...) -> Lambda2PowerRuleResult:
    """
    The knee of the full lambda2 profile of the Tikhonov T-Rex: one selection per value of the grid of rule_control with one seed (common dummies), then the smallest lambda2 whose selection is within knee_tolerance selections of the largest (0 reads the largest selection, ties toward the smallest lambda2). This is the reference rule behind TikhonovLambda2Method.PILOT_KNEE at the cost of one selection per grid value; it returns every probe's selection. The grid is stated for columns of unit norm, and under ScalingMode.ZSCORE the probes run at its values times n - 1, as the pilot rule does. The tFDR and the seed of tikhonov_control are those of every probe, a negative seed draws one, which the result reports, and its verbose prints one line per grid value while the probes run quiet. X (F-contiguous float64) and y are accessed zero-copy: every probe normalizes X in place and hands it back, so X is unchanged on return. The pick depends on y and lies outside the setting of a fixed lambda2, in which each probe aims to control the FDR.
    """
@typing.overload
def tikhonov_lambda2_power_rule(X: numpy.typing.NDArray[numpy.float64], y: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], tikhonov_control: TRexTikhonovControl = ..., rule_control: Lambda2PowerRuleControl = ...) -> Lambda2PowerRuleResult:
    """
    The rule on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix opened with AccessMode.READ_ONLY: X must be a Fortran-contiguous float64 array and is accessed zero-copy. Every probe is a selector, which standardizes the design in place under ScalingMode.L2 and ScalingMode.ZSCORE and writes nothing under ScalingMode.NONE, where an array that is not writable is taken. Otherwise ValueError is raised.
    """
ACTIVE_SET: SPCAMode  # value = <SPCAMode.ACTIVE_SET: 0>
AR1: DAMethod  # value = <DAMethod.AR1: 0>
BT: DAMethod  # value = <DAMethod.BT: 2>
CALIBRATED: PilotStatistic  # value = <PilotStatistic.CALIBRATED: 1>
CV_1SE_CCD: GVSLambda2Method  # value = <GVSLambda2Method.CV_1SE_CCD: 2>
CV_1SE_IEN_CCD: TikhonovLambda2Method  # value = <TikhonovLambda2Method.CV_1SE_IEN_CCD: 0>
CV_1SE_SVD: GVSLambda2Method  # value = <GVSLambda2Method.CV_1SE_SVD: 0>
CV_1SE_TIK_SVD: TikhonovLambda2Method  # value = <TikhonovLambda2Method.CV_1SE_TIK_SVD: 2>
CV_MIN_CCD: GVSLambda2Method  # value = <GVSLambda2Method.CV_MIN_CCD: 3>
CV_MIN_IEN_CCD: TikhonovLambda2Method  # value = <TikhonovLambda2Method.CV_MIN_IEN_CCD: 1>
CV_MIN_SVD: GVSLambda2Method  # value = <GVSLambda2Method.CV_MIN_SVD: 1>
CV_MIN_TIK_SVD: TikhonovLambda2Method  # value = <TikhonovLambda2Method.CV_MIN_TIK_SVD: 3>
EN: GVSType  # value = <GVSType.EN: 0>
EQUI: DAMethod  # value = <DAMethod.EQUI: 1>
FeasibleOnly: BTSelectionMode  # value = <BTSelectionMode.FeasibleOnly: 0>
GROUP_CENTERING: TikhonovPenaltyStructure  # value = <TikhonovPenaltyStructure.GROUP_CENTERING: 1>
GROUP_MAJORITY: PilotStatistic  # value = <PilotStatistic.GROUP_MAJORITY: 2>
HCONCAT: LLoopStrategy  # value = <LLoopStrategy.HCONCAT: 2>
IEN: GVSType  # value = <GVSType.IEN: 1>
L2: ScalingMode  # value = <ScalingMode.L2: 0>
MAJORITY: PilotStatistic  # value = <PilotStatistic.MAJORITY: 0>
NN: DAMethod  # value = <DAMethod.NN: 3>
NONE: ScalingMode  # value = <ScalingMode.NONE: 2>
PERMUTATION: LLoopStrategy  # value = <LLoopStrategy.PERMUTATION: 3>
PERMUTATION_SEEDED: LLoopStrategy  # value = <LLoopStrategy.PERMUTATION_SEEDED: 4>
PILOT_KNEE: TikhonovLambda2Method  # value = <TikhonovLambda2Method.PILOT_KNEE: 4>
PRIOR_GROUPS: DAMethod  # value = <DAMethod.PRIOR_GROUPS: 4>
RFaithful: BTSelectionMode  # value = <BTSelectionMode.RFaithful: 1>
SEEDED: LLoopStrategy  # value = <LLoopStrategy.SEEDED: 5>
SKIPL: LLoopStrategy  # value = <LLoopStrategy.SKIPL: 0>
SPARSE_GENERAL: TikhonovPenaltyStructure  # value = <TikhonovPenaltyStructure.SPARSE_GENERAL: 0>
STANDARD: LLoopStrategy  # value = <LLoopStrategy.STANDARD: 1>
TACGP: TSolverType  # value = <TSolverType.TACGP: 11>
TAFS: TSolverType  # value = <TSolverType.TAFS: 15>
TENET: TSolverType  # value = <TSolverType.TENET: 2>
TENET_AUG: TSolverType  # value = <TSolverType.TENET_AUG: 3>
TGP: TSolverType  # value = <TSolverType.TGP: 10>
THRESHOLDED: SPCAMode  # value = <SPCAMode.THRESHOLDED: 1>
TIENET: TSolverType  # value = <TSolverType.TIENET: 4>
TIENET_AUG: TSolverType  # value = <TSolverType.TIENET_AUG: 5>
TIKNET: TSolverType  # value = <TSolverType.TIKNET: 6>
TLARS: TSolverType  # value = <TSolverType.TLARS: 0>
TLASSO: TSolverType  # value = <TSolverType.TLASSO: 1>
TMP: TSolverType  # value = <TSolverType.TMP: 12>
TNCGMP: TSolverType  # value = <TSolverType.TNCGMP: 13>
TOMP: TSolverType  # value = <TSolverType.TOMP: 9>
TOOLS: TSolverType  # value = <TSolverType.TOOLS: 14>
TREX: ScreeningMethod  # value = <ScreeningMethod.TREX: 0>
TREX_DA_AR1: ScreeningMethod  # value = <ScreeningMethod.TREX_DA_AR1: 1>
TREX_DA_BLOCK_EQUI: ScreeningMethod  # value = <ScreeningMethod.TREX_DA_BLOCK_EQUI: 3>
TREX_DA_EQUI: ScreeningMethod  # value = <ScreeningMethod.TREX_DA_EQUI: 2>
TREX_DA_NN: ScreeningMethod  # value = <ScreeningMethod.TREX_DA_NN: 4>
TSTAGEWISE: TSolverType  # value = <TSolverType.TSTAGEWISE: 8>
TSTEPWISE: TSolverType  # value = <TSolverType.TSTEPWISE: 7>
ZSCORE: ScalingMode  # value = <ScalingMode.ZSCORE: 1>
