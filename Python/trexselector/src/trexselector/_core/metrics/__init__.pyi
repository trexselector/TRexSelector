"""
Metrics that evaluate a selection against the true support. The index vectors selected_indices and true_support hold every index once, and the functions do not check this. A repeated index of the selection counts once as a true positive and each time as a false positive, so the precision and the FDP of such a selection no longer sum to one.
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__: list[str] = ['MetricsSummary', 'f1', 'f1_score', 'false_negatives', 'false_positives', 'fdp', 'fdp_dense', 'precision', 'recall', 'summary', 'tpp', 'tpp_dense', 'true_positives']
class MetricsSummary:
    """
    The counts and the rates of a selection against the true support, as summary() returns them. Every field has the value of the function of its name.
    """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    @property
    def f1(self) -> float:
        """
        F1 score, f1().
        """
    @property
    def false_negatives(self) -> int:
        """
        Number of active variables that are not selected.
        """
    @property
    def false_positives(self) -> int:
        """
        Number of selected variables that are not active.
        """
    @property
    def fdp(self) -> float:
        """
        False discovery proportion, fdp().
        """
    @property
    def precision(self) -> float:
        """
        Precision, precision().
        """
    @property
    def tpp(self) -> float:
        """
        True positive proportion, tpp(). It equals the recall.
        """
    @property
    def true_positives(self) -> int:
        """
        Number of selected variables that are active.
        """
def f1(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    F1 score of a set of selected indices, the harmonic mean of its precision and its recall, and 0 when no selected variable is active.
    """
def f1_score(precision: typing.SupportsFloat | typing.SupportsIndex, recall: typing.SupportsFloat | typing.SupportsIndex) -> float:
    """
    F1 score of two given values, the harmonic mean of a precision and a recall, and 0 when both values are 0. f1() computes it for a set of selected indices.
    """
def false_negatives(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> int:
    """
    Number of false negatives: the active variables that are not selected.
    """
def false_positives(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> int:
    """
    Number of false positives: the selected variables that are not active.
    """
def fdp(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    False discovery proportion (FDP) of a set of selected indices: FDP = |false positives| / max(|selected variables|, 1).
    """
def fdp_dense(beta_hat: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"], beta: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"], eps: typing.SupportsFloat | typing.SupportsIndex = 2.220446049250313e-16) -> float:
    """
    False discovery proportion (FDP) of an estimated coefficient vector against the true one. A coefficient with |value| <= eps counts as zero, and eps is machine epsilon by default.
    """
def precision(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    Precision of a set of selected indices: |true positives| / |selected variables|, and 0 for an empty selection.
    """
def recall(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    Recall of a set of selected indices: |true positives| / |active variables|, and 0 for an empty support.
    """
def summary(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> MetricsSummary:
    """
    All counts and rates of a selection in one call, for the loop of a simulation study. Returns a MetricsSummary with the three counts, FDP, TPP, precision and F1.
    """
def tpp(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    True positive proportion (TPP) of a set of selected indices: TPP = |true positives| / max(|active variables|, 1).
    """
def tpp_dense(beta_hat: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"], beta: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"], eps: typing.SupportsFloat | typing.SupportsIndex = 2.220446049250313e-16) -> float:
    """
    True positive proportion (TPP) of an estimated coefficient vector against the true one. A coefficient with |value| <= eps counts as zero, and eps is machine epsilon by default.
    """
def true_positives(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> int:
    """
    Number of true positives: the selected variables that are active.
    """
