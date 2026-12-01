"""Metrics that evaluate a selection against the true support.

The counts of true positives, false positives and false negatives, the false discovery proportion
(FDP), the true positive proportion (TPP), precision, recall, the F1 score and the summary of all of
them. The functions carry the names of the C++ namespace ``trex::metrics``.
"""
from .._core.metrics import (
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

__all__ = [
    "MetricsSummary",
    "true_positives",
    "false_positives",
    "false_negatives",
    "fdp",
    "tpp",
    "fdp_dense",
    "tpp_dense",
    "precision",
    "recall",
    "f1_score",
    "f1",
    "summary",
]
