"""Augmented-dummy (AD) T-solvers: the classical family running on ``[X, D]``.

``TSolverOptions`` and ``TSolverScalingMode`` live here rather than one level up
because every user of them is an AD solver (the same placement rule as
``cpp/src/tsolvers/ad``).
"""
from ..._core.tsolvers.ad import TSolverScalingMode, TSolverOptions
from . import lars_based
from . import omp_based
from . import afs_based

__all__ = [
    "TSolverScalingMode",
    "TSolverOptions",
    "lars_based",
    "omp_based",
    "afs_based",
]
