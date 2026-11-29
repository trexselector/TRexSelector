"""get_memory_bytes(): the heap bytes a T-solver holds (the C++ memoryBytes()).

X and D are borrowed and not counted. Mirrors
cpp/tests/test_tsolvers/ad/test_tsolvers_memory.cpp and the R test
test-tsolvers-memory.R (same deterministic data, same TLARS count).
"""
import numpy as np
import pytest

from trexselector.tsolvers.ad import TSolverOptions
from trexselector.tsolvers.ad.afs_based import TSolverAFS
from trexselector.tsolvers.ad.lars_based import (
    TSolverENET,
    TSolverENETAug,
    TSolverIENET,
    TSolverIENETAug,
    TSolverTIKNET,
    TSolverLARS,
    TSolverLASSO,
    TSolverStagewise,
    TSolverStepwise,
)
from trexselector.tsolvers.ad.omp_based import (
    TSolverACGP,
    TSolverGP,
    TSolverMP,
    TSolverNCGMP,
    TSolverOMP,
    TSolverOOLS,
)

N, P_X, P_D = 20, 10, 10


def _reader(**kwargs):
    return TSolverOptions(normalize=False, intercept=False, **kwargs)


@pytest.fixture
def deterministic():
    """X[i, j] = sin(i + 2 j), D[i, j] = cos(i + 3 j) (1-based), y = cos(i)."""
    i = np.arange(1, N + 1)[:, None]
    X = np.asfortranarray(np.sin(i + 2 * np.arange(1, P_X + 1)[None, :]))
    D = np.asfortranarray(np.cos(i + 3 * np.arange(1, P_D + 1)[None, :]))
    y = np.cos(np.arange(1, N + 1)).astype(np.float64)
    return X, D, y


@pytest.fixture
def gaussian():
    rng = np.random.default_rng(3)
    n = 40
    X = np.asfortranarray(rng.standard_normal((n, P_X)))
    D = np.asfortranarray(rng.standard_normal((n, P_D)))
    y = X[:, 0] * 2.0 - X[:, 1] + rng.standard_normal(n)
    return X, D, y


_GROUPS = np.repeat(np.arange(P_X // 2, dtype=np.int32), 2)
_K = np.eye(P_X)

FACTORIES = {
    "TLARS": lambda X, D, y: TSolverLARS(X, D, y, _reader()),
    "TLASSO": lambda X, D, y: TSolverLASSO(X, D, y, _reader()),
    "TSTEPWISE": lambda X, D, y: TSolverStepwise(X, D, y, _reader()),
    "TSTAGEWISE": lambda X, D, y: TSolverStagewise(X, D, y, _reader()),
    "TENET": lambda X, D, y: TSolverENET(X, D, y, _reader(lambda2=0.5)),
    "TENETAug": lambda X, D, y: TSolverENETAug(X, D, y, _reader(lambda2=0.5)),
    "TIENET": lambda X, D, y: TSolverIENET(X, D, y, _GROUPS, _reader(lambda2=0.5)),
    "TIENETAug": lambda X, D, y: TSolverIENETAug(X, D, y, _GROUPS, _reader(lambda2=0.5)),
    "TIKNET": lambda X, D, y: TSolverTIKNET(X, D, y, _K, _reader(lambda2=0.5)),
    "TOMP": lambda X, D, y: TSolverOMP(X, D, y, _reader()),
    "TGP": lambda X, D, y: TSolverGP(X, D, y, _reader()),
    "TACGP": lambda X, D, y: TSolverACGP(X, D, y, _reader()),
    "TMP": lambda X, D, y: TSolverMP(X, D, y, _reader()),
    "TNCGMP": lambda X, D, y: TSolverNCGMP(X, D, y, _reader()),
    "TOOLS": lambda X, D, y: TSolverOOLS(X, D, y, _reader()),
    "TAFS": lambda X, D, y: TSolverAFS(X, D, y, _reader(rho_afs=0.5)),
}


@pytest.mark.parametrize("name", list(FACTORIES))
def test_positive_int_that_grows_with_the_path(gaussian, name):
    X, D, y = gaussian
    solver = FACTORIES[name](X, D, y)
    before = solver.get_memory_bytes()
    assert isinstance(before, int)
    assert before > 0
    solver.execute_step(3)
    assert solver.get_num_steps() > 0
    assert solver.get_memory_bytes() > before


def test_tlars_construction_formula(deterministic):
    X, D, y = deterministic
    solver = TSolverLARS(X, D, y, _reader())
    P = P_X + P_D
    M = 8 * min(P, N)  # step limit 8 min(max_actives, effective_n)
    # y copy and residual (n), correlations, inactive list and Kahan
    # compensation (P each), one path step (48 bytes), one RSS, R2 and DoF
    # entry, dummy record and lambda sequence reserved for M + 1 steps
    expected = 16 * N + 24 * P + 48 + 24 + 16 * (M + 1)
    assert solver.get_memory_bytes() == expected == 3448


def test_doubling_n_moves_only_the_n_vectors(gaussian):
    X, D, y = gaussian
    small = TSolverLARS(X, D, y, _reader()).get_memory_bytes()
    X2 = np.asfortranarray(np.vstack([X, X]))
    D2 = np.asfortranarray(np.vstack([D, D]))
    y2 = np.concatenate([y, y])
    large = TSolverLARS(X2, D2, y2, _reader()).get_memory_bytes()
    assert large - small == 2 * 8 * X.shape[0]


def test_tenet_aug_counts_its_owned_copies(deterministic):
    X, D, y = deterministic
    solver = TSolverENETAug(X, D, y, _reader(lambda2=0.5))
    P = P_X + P_D
    assert solver.get_memory_bytes() > 8 * (N + P) * (P + 1)
