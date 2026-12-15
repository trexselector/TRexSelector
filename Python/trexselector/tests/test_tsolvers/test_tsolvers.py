"""
Tests for all T-Solver classes: common API + solver-specific getters.
"""
import re

import numpy as np
import pytest
from trexselector.tsolvers.ad.lars_based import (
    TSolverLARS,
    TSolverLASSO,
    TSolverStepwise,
    TSolverStagewise,
    TSolverENET,
    TSolverENETAug,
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
from trexselector.tsolvers.ad import TSolverOptions
from trexselector.tsolvers.ad.lars_based import TSolverIENET, TSolverIENETAug, TSolverTIKNET

# On the data of solver_data (n = 50 rows, 10 columns) the full path of the gradient pursuits reaches the
# least-squares fit, where the step direction vanishes and they say so. The common tests run that path, and
# test_gp_solvers_end_the_full_path_at_the_least_squares_fit pins the warning.
_GP_END_OF_PATH = r"T(AC)?GP: the squared norm of the direction is about 0"
# A colon separates the fields of a warning filter, so the filter writes the colon behind the tag as a dot
pytestmark = pytest.mark.filterwarnings(f"ignore:{_GP_END_OF_PATH.replace(':', '.')}:UserWarning")


def _groups_for(p):
    # 0-based contiguous ids: pairs, last variable alone when p is odd
    return np.array([j // 2 for j in range(p)], dtype=np.int32)


def _group_mean_k(p):
    g = _groups_for(p)
    K = np.zeros((p, p))
    for m in np.unique(g):
        idx = np.flatnonzero(g == m)
        K[np.ix_(idx, idx)] = 1.0 / idx.size
    return K


# ---------------------------------------------------------------------------
# Helpers: build a solver instance from solver_data fixture
# ---------------------------------------------------------------------------

def make_tlars(X, D, y):
    return TSolverLARS(X, D, y)

def make_tlasso(X, D, y):
    return TSolverLASSO(X, D, y)

def make_tstepwise(X, D, y):
    return TSolverStepwise(X, D, y)

def make_tstagewise(X, D, y):
    return TSolverStagewise(X, D, y)

def make_tenet(X, D, y):
    return TSolverENET(X, D, y, TSolverOptions(lambda2=0.1))

def make_tenet_aug(X, D, y):
    return TSolverENETAug(X, D, y, TSolverOptions(lambda2=0.1))

def make_tomp(X, D, y):
    return TSolverOMP(X, D, y)

def make_tgp(X, D, y):
    return TSolverGP(X, D, y)

def make_tacgp(X, D, y):
    return TSolverACGP(X, D, y)

def make_tmp(X, D, y):
    return TSolverMP(X, D, y)

def make_tools(X, D, y):
    return TSolverOOLS(X, D, y)

def make_tncgmp(X, D, y):
    return TSolverNCGMP(X, D, y, TSolverOptions(ncgmp_variant=NCGMPVariant.LINE_SEARCH))

def make_tafs(X, D, y):
    return TSolverAFS(X, D, y, TSolverOptions(rho_afs=1.0))

# Native IEN and the sparse-K solver.
def make_tienet(X, D, y):
    return TSolverIENET(X, D, y, _groups_for(X.shape[1]), TSolverOptions(lambda2=0.5))

def make_tiknet(X, D, y):
    return TSolverTIKNET(X, D, y, _group_mean_k(X.shape[1]), TSolverOptions(lambda2=0.5))


STANDARD_SOLVER_FACTORIES = [
    make_tlars,
    make_tlasso,
    make_tstepwise,
    make_tstagewise,
    make_tenet,
    make_tomp,
    make_tgp,
    make_tacgp,
    make_tmp,
    make_tools,
    make_tncgmp,
    make_tafs,
    make_tienet,
    make_tiknet,
]


# ---------------------------------------------------------------------------
# Instantiation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_instantiation(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    assert solver is not None


def test_tenet_requires_lambda2(solver_data):
    """TENET needs a lambda2 positional argument."""
    X, D, y, n, p = solver_data
    # lambda2 lives in TSolverOptions (default 0: the lasso path); a negative
    # value is rejected by the solver.
    assert TSolverENET(X, D, y) is not None
    with pytest.raises(ValueError):
        TSolverENET(X, D, y, TSolverOptions(lambda2=-0.1))


def test_tncgmp_line_search(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverNCGMP(X, D, y, TSolverOptions(ncgmp_variant=NCGMPVariant.LINE_SEARCH))
    assert solver is not None


def test_tncgmp_fully_corrective(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverNCGMP(X, D, y, TSolverOptions(ncgmp_variant=NCGMPVariant.FULLY_CORRECTIVE))
    assert solver is not None


def test_tenet_aug_requires_lambda2(solver_data):
    """TENETAug needs a lambda2 positional argument."""
    X, D, y, n, p = solver_data
    assert TSolverENETAug(X, D, y) is not None
    with pytest.raises(ValueError):
        TSolverENETAug(X, D, y, TSolverOptions(lambda2=-0.1))


def test_tenet_aug_execute_and_beta(solver_data):
    X, D, y, n, p = solver_data
    solver = make_tenet_aug(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    beta = solver.get_beta()
    assert isinstance(beta, np.ndarray)
    assert isinstance(solver.solver_type_to_string(), str)


# ---------------------------------------------------------------------------
# Common API after execute_step
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_execute_step_runs(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)


@pytest.mark.parametrize("factory", [make_tgp, make_tacgp], ids=["make_tgp", "make_tacgp"])
def test_gp_solvers_end_the_full_path_at_the_least_squares_fit(solver_data, factory, warning_texts):
    """With 50 rows and 10 columns the full path of a gradient pursuit ends at the least-squares fit: every column
    is active, the residual is orthogonal to each, so the step direction vanishes, and the solver says so once."""
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    _, texts = warning_texts(lambda: solver.execute_step(early_stop=False))
    assert len(texts) == 1 and re.match(_GP_END_OF_PATH, texts[0]), texts
    assert solver.get_num_actives() == 2 * p
    columns = np.hstack([X, D])                       # preprocessed in place by the solver
    r = np.asarray(solver.get_residuals())
    cosines = columns.T @ r / (np.linalg.norm(columns, axis=0) * np.linalg.norm(r))
    assert np.max(np.abs(cosines)) < 1e-6


@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_get_num_steps(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(early_stop=False)
    assert solver.get_num_steps() >= 1


@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_solver_type_to_string(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    s = solver.solver_type_to_string()
    assert isinstance(s, str)
    assert len(s) > 0


@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_get_beta_shape(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    beta = solver.get_beta()
    assert isinstance(beta, np.ndarray)
    # Beta covers all p real + p dummy predictors
    assert beta.shape == (p + p,)


@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_get_beta_path_shape(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(early_stop=False)
    path = solver.get_beta_path()
    assert isinstance(path, np.ndarray)
    assert path.ndim == 2
    assert path.shape[0] == p + p  # rows = total predictors
    assert path.shape[1] == solver.get_num_steps() + 1  # +1 for initial zero state


@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_get_rss(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    rss = solver.get_rss()
    assert len(rss) >= 1
    assert all(v >= 0 for v in rss)


def make_tienet_aug(X, D, y):
    return TSolverIENETAug(X, D, y, _groups_for(X.shape[1]), TSolverOptions(lambda2=0.5))


ALL_SOLVER_FACTORIES = STANDARD_SOLVER_FACTORIES + [make_tenet_aug, make_tienet_aug]


@pytest.mark.parametrize("factory", ALL_SOLVER_FACTORIES, ids=[f.__name__ for f in ALL_SOLVER_FACTORIES])
def test_path_statistics_start_at_the_all_zero_step(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(T_stop=5, early_stop=True)
    steps = solver.get_num_steps()
    assert steps > 0
    # one entry per column of the coefficient path: the all-zero start, then the steps
    for values in (solver.get_rss(), solver.get_r2(), solver.get_cp(), solver.get_cp(1.0), solver.get_dof()):
        assert len(values) == steps + 1
    assert solver.get_beta_path().shape[1] == steps + 1
    assert solver.get_r2()[0] == 0.0
    assert solver.get_dof()[0] == 1    # the intercept alone
    assert solver.get_rss()[0] > solver.get_rss()[-1]


@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_get_dummy_start_index(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    idx = solver.get_dummy_start_index()
    # Dummy columns start after the p real predictors
    assert idx == p


@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_get_actives_and_inactives(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    actives = solver.get_actives()
    inactives = solver.get_inactives()
    total = p + p
    assert set(actives) | set(inactives) == set(range(total))


@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_is_connected(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    result = solver.is_connected()
    assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# Solver-specific getters (LARS-based)
# ---------------------------------------------------------------------------

def test_tlars_get_lambda(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverLARS(X, D, y)
    solver.execute_step(early_stop=False)
    lam = solver.get_lambda()
    assert isinstance(lam, list)
    assert len(lam) >= 1
    assert all(v >= 0 for v in lam)


# Every solver of the family that records a lambda path returns it, one knot per step, as in R and C++
LAMBDA_PATH_SOLVERS = [
    ("TSolverLARS", lambda X, D, y: TSolverLARS(X, D, y)),
    ("TSolverLASSO", lambda X, D, y: TSolverLASSO(X, D, y)),
    ("TSolverStepwise", lambda X, D, y: TSolverStepwise(X, D, y)),
    ("TSolverStagewise", lambda X, D, y: TSolverStagewise(X, D, y)),
    # The elastic-net quartet as well, the wrappers from their inner solver
    ("TSolverENET", lambda X, D, y: TSolverENET(X, D, y, TSolverOptions(lambda2=0.5))),
    ("TSolverENETAug", lambda X, D, y: TSolverENETAug(X, D, y, TSolverOptions(lambda2=0.5))),
    ("TSolverIENET", lambda X, D, y: TSolverIENET(X, D, y, _groups_for(X.shape[1]), TSolverOptions(lambda2=0.5))),
    ("TSolverIENETAug", make_tienet_aug),
]


@pytest.mark.parametrize("make", [s[1] for s in LAMBDA_PATH_SOLVERS], ids=[s[0] for s in LAMBDA_PATH_SOLVERS])
def test_lars_family_get_lambda(solver_data, make):
    X, D, y, n, p = solver_data
    solver = make(X, D, y)
    solver.execute_step(T_stop=3, early_stop=True)
    lam = solver.get_lambda()
    assert isinstance(lam, list)
    assert len(lam) == solver.get_num_steps()
    assert all(np.isfinite(v) and v >= 0 for v in lam)


def _prescaled(X, D, y):
    """Unit-L2 centered columns and a centered y: the inputs of the selectors, read with the flags off."""
    def unit(A):
        A = A - A.mean(axis=0)
        return np.asfortranarray(A / np.linalg.norm(A, axis=0))
    return unit(X), unit(D), np.asfortranarray(y - y.mean())


def test_augmented_solvers_report_the_knots_of_their_twins(solver_data):
    X, D, y, n, p = solver_data
    Xs, Ds, ys = _prescaled(X, D, y)
    options = TSolverOptions(normalize=False, intercept=False, precentered=True, lambda2=0.5)
    groups = _groups_for(p)
    pairs = [
        (TSolverENET(Xs, Ds, ys, options), TSolverENETAug(Xs, Ds, ys, options)),
        (TSolverIENET(Xs, Ds, ys, groups, options), TSolverIENETAug(Xs, Ds, ys, groups, options)),
    ]
    for path, aug in pairs:
        assert aug.get_lambda() == []
        path.execute_step(T_stop=3, early_stop=True)
        aug.execute_step(T_stop=3, early_stop=True)
        assert aug.get_actions() == path.get_actions()
        assert len(aug.get_lambda()) == aug.get_num_steps()
        np.testing.assert_allclose(aug.get_lambda(), path.get_lambda(), rtol=1e-12, atol=0)


def test_tenet_aug_get_alpha_follows_tenet(solver_data):
    X, D, y, n, p = solver_data
    Xs, Ds, ys = _prescaled(X, D, y)
    options = TSolverOptions(normalize=False, intercept=False, precentered=True, lambda2=0.5)
    path = TSolverENET(Xs, Ds, ys, options)
    aug = TSolverENETAug(Xs, Ds, ys, options)
    # No lambda1 before the first step
    assert path.get_alpha() == 1.0
    assert aug.get_alpha() == 1.0
    path.execute_step(T_stop=3, early_stop=True)
    aug.execute_step(T_stop=3, early_stop=True)
    assert 0.0 <= aug.get_alpha() < 1.0
    assert aug.get_alpha() == pytest.approx(path.get_alpha(), rel=1e-10)


def test_tlars_get_kahan_refresh_interval(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverLARS(X, D, y)
    interval = solver.get_kahan_refresh_interval()
    assert isinstance(interval, int)
    assert interval >= 1


def test_tlars_set_kahan_refresh_interval(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverLARS(X, D, y)
    solver.set_kahan_refresh_interval(20)
    assert solver.get_kahan_refresh_interval() == 20


def test_the_kahan_setter_refuses_an_interval_below_one_and_warns_in_python(solver_data):
    # An interval of 0 is refused and the interval stays, the warning for a large one is a UserWarning, and a
    # negative interval has no unsigned value
    X, D, y, n, p = solver_data
    solver = TSolverLARS(X, D, y)
    before = solver.get_kahan_refresh_interval()
    with pytest.raises(ValueError, match="the Kahan refresh interval must be >= 1. Got: 0"):
        solver.set_kahan_refresh_interval(0)
    assert solver.get_kahan_refresh_interval() == before
    with pytest.warns(UserWarning, match="is large"):
        solver.set_kahan_refresh_interval(1000)
    assert solver.get_kahan_refresh_interval() == 1000
    with pytest.raises(TypeError):
        solver.set_kahan_refresh_interval(-1)


def test_tlasso_get_num_removals(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverLASSO(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    assert isinstance(solver.get_num_removals(), int)
    assert solver.get_num_removals() >= 0


def test_tlasso_get_cycling_ratio(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverLASSO(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    ratio = solver.get_cycling_ratio()
    assert isinstance(ratio, float)
    assert ratio >= 0.0


def test_tstagewise_get_num_removals(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverStagewise(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    assert isinstance(solver.get_num_removals(), int)
    assert solver.get_num_removals() >= 0


def test_tstagewise_get_cycling_ratio(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverStagewise(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    ratio = solver.get_cycling_ratio()
    assert isinstance(ratio, float)
    assert ratio >= 0.0


def test_tenet_get_num_removals(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverENET(X, D, y, TSolverOptions(lambda2=0.1))
    solver.execute_step(T_stop=0, early_stop=True)
    assert isinstance(solver.get_num_removals(), int)


def test_tenet_get_cycling_ratio(solver_data):
    X, D, y, n, p = solver_data
    solver = TSolverENET(X, D, y, TSolverOptions(lambda2=0.1))
    solver.execute_step(T_stop=0, early_stop=True)
    assert isinstance(solver.get_cycling_ratio(), float)


# ---------------------------------------------------------------------------
# get_beta with explicit step index
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("factory", [make_tlars, make_tlasso, make_tenet],
                         ids=["TLARS", "TLASSO", "TENET"])
def test_get_beta_at_step_0(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    beta_0 = solver.get_beta(step=0)
    # At step 0 (null model) beta should be all zeros
    assert isinstance(beta_0, np.ndarray)
    assert beta_0.shape == (p + p,)


@pytest.mark.parametrize("factory", [make_tlars, make_tlasso, make_tenet],
                         ids=["TLARS", "TLASSO", "TENET"])
def test_get_intercept(solver_data, factory):
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(T_stop=0, early_stop=True)
    intercept = solver.get_intercept()
    assert isinstance(intercept, float)


# ---------------------------------------------------------------------------
# Step-indexed get_beta / get_intercept and betaPath invariants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_get_beta_step_zero_is_zero_vector(solver_data, factory):
    """get_beta(step=0) must return the all-zero null model for every solver."""
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(early_stop=False)
    beta_0 = solver.get_beta(step=0)
    assert isinstance(beta_0, np.ndarray)
    assert beta_0.shape == (p + p,)
    assert np.allclose(beta_0, 0.0), f"{factory.__name__}: get_beta(0) is not zero: {beta_0}"


@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_get_intercept_step_zero_is_zero(solver_data, factory):
    """get_intercept(step=0) is the null-model intercept (y_mean after centering)."""
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(early_stop=False)
    intercept_0 = solver.get_intercept(step=0)
    assert isinstance(intercept_0, float)
    assert np.isfinite(intercept_0)


@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_beta_path_first_col_is_zero(solver_data, factory):
    """betaPath[:, 0] must be all-zeros (the initial null-model state)."""
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.execute_step(early_stop=False)
    path = solver.get_beta_path()
    assert np.allclose(path[:, 0], 0.0), (
        f"{factory.__name__}: betaPath[:, 0] is not zero: {path[:, 0]}"
    )


# ---------------------------------------------------------------------------
# Tie-breaking seed (reproducibility API)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("factory", STANDARD_SOLVER_FACTORIES,
                         ids=[f.__name__ for f in STANDARD_SOLVER_FACTORIES])
def test_set_tie_seed(solver_data, factory):
    """set_tie_seed must be exposed on every solver and not interfere with execution."""
    X, D, y, n, p = solver_data
    solver = factory(X, D, y)
    solver.set_tie_seed(42)
    solver.execute_step(2, True)
    assert solver.get_num_steps() > 0


# ---------------------------------------------------------------------------
# TENETAug diagnostics (regression: inherited getters must mirror the inner solver)
# ---------------------------------------------------------------------------

def test_tenet_aug_diagnostics_reflect_inner_solver(solver_data):
    """TENETAug historically returned empty diagnostics (get_rss() == [],
    get_num_steps() == 0) because its inherited base state was never populated."""
    X, D, y, n, p = solver_data
    solver = make_tenet_aug(X, D, y)
    solver.set_tie_seed(7)
    solver.execute_step(2, True)

    assert solver.get_num_steps() > 0
    rss = solver.get_rss()
    assert len(rss) == solver.get_num_steps() + 1
    assert rss[0] > rss[-1]
    assert len(solver.get_actives()) > 0
    assert len(solver.get_actions()) == solver.get_num_steps()
    assert solver.get_dummy_start_index() == p
    assert solver.is_connected()

    # Exactly T_stop dummies must have entered the active set
    active_dummies = [j for j in solver.get_actives() if j >= p]
    assert len(active_dummies) == 2


# ---------------------------------------------------------------------------
# Family getters
# ---------------------------------------------------------------------------

def test_tienet_group_getters(solver_data):
    X, D, y, n, p = solver_data
    groups = _groups_for(p)
    s = TSolverIENET(X, D, y, groups, TSolverOptions(lambda2=0.5))
    s.execute_step(3)
    assert s.get_lambda2() == pytest.approx(0.5)
    assert (np.asarray(s.get_groups()) == groups).all()
    assert s.get_num_groups() == len(np.unique(groups))
    assert s.get_num_steps() > 0
    del s   # a writer holds X and D until it is gone (in-place contract)


def test_tiknet_takes_a_dense_k(solver_data):
    X, D, y, n, p = solver_data
    K = _group_mean_k(p)
    s = TSolverTIKNET(X, D, y, K, TSolverOptions(lambda2=0.5))
    s.execute_step(3)
    assert s.get_lambda2() == pytest.approx(0.5)
    assert np.allclose(s.get_tikhonov_K().toarray(), K)
    assert s.get_num_steps() > 0
    del s   # a writer holds X and D until it is gone (in-place contract)
    with pytest.raises(ValueError):
        TSolverTIKNET(X, D, y, -np.eye(p), TSolverOptions(lambda2=0.5))


# ---------------------------------------------------------------------------
# A solver works on the caller's memory and never on a copy
# ---------------------------------------------------------------------------

def test_solver_refuses_an_array_it_cannot_share(solver_data):
    X, D, y, n, p = solver_data
    with pytest.raises(TypeError):
        TSolverLARS(np.ascontiguousarray(X), D, y)      # C order, the default layout of NumPy
    with pytest.raises(TypeError):
        TSolverLARS(X, np.ascontiguousarray(D), y)
    with pytest.raises(TypeError):
        TSolverLARS(X.astype(np.float32), D, y)         # another type
    # One explicit conversion, shared from there on.
    solver = TSolverLARS(np.asfortranarray(np.ascontiguousarray(X)), D, y)
    solver.execute_step(2, True)


# ---------------------------------------------------------------------------
# X and D that are not writable: readers take them, writers refuse them
# ---------------------------------------------------------------------------

def _unit_columns(M):
    M = M - M.mean(axis=0)
    return np.asfortranarray(M / np.linalg.norm(M, axis=0))


@pytest.fixture
def readonly_solver_data(solver_data, tmp_path):
    """Pre-scaled X and D in files that are opened read-only."""
    from trexselector.utils import AccessMode, MemoryMappedMatrix
    X, D, y, n, p = solver_data
    Xs, Ds, yc = _unit_columns(X), _unit_columns(D), y - y.mean()
    x_file, d_file = str(tmp_path / "X.bin"), str(tmp_path / "D.bin")
    MemoryMappedMatrix.from_array(Xs, x_file)
    MemoryMappedMatrix.from_array(Ds, d_file)
    X_view = MemoryMappedMatrix(x_file, n, p, AccessMode.READ_ONLY).to_numpy()
    D_view = MemoryMappedMatrix(d_file, n, D.shape[1], AccessMode.READ_ONLY).to_numpy()
    return Xs, Ds, yc, X_view, D_view


def test_reader_runs_on_readonly_views(readonly_solver_data):
    Xs, Ds, yc, X_view, D_view = readonly_solver_data
    reader = TSolverOptions(normalize=False, intercept=False)
    assert not X_view.flags.writeable and not D_view.flags.writeable

    ref = TSolverLARS(Xs.copy(order="F"), Ds.copy(order="F"), yc, reader)
    ref.execute_step(3, True)
    solver = TSolverLARS(X_view, D_view, yc, reader)
    solver.execute_step(3, True)
    np.testing.assert_array_equal(solver.get_beta(), ref.get_beta())

    # One of the two may be an ordinary writable array.
    mixed = TSolverLARS(X_view, Ds.copy(order="F"), yc, reader)
    mixed.execute_step(3, True)
    np.testing.assert_array_equal(mixed.get_beta(), ref.get_beta())

    # The files are as they were.
    np.testing.assert_array_equal(X_view, Xs)
    np.testing.assert_array_equal(D_view, Ds)


def test_writer_refuses_readonly_views(readonly_solver_data):
    Xs, Ds, yc, X_view, D_view = readonly_solver_data
    # The message names the way out.
    with pytest.raises(ValueError, match="X is not writable.*normalize=False and intercept=False"):
        TSolverLARS(X_view, D_view, yc, TSolverOptions())
    with pytest.raises(ValueError, match="not writable"):
        TSolverLARS(X_view, D_view, yc, TSolverOptions(normalize=False))
    with pytest.raises(ValueError, match="not writable"):
        TSolverLARS(X_view, D_view, yc, TSolverOptions(intercept=False))
    with pytest.raises(ValueError, match="D is not writable"):
        TSolverLARS(Xs.copy(order="F"), D_view, yc, TSolverOptions())
    np.testing.assert_array_equal(X_view, Xs)
    np.testing.assert_array_equal(D_view, Ds)


def test_every_solver_class_reads_readonly_views(readonly_solver_data):
    Xs, Ds, yc, X_view, D_view = readonly_solver_data
    p = Xs.shape[1]
    reader = TSolverOptions(normalize=False, intercept=False)
    ridge = TSolverOptions(normalize=False, intercept=False, lambda2=0.5)
    groups, K = _groups_for(p), _group_mean_k(p)
    solvers = [
        TSolverLASSO(X_view, D_view, yc, reader),
        TSolverStepwise(X_view, D_view, yc, reader),
        TSolverStagewise(X_view, D_view, yc, reader),
        TSolverENET(X_view, D_view, yc, ridge),
        TSolverENETAug(X_view, D_view, yc, ridge),
        TSolverIENET(X_view, D_view, yc, groups, ridge),
        TSolverIENETAug(X_view, D_view, yc, groups, ridge),
        TSolverTIKNET(X_view, D_view, yc, K, ridge),
        TSolverOMP(X_view, D_view, yc, reader),
        TSolverGP(X_view, D_view, yc, reader),
        TSolverACGP(X_view, D_view, yc, reader),
        TSolverMP(X_view, D_view, yc, reader),
        TSolverOOLS(X_view, D_view, yc, reader),
        TSolverNCGMP(X_view, D_view, yc, reader),
        TSolverAFS(X_view, D_view, yc, reader),
    ]
    for solver in solvers:
        solver.execute_step(2, True)
    np.testing.assert_array_equal(X_view, Xs)
    np.testing.assert_array_equal(D_view, Ds)


def test_tikhonov_validated_skips_the_check_of_the_matrix():
    """A Tikhonov solver trusts a matrix that the caller has checked."""
    assert TSolverOptions().tikhonov_validated is False
    rng = np.random.default_rng(71)
    n, p = 30, 6
    K = np.eye(p)
    K[0, 1] = 0.5                                     # not symmetric

    def data():
        return (np.asfortranarray(rng.standard_normal((n, p))), np.asfortranarray(rng.standard_normal((n, p))),
                rng.standard_normal(n))

    with pytest.raises(ValueError, match="not symmetric"):
        TSolverTIKNET(*data(), K, TSolverOptions(lambda2=1.0))
    TSolverTIKNET(*data(), K, TSolverOptions(lambda2=1.0, tikhonov_validated=True))


@pytest.mark.parametrize("tol", [0.0, -1e-6, float("nan"), float("inf")])
def test_the_tolerance_of_a_solver_is_positive_and_finite(solver_data, tol):
    X, D, y, n, p = solver_data
    with pytest.raises(ValueError, match="T-solver: tol must be positive and finite. Got: "):
        TSolverLARS(X, D, y, TSolverOptions(tol=tol))
    solver = TSolverLARS(X, D, y)
    # A built solver speaks under its tag
    with pytest.raises(ValueError, match="^TLARS: tol must be positive and finite. Got: "):
        solver.set_tolerance(tol)
    solver.set_tolerance(1e-9)


def test_a_nan_penalty_is_refused(solver_data):
    X, D, y, n, p = solver_data
    with pytest.raises(ValueError, match="lambda2"):
        TSolverENET(X, D, y, TSolverOptions(lambda2=float("nan")))
    with pytest.raises(ValueError, match="rho"):
        TSolverAFS(X, D, y, TSolverOptions(rho_afs=float("nan")))


def test_a_warning_of_a_solver_names_a_column_as_the_getter_does(warning_texts):
    """The two drop warnings name a column by its position in the merged index space, counted from 0, and say
    so, in the warning and in the record. get_dropped_indices() gives the same numbers."""
    rng = np.random.default_rng(9)
    n, p = 30, 6
    X = np.asfortranarray(rng.standard_normal((n, p)))
    X[:, 4] = 2.5                              # a constant column, which a normalizing solver drops
    X[:, 1] = X[:, 0]                          # a duplicate of the strongest predictor
    D = np.asfortranarray(rng.standard_normal((n, p)))
    y = 3.0 * X[:, 0] + rng.standard_normal(n)

    def run():
        solver = TSolverLARS(X, D, y)
        solver.execute_step(3)
        return solver

    solver, texts = warning_texts(run)
    dropped = list(solver.get_dropped_indices())
    assert 4 in dropped
    assert "TLARS: column 4 (0-based) has a variance below the tolerance and was dropped." in texts
    collinear = [t for t in texts if t.endswith(" (0-based) is collinear with the active set and was dropped.")]
    assert len(collinear) == 1
    number = int(collinear[0].removeprefix("TLARS: variable ").split(" ")[0])
    assert number in (0, 1) and number in dropped
    record = list(solver.get_warnings())
    assert "column 4 (0-based) has a variance below the tolerance and was dropped." in record
    assert collinear[0].removeprefix("TLARS: ") in record


def test_a_writer_refuses_a_step_after_restore_until_reconnect(solver_data):
    """After restore() gave X and D back, a step raises RuntimeError and the path stays readable. Negative steps
    other than -1 are refused by get_beta() and get_intercept(), which names itself."""
    X, D, y, n, p = solver_data
    X, D = X.copy(order="F"), D.copy(order="F")
    solver = TSolverLARS(X, D, y.copy())
    solver.execute_step(2, True)
    beta = solver.get_beta()
    with pytest.raises(IndexError, match="get_beta\\(\\): step must be in"):
        solver.get_beta(-2)
    with pytest.raises(IndexError, match="get_intercept\\(\\): step must be in"):
        solver.get_intercept(9999)
    solver.restore(X, D, y)
    with pytest.raises(RuntimeError, match="restore\\(\\) gave X and D back"):
        solver.execute_step(4, True)
    np.testing.assert_array_equal(solver.get_beta(), beta)


def test_restore_keeps_the_views_and_reconnect_lets_go_of_the_arrays_before(solver_data, tmp_path):
    """restore() of a reader moves no view, so a later load() reconnects to the arrays of the solver. A
    reconnect() holds the arrays it binds and lets go of the earlier ones: their file can be closed."""
    from trexselector.utils import MemoryMappedMatrix
    X, D, y, n, p = solver_data
    options = TSolverOptions(normalize=False, intercept=False)
    X1, D1 = X.copy(order="F"), D.copy(order="F")
    reader = TSolverLARS(X1, D1, y.copy(), options)
    reader.execute_step(3, True)
    path = str(tmp_path / "reader.bin")
    reader.save(path)
    X2, D2 = np.asfortranarray(X1 * 2.0), np.asfortranarray(D1 * 2.0)
    reader.restore(X2, D2, y)                  # a no-op for a reader
    reader.load(path)
    fresh = TSolverLARS(X1.copy(order="F"), D1.copy(order="F"), y.copy(), options)
    fresh.execute_step(4, True)
    reader.execute_step(4, True)
    np.testing.assert_array_equal(reader.get_actions(), fresh.get_actions())

    x_file, d_file = str(tmp_path / "X.bin"), str(tmp_path / "D.bin")
    mx, md = MemoryMappedMatrix.from_array(X1, x_file), MemoryMappedMatrix.from_array(D1, d_file)
    reader.reconnect(mx.to_numpy(), md.to_numpy())
    reader.reconnect(X1, D1)
    mx.close()                                 # the solver let go of the views of the files
    md.close()


def test_load_refuses_a_file_of_another_solver_class(solver_data, tmp_path):
    """A file names the class of its solver: a file of TSolverLARS is refused by a TSolverLASSO."""
    X, D, y, n, p = solver_data
    options = TSolverOptions(normalize=False, intercept=False)
    lars = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y.copy(), options)
    lars.execute_step(3, True)
    path = str(tmp_path / "lars.bin")
    lars.save(path)
    lasso = TSolverLASSO(X.copy(order="F"), D.copy(order="F"), y.copy(), options)
    with pytest.raises(RuntimeError, match="the file holds a 'TSolverLARS' and not a 'TSolverLASSO'"):
        lasso.load(path)
