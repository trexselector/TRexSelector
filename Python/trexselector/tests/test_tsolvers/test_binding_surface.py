"""Functional tests for the solver binding surface added in 0.2.0.

Covers: TSolverIENETAug, the TENETAug constructor extensions
(scaling_mode / use_lars_inner) and its save/load, TENET.get_alpha,
the solver-level TSolverScalingMode enum, set_tolerance, and the
active-predictor/dummy index getters.
"""
import os

import numpy as np
import pytest

from trexselector.tsolvers.ad import TSolverScalingMode, TSolverOptions
from trexselector.tsolvers.ad.lars_based import (
    TSolverLARS,
    TSolverENET,
    TSolverENETAug,
    TSolverIENETAug,
)
from trexselector.tsolvers.ad.omp_based import TSolverOMP


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    n, p = 60, 10
    X = np.asfortranarray(rng.standard_normal((n, p)))
    # One group-aligned dummy layer (TIENETAug requires D.cols() % p == 0)
    D = np.asfortranarray(rng.standard_normal((n, p)))
    y = np.asfortranarray(
        X[:, 0] * 3.0 - X[:, 1] * 2.0 + rng.standard_normal(n) * 0.5
    )
    return X, D, y


def test_scaling_mode_enum_and_ctor_arg(data):
    X, D, y = data
    s_l2 = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y.copy(order="F"),
                        TSolverOptions(scaling_mode=TSolverScalingMode.L2))
    s_z = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y.copy(order="F"),
                       TSolverOptions(scaling_mode=TSolverScalingMode.ZSCORE))
    s_l2.execute_step(2)
    s_z.execute_step(2)
    # Different scaling conventions must both run; coefficient paths are
    # reported on the original scale and generally differ in later digits.
    assert s_l2.get_num_steps() > 0
    assert s_z.get_num_steps() > 0


def test_set_tolerance_and_active_index_getters(data):
    X, D, y = data
    s = TSolverLARS(X, D, y)
    s.set_tolerance(1e-12)
    s.execute_step(2)

    predictors = s.get_active_predictor_indices()
    dummies = s.get_active_dummy_indices()
    dummy_start = s.get_dummy_start_index()

    assert all(idx < dummy_start for idx in predictors)
    assert all(idx >= dummy_start for idx in dummies)
    assert len(predictors) + len(dummies) == s.get_num_actives()


def test_tenet_get_alpha(data):
    X, D, y = data
    t = TSolverENET(X, D, y, TSolverOptions(lambda2=0.5))
    # Before the path runs there is no lambda1 yet -> alpha defaults to 1.0
    assert t.get_alpha() == pytest.approx(1.0)
    t.execute_step(2)
    # With lambda2 > 0 and a fitted path, alpha = l1 / (l1 + l2) < 1
    alpha = t.get_alpha()
    assert 0.0 <= alpha < 1.0


def test_tenet_aug_ctor_extensions_and_save_load(tmp_path, data):
    X, D, y = data
    ta = TSolverENETAug(X, D, y, TSolverOptions(lambda2=0.5, scaling_mode=TSolverScalingMode.L2,
                                                tenet_aug_use_lars=True))
    ta.execute_step(2)
    assert ta.get_num_steps() > 0

    filename = os.path.join(tmp_path, "tenet_aug.bin")
    ta.save(filename)
    ta2 = TSolverENETAug(X, D, y, TSolverOptions(lambda2=0.5))
    ta2.load(filename)
    assert np.allclose(ta.get_beta_path(), ta2.get_beta_path())


def test_tienet_aug_solver(tmp_path, data):
    X, D, y = data
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int32)

    ti = TSolverIENETAug(X, D, y, groups, TSolverOptions(lambda2=0.5))
    ti.execute_step(2)

    assert ti.solver_type_to_string() == "TIENETAug"
    assert ti.get_num_groups() == 5
    assert ti.get_lambda2() == pytest.approx(0.5)
    assert (ti.get_groups() == groups).all()
    assert ti.get_num_steps() > 0

    filename = os.path.join(tmp_path, "tienet_aug.bin")
    ti.save(filename)
    ti2 = TSolverIENETAug(X, D, y, groups, TSolverOptions(lambda2=0.5))
    ti2.load(filename)
    assert np.allclose(ti.get_beta_path(), ti2.get_beta_path())


def test_tienet_aug_rejects_misaligned_dummies(data):
    X, _, y = data
    rng = np.random.default_rng(7)
    D_bad = np.asfortranarray(rng.standard_normal((X.shape[0], 5)))
    groups = np.zeros(X.shape[1], dtype=np.int32)
    with pytest.raises(ValueError):
        TSolverIENETAug(X, D_bad, y, groups, TSolverOptions(lambda2=0.5))


def test_eval_counts_and_f1():
    from trexselector import metrics
    assert metrics.true_positives([0, 1, 5], [0, 1, 2]) == 2
    assert metrics.false_positives([0, 1, 5], [0, 1, 2]) == 1
    assert metrics.false_negatives([0, 1, 5], [0, 1, 2]) == 1
    assert metrics.f1_score(0.5, 0.5) == pytest.approx(0.5)
    assert metrics.f1_score(0.0, 0.0) == 0.0


def test_from_array_writes_a_design_into_a_file(tmp_path, data):
    from trexselector.utils import MemoryMappedMatrix

    X, _, _ = data
    filename = os.path.join(tmp_path, "x.bin")
    MemoryMappedMatrix.from_array(X, filename).close()
    assert os.path.getsize(filename) == X.shape[0] * X.shape[1] * 8


# ---------------------------------------------------------------------------
# set_exchangeable_tie (greedy solvers)
# ---------------------------------------------------------------------------

def _clustered_data(seed=3):
    """Design with a tight correlated cluster so the tie set is non-trivial."""
    rng = np.random.default_rng(seed)
    n, p = 80, 8
    base = rng.standard_normal(n)
    X = np.empty((n, p))
    for j in range(4):  # cluster: rho ~ 0.95
        X[:, j] = base + 0.3 * rng.standard_normal(n)
    X[:, 4:] = rng.standard_normal((n, p - 4))
    D = rng.standard_normal((n, p))
    y = base * 3.0 + rng.standard_normal(n) * 0.5
    return (np.asfortranarray(X), np.asfortranarray(D),
            np.asfortranarray(y))


@pytest.mark.parametrize("make_solver", [
    lambda X, D, y: __import__("trexselector").tsolvers.ad.omp_based.TSolverOMP(X, D, y),
    lambda X, D, y: __import__("trexselector").tsolvers.ad.afs_based.TSolverAFS(X, D, y),
])
def test_set_exchangeable_tie_reproducible(make_solver):
    X, D, y = _clustered_data()

    def run(alpha, seed):
        s = make_solver(X.copy(order="F"), D.copy(order="F"), y.copy(order="F"))
        s.set_exchangeable_tie(alpha, 0.5)
        s.set_tie_seed(seed)
        s.execute_step(0, True)
        return [a for step in s.get_actions() for a in step]

    # Same seed + same alpha => identical path (RNG-driven but reproducible).
    assert run(0.25, 123) == run(0.25, 123)
    # alpha <= 0 is a no-op: matches a run that never enables the feature.
    s_ref = make_solver(X.copy(order="F"), D.copy(order="F"), y.copy(order="F"))
    s_ref.execute_step(0, True)
    ref = [a for step in s_ref.get_actions() for a in step]
    assert run(0.0, 123) == ref


_GREEDY = [
    ("omp_based", "TSolverOMP", {}),
    ("omp_based", "TSolverOOLS", {}),
    ("omp_based", "TSolverGP", {}),
    ("omp_based", "TSolverACGP", {}),
    ("omp_based", "TSolverMP", {}),
    ("omp_based", "TSolverNCGMP", {}),
    ("omp_based", "TSolverNCGMP", {"ncgmp_variant": 1}),
    ("afs_based", "TSolverAFS", {}),
]


@pytest.mark.parametrize("module, name, extra", _GREEDY)
def test_every_greedy_solver_draws_its_first_pick_from_the_tie_set(module, name, extra):
    """The band off gives one first pick, the band on draws it from the cluster (columns 0 to 3)."""
    import trexselector
    solver_class = getattr(getattr(trexselector.tsolvers.ad, module), name)
    X, D, y = _clustered_data()

    def first_pick(alpha, seed):
        options = TSolverOptions(exch_tie_alpha=alpha, tie_seed=seed)
        for field, value in extra.items():
            setattr(options, field, type(getattr(options, field))(value))
        s = solver_class(X.copy(order="F"), D.copy(order="F"), y.copy(order="F"), options)
        s.execute_step(1, True)
        return abs(s.get_actions()[0][0]) - 1

    seeds = range(1, 25)
    off = [first_pick(0.0, seed) for seed in seeds]
    # A band this wide holds every column that correlates with the top one
    on = [first_pick(1e6, seed) for seed in seeds]
    assert off[0] < 4 and len(set(off)) == 1
    assert all(pick < 4 for pick in on)
    assert len(set(on)) >= 2
    assert first_pick(1e6, 5) == first_pick(1e6, 5)


def test_solver_options_keywords_and_fields(data):
    """TSolverOptions: keyword constructor, unknown keywords rejected, fields round-trip,
    and the options reach the solver."""
    X, D, y = data
    o = TSolverOptions(lambda2=0.25, normalize=False, tol=1e-9, tie_seed=7)
    assert o.lambda2 == 0.25 and o.normalize is False and o.intercept is True
    assert o.tol == 1e-9 and o.tie_seed == 7
    o.exch_tie_alpha = 0.25
    assert o.exch_tie_alpha == 0.25
    with pytest.raises(TypeError):
        TSolverOptions(lambda_2=0.25)
    t = TSolverENET(X, D, y, o)
    t.execute_step(2)
    assert t.get_num_steps() > 0
    assert TSolverOptions().precentered is False
    assert TSolverOptions().tie_seed == 0  # fixed default: reproducible tie-breaking
    assert TSolverOptions(precentered=True).precentered is True


def _exactly_centered_integers(rng, n, p):
    """Integer columns with exactly zero sums: a solver's own centering is a bitwise no-op."""
    M = rng.integers(-6, 7, size=(n - 1, p)).astype(float)
    return np.asfortranarray(np.vstack([M, -M.sum(axis=0)]))


def test_precentered_counts_intercept_like_intercept():
    """precentered: a reader on caller-centered data counts the intercept like
    intercept=True (same path, DoF and Cp) and caps the active set at n - 1."""
    rng = np.random.default_rng(7)
    n = 20
    X = _exactly_centered_integers(rng, n, 30)
    D = _exactly_centered_integers(rng, n, 30)
    y = np.asfortranarray(X[:, 1] * 3.0 - X[:, 4] * 2.0 + _exactly_centered_integers(rng, n, 1)[:, 0])

    fitted = TSolverOMP(X.copy(order="F"), D.copy(order="F"), y.copy(),
                         TSolverOptions(normalize=False, intercept=True, tie_seed=7))
    reader = TSolverOMP(X, D, y,
                         TSolverOptions(normalize=False, intercept=False, precentered=True, tie_seed=7))
    fitted.execute_step(30, True)
    reader.execute_step(30, True)

    assert reader.get_actions() == fitted.get_actions()
    assert list(reader.get_dof()) == list(fitted.get_dof())
    np.testing.assert_array_equal(np.asarray(reader.get_cp()), np.asarray(fitted.get_cp()))
    assert reader.get_dof()[0] == 1
    assert reader.get_num_actives() <= n - 1


def test_n_threads_option_and_setters():
    """n_threads is the solver's own thread budget (default 1, at least 1); the path
    is bitwise independent of it, and values below 1 are rejected."""
    from trexselector.tsolvers.ad.lars_based import TSolverLARS

    rng = np.random.default_rng(5)
    n, p, num_dummies = 400, 1500, 1500          # 1.2 million entries per pass
    X = np.asfortranarray(rng.standard_normal((n, p)))
    D = np.asfortranarray(rng.standard_normal((n, num_dummies)))
    y = X[:, :5] @ np.array([3.0, -2.0, 2.0, -3.0, 2.5]) + rng.standard_normal(n)
    assert TSolverOptions().n_threads == 1

    def run(n_threads):
        s = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y.copy(),
                         TSolverOptions(n_threads=n_threads))
        s.execute_step(4, True)
        return s.get_num_threads(), s.get_actions(), s.get_beta_path()

    t1, a1, b1 = run(1)
    t4, a4, b4 = run(4)
    assert (t1, t4) == (1, 4)
    assert a4 == a1
    assert np.array_equal(b4, b1)

    with pytest.raises(ValueError):
        TSolverLARS(X.copy(order="F"), D.copy(order="F"), y.copy(), TSolverOptions(n_threads=0))
    s = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y.copy(), TSolverOptions(n_threads=3))
    assert s.get_num_threads() == 3
    s.set_num_threads(2)
    assert s.get_num_threads() == 2
    with pytest.raises(ValueError):
        s.set_num_threads(-1)
    with pytest.raises(ValueError):
        s.set_num_threads(0)


def test_reconnect_refuses_a_writer_and_changes_no_matrix(data):
    X, D, y = data
    X0, D0 = X.copy(order="F"), D.copy(order="F")
    X2, D2 = X.copy(order="F"), D.copy(order="F")
    writer = TSolverLARS(X, D, y)  # normalize and intercept on: a writer
    with pytest.raises(RuntimeError, match="restore"):
        writer.reconnect(X2, D2)
    del writer
    # The writer gave its own matrices back, and the new ones were never touched
    np.testing.assert_allclose(X, X0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(D, D0, rtol=0, atol=1e-12)
    assert np.array_equal(X2, X0)
    assert np.array_equal(D2, D0)


def test_reconnect_of_a_reader(data):
    X, D, y = data
    X2, D2 = X.copy(order="F"), D.copy(order="F")
    reader = TSolverLARS(X, D, y, TSolverOptions(normalize=False, intercept=False))
    reader.reconnect(X2, D2)
    reader.execute_step(2)
    assert reader.get_num_steps() > 0


def test_holds_preprocessed_until_restore(data):
    X, D, y = data
    writer = TSolverLARS(X, D, y)  # normalize and intercept on: a writer
    assert writer.holds_preprocessed()
    writer.restore(X, D, y)
    assert not writer.holds_preprocessed()
    reader = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y,
                         TSolverOptions(normalize=False, intercept=False))
    assert not reader.holds_preprocessed()
