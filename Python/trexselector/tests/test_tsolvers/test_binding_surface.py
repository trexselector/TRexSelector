"""Functional tests for the solver binding surface added in 0.2.0.

Covers: TSolverIENETAug, the TENETAug constructor extensions
(scaling_mode / use_lars_inner) and its save/load, TENET.get_alpha,
the solver-level TSolverScalingMode enum, set_tolerance, and the
active-predictor/dummy index getters.
"""
import gc
import os
import re

import numpy as np
import pytest

from trexselector.tsolvers.ad import TSolverScalingMode, TSolverOptions
from trexselector.tsolvers.ad.lars_based import (
    TSolverLARS,
    TSolverLASSO,
    TSolverStepwise,
    TSolverStagewise,
    TSolverENET,
    TSolverENETAug,
    TSolverIENET,
    TSolverIENETAug,
    TSolverTIKNET,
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


def test_precentered_counts_intercept_like_intercept(warning_texts):
    """precentered: a reader on caller-centered data counts the intercept like
    intercept=True (same path, DoF and Cp) and caps the active set at n - 1."""
    rng = np.random.default_rng(7)
    n = 20
    X = _exactly_centered_integers(rng, n, 30)
    D = _exactly_centered_integers(rng, n, 30)
    y = np.asfortranarray(X[:, 1] * 3.0 - X[:, 4] * 2.0 + _exactly_centered_integers(rng, n, 1)[:, 0])

    fitted, texts = warning_texts(lambda: TSolverOMP(X.copy(order="F"), D.copy(order="F"), y.copy(),
                                                     TSolverOptions(normalize=False, intercept=True, tie_seed=7)))
    # The writer centers columns that are centered already, and says so for X and D
    assert len(texts) == 2
    assert all(re.match(r"TOMP: the input matrix [XD] was already centered", t) for t in texts)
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
    # The setter of a built solver speaks under its tag
    with pytest.raises(ValueError, match="^TLARS: n_threads must be >= 1. Got: -1$"):
        s.set_num_threads(-1)
    with pytest.raises(ValueError, match="^TLARS: n_threads must be >= 1. Got: 0$"):
        s.set_num_threads(0)
    assert s.get_num_threads() == 2


def test_reconnect_refuses_a_writer_and_changes_no_matrix(data):
    X, D, y = data
    X0, D0 = X.copy(order="F"), D.copy(order="F")
    X2, D2 = X.copy(order="F"), D.copy(order="F")
    writer = TSolverLARS(X, D, y)  # normalize and intercept on: a writer
    with pytest.raises(ValueError, match="restore"):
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
    # The response fixes n: other rows are refused
    with pytest.raises(ValueError, match="of the saved"):
        reader.reconnect(np.asfortranarray(X2[:30]), np.asfortranarray(D2[:30]))
    reader.execute_step(4)
    assert reader.get_num_steps() > 2


def test_holds_preprocessed_until_restore(data):
    X, D, y = data
    writer = TSolverLARS(X, D, y)  # normalize and intercept on: a writer
    assert writer.holds_preprocessed()
    writer.restore(X, D, y)
    assert not writer.holds_preprocessed()
    reader = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y,
                         TSolverOptions(normalize=False, intercept=False))
    assert not reader.holds_preprocessed()


# ---------------------------------------------------------------------------
# load() into a built solver
# ---------------------------------------------------------------------------

_LOAD_GROUPS = np.repeat(np.arange(4, dtype=np.int32), 2)


def _raw_data(seed, n=50, p=8):
    """Columns with unequal means and spreads, so that a writer changes every entry."""
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.normal(3.0, 2.0, size=(n, p)) + np.arange(p))
    D = np.asfortranarray(rng.normal(-1.0, 1.5, size=(n, p)))
    y = np.asfortranarray(2.0 * X[:, 0] - X[:, 1] + rng.standard_normal(n))
    return X, D, y


_WRITERS = [
    ("TSolverLARS", lambda X, D, y: TSolverLARS(X, D, y)),
    ("TSolverENET", lambda X, D, y: TSolverENET(X, D, y, TSolverOptions(lambda2=0.5))),
    ("TSolverIENET", lambda X, D, y: TSolverIENET(X, D, y, _LOAD_GROUPS, TSolverOptions(lambda2=0.5))),
]


def _expect_same_path(a, b):
    assert a.get_num_steps() == b.get_num_steps()
    assert a.get_actions() == b.get_actions()
    assert np.array_equal(a.get_beta_path(), b.get_beta_path())
    assert a.get_lambda() == b.get_lambda()
    assert a.get_rss() == b.get_rss()


@pytest.mark.parametrize("make", [w[1] for w in _WRITERS], ids=[w[0] for w in _WRITERS])
def test_writer_load_continues_as_the_saver(tmp_path, make):
    """A writer on the same data takes the saved state, keeps its duty to write back and
    continues to the bit as the saver does in memory."""
    X0, D0, y = _raw_data(7)
    filename = os.path.join(tmp_path, "saved.bin")
    X1, D1 = X0.copy(order="F"), D0.copy(order="F")
    saver = make(X1, D1, y)
    saver.execute_step(2)
    saver.save(filename)

    X2, D2 = X0.copy(order="F"), D0.copy(order="F")
    loader = make(X2, D2, y)
    loader.load(filename)
    assert loader.holds_preprocessed()
    _expect_same_path(loader, saver)

    saver.execute_step(4)
    loader.execute_step(4)
    assert loader.get_num_steps() > 2
    _expect_same_path(loader, saver)

    # The writer gives its arrays back intact
    del loader
    gc.collect()
    np.testing.assert_allclose(X2, X0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(D2, D0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("make", [w[1] for w in _WRITERS], ids=[w[0] for w in _WRITERS])
def test_damaged_file_is_refused_with_the_solver_and_the_file(tmp_path, make):
    """A cut file is refused before anything is allocated or changed, and the error names the
    solver and the file."""
    X0, D0, y = _raw_data(7)
    filename = os.path.join(tmp_path, "saved.bin")
    saver = make(X0.copy(order="F"), D0.copy(order="F"), y)
    saver.execute_step(2)
    saver.save(filename)
    with open(filename, "rb") as f:
        data = f.read()
    cut = os.path.join(tmp_path, "cut.bin")
    with open(cut, "wb") as f:
        f.write(data[: len(data) // 2])
    loader = make(X0.copy(order="F"), D0.copy(order="F"), y)
    loader.execute_step(1)
    path = loader.get_beta_path()
    with pytest.raises(RuntimeError, match=re.escape(f"load() of '{cut}': the file is damaged")):
        loader.load(cut)
    assert np.array_equal(loader.get_beta_path(), path)


@pytest.mark.parametrize("make", [w[1] for w in _WRITERS], ids=[w[0] for w in _WRITERS])
def test_writer_load_refuses_other_data_and_changes_nothing(tmp_path, make):
    X0, D0, y = _raw_data(7)
    filename = os.path.join(tmp_path, "saved.bin")
    saver = make(X0.copy(order="F"), D0.copy(order="F"), y)
    saver.execute_step(2)
    saver.save(filename)
    del saver
    gc.collect()

    Xb0, Db0, _ = _raw_data(8)
    Xb, Db = Xb0.copy(order="F"), Db0.copy(order="F")
    other = make(Xb, Db, y)
    other.execute_step(1)
    path = other.get_beta_path()
    with pytest.raises(RuntimeError, match="built on other data or with other options"):
        other.load(filename)
    assert np.array_equal(other.get_beta_path(), path)
    assert other.holds_preprocessed()
    del other
    gc.collect()
    np.testing.assert_allclose(Xb, Xb0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(Db, Db0, rtol=0, atol=1e-12)


_AUGMENTED = [
    ("TSolverENETAug", lambda X, D, y, groups, o: TSolverENETAug(X, D, y, o)),
    ("TSolverIENETAug", lambda X, D, y, groups, o: TSolverIENETAug(X, D, y, groups, o)),
]


@pytest.mark.parametrize("use_lars", [False, True])
@pytest.mark.parametrize("make", [a[1] for a in _AUGMENTED], ids=[a[0] for a in _AUGMENTED])
def test_augmented_load_at_lambda2_zero(tmp_path, make, use_lars):
    """At lambda2 = 0 the inner solver preprocesses the copies of the augmented solver in place. A
    built solver loads a state as the saver continues it, also one of another n, and refuses another
    number of predictors before any change."""
    options = TSolverOptions(lambda2=0.0, tenet_aug_use_lars=use_lars)
    X0, D0, y = _raw_data(7)
    filename = os.path.join(tmp_path, "saved.bin")
    saver = make(X0.copy(order="F"), D0.copy(order="F"), y, _LOAD_GROUPS, options)
    saver.execute_step(2)
    saver.save(filename)
    loader = make(X0.copy(order="F"), D0.copy(order="F"), y, _LOAD_GROUPS, options)
    loader.execute_step(1)
    loader.load(filename)
    _expect_same_path(loader, saver)
    saver.execute_step(4)
    loader.execute_step(4)
    _expect_same_path(loader, saver)

    # Another n
    Xn, Dn, yn = _raw_data(9, n=70)
    other_n = make(Xn, Dn, yn, _LOAD_GROUPS, options)
    other_n.execute_step(2)
    other_n.save(filename)
    loader.load(filename)
    _expect_same_path(loader, other_n)

    # Another p: refused, and the state stays
    Xp, Dp, yp = _raw_data(10, p=6)
    other_p = make(Xp, Dp, yp, np.repeat(np.arange(3, dtype=np.int32), 2), options)
    other_p.execute_step(2)
    other_p.save(filename)
    path = loader.get_beta_path()
    with pytest.raises(ValueError, match="of the saved"):
        loader.load(filename)
    assert np.array_equal(loader.get_beta_path(), path)


_READER = TSolverOptions(normalize=False, intercept=False)


@pytest.mark.parametrize("writer", [True, False], ids=["writer", "reader"])
def test_failed_load_changes_nothing(tmp_path, writer):
    """A file cut short raises, and the path, the duty to write back and the arrays stay."""
    options = TSolverOptions() if writer else _READER
    X0, D0, y = _raw_data(7)
    filename = os.path.join(tmp_path, "saved.bin")
    saver = TSolverLARS(X0.copy(order="F"), D0.copy(order="F"), y, options)
    saver.execute_step(2)
    saver.save(filename)
    with open(filename, "rb") as fh:
        data = fh.read()

    X1, D1 = X0.copy(order="F"), D0.copy(order="F")
    solver = TSolverLARS(X1, D1, y, options)
    solver.execute_step(1)
    twin = TSolverLARS(X0.copy(order="F"), D0.copy(order="F"), y, options)
    twin.execute_step(1)
    path = solver.get_beta_path()
    cut = os.path.join(tmp_path, "cut.bin")
    for keep in (len(data) * 3 // 10, len(data) // 2, len(data) * 9 // 10):
        with open(cut, "wb") as fh:
            fh.write(data[:keep])
        with pytest.raises(RuntimeError):
            solver.load(cut)
        assert np.array_equal(solver.get_beta_path(), path)
        assert solver.holds_preprocessed() == writer

    # The solver continues as its twin and gives its arrays back intact
    solver.execute_step(4)
    twin.execute_step(4)
    _expect_same_path(solver, twin)
    del solver
    gc.collect()
    np.testing.assert_allclose(X1, X0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(D1, D0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("n", [70, 30])
def test_reader_load_refuses_another_n(tmp_path, n):
    """The saved response fixes n, so a reader refuses a state of another n and keeps its path."""
    filename = os.path.join(tmp_path, "saved.bin")
    Xn, Dn, yn = _raw_data(9, n=n)
    other = TSolverLARS(Xn, Dn, yn, _READER)
    other.execute_step(2)
    other.save(filename)
    X0, D0, y = _raw_data(7)
    solver = TSolverLARS(X0, D0, y, _READER)
    solver.execute_step(1)
    path = solver.get_beta_path()
    with pytest.raises(ValueError, match="of the saved"):
        solver.load(filename)
    assert np.array_equal(solver.get_beta_path(), path)


_BUDGET = [
    ("TSolverLARS-writer", lambda X, D, y: TSolverLARS(X, D, y)),
    ("TSolverLARS-reader", lambda X, D, y: TSolverLARS(X, D, y, _READER)),
    ("TSolverENETAug", lambda X, D, y: TSolverENETAug(X, D, y, TSolverOptions(lambda2=0.0))),
    ("TSolverIENETAug", lambda X, D, y: TSolverIENETAug(X, D, y, _LOAD_GROUPS, TSolverOptions(lambda2=0.0))),
]


@pytest.mark.parametrize("make", [b[1] for b in _BUDGET], ids=[b[0] for b in _BUDGET])
def test_load_keeps_the_thread_budget(tmp_path, make):
    """load() takes the state in place, as in R and C++, so the budget set on the solver stays."""
    X0, D0, y = _raw_data(7)
    filename = os.path.join(tmp_path, "saved.bin")
    saver = make(X0.copy(order="F"), D0.copy(order="F"), y)
    saver.execute_step(2)
    saver.save(filename)
    solver = make(X0.copy(order="F"), D0.copy(order="F"), y)
    solver.set_num_threads(2)
    solver.load(filename)
    assert solver.get_num_threads() == 2
    saver.set_num_threads(2)
    saver.execute_step(4)
    solver.execute_step(4)
    _expect_same_path(solver, saver)


# ---------------------------------------------------------------------------
# Path statistics of the elastic-net pairs
# ---------------------------------------------------------------------------

_PAIRS = [
    ("EN", lambda X, D, y, o: TSolverENET(X, D, y, o), lambda X, D, y, o: TSolverENETAug(X, D, y, o)),
    ("IEN", lambda X, D, y, o: TSolverIENET(X, D, y, _LOAD_GROUPS, o),
     lambda X, D, y, o: TSolverIENETAug(X, D, y, _LOAD_GROUPS, o)),
]


@pytest.mark.parametrize("lambda2", [0.0, 0.5, 5.0])
@pytest.mark.parametrize("pair", _PAIRS, ids=[p[0] for p in _PAIRS])
def test_augmented_statistics_count_the_data_rows(tmp_path, pair, lambda2):
    """RSS, R^2, DoF, Cp and the residuals of an augmented solver count the data rows as those of its pathwise
    twin do, also after a continuation and after a load, which rebuilds them from the inner solver."""
    _, make_path, make_aug = pair
    options = TSolverOptions(lambda2=lambda2)
    X0, D0, y = _raw_data(7)
    path = make_path(X0.copy(order="F"), D0.copy(order="F"), y, options)
    aug = make_aug(X0.copy(order="F"), D0.copy(order="F"), y, options)
    filename = os.path.join(tmp_path, "aug.bin")
    for T in (2, 4):
        path.execute_step(T)
        aug.execute_step(T)
        assert aug.get_num_steps() == path.get_num_steps()
        np.testing.assert_allclose(aug.get_rss(), path.get_rss(), rtol=1e-9, atol=1e-12 * path.get_rss()[0])
        np.testing.assert_allclose(aug.get_r2(), path.get_r2(), rtol=0, atol=1e-9)
        assert aug.get_dof() == path.get_dof()
        np.testing.assert_allclose(aug.get_cp(), path.get_cp(), rtol=1e-9, atol=1e-9)
        # n values on both sides, equal, with the sum of squares of the last RSS
        for solver in (path, aug):
            r = solver.get_residuals()
            assert r.shape == (y.shape[0],)
            np.testing.assert_allclose(r @ r, solver.get_rss()[-1], rtol=1e-9, atol=1e-12 * path.get_rss()[0])
        np.testing.assert_allclose(aug.get_residuals(), path.get_residuals(), rtol=0,
                                   atol=1e-9 * np.sqrt(path.get_rss()[0]))
    assert aug.get_r2()[0] == 0.0
    aug.save(filename)
    loaded = make_aug(X0.copy(order="F"), D0.copy(order="F"), y, options)
    loaded.load(filename)
    assert loaded.get_rss() == aug.get_rss()
    assert loaded.get_r2() == aug.get_r2()
    np.testing.assert_array_equal(loaded.get_residuals(), aug.get_residuals())


@pytest.mark.parametrize("lambda2", [0.0, 0.5])
@pytest.mark.parametrize("pair", _PAIRS, ids=[p[0] for p in _PAIRS])
def test_augmented_solvers_skip_the_already_preprocessed_warning(pair, lambda2, warning_texts):
    """On centered X and D with intercept=True (the inputs of T-Rex+GVS) the pathwise twin preprocesses the arrays
    in place and warns once for X and once for D, while the augmented solver works on its own copies and logs no
    such warning."""
    _, make_path, make_aug = pair
    options = TSolverOptions(lambda2=lambda2, normalize=False, intercept=True)
    X0, D0, y = _raw_data(7)
    Xc = np.asfortranarray(X0 - X0.mean(axis=0))
    Dc = np.asfortranarray(D0 - D0.mean(axis=0))
    path, texts = warning_texts(lambda: make_path(Xc.copy(order="F"), Dc.copy(order="F"), y, options))
    assert sum("was already centered" in w for w in path.get_warnings()) == 2
    # The same two warnings come as Python warnings, with the tag of the solver in front
    prefix = r"TI?ENET: "
    assert all(re.match(prefix, t) for t in texts)
    assert [re.sub(prefix, "", t) for t in texts] == list(path.get_warnings())
    aug, aug_texts = warning_texts(lambda: make_aug(Xc.copy(order="F"), Dc.copy(order="F"), y, options))
    _, step_texts = warning_texts(lambda: aug.execute_step(3))
    assert not any("already" in w for w in aug.get_warnings())
    assert aug_texts == [] and step_texts == []


# ---------------------------------------------------------------------------
# The text of the tie-break engine in a saved file
# ---------------------------------------------------------------------------

def _foreign_engine_texts(data):
    """The bytes of an archive with its engine text (digits and blanks behind an 8-byte length, 624 or 625 words)
    one word longer and one word shorter: the forms that another standard library writes."""
    for i in range(8, len(data)):
        if not 0x30 <= data[i] <= 0x39:
            continue
        length = int.from_bytes(data[i - 8:i], "little")
        if not 2 * 624 - 1 <= length <= min(11 * 626, len(data) - i):
            continue
        text = data[i:i + length]
        if text.strip(b"0123456789 "):
            continue
        return [data[:i - 8] + len(new).to_bytes(8, "little") + new + data[i + length:]
                for new in (text + b" 624", text[:text.rfind(b" ")])]
    return []


_ENGINE = [
    ("TSolverLARS-writer", lambda X, D, y: TSolverLARS(X, D, y)),
    ("TSolverLARS-reader", lambda X, D, y: TSolverLARS(X, D, y, _READER)),
    ("TSolverENETAug", lambda X, D, y: TSolverENETAug(X, D, y, TSolverOptions(lambda2=0.5))),
    ("TSolverIENETAug", lambda X, D, y: TSolverIENETAug(X, D, y, _LOAD_GROUPS, TSolverOptions(lambda2=0.5))),
]


@pytest.mark.parametrize("make", [e[1] for e in _ENGINE], ids=[e[0] for e in _ENGINE])
def test_load_refuses_the_engine_text_of_another_standard_library(tmp_path, make):
    """A file whose engine text has the form of another standard library raises RuntimeError, and the solver
    keeps its path, its duty to write back and its arrays; the file as saved loads."""
    X0, D0, y = _raw_data(7)
    filename = os.path.join(tmp_path, "saved.bin")
    bad = os.path.join(tmp_path, "bad.bin")
    saver = make(X0.copy(order="F"), D0.copy(order="F"), y)
    saver.execute_step(3)
    saver.save(filename)
    with open(filename, "rb") as fh:
        variants = _foreign_engine_texts(fh.read())
    assert len(variants) == 2, "no engine text in the file"

    X1, D1 = X0.copy(order="F"), D0.copy(order="F")
    solver = make(X1, D1, y)
    solver.execute_step(2)
    twin = make(X0.copy(order="F"), D0.copy(order="F"), y)
    twin.execute_step(2)
    path = solver.get_beta_path()
    holds = solver.holds_preprocessed()
    for content in variants:
        with open(bad, "wb") as fh:
            fh.write(content)
        with pytest.raises(RuntimeError, match="standard library"):
            solver.load(bad)
        assert np.array_equal(solver.get_beta_path(), path)
        assert solver.holds_preprocessed() == holds
    solver.execute_step(4)
    twin.execute_step(4)
    _expect_same_path(solver, twin)

    solver.load(filename)
    _expect_same_path(solver, saver)
    del solver
    gc.collect()
    np.testing.assert_allclose(X1, X0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(D1, D0, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# The surface of the T-solvers against C++ and R
# ---------------------------------------------------------------------------

def _reader(**fields):
    """Options of a solver that never writes X or D, so two solvers see the same bits."""
    return TSolverOptions(normalize=False, intercept=False, **fields)


def _correlated_data(seed, n=60, p=10, rho=0.6):
    """Predictors that share a common part, so the full path of a LASSO-type solver removes variables."""
    rng = np.random.default_rng(seed)
    X = np.sqrt(1.0 - rho) * rng.standard_normal((n, p)) + np.sqrt(rho) * rng.standard_normal((n, 1))
    D = rng.standard_normal((n, p))
    y = X[:, 0] * 3.0 - X[:, 1] * 2.0 + rng.standard_normal(n) * 0.5
    return np.asfortranarray(X), np.asfortranarray(D), y


_PAIRS = np.repeat(np.arange(5, dtype=np.int32), 2)
_PAIR_MEAN_K = np.kron(np.eye(5), np.full((2, 2), 0.5))


def test_execute_step_takes_a_count_and_zero_is_the_full_path(data):
    X, D, y = data
    default = TSolverLARS(X, D, y, _reader())
    default.execute_step()
    zero = TSolverLARS(X, D, y, _reader())
    zero.execute_step(T_stop=0)
    assert default.get_num_steps() == X.shape[1] + D.shape[1]
    assert np.array_equal(zero.get_beta_path(), default.get_beta_path())
    # The help names 0 for the full path and no other value, and a negative count is no count
    doc = TSolverLARS.execute_step.__doc__
    assert "T_stop: typing.SupportsInt | typing.SupportsIndex = 0" in doc
    assert "0 (default) computes the full path" in doc and "-1" not in doc
    refused = TSolverLARS(X, D, y, _reader())
    with pytest.raises(TypeError, match="incompatible function arguments"):
        refused.execute_step(-1)
    assert refused.get_num_steps() == 0


def test_tiknet_takes_k_sparse_or_dense_and_returns_it_sparse(data):
    sparse = pytest.importorskip("scipy.sparse")
    import trexselector as tsn

    X, D, y = data
    paths = []
    forms = [_PAIR_MEAN_K, sparse.csc_matrix(_PAIR_MEAN_K), sparse.csr_matrix(_PAIR_MEAN_K),
             sparse.coo_matrix(_PAIR_MEAN_K), sparse.csc_array(_PAIR_MEAN_K)]
    for K in forms:
        solver = TSolverTIKNET(X, D, y, K, _reader(lambda2=0.5))
        solver.execute_step(3)
        paths.append(solver.get_beta_path())
        returned = solver.get_tikhonov_K()
        assert isinstance(returned, sparse.csc_matrix)
        assert np.array_equal(returned.toarray(), _PAIR_MEAN_K)
    assert all(np.array_equal(path, paths[0]) for path in paths)
    # What the builders of the package return is a penalty of the solver, as it is one of the selector
    built = tsn.build_group_centering_K(_PAIRS)
    assert sparse.issparse(built)
    solver = TSolverTIKNET(X, D, y, built, _reader(lambda2=0.5))
    solver.execute_step(3)
    assert np.array_equal(solver.get_tikhonov_K().toarray(), built.toarray())
    with pytest.raises(TypeError, match="incompatible constructor arguments"):
        TSolverTIKNET(X, D, y, "no matrix", _reader(lambda2=0.5))


_REMOVING = [
    ("TSolverLASSO", lambda X, D, y: TSolverLASSO(X, D, y, _reader())),
    ("TSolverStagewise", lambda X, D, y: TSolverStagewise(X, D, y, _reader())),
    ("TSolverENET", lambda X, D, y: TSolverENET(X, D, y, _reader(lambda2=0.5))),
    ("TSolverIENET", lambda X, D, y: TSolverIENET(X, D, y, _PAIRS, _reader(lambda2=0.5))),
    ("TSolverTIKNET", lambda X, D, y: TSolverTIKNET(X, D, y, _PAIR_MEAN_K, _reader(lambda2=0.5))),
]


@pytest.mark.parametrize("make", [r[1] for r in _REMOVING], ids=[r[0] for r in _REMOVING])
def test_the_solvers_that_remove_variables_count_their_removals(make):
    for seed in range(1, 9):
        solver = make(*_correlated_data(seed))
        assert solver.get_num_removals() == 0 and solver.get_cycling_ratio() == 0.0
        solver.execute_step()
        actions = [action for step in solver.get_actions() for action in step]
        removals = sum(action < 0 for action in actions)
        assert solver.get_num_removals() == removals
        assert solver.get_cycling_ratio() == removals / sum(action > 0 for action in actions)


@pytest.mark.parametrize("name", ["TSolverStagewise", "TSolverIENET", "TSolverTIKNET"])
def test_the_full_paths_of_the_test_data_remove_variables(name):
    make = dict(_REMOVING)[name]
    removals = 0
    for seed in range(1, 9):
        solver = make(*_correlated_data(seed))
        solver.execute_step()
        removals += solver.get_num_removals()
    assert removals > 0


_KAHAN = [
    ("TSolverLARS", lambda X, D, y: TSolverLARS(X, D, y, _reader())),
    ("TSolverLASSO", lambda X, D, y: TSolverLASSO(X, D, y, _reader())),
    ("TSolverStagewise", lambda X, D, y: TSolverStagewise(X, D, y, _reader())),
    ("TSolverIENET", lambda X, D, y: TSolverIENET(X, D, y, _PAIRS, _reader(lambda2=0.5))),
    ("TSolverTIKNET", lambda X, D, y: TSolverTIKNET(X, D, y, _PAIR_MEAN_K, _reader(lambda2=0.5))),
]


@pytest.mark.parametrize("make", [k[1] for k in _KAHAN], ids=[k[0] for k in _KAHAN])
def test_the_solvers_in_whose_steps_the_kahan_interval_acts_take_it(data, make):
    solver = make(*data)
    assert solver.get_kahan_refresh_interval() == 20
    solver.set_kahan_refresh_interval(7)
    assert solver.get_kahan_refresh_interval() == 7
    with pytest.raises(ValueError, match=re.escape("the Kahan refresh interval must be >= 1. Got: 0")):
        solver.set_kahan_refresh_interval(0)
    assert solver.get_kahan_refresh_interval() == 7


def test_a_getter_of_the_lars_family_is_bound_where_its_quantity_exists():
    kahan = {"get_kahan_refresh_interval", "set_kahan_refresh_interval"}
    counters = {"get_num_removals", "get_cycling_ratio"}
    expected = {
        TSolverLARS: kahan,
        TSolverLASSO: kahan | counters,
        TSolverStepwise: set(),
        TSolverStagewise: kahan | counters,
        TSolverENET: counters | {"get_lambda2"},
        TSolverENETAug: {"get_lambda2"},
        TSolverIENET: kahan | counters | {"get_lambda2"},
        TSolverIENETAug: {"get_lambda2"},
        TSolverTIKNET: kahan | counters | {"get_lambda2"},
    }
    for cls, names in expected.items():
        bound = {name for name in kahan | counters | {"get_lambda2"} if hasattr(cls, name)}
        assert bound == names, cls.__name__
    # A method that is new in 1.1.0 has no old name
    new_here = {
        TSolverLASSO: ["getKahanRefreshInterval", "setKahanRefreshInterval"],
        TSolverStagewise: ["getKahanRefreshInterval", "setKahanRefreshInterval"],
        TSolverENET: ["getLambda2"],
        TSolverENETAug: ["getLambda2"],
        TSolverIENET: ["getKahanRefreshInterval", "setKahanRefreshInterval", "getNumRemovals", "getCyclingRatio"],
        TSolverTIKNET: ["getKahanRefreshInterval", "setKahanRefreshInterval", "getNumRemovals", "getCyclingRatio"],
    }
    for cls, old_names in new_here.items():
        assert [name for name in old_names if hasattr(cls, name)] == [], cls.__name__


@pytest.mark.parametrize("lambda2", [0.0, 0.5])
def test_the_elastic_nets_report_their_lambda2(data, lambda2):
    X, D, y = data
    assert TSolverENET(X, D, y, _reader(lambda2=lambda2)).get_lambda2() == lambda2
    assert TSolverENETAug(X, D, y, TSolverOptions(lambda2=lambda2)).get_lambda2() == lambda2


def test_the_refusal_of_a_writer_names_the_solver_and_the_file(tmp_path):
    X0, D0, y = _raw_data(7)
    filename = os.path.join(tmp_path, "saved.bin")
    saver = TSolverLASSO(X0.copy(order="F"), D0.copy(order="F"), y)
    saver.execute_step(2)
    saver.save(filename)
    Xb, Db, _ = _raw_data(8)
    other = TSolverLASSO(Xb, Db, y)
    start = f"TLASSO: load() of '{filename}': this solver holds X and D preprocessed"
    with pytest.raises(RuntimeError, match="^" + re.escape(start)):
        other.load(filename)
    missing = os.path.join(tmp_path, "no_such_folder", "saved.bin")
    for call, method in ((other.save, "save"), (other.load, "load")):
        use = "writing" if method == "save" else "reading"
        text = f"TLASSO: {method}(): cannot open '{missing}' for {use}."
        with pytest.raises(RuntimeError, match="^" + re.escape(text) + "$"):
            call(missing)


def test_repr_of_the_options_writes_the_shortest_text_of_each_real_number():
    """The real numbers of repr() read back as the values, in every locale (number() of the library)."""
    text = repr(TSolverOptions(lambda2=0.1, rho_afs=1.0 / 3.0))
    assert "lambda2=0.1, rho_afs=0.3333333333333333, ...)" in text
    assert float(text.split("lambda2=")[1].split(",")[0]) == 0.1
