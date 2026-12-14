"""One exception type per kind of failure. The C++ library throws std::invalid_argument for an argument,
std::out_of_range for an index or a step, std::logic_error for an object in the wrong state and
std::runtime_error for a failure of the data of a fit and for a file. Python sees them as ValueError,
IndexError and, for the last two, RuntimeError."""
import numpy as np
import pytest

import trexselector as tsn
from trexselector.ml_methods import PCA, RidgeCV
from trexselector.tsolvers.ad import TSolverOptions
from trexselector.tsolvers.ad.lars_based import TSolverLARS
from trexselector.utils import AccessMode, MemoryMappedMatrix


def _data(n=60, p=12, seed=3):
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.standard_normal((n, p)))
    D = np.asfortranarray(rng.standard_normal((n, p)))
    y = X[:, 0] * 3.0 - X[:, 1] * 2.0 + X[:, 2] + rng.standard_normal(n)
    return X, D, y


def _quiet(cls, **fields):
    return cls(**{"K": 4, "seed": 7, "verbose": False, **fields})


def _reader():
    """A solver that reads X and D and writes nothing into them."""
    return TSolverOptions(normalize=False, intercept=False)


def test_an_argument_raises_value_error(tmp_path):
    X, D, y = _data()
    with pytest.raises(ValueError, match="K must be >= 2"):
        tsn.TRexSelector(X, y, _quiet(tsn.TRexControl, K=1))

    solver = TSolverLARS(X, D, y, _reader())
    solver.execute_step(2, True)
    X_other, D_other, _ = _data(n=40)                    # another number of rows
    with pytest.raises(ValueError, match="of the saved"):
        solver.reconnect(X_other, D_other)

    # A writer holds X and D preprocessed and rebinds to its own arrays alone
    X_w, D_w, y_w = _data(seed=5)
    writer = TSolverLARS(X_w, D_w, y_w)
    writer.execute_step(2, True)
    X_copy, D_copy = X_w.copy(order="F"), D_w.copy(order="F")
    with pytest.raises(ValueError, match="rebinds only to the same matrices"):
        writer.reconnect(X_copy, D_copy)
    writer.restore(X_w, D_w, y_w)


def test_an_index_raises_index_error(tmp_path):
    X, D, y = _data()
    solver = TSolverLARS(X, D, y, _reader())
    solver.execute_step(2, True)
    with pytest.raises(IndexError, match=r"step must be in \[0, 8\]. Got: 1000000"):
        solver.get_beta(1000000)

    matrix = MemoryMappedMatrix.create(str(tmp_path / "index.bin"), 3, 2)
    with pytest.raises(IndexError):
        matrix[3, 0]
    matrix.close()


def test_a_wrong_state_raises_runtime_error(tmp_path):
    X, D, y = _data()
    with pytest.raises(RuntimeError, match="called before fit"):
        PCA().get_loadings()
    with pytest.raises(RuntimeError, match="called before fit"):
        RidgeCV().get_index_min()

    # after the run
    selector = tsn.TRexSelector(X, y, _quiet(tsn.TRexControl))
    selector.select()
    with pytest.raises(RuntimeError, match="has run already"):
        selector.select()

    # a selector that gave X back before its run
    X2, _, y2 = _data(seed=4)
    released = tsn.TRexSelector(X2, y2, _quiet(tsn.TRexControl))
    released.restore()
    with pytest.raises(RuntimeError, match="gave X back before select"):
        released.select()

    # X held by another live selector
    X3, _, y3 = _data(seed=6)
    first = tsn.TRexSelector(X3, y3, _quiet(tsn.TRexControl))
    with pytest.raises(RuntimeError, match="^TRexSelector: the input matrix X is already held by another live"):
        tsn.TRexSelector(X3, y3, _quiet(tsn.TRexControl))
    first.restore()
    # the claim names the selector that was built
    gvs = _quiet(tsn.TRexGVSControl, lambda2=1.0)
    first = tsn.TRexGVSSelector(X3, y3, gvs)
    with pytest.raises(RuntimeError, match="^TRexGVSSelector: the input matrix X is already held by another live"):
        tsn.TRexGVSSelector(X3, y3, gvs)
    first.restore()

    # the pilot without its rule
    X4, _, y4 = _data(seed=8)
    groups = [j // 2 for j in range(X4.shape[1])]
    tikhonov = tsn.TRexTikhonovSelector(X4, y4, _quiet(
        tsn.TRexTikhonovControl, penalty_structure=tsn.TikhonovPenaltyStructure.GROUP_CENTERING,
        prior_groups=groups, lambda2=1.0))
    with pytest.raises(RuntimeError, match=r"^TRexTikhonovSelector: run_pilot_only\(\): the pilot needs lambda2 < 0"):
        tikhonov.run_pilot_only()
    tikhonov.restore()

    # a closed memory-mapped matrix
    matrix = MemoryMappedMatrix.create(str(tmp_path / "state.bin"), 3, 2)
    matrix.close()
    with pytest.raises(RuntimeError, match="is closed"):
        matrix.to_numpy()


def test_a_failure_of_the_data_raises_runtime_error():
    X, _, y = _data()
    with pytest.raises(RuntimeError, match="orthogonal to X"):
        RidgeCV().fit(X, np.full(X.shape[0], 2.0))

    # n = 20, p = 40 in groups of two: the unpenalized block interpolates every training fold
    groups = [j // 2 for j in range(40)]
    X_wide, _, y_wide = _data(n=20, p=40)
    gvs = tsn.TRexGVSSelector(X_wide, y_wide, _quiet(
        tsn.TRexGVSControl, gvs_type=tsn.GVSType.IEN, prior_groups=groups,
        lambda2_method=tsn.GVSLambda2Method.CV_1SE_TIK_SVD))
    with pytest.raises(RuntimeError, match="structurally uninformative on this design"):
        gvs.select()

    X_wide, _, y_wide = _data(n=20, p=40, seed=9)
    tikhonov = tsn.TRexTikhonovSelector(X_wide, y_wide, _quiet(
        tsn.TRexTikhonovControl, penalty_structure=tsn.TikhonovPenaltyStructure.GROUP_CENTERING,
        prior_groups=groups, lambda2_method=tsn.TikhonovLambda2Method.CV_1SE_TIK_SVD))
    with pytest.raises(RuntimeError, match="structurally uninformative on this design"):
        tikhonov.select()


def test_a_file_raises_runtime_error(tmp_path):
    X, D, y = _data()
    solver = TSolverLARS(X, D, y, _reader())
    with pytest.raises(RuntimeError, match="cannot open"):
        solver.load(str(tmp_path / "no_such_file.bin"))

    name = str(tmp_path / "file.bin")
    MemoryMappedMatrix.create(name, 3, 2).close()
    with pytest.raises(RuntimeError, match="exists"):
        MemoryMappedMatrix.create(name, 3, 2)
    with pytest.raises(RuntimeError, match="a READ_ONLY open of the 4 x 2 matrix needs"):
        MemoryMappedMatrix(name, 4, 2, AccessMode.READ_ONLY)
