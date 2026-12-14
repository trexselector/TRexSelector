"""
A design is read without a copy: the selectors, the matrix arguments of the ML methods and X and D of the
T-solvers take a float64 array in Fortran order as it is and refuse another array with one text that names
the argument and the conversion.
"""
import numpy as np
import pytest
import trexselector as tsn
from trexselector._core import _require_design
from trexselector.ml_methods import (
    PCA,
    SVD,
    ElasticNet,
    ElasticNetCV,
    LpNormScaler,
    Ridge,
    RidgeCV,
    ZScoreScaler,
)
from trexselector.ml_methods.clustering import LinkageMethod, agglomerative_cluster
from trexselector.tsolvers.ad import TSolverOptions
from trexselector.tsolvers.ad.lars_based import (
    TSolverENETAug,
    TSolverIENET,
    TSolverIENETAug,
    TSolverLARS,
    TSolverTIKNET,
)
from trexselector.tsolvers.ad.omp_based import TSolverOMP


def refusal(got, name="X"):
    return (f"{name} must be a float64 array in Fortran order, because it is read without a copy. Got: {got}. "
            f"Convert it once with {name} = np.asfortranarray({name}, dtype=np.float64).")


@pytest.fixture
def data():
    rng = np.random.default_rng(31)
    X = np.asfortranarray(rng.standard_normal((40, 8)))
    y = 2.0 * X[:, 0] - X[:, 3] + 0.1 * rng.standard_normal(40)
    return X, y


def _tikhonov_control():
    control = tsn.TRexTikhonovControl()
    control.tikhonov_K = np.eye(8)
    control.lambda2 = 1.0
    return control


SELECTORS = {
    "TRexSelector": lambda X, y: tsn.TRexSelector(X, y),
    "TRexDASelector": lambda X, y: tsn.TRexDASelector(X, y),
    "TRexGVSSelector": lambda X, y: tsn.TRexGVSSelector(X, y),
    "TRexTikhonovSelector": lambda X, y: tsn.TRexTikhonovSelector(X, y, _tikhonov_control()),
    "TRexScreeningSelector": lambda X, y: tsn.TRexScreeningSelector(X, y),
    "TRexBiobankScreeningSelector": lambda X, y: tsn.TRexBiobankScreeningSelector(X, y.reshape(-1, 1)),
    "TRexSPCASelector": lambda X, y: tsn.TRexSPCASelector(X),
    "gvs_lambda2_power_rule": lambda X, y: tsn.gvs_lambda2_power_rule(X, y),
    "tikhonov_lambda2_power_rule": lambda X, y: tsn.tikhonov_lambda2_power_rule(X, y, _tikhonov_control()),
}

ML_ARGUMENTS = {
    "ZScoreScaler.fit": lambda X, y: ZScoreScaler().fit(X),
    "LpNormScaler.fit": lambda X, y: LpNormScaler().fit(X),
    "RidgeCV.fit": lambda X, y: RidgeCV().fit(X, y, n_folds=4),
    "ElasticNet.fit": lambda X, y: ElasticNet().fit(X, y),
    "ElasticNet.fit_grid": lambda X, y: ElasticNet().fit_grid(X, y, np.array([0.5, 0.1])),
    "ElasticNet.predict": lambda X, y: ElasticNet().fit(np.asfortranarray(X, dtype=np.float64), y).predict(X),
    "ElasticNetCV.fit": lambda X, y: ElasticNetCV().fit(X, y, alpha=0.5, n_folds=4),
    "SVD.compute": lambda X, y: SVD().compute(X, 2),
    "PCA.transform": lambda X, y: _fitted_pca(X).transform(X),
    "Ridge.solve": lambda X, y: Ridge.solve(X, y, 1.0),
    "agglomerative_cluster": lambda X, y: agglomerative_cluster(X, LinkageMethod.AVERAGE),
    "PCA.fit": lambda X, y: PCA(center=False, normalize=False).fit(X, 2),
}

# The name of the argument that a refusal names, where it is not X
ARGUMENT = {"ElasticNet.predict": "X_new", "PCA.transform": "X_new", "agglomerative_cluster": "data"}

_GROUPS = np.repeat(np.arange(4), 2)
SOLVERS = {
    "TSolverLARS": lambda X, D, y, options: TSolverLARS(X, D, y, options),
    "TSolverOMP": lambda X, D, y, options: TSolverOMP(X, D, y, options),
    "TSolverENETAug": lambda X, D, y, options: TSolverENETAug(X, D, y, options),
    "TSolverIENET": lambda X, D, y, options: TSolverIENET(X, D, y, _GROUPS, options),
    "TSolverIENETAug": lambda X, D, y, options: TSolverIENETAug(X, D, y, _GROUPS, options),
    "TSolverTIKNET": lambda X, D, y, options: TSolverTIKNET(X, D, y, np.eye(8), options),
}


def _fitted_pca(X):
    pca = PCA(center=False, normalize=False)
    pca.fit(np.array(X, dtype=np.float64, order="F"), 2)
    return pca


@pytest.mark.parametrize("name", list(SELECTORS) + list(ML_ARGUMENTS))
def test_a_design_that_needs_a_copy_is_refused_with_one_text(data, name):
    X, y = data
    call = (SELECTORS | ML_ARGUMENTS)[name]
    cases = [(np.ascontiguousarray(X), "an array of dtype float64 in C order"),
             (np.asfortranarray(X, dtype=np.float32), "an array of dtype float32 in Fortran order"),
             (np.asfortranarray(np.round(X).astype(np.int64)), "an array of dtype int64 in Fortran order"),
             (X[::2, :], "an array of dtype float64 that is not contiguous")]
    for bad, got in cases:
        with pytest.raises(TypeError) as error:
            call(bad, y[:bad.shape[0]])
        assert str(error.value) == refusal(got, ARGUMENT.get(name, "X")), name
    # The array as the library reads it runs
    assert call(X, y) is not None


@pytest.mark.parametrize("name", list(SELECTORS)[:7])
def test_a_selector_shares_the_design_it_was_given(data, name):
    X, y = data
    selector = SELECTORS[name](X, y)
    assert selector.X is X
    if hasattr(selector, "restore"):                      # a writer gives the design back
        selector.restore()


def test_a_selector_refuses_an_object_that_is_no_array(data):
    X, y = data
    with pytest.raises(TypeError) as error:
        tsn.TRexSelector(X.tolist(), y)
    assert str(error.value) == refusal("an object of the type list")
    with pytest.raises(TypeError) as error:
        _require_design(np.zeros((2, 2, 2), order="F"))
    assert str(error.value) == refusal("an array of dtype float64 in Fortran order with 3 dimensions")
    with pytest.raises(TypeError) as error:
        _require_design(np.ascontiguousarray(X), "Y")
    assert str(error.value) == refusal("an array of dtype float64 in C order", "Y")
    assert _require_design(X) is X


@pytest.mark.parametrize("name", list(ML_ARGUMENTS))
def test_an_ml_argument_refuses_an_object_that_is_no_array(data, name):
    X, y = data
    with pytest.raises(TypeError) as error:
        ML_ARGUMENTS[name](X.tolist(), y)
    assert str(error.value) == refusal("an object of the type list", ARGUMENT.get(name, "X")), name


@pytest.mark.parametrize("name", list(SOLVERS))
@pytest.mark.parametrize("writer", [True, False])
def test_a_solver_refuses_x_and_d_by_their_names(data, name, writer):
    X, y = data
    D = np.asfortranarray(np.random.default_rng(5).standard_normal(X.shape))
    options = TSolverOptions(lambda2=0.5) if writer else TSolverOptions(normalize=False, intercept=False, lambda2=0.5)
    make = SOLVERS[name]
    cases = [(np.ascontiguousarray(X), "an array of dtype float64 in C order"),
             (np.asfortranarray(X, dtype=np.float32), "an array of dtype float32 in Fortran order"),
             (X.tolist(), "an object of the type list")]
    for bad, got in cases:
        with pytest.raises(TypeError) as error:
            make(bad, D.copy(order="F"), y.copy(), options)
        assert str(error.value) == refusal(got, "X"), name
        with pytest.raises(TypeError) as error:
            make(X.copy(order="F"), bad, y.copy(), options)
        assert str(error.value) == refusal(got, "D"), name
    # The arrays as the library reads them build the solver
    assert make(X.copy(order="F"), D.copy(order="F"), y.copy(), options) is not None


def _readonly(A):
    B = A.copy(order="F")
    B.setflags(write=False)
    return B


@pytest.mark.parametrize("name", list(SOLVERS))
def test_a_solver_copies_y_and_takes_it_of_any_real_type(data, name):
    X, y = data
    D = np.asfortranarray(np.random.default_rng(5).standard_normal(X.shape))
    reader = TSolverOptions(normalize=False, intercept=False, lambda2=0.5)

    def beta(response):
        solver = SOLVERS[name](X.copy(order="F"), D.copy(order="F"), response, reader)
        solver.execute_step(2, False)
        return solver.get_beta()

    expected = beta(y.copy())
    # A read-only y and a list hold the same numbers, so the path is the same
    np.testing.assert_array_equal(beta(_readonly(y)), expected)
    np.testing.assert_array_equal(beta(y.tolist()), expected)
    # float32 and whole numbers are converted to float64 once
    assert beta(y.astype(np.float32)).shape == expected.shape
    assert beta(np.round(10 * y).astype(np.int64)).shape == expected.shape


def test_reconnect_and_restore_take_arrays_as_the_constructor_does(data):
    X, y = data
    D = np.asfortranarray(np.random.default_rng(5).standard_normal(X.shape))
    reader = TSolverLARS(X.copy(order="F"), D.copy(order="F"), y.copy(),
                         TSolverOptions(normalize=False, intercept=False))
    reader.execute_step(2, False)
    before = reader.get_beta()
    # A reader rebinds to arrays that are not writable, and restore() is a no-op for it
    X_read, D_read = _readonly(X), _readonly(D)
    reader.reconnect(X_read, D_read)
    np.testing.assert_array_equal(reader.get_beta(), before)
    reader.execute_step(3, False)
    reader.restore(X_read, D_read, y)
    # Another layout is refused with the one text, by the name of the array
    for method, arguments, name in [(reader.reconnect, (np.ascontiguousarray(X), D.copy(order="F")), "X"),
                                    (reader.reconnect, (X.copy(order="F"), D.tolist()), "D"),
                                    (reader.restore, (np.ascontiguousarray(X), D.copy(order="F"), y), "X")]:
        with pytest.raises(TypeError) as error:
            method(*arguments)
        got = "an object of the type list" if name == "D" else "an array of dtype float64 in C order"
        assert str(error.value) == refusal(got, name)
    # A writer that holds X and D preprocessed writes them back, so it refuses arrays that are not writable
    X_own, D_own = X.copy(order="F"), D.copy(order="F")
    writer = TSolverLARS(X_own, D_own, y.copy())
    with pytest.raises(ValueError, match="X is not writable"):
        writer.reconnect(X_read, D_read)
    with pytest.raises(ValueError, match="X is not writable"):
        writer.restore(X_read, D_read, y)
    writer.restore(X_own, D_own, y)
    np.testing.assert_allclose(X_own, X, rtol=0, atol=1e-12)


def test_a_memory_mapped_matrix_keeps_its_own_overload(data, tmp_path):
    # A flag that pybind11 converts (0 for False) sends the call into the pass with conversions, where the
    # overload of the memory-mapped matrix still takes it
    from trexselector.utils import AccessMode, MemoryMappedMatrix
    X, _ = data
    MemoryMappedMatrix.from_array(X, str(tmp_path / "m.bin")).close()
    mm = MemoryMappedMatrix(str(tmp_path / "m.bin"), X.shape[0], X.shape[1], AccessMode.READ_ONLY)
    # the memory-mapped path with its default flags; the path in memory sums the distances in another order
    expected = agglomerative_cluster(mm, LinkageMethod.SINGLE)
    np.testing.assert_array_equal(agglomerative_cluster(mm, LinkageMethod.SINGLE, verbose=0), expected)
    np.testing.assert_array_equal(agglomerative_cluster(mm, LinkageMethod.SINGLE, use_memory_mapping=1),
                                  expected)
    mm.close()


def test_the_copying_scaler_methods_take_any_memory_order(data):
    X, _ = data
    X_c = np.ascontiguousarray(X)
    for make in (ZScoreScaler, LpNormScaler):
        scaler = make().fit(X)
        np.testing.assert_array_equal(scaler.transform(X_c), scaler.transform(X))
        np.testing.assert_array_equal(make().fit_transform(X_c), make().fit_transform(X))
        Z = scaler.transform(X)
        np.testing.assert_array_equal(scaler.inverse_transform(np.ascontiguousarray(Z)), scaler.inverse_transform(Z))
