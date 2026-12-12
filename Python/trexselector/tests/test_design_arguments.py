"""
A design is read without a copy: the selectors and the matrix arguments of the ML methods take a float64
array in Fortran order as it is and refuse another array with one text that names the conversion.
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


def refusal(got):
    return ("A design is read without a copy, so it must be a float64 array in Fortran order. Got: " + got +
            ". Convert it once with X = np.asfortranarray(X, dtype=np.float64).")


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
    "ElasticNet.predict": lambda X, y: ElasticNet().fit(np.asfortranarray(X), y).predict(X),
    "ElasticNetCV.fit": lambda X, y: ElasticNetCV().fit(X, y, alpha=0.5, n_folds=4),
    "SVD.compute": lambda X, y: SVD().compute(X, 2),
    "PCA.transform": lambda X, y: _fitted_pca(X).transform(X),
    "Ridge.solve": lambda X, y: Ridge.solve(X, y, 1.0),
    "agglomerative_cluster": lambda X, y: agglomerative_cluster(X, LinkageMethod.AVERAGE),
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
        assert str(error.value) == refusal(got), name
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
    assert _require_design(X) is X


def test_the_copying_scaler_methods_take_any_memory_order(data):
    X, _ = data
    X_c = np.ascontiguousarray(X)
    for make in (ZScoreScaler, LpNormScaler):
        scaler = make().fit(X)
        np.testing.assert_array_equal(scaler.transform(X_c), scaler.transform(X))
        np.testing.assert_array_equal(make().fit_transform(X_c), make().fit_transform(X))
        Z = scaler.transform(X)
        np.testing.assert_array_equal(scaler.inverse_transform(np.ascontiguousarray(Z)), scaler.inverse_transform(Z))
