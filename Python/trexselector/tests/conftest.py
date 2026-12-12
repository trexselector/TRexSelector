"""
Shared pytest fixtures for all TRexSelector test modules.
"""
import warnings

import numpy as np
import pytest
import trexselector


@pytest.fixture
def signal_data():
    rng = np.random.default_rng(42)
    n, p = 50, 20
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = X[:, 0] * 5 + X[:, 1] * -4 + X[:, 2] * 3 + rng.standard_normal(n)
    return X, y, n, p


def _few_experiments(control):
    """Set few random experiments on a control of any selector and return it."""
    control.K = 3
    return control


@pytest.fixture
def fast_control():
    return _few_experiments(trexselector.TRexControl())


@pytest.fixture
def fast():
    """A function that sets few random experiments on the control of any selector."""
    return _few_experiments


@pytest.fixture
def solver_data():
    """Small dataset for solver unit tests (n=50, p=5 real + p=5 dummies)."""
    rng_X = np.random.default_rng(0)
    rng_D = np.random.default_rng(1)
    n, p = 50, 5
    X = np.asfortranarray(rng_X.standard_normal((n, p)).astype(np.float64))
    D = np.asfortranarray(rng_D.standard_normal((n, p)).astype(np.float64))
    y = (X[:, 0] * 3.0 + X[:, 1] * -2.0 + rng_X.standard_normal(n)).astype(np.float64)
    return X, D, y, n, p


@pytest.fixture
def cluster_data():
    """Small dataset for clustering tests (n=20, p=6)."""
    rng = np.random.default_rng(2)
    n, p = 20, 6
    X = np.asfortranarray(rng.standard_normal((n, p)))
    return X, n, p


@pytest.fixture
def warning_texts():
    """Call a function and return its result and the texts of the warnings it gave, every one recorded."""
    def call(function):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = function()
        return result, [str(w.message) for w in caught]
    return call
