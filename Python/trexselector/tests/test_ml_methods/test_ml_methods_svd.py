"""
Tests for SVD (trexselector.ml_methods.SVD).
"""
import numpy as np
import pytest
from trexselector.ml_methods import SVD, SVDResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tall_matrix():
    rng = np.random.default_rng(42)
    return np.asfortranarray(rng.standard_normal((40, 8)))


@pytest.fixture
def wide_matrix():
    rng = np.random.default_rng(7)
    return np.asfortranarray(rng.standard_normal((10, 30)))


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------

def test_svd_refuses_a_negative_min_dim_thresh():
    with pytest.raises(ValueError, match=r"SVD: min_dim_thresh must be >= 0\. Got: -1"):
        SVD(min_dim_thresh=-1)


def test_svd_result_dimensions_tall(tall_matrix):
    M = 3
    res = SVD().compute(tall_matrix, M)
    assert isinstance(res, SVDResult)
    assert res.U.shape == (40, M)
    assert res.S.shape == (M,)
    assert res.V.shape == (8, M)


def test_svd_result_dimensions_wide(wide_matrix):
    M = 4
    res = SVD().compute(wide_matrix, M)
    assert res.U.shape == (10, M)
    assert res.S.shape == (M,)
    assert res.V.shape == (30, M)


# ---------------------------------------------------------------------------
# Singular values
# ---------------------------------------------------------------------------

def test_svd_singular_values_non_negative(tall_matrix):
    res = SVD().compute(tall_matrix, 5)
    assert np.all(res.S >= 0)


def test_svd_singular_values_non_increasing(tall_matrix):
    res = SVD().compute(tall_matrix, 5)
    assert np.all(np.diff(res.S) <= 0)


# ---------------------------------------------------------------------------
# Orthonormality
# ---------------------------------------------------------------------------

def test_svd_U_columns_orthonormal(tall_matrix):
    M = 4
    U = SVD().compute(tall_matrix, M).U
    assert np.allclose(U.T @ U, np.eye(M), atol=1e-10)


def test_svd_V_columns_orthonormal(tall_matrix):
    M = 4
    V = SVD().compute(tall_matrix, M).V
    assert np.allclose(V.T @ V, np.eye(M), atol=1e-10)


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

def test_svd_full_rank_reconstruction():
    rng = np.random.default_rng(9)
    n, p = 8, 6
    X = np.asfortranarray(rng.standard_normal((n, p)))
    M = min(n, p)
    res = SVD().compute(X, M)
    X_rec = res.U @ np.diag(res.S) @ res.V.T
    assert np.allclose(X_rec, X, atol=1e-8)


def test_svd_low_rank_residual_bounded():
    rng = np.random.default_rng(11)
    n, p = 30, 10
    X = np.asfortranarray(rng.standard_normal((n, p)))
    M = 3
    res = SVD().compute(X, M)
    # Residual norm <= sigma_{M+1} * sqrt(rank)
    res_full = SVD().compute(X, p)
    sigma_next = res_full.S[M]
    residual = np.linalg.norm(X - res.U @ np.diag(res.S) @ res.V.T, 'fro')
    assert residual <= sigma_next * np.sqrt(min(n, p)) + 1e-8


def test_a_block_size_below_one_is_refused():
    # A block of 0 columns would never advance the block-wise passes of the Gram and the randomized path
    from trexselector.ml_methods import SVD

    for block_size in (0, -1):
        with pytest.raises(ValueError) as error:
            SVD(block_size=block_size)
        assert str(error.value) == f"SVD: block_size must be >= 1. Got: {block_size}"
    SVD(block_size=1)


def test_the_fields_of_the_results_are_read_only(tall_matrix):
    """The fields of SVDResult and PCAResult are read, as those of the other result classes."""
    from trexselector.ml_methods import PCA
    result = SVD().compute(tall_matrix, 3)
    for field in ("U", "S", "V"):
        with pytest.raises(AttributeError):
            setattr(result, field, np.zeros(3))
        assert getattr(result, field).flags.writeable is False
    fitted = PCA().fit(tall_matrix.copy(order="F"), 2)
    for field in ("Z", "V", "explained_variance"):
        with pytest.raises(AttributeError):
            setattr(fitted, field, np.zeros(2))
        assert getattr(fitted, field).flags.writeable is False
