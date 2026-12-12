"""
Tests for PCA (trexselector.ml_methods.PCA).

Note on memory layout
---------------------
The C++ PCA::fit() takes an Eigen::Ref<Eigen::MatrixXd>, which requires
Fortran-contiguous (column-major) memory. All fixtures that pass X to fit()
must therefore use np.asfortranarray(). This matches the convention used
throughout the TRex Python package (all selector wrappers call
np.asfortranarray internally).
"""
import numpy as np
import pytest
from trexselector.ml_methods import PCA, PCAResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def data_30x8():
    rng = np.random.default_rng(42)
    X = np.asfortranarray(rng.standard_normal((30, 8)))
    return np.asfortranarray(X)   # Eigen requires F-order


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------

def test_pca_fit_result_dimensions(data_30x8):
    M = 3
    pca = PCA(center=True)
    res = pca.fit(data_30x8, M)
    assert isinstance(res, PCAResult)
    assert res.Z.shape == (30, M)
    assert res.V.shape == (8, M)
    assert res.explained_variance.shape == (M,)


def test_pca_loadings_orthonormal(data_30x8):
    M = 4
    pca = PCA()
    res = pca.fit(data_30x8, M)
    assert np.allclose(res.V.T @ res.V, np.eye(M), atol=1e-10)


def test_pca_getters_match_result(data_30x8):
    M = 3
    pca = PCA()
    res = pca.fit(data_30x8, M)
    assert np.allclose(pca.get_loadings(), res.V, atol=1e-12)
    assert np.allclose(pca.get_explained_variance(), res.explained_variance, atol=1e-12)


def test_pca_scores_are_z_of_the_fit(data_30x8):
    pca = PCA()
    with pytest.raises(RuntimeError):
        pca.get_scores()
    res = pca.fit(data_30x8, 3)
    np.testing.assert_array_equal(pca.get_scores(), res.Z)
    pca.restore()


# ---------------------------------------------------------------------------
# Centering
# ---------------------------------------------------------------------------

def test_pca_stores_column_means(data_30x8):
    # Capture means before fit() centers X in-place
    col_means = data_30x8.mean(axis=0).copy()
    pca = PCA(center=True)
    pca.fit(data_30x8, 3)
    assert np.allclose(pca.get_means(), col_means, atol=1e-12)


def test_pca_no_center_mean_is_zero(data_30x8):
    pca = PCA(center=False)
    pca.fit(data_30x8, 3)
    assert np.allclose(pca.get_means(), np.zeros(8), atol=1e-12)


# ---------------------------------------------------------------------------
# Explained variance
# ---------------------------------------------------------------------------

def test_pca_explained_variance_non_negative(data_30x8):
    pca = PCA()
    res = pca.fit(data_30x8, 6)
    assert np.all(res.explained_variance >= 0)


def test_pca_explained_variance_non_increasing(data_30x8):
    pca = PCA()
    res = pca.fit(data_30x8, 6)
    assert np.all(np.diff(res.explained_variance) <= 1e-10)


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------

def test_pca_transform_matches_fit_scores(data_30x8):
    """fit() centers X in-place; restore() then transform(X) reproduces fit scores."""
    M = 3
    pca = PCA(center=True)
    res = pca.fit(data_30x8, M)
    pca.restore()
    Z_transform = pca.transform(data_30x8)
    assert np.allclose(Z_transform, res.Z, atol=1e-10)


def test_pca_transform_held_out_shape():
    rng = np.random.default_rng(5)
    X     = np.asfortranarray(rng.standard_normal((30, 6)).astype(np.float64))
    X_new = np.asfortranarray(rng.standard_normal((10, 6)))
    pca = PCA()
    pca.fit(X, 3)
    Z_new = pca.transform(X_new)
    assert Z_new.shape == (10, 3)


# ---------------------------------------------------------------------------
# RAII restore
# ---------------------------------------------------------------------------

def test_pca_restore_uncenters_X():
    """fit() modifies X in-place; restore() brings it back to original values."""
    rng = np.random.default_rng(7)
    X = np.asfortranarray(rng.standard_normal((20, 4)).astype(np.float64))
    X_orig = X.copy()   # deep copy before in-place centering
    pca = PCA(center=True)
    pca.fit(X, 2)
    pca.restore()
    assert np.allclose(X, X_orig, atol=1e-12)


def test_pca_restore_before_fit_does_nothing():
    pca = PCA()
    pca.restore()
    for getter in (pca.get_means, pca.get_norms, pca.get_loadings, pca.get_explained_variance,
                   pca.get_scores):
        with pytest.raises(RuntimeError):
            getter()
    with pytest.raises(RuntimeError):
        pca.transform(np.zeros((2, 4), order="F"))


def test_pca_second_fit_gives_the_first_matrix_back():
    rng = np.random.default_rng(11)
    X = np.asfortranarray(rng.standard_normal((20, 6)))
    Y = np.asfortranarray(rng.standard_normal((25, 4)))
    X_orig = X.copy()
    Y_orig = Y.copy()
    pca = PCA()
    pca.fit(X, 3)
    assert not np.allclose(X, X_orig)
    second = pca.fit(Y, 2)
    assert np.allclose(X, X_orig, atol=1e-12)
    assert not np.allclose(Y, Y_orig)
    assert pca.get_loadings().shape == (4, 2)

    # The values of a fresh object on the same data
    Y2 = Y_orig.copy(order="F")
    fresh = PCA()
    expected = fresh.fit(Y2, 2)
    np.testing.assert_array_equal(second.V, expected.V)
    np.testing.assert_array_equal(second.Z, expected.Z)

    # A refused fit leaves the matrix and the results of the earlier one
    with pytest.raises(ValueError):
        pca.fit(np.asfortranarray(rng.standard_normal((1, 4))), 1)
    assert pca.get_loadings().shape == (4, 2)
    pca.restore()
    assert np.allclose(Y, Y_orig, atol=1e-12)


# ---------------------------------------------------------------------------
# A read-only matrix
# ---------------------------------------------------------------------------

def test_pca_fits_a_read_only_array_without_a_write():
    rng = np.random.default_rng(13)
    X = np.asfortranarray(rng.standard_normal((30, 8)))
    X_orig = X.copy()
    X.flags.writeable = False

    pca = PCA(center=False, normalize=False)
    res = pca.fit(X, 3)
    np.testing.assert_array_equal(X, X_orig)
    pca.restore()   # nothing to undo
    np.testing.assert_array_equal(X, X_orig)
    np.testing.assert_array_equal(pca.get_means(), np.zeros(8))
    np.testing.assert_array_equal(pca.get_norms(), np.ones(8))

    # The fit of a writable copy under the same settings
    X_writable = X_orig.copy(order="F")
    plain = PCA(center=False, normalize=False)
    expected = plain.fit(X_writable, 3)
    np.testing.assert_array_equal(res.V, expected.V)
    np.testing.assert_array_equal(res.Z, expected.Z)
    np.testing.assert_array_equal(res.explained_variance, expected.explained_variance)

    # The preprocessing would write X, so both settings have to be off
    for settings in ({}, {"center": True, "normalize": False}, {"center": False, "normalize": True}):
        with pytest.raises(ValueError, match="read-only X requires center and normalize off"):
            PCA(**settings).fit(X, 3)
    np.testing.assert_array_equal(X, X_orig)


def test_pca_fits_a_memory_mapped_array_opened_for_reading(tmp_path):
    rng = np.random.default_rng(17)
    X = np.asfortranarray(rng.standard_normal((40, 6)))
    file = tmp_path / "pca_read_only.bin"
    file.write_bytes(X.tobytes(order="F"))
    before = file.read_bytes()

    mapped = np.memmap(file, dtype=np.float64, mode="r", shape=(40, 6), order="F")
    pca = PCA(center=False, normalize=False)
    res = pca.fit(mapped, 2)
    expected = PCA(center=False, normalize=False).fit(X.copy(order="F"), 2)
    np.testing.assert_array_equal(res.V, expected.V)
    np.testing.assert_array_equal(res.explained_variance, expected.explained_variance)
    del pca, mapped
    assert file.read_bytes() == before


def test_fit_with_m_below_one_leaves_the_matrix_and_an_earlier_fit():
    rng = np.random.default_rng(11)
    first = np.asfortranarray(rng.standard_normal((20, 5)) + 3.0)
    second = np.asfortranarray(rng.standard_normal((20, 5)) + 3.0)
    second_before = second.copy()
    for M in (0, -1):
        with pytest.raises(ValueError) as error:
            PCA().fit(second, M)
        assert str(error.value) == f"PCA: M must be at least 1. Got: {M}"
        np.testing.assert_array_equal(second, second_before)
    pca = PCA()
    pca.fit(first, 2)
    loadings = np.asarray(pca.get_loadings()).copy()
    with pytest.raises(ValueError):
        pca.fit(second, 0)
    np.testing.assert_array_equal(second, second_before)
    np.testing.assert_array_equal(np.asarray(pca.get_loadings()), loadings)
