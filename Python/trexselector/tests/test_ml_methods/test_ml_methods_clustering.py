"""
Tests for agglomerative clustering and cut_tree.
"""
import numpy as np
import pytest
from trexselector.ml_methods.clustering import (
    LinkageMethod,
    DistanceMetric,
    agglomerative_cluster,
    cut_tree,
    cut_tree_by_height,
)


# ---------------------------------------------------------------------------
# Basic shape and monotonicity
# ---------------------------------------------------------------------------

def test_ward_returns_correct_shape(cluster_data):
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, LinkageMethod.WARD, DistanceMetric.EUCLIDEAN)
    assert isinstance(linkage, np.ndarray)
    assert linkage.shape == (n - 1, 4)


def test_linkage_column2_nondecreasing(cluster_data):
    """Column 2 (merge height/distance) must be non-decreasing."""
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, LinkageMethod.WARD, DistanceMetric.EUCLIDEAN)
    heights = linkage[:, 2]
    assert np.all(np.diff(heights) >= -1e-10)


@pytest.mark.parametrize("method", [
    LinkageMethod.AVERAGE,
    LinkageMethod.COMPLETE,
    LinkageMethod.SINGLE,
])
def test_euclidean_methods_correct_shape(cluster_data, method):
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, method, DistanceMetric.EUCLIDEAN)
    assert linkage.shape == (n - 1, 4)


@pytest.mark.parametrize("method", [
    LinkageMethod.AVERAGE,
    LinkageMethod.COMPLETE,
    LinkageMethod.SINGLE,
])
def test_correlation_metric_non_ward(cluster_data, method):
    """Non-Ward methods should accept Correlation distance."""
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, method, DistanceMetric.CORRELATION)
    assert linkage.shape == (n - 1, 4)


@pytest.mark.parametrize("method", [
    LinkageMethod.AVERAGE,
    LinkageMethod.COMPLETE,
    LinkageMethod.SINGLE,
])
def test_manhattan_metric_non_ward(cluster_data, method):
    """Non-Ward methods should accept Manhattan distance."""
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, method, DistanceMetric.MANHATTAN)
    assert linkage.shape == (n - 1, 4)


def test_ward_requires_euclidean(cluster_data):
    """Ward linkage with non-Euclidean distance must raise."""
    X, n, p = cluster_data
    with pytest.raises(Exception):
        agglomerative_cluster(X, LinkageMethod.WARD, DistanceMetric.CORRELATION)


def test_ward_lsh_approx_permitted(cluster_data):
    """Ward + CORRELATION_LSH_APPROX is the supported exception: the core
    dispatcher runs Ward in a 64-D SimHash-projected Euclidean space."""
    X, n, p = cluster_data
    linkage = agglomerative_cluster(
        X, LinkageMethod.WARD, DistanceMetric.CORRELATION_LSH_APPROX
    )
    assert linkage.shape == (n - 1, 4)


# ---------------------------------------------------------------------------
# Cluster indices from linkage matrix (column 0 & 1 in range)
# ---------------------------------------------------------------------------

def test_linkage_indices_valid(cluster_data):
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, LinkageMethod.WARD, DistanceMetric.EUCLIDEAN)
    # Each row merges two existing clusters; node indices go up to 2*n-2
    max_index = 2 * n - 2
    assert np.all(linkage[:, 0] < max_index)
    assert np.all(linkage[:, 1] < max_index)


# ---------------------------------------------------------------------------
# cut_tree
# ---------------------------------------------------------------------------

def test_a_cut_checks_the_numbers_of_a_linkage_matrix(cluster_data):
    X, n, _ = cluster_data
    Z = np.array(agglomerative_cluster(X, LinkageMethod.AVERAGE), dtype=np.float64)
    note = " Merges and ids count from 0."
    bad = Z.copy()
    bad[0, 0] = 1.5
    with pytest.raises(ValueError) as error:
        cut_tree(bad, n, 2)
    assert str(error.value) == "cut_tree: merge 0 refers to cluster id 1.5, which is no whole number." + note
    bad = Z.copy()
    bad[0, 3] = np.nan
    with pytest.raises(ValueError) as error:
        cut_tree_by_height(bad, n, 10.0)
    assert str(error.value) == "cut_tree: merge 0 records the cluster size NaN, which is no whole number." + note
    # One more object than the tree holds
    with pytest.raises(ValueError, match=f"n_objects = {n + 1} do not fit together"):
        cut_tree(Z, n + 1, 2)
    assert len(cut_tree(Z, n, 2)) == n


@pytest.mark.parametrize("num_clusters", [2, 3, 5])
def test_cut_tree_returns_correct_length(cluster_data, num_clusters):
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, LinkageMethod.WARD, DistanceMetric.EUCLIDEAN)
    labels = cut_tree(linkage, n, num_clusters)
    assert isinstance(labels, np.ndarray)                 # one integer label per object
    assert labels.dtype == np.intp
    assert labels.shape == (n,)


@pytest.mark.parametrize("num_clusters", [2, 3, 5])
def test_cut_tree_num_unique_labels(cluster_data, num_clusters):
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, LinkageMethod.WARD, DistanceMetric.EUCLIDEAN)
    labels = cut_tree(linkage, n, num_clusters)
    assert len(set(labels)) == num_clusters


def test_cut_tree_single_cluster(cluster_data):
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, LinkageMethod.AVERAGE, DistanceMetric.EUCLIDEAN)
    labels = cut_tree(linkage, n, 1)
    assert len(set(labels)) == 1


def test_cut_tree_all_singletons(cluster_data):
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, LinkageMethod.AVERAGE, DistanceMetric.EUCLIDEAN)
    labels = cut_tree(linkage, n, n)
    assert len(set(labels)) == n


# ---------------------------------------------------------------------------
# Input guards: the C++ core rejects non-finite data and
# malformed linkage matrices with ValueError instead of indexing out of range.
# ---------------------------------------------------------------------------

NOT_FINITE = (" is not finite (NaN or Inf; 0-based indices). The rows of data are the objects and the columns "
              "their features. Clean the data first.")


def test_an_entry_that_is_not_finite_is_named_by_its_row_and_its_column(cluster_data, tmp_path):
    X, n, p = cluster_data
    bad = X.copy(order="F")
    bad[7, 2] = np.nan
    with pytest.raises(ValueError) as error:
        agglomerative_cluster(bad, LinkageMethod.SINGLE, DistanceMetric.EUCLIDEAN)
    assert str(error.value) == "agglomerative_cluster: data(7, 2)" + NOT_FINITE
    # The first entry in the order of the rows is named, whatever the metric and the linkage
    bad[1, 4] = np.inf
    with pytest.raises(ValueError) as error:
        agglomerative_cluster(bad, LinkageMethod.AVERAGE, DistanceMetric.CORRELATION)
    assert str(error.value) == "agglomerative_cluster: data(1, 4)" + NOT_FINITE

    # A memory-mapped matrix is checked in the same coordinates
    from trexselector.utils import AccessMode, MemoryMappedMatrix
    filename = str(tmp_path / "bad.bin")
    MemoryMappedMatrix.from_array(np.asfortranarray(bad), filename)
    mapped = MemoryMappedMatrix(filename, n, p, AccessMode.READ_ONLY)
    with pytest.raises(ValueError) as error:
        agglomerative_cluster(mapped, LinkageMethod.SINGLE)
    assert str(error.value) == "agglomerative_cluster: data(1, 4)" + NOT_FINITE


def test_the_objects_are_counted_in_the_rows(cluster_data):
    X, n, p = cluster_data
    with pytest.raises(ValueError) as error:
        agglomerative_cluster(X[:1, :].copy(), LinkageMethod.SINGLE)
    assert str(error.value) == ("agglomerative_cluster: the number of rows of data, the objects to cluster, "
                                "must be >= 2. Got: 1")
    # One column is one feature of the objects
    assert agglomerative_cluster(X[:, :1].copy(), LinkageMethod.SINGLE).shape == (n - 1, 4)


def test_cut_tree_by_height_keeps_the_merges_up_to_the_height():
    # Five points on a line: the heights are on the scale of the third column, squared distances for EUCLIDEAN
    data = np.array([[0.0, 0.0], [2.0, 0.0], [5.0, 0.0], [10.0, 0.0], [16.0, 0.0]], order="F")
    linkage = agglomerative_cluster(data, LinkageMethod.SINGLE)
    assert linkage[:, 2].tolist() == [4.0, 9.0, 25.0, 36.0]
    for height, n_clusters in ((1.0, 5), (4.0, 4), (10.0, 3), (30.0, 2), (100.0, 1)):   # the height itself is kept
        labels = cut_tree_by_height(linkage, 5, height)
        assert isinstance(labels, np.ndarray) and labels.dtype == np.intp
        assert list(labels) == list(cut_tree(linkage, 5, n_clusters)), height
        assert sorted(set(labels.tolist())) == list(range(n_clusters))                 # counted from 0
    assert list(cut_tree_by_height(linkage, n_objects=5, height=10.0)) == list(cut_tree(linkage, 5, 3))

    with pytest.raises(ValueError):
        cut_tree_by_height(np.zeros((3, 3)), 5, 1.0)
    decreasing = linkage.copy()
    decreasing[:, 2] = linkage[::-1, 2]
    with pytest.raises(ValueError):
        cut_tree_by_height(decreasing, 5, 10.0)


def test_cut_tree_rejects_malformed_linkage(cluster_data):
    X, n, p = cluster_data
    linkage = agglomerative_cluster(X, LinkageMethod.SINGLE, DistanceMetric.EUCLIDEAN)

    # Too few rows for the requested cut; the same prefix still cuts coarser.
    with pytest.raises(ValueError, match="rows"):
        cut_tree(linkage[:2], n, 1)
    assert len(cut_tree(linkage[:2], n, n - 2)) == n

    # A cluster id that does not exist yet at its step (0-based n at merge 0).
    bad = linkage.copy()
    bad[0, 1] = n
    with pytest.raises(ValueError, match="does not exist"):
        cut_tree(bad, n, 2)

    # A self-merge.
    bad = linkage.copy()
    bad[0, 1] = bad[0, 0]
    with pytest.raises(ValueError, match="itself"):
        cut_tree(bad, n, 2)

    # An id consumed twice.
    bad = linkage.copy()
    bad[1, 0] = linkage[0, 0]
    with pytest.raises(ValueError, match="already consumed"):
        cut_tree(bad, n, 2)


# ---------------------------------------------------------------------------
# Backend line
# ---------------------------------------------------------------------------

def test_verbose_default_is_silent(cluster_data, capfd):
    """The backend's allocation line prints only on request."""
    import ctypes
    import sys
    X, n, p = cluster_data

    def c_stdout():
        # The line is written by the C++ backend; flush the C stdio buffer before reading.
        # CDLL(None) is the running process on POSIX; Windows has no such handle, so the
        # UCRT shared by CPython and the MSVC-built extension is loaded by name.
        libc = ctypes.CDLL("ucrtbase" if sys.platform == "win32" else None)
        libc.fflush(None)
        return capfd.readouterr().out

    agglomerative_cluster(X, LinkageMethod.WARD, DistanceMetric.EUCLIDEAN)
    assert "allocated" not in c_stdout()
    agglomerative_cluster(X, LinkageMethod.WARD, DistanceMetric.EUCLIDEAN, verbose=True)
    assert "allocated" in c_stdout()


# ---------------------------------------------------------------------------
# A memory-mapped matrix
# ---------------------------------------------------------------------------

def test_a_memory_mapped_matrix_gives_the_merges_of_the_array(tmp_path):
    from trexselector.utils import AccessMode, MemoryMappedMatrix
    rng = np.random.default_rng(9)
    data = np.asfortranarray(rng.standard_normal((18, 4)))
    filename = str(tmp_path / "rows.bin")
    MemoryMappedMatrix.from_array(data, filename)
    mapped = MemoryMappedMatrix(filename, 18, 4, AccessMode.READ_ONLY)
    for method in (LinkageMethod.SINGLE, LinkageMethod.AVERAGE, LinkageMethod.WARD):
        in_memory = agglomerative_cluster(data, method)
        from_file = agglomerative_cluster(mapped, method)
        np.testing.assert_array_equal(from_file[:, [0, 1, 3]], in_memory[:, [0, 1, 3]])
        np.testing.assert_allclose(from_file[:, 2], in_memory[:, 2], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="use_memory_mapping must be True"):
        agglomerative_cluster(mapped, LinkageMethod.SINGLE, use_memory_mapping=False)


def test_the_verbose_line_of_the_clustering_reaches_sys_stdout(cluster_data, capsys):
    X, n, p = cluster_data
    agglomerative_cluster(X, LinkageMethod.WARD, DistanceMetric.EUCLIDEAN, verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert any("[Backend]" in line for line in lines)
    assert all(lines), "no empty line behind a line of the clustering"
