"""
Tests for utility functions: MemoryMappedMatrix and the OpenMP helpers.
"""
import os
import re
import sys
import tempfile

import numpy as np
import pytest

import trexselector as tsn
from trexselector.utils import (
    AccessMode,
    MemoryMappedMatrix,
    MemoryMappedMatrixInfo,
    get_max_threads,
    get_temp_dir,
    library_version,
    set_num_threads,
    set_temp_dir,
)


# ---------------------------------------------------------------------------
# MemoryMappedMatrix round-trip
# ---------------------------------------------------------------------------

def test_memmap_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    X = rng.standard_normal((15, 4)).astype(np.float64)
    filename = str(tmp_path / "test_mat.bin")
    mmap = MemoryMappedMatrix.from_array(X, filename)
    assert mmap.rows() == 15
    assert mmap.cols() == 4
    assert mmap.size() == 15 * 4
    assert np.allclose(mmap.to_numpy(), X)


def test_memmap_to_numpy_shape(tmp_path):
    X = np.eye(5, dtype=np.float64)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "eye.bin"))
    arr = mmap.to_numpy()
    assert arr.shape == (5, 5)


def test_memmap_to_numpy_values(tmp_path):
    X = np.arange(12, dtype=np.float64).reshape(3, 4)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "arange.bin"))
    assert np.allclose(mmap.to_numpy(), X)


def test_memmap_readonly_mode(tmp_path):
    X = np.ones((4, 3), dtype=np.float64)
    filename = str(tmp_path / "readonly.bin")
    MemoryMappedMatrix.from_array(X, filename)  # write first
    mmap_ro = MemoryMappedMatrix(filename, 4, 3, AccessMode.READ_ONLY)
    assert mmap_ro.rows() == 4
    assert mmap_ro.cols() == 3


def test_memmap_readonly_view_is_not_writable(tmp_path):
    X = np.arange(12.0, dtype=np.float64).reshape(4, 3)
    filename = str(tmp_path / "readonly_view.bin")
    writable = MemoryMappedMatrix.from_array(X, filename).to_numpy()
    assert writable.flags.writeable

    view = MemoryMappedMatrix(filename, 4, 3, AccessMode.READ_ONLY).to_numpy()
    assert view.flags.f_contiguous
    assert not view.flags.writeable
    np.testing.assert_array_equal(view, X)
    # NumPy refuses to write through the view, and the flag cannot be set again.
    with pytest.raises(ValueError):
        view[0, 0] = 5.0
    with pytest.raises(ValueError):
        view.setflags(write=True)
    assert not view[:, 1:].flags.writeable


def test_from_array_rejects_1d(tmp_path):
    with pytest.raises(ValueError, match="must be a two-dimensional array. Got: ndim = 1"):
        MemoryMappedMatrix.from_array(np.array([1.0, 2.0]), str(tmp_path / "bad.bin"))


def test_from_array_rejects_3d(tmp_path):
    with pytest.raises(ValueError, match="must be a two-dimensional array. Got: ndim = 3"):
        MemoryMappedMatrix.from_array(np.ones((2, 3, 4)), str(tmp_path / "bad3d.bin"))


# ---------------------------------------------------------------------------
# MemoryMappedMatrix element access: __getitem__ / __setitem__
# ---------------------------------------------------------------------------

def test_memmap_getitem_returns_correct_value(tmp_path):
    X = np.arange(12.0, dtype=np.float64).reshape(3, 4)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "getitem.bin"))
    assert mmap[0, 0] == pytest.approx(X[0, 0])
    assert mmap[1, 2] == pytest.approx(X[1, 2])
    assert mmap[2, 3] == pytest.approx(X[2, 3])


def test_memmap_setitem_modifies_element(tmp_path):
    X = np.zeros((4, 3), dtype=np.float64)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "setitem.bin"))
    mmap[1, 2] = 99.0
    assert mmap.to_numpy()[1, 2] == pytest.approx(99.0)
    # Neighbors untouched
    assert mmap.to_numpy()[0, 2] == pytest.approx(0.0)
    assert mmap.to_numpy()[1, 1] == pytest.approx(0.0)


def test_memmap_setitem_readonly_raises(tmp_path):
    X = np.ones((3, 3), dtype=np.float64)
    filename = str(tmp_path / "ro_write.bin")
    MemoryMappedMatrix.from_array(X, filename)
    mmap_ro = MemoryMappedMatrix(filename, 3, 3, AccessMode.READ_ONLY)
    with pytest.raises(Exception):
        mmap_ro[0, 0] = 5.0


def test_memmap_reads_by_negative_indices_and_slices(tmp_path):
    X = np.arange(12.0, dtype=np.float64).reshape(3, 4)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "slices.bin"))
    # Two ints give one element, and a negative index counts from the end
    assert mmap[-1, -1] == X[-1, -1]
    assert mmap[-3, 1] == X[0, 1]
    assert isinstance(mmap[0, 0], float)
    # An index with a slice gives a copy of the block, two-dimensional as a block assignment takes it
    np.testing.assert_array_equal(mmap[0:2, 1:4], X[0:2, 1:4])
    np.testing.assert_array_equal(mmap[:, :], X)
    np.testing.assert_array_equal(mmap[1, :], X[1:2, :])
    np.testing.assert_array_equal(mmap[:, -1], X[:, 3:4])
    np.testing.assert_array_equal(mmap[-2:, :2], X[-2:, :2])
    assert mmap[0:0, :].shape == (0, 4)
    block = mmap[0:2, 0:2]
    block[0, 0] = -1.0                                    # a copy: the file keeps its value
    assert mmap[0, 0] == X[0, 0]
    # An integer of NumPy and any object with __index__ is an index, as in 1.0.3
    assert mmap[np.int64(1), np.int64(2)] == X[1, 2]
    assert mmap[np.argmax(X[:, 0]), 0] == X[2, 0]
    assert [mmap[i, 1] for i in np.arange(3)] == X[:, 1].tolist()
    assert mmap[np.int32(-1), np.uint8(3)] == X[2, 3]
    np.testing.assert_array_equal(mmap[np.int64(1), :], X[1:2, :])
    with pytest.raises(IndexError):
        _ = mmap[2**70, 0]
    with pytest.raises(IndexError):
        _ = mmap[np.int64(3), 0]
    with pytest.raises(IndexError, match=re.escape("MemoryMappedMatrix: element (-4, 0) is out of bounds of the "
                                                   "3 x 4 matrix.")):
        _ = mmap[-4, 0]
    with pytest.raises(IndexError, match=re.escape("MemoryMappedMatrix: the row index 3 is out of bounds of the "
                                                   "3 x 4 matrix.")):
        _ = mmap[3, :]
    with pytest.raises(IndexError, match=re.escape("MemoryMappedMatrix: the column index 4 is out of bounds")):
        _ = mmap[0:1, 4]
    with pytest.raises(ValueError, match=re.escape("MemoryMappedMatrix: a slice must have the step 1. Got: step = 2")):
        _ = mmap[::2, :]
    with pytest.raises(TypeError, match=re.escape("MemoryMappedMatrix: an index must be an int or a slice. Got: an "
                                                  "object of the type float")):
        _ = mmap[0.5, :]
    with pytest.raises(TypeError):
        _ = mmap[0.5, 0]
    with pytest.raises(IndexError, match=re.escape("MemoryMappedMatrix: the index must be a pair (row, column). "
                                                   "Got: a tuple of length 3")):
        _ = mmap[0, 0, 0]


def test_memmap_getitem_out_of_bounds(tmp_path):
    X = np.zeros((3, 3), dtype=np.float64)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "bounds.bin"))
    with pytest.raises(Exception):
        _ = mmap[3, 0]  # row == rows (0-based)
    with pytest.raises(Exception):
        _ = mmap[0, 3]  # col == cols (0-based)


# ---------------------------------------------------------------------------
# MemoryMappedMatrix block write: __setitem__ (slice) and write_block()
# ---------------------------------------------------------------------------

def test_memmap_setitem_block_roundtrip(tmp_path):
    X = np.zeros((6, 8), dtype=np.float64)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "block.bin"))
    block = np.arange(12.0, dtype=np.float64).reshape(3, 4)
    mmap[0:3, 1:5] = block
    result = mmap.to_numpy()[0:3, 1:5]
    assert np.allclose(result, block)
    # Neighboring region must be untouched
    assert np.allclose(mmap.to_numpy()[3:, :], 0.0)
    assert np.allclose(mmap.to_numpy()[:, 0:1], 0.0)


def test_memmap_setitem_mixed_int_slice(tmp_path):
    X = np.zeros((5, 6), dtype=np.float64)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "mixed.bin"))
    # Single row written as 1-row block (int index treated as degenerate slice)
    row_data = np.arange(6.0, dtype=np.float64).reshape(1, 6)
    mmap[2:3, 0:6] = row_data
    assert np.allclose(mmap.to_numpy()[2:3, :], row_data)
    # Single column written as 1-col block
    col_data = np.arange(5.0, dtype=np.float64).reshape(5, 1)
    mmap[0:5, 3:4] = col_data
    assert np.allclose(mmap.to_numpy()[:, 3:4], col_data)


def test_memmap_setitem_block_readonly_raises(tmp_path):
    X = np.ones((4, 4), dtype=np.float64)
    filename = str(tmp_path / "ro_block.bin")
    MemoryMappedMatrix.from_array(X, filename)
    mmap_ro = MemoryMappedMatrix(filename, 4, 4, AccessMode.READ_ONLY)
    with pytest.raises(RuntimeError):
        mmap_ro[0:2, 0:2] = np.zeros((2, 2), dtype=np.float64)


def test_memmap_setitem_block_shape_mismatch(tmp_path):
    X = np.zeros((5, 5), dtype=np.float64)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "mismatch.bin"))
    with pytest.raises(ValueError):
        mmap[0:3, 0:3] = np.zeros((2, 3), dtype=np.float64)  # wrong row count
    with pytest.raises(ValueError):
        mmap[0:3, 0:3] = np.zeros((3, 2), dtype=np.float64)  # wrong col count


def test_memmap_setitem_block_out_of_bounds(tmp_path):
    X = np.zeros((4, 4), dtype=np.float64)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "oob_block.bin"))
    with pytest.raises(Exception):
        mmap[2:5, 0:2] = np.zeros((3, 2), dtype=np.float64)  # row slice exceeds dims
    with pytest.raises(Exception):
        mmap[0:2, 3:6] = np.zeros((2, 3), dtype=np.float64)  # col slice exceeds dims


def test_memmap_write_block_method_roundtrip(tmp_path):
    X = np.zeros((6, 8), dtype=np.float64)
    mmap = MemoryMappedMatrix.from_array(X, str(tmp_path / "wblock.bin"))
    block = np.arange(12.0, dtype=np.float64).reshape(3, 4)
    mmap.write_block(0, 3, 1, 4, block)
    result = mmap.to_numpy()[0:3, 1:5]
    assert np.allclose(result, block)
    # Neighboring region must be untouched
    assert np.allclose(mmap.to_numpy()[3:, :], 0.0)
    assert np.allclose(mmap.to_numpy()[:, 0:1], 0.0)


def test_release_residency_writes_the_pages_and_keeps_the_matrix_and_its_views(tmp_path):
    filename = str(tmp_path / "residency.bin")
    rng = np.random.default_rng(11)
    X = np.asfortranarray(rng.standard_normal((64, 9)))
    m = MemoryMappedMatrix.create(filename, 64, 9)
    for start in range(0, 9, 3):                # a file filled block by block
        m.write_block(0, 64, start, 3, X[:, start:start + 3])
        assert m.release_residency() is None
    # the pages are in the file, read by a second mapping, and the matrix reads them again
    assert np.array_equal(MemoryMappedMatrix(filename, 64, 9, AccessMode.READ_ONLY).to_numpy(), X)
    view = m.to_numpy()
    m.release_residency()                       # a live view stays valid
    assert np.array_equal(view, X) and m.is_open()
    view[3, 4] = -7.0
    m.release_residency()
    assert m[3, 4] == -7.0
    del view
    # a file opened for reading, and a closed matrix
    read_only = MemoryMappedMatrix(filename, 64, 9, AccessMode.READ_ONLY)
    read_only.release_residency()
    assert read_only[3, 4] == -7.0
    m.close()
    m.release_residency()
    assert not m.is_open()


def test_memmap_write_block_refuses_a_wrong_shape_a_block_outside_and_a_read_only_file(tmp_path):
    filename = str(tmp_path / "wblock_refused.bin")
    mmap = MemoryMappedMatrix.from_array(np.zeros((4, 5)), filename)
    block = np.ones((2, 2))
    with pytest.raises(ValueError, match="the block is 3 x 2"):
        mmap.write_block(0, 3, 0, 2, block)
    with pytest.raises(IndexError, match="the block exceeds the"):
        mmap.write_block(3, 2, 0, 2, block)
    with pytest.raises(IndexError, match="the block exceeds the"):
        mmap.write_block(0, 2, 4, 2, block)
    assert np.all(mmap.to_numpy() == 0.0)
    mmap.close()
    reader = MemoryMappedMatrix(filename, 4, 5, AccessMode.READ_ONLY)
    with pytest.raises(RuntimeError, match="READ_ONLY"):
        reader.write_block(0, 2, 0, 2, block)


# ---------------------------------------------------------------------------
# MemoryMappedMatrix helpers: from_array(), create(), info(), close(), unlink()
# ---------------------------------------------------------------------------

def test_from_array_writes_the_file_and_returns_the_open_matrix(tmp_path):
    rng = np.random.default_rng(11)
    X = np.asfortranarray(rng.standard_normal((6, 4)))
    filename = str(tmp_path / "from_array.bin")
    m = MemoryMappedMatrix.from_array(X, filename)
    assert isinstance(m, MemoryMappedMatrix)
    assert (m.rows(), m.cols(), m.size()) == (6, 4, 24)
    assert m.mode() == AccessMode.READ_WRITE
    assert m.is_open()
    assert m.filename() == filename
    np.testing.assert_array_equal(m.to_numpy(), X)
    assert os.path.getsize(filename) == 6 * 4 * 8
    # the keywords carry the names of the arguments
    k = MemoryMappedMatrix.from_array(data=X, filename=str(tmp_path / "keywords.bin"))
    np.testing.assert_array_equal(k.to_numpy(), X)


@pytest.mark.parametrize("name, data", [
    ("row-major", np.arange(12.0).reshape(3, 4)),
    ("float32", np.linspace(0.0, 1.0, 12, dtype=np.float32).reshape(3, 4)),
    ("integers", np.arange(12).reshape(4, 3)),
    ("booleans", np.eye(3, dtype=bool)),
    ("a slice", np.arange(40.0).reshape(5, 8)[::2, 1::3]),
    ("another byte order", np.arange(6.0).reshape(2, 3).astype(">f8")),
    ("nested lists", [[1, 2.5], [3, 4], [5, 6]]),
])
def test_from_array_takes_any_real_array(tmp_path, name, data):
    filename = str(tmp_path / "any.bin")
    m = MemoryMappedMatrix.from_array(data, filename)
    expected = np.asarray(data, dtype=np.float64)
    assert (m.rows(), m.cols()) == expected.shape
    view = m.to_numpy()
    assert view.flags.f_contiguous and view.dtype == np.float64
    np.testing.assert_array_equal(view, expected)


def test_from_array_replaces_a_file_that_exists(tmp_path):
    filename = str(tmp_path / "replaced.bin")
    MemoryMappedMatrix.from_array(np.ones((5, 5)), filename).close()
    # a row-major array is converted on the way, a column-major one is read as it is
    for data in (np.full((2, 3), 4.0), np.asfortranarray(np.full((4, 2), 7.0)), np.arange(30.0).reshape(6, 5)):
        m = MemoryMappedMatrix.from_array(data, filename)
        assert os.path.getsize(filename) == data.size * 8
        np.testing.assert_array_equal(m.to_numpy(), data)
        m.close()


def test_from_array_refuses_what_is_no_real_matrix_with_entries(tmp_path):
    filename = str(tmp_path / "refused.bin")
    with pytest.raises(ValueError, match="the matrix has no entries"):
        MemoryMappedMatrix.from_array(np.empty((0, 3)), filename)
    with pytest.raises(ValueError, match="the matrix has no entries"):
        MemoryMappedMatrix.from_array(np.empty((3, 0), dtype=np.float32), filename)
    with pytest.raises(TypeError, match="data must hold real numbers. Got: dtype = complex128"):
        MemoryMappedMatrix.from_array(np.ones((2, 2), dtype=complex), filename)
    with pytest.raises(TypeError, match="data must hold real numbers"):
        MemoryMappedMatrix.from_array(np.array([["a", "b"]]), filename)
    # nothing was written on the way
    assert not os.path.exists(filename)


def test_create_gives_zeros_and_refuses_a_file_that_exists(tmp_path):
    filename = str(tmp_path / "zeros.bin")
    m = MemoryMappedMatrix.create(filename, 3, 5)
    assert (m.rows(), m.cols(), m.mode(), m.is_open()) == (3, 5, AccessMode.READ_WRITE, True)
    assert os.path.getsize(filename) == 3 * 5 * 8
    assert all(m[i, j] == 0.0 for i in range(3) for j in range(5))
    m[1, 2] = 7.0
    with pytest.raises(RuntimeError, match="exists"):
        MemoryMappedMatrix.create(filename, 3, 5)
    assert m[1, 2] == 7.0
    m.close()
    # the constructor opens the file as it is, and overwrite=True starts from zeros again
    opened = MemoryMappedMatrix(filename, 3, 5)
    assert opened[1, 2] == 7.0
    opened.close()
    again = MemoryMappedMatrix.create(filename, 2, 2, overwrite=True)
    assert again[1, 1] == 0.0
    assert os.path.getsize(filename) == 2 * 2 * 8


def test_info_reports_the_facts_also_for_a_closed_matrix(tmp_path):
    filename = str(tmp_path / "facts.bin")
    m = MemoryMappedMatrix.from_array(np.ones((3, 2)), filename)
    info = m.info()
    assert isinstance(info, MemoryMappedMatrixInfo)
    assert (info.filename, info.rows, info.cols, info.bytes) == (filename, 3, 2, 48)
    assert info.mode == AccessMode.READ_WRITE
    assert info.is_open is True
    assert repr(info) == (f"MemoryMappedMatrixInfo(filename={filename!r}, rows=3, cols=2, bytes=48, "
                          "mode=AccessMode.READ_WRITE, is_open=True)")
    with pytest.raises(AttributeError):
        info.rows = 5
    m.close()
    closed = m.info()
    assert closed.is_open is False
    assert (closed.filename, closed.rows, closed.cols, closed.bytes) == (filename, 3, 2, 48)
    # the info object is a record of its moment
    assert info.is_open is True
    reader = MemoryMappedMatrix(filename, 3, 2, AccessMode.READ_ONLY)
    assert reader.mode() == AccessMode.READ_ONLY
    assert reader.info().mode == AccessMode.READ_ONLY
    assert "mode=AccessMode.READ_ONLY" in repr(reader.info())


def test_close_writes_the_file_and_leaves_a_closed_handle(tmp_path):
    filename = str(tmp_path / "closed.bin")
    m = MemoryMappedMatrix.create(filename, 2, 2)
    m[0, 1] = 3.5
    m.close()
    assert not m.is_open()
    assert (m.rows(), m.cols(), m.size(), m.filename(), m.mode()) == (2, 2, 4, filename, AccessMode.READ_WRITE)
    for access in (lambda: m[0, 1], lambda: m.to_numpy(), lambda: m.__setitem__((0, 0), 1.0),
                   lambda: m.write_block(0, 1, 0, 1, np.ones((1, 1)))):
        with pytest.raises(RuntimeError, match="is closed"):
            access()
    m.close()                                  # a second call does nothing
    assert os.path.exists(filename)
    assert MemoryMappedMatrix(filename, 2, 2, AccessMode.READ_ONLY)[0, 1] == 3.5


def test_unlink_removes_the_file_and_says_whether_one_was_there(tmp_path):
    filename = str(tmp_path / "unlinked.bin")
    m = MemoryMappedMatrix.create(filename, 2, 2)
    assert m.unlink() is True
    assert not os.path.exists(filename)
    assert not m.is_open()
    assert m.unlink() is False                 # the file was already gone
    with pytest.raises(RuntimeError, match="is closed"):
        m.to_numpy()
    # a closed matrix still removes its file
    k = MemoryMappedMatrix.create(filename, 2, 2)
    k.close()
    assert os.path.exists(filename)
    assert k.unlink() is True
    assert not os.path.exists(filename)


def test_close_and_unlink_are_refused_while_a_view_is_alive(tmp_path):
    filename = str(tmp_path / "viewed.bin")
    m = MemoryMappedMatrix.from_array(np.arange(6.0).reshape(2, 3), filename)
    view = m.to_numpy()
    with pytest.raises(BufferError, match=r"MemoryMappedMatrix: close\(\): 1 view of to_numpy\(\) is still alive"):
        m.close()
    with pytest.raises(BufferError, match=r"MemoryMappedMatrix: unlink\(\): 1 view of to_numpy\(\) is still alive"):
        m.unlink()
    assert m.is_open()
    assert os.path.exists(filename)
    second = m.to_numpy()
    with pytest.raises(BufferError, match=r"2 views of to_numpy\(\) are still alive"):
        m.close()
    del second
    # an array derived from a view reads the mapping as well
    column = view[:, 1]
    del view
    with pytest.raises(BufferError, match="1 view of"):
        m.close()
    assert column[1] == 4.0
    del column
    m.close()
    assert not m.is_open()
    assert m.unlink() is True


def test_a_view_keeps_the_matrix_alive_without_its_handle(tmp_path):
    X = np.asfortranarray(np.arange(20.0).reshape(4, 5))
    view = MemoryMappedMatrix.from_array(X, str(tmp_path / "kept.bin")).to_numpy()
    np.testing.assert_array_equal(view, X)
    view[2, 3] = -1.0
    assert view[2, 3] == -1.0


def test_a_selector_that_holds_the_view_blocks_close(tmp_path):
    rng = np.random.default_rng(3)
    X = np.asfortranarray(rng.standard_normal((40, 12)))
    y = X[:, 0] - X[:, 1] + rng.standard_normal(40)
    m = MemoryMappedMatrix.from_array(X, str(tmp_path / "design.bin"))
    selector = tsn.TRexSelector(m.to_numpy(), y, tsn.TRexControl(tFDR=0.2, seed=1, verbose=False))
    with pytest.raises(BufferError, match="1 view of to_numpy\\(\\) is still alive"):
        m.close()
    del selector
    m.close()
    assert not m.is_open()


# ---------------------------------------------------------------------------
# OpenMP utilities
# ---------------------------------------------------------------------------

def test_get_max_threads_positive():
    t = get_max_threads()
    assert isinstance(t, int)
    assert t >= 1


def test_set_num_threads_no_exception():
    set_num_threads(1)  # should not raise


def test_default_thread_budget_is_one_and_the_setter_validates():
    from trexselector.utils import get_num_threads
    assert get_num_threads() == 1
    assert set_num_threads(2) == 1
    assert get_num_threads() == 2
    assert set_num_threads(1) == 2
    assert get_num_threads() == 1
    with pytest.raises(ValueError):
        set_num_threads(0)
    assert get_num_threads() == 1


def test_n_threads_argument_of_the_kernels():
    import trexselector as tsn
    from trexselector.ml_methods import (
        ElasticNet, ElasticNetCV, LpNormScaler, PCA, RidgeCV, Ridge, SVD, ZScoreScaler,
    )
    from trexselector.ml_methods.clustering import LinkageMethod, agglomerative_cluster

    X = np.asfortranarray(np.random.default_rng(3).standard_normal((50, 6)))
    y = np.ascontiguousarray(X[:, 0] + 0.1 * np.random.default_rng(4).standard_normal(50))

    # None is the library's default budget; a budget is an object option
    assert ZScoreScaler().get_num_threads() == 1
    assert ZScoreScaler(n_threads=2).get_num_threads() == 2
    assert LpNormScaler(n_threads=3).get_num_threads() == 3
    assert RidgeCV(low_memory=False, n_threads=2).get_num_threads() == 2
    assert ElasticNet(low_memory=False, n_threads=2).get_num_threads() == 2
    assert ElasticNetCV(low_memory=False, n_threads=2).get_num_threads() == 2
    assert SVD(n_threads=2).get_num_threads() == 2
    assert PCA(n_threads=2).get_num_threads() == 2
    with pytest.raises(ValueError):
        ZScoreScaler(n_threads=0)
    with pytest.raises(ValueError):
        agglomerative_cluster(X, LinkageMethod.AVERAGE, n_threads=0)

    # A budget changes no result
    l1 = agglomerative_cluster(X, LinkageMethod.AVERAGE)
    l2 = agglomerative_cluster(X, LinkageMethod.AVERAGE, n_threads=2)
    np.testing.assert_array_equal(l1, l2)
    d1 = tsn.normalize_design(X, y)
    d2 = tsn.normalize_design(X, y, n_threads=2)
    np.testing.assert_array_equal(d1.X, d2.X)
    np.testing.assert_array_equal(Ridge.solve(X, y, 0.5, n_threads=2),
                                  Ridge.solve(X, y, 0.5))


def test_set_num_threads_restore():
    original = get_max_threads()
    set_num_threads(1)
    set_num_threads(original)


def test_set_temp_dir_moves_the_memory_mapped_dummies(tmp_path):
    rng = np.random.default_rng(5)
    X = np.asfortranarray(rng.standard_normal((40, 20)))
    y = 2.0 * X[:, 0] + rng.standard_normal(40)
    control = tsn.TRexControl()
    control.K = 4
    control.use_memory_mapping = True
    try:
        missing = tmp_path / "missing"
        with pytest.raises(ValueError, match=re.escape(f"'{missing}' does not exist")):
            set_temp_dir(str(missing))                      # refused at once
        gone = tmp_path / "gone"
        gone.mkdir()
        set_temp_dir(str(gone))
        gone.rmdir()                                        # the folder vanishes after the setter
        with pytest.raises(RuntimeError, match=re.escape(f"temporary directory '{gone}', which does not exist")):
            control.tFDR = 0.2
            control.seed = 1
            control.verbose = False
            tsn.TRexSelector(X, y, control).select()
        set_temp_dir(str(tmp_path))
        control.tFDR = 0.2
        control.seed = 1
        control.verbose = False
        sel = tsn.TRexSelector(X, y, control)
        sel.select()
        del sel
    finally:
        set_temp_dir("")                                    # back to the system default
    assert not list(tmp_path.glob("trex_memmap_*"))         # the run removed its files


def test_get_temp_dir_tells_the_directory_in_use(tmp_path):
    assert os.path.samefile(get_temp_dir(), tempfile.gettempdir())        # the system default
    try:
        set_temp_dir(str(tmp_path))
        assert get_temp_dir() == str(tmp_path)
        with pytest.raises(ValueError, match="does not exist or is no directory"):
            set_temp_dir(str(tmp_path / "missing"))
        assert get_temp_dir() == str(tmp_path)                            # a refusal changes nothing
    finally:
        set_temp_dir("")
    assert os.path.samefile(get_temp_dir(), tempfile.gettempdir())


def test_the_import_sets_the_openmp_variable_only_when_it_is_unset():
    import subprocess
    import sys
    code = "import os, trexselector; print(os.environ['KMP_DUPLICATE_LIB_OK'])"
    environment = {key: value for key, value in os.environ.items() if key != "KMP_DUPLICATE_LIB_OK"}
    unset = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True, check=True)
    assert unset.stdout.strip() == "TRUE"
    # A value of the user stays as it is ("1" allows two runtimes as "TRUE" does)
    kept = subprocess.run([sys.executable, "-c", code], env=environment | {"KMP_DUPLICATE_LIB_OK": "1"},
                          capture_output=True, text=True, check=True)
    assert kept.stdout.strip() == "1"


def test_library_version_tells_the_version_of_the_cpp_library():
    version = library_version()
    assert isinstance(version, str)
    assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version), version


def test_an_element_write_counts_a_negative_index_from_the_end(tmp_path):
    """An element write takes a negative index as a read does, and refuses one beyond the matrix."""
    m = MemoryMappedMatrix.from_array(np.asfortranarray(np.arange(12.0).reshape(4, 3)), str(tmp_path / "m.bin"))
    m[-1, 0] = 5.0
    assert m[3, 0] == 5.0 and m[-1, 0] == 5.0
    m[0, -1] = 7.0
    assert m[0, 2] == 7.0
    with pytest.raises(IndexError, match="out of bounds"):
        m[-5, 0] = 1.0
    m.close()


def test_an_open_keeps_a_file_that_holds_data_as_it_is(tmp_path):
    """The constructor refuses a file that holds data of another size, and the file keeps its bytes."""
    data = np.asfortranarray(np.arange(20.0).reshape(4, 5))
    path = str(tmp_path / "data.bin")
    MemoryMappedMatrix.from_array(data, path).close()
    with pytest.raises(RuntimeError, match="has 160 bytes, and the 2 x 3 matrix needs 48"):
        MemoryMappedMatrix(path, 2, 3)
    with pytest.raises(ValueError, match="rows and cols must be >= 1"):
        MemoryMappedMatrix(path, 0, 3)
    assert os.path.getsize(path) == 160


def test_from_array_replaces_a_mapped_file(tmp_path):
    """from_array() replaces a file while another mapping of it is open, and that mapping keeps its own bytes.
    Only Windows may refuse (Server 2022 does), and then the file stays and the text names the cause."""
    data = np.asfortranarray(np.arange(20.0).reshape(4, 5))
    path = str(tmp_path / "data.bin")
    MemoryMappedMatrix.from_array(data, path).close()
    first = MemoryMappedMatrix(path, 4, 5)
    try:
        second = MemoryMappedMatrix.from_array(np.asfortranarray(np.ones((2, 3))), path)
    except RuntimeError as error:
        assert sys.platform == "win32", str(error)
        assert "could not replace '" in str(error)
        assert "close that matrix first (mem_close() in R, MemoryMappedMatrix.close() in Python)." in str(error)
        assert os.path.getsize(path) == 160
    else:
        np.testing.assert_array_equal(second.to_numpy(), np.ones((2, 3)))
        assert os.path.getsize(path) == 48
        second.close()
    assert first[3, 4] == 19.0
    first.close()


def test_unlink_removes_a_file_that_a_second_matrix_maps(tmp_path):
    """unlink() removes a file while a second matrix of it is open, and that matrix keeps its own bytes. Only
    Windows may refuse (Server 2022 does), and then the file stays and the text names the cause."""
    path = str(tmp_path / "data.bin")
    first = MemoryMappedMatrix.from_array(np.asfortranarray(np.arange(20.0).reshape(4, 5)), path)
    second = MemoryMappedMatrix(path, 4, 5)
    try:
        removed = second.unlink()
    except RuntimeError as error:
        assert sys.platform == "win32", str(error)
        assert "could not remove '" in str(error)
        assert "close that matrix first (mem_close() in R, MemoryMappedMatrix.close() in Python)." in str(error)
        assert os.path.getsize(path) == 160
    else:
        assert removed is True
        assert not os.path.exists(path)
    assert first[3, 4] == 19.0
    first.close()


def test_the_in_place_writers_meet_the_claims_of_overlapping_views():
    """A selector claims the memory of its design: a second selector on an overlapping view is refused, one on
    the columns beside it is not, and a scaler refuses to transform the held design in place."""
    from trexselector.ml_methods import ZScoreScaler
    rng = np.random.default_rng(4)
    X = np.asfortranarray(rng.standard_normal((40, 30)) + 2.0)
    y = X[:, 3] + rng.standard_normal(40)
    control = tsn.TRexControl(K=3, seed=1, verbose=False)
    scaler = ZScoreScaler()
    scaler.fit(X[:, :20])
    first = tsn.TRexSelector(X[:, :20], y, control)
    with pytest.raises(RuntimeError, match="is already held by another live"):
        tsn.TRexSelector(X[:, 10:], y, control)
    tsn.TRexSelector(X[:, 20:], y, control)
    with pytest.raises(RuntimeError, match="is held by a live T-Rex selector"):
        scaler.transform_inplace(X[:, :20])
    first.select()
    scaler.transform_inplace(X[:, :20])
