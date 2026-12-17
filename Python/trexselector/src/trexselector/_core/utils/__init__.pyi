"""
Utility classes and functions
"""
from __future__ import annotations
import numpy
import numpy.typing
import typing
__all__: list[str] = ['AccessMode', 'MemoryMappedMatrix', 'MemoryMappedMatrixInfo', 'READ_ONLY', 'READ_WRITE', 'get_max_threads', 'get_num_threads', 'get_temp_dir', 'library_version', 'set_num_threads', 'set_temp_dir']
class AccessMode:
    """
    Access mode of a MemoryMappedMatrix.

    Members:

      READ_ONLY : Open the file in read-only mode.

      READ_WRITE : Open the file in read-write mode.
    """
    READ_ONLY: typing.ClassVar[AccessMode]  # value = <AccessMode.READ_ONLY: 0>
    READ_WRITE: typing.ClassVar[AccessMode]  # value = <AccessMode.READ_WRITE: 1>
    __members__: typing.ClassVar[dict[str, AccessMode]]  # value = {'READ_ONLY': <AccessMode.READ_ONLY: 0>, 'READ_WRITE': <AccessMode.READ_WRITE: 1>}
    @typing.overload
    def __eq__(self, other: AccessMode) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: AccessMode) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class MemoryMappedMatrix:
    """
    Column-major matrix of doubles backed by a memory-mapped file: elements and blocks are read
    and written in place on disk, and to_numpy() gives a zero-copy view for the out-of-core
    paths.

    AccessMode.READ_WRITE (the default) serves every use. The view of a file opened with
    AccessMode.READ_ONLY is not writable, so it is accepted where nothing is written into the
    matrix (a selector under ScalingMode.NONE, a T-solver with normalize=False and
    intercept=False, the fits that only read) and refused with ValueError or TypeError
    everywhere else.

    A file serves one writer at a time. Do not run several selectors or T-solvers that
    standardize the file in place on one file at the same time, neither through a second
    handle in one process nor in several processes. Each would change the data the other
    works on, and the results come out wrong. To use one design in several processes at
    once, pre-normalize it with normalize_design(), open the file with AccessMode.READ_ONLY
    and run every selector under ScalingMode.NONE.

    The constructor creates a file or opens one that exists as it is, and a file that holds data
    of another size raises RuntimeError. from_array() writes an
    array into a file, and create() allocates a new file of zeros. close() releases the
    mapping before the object is deleted, and unlink() removes the file as well. Both are
    refused with BufferError while a view of to_numpy() is alive.

    References
    ----------
    F. Scheidt, J. Machkour, and M. Muma, "Solving FDR-controlled sparse regression problems
      with five million variables on a laptop," in Proc. IEEE 9th Int. Workshop Comput. Adv.
      Multi-Sensor Adapt. Process. (CAMSAP), 2023, pp. 116–120,
      doi: 10.1109/CAMSAP58249.2023.10403478.
    """
    @staticmethod
    def create(filename: str, rows: typing.SupportsInt | typing.SupportsIndex, cols: typing.SupportsInt | typing.SupportsIndex, overwrite: bool = False) -> MemoryMappedMatrix:
        """
        Create a new backing file filled with zeros and open it with AccessMode.READ_WRITE. The constructor opens a file that exists as it is and refuses one of another size. create() always starts from zeros, and it raises RuntimeError for a file that exists unless overwrite is True, which replaces the file. Windows can refuse to replace a file that an open matrix maps, so close that matrix first.
        """
    @staticmethod
    def from_array(data: typing.Any, filename: str) -> MemoryMappedMatrix:
        """
        Write a 2D array into a backing file and open it with AccessMode.READ_WRITE. A file that exists is replaced. Windows can refuse to replace a file that an open matrix maps, so close that matrix first. A float64 array in column-major (Fortran) layout is read without a copy, and any other real array is written through the mapping without a temporary of its size. Returns the matrix with the shape and the entries of data. Raises ValueError for an array that is not 2D or has no entries, and TypeError for an array that does not hold real numbers.
        """
    def __getitem__(self, idx: tuple) -> typing.Any:
        """
        Read by integer and slice indices, 0-based, with negative indices counted from the end. Two integers (a Python int or a NumPy integer) give the element at (row, col). An index with a slice gives a copy of the block as a two-dimensional array, the shape that a block assignment takes. Slices have step 1.
        """
    def __init__(self, filename: str, rows: typing.SupportsInt | typing.SupportsIndex, cols: typing.SupportsInt | typing.SupportsIndex, mode: AccessMode = ...) -> None:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    @typing.overload
    def __setitem__(self, idx: tuple, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Write the element at (row, col): two integers, 0-based, with negative indices counted from the end, as a read takes them. Requires READ_WRITE mode.
        """
    @typing.overload
    def __setitem__(self, idx: tuple, value: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> None:
        """
        Write a 2D NumPy array into the block selected by int/slice indices. Requires READ_WRITE mode. Indices are 0-based.
        """
    def close(self) -> None:
        """
        Write the pages back to the file and release the mapping. The object stays as a closed handle: rows(), cols(), mode(), filename() and info() answer, and every access to the data raises RuntimeError. A second call does nothing. Raises BufferError while a view of to_numpy() is alive, also one that a selector or a T-solver holds, because the view reads the mapping.
        """
    def cols(self) -> int:
        """
        Number of columns.
        """
    def filename(self) -> str:
        """
        Path of the backing file.
        """
    def info(self) -> MemoryMappedMatrixInfo:
        """
        The facts of the matrix and of its file in one MemoryMappedMatrixInfo: filename, rows, cols, bytes, mode and is_open. It answers for a closed matrix as well.
        """
    def is_open(self) -> bool:
        """
        True until close() or unlink() released the mapping.
        """
    def mode(self) -> AccessMode:
        """
        Access mode the file was opened with.
        """
    def release_residency(self) -> None:
        """
        Write the changed pages to the file and let the system drop the pages of the mapping from memory. The matrix and every view of to_numpy() stay valid, and the next read loads the data from the file again. Use it after filling a large file block by block, so the written pages do not stay in memory. On Windows the pages are written and stay in memory. Does nothing for a closed matrix.
        """
    def rows(self) -> int:
        """
        Number of rows.
        """
    def size(self) -> int:
        """
        Number of entries, rows * cols.
        """
    def to_numpy(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Returns a zero-copy NumPy array view of the memory-mapped matrix. The view of a file opened with AccessMode.READ_ONLY is not writable. The view keeps the matrix alive, and close() and unlink() are refused until the view and every array derived from it are deleted. Raises RuntimeError for a closed matrix.
        """
    def unlink(self) -> bool:
        """
        Release the mapping and remove the backing file. The pages are not written back, because the file leaves. The object stays as a closed handle, as after close(). Windows can refuse to remove a file that another open matrix maps, so close that matrix first. Returns True if a file was removed and False if it was already gone. Raises BufferError while a view of to_numpy() is alive.
        """
    def write_block(self, row_start: typing.SupportsInt | typing.SupportsIndex, row_count: typing.SupportsInt | typing.SupportsIndex, col_start: typing.SupportsInt | typing.SupportsIndex, col_count: typing.SupportsInt | typing.SupportsIndex, values: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> None:
        """
        Write a 2D NumPy block into the mmap at (row_start:row_start+row_count, col_start:col_start+col_count). Requires READ_WRITE mode. Indices are 0-based.
        """
class MemoryMappedMatrixInfo:
    """
    The facts of a memory-mapped matrix and of its backing file, as MemoryMappedMatrix.info() returns them.
    """
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    @property
    def bytes(self) -> int:
        """
        Size of the matrix in bytes: rows * cols * the size of an element.
        """
    @property
    def cols(self) -> int:
        """
        Number of columns.
        """
    @property
    def filename(self) -> str:
        """
        Path of the backing file.
        """
    @property
    def is_open(self) -> bool:
        """
        False after close() or unlink().
        """
    @property
    def mode(self) -> AccessMode:
        """
        Access mode the file was opened with.
        """
    @property
    def rows(self) -> int:
        """
        Number of rows.
        """
def get_max_threads() -> int:
    """
    The threads OpenMP can run on this machine (1 in a build without OpenMP): an upper bound for a budget, not the budget itself.
    """
def get_num_threads() -> int:
    """
    The library's default thread budget, initially 1. The library is single-threaded by default: every parallel region runs on an explicit budget, a selector's random experiments and inner kernels on TRexControl.max_outer_threads / max_inner_threads, a T-solver on TSolverOptions.n_threads, and every method without an option of its own (the scalers, the clustering, the ML regressions, normalize_design) on this default budget, which their n_threads argument overrides per object.
    """
def get_temp_dir() -> str:
    """
    The directory of the library's temporary files in use: the one set_temp_dir() set, else the system default.
    """
def library_version() -> str:
    """
    The version of the TRexSelector C++ library this package is built from, as 'major.minor.patch'. The R package tells it with trex_library_version().
    """
def set_num_threads(n_threads: typing.SupportsInt | typing.SupportsIndex) -> int:
    """
    Set the library's default thread budget (>= 1) for the process and return the previous budget; see get_num_threads().
    """
def set_temp_dir(temp_dir: str) -> None:
    """
    Set the directory of the library's temporary files for the process: the memory-mapped dummy matrices of TRexControl.use_memory_mapping and the memory-mapped distance matrices of the clustering. A directory that does not exist raises ValueError. An empty string returns to the system default, the folder that the environment variable TMPDIR names.
    """
READ_ONLY: AccessMode  # value = <AccessMode.READ_ONLY: 0>
READ_WRITE: AccessMode  # value = <AccessMode.READ_WRITE: 1>
