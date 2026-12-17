// =====================================================================================
// utils_bindings.hpp - Pybind11 bindings for utility classes and functions
// =====================================================================================
#ifndef TREX_PYTHON_UTILS_BINDINGS_HPP
#define TREX_PYTHON_UTILS_BINDINGS_HPP
// =====================================================================================
/**
 * @file utils_bindings.hpp
 * @brief Pybind11 bindings for utility classes and functions.
 */
// =====================================================================================

// std includes
#include <cstddef>
#include <locale>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>

// utils includes
#include <utils/memmap/memory_mapped_matrix.hpp>
#include <utils/openmp/utils_openmp.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_temp_dir_manager.hpp>
#include <utils/version.hpp>

// =====================================================================================

namespace py = pybind11;

// =====================================================================================

/**
 * @brief Counts the live to_numpy() views of every memory-mapped matrix.
 *
 * @details A view reads the mapping directly, so close() and unlink() are
 *  refused while one is alive. The key is the address of the matrix, which
 *  stays valid for as long as a view holds the Python object of the matrix.
 */
class MemmapViewCount {
public:
    /** @brief Count one more view of the matrix. */
    static void add(const void* matrix) {
        const std::lock_guard<std::mutex> lock(mutex());
        ++counts()[matrix];
    }

    /** @brief Count one view less. The entry leaves with the last view. */
    static void remove(const void* matrix) {
        const std::lock_guard<std::mutex> lock(mutex());
        const auto it = counts().find(matrix);
        if (it != counts().end() && --it->second == 0) { counts().erase(it); }
    }

    /** @brief Number of live views of the matrix. */
    static std::size_t of(const void* matrix) {
        const std::lock_guard<std::mutex> lock(mutex());
        const auto it = counts().find(matrix);
        return it == counts().end() ? 0 : it->second;
    }

private:
    // Never destroyed: a view may be released while the interpreter shuts down
    static std::mutex& mutex() {
        static auto* m = new std::mutex();
        return *m;
    }
    static std::unordered_map<const void*, std::size_t>& counts() {
        static auto* c = new std::unordered_map<const void*, std::size_t>();
        return *c;
    }
};

/** @brief Base object of a to_numpy() view: it keeps the matrix alive and is
 *  counted until the view and every array derived from it are gone. */
struct MemmapViewToken {
    py::object owner;       ///< Python object of the matrix
    const void* matrix;     ///< key of the count
};

/**
 * @brief Refuses close() and unlink() while a to_numpy() view is alive.
 *
 * @param matrix The matrix that is about to release its mapping.
 * @param method Name of the calling method, for the message.
 *
 * @throws py::buffer_error if a view of the matrix is alive.
 */
inline void require_no_live_view(
    const trex::utils::memmap::MemoryMappedMatrix<double>& matrix, const std::string& method) {
    const std::size_t n = MemmapViewCount::of(&matrix);
    if (n > 0) {
        throw py::buffer_error(
            "MemoryMappedMatrix: " + method + "(): " + std::to_string(n) +
            (n == 1 ? " view of to_numpy() is" : " views of to_numpy() are") +
            " still alive. Delete the views and the objects that hold them first.");
    }
}

/** @brief Whether an object serves as an integer index: a Python int, a NumPy integer, any `__index__`. */
inline bool is_mmap_index(const py::object& obj) {
    return PyIndex_Check(obj.ptr()) != 0;
}

/**
 * @brief The value of an integer index.
 * @throws py::error_already_set with IndexError for a value beyond the range of an index.
 */
inline std::ptrdiff_t mmap_index_value(const py::object& obj) {
    const Py_ssize_t value = PyNumber_AsSsize_t(obj.ptr(), PyExc_IndexError);
    if (value == -1 && PyErr_Occurred()) {
        throw py::error_already_set();
    }
    return static_cast<std::ptrdiff_t>(value);
}

/**
 * @brief One index of a memory-mapped matrix as a range: an int or a slice of step 1.
 * @param obj      The index, an integer (negative: counted from the end) or a slice.
 * @param dim_size Size of the dimension.
 * @param what     The dimension as the text of an error names it, "row" or "column".
 * @param rows     Number of rows of the matrix, for the text of an error.
 * @param cols     Number of columns of the matrix, for the text of an error.
 * @return The start and the count of the range.
 * @throws py::index_error for an int outside the dimension, py::value_error for a step other than 1,
 *         py::type_error for another object.
 */
inline std::pair<std::size_t, std::size_t> mmap_index_range(const py::object& obj, std::size_t dim_size,
                                                            const char* what, std::size_t rows, std::size_t cols) {
    if (is_mmap_index(obj)) {
        auto n = mmap_index_value(obj);
        if (n < 0) n += static_cast<std::ptrdiff_t>(dim_size);
        if (n < 0 || static_cast<std::size_t>(n) >= dim_size)
            throw py::index_error(
                "MemoryMappedMatrix: the " + std::string(what) + " index " + std::string(py::str(obj)) +
                " is out of bounds of the " + std::to_string(rows) + " x " + std::to_string(cols) + " matrix.");
        return {static_cast<std::size_t>(n), 1};
    }
    if (py::isinstance<py::slice>(obj)) {
        py::ssize_t start, stop, step, slicelen;
        py::cast<py::slice>(obj).compute(
            static_cast<py::ssize_t>(dim_size), &start, &stop, &step, &slicelen);
        if (step != 1)
            throw py::value_error("MemoryMappedMatrix: a slice must have the step 1. Got: step = " +
                                  std::to_string(step));
        return {static_cast<std::size_t>(start), static_cast<std::size_t>(slicelen)};
    }
    throw py::type_error("MemoryMappedMatrix: an index must be an int or a slice. Got: an object of the type " +
                         std::string(py::str(py::type::handle_of(obj).attr("__name__"))));
}

/**
 * @brief Binds the utility structures such as memory-mapped matrices.
 *
 * @param m The Python module to bind against.
 */
inline void bind_utils_module(py::module& m) {
    using trex::utils::memmap::AccessMode;
    using trex::utils::memmap::MemoryMappedMatrix;
    using trex::utils::memmap::MemoryMappedMatrixInfo;

    py::enum_<AccessMode>(m, "AccessMode", "Access mode of a MemoryMappedMatrix.")
        .value("READ_ONLY", AccessMode::READ_ONLY, "Open the file in read-only mode.")
        .value("READ_WRITE", AccessMode::READ_WRITE, "Open the file in read-write mode.")
        .export_values();

    py::class_<MemoryMappedMatrixInfo>(m, "MemoryMappedMatrixInfo",
        "The facts of a memory-mapped matrix and of its backing file, as "
        "MemoryMappedMatrix.info() returns them.")
        .def_readonly("filename", &MemoryMappedMatrixInfo::filename, "Path of the backing file.")
        .def_readonly("rows", &MemoryMappedMatrixInfo::rows, "Number of rows.")
        .def_readonly("cols", &MemoryMappedMatrixInfo::cols, "Number of columns.")
        .def_readonly("bytes", &MemoryMappedMatrixInfo::bytes,
            "Size of the matrix in bytes: rows * cols * the size of an element.")
        .def_readonly("mode", &MemoryMappedMatrixInfo::mode,
            "Access mode the file was opened with.")
        .def_readonly("is_open", &MemoryMappedMatrixInfo::is_open,
            "False after close() or unlink().")
        .def("__repr__", [](const MemoryMappedMatrixInfo& info) {
            std::ostringstream out;
            out.imbue(std::locale::classic());
            out << "MemoryMappedMatrixInfo(filename="
                << std::string(py::repr(py::str(info.filename)))
                << ", rows=" << info.rows << ", cols=" << info.cols << ", bytes=" << info.bytes
                << ", mode=AccessMode."
                << (info.mode == AccessMode::READ_ONLY ? "READ_ONLY" : "READ_WRITE")
                << ", is_open=" << (info.is_open ? "True" : "False") << ")";
            return out.str();
        });

    py::class_<MemoryMappedMatrix<double>>(m, "MemoryMappedMatrix",
        "Column-major matrix of doubles backed by a memory-mapped file: elements and blocks are read\n"
        "and written in place on disk, and to_numpy() gives a zero-copy view for the out-of-core\n"
        "paths.\n"
        "\n"
        "AccessMode.READ_WRITE (the default) serves every use. The view of a file opened with\n"
        "AccessMode.READ_ONLY is not writable, so it is accepted where nothing is written into the\n"
        "matrix (a selector under ScalingMode.NONE, a T-solver with normalize=False and\n"
        "intercept=False, the fits that only read) and refused with ValueError or TypeError\n"
        "everywhere else.\n"
        "\n"
        "A file serves one writer at a time. Do not run several selectors or T-solvers that\n"
        "standardize the file in place on one file at the same time, neither through a second\n"
        "handle in one process nor in several processes. Each would change the data the other\n"
        "works on, and the results come out wrong. To use one design in several processes at\n"
        "once, pre-normalize it with normalize_design(), open the file with AccessMode.READ_ONLY\n"
        "and run every selector under ScalingMode.NONE.\n"
        "\n"
        "The constructor creates a file or opens one that exists as it is, and a file that holds data\n"
        "of another size raises RuntimeError. from_array() writes an\n"
        "array into a file, and create() allocates a new file of zeros. close() releases the\n"
        "mapping before the object is deleted, and unlink() removes the file as well. Both are\n"
        "refused with BufferError while a view of to_numpy() is alive.\n"
        "\n"
        "References\n"
        "----------\n"
        "F. Scheidt, J. Machkour, and M. Muma, \"Solving FDR-controlled sparse regression problems\n"
        "  with five million variables on a laptop,\" in Proc. IEEE 9th Int. Workshop Comput. Adv.\n"
        "  Multi-Sensor Adapt. Process. (CAMSAP), 2023, pp. 116–120,\n"
        "  doi: 10.1109/CAMSAP58249.2023.10403478.\n")

        .def(py::init<const std::string&, std::size_t, std::size_t, AccessMode>(),
             py::arg("filename"), py::arg("rows"), py::arg("cols"),
             py::arg("mode") = AccessMode::READ_WRITE)

        .def_static("create",
             [](const std::string& filename, std::size_t rows, std::size_t cols, bool overwrite) {
                 using Matrix = MemoryMappedMatrix<double>;
                 // The class has no copy and no move: the object is built in place
                 return std::unique_ptr<Matrix>(
                     new Matrix(Matrix::create(filename, rows, cols, overwrite)));
             },
             py::arg("filename"), py::arg("rows"), py::arg("cols"), py::arg("overwrite") = false,
             "Create a new backing file filled with zeros and open it with AccessMode.READ_WRITE. "
             "The constructor opens a file that exists as it is and refuses one of another size. "
             "create() always starts from "
             "zeros, and it raises RuntimeError for a file that exists unless overwrite is True, "
             "which replaces the file. Windows can refuse to replace a file that an open matrix maps, "
             "so close that matrix first.")

        .def_static("from_array",
             [](const py::object& data, const std::string& filename) {
                 using Matrix = MemoryMappedMatrix<double>;
                 const py::module_ np = py::module_::import("numpy");
                 const py::array arr = np.attr("asarray")(data);
                 if (arr.ndim() != 2) {
                     throw py::value_error(
                         "MemoryMappedMatrix: from_array(): data must be a two-dimensional array. Got: ndim = " +
                         std::to_string(arr.ndim()));
                 }
                 const std::string kind = py::str(arr.dtype().attr("kind"));
                 if (kind.find_first_of("biuf") == std::string::npos) {
                     throw py::type_error(
                         "MemoryMappedMatrix: from_array(): data must hold real numbers. Got: dtype = " +
                         std::string(py::str(arr.dtype())));
                 }
                 const auto rows = static_cast<Eigen::Index>(arr.shape(0));
                 const auto cols = static_cast<Eigen::Index>(arr.shape(1));
                 // A float64 array in column-major layout is read by the library as it is. An
                 // array without entries takes the same way and gets the error of the library.
                 if (arr.size() == 0 || py::isinstance<py::array_t<double, py::array::f_style>>(arr)) {
                     const Eigen::Map<const Eigen::MatrixXd> map(
                         static_cast<const double*>(arr.data()), rows, cols);
                     return std::unique_ptr<Matrix>(new Matrix(Matrix::from_matrix(map, filename)));
                 }
                 // Another layout or type is written through a view of the file, so no temporary
                 // of the size of the data is allocated. create() replaces a file that exists, as
                 // from_matrix() does, and every entry is written.
                 std::unique_ptr<Matrix> out(new Matrix(Matrix::create(
                     filename, static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), true)));
                 auto target = out->get_map();
                 const py::array_t<double> view(
                     {rows, cols},
                     {static_cast<Eigen::Index>(sizeof(double)),
                      rows * static_cast<Eigen::Index>(sizeof(double))},
                     target.data(),
                     py::none());                         // a base object: the memory is borrowed
                 np.attr("copyto")(view, arr);
                 return out;
             },
             py::arg("data"), py::arg("filename"),
             "Write a 2D array into a backing file and open it with AccessMode.READ_WRITE. A file "
             "that exists is replaced. Windows can refuse to replace a file that an open matrix maps, "
             "so close that matrix first. A float64 array in column-major (Fortran) layout is read "
             "without a copy, and any other real array is written through the mapping without a "
             "temporary of its size. Returns the matrix with the shape and the entries of data. "
             "Raises ValueError for an array that is not 2D or has no entries, and TypeError for "
             "an array that does not hold real numbers.")

        .def("rows", &MemoryMappedMatrix<double>::rows, "Number of rows.")
        .def("cols", &MemoryMappedMatrix<double>::cols, "Number of columns.")
        .def("size", &MemoryMappedMatrix<double>::size, "Number of entries, rows * cols.")
        .def("mode", &MemoryMappedMatrix<double>::mode, "Access mode the file was opened with.")
        .def("filename", &MemoryMappedMatrix<double>::filename, "Path of the backing file.")
        .def("is_open", &MemoryMappedMatrix<double>::is_open,
             "True until close() or unlink() released the mapping.")
        .def("info", &MemoryMappedMatrix<double>::info,
             "The facts of the matrix and of its file in one MemoryMappedMatrixInfo: filename, "
             "rows, cols, bytes, mode and is_open. It answers for a closed matrix as well.")

        .def("close",
             [](MemoryMappedMatrix<double>& self) {
                 require_no_live_view(self, "close");
                 self.close();
             },
             "Write the pages back to the file and release the mapping. The object stays as a "
             "closed handle: rows(), cols(), mode(), filename() and info() answer, and every "
             "access to the data raises RuntimeError. A second call does nothing. Raises "
             "BufferError while a view of to_numpy() is alive, also one that a selector or a "
             "T-solver holds, because the view reads the mapping.")

        .def("unlink",
             [](MemoryMappedMatrix<double>& self) {
                 require_no_live_view(self, "unlink");
                 return self.unlink();
             },
             "Release the mapping and remove the backing file. The pages are not written back, "
             "because the file leaves. The object stays as a closed handle, as after close(). "
             "Windows can refuse to remove a file that another open matrix maps, so close that "
             "matrix first. Returns True if a file was removed and False if it was already gone. Raises "
             "BufferError while a view of to_numpy() is alive.")

        .def("release_residency", &MemoryMappedMatrix<double>::release_residency,
             "Write the changed pages to the file and let the system drop the pages of the "
             "mapping from memory. The matrix and every view of to_numpy() stay valid, and the "
             "next read loads the data from the file again. Use it after filling a large file "
             "block by block, so the written pages do not stay in memory. On Windows the pages "
             "are written and stay in memory. Does nothing for a closed matrix.")

        // Block write — write_block(row_start, row_count, col_start, col_count, values)
        .def("write_block",
             [](MemoryMappedMatrix<double>& self,
                std::size_t row_start, std::size_t row_count,
                std::size_t col_start, std::size_t col_count,
                py::array_t<double, py::array::f_style | py::array::forcecast> values) {

                 py::buffer_info buf = values.request();
                 if (buf.ndim != 2)
                     throw py::value_error("MemoryMappedMatrix: write_block(): values must be a two-dimensional "
                                           "array. Got: ndim = " + std::to_string(buf.ndim));
                 // the library checks the shape (ValueError), the bounds (IndexError), the mode
                 Eigen::Map<const Eigen::MatrixXd> src(
                     static_cast<const double*>(buf.ptr),
                     static_cast<Eigen::Index>(buf.shape[0]),
                     static_cast<Eigen::Index>(buf.shape[1]));
                 self.write_block(row_start, row_count, col_start, col_count, src);
             },
             py::arg("row_start"), py::arg("row_count"),
             py::arg("col_start"), py::arg("col_count"),
             py::arg("values"),
             "Write a 2D NumPy block into the mmap at (row_start:row_start+row_count, "
             "col_start:col_start+col_count). Requires READ_WRITE mode. Indices are 0-based.")

        // Expose zero-copy numpy array mapped to the memory
        .def("to_numpy", [](MemoryMappedMatrix<double>& mmap_mat) -> py::array_t<double> {
            const bool read_only = mmap_mat.mode() == AccessMode::READ_ONLY;
            auto map = mmap_mat.get_map_for(!read_only);
            // The base object of the view keeps the matrix alive and is counted, so
            // close() and unlink() refuse while a view reads the mapping
            auto token = std::make_unique<MemmapViewToken>(
                MemmapViewToken{py::cast(&mmap_mat), &mmap_mat});
            py::capsule base(token.get(), [](void* p) {
                auto* released = static_cast<MemmapViewToken*>(p);
                MemmapViewCount::remove(released->matrix);
                delete released;
            });
            token.release();                       // the capsule owns the token from here
            MemmapViewCount::add(&mmap_mat);
            // Create a NumPy array sharing the buffer, with Fortran (column-major) strides
            py::array_t<double> view(
                {map.rows(), map.cols()},                        // shape
                {sizeof(double), map.rows() * sizeof(double)}, // strides (column-major)
                map.data(),                                                // pointer to data
                base                                               // base object to tied lifecycle
            );
            // The view of a file opened READ_ONLY is not writable: NumPy refuses
            // to write through it and the bindings that write refuse the view.
            if (read_only) { view.attr("setflags")(py::arg("write") = false); }
            return view;
        }, "Returns a zero-copy NumPy array view of the memory-mapped matrix. The view of a file "
           "opened with AccessMode.READ_ONLY is not writable. The view keeps the matrix alive, "
           "and close() and unlink() are refused until the view and every array derived from it "
           "are deleted. Raises RuntimeError for a closed matrix.")

        // Element access (Eigen-like interface): mmap[row, col]
        .def("__getitem__",
             [](const MemoryMappedMatrix<double>& self, const py::tuple& idx) -> py::object {
                 if (idx.size() != 2)
                     throw py::index_error("MemoryMappedMatrix: the index must be a pair (row, column). Got: a "
                                           "tuple of length " + std::to_string(idx.size()));
                 const py::object row_obj = idx[0];
                 const py::object col_obj = idx[1];
                 // Two integers read one element: the library checks the state and the upper bounds
                 if (is_mmap_index(row_obj) && is_mmap_index(col_obj)) {
                     auto row = mmap_index_value(row_obj);
                     auto col = mmap_index_value(col_obj);
                     if (row < 0) row += static_cast<std::ptrdiff_t>(self.rows());
                     if (col < 0) col += static_cast<std::ptrdiff_t>(self.cols());
                     if (row < 0 || col < 0) {
                         throw py::index_error(
                             "MemoryMappedMatrix: element (" + std::string(py::str(row_obj)) + ", " +
                             std::string(py::str(col_obj)) + ") is out of bounds of the " +
                             std::to_string(self.rows()) + " x " + std::to_string(self.cols()) + " matrix.");
                     }
                     return py::float_(self(static_cast<std::size_t>(row), static_cast<std::size_t>(col)));
                 }
                 // A slice reads a block as a copy
                 const auto [row_start, row_count] =
                     mmap_index_range(row_obj, self.rows(), "row", self.rows(), self.cols());
                 const auto [col_start, col_count] =
                     mmap_index_range(col_obj, self.cols(), "column", self.rows(), self.cols());
                 const Eigen::MatrixXd block = self.get_map().block(
                     static_cast<Eigen::Index>(row_start), static_cast<Eigen::Index>(col_start),
                     static_cast<Eigen::Index>(row_count), static_cast<Eigen::Index>(col_count));
                 return py::cast(block);
             },
             py::arg("idx"),
             "Read by integer and slice indices, 0-based, with negative indices counted from the end. Two "
             "integers (a Python int or a NumPy integer) give the element at (row, col). An index with a "
             "slice gives a copy of the block as a "
             "two-dimensional array, the shape that a block assignment takes. Slices have step 1.")

        .def("__setitem__",
             [](MemoryMappedMatrix<double>& self, const py::tuple& idx, double value) {
                 if (idx.size() != 2)
                     throw py::index_error("MemoryMappedMatrix: the index must be a pair (row, column). Got: a "
                                           "tuple of length " + std::to_string(idx.size()));
                 const py::object row_obj = idx[0];
                 const py::object col_obj = idx[1];
                 if (!is_mmap_index(row_obj) || !is_mmap_index(col_obj)) {
                     // a slice with a number: the block write below takes a two-dimensional array
                     throw py::type_error("MemoryMappedMatrix: an element write takes two integers, and a block "
                                          "write a two-dimensional array.");
                 }
                 // Negative indices count from the end, as the read does; the library checks the upper bounds
                 auto row = mmap_index_value(row_obj);
                 auto col = mmap_index_value(col_obj);
                 if (row < 0) row += static_cast<std::ptrdiff_t>(self.rows());
                 if (col < 0) col += static_cast<std::ptrdiff_t>(self.cols());
                 if (row < 0 || col < 0) {
                     throw py::index_error(
                         "MemoryMappedMatrix: element (" + std::string(py::str(row_obj)) + ", " +
                         std::string(py::str(col_obj)) + ") is out of bounds of the " +
                         std::to_string(self.rows()) + " x " + std::to_string(self.cols()) + " matrix.");
                 }
                 self(static_cast<std::size_t>(row), static_cast<std::size_t>(col)) = value;
             },
             py::arg("idx"), py::arg("value"),
             "Write the element at (row, col): two integers, 0-based, with negative indices counted from the "
             "end, as a read takes them. Requires READ_WRITE mode.")

        // Block __setitem__: mmap[r1:r2, c1:c2] = arr  (also handles int/slice mix)
        .def("__setitem__",
             [](MemoryMappedMatrix<double>& self,
                py::tuple idx,
                py::array_t<double, py::array::f_style | py::array::forcecast> value) {

                 if (idx.size() != 2)
                     throw py::index_error("MemoryMappedMatrix: the index must be a pair (row, column). Got: a "
                                           "tuple of length " + std::to_string(idx.size()));

                 py::object row_obj = idx[0];
                 py::object col_obj = idx[1];
                 auto [row_start, row_count] =
                     mmap_index_range(row_obj, self.rows(), "row", self.rows(), self.cols());
                 auto [col_start, col_count] =
                     mmap_index_range(col_obj, self.cols(), "column", self.rows(), self.cols());

                 py::buffer_info buf = value.request();
                 if (buf.ndim != 2)
                     throw py::value_error("MemoryMappedMatrix: value must be a two-dimensional array. Got: "
                                           "ndim = " + std::to_string(buf.ndim));
                 if (static_cast<std::size_t>(buf.shape[0]) != row_count ||
                     static_cast<std::size_t>(buf.shape[1]) != col_count)
                     throw py::value_error(
                         "MemoryMappedMatrix: value is " + std::to_string(buf.shape[0]) + " x " +
                         std::to_string(buf.shape[1]) + ", the block is " +
                         std::to_string(row_count) + " x " + std::to_string(col_count));

                 Eigen::Map<const Eigen::MatrixXd> src(
                     static_cast<const double*>(buf.ptr),
                     static_cast<Eigen::Index>(row_count),
                     static_cast<Eigen::Index>(col_count));
                 self.get_map().block(
                     static_cast<Eigen::Index>(row_start),
                     static_cast<Eigen::Index>(col_start),
                     static_cast<Eigen::Index>(row_count),
                     static_cast<Eigen::Index>(col_count)) = src;
             },
             py::arg("idx"), py::arg("value"),
             "Write a 2D NumPy array into the block selected by int/slice indices. "
             "Requires READ_WRITE mode. Indices are 0-based.");

    // =================================================================================
    // OpenMP wrappers
    // =================================================================================
    m.def("get_num_threads",
          &trex::utils::openmp::get_num_threads,
          "The library's default thread budget, initially 1. The library is single-threaded "
          "by default: every parallel region runs on an explicit budget, a selector's random "
          "experiments and inner kernels on TRexControl.max_outer_threads / "
          "max_inner_threads, a T-solver on TSolverOptions.n_threads, and every method without "
          "an option of its own (the scalers, the clustering, the ML regressions, "
          "normalize_design) on this default budget, which their n_threads argument "
          "overrides per object.");

    m.def("get_max_threads",
          &trex::utils::openmp::get_max_threads,
          "The threads OpenMP can run on this machine (1 in a build without OpenMP): an "
          "upper bound for a budget, not the budget itself.");

    m.def("set_num_threads",
          &trex::utils::openmp::set_num_threads,
          py::arg("n_threads"),
          "Set the library's default thread budget (>= 1) for the process and return the "
          "previous budget; see get_num_threads().");

    // =================================================================================
    // Temporary directory
    // =================================================================================
    m.def("set_temp_dir",
          [](const std::string& temp_dir) {
              trex::trex_selector_methods::ad::utils::filesystem::TempDirManager::set_custom_temp_dir(temp_dir);
          },
          py::arg("temp_dir"),
          "Set the directory of the library's temporary files for the process: the "
          "memory-mapped dummy matrices of TRexControl.use_memory_mapping and the "
          "memory-mapped distance matrices of the clustering. A directory that does not exist "
          "raises ValueError. An empty string returns to the system default, the folder "
          "that the environment variable TMPDIR names.");

    m.def("get_temp_dir",
          []() {
              return trex::trex_selector_methods::ad::utils::filesystem::TempDirManager::base_dir().string();
          },
          "The directory of the library's temporary files in use: the one set_temp_dir() set, "
          "else the system default.");

    // =================================================================================
    // Version of the library
    // =================================================================================
    m.def("library_version",
          &trex::utils::library_version,
          "The version of the TRexSelector C++ library this package is built from, as "
          "'major.minor.patch'. The R package tells it with trex_library_version().");
}

// =====================================================================================
#endif /* End of TREX_PYTHON_UTILS_BINDINGS_HPP */
// =====================================================================================
