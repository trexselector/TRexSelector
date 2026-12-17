// =============================================================================
// memory_mapped_matrix.hpp
// =============================================================================
#ifndef UTILS_MEMORY_MAPPED_MATRIX_HPP
#define UTILS_MEMORY_MAPPED_MATRIX_HPP
// =============================================================================
/**
 * @file memory_mapped_matrix.hpp
 *
 * @brief Declaration of a memory-mapped matrix using Eigen and Boost.
 */
// =============================================================================

// std includes
#include <string>
#include <memory>

// boost includes
#include <boost/interprocess/file_mapping.hpp>
#include <boost/interprocess/mapped_region.hpp>

// Eigen includes
#include <Eigen/Dense>

// ================================================================================

// Embedded into namespace trex::utils::memmap
namespace trex::utils::memmap {

// ================================================================================

/**
 * @brief Access mode for memory-mapped files
 *
 * - READ_ONLY: Open the file in read-only mode
 * - READ_WRITE: Open the file in read-write mode
 */
enum class AccessMode {
    READ_ONLY,
    READ_WRITE,

    // old names, kept for one release
    ReadOnly [[deprecated("Use READ_ONLY")]] = READ_ONLY,
    ReadWrite [[deprecated("Use READ_WRITE")]] = READ_WRITE
};


/**
 * @brief The facts of a memory-mapped matrix and of its backing file, as
 *        MemoryMappedMatrix::info() returns them.
 */
struct MemoryMappedMatrixInfo {
    /** @brief Path of the backing file. */
    std::string filename;

    /** @brief Number of rows. */
    std::size_t rows = 0;

    /** @brief Number of columns. */
    std::size_t cols = 0;

    /** @brief Size of the matrix in bytes: rows * cols * the size of an element. */
    std::size_t bytes = 0;

    /** @brief Access mode the file was opened with. */
    AccessMode mode = AccessMode::READ_WRITE;

    /** @brief False after close() or unlink(). */
    bool is_open = false;
};


/**
 * @brief Memory-mapped matrix using Boost.Iostreams
 *
 * @details This class provides a memory-mapped matrix interface using Boost.Iostreams.
 *
 *  A file serves one writer at a time. Several selectors or T-solvers that
 *  standardize the file in place must not run on one file at the same time,
 *  neither through a second object in one process nor in several processes.
 *  Each would change the data the other works on, and the results come out
 *  wrong. To use one design in several processes at once, pre-normalize it,
 *  open the file READ_ONLY and run every selector under ScalingMode::NONE.
 *
 * @tparam Scalar The scalar type of the matrix elements
 *         (e.g., float, double, std::complex<double>).
 *
 *  References:
 *  -----------
 *   F. Scheidt, J. Machkour, and M. Muma, "Solving FDR-controlled sparse regression problems with five
 *     million variables on a laptop," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt.
 *     Process. (CAMSAP), 2023, pp. 116–120, doi: 10.1109/CAMSAP58249.2023.10403478.
 */
template<typename Scalar>
class MemoryMappedMatrix {
public:
    using MatrixType = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
    using MapType = Eigen::Map<MatrixType>;
    using ConstMapType = Eigen::Map<const MatrixType>;

    // =================================================
    // Constructors
    // =================================================
    /**
     * @brief Constructor to create or open a memory-mapped matrix.
     *
     * @details A file that exists is opened as it is and must have
     *  rows x cols x sizeof(Scalar) bytes. READ_WRITE creates a missing
     *  file and sizes a new or empty one, and never cuts or grows a file
     *  that holds data: create() with overwrite replaces such a file.
     *
     * @param filename The path to the memory-mapped file.
     * @param rows Number of rows in the matrix.
     * @param cols Number of columns in the matrix.
     * @param mode Access mode (READ_ONLY or READ_WRITE).
     *
     * @throws std::invalid_argument if rows or cols is 0.
     * @throws std::runtime_error if a file that exists, and is not empty,
     *         has another size, or a READ_ONLY file does not exist.
     */
    MemoryMappedMatrix(
        const std::string& filename,
        std::size_t rows,
        std::size_t cols,
        AccessMode mode = AccessMode::READ_WRITE
    );

    /**
     * @brief Create a new backing file filled with zeros and open it READ_WRITE.
     *
     * @details The constructor opens an existing file as it is. create()
     *  always starts from zeros, and it does not touch an existing file
     *  unless it is told to. Windows can refuse to replace a file that an
     *  open matrix maps, so close that matrix first.
     *
     * @param filename The path of the new file.
     * @param rows Number of rows in the matrix.
     * @param cols Number of columns in the matrix.
     * @param overwrite If true, an existing file is replaced (default: false).
     *
     * @return The matrix, opened READ_WRITE. The object is returned in place,
     *         without a copy or a move.
     *
     * @throws std::runtime_error if the file exists and overwrite is false,
     *         or if the existing file cannot be removed.
     */
    static MemoryMappedMatrix create(
        const std::string& filename,
        std::size_t rows,
        std::size_t cols,
        bool overwrite = false
    );

    /**
     * @brief Write a matrix into a backing file and open it READ_WRITE.
     *
     * @details An existing file is replaced. Windows can refuse to replace
     *  a file that an open matrix maps, so close that matrix first. A
     *  column-major matrix or Eigen::Map is read without a copy.
     *
     * @param data The matrix to write (not empty).
     * @param filename The path of the backing file.
     *
     * @return The matrix with the shape and the entries of data, opened
     *         READ_WRITE and returned in place.
     *
     * @throws std::invalid_argument if data has no entries.
     * @throws std::runtime_error if the existing file cannot be removed.
     */
    static MemoryMappedMatrix from_matrix(
        const Eigen::Ref<const MatrixType>& data,
        const std::string& filename
    );

    /** @brief Destructor: closes the memory-mapped file */
    ~MemoryMappedMatrix();

    // Prevent copying
    /** @brief Delete copy constructor */
    MemoryMappedMatrix(const MemoryMappedMatrix&) = delete;

    /** @brief Delete copy assignment operator */
    MemoryMappedMatrix& operator=(const MemoryMappedMatrix&) = delete;


    // =================================================
    // Public Methods
    // =================================================

    /** @brief Get Eigen::Map view (column-major) for writing.
     *  Refused for a file opened READ_ONLY. */
    MapType get_map();

    /** @brief Get const Eigen::Map view (column-major) */
    ConstMapType get_map() const;

    /**
     * @brief Get an Eigen::Map view for code that only reads the matrix.
     *
     * @details The view has the writable Eigen::Map type that the selectors
     *  and solvers take, and it is handed out for a file opened READ_ONLY as
     *  well. A write through it into such a file ends the process, so only
     *  code that writes nothing into the matrix may use it: a selector
     *  under ScalingMode::NONE, a T-solver with normalize and intercept off.
     */
    MapType get_reader_map();

    /**
     * @brief Get the view for code that states whether it writes the matrix.
     *
     * @param writes True if the code writes into the matrix.
     *
     * @return get_map() for a writer, get_reader_map() otherwise.
     *
     * @throws std::logic_error for a writer on a file opened READ_ONLY.
     */
    MapType get_map_for(bool writes);

    /** @brief Access mode the file was opened with */
    AccessMode mode() const { return mode_; }

    /** @brief Path of the backing file */
    const std::string& filename() const noexcept { return filename_; }

    /** @brief True until close() or unlink() released the mapping */
    bool is_open() const noexcept { return mapped_region_ != nullptr; }

    /** @brief The facts of the matrix and of its file in one struct. It
     *  answers for a closed matrix as well. */
    MemoryMappedMatrixInfo info() const;

    /**
     * @brief Write the pages back to the file and release the mapping.
     *
     * @details The object stays as a closed handle: rows(), cols(), mode(),
     *  filename() and info() answer, and every access to the data throws
     *  std::logic_error. An Eigen::Map that was handed out before is no
     *  longer valid. A second call does nothing.
     */
    void close();

    /**
     * @brief Release the mapping and remove the backing file.
     *
     * @details The pages are not written back, because the file leaves. The
     *  object stays as a closed handle, as after close(). Windows can refuse
     *  to remove a file that another open matrix maps, so close that matrix
     *  first.
     *
     * @return True if a file was removed, false if it was already gone.
     *
     * @throws std::runtime_error if the file exists and cannot be removed.
     */
    bool unlink();

    // Raw Pointers
    /** @brief Get raw pointer to data */
    Scalar* data();

    /** @brief Get const raw pointer to data */
    const Scalar* data() const;

    // Accessors
    /** @brief Get number of rows */
    std::size_t rows() const { return rows_; }

    /** @brief Get number of columns */
    std::size_t cols() const { return cols_; }

    /** @brief Get total size (rows * columns). Cannot wrap: the constructor
     *  already verified that rows * cols * sizeof(Scalar) fits std::size_t. */
    std::size_t size() const { return rows_ * cols_; }

    // Element Access (Eigen-like interface)
    /** @brief Read/write element access (READ_WRITE mode only) — Eigen-like interface */
    Scalar& operator()(std::size_t row, std::size_t col);

    /** @brief Read-only element access — Eigen-like interface */
    Scalar operator()(std::size_t row, std::size_t col) const;

    /**
     * @brief Write a block of values into the matrix (READ_WRITE mode only).
     *
     * @param row_start First row of the block.
     * @param row_count Number of rows of the block.
     * @param col_start First column of the block.
     * @param col_count Number of columns of the block.
     * @param values    The values, row_count x col_count.
     *
     * @throws std::invalid_argument if values is not row_count x col_count.
     * @throws std::out_of_range if the block leaves the matrix.
     * @throws std::logic_error for a file opened READ_ONLY or a closed matrix.
     */
    void write_block(std::size_t row_start, std::size_t row_count,
                     std::size_t col_start, std::size_t col_count,
                     const Eigen::Ref<const MatrixType>& values);

    /**
     * @brief Flush dirty pages to the backing file and drop their residency.
     *
     * @details Written pages of a read-write file mapping stay dirty in the
     * process footprint until the pager cleans them; a large mapping that is
     * written once and then only read keeps gigabytes resident (macOS
     * phys_footprint) and can drive the process into a jetsam kill. This
     * synchronously writes all dirty pages to the backing file and then
     * advises the kernel to evict the region. The mapping stays valid — the
     * next access refaults the data from disk.
     */
    void release_residency();


private:
    // =================================================
    // Private Members
    // =================================================

    /** @brief Path to the memory-mapped file */
    std::string filename_;

    /** @brief Number of rows */
    std::size_t rows_;

    /** @brief Number of columns */
    std::size_t cols_;

    /** @brief Access mode */
    AccessMode mode_;

    /** @brief Boost file mapping object */
    std::unique_ptr<boost::interprocess::file_mapping> file_mapping_;

    /** @brief Boost mapped region object */
    std::unique_ptr<boost::interprocess::mapped_region> mapped_region_;


    // =================================================
    // Private Methods
    // =================================================

    /** @brief Constructor of from_matrix(): creates the file and writes data into it. */
    MemoryMappedMatrix(const Eigen::Ref<const MatrixType>& data, const std::string& filename);

    /** @brief Throws std::logic_error for a closed matrix. */
    void require_open() const;

    /** @brief Initialize the memory-mapped matrix */
    void initialize();

    /** @brief Apply access hints to the memory-mapped file */
    void apply_access_hints();

};

// ================================================================================

} /* End of namespace trex::utils::memmap */

#endif /* UTILS_MEMORY_MAPPED_MATRIX_HPP */

