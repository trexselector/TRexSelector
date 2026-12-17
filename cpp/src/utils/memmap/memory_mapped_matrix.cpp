// =============================================================================
// memory_mapped_matrix.cpp
// =============================================================================
/**
 * @file memory_mapped_matrix.cpp
 *
 * @brief Implementation of a memory-mapped matrix using Eigen and Boost.
 */
// =============================================================================

// std includes
#include <cctype>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <sys/stat.h>

// utils includes
#include "utils/memmap/memory_mapped_matrix.hpp"
#include "utils/checked_arith.hpp"
#include "utils/disk_space.hpp"

// OS-Specific headers for optimization hints
#if defined(_WIN32) || defined(_WIN64)
    #include <windows.h>
#else // POSIX: Linux, macOS, etc.
    #include <sys/mman.h>
    #include <fcntl.h>
    #include <unistd.h>
#endif

// ================================================================================

// Embedded into namespace trex::utils::memmap
namespace trex::utils::memmap {

// ================================================================================

namespace {

/**
 * @brief The text of a replacement or a removal that the file system refused.
 *
 * @param where The function that tried, such as "create".
 * @param verb What it tried, "replace" or "remove".
 * @param filename The file that could not be removed.
 * @param ec The error of the removal.
 *
 * @return The text, with the likely cause on Windows.
 */
std::string file_refused_text(const std::string& where, const std::string& verb, const std::string& filename,
                              const std::error_code& ec) {
    std::string reason = ec.message();
    while (!reason.empty() && (reason.back() == '.' || std::isspace(static_cast<unsigned char>(reason.back())))) {
        reason.pop_back();
    }
    std::string text = "MemoryMappedMatrix: " + where + "(): could not " + verb + " '" + filename + "': " + reason +
                       ".";
#if defined(_WIN32) || defined(_WIN64)
    // Windows Server 2022 refuses to remove a file that a mapping holds
    text += " Windows can refuse to replace or remove a file that an open matrix maps: close that matrix first "
            "(mem_close() in R, MemoryMappedMatrix.close() in Python).";
#endif
    return text;
}

}  // namespace

// ================================================================================

// ===============================================
// Constructors
// ===============================================

template<typename Scalar>
MemoryMappedMatrix<Scalar>::MemoryMappedMatrix(
    const std::string& filename,
    std::size_t rows,
    std::size_t cols,
    AccessMode mode
) : filename_(filename), rows_(rows), cols_(cols), mode_(mode)
{
    initialize();
    apply_access_hints();
}


template<typename Scalar>
MemoryMappedMatrix<Scalar>::MemoryMappedMatrix(
    const Eigen::Ref<const MatrixType>& data,
    const std::string& filename
) : MemoryMappedMatrix(filename, static_cast<std::size_t>(data.rows()),
                       static_cast<std::size_t>(data.cols()), AccessMode::READ_WRITE)
{
    get_map() = data;
}


template<typename Scalar>
MemoryMappedMatrix<Scalar> MemoryMappedMatrix<Scalar>::create(
    const std::string& filename,
    std::size_t rows,
    std::size_t cols,
    bool overwrite
) {
    namespace fs = std::filesystem;
    if (fs::exists(filename)) {
        if (!overwrite) {
            throw std::runtime_error(
                "MemoryMappedMatrix: create(): the file '" + filename + "' exists. Pass overwrite = true "
                "to replace it, or open it with the constructor.");
        }
        // A resize keeps the bytes of an existing file, so the file leaves first
        std::error_code ec;
        fs::remove(filename, ec);
        if (ec) {
            throw std::runtime_error(file_refused_text("create", "replace", filename, ec));
        }
    }
    return MemoryMappedMatrix(filename, rows, cols, AccessMode::READ_WRITE);
}


template<typename Scalar>
MemoryMappedMatrix<Scalar> MemoryMappedMatrix<Scalar>::from_matrix(
    const Eigen::Ref<const MatrixType>& data,
    const std::string& filename
) {
    if (data.size() == 0) {
        throw std::invalid_argument(
            "MemoryMappedMatrix: from_matrix(): the matrix has no entries (" + std::to_string(data.rows()) +
            " x " + std::to_string(data.cols()) + ").");
    }
    // An existing file is replaced, not resized in place: a live mapping of it keeps its own bytes
    namespace fs = std::filesystem;
    if (fs::exists(filename)) {
        std::error_code ec;
        fs::remove(filename, ec);
        if (ec) {
            throw std::runtime_error(file_refused_text("from_matrix", "replace", filename, ec));
        }
    }
    return MemoryMappedMatrix(data, filename);
}


template<typename Scalar>
MemoryMappedMatrix<Scalar>::~MemoryMappedMatrix() {
    mapped_region_.reset();
    file_mapping_.reset();
}


// ===============================================
// Main Methods
// ===============================================

template<typename Scalar>
void MemoryMappedMatrix<Scalar>::initialize() {
    // Overflow-checked BEFORE the file is touched: a wrapped product would
    // create a too-small file that the Map still claims to cover, and every
    // later in-bounds-looking access would fault.
    if (rows_ == 0 || cols_ == 0) {
        throw std::invalid_argument("MemoryMappedMatrix: rows and cols must be >= 1. Got: " +
                                    std::to_string(rows_) + " x " + std::to_string(cols_) + ".");
    }
    const std::size_t required_bytes = trex::utils::checked_arith::checked_bytes(
        rows_, cols_, sizeof(Scalar), "MemoryMappedMatrix");
    namespace fs = std::filesystem;

    // 1. Handle File Creation / Resizing Explicitly
    if (mode_ == AccessMode::READ_WRITE) {
        std::error_code ec_size;
        const std::uintmax_t existing_bytes =
            fs::exists(filename_) ? fs::file_size(filename_, ec_size) : 0;
        // An open keeps a file that exists as it is: only a new or an empty file is sized
        if (!ec_size && existing_bytes != 0 && existing_bytes != required_bytes) {
            throw std::runtime_error(
                "MemoryMappedMatrix: the file '" + filename_ + "' has " + std::to_string(existing_bytes) +
                " bytes, and the " + std::to_string(rows_) + " x " + std::to_string(cols_) + " matrix needs " +
                std::to_string(required_bytes) + ". An open keeps the file as it is: give its own rows and cols, "
                "or replace it with create() and overwrite (mem_create() in R, MemoryMappedMatrix.create() in "
                "Python).");
        }
        // The file is sparse, so a full disk only shows at a mapped write (SIGBUS);
        // check the growth against the free space of its volume first
        if (!ec_size && required_bytes > existing_bytes) {
            trex::utils::disk_space::require_free_space(
                fs::path(filename_).parent_path(), required_bytes - existing_bytes,
                "MemoryMappedMatrix: the file '" + filename_ + "' (" + std::to_string(rows_) +
                    " x " + std::to_string(cols_) + " elements of " +
                    std::to_string(sizeof(Scalar)) + " bytes)",
                "Free disk space or place the file on a larger volume.");
        }

        if (!fs::exists(filename_)) {
            // Create empty file if it doesn't exist
            std::ofstream ofs(filename_, std::ios::binary | std::ios::out);
            if (!ofs) throw std::runtime_error("MemoryMappedMatrix: cannot create the file '" + filename_ + "'.");
            ofs.close();
        }

        std::error_code ec;
        std::uintmax_t current_size = fs::file_size(filename_, ec);

        if (ec || current_size != required_bytes) {
            // Explicitly resize. On POSIX, this calls 'truncate', creating a sparse file.
            try {
                fs::resize_file(filename_, required_bytes);
            } catch (const fs::filesystem_error& e) {
                throw std::runtime_error("MemoryMappedMatrix: cannot resize the file '" + filename_ +
                                         "', the disk may be full: " + std::string(e.what()));
            }
        }
    }
    else { // READ_ONLY
        if (!fs::exists(filename_)) {
            throw std::runtime_error("MemoryMappedMatrix: the file '" + filename_ +
                                     "' does not exist, and a READ_ONLY open needs an existing file.");
        }
        if (fs::file_size(filename_) != required_bytes) {
             throw std::runtime_error(
                 "MemoryMappedMatrix: the file '" + filename_ + "' has " +
                 std::to_string(fs::file_size(filename_)) + " bytes, and a READ_ONLY open of the " +
                 std::to_string(rows_) + " x " + std::to_string(cols_) + " matrix needs " +
                 std::to_string(required_bytes) + ".");
        }
    }

    // 2. Open the Mapping
    try {
        boost::interprocess::mode_t b_mode = (mode_ == AccessMode::READ_ONLY)
            ? boost::interprocess::read_only
            : boost::interprocess::read_write;

        file_mapping_ = std::make_unique<boost::interprocess::file_mapping>(filename_.c_str(), b_mode);
        mapped_region_ = std::make_unique<boost::interprocess::mapped_region>(*file_mapping_, b_mode, 0,
            required_bytes);
    } catch (const std::exception& e) {
        throw std::runtime_error("MemoryMappedMatrix: the file '" + filename_ + "' cannot be mapped: " +
                                 std::string(e.what()));
    }
}


template<typename Scalar>
void MemoryMappedMatrix<Scalar>::release_residency() {
    if (!mapped_region_ || !mapped_region_->get_address()) return;

    // Synchronous flush (async = false): all pages are clean afterwards, so
    // the eviction below cannot lose data.
    if (mode_ == AccessMode::READ_WRITE) {
        mapped_region_->flush(0, mapped_region_->get_size(), /*async=*/false);
    }

#if !defined(_WIN32) && !defined(_WIN64)
    madvise(mapped_region_->get_address(), mapped_region_->get_size(),
            MADV_DONTNEED);
#endif
}


template<typename Scalar>
MemoryMappedMatrixInfo MemoryMappedMatrix<Scalar>::info() const {
    MemoryMappedMatrixInfo result;
    result.filename = filename_;
    result.rows = rows_;
    result.cols = cols_;
    result.bytes = rows_ * cols_ * sizeof(Scalar);   // cannot wrap, the constructor checked it
    result.mode = mode_;
    result.is_open = is_open();
    return result;
}


template<typename Scalar>
void MemoryMappedMatrix<Scalar>::close() {
    if (!mapped_region_) return;

    // Synchronous flush: the data is in the file when close() returns
    if (mode_ == AccessMode::READ_WRITE && mapped_region_->get_address()) {
        mapped_region_->flush(0, mapped_region_->get_size(), /*async=*/false);
    }
    mapped_region_.reset();
    file_mapping_.reset();
}


template<typename Scalar>
bool MemoryMappedMatrix<Scalar>::unlink() {
    // No flush: the pages of a file that leaves need no write back
    mapped_region_.reset();
    file_mapping_.reset();

    std::error_code ec;
    const bool removed = std::filesystem::remove(filename_, ec);
    if (ec) {
        throw std::runtime_error(file_refused_text("unlink", "remove", filename_, ec));
    }
    return removed;
}


template<typename Scalar>
void MemoryMappedMatrix<Scalar>::require_open() const {
    if (!mapped_region_) {
        throw std::logic_error(
            "MemoryMappedMatrix: the matrix of the file '" + filename_ + "' is closed. close() and "
            "unlink() release the mapping, and the data is read through a new object.");
    }
}


template<typename Scalar>
void MemoryMappedMatrix<Scalar>::apply_access_hints() {
    if (!mapped_region_ || !mapped_region_->get_address()) return;

#if !defined(_WIN32) && !defined(_WIN64)
    // MADV_SEQUENTIAL tells the OS to aggressively read-ahead
    // MADV_RANDOM would disable read-ahead
    madvise(mapped_region_->get_address(), mapped_region_->get_size(), MADV_SEQUENTIAL);
#endif
}


// ===============================================
// Public Getters
// ===============================================

template<typename Scalar>
typename MemoryMappedMatrix<Scalar>::MapType MemoryMappedMatrix<Scalar>::get_map() {
    require_open();
    if (mode_ == AccessMode::READ_ONLY) {
        throw std::logic_error(
            "MemoryMappedMatrix: the matrix is opened READ_ONLY and gives no writable view. A selector "
            "that standardizes the design in place, a T-solver with normalize or "
            "intercept on and every other writer need the file opened "
            "READ_WRITE. Code that writes nothing into the matrix (a "
            "selector under scaling mode NONE, a T-solver with normalize and "
            "intercept off) can read a file opened READ_ONLY.");
    }
    return MapType(reinterpret_cast<Scalar*>(mapped_region_->get_address()), rows_, cols_);
}

template<typename Scalar>
typename MemoryMappedMatrix<Scalar>::MapType MemoryMappedMatrix<Scalar>::get_reader_map() {
    require_open();
    // The address of a region opened READ_ONLY is const: the caller reads only.
    return MapType(
        const_cast<Scalar*>(reinterpret_cast<const Scalar*>(mapped_region_->get_address())),
        rows_, cols_);
}

template<typename Scalar>
typename MemoryMappedMatrix<Scalar>::MapType MemoryMappedMatrix<Scalar>::get_map_for(bool writes) {
    return writes ? get_map() : get_reader_map();
}

template<typename Scalar>
typename MemoryMappedMatrix<Scalar>::ConstMapType MemoryMappedMatrix<Scalar>::get_map() const {
    require_open();
    return ConstMapType(reinterpret_cast<const Scalar*>(mapped_region_->get_address()), rows_, cols_);
}

template<typename Scalar>
Scalar* MemoryMappedMatrix<Scalar>::data() {
    require_open();
    if (mode_ == AccessMode::READ_ONLY) {
        throw std::logic_error(
            "MemoryMappedMatrix: data(): the matrix is opened READ_ONLY and gives no writable pointer.");
    }
    return reinterpret_cast<Scalar*>(mapped_region_->get_address());
}

template<typename Scalar>
const Scalar* MemoryMappedMatrix<Scalar>::data() const {
    require_open();
    return reinterpret_cast<const Scalar*>(mapped_region_->get_address());
}


// ===============================================
// Element Access
// ===============================================

template<typename Scalar>
Scalar& MemoryMappedMatrix<Scalar>::operator()(std::size_t row, std::size_t col) {
    require_open();
    if (mode_ == AccessMode::READ_ONLY) {
        throw std::logic_error(
            "MemoryMappedMatrix: the matrix is opened READ_ONLY, so an element cannot be written.");
    }
    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range(
            "MemoryMappedMatrix: element (" + std::to_string(row) +
            ", " + std::to_string(col) + ") is out of bounds of the " +
            std::to_string(rows_) + " x " + std::to_string(cols_) + " matrix."
        );
    }
    return data()[col * rows_ + row];
}

template<typename Scalar>
Scalar MemoryMappedMatrix<Scalar>::operator()(std::size_t row, std::size_t col) const {
    require_open();
    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range(
            "MemoryMappedMatrix: element (" + std::to_string(row) +
            ", " + std::to_string(col) + ") is out of bounds of the " +
            std::to_string(rows_) + " x " + std::to_string(cols_) + " matrix."
        );
    }
    return data()[col * rows_ + row];
}

template<typename Scalar>
void MemoryMappedMatrix<Scalar>::write_block(std::size_t row_start, std::size_t row_count,
                                             std::size_t col_start, std::size_t col_count,
                                             const Eigen::Ref<const MatrixType>& values) {
    if (static_cast<std::size_t>(values.rows()) != row_count ||
        static_cast<std::size_t>(values.cols()) != col_count) {
        throw std::invalid_argument(
            "MemoryMappedMatrix: write_block(): values are " + std::to_string(values.rows()) + " x " +
            std::to_string(values.cols()) + ", the block is " + std::to_string(row_count) + " x " +
            std::to_string(col_count));
    }
    // compared without a sum, which could wrap
    if (row_start > rows_ || row_count > rows_ - row_start ||
        col_start > cols_ || col_count > cols_ - col_start) {
        throw std::out_of_range("MemoryMappedMatrix: write_block(): the block exceeds the " +
                                std::to_string(rows_) + " x " + std::to_string(cols_) + " matrix.");
    }
    // get_map() refuses a closed matrix and a file opened READ_ONLY
    get_map().block(static_cast<Eigen::Index>(row_start), static_cast<Eigen::Index>(col_start),
                    static_cast<Eigen::Index>(row_count), static_cast<Eigen::Index>(col_count)) = values;
}

// Explicit Instantiations
template class MemoryMappedMatrix<char>;
template class MemoryMappedMatrix<unsigned char>;
template class MemoryMappedMatrix<short>;
template class MemoryMappedMatrix<unsigned short>;
template class MemoryMappedMatrix<int>;
template class MemoryMappedMatrix<float>;
template class MemoryMappedMatrix<double>;
template class MemoryMappedMatrix<std::complex<float>>;
template class MemoryMappedMatrix<std::complex<double>>;

// ================================================================================

} /* End of namespace trex::utils::memmap */

