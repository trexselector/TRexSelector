// =========================================================================================
// rcpp_utils.cpp - Rcpp utility functions for TRexSelector.
// =========================================================================================
/*
 * Note on Roxygen Documentation:
 * All functions exported via Rcpp in this file are documented using standard Roxygen tags
 * but strictly include the `@noRd` tag. These are internal C++ bindings that are wrapped
 * by user-friendly R6 classes and R functions in the package namespace. Generating `.Rd`
 * manuals for these endpoints would clutter the public API.
 */
// =========================================================================================

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "rcpp_mem_holders.h"
#include "rcpp_trex_warnings.h"
#include <utils/openmp/utils_openmp.hpp>
#include <utils/version.hpp>
#include <string>

// Include the memmap utility
#include <utils/memmap/memory_mapped_matrix.hpp>

// Include the TempDirManager
#include <trex_selector_methods/ad/trex_utils/trex_temp_dir_manager.hpp>

// Include the selectors' data normalizer (trex_normalize_design)
#include <trex_selector_methods/ad/trex_utils/trex_data_normalizer.hpp>

// ========================================================================================

// Namespace convenience
using namespace Rcpp;
using namespace trex::utils::memmap;

// ========================================================================================
// Utils: Global Configuration
// ========================================================================================

//' @title Set custom temp directory for the C++ backend
//'
//' @description Injects the R session's tempdir() into the C++ backend to obey CRAN memory rules.
//'
//' @param temp_dir The absolute path to the directory (e.g. from `tempdir()`).
//'
//' @noRd
// [[Rcpp::export]]
void rcpp_set_custom_temp_dir(const std::string& temp_dir) {
    trex::trex_selector_methods::ad::utils::filesystem::TempDirManager::set_custom_temp_dir(temp_dir);
}

//' @title Directory of the temporary files of the C++ backend
//'
//' @return The directory in use, a string.
//'
//' @noRd
// [[Rcpp::export]]
std::string rcpp_get_temp_dir() {
    return trex::trex_selector_methods::ad::utils::filesystem::TempDirManager::base_dir().string();
}

//' @title Version of the C++ library the package is built from
//'
//' @return The version as "major.minor.patch", a string.
//'
//' @noRd
// [[Rcpp::export]]
std::string rcpp_library_version() {
    return trex::utils::library_version();
}

// ========================================================================================
// Utils: MemoryMappedMatrix Bindings
// ========================================================================================

//' @title Create Memory Mapped Matrix
//'
//' @param filename Path to the file.
//' @param rows Number of rows
//' @param cols Number of columns.
//' @param mode_idx Mode index with 0: READ_ONLY, 1: READ_WRITE.
//'
//' @return XPtr to MemoryMappedMatrix
//'
//' @noRd
// [[Rcpp::export]]
XPtr<MemoryMappedMatrix<double>> mmap_matrix_create(
    const std::string& filename,
    int rows,
    int cols,
    int mode_idx = 1
) {

    if (rows < 0 || cols < 0 || rows == NA_INTEGER || cols == NA_INTEGER) {
        stop("mem_matrix: rows and cols must be >= 0. Got: rows = " + std::to_string(rows) + ", cols = " +
             std::to_string(cols));
    }
    AccessMode mode = (mode_idx == 0) ? AccessMode::READ_ONLY : AccessMode::READ_WRITE;
    return XPtr<MemoryMappedMatrix<double>>(
        new MemoryMappedMatrix<double>(filename,
                                         static_cast<std::size_t>(rows),
                                         static_cast<std::size_t>(cols), mode)
    );
}


//' @title Create a MemoryMappedMatrix of zeros
//'
//' @param filename Path of the new file.
//' @param rows Number of rows.
//' @param cols Number of columns.
//' @param overwrite Whether an existing file is replaced.
//'
//' @return XPtr to MemoryMappedMatrix, opened READ_WRITE
//'
//' @noRd
// [[Rcpp::export]]
XPtr<MemoryMappedMatrix<double>> mmap_matrix_new(
    const std::string& filename,
    int rows,
    int cols,
    bool overwrite
) {
    if (rows < 0 || cols < 0 || rows == NA_INTEGER || cols == NA_INTEGER) {
        stop("mem_create: rows and cols must be >= 0. Got: rows = " + std::to_string(rows) + ", cols = " +
             std::to_string(cols));
    }
    // The class has no copy and no move: the object is built in place
    return XPtr<MemoryMappedMatrix<double>>(
        new MemoryMappedMatrix<double>(MemoryMappedMatrix<double>::create(
            filename, static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), overwrite))
    );
}


//' @title The facts of a MemoryMappedMatrix and of its file
//'
//' @param ptr XPtr to MemoryMappedMatrix
//'
//' @return List with filename, rows, cols, bytes, mode and is_open
//'
//' @noRd
// [[Rcpp::export]]
Rcpp::List mmap_matrix_info(
    XPtr<MemoryMappedMatrix<double>> ptr  // NOLINT(performance-unnecessary-value-param)
) {
    const MemoryMappedMatrixInfo info = ptr->info();
    const std::string mode = (info.mode == AccessMode::READ_ONLY) ? "READ_ONLY" : "READ_WRITE";
    return Rcpp::List::create(
        Rcpp::Named("filename") = info.filename,
        Rcpp::Named("rows") = static_cast<int>(info.rows),
        Rcpp::Named("cols") = static_cast<int>(info.cols),
        Rcpp::Named("bytes") = static_cast<double>(info.bytes),
        Rcpp::Named("mode") = mode,
        Rcpp::Named("is_open") = info.is_open
    );
}


//' @title Number of R objects that hold a MemoryMappedMatrix
//'
//' @param ptr XPtr to MemoryMappedMatrix
//'
//' @return The count
//'
//' @noRd
// [[Rcpp::export]]
int mmap_matrix_holders(
    XPtr<MemoryMappedMatrix<double>> ptr  // NOLINT(performance-unnecessary-value-param)
) {
    return static_cast<int>(mmap_holders_of(ptr.get()));
}


//' @title Write the changed pages and let the system drop the pages of the mapping
//'
//' @param ptr XPtr to MemoryMappedMatrix
//'
//' @noRd
// [[Rcpp::export]]
void mmap_matrix_release_residency(
    XPtr<MemoryMappedMatrix<double>> ptr  // NOLINT(performance-unnecessary-value-param)
) {
    ptr->release_residency();
}


//' @title Write the pages back and release the mapping
//'
//' @param ptr XPtr to MemoryMappedMatrix
//'
//' @noRd
// [[Rcpp::export]]
void mmap_matrix_close(
    XPtr<MemoryMappedMatrix<double>> ptr  // NOLINT(performance-unnecessary-value-param)
) {
    ptr->close();
}


//' @title Release the mapping and remove the backing file
//'
//' @param ptr XPtr to MemoryMappedMatrix
//'
//' @return TRUE if a file was removed, FALSE if it was already gone
//'
//' @noRd
// [[Rcpp::export]]
bool mmap_matrix_unlink(
    XPtr<MemoryMappedMatrix<double>> ptr  // NOLINT(performance-unnecessary-value-param)
) {
    return ptr->unlink();
}


//' @title Convert Memory Mapped Matrix to R Matrix
//'
//' @param ptr XPtr to MemoryMappedMatrix
//'
//' @return NumericMatrix
//'
//' @noRd
// [[Rcpp::export]]
NumericMatrix mmap_matrix_to_r_matrix(
    XPtr<MemoryMappedMatrix<double>> ptr  // NOLINT(performance-unnecessary-value-param)
) {
    const MemoryMappedMatrix<double>& cref = *ptr;
    auto map = cref.get_map();

    // Copy the mapped memory safely to a standard R matrix buffer
    NumericMatrix result(static_cast<int>(map.rows()), static_cast<int>(map.cols()));
    Eigen::Map<Eigen::MatrixXd> res_map(REAL(result),
                                        static_cast<Eigen::Index>(map.rows()),
                                        static_cast<Eigen::Index>(map.cols()));
    res_map = map;
    return result;
}


//' @title Convert R Matrix to Memory Mapped Matrix
//'
//' @param mat R NumericMatrix
//' @param filename Output filename
//'
//' @noRd
// [[Rcpp::export]]
void convert_to_memory_mapped_matrix(
    NumericMatrix mat, // NOLINT(performance-unnecessary-value-param)
    const std::string& filename
) {
    std::size_t rows = mat.nrow();
    std::size_t cols = mat.ncol();

    // R matrices are natively column-major: the library reads the view and writes the file.
    Eigen::Map<Eigen::MatrixXd> r_map(REAL(mat),
                                      static_cast<Eigen::Index>(rows),
                                      static_cast<Eigen::Index>(cols));
    MemoryMappedMatrix<double>::from_matrix(r_map, filename);
}


//' @title Get Number of Rows in Memory Mapped Matrix
//'
//' @param ptr XPtr to MemoryMappedMatrix
//'
//' @return Integer number of rows
//'
//' @noRd
// [[Rcpp::export]]
int mmap_matrix_rows(
    XPtr<MemoryMappedMatrix<double>> ptr  // NOLINT(performance-unnecessary-value-param)
) {
    return static_cast<int>(ptr->rows());
}


//' @title Get Number of Columns in Memory Mapped Matrix
//'
//' @param ptr XPtr to MemoryMappedMatrix
//' @return Integer number of columns
//'
//' @noRd
// [[Rcpp::export]]
int mmap_matrix_cols(
    XPtr<MemoryMappedMatrix<double>> ptr  // NOLINT(performance-unnecessary-value-param)
) {
    return static_cast<int>(ptr->cols());
}


//' @title Get Total Size of Memory Mapped Matrix
//'
//' @param ptr XPtr to MemoryMappedMatrix
//'
//' @return Integer total size
//'
//' @noRd
// [[Rcpp::export]]
double mmap_matrix_size(
    XPtr<MemoryMappedMatrix<double>> ptr  // NOLINT(performance-unnecessary-value-param)
) {
    // double: an int overflows above 2^31 - 1 elements
    return static_cast<double>(ptr->size());
}


//' @title Read Block from Memory Mapped Matrix
//'
//' @param ptr XPtr to MemoryMappedMatrix
//' @param row_start Start row index (0-based)
//' @param row_count Number of rows to read
//' @param col_start Start column index (0-based)
//' @param col_count Number of columns to read
//'
//' @return NumericMatrix block
//'
//' @noRd
// [[Rcpp::export]]
NumericMatrix mmap_matrix_read_range(
    XPtr<MemoryMappedMatrix<double>> ptr, // NOLINT(performance-unnecessary-value-param)
    int row_start, int row_count,
    int col_start, int col_count) {

    const MemoryMappedMatrix<double>& cref = *ptr;
    auto map = cref.get_map();

    // Bounds checking
    if (row_start < 0 || col_start < 0 || row_count < 0 || col_count < 0 ||
        row_start + row_count > map.rows() || col_start + col_count > map.cols()) {
        stop("MemoryMappedMatrix: the block exceeds the " + std::to_string(map.rows()) + " x " +
             std::to_string(map.cols()) + " matrix.");
    }

    NumericMatrix result(row_count, col_count);
    Eigen::Map<Eigen::MatrixXd> res_map(REAL(result),
                                           row_count,
                                           col_count);
    res_map = map.block(row_start, col_start, row_count,
                       col_count);
    return result;
}


//' @title Get Single Element from Memory Mapped Matrix
//'
//' @param ptr XPtr to MemoryMappedMatrix
//' @param row Row index (0-based)
//' @param col Column index (0-based)
//'
//' @return Scalar double value
//'
//' @noRd
// [[Rcpp::export]]
double mmap_matrix_get_element(
    XPtr<MemoryMappedMatrix<double>> ptr, // NOLINT(performance-unnecessary-value-param)
    int row,
    int col
) {
    // The const accessor reads. The other one hands out a reference for writing
    // and refuses a matrix that is open in READ_ONLY mode.
    const MemoryMappedMatrix<double>& cref = *ptr;
    return cref(static_cast<std::size_t>(row), static_cast<std::size_t>(col));
}


//' @title Set Single Element in Memory Mapped Matrix
//'
//' @param ptr XPtr to MemoryMappedMatrix
//' @param row Row index (0-based)
//' @param col Column index (0-based)
//' @param value Value to write
//'
//' @noRd
// [[Rcpp::export]]
void mmap_matrix_set_element(
    XPtr<MemoryMappedMatrix<double>> ptr, // NOLINT(performance-unnecessary-value-param)
    int row,
    int col,
    double value
) {
    (*ptr)(static_cast<std::size_t>(row), static_cast<std::size_t>(col)) = value;
}


//' @title Write Block to Memory Mapped Matrix
//'
//' @param ptr XPtr to MemoryMappedMatrix
//' @param row_start Start row index (0-based)
//' @param row_count Number of rows
//' @param col_start Start column index (0-based)
//' @param col_count Number of columns
//' @param values NumericMatrix with values to write
//'
//' @noRd
// [[Rcpp::export]]
void mmap_matrix_write_range(
    XPtr<MemoryMappedMatrix<double>> ptr, // NOLINT(performance-unnecessary-value-param)
    int row_start, int row_count,
    int col_start, int col_count,
    NumericMatrix values // NOLINT(performance-unnecessary-value-param)
) {
    if (row_start < 0 || col_start < 0 || row_count < 0 || col_count < 0) {
        stop("MemoryMappedMatrix: write_block(): the start and the size of the block must be >= 0.");
    }
    // the library checks the shape, the bounds, the mode and a closed matrix
    const Eigen::Map<const Eigen::MatrixXd> val_map(REAL(values),
                                                    static_cast<Eigen::Index>(values.nrow()),
                                                    static_cast<Eigen::Index>(values.ncol()));
    ptr->write_block(static_cast<std::size_t>(row_start), static_cast<std::size_t>(row_count),
                     static_cast<std::size_t>(col_start), static_cast<std::size_t>(col_count), val_map);
}


// ========================================================================================
// Utils: the selectors' data normalization as a user-callable helper
// ========================================================================================

//' @title Apply the T-Rex data normalization to copies of X and y
//'
//' @param X Design matrix (read through a map; the library copies it).
//' @param y Response vector (read through a map).
//' @param scaling_mode "L2", "ZSCORE" or "NONE".
//' @param eps Dead-column threshold on the working L2 norm.
//'
//' @return List with X, y and params (scaling_mode, X_means, X_scales, y_mean).
//'
//' @noRd
// [[Rcpp::export]]
Rcpp::List rcpp_normalize_design(
    const Eigen::Map<Eigen::MatrixXd> X,
    const Eigen::Map<Eigen::VectorXd> y,
    const std::string& scaling_mode,
    double eps,
    int n_threads
) {
    return trex_r::with_library_warnings([&]() {
        namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
        dn::ScalingMode mode;
        if (scaling_mode == "L2") {
            mode = dn::ScalingMode::L2;
        } else if (scaling_mode == "ZSCORE") {
            mode = dn::ScalingMode::ZSCORE;
        } else if (scaling_mode == "NONE") {
            mode = dn::ScalingMode::NONE;
        } else {
            Rcpp::stop(trex_r::option_text("trex_normalize_design", "scaling_mode",
                                           R"("L2", "ZSCORE", "NONE")", scaling_mode));
        }

        const dn::NormalizedDesign d = dn::normalize_design(X, y, mode, eps, n_threads);

        return Rcpp::List::create(
            Rcpp::Named("X")      = d.X,
            Rcpp::Named("y")      = d.y,
            Rcpp::Named("params") = Rcpp::List::create(
                Rcpp::Named("scaling_mode") = scaling_mode,
                Rcpp::Named("X_means")      = d.params.X_means,
                Rcpp::Named("X_scales")     = d.params.X_scales,
                Rcpp::Named("y_mean")       = d.params.y_mean)
        );
    });
}

// ==============================================================================
// Thread controls: the OpenMP thread count the library uses.
// ==============================================================================

//' @noRd
// [[Rcpp::export]]
int rcpp_get_max_threads() {
    return trex::utils::openmp::get_max_threads();
}

//' @noRd
// [[Rcpp::export]]
int rcpp_get_num_threads() {
    return trex::utils::openmp::get_num_threads();
}

//' @noRd
// [[Rcpp::export]]
int rcpp_set_num_threads(int n) {
    return trex::utils::openmp::set_num_threads(n);
}
