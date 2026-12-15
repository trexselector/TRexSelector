// =========================================================================================
// rcpp_mem_holders.h - Counts the R objects that hold a memory-mapped matrix.
// =========================================================================================
#ifndef TREX_RCPP_MEM_HOLDERS_H
#define TREX_RCPP_MEM_HOLDERS_H

#include <Rcpp.h>
#include <cstddef>
#include <unordered_map>

// ========================================================================================
// A holder is an R object that keeps a map of the mapped memory after its constructor
// returned: a selector, a T-solver or a PCA object. mem_close() and mem_unlink() refuse
// while a matrix has holders, because they release the memory under such a map.
// ========================================================================================

/**
 * @brief The number of holders of every memory-mapped matrix.
 *
 * @details The key is the address of the matrix. It stays valid while a token
 *  counts, because the token protects the handle. The table is read and
 *  written on the main thread of R alone, by the creators and the finalizers.
 */
inline std::unordered_map<const void*, std::size_t>& mmap_holder_counts() {
    // Never destroyed: a token may be finalized while the session shuts down
    static auto* counts = new std::unordered_map<const void*, std::size_t>();
    return *counts;
}

/**
 * @brief Number of holders of a memory-mapped matrix.
 *
 * @param matrix Address of the matrix.
 */
inline std::size_t mmap_holders_of(const void* matrix) {
    const auto& counts = mmap_holder_counts();
    const auto it = counts.find(matrix);
    return it == counts.end() ? 0 : it->second;
}

/**
 * @brief Finalizer of a token: it gives its count back, once.
 *
 * @param token The token of hold_mmap().
 */
inline void release_mmap_hold(SEXP token) {
    const void* matrix = R_ExternalPtrAddr(token);
    if (matrix == nullptr) {
        return;
    }
    auto& counts = mmap_holder_counts();
    const auto it = counts.find(matrix);
    if (it != counts.end() && --it->second == 0) {
        counts.erase(it);
    }
    R_ClearExternalPtr(token);
}

/**
 * @brief The external pointer of an object that writes into data of R or into a file: a selector, a
 *        T-solver or a PCA.
 *
 * @details Its finalizer also runs when the session ends, so an object that never ran gives a
 *  memory-mapped file back, as C++ and Python do. The handle of a file keeps the default of Rcpp, no
 *  finalizer at the end, so no mapping goes before an object writes back through it.
 *
 * @param object The object, owned by the pointer from here on.
 * @param prot   The protection slot: the R data and the tokens of the files that the object views.
 */
template <class T>
Rcpp::XPtr<T> writer_xptr(T* object, SEXP prot) {
    Rcpp::XPtr<T> ptr(object, false, R_NilValue, prot);
    R_RegisterCFinalizerEx(ptr, &Rcpp::finalizer_wrapper<T, &Rcpp::standard_delete_finalizer<T>>,
                           static_cast<Rboolean>(1));
    return ptr;
}

/**
 * @brief Count one holder of a memory-mapped matrix.
 *
 * @param handle The handle, an external pointer of class "mmap_matrix".
 *
 * @return A token for the protection slot of the holder. It protects the
 *  handle, and it gives the count back when R finalizes it. The returned
 *  object protects the token until the slot takes it, because a garbage
 *  collection that finds the token unprotected schedules its finalizer.
 */
inline Rcpp::RObject hold_mmap(SEXP handle) {
    void* matrix = R_ExternalPtrAddr(handle);
    Rcpp::RObject token(R_MakeExternalPtr(matrix, R_NilValue, handle));
    R_RegisterCFinalizerEx(token, release_mmap_hold, static_cast<Rboolean>(1));
    try {
        ++mmap_holder_counts()[matrix];
    } catch (...) {
        // Not counted, so the finalizer must not give a count back
        R_ClearExternalPtr(token);
        throw;
    }
    return token;
}

/**
 * @brief hold_mmap() for a handle, and the object itself for an R matrix.
 *
 * @param m A handle of class "mmap_matrix" or an R matrix.
 */
inline Rcpp::RObject hold_if_mmap(SEXP m) {
    return Rf_inherits(m, "mmap_matrix") ? hold_mmap(m) : Rcpp::RObject(m);
}

/**
 * @brief Give the count of a token back at once, before R finalizes it.
 *
 * @param held An element of a protection slot: a token of hold_if_mmap() or an R matrix.
 */
inline void release_if_token(SEXP held) {
    if (TYPEOF(held) == EXTPTRSXP && !Rf_inherits(held, "mmap_matrix")) {
        release_mmap_hold(held);
    }
}

// =========================================================================================
#endif /* End of TREX_RCPP_MEM_HOLDERS_H */
// =========================================================================================
