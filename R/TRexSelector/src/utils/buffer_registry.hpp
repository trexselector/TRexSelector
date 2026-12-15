// ============================================================================
// buffer_registry.hpp
// ============================================================================
#ifndef UTILS_BUFFER_REGISTRY_HPP
#define UTILS_BUFFER_REGISTRY_HPP
// ============================================================================
/**
 * @file buffer_registry.hpp
 *
 * @brief Process-wide registry of data buffers currently preprocessed in
 *        place by a live writer: a T-solver, a T-Rex selector or a PCA (the
 *        single-owner invariant for zero-copy inputs).
 *
 * @details The writers work on the caller's buffers through Eigen maps and,
 *          when asked to center or normalize, transform those buffers IN
 *          PLACE; the transformation is undone by an explicit restore() or by
 *          the selector at the end of its run. A second in-place
 *          preprocessing of a buffer that is already transformed is not
 *          idempotent: it moves the data by rounding, and downstream
 *          near-ties resolve differently. The registry makes the invariant
 *          executable: a writer claims the bytes of each buffer it
 *          transforms for as long as it holds it, and a second writer on any
 *          byte of a claimed range throws with an explanation. Readers never
 *          claim, and the in-place transforms of the scalers check the
 *          registry before they write.
 *
 *          A claim is the address range of a matrix, so two views that
 *          share memory (a NumPy slice and its base, two overlapping column
 *          blocks) meet each other. A claim lives only as long as the
 *          claiming object (RAII BufferClaim): a claim that outlived its
 *          owner could collide with a new matrix at the same address in an R
 *          or Python session. A claim of zero bytes claims nothing.
 */
// ============================================================================

#include <cstddef>
#include <string>

// ============================================================================

namespace trex::utils::buffer_registry {

/** @brief Whether a live writer holds any byte of [ptr, ptr + bytes). */
bool is_claimed(const void* ptr, std::size_t bytes);

/** @brief Whether a live writer holds the byte at ptr. */
inline bool is_claimed(const void* ptr) { return is_claimed(ptr, 1); }

/**
 * @brief Claim the bytes [ptr, ptr + bytes) for in-place preprocessing.
 *
 * @throws std::logic_error with `message` if a live writer holds any of them.
 */
void claim_or_throw(const void* ptr, std::size_t bytes, const std::string& message);

/** @brief Claim the byte at ptr (the range of a buffer of unknown size). */
inline void claim_or_throw(const void* ptr, const std::string& message) { claim_or_throw(ptr, 1, message); }

/** @brief Release the claim that starts at ptr (no-op for a null or unclaimed pointer). */
void release(const void* ptr) noexcept;


/**
 * @brief RAII claim on one buffer: claims on construction, releases on
 *        destruction or release(); movable (the claim travels with the
 *        moved-to object), not copyable.
 */
class BufferClaim {
public:
    BufferClaim() = default;

    /** @brief Claims [ptr, ptr + bytes); throws (via claim_or_throw) if a byte of it is held. */
    BufferClaim(const void* ptr, std::size_t bytes, const std::string& message) {
        claim_or_throw(ptr, bytes, message);
        if (bytes > 0) { ptr_ = ptr; }
    }

    /** @brief Claims the byte at ptr. */
    BufferClaim(const void* ptr, const std::string& message) : BufferClaim(ptr, 1, message) {}

    ~BufferClaim() { release(); }

    BufferClaim(BufferClaim&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }

    BufferClaim& operator=(BufferClaim&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }

    BufferClaim(const BufferClaim&) = delete;
    BufferClaim& operator=(const BufferClaim&) = delete;

    /** @brief Release the claim early (idempotent). */
    void release() noexcept {
        if (ptr_ != nullptr) {
            buffer_registry::release(ptr_);
            ptr_ = nullptr;
        }
    }

    /** @brief Whether this object currently holds a claim. */
    bool active() const noexcept { return ptr_ != nullptr; }

private:
    const void* ptr_ = nullptr;
};

} // namespace trex::utils::buffer_registry

// ============================================================================
#endif /* UTILS_BUFFER_REGISTRY_HPP */
