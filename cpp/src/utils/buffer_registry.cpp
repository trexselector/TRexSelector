// ============================================================================
// buffer_registry.cpp
// ============================================================================
/**
 * @file buffer_registry.cpp
 *
 * @brief Implementation of the process-wide claim registry for buffers
 *        preprocessed in place (see buffer_registry.hpp).
 */
// ============================================================================

#include <utils/buffer_registry.hpp>

#include <map>
#include <mutex>
#include <stdexcept>

// ============================================================================

namespace trex::utils::buffer_registry {

namespace {

std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}

/** @brief The claimed ranges, begin -> end (one past the last byte); they never overlap. */
std::map<const char*, const char*>& registry() {
    static std::map<const char*, const char*> reg;
    return reg;
}

/** @brief Whether a claimed range meets [begin, end). The caller holds the mutex. */
bool overlaps_locked(const char* begin, const char* end) {
    auto& reg = registry();
    auto it = reg.lower_bound(end);   // the first range that starts at or after end
    if (it == reg.begin()) { return false; }
    --it;                             // the last range that starts before end; earlier ones end before it
    return it->second > begin;
}

} // namespace


bool is_claimed(const void* ptr, std::size_t bytes) {
    if (ptr == nullptr || bytes == 0) { return false; }
    const auto* begin = static_cast<const char*>(ptr);
    std::lock_guard<std::mutex> lock(registry_mutex());
    return overlaps_locked(begin, begin + bytes);
}


void claim_or_throw(const void* ptr, std::size_t bytes, const std::string& message) {
    if (ptr == nullptr || bytes == 0) { return; }
    const auto* begin = static_cast<const char*>(ptr);
    std::lock_guard<std::mutex> lock(registry_mutex());
    if (overlaps_locked(begin, begin + bytes)) {
        throw std::logic_error(message);
    }
    registry().emplace(begin, begin + bytes);
}


void release(const void* ptr) noexcept {
    if (ptr == nullptr) { return; }
    std::lock_guard<std::mutex> lock(registry_mutex());
    registry().erase(static_cast<const char*>(ptr));
}

} // namespace trex::utils::buffer_registry

// ============================================================================
