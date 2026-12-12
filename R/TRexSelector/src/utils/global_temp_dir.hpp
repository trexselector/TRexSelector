// =========================================================================
// utils/global_temp_dir.hpp
// =========================================================================
#ifndef TREX_UTILS_GLOBAL_TEMP_DIR_HPP
#define TREX_UTILS_GLOBAL_TEMP_DIR_HPP
// =========================================================================
/**
 * @file global_temp_dir.hpp
 *
 * @brief Foundation-level utility for a process-wide custom temporary
 * directory path.
 *
 * @details Provides a thin, header-only singleton string accessible from
 * any layer. Higher-level components (e.g., TempDirManager) set the value;
 * lower-level components (e.g., BlockTiledMatrixPolicy) read it without
 * creating an upward layer dependency.
 */
// =========================================================================

// std includes
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

// =========================================================================

namespace trex::utils {

// =========================================================================

/**
 * @brief Returns a reference to the process-wide custom temporary directory
 * string. Empty string means "use OS default".
 */
inline std::string& _global_temp_dir_store() {
    static std::string s;
    return s;
}

namespace detail {

/**
 * @brief Set the process-wide temporary directory after a check that it exists.
 * @details The one implementation behind TempDirManager::set_custom_temp_dir(), the public setter.
 * @param dir Path of an existing directory, or an empty string for the OS default.
 * @throws std::invalid_argument if dir is not empty and names no existing directory; the directory stays
 *         as it was.
 */
inline void set_temp_dir(const std::string& dir) {
    if (!dir.empty()) {
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) {
            throw std::invalid_argument("Temporary directory: '" + dir + "' does not exist or is no "
                                        "directory. Create it first, or pass an existing directory.");
        }
    }
    _global_temp_dir_store() = dir;
}

} // namespace detail

/**
 * @brief Old setter of the temporary directory, kept for one release. It does what
 *        TempDirManager::set_custom_temp_dir() does, so the directory is checked now.
 * @param dir Path of an existing directory, or an empty string for the OS default.
 * @throws std::invalid_argument if dir is not empty and names no existing directory.
 * @deprecated Use TempDirManager::set_custom_temp_dir().
 */
[[deprecated("Use trex::trex_selector_methods::ad::utils::filesystem::TempDirManager::set_custom_temp_dir()")]]
inline void set_global_temp_dir(const std::string& dir) {
    detail::set_temp_dir(dir);
}

/**
 * @brief Get the process-wide temporary directory as a filesystem path.
 * @return The custom temp directory if set; otherwise the OS default.
 */
inline std::filesystem::path get_global_temp_dir() {
    const std::string& s = _global_temp_dir_store();
    return s.empty() ? std::filesystem::temp_directory_path()
                     : std::filesystem::path(s);
}

/** @brief Where the temporary directory is set, on the three surfaces, for error messages. */
inline constexpr const char* temp_dir_setter_names =
    "trex_set_temp_dir() in R, trexselector.utils.set_temp_dir() in Python, "
    "TempDirManager::set_custom_temp_dir() in C++";

// =========================================================================
} /* End of namespace trex::utils */

#endif /* End of TREX_UTILS_GLOBAL_TEMP_DIR_HPP */
