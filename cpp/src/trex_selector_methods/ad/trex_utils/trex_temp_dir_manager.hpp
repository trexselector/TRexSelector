// =========================================================================
// utils/filesystem/temp_dir_manager.hpp
// =========================================================================
#ifndef UTILS_FILESYSTEM_TEMP_DIR_MANAGER_HPP
#define UTILS_FILESYSTEM_TEMP_DIR_MANAGER_HPP
// =========================================================================
/**
 * @file trex_temp_dir_manager.hpp
 *
 * @brief Utility for creating and cleaning up temporary directories with
 * safety checks.
 */
// =========================================================================

// std includes
#include <filesystem>
#include <string>
#include <random>
#include <system_error>
#include <stdexcept>
#include <sstream>
#include <iostream>

// utils includes
#include <utils/disk_space.hpp>
#include <utils/global_temp_dir.hpp>

// =========================================================================

// Embedding into namespace trex::trex_selector_methods::ad::utils::filesystem
namespace trex::trex_selector_methods::ad::utils::filesystem {

// =========================================================================

class TempDirManager {
private:
    inline static std::string custom_temp_dir = "";

public:
    /**
     * @brief Set a custom base directory for temporary files (e.g. for R compatibility).
     * @param temp_dir Path of an existing directory to use instead of the OS default temp directory, or an
     *        empty string for the OS default.
     * @throws std::invalid_argument if temp_dir is not empty and names no existing directory; the base
     *         directory stays as it was.
     */
    static void set_custom_temp_dir(const std::string& temp_dir) {
        if (!temp_dir.empty()) {
            std::error_code ec;
            if (!std::filesystem::is_directory(temp_dir, ec)) {
                throw std::invalid_argument("Temporary directory: '" + temp_dir + "' does not exist or is no "
                                            "directory. Create it first, or pass an existing directory.");
            }
        }
        custom_temp_dir = temp_dir;
        trex::utils::set_global_temp_dir(temp_dir);
    }


    /**
     * @brief Base directory new temporary directories are created in (the
     *        custom one if set, else the OS default, which honours TMPDIR).
     */
    static std::filesystem::path base_dir() {
        namespace fs = std::filesystem;
        return custom_temp_dir.empty() ? fs::temp_directory_path() : fs::path(custom_temp_dir);
    }

    /**
     * @brief Creates a unique temporary directory with safety checks.
     * @param prefix The prefix for the folder name (e.g., "trex_memmap_", "trex_warmstart_").
     * @param min_space_required Minimum free bytes required
     *        (e.g., 10GB = 10ULL * 1024 * 1024 * 1024).
     * @param what Description of the data for the disk-space error message.
     * @param hint Remedy appended to the disk-space error message.
     * @return The absolute path to the created temporary directory.
     * @throws std::runtime_error if the base directory does not exist, creation fails or disk space is
     *         insufficient; the message names the base directory.
     */
    static std::string create(const std::string& prefix, std::uintmax_t min_space_required = 0,
                              const std::string& what = "T-Rex selector (memory-mapped dummies): the temporary files",
                              const std::string& hint = "") {
        namespace fs = std::filesystem;

        const fs::path temp_base = base_dir();

        // 0. The base directory exists (it can vanish after the setter checked it)
        std::error_code base_ec;
        if (!fs::is_directory(temp_base, base_ec)) {
            throw std::runtime_error(what + " go into the temporary directory '" + temp_base.string() +
                                     "', which does not exist. Create it, or set another one (" +
                                     trex::utils::temp_dir_setter_names + ").");
        }

        // 1. Disk space check (before anything is created)
        trex::utils::disk_space::require_free_space(temp_base, min_space_required, what, hint);

        // 2. RNG for unique hex string
        std::random_device rd;
        std::mt19937_64 gen(rd());
        std::uniform_int_distribution<uint64_t> dis;

        // 3. Retry loop for directory creation
        const int max_retries = 10;
        std::error_code ec;
        for (int i = 0; i < max_retries; ++i) {
            std::stringstream hex_str;
            hex_str << std::hex << dis(gen);
            fs::path candidate = temp_base / (prefix + hex_str.str());

            ec.clear();
            if (fs::create_directory(candidate, ec)) {
                return candidate.string();
            }
        }

        throw std::runtime_error(what + ": no directory could be created in the temporary directory '" +
                                 temp_base.string() + "' after " + std::to_string(max_retries) + " attempts" +
                                 (ec ? " (" + ec.message() + ")" : std::string()) + ". Make it writable, or set "
                                 "another one (" + trex::utils::temp_dir_setter_names + ").");
    }


    /**
     * @brief Safely removes a directory and all its contents.
     * @param path The path to the directory.
     * @param throw_on_error If false, filesystem errors are swallowed (useful for destructors).
     */
    static void remove(const std::string& path, bool throw_on_error = true) {
        namespace fs = std::filesystem;
        if (path.empty() || !fs::exists(path)) return;

        std::error_code ec;
        fs::remove_all(path, ec);

        if (ec && throw_on_error) {
            throw std::runtime_error("T-Rex selector (memory-mapped dummies): Failed to remove directory '" +
                path + "': " + ec.message());
        }
    }
};

// =========================================================================
} /* End of namespace trex::trex_selector_methods::ad::utils::filesystem */
// =========================================================================
#endif /* End of UTILS_FILESYSTEM_TEMP_DIR_MANAGER_HPP */
