// =========================================================================
// utils/version.hpp
// =========================================================================
#ifndef TREX_UTILS_VERSION_HPP
#define TREX_UTILS_VERSION_HPP
// =========================================================================
/**
 * @file version.hpp
 *
 * @brief Version of the TRexSelector C++ library.
 *
 * @details The one place of the number. cpp/CMakeLists.txt reads the three
 * macros for the version of the project. The R package and the Python
 * package compile this header, so every surface names the same library.
 */
// =========================================================================

// std includes
#include <string>

// =========================================================================

// One number per line: cpp/CMakeLists.txt reads these lines by their names
#define TREX_LIBRARY_VERSION_MAJOR 1
#define TREX_LIBRARY_VERSION_MINOR 0
#define TREX_LIBRARY_VERSION_PATCH 3

// =========================================================================

namespace trex::utils {

// =========================================================================

/**
 * @brief Version of the C++ library as "major.minor.patch".
 * @details The R package and the Python package carry version numbers of their own. This is the version
 *          of the library they are built from: trex_library_version() in R and
 *          trexselector.utils.library_version() in Python return it.
 * @return The version, for example "1.0.3".
 */
inline std::string library_version() {
    return std::to_string(TREX_LIBRARY_VERSION_MAJOR) + "." + std::to_string(TREX_LIBRARY_VERSION_MINOR) + "." +
           std::to_string(TREX_LIBRARY_VERSION_PATCH);
}

// =========================================================================
} /* End of namespace trex::utils */

#endif /* End of TREX_UTILS_VERSION_HPP */
