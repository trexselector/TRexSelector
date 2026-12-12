// ========================================================================================
/**
 * @file test_utils_version.cpp
 *
 * @brief The version of the library: one number in utils/version.hpp, which the CMake project reads.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// project includes
#include <utils/version.hpp>

// std includes
#include <regex>
#include <string>

// ========================================================================================

namespace trex::test::utils::version {

/** @brief library_version() is "major.minor.patch" of the three macros and the version of the CMake project. */
TEST(VersionTest, LibraryVersionIsTheVersionOfTheProject) {
    const std::string version = trex::utils::library_version();
    EXPECT_TRUE(std::regex_match(version, std::regex("[0-9]+\\.[0-9]+\\.[0-9]+"))) << version;
    EXPECT_EQ(version, std::to_string(TREX_LIBRARY_VERSION_MAJOR) + "." +
                       std::to_string(TREX_LIBRARY_VERSION_MINOR) + "." +
                       std::to_string(TREX_LIBRARY_VERSION_PATCH));
    EXPECT_EQ(version, std::string(TREX_TEST_PROJECT_VERSION));
}

}  // namespace trex::test::utils::version
