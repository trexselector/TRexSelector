// ========================================================================================
/**
 * @file test_utils_logging.cpp
 *
 * @brief Unit tests for logging utilities in utils_logging.hpp
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <algorithm>
#include <string>
#include <vector>

// project utils includes
#include <utils/logging/logger.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::utils {

/** @brief Test the TREX_INFO macro. */
TEST(LoggingTest, InfoMacro) {
#ifndef CRAN_BUILD
    testing::internal::CaptureStdout();
    TREX_INFO("Test Info Message");
    std::string output = testing::internal::GetCapturedStdout();
    EXPECT_NE(output.find("Test Info Message"), std::string::npos);
#else
    // Behavior under CRAN build directs to Rcpp::Rcout,
    // which cannot be trivially captured natively here.
    SUCCEED();
#endif
}


/** @brief Test the TREX_WARN macro. */
TEST(LoggingTest, WarnMacro) {
#ifndef CRAN_BUILD
    testing::internal::CaptureStderr();
    TREX_WARN("Test Warning Message");
    std::string output = testing::internal::GetCapturedStderr();
    EXPECT_NE(output.find("Test Warning Message"), std::string::npos);
#else
    // Behavior under CRAN build directs to Rcpp::Rcerr
    SUCCEED();
#endif
}

namespace lg = trex::utils::logging;

/** @brief Inside a collecting scope TREX_WARN prints nothing, and take() gives each text once in the order of its
 *         first occurrence, with the count of a repeated text. Afterwards the buffer is empty. */
TEST(LoggingTest, CollectorCountsRepeatedWarnings) {
    testing::internal::CaptureStderr();
    std::vector<std::string> taken;
    {
        lg::ScopedWarningCollector collector;
        TREX_WARN("first " << 1);
        TREX_WARN("second");
        TREX_WARN("first " << 1);
        TREX_WARN("first " << 1);
        taken = collector.take();
        EXPECT_TRUE(collector.take().empty());
    }
    const std::string printed = testing::internal::GetCapturedStderr();
    EXPECT_TRUE(printed.empty()) << printed;
    EXPECT_EQ(taken, (std::vector<std::string>{"first 1 (3 times)", "second"}));
    EXPECT_FALSE(lg::collecting_warnings());
}

/** @brief An inner scope takes nothing, the outer one takes the warnings of both. */
TEST(LoggingTest, OnlyTheOutermostCollectorTakes) {
    lg::ScopedWarningCollector outer;
    TREX_WARN("outer");
    {
        lg::ScopedWarningCollector inner;
        TREX_WARN("inner");
        EXPECT_TRUE(inner.take().empty());
    }
    EXPECT_EQ(outer.take(), (std::vector<std::string>{"outer", "inner"}));
}

/** @brief Switched-off warnings stay off inside a collecting scope. */
TEST(LoggingTest, CollectorKeepsSwitchedOffWarningsOff) {
    lg::ScopedWarningCollector collector;
    {
        const lg::ScopedWarningsOff quiet(true);
        TREX_WARN("silent");
    }
    TREX_WARN("heard");
    EXPECT_EQ(collector.take(), (std::vector<std::string>{"heard"}));
}

/** @brief Warnings of the threads of a parallel region are collected under the lock, and every one is counted. */
TEST(LoggingTest, CollectorTakesTheWarningsOfAParallelRegion) {
    lg::ScopedWarningCollector collector;
    constexpr int kIterations = 400;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(4)
#endif
    for (int i = 0; i < kIterations; ++i) {
        TREX_WARN((i % 2 == 0 ? "even" : "odd"));
    }
    // The order is that of the first occurrence, which the threads decide
    std::vector<std::string> taken = collector.take();
    std::sort(taken.begin(), taken.end());
    EXPECT_EQ(taken, (std::vector<std::string>{"even (200 times)", "odd (200 times)"}));
}

// ========================================================================================
} /* End of namespace trex::test::utils */
