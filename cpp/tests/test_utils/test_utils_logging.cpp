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
#include <iomanip>
#include <iostream>
#include <locale>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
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


#ifndef CRAN_BUILD
namespace {

/** @brief A receiver of the tests: it keeps each line and the thread that wrote it. */
struct Received {
    std::mutex mutex;
    std::vector<std::string> lines;
    std::vector<std::thread::id> threads;
};

Received& received()
{
    static Received r;
    return r;
}

void keep_line(const std::string& line)
{
    const std::lock_guard<std::mutex> lock(received().mutex);
    received().lines.push_back(line);
    received().threads.push_back(std::this_thread::get_id());
}

/** @brief Installs keep_line() for a scope and gives std::cout back at its end. */
struct ReceiverScope {
    ReceiverScope()
    {
        received().lines.clear();
        received().threads.clear();
        trex::utils::logging::InfoChannel::instance().set_receiver(&keep_line);
    }
    ~ReceiverScope()
    {
        trex::utils::logging::flush_info();
        trex::utils::logging::InfoChannel::instance().set_receiver(nullptr);
    }
};

} // namespace

/** @brief A line formats in a stream of its own: std::fixed stays in the line, and the stream of the program keeps
 *  its format. */
TEST(LoggingTest, AnInfoLineKeepsItsFormatToItself) {
    testing::internal::CaptureStdout();
    TREX_INFO("Est. FDR: " << std::fixed << std::setprecision(4) << 0.5);
    std::cout << 0.25 << '\n';
    const std::string output = testing::internal::GetCapturedStdout();
    EXPECT_EQ(output, "Est. FDR: 0.5000\n0.25\n");
}

namespace {

/** @brief A number format that differs from the classic one: 1.234.567 and 0,5. */
struct OtherNumbers : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
};

/** @brief Sets a global locale for a scope and gives the former one back. */
struct GlobalLocaleScope {
    explicit GlobalLocaleScope(const std::locale& locale) : previous(std::locale::global(locale)) {}
    ~GlobalLocaleScope() { std::locale::global(previous); }
    std::locale previous;
};

} // namespace

/** @brief A progress line and a warning format their numbers in the classic locale, also when the program
 *  set another global locale. */
TEST(LoggingTest, InfoAndWarningKeepTheClassicLocale) {
    const GlobalLocaleScope scope(std::locale(std::locale::classic(), new OtherNumbers));
    std::ostringstream of_the_program;
    of_the_program << 1234567 << " " << 0.5;
    ASSERT_EQ(of_the_program.str(), "1.234.567 0,5") << "the global locale of the test is not in effect";

    testing::internal::CaptureStdout();
    TREX_INFO("dummies = " << 1234567 << ", FDP = " << 0.5);
    EXPECT_EQ(testing::internal::GetCapturedStdout(), "dummies = 1234567, FDP = 0.5\n");

    lg::ScopedWarningCollector collector;
    TREX_WARN("dummies = " << 1234567 << ", FDP = " << 0.5);
    EXPECT_EQ(collector.take(), (std::vector<std::string>{"dummies = 1234567, FDP = 0.5"}));
}

/** @brief With a receiver, the lines of the calling thread go out at once, and the lines from inside a parallel
 *  region wait for the calling thread, which writes them before its next line or at flush_info(), each one
 *  whole. The line of the calling thread inside the region waits as well. */
TEST(LoggingTest, TheLinesOfWorkerThreadsWaitForTheCallingThread) {
    ReceiverScope scope;
    const std::thread::id calling = std::this_thread::get_id();
    TREX_INFO("first");
    ASSERT_EQ(received().lines, (std::vector<std::string>{"first"}));
    constexpr int n = 200;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(2) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        TREX_INFO("worker line " << i);
    }
#ifdef _OPENMP
    EXPECT_EQ(received().lines.size(), 1u) << "the lines of the parallel region wait";
#endif
    TREX_INFO("last");
    ASSERT_EQ(received().lines.size(), static_cast<std::size_t>(n + 2));
    EXPECT_EQ(received().lines.back(), "last");
    for (int i = 0; i < n; ++i) {
        EXPECT_NE(std::find(received().lines.begin(), received().lines.end(), "worker line " + std::to_string(i)),
                  received().lines.end()) << i;
    }
    for (const std::thread::id id : received().threads) EXPECT_EQ(id, calling);
}

/** @brief A binding writes the waiting lines at the end of its call with flush_info(). */
TEST(LoggingTest, FlushInfoWritesTheWaitingLines) {
    ReceiverScope scope;
#ifdef _OPENMP
    #pragma omp parallel num_threads(2)
    {
        TREX_INFO("from a worker");
    }
#else
    TREX_INFO("from a worker");
    TREX_INFO("from a worker");
#endif
    trex::utils::logging::flush_info();
    EXPECT_EQ(received().lines, (std::vector<std::string>{"from a worker", "from a worker"}));
}

/** @brief Without a receiver every line goes to std::cout at once and whole, also from a parallel region. */
TEST(LoggingTest, WithoutAReceiverEveryLineIsWrittenWhole) {
    testing::internal::CaptureStdout();
    constexpr int n = 100;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(2) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        TREX_INFO("line " << i);
    }
    std::istringstream in(testing::internal::GetCapturedStdout());
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) lines.push_back(line);
    ASSERT_EQ(lines.size(), static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        EXPECT_NE(std::find(lines.begin(), lines.end(), "line " + std::to_string(i)), lines.end()) << i;
    }
}
#endif

// ========================================================================================
} /* End of namespace trex::test::utils */
