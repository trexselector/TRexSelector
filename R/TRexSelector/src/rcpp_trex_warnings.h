// ==============================================================================
// rcpp_trex_warnings.h - The warnings of the library as R warnings
// ==============================================================================
#ifndef RCPP_TREX_WARNINGS_H
#define RCPP_TREX_WARNINGS_H
// ==============================================================================
/**
 * @file rcpp_trex_warnings.h
 *
 * @brief Runs a call into the library with its warnings collected and raises them as R warnings afterwards.
 *
 * @details TREX_WARN may run in a worker thread of a parallel region, where R must not be called. While a
 *  ScopedWarningCollector exists, the library collects instead, and the warnings reach R through warning() on
 *  the main thread after the call, so R code can catch them with tryCatch() or withCallingHandlers(). A text
 *  that occurred n > 1 times in one call is raised once, with " (n times)". The progress lines from inside a
 *  parallel region are written through Rcout after the call, on the main thread, before the warnings.
 */
// ==============================================================================

// std includes
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Rcpp includes
#include <Rcpp.h>

// TRex includes
#include <utils/logging/logger.hpp>

// ==============================================================================

namespace trex_r {

/**
 * @brief Raise each text as an R warning without the call.
 * @details warning() runs through Rcpp's protected evaluation, so options(warn = 2), which turns a warning into
 *  an error, arrives as a C++ exception and not as a jump over C++ frames.
 */
inline void raise_r_warnings(const std::vector<std::string>& texts) {
    if (texts.empty()) return;
    Rcpp::Function warning = Rcpp::Environment::base_env()["warning"];
    // The library counts from 0 and says so. R counts from 1, in a warning as in an error
    Rcpp::Function one_based = Rcpp::Environment::namespace_env("TRexSelector")[".one_based_message"];
    for (const std::string& text : texts) {
        warning(one_based(text), Rcpp::Named("call.") = false);
    }
}

/** @brief Whether a result has release(), as Rcpp::XPtr has: the finalizer runs at once and the pointer clears. */
template <class T, class = void>
struct has_release : std::false_type {};
template <class T>
struct has_release<T, std::void_t<decltype(std::declval<T&>().release())>> : std::true_type {};

/**
 * @brief Run f with the warnings of the library collected, then raise them as R warnings.
 * @details If f throws, the warnings it gave before are raised first and its error follows; an error of
 *  warning() itself then gives way to the error of f.
 * @param f Callable without arguments.
 * @return What f returns.
 */
template <class F>
auto with_library_warnings(F&& f) -> decltype(f()) {
    trex::utils::logging::ScopedWarningCollector collector;
    try {
        if constexpr (std::is_void_v<decltype(f())>) {
            f();
            trex::utils::logging::flush_info();
            raise_r_warnings(collector.take());
        } else {
            auto result = f();
            trex::utils::logging::flush_info();
            try {
                raise_r_warnings(collector.take());
            } catch (...) {
                // options(warn = 2) made a warning an error: the object that f built gives its data back now,
                // as a constructor that throws does, and not at the next garbage collection
                if constexpr (has_release<decltype(result)>::value) { result.release(); }
                throw;
            }
            return result;
        }
    } catch (...) {
        try {
            trex::utils::logging::flush_info();
            raise_r_warnings(collector.take());
        } catch (...) {
            // The error of f wins
        }
        throw;
    }
}

} // namespace trex_r

#endif /* RCPP_TREX_WARNINGS_H */
