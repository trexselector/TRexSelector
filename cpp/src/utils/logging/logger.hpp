//===================================================================================
/**
 * @brief Logging utilities for TREX framework to support console outputs in
 *        compliance with Rcpp and CRAN policies.
 *        Provides macros for info and warning messages that adapt to
 *        the build environment (Rcpp or standard C++), plus a process-wide
 *        runtime mute for the warning stream (MC simulation harnesses spawn
 *        hundreds of solver instances; repeated per-instance warnings would
 *        otherwise drown the simulation output). Muting only affects the
 *        console print — solvers still record every warning in their
 *        warnings_ vector for programmatic retrieval (get_warnings()).
 */
//===================================================================================
#ifndef TREX_UTILS_LOGGING_LOGGER_HPP
#define TREX_UTILS_LOGGING_LOGGER_HPP
// ===================================================================================

#include <atomic>

namespace trex::utils::logging {

/** @brief Process-wide switch for the warning stream (default: enabled). */
inline std::atomic<bool>& warnings_enabled_flag() noexcept
{
    static std::atomic<bool> enabled{true};
    return enabled;
}

/** @brief Whether TREX_WARN currently prints to the warning stream. */
inline bool warnings_enabled() noexcept
{
    return warnings_enabled_flag().load(std::memory_order_relaxed);
}

/** @brief Enable/disable the warning stream (warnings stay recorded). */
inline void set_warnings_enabled(bool enabled) noexcept
{
    warnings_enabled_flag().store(enabled, std::memory_order_relaxed);
}

/**
 * @brief Switches the warning stream off for a scope, when asked to, and restores the former
 *        state at the end of the scope or at restore().
 *
 * @details A caller that has already given a warning, a binding in the warning of its own
 *  language for example, keeps the same message from appearing twice.
 */
class ScopedWarningsOff {
public:
    /** @brief Switches the stream off when @p off is true. */
    explicit ScopedWarningsOff(bool off) noexcept
        : previous_(warnings_enabled()), active_(off)
    {
        if (active_) set_warnings_enabled(false);
    }

    /** @brief Restores the former state before the end of the scope. */
    void restore() noexcept
    {
        if (active_) set_warnings_enabled(previous_);
        active_ = false;
    }

    ~ScopedWarningsOff() { restore(); }

    ScopedWarningsOff(const ScopedWarningsOff&) = delete;
    ScopedWarningsOff& operator=(const ScopedWarningsOff&) = delete;

private:
    bool previous_;
    bool active_;
};

} // namespace trex::utils::logging

#ifdef CRAN_BUILD
    #include <Rcpp.h>

    #define TREX_INFO(msg) do { Rcpp::Rcout << msg << "\n"; } while(0)
    #define TREX_WARN(msg) do { \
        if (trex::utils::logging::warnings_enabled()) { \
            Rcpp::Rcerr << msg << "\n"; \
        } \
    } while(0)

#else
    #include <iostream> // IWYU pragma: keep

    #define TREX_INFO(msg) do { std::cout << msg << "\n"; } while(0)
    #define TREX_WARN(msg) do { \
        if (trex::utils::logging::warnings_enabled()) { \
            std::cerr << msg << "\n"; \
        } \
    } while(0)
#endif

//===================================================================================
#endif /* End of TREX_UTILS_LOGGING_LOGGER_HPP */
