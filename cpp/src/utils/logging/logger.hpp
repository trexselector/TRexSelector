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
 *        While a binding holds a ScopedWarningCollector, TREX_WARN collects
 *        instead of printing, and the binding raises the collected warnings
 *        in its own language after the call (R warning(), Python
 *        UserWarning), on the main thread. TREX_INFO, the progress output,
 *        formats each line on its own in the classic locale and writes it at
 *        once (R Rcout, the receiver of a binding, std::cout with a flush).
 *        In R and with a receiver, a line from inside a parallel region waits
 *        until the calling thread writes again or a binding ends its call.
 */
//===================================================================================
#ifndef TREX_UTILS_LOGGING_LOGGER_HPP
#define TREX_UTILS_LOGGING_LOGGER_HPP
// ===================================================================================

#include <atomic>
#include <cstddef>
#include <locale>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sstream> // IWYU pragma: keep (TREX_INFO, TREX_WARN)
#ifdef _OPENMP
    #include <omp.h>
#endif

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

/**
 * @brief The warnings of TREX_WARN while a binding collects them: each distinct text once, in the order of
 *        its first occurrence, with the number of its occurrences.
 *
 * @details Worker threads of a parallel region append under a lock. Two threads of the host language that
 *  run the library at the same time share the buffer, and the scope that ends last raises the warnings of both.
 */
class WarningBuffer {
public:
    /** @brief The buffer of the process. */
    static WarningBuffer& instance() {
        static WarningBuffer buffer;
        return buffer;
    }

    /** @brief Append a text, or count it once more if it is there already. */
    void push(const std::string& text) {
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto it = index_.find(text);
        if (it != index_.end()) {
            ++entries_[it->second].second;
        } else {
            index_.emplace(text, entries_.size());
            entries_.emplace_back(text, 1);
        }
    }

    /** @brief The texts and empty the buffer; a text that occurred n > 1 times ends with " (n times)". */
    std::vector<std::string> take() {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> out;
        out.reserve(entries_.size());
        for (const auto& [text, count] : entries_) {
            out.push_back(count == 1 ? text : text + " (" + std::to_string(count) + " times)");
        }
        entries_.clear();
        index_.clear();
        return out;
    }

    /** @brief Number of scopes that collect at present. */
    std::atomic<int>& depth() noexcept { return depth_; }

private:
    WarningBuffer() = default;
    std::mutex mutex_;
    std::vector<std::pair<std::string, std::size_t>> entries_;
    std::unordered_map<std::string, std::size_t> index_;
    std::atomic<int> depth_{0};
};

/**
 * @brief Collects the warnings of TREX_WARN for the time of a scope, for a binding that raises them in its own
 *        language after the call.
 *
 * @details Scopes nest, and only the outermost one takes the warnings: take() of an inner scope returns
 *  nothing, so they wait for the outermost one. Warnings stay off where ScopedWarningsOff or
 *  set_warnings_enabled() switched them off.
 */
class ScopedWarningCollector {
public:
    ScopedWarningCollector() noexcept { WarningBuffer::instance().depth().fetch_add(1); }
    ~ScopedWarningCollector() { WarningBuffer::instance().depth().fetch_sub(1); }

    ScopedWarningCollector(const ScopedWarningCollector&) = delete;
    ScopedWarningCollector& operator=(const ScopedWarningCollector&) = delete;

    /** @brief The collected warnings if this is the outermost scope, else nothing. */
    std::vector<std::string> take() {
        if (WarningBuffer::instance().depth().load() != 1) return {};
        return WarningBuffer::instance().take();
    }
};

/** @brief Whether a scope collects the warnings at present. */
inline bool collecting_warnings() noexcept {
    return WarningBuffer::instance().depth().load(std::memory_order_relaxed) > 0;
}

/** @brief Whether the caller runs inside a parallel region of OpenMP. */
inline bool in_parallel_region() noexcept {
#ifdef _OPENMP
    return omp_in_parallel() != 0;
#else
    return false;
#endif
}

/**
 * @brief The progress lines of TREX_INFO: the receiver that a binding installs, and the lines from inside a
 *        parallel region that wait for the calling thread.
 *
 * @details A binding writes a line in its own language: R through Rcout, Python through sys.stdout, which
 *  needs the GIL. Neither may be called from a worker thread of a parallel region, so a line from inside a
 *  region waits here, the one of the calling thread included, and the calling thread writes it before its next
 *  line behind the region or when the binding ends the call (flush_info()).
 */
class InfoChannel {
public:
    /** @brief A receiver writes one line, without its line break. */
    using Receiver = void (*)(const std::string&);

    /** @brief The channel of the process. */
    static InfoChannel& instance() {
        static InfoChannel channel;
        return channel;
    }

    /** @brief Install the receiver of a binding; nullptr gives std::cout back. A program with a receiver of its
     *  own calls flush_info() behind a call of the library, so a line that waits is written. */
    void set_receiver(Receiver receiver) noexcept { receiver_.store(receiver); }

    /** @brief The receiver of a binding, or nullptr. */
    Receiver receiver() const noexcept { return receiver_.load(); }

    /** @brief Keep a line from inside a parallel region for the calling thread. */
    void hold(const std::string& line) {
        const std::lock_guard<std::mutex> lock(mutex_);
        held_.push_back(line);
    }

    /** @brief The held lines, in their order, and an empty store. */
    std::vector<std::string> take() {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> out;
        out.swap(held_);
        return out;
    }

    /** @brief The lock of std::cout, so the lines of several threads stay whole. */
    std::mutex& stream_mutex() noexcept { return stream_mutex_; }

private:
    InfoChannel() = default;
    std::mutex mutex_;
    std::mutex stream_mutex_;
    std::vector<std::string> held_;
    std::atomic<Receiver> receiver_{nullptr};
};

/** @brief Write one progress line now: R Rcout, the receiver of a binding, or std::cout with a flush. */
inline void write_info_line(const std::string& line);

/** @brief Whether a line from inside a parallel region waits for the calling thread: in R and with a receiver. */
inline bool holds_worker_lines() noexcept;

/** @brief Write the lines that wait, on the calling thread. A binding calls it after each call. */
inline void flush_info()
{
    for (const std::string& line : InfoChannel::instance().take()) write_info_line(line);
}

/** @brief A progress line of the library: written at once, or held inside a parallel region in R and with a
 *  receiver (omp_in_parallel() holds for every thread of the region, the calling one included). */
inline void emit_info(const std::string& line)
{
    if (in_parallel_region() && holds_worker_lines()) {
        InfoChannel::instance().hold(line);
        return;
    }
    flush_info();
    write_info_line(line);
}

/**
 * @brief Hand a warning to the collecting scope, or print it.
 *
 * @details Under CRAN_BUILD a warning from a parallel region is collected even without a scope, because R must
 *  not be called from a worker thread; the next scope raises it.
 */
inline void emit_warning(const std::string& text);

} // namespace trex::utils::logging

#ifdef CRAN_BUILD
    #include <Rcpp.h>

    inline void trex::utils::logging::write_info_line(const std::string& line) {
        Rcpp::Rcout << line << "\n";
    }

    inline bool trex::utils::logging::holds_worker_lines() noexcept { return true; }

    inline void trex::utils::logging::emit_warning(const std::string& text) {
        if (collecting_warnings() || in_parallel_region()) {
            WarningBuffer::instance().push(text);
        } else {
            Rcpp::Rcerr << text << "\n";
        }
    }

#else
    #include <iostream> // IWYU pragma: keep (std::cout of TREX_INFO and TREX_WARN)

    inline void trex::utils::logging::write_info_line(const std::string& line) {
        if (const InfoChannel::Receiver receiver = InfoChannel::instance().receiver()) {
            receiver(line);
            return;
        }
        const std::lock_guard<std::mutex> lock(InfoChannel::instance().stream_mutex());
        std::cout << line << '\n' << std::flush;
    }

    inline bool trex::utils::logging::holds_worker_lines() noexcept {
        return InfoChannel::instance().receiver() != nullptr;
    }

    inline void trex::utils::logging::emit_warning(const std::string& text) {
        if (collecting_warnings()) {
            WarningBuffer::instance().push(text);
        } else {
            std::cerr << text << "\n";
        }
    }
#endif

/** @brief A progress line of the library, formatted in a stream of its own, so a manipulator such as std::fixed
 *  stays in the line, and handed to emit_info(). The stream has the classic locale, so a global locale of the
 *  program does not change the numbers. */
#define TREX_INFO(msg) do { \
    std::ostringstream trex_info_stream_; \
    trex_info_stream_.imbue(std::locale::classic()); \
    trex_info_stream_ << msg; \
    trex::utils::logging::emit_info(trex_info_stream_.str()); \
} while(0)

/** @brief A warning of the library: printed, or collected while a binding holds a ScopedWarningCollector. Its
 *  text is formatted in the classic locale, as a progress line. */
#define TREX_WARN(msg) do { \
    if (trex::utils::logging::warnings_enabled()) { \
        std::ostringstream trex_warn_stream_; \
        trex_warn_stream_.imbue(std::locale::classic()); \
        trex_warn_stream_ << msg; \
        trex::utils::logging::emit_warning(trex_warn_stream_.str()); \
    } \
} while(0)

//===================================================================================
#endif /* End of TREX_UTILS_LOGGING_LOGGER_HPP */
