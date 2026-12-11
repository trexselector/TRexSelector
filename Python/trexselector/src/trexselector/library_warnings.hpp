// ==============================================================================
// library_warnings.hpp - The warnings of the library as Python warnings
// ==============================================================================
#ifndef TREX_PYTHON_LIBRARY_WARNINGS_HPP
#define TREX_PYTHON_LIBRARY_WARNINGS_HPP
// ==============================================================================
/**
 * @file library_warnings.hpp
 *
 * @brief Runs a call into the library with its warnings collected and raises them as Python warnings afterwards.
 *
 * @details TREX_WARN may run in a worker thread of a parallel region, without the GIL. While a
 *  ScopedWarningCollector exists, the library collects instead, and the warnings reach Python as UserWarning
 *  after the call, with the GIL, so the warnings module filters, records and turns them into errors. A text
 *  that occurred n > 1 times in one call is raised once, with " (n times)". The progress lines of TREX_INFO go
 *  to sys.stdout through write_to_python(), which the module installs at import, and the lines from inside a
 *  parallel region are written after the call, before the warnings. The exception of a signal handler that
 *  ran at a progress line, a KeyboardInterrupt for example, is raised when the call ends.
 */
// ==============================================================================

// std includes
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// pybind11 includes
#include <pybind11/pybind11.h>

// TRex includes
#include <utils/logging/logger.hpp>

// ==============================================================================

namespace trex_py {

/**
 * @brief The exception that a signal handler raised at a progress line of this thread, or nullptr. It waits
 *        here for the end of the call. Read and written with the GIL.
 */
inline pybind11::error_already_set*& kept_signal_error() {
    thread_local pybind11::error_already_set* kept = nullptr;
    return kept;
}

/** @brief Keep the exception of a signal handler for the end of the call; the first one stays. */
inline void keep_signal_error(pybind11::error_already_set&& error) {
    if (kept_signal_error() == nullptr) {
        kept_signal_error() = new pybind11::error_already_set(std::move(error));
    }
}

/**
 * @brief Raise the exception that a signal handler left at a progress line, if any.
 * @throws pybind11::error_already_set the kept exception, a KeyboardInterrupt for example.
 */
inline void raise_kept_signal_error() {
    if (kept_signal_error() == nullptr) return;
    pybind11::gil_scoped_acquire gil;
    const std::unique_ptr<pybind11::error_already_set> kept(kept_signal_error());
    kept_signal_error() = nullptr;
    throw pybind11::error_already_set(*kept);
}

/**
 * @brief The receiver of the progress lines of the library: one line to sys.stdout, then a flush, with the
 *        GIL. So the lines reach a notebook, keep their order with print() in a pipe, and pytest captures them.
 * @details The library calls it on the calling thread alone. A signal that waits is handled before the write,
 *  and what its handler raises is kept for the end of the call, so an interrupt is not lost inside write().
 *  A write that fails, a closed sys.stdout for example, drops the line, because progress output must not end
 *  a run.
 */
inline void write_to_python(const std::string& line) {
    if (!Py_IsInitialized()) return;
    pybind11::gil_scoped_acquire gil;
    if (PyErr_CheckSignals() != 0) keep_signal_error(pybind11::error_already_set());
    try {
        const pybind11::object out = pybind11::module_::import("sys").attr("stdout");
        if (out.is_none()) return;
        out.attr("write")(line + "\n");
        out.attr("flush")();
    } catch (pybind11::error_already_set& error) {
        // A failing write drops the line. What is no Exception, an interrupt inside write(), is kept.
        if (!error.matches(PyExc_Exception)) keep_signal_error(std::move(error));
    }
}

/**
 * @brief Raise each text as a UserWarning; the GIL is taken for it, also inside a call that released it.
 * @throws pybind11::error_already_set if a filter turns a warning into an error.
 */
inline void raise_python_warnings(const std::vector<std::string>& texts) {
    if (texts.empty()) return;
    pybind11::gil_scoped_acquire gil;
    for (const std::string& text : texts) {
        if (PyErr_WarnEx(PyExc_UserWarning, text.c_str(), 1) != 0) {
            throw pybind11::error_already_set();
        }
    }
}

/**
 * @brief Run f with the warnings of the library collected, then raise them as Python warnings.
 * @details If f throws, the warnings it gave before are raised first and its error follows; an error of a
 *  warning filter then gives way to the error of f. The exception that a signal handler left at a progress
 *  line is raised last and wins over both, as it rose behind the call before the lines went to sys.stdout.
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
            raise_python_warnings(collector.take());
            raise_kept_signal_error();
        } else {
            auto result = f();
            trex::utils::logging::flush_info();
            raise_python_warnings(collector.take());
            raise_kept_signal_error();
            return result;
        }
    } catch (...) {
        try {
            trex::utils::logging::flush_info();
            raise_python_warnings(collector.take());
        } catch (...) {
            // The error of f wins
        }
        raise_kept_signal_error();
        throw;
    }
}

} // namespace trex_py

#endif /* TREX_PYTHON_LIBRARY_WARNINGS_HPP */
