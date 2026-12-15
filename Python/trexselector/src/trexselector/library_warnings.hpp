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

/**
 * @brief Keep the exception of a signal handler for the end of the call.
 * @details The first one stays, with one exception: a KeyboardInterrupt that comes behind a kept exception of
 *  another class takes its place, and the earlier one becomes its context, so the traceback shows both. Called
 *  with the GIL.
 */
inline void keep_signal_error(pybind11::error_already_set&& error) {
    pybind11::error_already_set*& kept = kept_signal_error();
    if (kept == nullptr) {
        kept = new pybind11::error_already_set(std::move(error));
        return;
    }
    if (!error.matches(PyExc_KeyboardInterrupt) || kept->matches(PyExc_KeyboardInterrupt)) return;
    const std::unique_ptr<pybind11::error_already_set> earlier(kept);
    kept = nullptr;
    if (earlier->trace()) PyException_SetTraceback(earlier->value().ptr(), earlier->trace().ptr());
    // PyException_SetContext() takes over one reference of the context
    PyException_SetContext(error.value().ptr(), earlier->value().inc_ref().ptr());
    kept = new pybind11::error_already_set(std::move(error));
}

/** @brief The code object of a function, a bound method, a partial or an object with __call__, or None. */
inline pybind11::object code_of_callable(pybind11::object callable) {
    for (int depth = 0; depth < 4 && callable && !callable.is_none(); ++depth) {
        if (pybind11::hasattr(callable, "__code__")) return callable.attr("__code__");
        if (pybind11::hasattr(callable, "__func__")) {
            callable = callable.attr("__func__");
            continue;
        }
        const pybind11::object call = pybind11::getattr(pybind11::type::of(callable), "__call__", pybind11::none());
        if (pybind11::hasattr(call, "__code__")) return call.attr("__code__");
        if (!pybind11::hasattr(callable, "func")) break;
        callable = callable.attr("func");
    }
    return pybind11::none();
}

/**
 * @brief Whether an exception that left write() was raised by a signal handler: its traceback holds a frame
 *        of a handler that the signal module has installed.
 * @details It tells the TimeoutError of a timeout by SIGALRM from a failing write, which has the same class.
 *  A handler without Python code, a built-in function for example, leaves no frame and is not recognized.
 *  Called with the GIL.
 */
inline bool raised_by_signal_handler(const pybind11::error_already_set& error) {
    try {
        if (!error.trace()) return false;
        const pybind11::module_ signal = pybind11::module_::import("signal");
        pybind11::list codes;
        for (const pybind11::handle number : signal.attr("valid_signals")()) {
            try {
                const pybind11::object handler = signal.attr("getsignal")(number);
                if (handler.is_none() || !PyCallable_Check(handler.ptr())) continue;
                const pybind11::object code = code_of_callable(handler);
                if (!code.is_none()) codes.append(code);
            } catch (pybind11::error_already_set&) {
                // A signal whose handler cannot be read is left out
            }
        }
        if (codes.empty()) return false;
        for (pybind11::object entry = error.trace(); !entry.is_none(); entry = entry.attr("tb_next")) {
            const pybind11::object code = entry.attr("tb_frame").attr("f_code");
            for (const pybind11::handle known : codes) {
                if (known.is(code)) return true;
            }
        }
    } catch (pybind11::error_already_set&) {
        // A traceback or a handler that cannot be read counts as a failing write
    }
    return false;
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
 *  and what its handler raises is kept for the end of the call. A handler that runs inside write() raises
 *  there: what is no Exception, an interrupt for example, is kept, and so is an Exception whose traceback
 *  holds a frame of an installed signal handler, the TimeoutError of a timeout by SIGALRM for example. Any
 *  other write that fails, a closed sys.stdout for example, drops the line, because progress output must not
 *  end a run.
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
        // A failing write drops the line. What a signal handler raised inside write() is kept.
        if (!error.matches(PyExc_Exception) || raised_by_signal_handler(error)) {
            keep_signal_error(std::move(error));
        }
    }
}

/**
 * @brief The stack level of the first frame outside the package, as warn_deprecated() of _deprecation.py finds
 *        it: a warning then names the line of the user, also when a wrapper of the package sits between. The
 *        caller holds the GIL. Level 1 is the frame that called into the extension.
 */
inline int user_stacklevel() {
    int level = 1;
    try {
        pybind11::object frame = pybind11::module_::import("sys").attr("_getframe")(0);
        while (!frame.is_none()) {
            const std::string module = pybind11::str(frame.attr("f_globals").attr("get")("__name__", ""));
            if (module != "trexselector" && module.rfind("trexselector.", 0) != 0) { break; }
            frame = frame.attr("f_back");
            ++level;
        }
    } catch (const pybind11::error_already_set&) {
        return 1;
    }
    return level;
}

/**
 * @brief Raise each text as a UserWarning; the GIL is taken for it, also inside a call that released it.
 * @throws pybind11::error_already_set if a filter turns a warning into an error.
 */
inline void raise_python_warnings(const std::vector<std::string>& texts) {
    if (texts.empty()) return;
    pybind11::gil_scoped_acquire gil;
    const int level = user_stacklevel();
    for (const std::string& text : texts) {
        if (PyErr_WarnEx(PyExc_UserWarning, text.c_str(), level) != 0) {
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
