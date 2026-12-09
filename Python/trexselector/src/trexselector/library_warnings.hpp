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
 *  that occurred n > 1 times in one call is raised once, with " (n times)".
 */
// ==============================================================================

// std includes
#include <string>
#include <type_traits>
#include <vector>

// pybind11 includes
#include <pybind11/pybind11.h>

// TRex includes
#include <utils/logging/logger.hpp>

// ==============================================================================

namespace trex_py {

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
 *  warning filter then gives way to the error of f.
 * @param f Callable without arguments.
 * @return What f returns.
 */
template <class F>
auto with_library_warnings(F&& f) -> decltype(f()) {
    trex::utils::logging::ScopedWarningCollector collector;
    try {
        if constexpr (std::is_void_v<decltype(f())>) {
            f();
            raise_python_warnings(collector.take());
        } else {
            auto result = f();
            raise_python_warnings(collector.take());
            return result;
        }
    } catch (...) {
        try {
            raise_python_warnings(collector.take());
        } catch (...) {
            // The error of f wins
        }
        throw;
    }
}

} // namespace trex_py

#endif /* TREX_PYTHON_LIBRARY_WARNINGS_HPP */
