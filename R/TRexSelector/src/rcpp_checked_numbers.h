// ==============================================================================
// rcpp_checked_numbers.h - Numbers of R, checked before they become a C++ integer
// ==============================================================================
#ifndef RCPP_CHECKED_NUMBERS_H
#define RCPP_CHECKED_NUMBERS_H
// ==============================================================================
/**
 * @file rcpp_checked_numbers.h
 *
 * @brief Converts a number of R into an unsigned or 64-bit C++ integer after a range check.
 *
 * @details A number of R is a double. The conversion of a negative value, of NA or of a value beyond the
 *  range of the target into an integer type is undefined in C++, and arm64 and x86-64 give different values
 *  for it. The glue refuses such a value with a text that names the argument, before the conversion. A
 *  number with a fraction is refused as well, because a cut would run another value than the one given.
 */
// ==============================================================================

// std includes
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

// Rcpp includes
#include <Rcpp.h>

// ==============================================================================

namespace trex_r {

/** @brief The largest whole number that a double holds exactly, 2^53. */
inline constexpr double kLargestWholeDouble = 9007199254740992.0;

/** @brief Whether a number is finite and has no fraction. */
inline bool is_whole(double value) { return std::isfinite(value) && value == std::floor(value); }

/** @brief A number as an error text shows it: NA for a missing value, else its digits. */
inline std::string number_text(double value) {
    if (std::isnan(value)) return "NA";
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision(15);
    out << value;
    return out.str();
}

/**
 * @brief A count of R as std::size_t.
 * @param value The number of R.
 * @param name  The argument, as the error text names it.
 * @throws Rcpp::exception for NA, a negative value, a value above 2^53 and a value with a fraction.
 */
inline std::size_t checked_count(double value, const std::string& name) {
    if (!(value >= 0.0 && value <= kLargestWholeDouble && is_whole(value))) {
        Rcpp::stop(name + " must be a count of 0 or more. Got: " + number_text(value));
    }
    return static_cast<std::size_t>(value);
}

/**
 * @brief A seed of R as an unsigned 32-bit integer.
 * @throws Rcpp::exception for NA, a value outside 0 to 4294967295 and a value with a fraction.
 */
inline std::uint32_t checked_seed(double value, const std::string& name) {
    if (!(value >= 0.0 && value <= 4294967295.0 && is_whole(value))) {
        Rcpp::stop(name + " must be a whole number from 0 to 4294967295. Got: " + number_text(value));
    }
    return static_cast<std::uint32_t>(value);
}

/**
 * @brief A whole number of R as long long, for a field where a negative value has a meaning of its own.
 * @throws Rcpp::exception for NA, a value outside -2^53 to 2^53 and a value with a fraction.
 */
inline long long checked_whole(double value, const std::string& name) {
    if (!(value >= -kLargestWholeDouble && value <= kLargestWholeDouble && is_whole(value))) {
        Rcpp::stop(name + " must be a whole number. Got: " + number_text(value));
    }
    return static_cast<long long>(value);
}

/**
 * @brief An index vector of R as std::vector<std::size_t>.
 * @param values The numbers of R.
 * @param name   The argument, as the error text names it.
 * @throws Rcpp::exception for NA, a negative value, a value above 2^53 and a value with a fraction, with the
 *         position in the vector.
 */
inline std::vector<std::size_t> checked_indices(const Rcpp::NumericVector& values, const std::string& name) {
    std::vector<std::size_t> indices;
    indices.reserve(static_cast<std::size_t>(values.size()));
    for (R_xlen_t i = 0; i < values.size(); ++i) {
        const double value = values[i];
        if (!(value >= 0.0 && value <= kLargestWholeDouble && is_whole(value))) {
            Rcpp::stop(name + " must hold indices of 0 or more. Got: " + number_text(value) + " at position "
                       + std::to_string(i + 1));
        }
        indices.push_back(static_cast<std::size_t>(value));
    }
    return indices;
}

} // namespace trex_r

#endif /* RCPP_CHECKED_NUMBERS_H */
