// =================================================================================
// number_text.hpp
// =================================================================================
#ifndef TREX_UTILS_NUMBER_TEXT_HPP
#define TREX_UTILS_NUMBER_TEXT_HPP
// =================================================================================
/**
 * @file number_text.hpp
 *
 * @brief The text of a number inside an error or a warning of the library.
 *
 * @details A message that refuses a value shows it behind "Got: ". std::to_string
 *  prints a double with six decimals, so a value of 1.0000001 reads "1.000000"
 *  and a value of 1e-9 reads "0.000000". number() gives the shortest decimal text
 *  that reads back as the same double. It formats in the classic locale, so the
 *  text does not depend on the locale of the program.
 */
// =================================================================================

#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

// =================================================================================

namespace trex::utils::text {

// =================================================================================

/**
 * @brief The shortest decimal text that reads back as the same double.
 *
 * @param value The number.
 *
 * @return 15 significant digits where they suffice, 16 or 17 otherwise: "0.1" for
 *  0.1, "1.0000001" for 1.0000001 and "0.3333333333333333" for a third. The
 *  three values that are not finite read "NaN", "Inf" and "-Inf".
 */
inline std::string number(double value) {
    if (std::isnan(value)) { return "NaN"; }
    if (std::isinf(value)) { return value > 0.0 ? "Inf" : "-Inf"; }
    std::string text;
    for (int digits = 15; digits <= 17; ++digits) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(digits) << value;
        text = out.str();
        std::istringstream in(text);
        in.imbue(std::locale::classic());
        double back = 0.0;
        in >> back;
        // A text beyond the largest double fails to read, and one standard library then gives the
        // largest double back. So a failed read counts below 1 alone, where it is an underflow
        // to a subnormal number that another standard library reports.
        if (back == value && (!in.fail() || std::abs(value) < 1.0)) { break; }
    }
    return text;
}

// =================================================================================

} /* End of namespace trex::utils::text */

// =================================================================================
#endif /* End of TREX_UTILS_NUMBER_TEXT_HPP */
