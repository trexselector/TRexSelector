// ==============================================================================
// rcpp_option_strings.h - Option strings of R, in any case
// ==============================================================================
#ifndef RCPP_OPTION_STRINGS_H
#define RCPP_OPTION_STRINGS_H
// ==============================================================================
/**
 * @file rcpp_option_strings.h
 *
 * @brief Brings an option string of R into upper case before the glue compares it with an enumerator.
 *
 * @details The R functions take the name of an enumerator in any case. A control list whose field was set by
 *  hand reaches the glue as it was written, so the glue reads every option string through option_upper().
 */
// ==============================================================================

// std includes
#include <cctype>
#include <string>

// ==============================================================================

namespace trex_r {

/** @brief An option string in upper case, because R takes the enumerators in any case. */
inline std::string option_upper(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

} // namespace trex_r

#endif /* RCPP_OPTION_STRINGS_H */
