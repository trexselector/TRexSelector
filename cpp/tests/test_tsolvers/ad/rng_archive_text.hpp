// ========================================================================================
// rng_archive_text.hpp
// ========================================================================================
/**
 * @file rng_archive_text.hpp
 *
 * @brief Test helpers for the text of the tie-break engine (std::mt19937) in a solver archive: find it, replace
 *        it, and bring an archive of libc++ into the form of the standard library of the test.
 *
 * @details TSolverBase stores the engine as the text that the standard library writes, a std::string behind an
 *  8-byte length field (little endian in a portable binary archive). libc++ writes the 624 words of the state in the
 *  order of the standard, libstdc++ the words of its array and its position as a 625th number. The libc++ text of
 *  a state is the libstdc++ text of the same state with the position 624 appended. A load refuses the text of the
 *  other library, so the committed archives of libc++ pass through local_rng_form() before a load elsewhere.
 */
// ========================================================================================
#ifndef TREX_TESTS_TSOLVERS_AD_RNG_ARCHIVE_TEXT_HPP
#define TREX_TESTS_TSOLVERS_AD_RNG_ARCHIVE_TEXT_HPP

// std includes
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>

namespace trex::test::tsolvers::ad::rng_text {

/** @brief Position and length of the engine text in the bytes of an archive; offset npos when there is none. */
struct TextSpan {
    std::size_t offset{std::string::npos};
    std::size_t length{0};
};

/**
 * @brief The first text of digits and blanks that starts with a digit and that the 8-byte length field in front of
 *        it covers, with the length of 624 to 626 words: the text of the engine (an archive of one solver holds
 *        one). Every start is tried, because a byte of the length field can itself be a digit or a blank.
 * @param bytes The bytes of an archive.
 * @return Its position and length, offset npos when the archive holds none.
 */
inline TextSpan find_rng_text(const std::string& bytes) {
    const auto in_text = [](char c) { return c == ' ' || (c >= '0' && c <= '9'); };
    // 624 words of one digit and their blanks at least, 626 words of ten digits and a blank at most
    constexpr std::uint64_t kMinLength = std::uint64_t{2} * 624 - 1;
    constexpr std::uint64_t kMaxLength = std::uint64_t{11} * 626;
    for (std::size_t i = 8; i < bytes.size(); ++i) {
        if (bytes[i] < '0' || bytes[i] > '9') { continue; }
        std::uint64_t len = 0;
        for (std::size_t b = 8; b > 0; --b) { len = (len << 8) | static_cast<unsigned char>(bytes[i - 9 + b]); }
        if (len < kMinLength || len > kMaxLength || len > bytes.size() - i) { continue; }
        const auto first = bytes.begin() + static_cast<std::ptrdiff_t>(i);
        if (std::all_of(first, first + static_cast<std::ptrdiff_t>(len), in_text)) {
            return {i, static_cast<std::size_t>(len)};
        }
    }
    return {};
}

/**
 * @brief The bytes of an archive with the engine text at @p at replaced by @p text and the length field set to its
 *        length.
 * @param bytes The bytes of an archive.
 * @param at The span of find_rng_text(); offset npos leaves the bytes as they are.
 * @param text The new text.
 * @return The new bytes.
 */
inline std::string replace_rng_text(const std::string& bytes, const TextSpan& at, const std::string& text) {
    if (at.offset == std::string::npos) { return bytes; }
    std::string len_field(8, '\0');
    auto len = static_cast<std::uint64_t>(text.size());
    for (std::size_t b = 0; b < 8; ++b) {
        len_field[b] = static_cast<char>(len & 0xFFU);
        len >>= 8;
    }
    return bytes.substr(0, at.offset - 8) + len_field + text + bytes.substr(at.offset + at.length);
}

/** @brief Number of blank-separated words of a text. */
inline std::size_t word_count(const std::string& text) {
    std::istringstream in(text);
    std::size_t n = 0;
    for (std::string w; in >> w;) { ++n; }
    return n;
}

/** @brief Number of words that this standard library writes for std::mt19937 (624 or 625). */
inline std::size_t local_word_count() {
    std::ostringstream out;
    out << std::mt19937{};
    return word_count(out.str());
}

/**
 * @brief The engine text in the form of this standard library: a text of 624 words (libc++) gets the position 624
 *        under libstdc++, which is the same state; any other text stays as it is.
 * @param text An engine text.
 * @return The text in the local form, or @p text.
 */
inline std::string local_rng_form(const std::string& text) {
    if (word_count(text) == 624 && local_word_count() == 625) { return text + " 624"; }
    return text;
}

/** @brief The bytes of an archive with its engine text in the form of this standard library (local_rng_form()). */
inline std::string with_local_rng_text(const std::string& bytes) {
    const TextSpan at = find_rng_text(bytes);
    if (at.offset == std::string::npos) { return bytes; }
    return replace_rng_text(bytes, at, local_rng_form(bytes.substr(at.offset, at.length)));
}

} // namespace trex::test::tsolvers::ad::rng_text

#endif // TREX_TESTS_TSOLVERS_AD_RNG_ARCHIVE_TEXT_HPP
