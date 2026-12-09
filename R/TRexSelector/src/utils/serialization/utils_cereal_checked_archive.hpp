// ===================================================================================
// utils_cereal_checked_archive.hpp
// ===================================================================================
#ifndef UTILS_CEREAL_CHECKED_ARCHIVE_HPP
#define UTILS_CEREAL_CHECKED_ARCHIVE_HPP
// ===================================================================================
/**
 * @file utils_cereal_checked_archive.hpp
 *
 * @brief A cereal input archive for the portable binary format that refuses a length the file cannot hold.
 *
 * @details cereal's PortableBinaryInputArchive resizes a container to the length the file states before it
 *  reads the elements. A damaged length then asks for an allocation of its own size: a vector of 2^28 indices
 *  allocated 2 GiB before the read failed, and one of 2^40 indices ended the process with SIGKILL during the
 *  zero fill. CheckedInputArchive reads the same format, the files of PortableBinaryOutputArchive, and checks
 *  every length against the bytes left in the stream before anything is allocated. Its errors name the
 *  context, the object and the file, and load_checked() gives every other error of a load the same context.
 */
// ===================================================================================

// std includes
#include <cstdint>
#include <istream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

// CEREAL includes
#include <cereal/cereal.hpp>
#include <cereal/archives/portable_binary.hpp>

// ===================================================================================

namespace trex::utils::serialization {

// ===================================================================================

/**
 * @brief Input archive of the portable binary format of cereal with a check of every length.
 *
 * @details The stream must be seekable (a file or a string stream): the constructor measures the bytes from
 *  the current position to the end. A length tag of n elements needs at least n bytes behind it, because
 *  every element of the format takes at least one byte, and binary data of b bytes needs b bytes. The first
 *  byte is the byte-order mark of PortableBinaryOutputArchive, 0 or 1.
 */
class CheckedInputArchive
    : public cereal::InputArchive<CheckedInputArchive, cereal::AllowEmptyClassElision> {
public:
    /**
     * @brief Open the archive on a stream.
     * @param stream Seekable stream positioned at the start of a portable binary archive.
     * @param context Prefix of every error, naming the object and the file, e.g. "TLARS: load() of 'f.bin'".
     * @throws std::runtime_error if the stream cannot be measured or the byte-order mark is not 0 or 1.
     */
    CheckedInputArchive(std::istream& stream, std::string context)
        : cereal::InputArchive<CheckedInputArchive, cereal::AllowEmptyClassElision>(this),
          stream_(stream), context_(std::move(context)) {
        const std::istream::pos_type here = stream_.tellg();
        stream_.seekg(0, std::ios::end);
        const std::istream::pos_type end = stream_.tellg();
        stream_.seekg(here);
        if (here == std::istream::pos_type(-1) || end == std::istream::pos_type(-1) || end < here) {
            throw std::runtime_error(context_ + ": the size of the file cannot be measured.");
        }
        remaining_ = static_cast<std::uint64_t>(end - here);
        std::uint8_t little = 0;
        loadBinary<1>(&little, 1);
        if (little > 1) {
            fail("the first byte is not the byte-order mark of a portable binary file");
        }
        convert_ = (cereal::portable_binary_detail::is_little_endian() != little);
    }

    /**
     * @brief Read size bytes into data, as elements of DataSize bytes in the byte order of this machine.
     * @throws std::runtime_error if the file holds fewer bytes.
     */
    template <std::streamsize DataSize>
    void loadBinary(void* const data, std::streamsize size) {
        require_bytes(static_cast<std::uint64_t>(size), "binary data");
        const std::streamsize read = stream_.rdbuf()->sgetn(reinterpret_cast<char*>(data), size);
        if (read != size) {
            fail("the file ends after " + std::to_string(read) + " of " + std::to_string(size) +
                 " bytes of binary data");
        }
        remaining_ -= static_cast<std::uint64_t>(size);
        if (convert_ && DataSize > 1) {
            auto* ptr = reinterpret_cast<std::uint8_t*>(data);
            for (std::streamsize i = 0; i < size; i += DataSize) {
                cereal::portable_binary_detail::swap_bytes<DataSize>(ptr + i);
            }
        }
    }

    /**
     * @brief Refuse a block of bytes the file cannot hold, before it is allocated.
     * @param bytes Size of the block.
     * @param what Name of the block in the error.
     */
    void require_bytes(std::uint64_t bytes, const std::string& what) const {
        if (bytes > remaining_) {
            fail(what + " of " + std::to_string(bytes) + " bytes exceeds the " + std::to_string(remaining_) +
                 " bytes left in the file");
        }
    }

    /**
     * @brief Refuse a count of elements the file cannot hold, each at least min_bytes long.
     * @param count Number of elements the file states.
     * @param min_bytes Smallest size of one element in the file (at least 1).
     * @param what Name of the elements in the error.
     */
    void require_elements(std::uint64_t count, std::uint64_t min_bytes, const std::string& what) const {
        const std::uint64_t each = min_bytes == 0 ? 1 : min_bytes;
        if (count > remaining_ / each) {
            fail("a length of " + std::to_string(count) + " " + what + " exceeds the " +
                 std::to_string(remaining_) + " bytes left in the file");
        }
    }

    /**
     * @brief Refuse a dense matrix the file cannot hold, before it is allocated, without an overflow.
     * @param rows, cols Size the file states.
     * @param scalar_bytes Size of one value.
     */
    void require_matrix(std::uint64_t rows, std::uint64_t cols, std::uint64_t scalar_bytes) const {
        if (rows == 0 || cols == 0) return;
        const std::uint64_t values = remaining_ / (scalar_bytes == 0 ? 1 : scalar_bytes);
        if (rows > values || cols > values / rows) {
            fail("a matrix of " + std::to_string(rows) + " x " + std::to_string(cols) + " values exceeds the " +
                 std::to_string(remaining_) + " bytes left in the file");
        }
    }

    /** @brief Prefix of every error: the object and the file. */
    const std::string& context() const noexcept { return context_; }

    /** @brief Bytes left in the stream. */
    std::uint64_t remaining() const noexcept { return remaining_; }

private:
    [[noreturn]] void fail(const std::string& detail) const {
        throw std::runtime_error(context_ + ": the file is damaged or is no file of this kind: " + detail + ".");
    }

    std::istream& stream_;
    std::string context_;
    std::uint64_t remaining_{0};
    bool convert_{false};
};

// ===================================================================================
// The loads of the archive: arithmetic values, names, lengths and binary data
// ===================================================================================

/** @brief Load an arithmetic value. */
template <class T>
inline std::enable_if_t<std::is_arithmetic_v<T>>
CEREAL_LOAD_FUNCTION_NAME(CheckedInputArchive& ar, T& t) {
    static_assert(!std::is_floating_point_v<T> || std::numeric_limits<T>::is_iec559,
                  "Portable binary only supports IEEE 754 floating point");
    ar.template loadBinary<sizeof(T)>(std::addressof(t), sizeof(t));
}

/** @brief Load the value of a name-value pair; the format stores no names. */
template <class T>
inline void CEREAL_SERIALIZE_FUNCTION_NAME(CheckedInputArchive& ar, cereal::NameValuePair<T>& t) {
    ar(t.value);
}

/** @brief Load a length and refuse it if the file cannot hold that many elements. */
template <class T>
inline void CEREAL_SERIALIZE_FUNCTION_NAME(CheckedInputArchive& ar, cereal::SizeTag<T>& t) {
    ar(t.size);
    ar.require_elements(static_cast<std::uint64_t>(t.size), 1, "elements");
}

/** @brief Load a block of binary data. */
template <class T>
inline void CEREAL_LOAD_FUNCTION_NAME(CheckedInputArchive& ar, cereal::BinaryData<T>& bd) {
    using TT = std::remove_pointer_t<T>;
    static_assert(!std::is_floating_point_v<TT> || std::numeric_limits<TT>::is_iec559,
                  "Portable binary only supports IEEE 754 floating point");
    ar.template loadBinary<sizeof(TT)>(bd.data, static_cast<std::streamsize>(bd.size));
}

// ===================================================================================

/**
 * @brief Run a load through a CheckedInputArchive and give every error the context of the archive.
 *
 * @details The errors of the archive carry the context already. An error of cereal itself (an unknown
 *  polymorphic type, a failed read) and a failed allocation are turned into a std::runtime_error with the
 *  context. Every other error passes unchanged, so the checks of the loaded object keep their own text.
 * @param stream Seekable stream at the start of the archive.
 * @param context Prefix of every error, naming the object and the file.
 * @param read Callable that takes the archive and loads the object.
 */
template <class F>
void load_checked(std::istream& stream, const std::string& context, F&& read) {
    try {
        CheckedInputArchive archive(stream, context);
        std::forward<F>(read)(archive);
    } catch (const cereal::Exception& e) {
        throw std::runtime_error(context + ": the file is damaged or is no file of this kind: " + e.what());
    } catch (const std::bad_alloc&) {
        throw std::runtime_error(context + ": the file is damaged or is no file of this kind: a stored size "
                                 "does not fit into memory.");
    } catch (const std::length_error& e) {
        throw std::runtime_error(context + ": the file is damaged or is no file of this kind: " + e.what());
    }
}

// ===================================================================================
} /* End of namespace trex::utils::serialization */

// ===================================================================================

CEREAL_REGISTER_ARCHIVE(trex::utils::serialization::CheckedInputArchive)
// The pairing of the input archive alone: the output archive stays paired with PortableBinaryInputArchive.
namespace cereal::traits::detail {
template <>
struct get_output_from_input<trex::utils::serialization::CheckedInputArchive> {
    using type = cereal::PortableBinaryOutputArchive;
};
} /* End of namespace cereal::traits::detail */

#endif /* UTILS_CEREAL_CHECKED_ARCHIVE_HPP */
