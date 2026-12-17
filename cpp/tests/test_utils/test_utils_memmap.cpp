// ========================================================================================
/**
 * @file test_utils_memmap.cpp
 * @brief Unit tests for memory-mapped matrix utilities in memory_mapped_matrix.hpp
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// project utils includes
#include <utils/memmap/memory_mapped_matrix.hpp>
#include <utils/serialization/utils_cereal_eigen.hpp>

// std includes
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <cereal/archives/portable_binary.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::utils::memmap {

// =========================================================================================

/** @brief Test for writing and reading a memory-mapped matrix */
TEST(MemMapTest, WriteAndRead) {
    std::string temp_file = "test_memory_mapped_matrix.bin";
    Eigen::Index rows = 4;
    Eigen::Index cols = 5;

    // Remove if it exists
    if (std::filesystem::exists(temp_file)) {
        std::filesystem::remove(temp_file);
    }

    // 1. Create and Write
    {
        trex::utils::memmap::MemoryMappedMatrix<double> mm_write(
            temp_file, rows, cols, trex::utils::memmap::AccessMode::READ_WRITE
        );

        EXPECT_EQ(mm_write.rows(), rows);
        EXPECT_EQ(mm_write.cols(), cols);
        EXPECT_EQ(mm_write.size(), rows * cols);

        Eigen::Map<Eigen::MatrixXd> mat = mm_write.get_map();
        mat.setConstant(3.14159);
        mat(0, 0) = 42.0;

        // Scope end forces destruction and memory sync
    }

    // 2. Open and Read
    {
        const trex::utils::memmap::MemoryMappedMatrix<double> mm_read(
            temp_file, rows, cols, trex::utils::memmap::AccessMode::READ_ONLY
        );

        const auto mat = mm_read.get_map();
        EXPECT_DOUBLE_EQ(mat(0, 0), 42.0);
        EXPECT_DOUBLE_EQ(mat(1, 1), 3.14159);
        EXPECT_DOUBLE_EQ(mat(rows - 1, cols - 1), 3.14159);
    }

    // Cleanup
    std::filesystem::remove(temp_file);
}


/** @brief A sparse matrix in an archive whose entry lies outside the matrix is refused at the load, before
 *  the entry reaches setFromTriplets(). The column of the last entry stands in the 8 bytes before its value. */
TEST(SparseArchiveTest, AnEntryOutsideTheMatrixIsRefused) {
    Eigen::SparseMatrix<double> sm(3, 3);
    sm.insert(0, 0) = 1.5;
    sm.insert(1, 1) = 2.5;
    sm.insert(2, 2) = 7.25;
    sm.makeCompressed();
    std::stringstream out;
    {
        cereal::PortableBinaryOutputArchive archive(out);
        archive(sm);
    }
    std::string bytes = out.str();
    const double last = 7.25;
    std::string value(sizeof(double), '\0');
    std::memcpy(value.data(), &last, sizeof(double));
    const std::size_t at = bytes.find(value);
    ASSERT_NE(at, std::string::npos);
    const std::int64_t far = 100000;
    std::memcpy(bytes.data() + at - sizeof(std::int64_t), &far, sizeof(std::int64_t));

    std::stringstream in(bytes);
    cereal::PortableBinaryInputArchive archive(in);
    Eigen::SparseMatrix<double> back;
    try {
        archive(back);
        FAIL() << "expected cereal::Exception";
    } catch (const cereal::Exception& e) {
        EXPECT_EQ(std::string(e.what()), "an entry of a sparse matrix of 3 x 3 lies at (2, 100000).");
    }
}


/** @brief Test for Memory mapping serialization compatibility */
TEST(MemMapTest, SerializationCompatibility) {
    std::string temp_file = "test_memory_mapped_serialization.bin";
    Eigen::Index rows = 3;
    Eigen::Index cols = 3;

    if (std::filesystem::exists(temp_file)) {
        std::filesystem::remove(temp_file);
    }

    Eigen::MatrixXd original_matrix = Eigen::MatrixXd::Random(rows, cols);

    // 1. Write random data to mem map
    {
        trex::utils::memmap::MemoryMappedMatrix<double> mm_write(
            temp_file, rows, cols, trex::utils::memmap::AccessMode::READ_WRITE
        );
        auto mat = mm_write.get_map();
        mat = original_matrix;
    }

    // 2. Read mem map and serialize it via Cereal
    std::stringstream string_stream;
    {
        const trex::utils::memmap::MemoryMappedMatrix<double> mm_read(
            temp_file, rows, cols, trex::utils::memmap::AccessMode::READ_ONLY
        );
        const auto mapped_data = mm_read.get_map();

        // Convert to concrete matrix for serialization
        Eigen::MatrixXd mat_to_serialize = mapped_data;

        cereal::PortableBinaryOutputArchive oarchive(string_stream);
        oarchive(mat_to_serialize);
    }

    // 3. Deserialize and verify
    Eigen::MatrixXd deserialized_matrix;
    {
        cereal::PortableBinaryInputArchive iarchive(string_stream);
        iarchive(deserialized_matrix);
    }

    EXPECT_TRUE(original_matrix.isApprox(deserialized_matrix));

    // Cleanup
    if (std::filesystem::exists(temp_file)) {
        std::filesystem::remove(temp_file);
    }
}


/** @brief Test for safe file deletion after closing the memory mapping */
TEST(MemMapTest, SafeDeletion) {
    std::string temp_file = "test_memory_mapped_safe_deletion.bin";
    Eigen::Index rows = 2;
    Eigen::Index cols = 2;

    if (std::filesystem::exists(temp_file)) {
        std::filesystem::remove(temp_file);
    }

    // Create a memory mapped matrix and force it out of scope
    {
        trex::utils::memmap::MemoryMappedMatrix<double> mm(
            temp_file, rows, cols, trex::utils::memmap::AccessMode::READ_WRITE
        );

        // Touch the map
        auto mat = mm.get_map();
        mat.setZero();

        EXPECT_TRUE(std::filesystem::exists(temp_file));
    } // mm goes out of scope here: destructor MUST successfully release the file handles/mapping

    // Test that we can safely remove the file now (ensures no hanging locks remain)
    std::error_code ec;
    bool removed = std::filesystem::remove(temp_file, ec);

    EXPECT_FALSE(ec) << "File removal failed with error: " << ec.message();
    EXPECT_TRUE(removed) << "File was not correctly removed, it may still be locked.";
    EXPECT_FALSE(std::filesystem::exists(temp_file));
}



/** @brief A memory-mapped file opened ReadOnly refuses the writable view and
 *  hands out the reader view. get_map_for() picks the view from the caller's
 *  statement. */
TEST(MemMapTest, ReadOnlyFileHandsOutAReaderMap) {
    using trex::utils::memmap::AccessMode;
    using trex::utils::memmap::MemoryMappedMatrix;
    const std::string temp_file = "test_memory_mapped_reader_map.bin";
    std::filesystem::remove(temp_file);
    const Eigen::Index rows = 6;
    const Eigen::Index cols = 3;

    {
        MemoryMappedMatrix<double> writer(temp_file, rows, cols, AccessMode::READ_WRITE);
        EXPECT_EQ(writer.mode(), AccessMode::READ_WRITE);
        writer.get_map_for(true).setConstant(2.5);
        writer.get_map_for(true)(1, 2) = -7.0;
        EXPECT_DOUBLE_EQ(writer.get_reader_map()(1, 2), -7.0);
    }
    {
        MemoryMappedMatrix<double> reader(temp_file, rows, cols, AccessMode::READ_ONLY);
        EXPECT_EQ(reader.mode(), AccessMode::READ_ONLY);

        EXPECT_THROW(reader.get_map(), std::logic_error);
        EXPECT_THROW(reader.get_map_for(true), std::logic_error);

        const Eigen::Map<Eigen::MatrixXd> view = reader.get_reader_map();
        EXPECT_DOUBLE_EQ(view(0, 0), 2.5);
        EXPECT_DOUBLE_EQ(view(1, 2), -7.0);
        EXPECT_DOUBLE_EQ(reader.get_map_for(false)(rows - 1, cols - 1), 2.5);
    }

    std::filesystem::remove(temp_file);
}

// =========================================================================================
// The helpers: from_matrix(), create(), info(), close() and unlink()
// =========================================================================================

namespace {

/** @brief A folder of its own for the files of one test, removed with the object. The name holds a
 *  random number, so two runs of the tests on one machine do not share a folder. */
class ScratchFolder {
public:
    explicit ScratchFolder(const std::string& name)
        : path_(std::filesystem::temp_directory_path() /
                ("trex_memmap_" + name + "_" + std::to_string(std::random_device{}()))) {
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }
    ~ScratchFolder() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    ScratchFolder(const ScratchFolder&) = delete;
    ScratchFolder& operator=(const ScratchFolder&) = delete;

    /** @brief The path of a file in the folder. */
    std::string file(const std::string& name) const { return (path_ / name).string(); }

private:
    std::filesystem::path path_;
};

/** @brief A 3 x 4 matrix with the entries 1 to 12, column by column. */
Eigen::MatrixXd counting_matrix() {
    Eigen::MatrixXd data(3, 4);
    for (Eigen::Index j = 0; j < 4; ++j) {
        for (Eigen::Index i = 0; i < 3; ++i) { data(i, j) = static_cast<double>(j * 3 + i + 1); }
    }
    return data;
}

} // namespace


/** @brief from_matrix() writes the matrix into the file and returns it opened ReadWrite. */
TEST(MemMapTest, FromMatrixWritesTheDataAndReplacesAFile) {
    using trex::utils::memmap::AccessMode;
    using trex::utils::memmap::MemoryMappedMatrix;
    const ScratchFolder folder("from_matrix");
    const std::string file = folder.file("data.bin");
    const Eigen::MatrixXd data = counting_matrix();

    {
        auto mm = MemoryMappedMatrix<double>::from_matrix(data, file);
        EXPECT_EQ(mm.rows(), 3u);
        EXPECT_EQ(mm.cols(), 4u);
        EXPECT_EQ(mm.mode(), AccessMode::READ_WRITE);
        EXPECT_EQ(mm.filename(), file);
        EXPECT_TRUE(mm.is_open());
        EXPECT_TRUE(mm.get_map() == data);
        mm(0, 0) = -5.0;   // the returned matrix is writable
    }
    EXPECT_EQ(std::filesystem::file_size(file), 12u * sizeof(double));

    // The file holds the data for a later reader, with the entry written through the object
    {
        MemoryMappedMatrix<double> reader(file, 3, 4, AccessMode::READ_ONLY);
        Eigen::MatrixXd expected = data;
        expected(0, 0) = -5.0;
        EXPECT_TRUE(reader.get_reader_map() == expected);
    }

    // An existing file is replaced, also by a matrix of another shape, and a view is read as it is
    const Eigen::MatrixXd wide = Eigen::MatrixXd::Constant(2, 10, 7.5);
    const Eigen::Map<const Eigen::MatrixXd> wide_view(wide.data(), 2, 10);
    {
        auto mm = MemoryMappedMatrix<double>::from_matrix(wide_view, file);
        EXPECT_EQ(mm.rows(), 2u);
        EXPECT_EQ(mm.cols(), 10u);
        EXPECT_TRUE(mm.get_map() == wide);
    }
    EXPECT_EQ(std::filesystem::file_size(file), 20u * sizeof(double));

    // A matrix without entries is refused before a file is touched
    const std::string none = folder.file("none.bin");
    EXPECT_THROW(MemoryMappedMatrix<double>::from_matrix(Eigen::MatrixXd(0, 4), none), std::invalid_argument);
    EXPECT_FALSE(std::filesystem::exists(none));
}


/** @brief create() gives a new file of zeros and does not touch an existing file unless it is told to. */
TEST(MemMapTest, CreateGivesZerosAndRefusesAnExistingFile) {
    using trex::utils::memmap::AccessMode;
    using trex::utils::memmap::MemoryMappedMatrix;
    const ScratchFolder folder("create");
    const std::string file = folder.file("zeros.bin");

    {
        auto mm = MemoryMappedMatrix<double>::create(file, 3, 4);
        EXPECT_EQ(mm.mode(), AccessMode::READ_WRITE);
        EXPECT_TRUE(mm.get_map() == Eigen::MatrixXd::Zero(3, 4));
        mm.get_map().setConstant(9.0);
    }

    // The file exists now: create() refuses it and leaves its content alone
    EXPECT_THROW(MemoryMappedMatrix<double>::create(file, 3, 4), std::runtime_error);
    EXPECT_THROW(MemoryMappedMatrix<double>::create(file, 3, 4, /*overwrite=*/false), std::runtime_error);
    {
        MemoryMappedMatrix<double> reader(file, 3, 4, AccessMode::READ_ONLY);
        EXPECT_TRUE(reader.get_reader_map() == Eigen::MatrixXd::Constant(3, 4, 9.0));
    }

    // With overwrite the file is replaced by zeros, of the new shape
    {
        auto mm = MemoryMappedMatrix<double>::create(file, 5, 2, /*overwrite=*/true);
        EXPECT_EQ(mm.rows(), 5u);
        EXPECT_EQ(mm.cols(), 2u);
        EXPECT_TRUE(mm.get_map() == Eigen::MatrixXd::Zero(5, 2));
    }
    EXPECT_EQ(std::filesystem::file_size(file), 10u * sizeof(double));
}


/** @brief The constructor opens a file that holds data as it is: another shape, a larger one or a zero
 *  dimension is refused and the file keeps its bytes. A new or an empty file is sized. from_matrix()
 *  replaces a file, so a mapping that is still open keeps its own bytes. Windows may refuse that with a
 *  text that names the cause. */
TEST(MemMapTest, AnOpenKeepsAFileThatHoldsDataAsItIs) {
    using trex::utils::memmap::AccessMode;
    using trex::utils::memmap::MemoryMappedMatrix;
    const ScratchFolder folder("open_as_it_is");
    const std::string file = folder.file("data.bin");
    const Eigen::MatrixXd data = counting_matrix();
    { auto mm = MemoryMappedMatrix<double>::from_matrix(data, file); }

    try {
        MemoryMappedMatrix<double> wrong(file, 2, 3);
        FAIL() << "expected std::runtime_error";
    } catch (const std::runtime_error& e) {
        EXPECT_EQ(std::string(e.what()),
                  "MemoryMappedMatrix: the file '" + file + "' has 96 bytes, and the 2 x 3 matrix needs 48. An open "
                  "keeps the file as it is: give its own rows and cols, or replace it with create() and overwrite "
                  "(mem_create() in R, MemoryMappedMatrix.create() in Python).");
    }
    EXPECT_THROW(MemoryMappedMatrix<double>(file, 100, 100), std::runtime_error);
    EXPECT_THROW(MemoryMappedMatrix<double>(file, 0, 3), std::invalid_argument);
    EXPECT_EQ(std::filesystem::file_size(file), 12u * sizeof(double));
    {
        MemoryMappedMatrix<double> reader(file, 3, 4, AccessMode::READ_ONLY);
        EXPECT_TRUE(reader.get_reader_map() == data);
    }

    // An empty file, as a temporary file starts, is sized to the matrix
    const std::string empty = folder.file("empty.bin");
    { std::ofstream touch(empty, std::ios::binary); }
    {
        MemoryMappedMatrix<double> fresh(empty, 3, 4);
        EXPECT_TRUE(fresh.get_map() == Eigen::MatrixXd::Zero(3, 4));
    }
    EXPECT_EQ(std::filesystem::file_size(empty), 12u * sizeof(double));

    // A second from_matrix() on a mapped file replaces the file: the first mapping keeps its bytes
    auto first = MemoryMappedMatrix<double>::from_matrix(data, file);
    try {
        auto second = MemoryMappedMatrix<double>::from_matrix(Eigen::MatrixXd::Constant(2, 3, 1.5), file);
        EXPECT_TRUE(second.get_map() == Eigen::MatrixXd::Constant(2, 3, 1.5));
        EXPECT_EQ(std::filesystem::file_size(file), 6u * sizeof(double));
    } catch (const std::runtime_error& e) {
        // Only Windows may refuse (Server 2022 does), and then the file stays and the text names the cause
#if defined(_WIN32) || defined(_WIN64)
        EXPECT_NE(std::string(e.what()).find("could not replace '" + file + "'"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("close that matrix first (mem_close() in R, "
                                             "MemoryMappedMatrix.close() in Python)."), std::string::npos)
            << e.what();
        EXPECT_EQ(std::filesystem::file_size(file), 12u * sizeof(double));
#else
        FAIL() << "a POSIX file system replaces a mapped file, got: " << e.what();
#endif
    }
    EXPECT_EQ(first(2, 3), 12.0);
}


/** @brief unlink() removes a file that a second matrix maps, and that matrix keeps its own bytes. Windows may
 *  refuse that with a text that names the cause. */
TEST(MemMapTest, UnlinkRemovesAFileThatASecondMatrixMaps) {
    using trex::utils::memmap::MemoryMappedMatrix;
    const ScratchFolder folder("unlink_mapped");
    const std::string file = folder.file("data.bin");
    const Eigen::MatrixXd data = counting_matrix();
    auto first = MemoryMappedMatrix<double>::from_matrix(data, file);
    MemoryMappedMatrix<double> second(file, 3, 4);
    try {
        EXPECT_TRUE(second.unlink());
        EXPECT_FALSE(std::filesystem::exists(file));
    } catch (const std::runtime_error& e) {
        // Only Windows may refuse (Server 2022 does), and then the file stays and the text names the cause
#if defined(_WIN32) || defined(_WIN64)
        EXPECT_NE(std::string(e.what()).find("could not remove '" + file + "'"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("close that matrix first (mem_close() in R, "
                                             "MemoryMappedMatrix.close() in Python)."), std::string::npos)
            << e.what();
        EXPECT_EQ(std::filesystem::file_size(file), 12u * sizeof(double));
#else
        FAIL() << "a POSIX file system removes a mapped file, got: " << e.what();
#endif
    }
    EXPECT_EQ(first(2, 3), 12.0);
}


/** @brief info() holds the facts of the matrix and of its file, for an open and for a closed matrix. */
TEST(MemMapTest, InfoHoldsTheFactsOfTheFile) {
    using trex::utils::memmap::AccessMode;
    using trex::utils::memmap::MemoryMappedMatrix;
    using trex::utils::memmap::MemoryMappedMatrixInfo;
    const ScratchFolder folder("info");
    const std::string file = folder.file("data.bin");

    auto mm = MemoryMappedMatrix<double>::from_matrix(counting_matrix(), file);
    const MemoryMappedMatrixInfo open_info = mm.info();
    EXPECT_EQ(open_info.filename, file);
    EXPECT_EQ(open_info.rows, 3u);
    EXPECT_EQ(open_info.cols, 4u);
    EXPECT_EQ(open_info.bytes, 12u * sizeof(double));
    EXPECT_EQ(open_info.bytes, std::filesystem::file_size(file));
    EXPECT_EQ(open_info.mode, AccessMode::READ_WRITE);
    EXPECT_TRUE(open_info.is_open);

    mm.close();
    const MemoryMappedMatrixInfo closed_info = mm.info();
    EXPECT_FALSE(closed_info.is_open);
    EXPECT_EQ(closed_info.filename, file);
    EXPECT_EQ(closed_info.rows, 3u);
    EXPECT_EQ(closed_info.bytes, 12u * sizeof(double));

    // The element size enters the bytes, and the mode is the one of the object
    const std::string floats = folder.file("floats.bin");
    {
        auto small = MemoryMappedMatrix<float>::create(floats, 2, 3);
        EXPECT_EQ(small.info().bytes, 6u * sizeof(float));
    }
    MemoryMappedMatrix<float> reader(floats, 2, 3, AccessMode::READ_ONLY);
    EXPECT_EQ(reader.info().mode, AccessMode::READ_ONLY);

    // A default struct is empty and closed
    const MemoryMappedMatrixInfo none;
    EXPECT_TRUE(none.filename.empty());
    EXPECT_EQ(none.bytes, 0u);
    EXPECT_FALSE(none.is_open);
}


/** @brief close() keeps the data in the file and leaves a handle that answers its facts and refuses
 *  every access to the data. */
TEST(MemMapTest, CloseKeepsTheDataAndRefusesAccess) {
    using trex::utils::memmap::AccessMode;
    using trex::utils::memmap::MemoryMappedMatrix;
    const ScratchFolder folder("close");
    const std::string file = folder.file("data.bin");
    const Eigen::MatrixXd data = counting_matrix();

    auto mm = MemoryMappedMatrix<double>::create(file, 3, 4);
    mm.get_map() = data;
    ASSERT_TRUE(mm.is_open());
    mm.close();
    EXPECT_FALSE(mm.is_open());
    EXPECT_NO_THROW(mm.close());           // a second call does nothing
    EXPECT_NO_THROW(mm.release_residency());

    // The facts answer
    EXPECT_EQ(mm.rows(), 3u);
    EXPECT_EQ(mm.cols(), 4u);
    EXPECT_EQ(mm.size(), 12u);
    EXPECT_EQ(mm.mode(), AccessMode::READ_WRITE);
    EXPECT_EQ(mm.filename(), file);

    // Every access to the data is refused
    const auto& const_mm = mm;
    EXPECT_THROW(mm.get_map(), std::logic_error);
    EXPECT_THROW(const_mm.get_map(), std::logic_error);
    EXPECT_THROW(mm.get_reader_map(), std::logic_error);
    EXPECT_THROW(mm.get_map_for(true), std::logic_error);
    EXPECT_THROW(mm.get_map_for(false), std::logic_error);
    EXPECT_THROW(mm.data(), std::logic_error);
    EXPECT_THROW(const_mm.data(), std::logic_error);
    EXPECT_THROW(mm(0, 0) = 1.0, std::logic_error);
    EXPECT_THROW(const_mm(0, 0), std::logic_error);

    // The file is released and holds the data
    EXPECT_TRUE(std::filesystem::exists(file));
    MemoryMappedMatrix<double> reader(file, 3, 4, AccessMode::READ_ONLY);
    EXPECT_TRUE(reader.get_reader_map() == data);
}


/** @brief write_block() writes one block, refuses a wrong shape, a block outside the matrix, a file
 *  opened ReadOnly and a closed matrix, and leaves the matrix unchanged on a refusal. */
TEST(MemMapTest, WriteBlockWritesOneBlockAndRefusesTheRest) {
    using trex::utils::memmap::AccessMode;
    using trex::utils::memmap::MemoryMappedMatrix;
    const ScratchFolder folder("write_block");
    const std::string file = folder.file("data.bin");
    const Eigen::MatrixXd data = counting_matrix();

    auto mm = MemoryMappedMatrix<double>::from_matrix(data, file);
    Eigen::MatrixXd block(2, 2);
    block << -1.0, -3.0,
             -2.0, -4.0;
    mm.write_block(1, 2, 2, 2, block);
    Eigen::MatrixXd expected = data;
    expected.block(1, 2, 2, 2) = block;
    EXPECT_TRUE(mm.get_map() == expected);

    EXPECT_THROW(mm.write_block(0, 3, 0, 2, block), std::invalid_argument);   // shape
    EXPECT_THROW(mm.write_block(2, 2, 0, 2, block), std::out_of_range);       // rows
    EXPECT_THROW(mm.write_block(0, 2, 3, 2, block), std::out_of_range);       // columns
    EXPECT_THROW(mm.write_block(static_cast<std::size_t>(-1), 2, 0, 2, block), std::out_of_range);
    EXPECT_TRUE(mm.get_map() == expected);

    mm.close();
    MemoryMappedMatrix<double> reader(file, 3, 4, AccessMode::READ_ONLY);
    EXPECT_THROW(reader.write_block(0, 2, 0, 2, block), std::logic_error);
    EXPECT_TRUE(reader.get_reader_map() == expected);
    EXPECT_THROW(mm.write_block(0, 2, 0, 2, block), std::logic_error);      // closed
}


/** @brief unlink() releases the mapping and removes the file. It says whether a file was removed. */
TEST(MemMapTest, UnlinkRemovesTheFile) {
    using trex::utils::memmap::MemoryMappedMatrix;
    const ScratchFolder folder("unlink");
    const std::string file = folder.file("data.bin");

    auto mm = MemoryMappedMatrix<double>::from_matrix(counting_matrix(), file);
    ASSERT_TRUE(std::filesystem::exists(file));
    EXPECT_TRUE(mm.unlink());              // an open matrix is closed first
    EXPECT_FALSE(std::filesystem::exists(file));
    EXPECT_FALSE(mm.is_open());
    EXPECT_FALSE(mm.info().is_open);
    EXPECT_THROW(mm.get_map(), std::logic_error);

    // The file is gone already: no error, and the answer is false
    EXPECT_FALSE(mm.unlink());

    // After close() the file is still there, and unlink() removes it
    const std::string second = folder.file("second.bin");
    auto other = MemoryMappedMatrix<double>::create(second, 2, 2);
    other.close();
    ASSERT_TRUE(std::filesystem::exists(second));
    EXPECT_TRUE(other.unlink());
    EXPECT_FALSE(std::filesystem::exists(second));

    // The name is free again for create() without overwrite
    EXPECT_NO_THROW(MemoryMappedMatrix<double>::create(second, 2, 2));
}

// =========================================================================================
} /* End of namespace trex::test::utils::memmap */
