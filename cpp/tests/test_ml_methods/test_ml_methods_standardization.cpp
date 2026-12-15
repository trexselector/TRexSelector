// ========================================================================================
/**
 * @file test_ml_methods_standardization.cpp
 * @brief Unit tests for standardization techniques in ml_methods.
 */
// ========================================================================================

#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <cereal/archives/portable_binary.hpp>

#include <ml_methods/scaler_methods/z_score_scaler.hpp>
#include <ml_methods/scaler_methods/lp_norm_scaler.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::ml_methods::scaler_methods {

using namespace trex::ml_methods::scaler_methods;

// ========================================================================================
// ZScoreScaler Tests
// ========================================================================================

/** @brief Test for basic functionality of ZScoreScaler */
TEST(StandardizationTest, ZScoreScalerBasic) {
    Eigen::MatrixXd data(3, 2);
    // Col 0: 1, 2, 3 -> mean=2.0, var=1.0, std=1.0 (with Bessel: sum(sq_diffs) = 2, df = 2)
    // Col 1: 4, 6, 8 -> mean=6.0, var=4.0, std=2.0 (with Bessel: sum(sq_diffs) = 4+4=8, df = 2, var=4)
    data << 1.0, 4.0,
            2.0, 6.0,
            3.0, 8.0;

    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    ZScoreScaler scaler(true, true);
    scaler.fit(map_data);

    EXPECT_TRUE(scaler.is_fitted());

    // Check parameters
    const auto& centers = scaler.get_centers();
    const auto& scales = scaler.get_scales();
    EXPECT_DOUBLE_EQ(centers(0), 2.0);
    EXPECT_DOUBLE_EQ(centers(1), 6.0);
    EXPECT_DOUBLE_EQ(scales(0), 1.0);
    EXPECT_DOUBLE_EQ(scales(1), 2.0);

    // Transform
    scaler.transform_inplace(map_data);

    // Col 0 should be -1, 0, 1
    EXPECT_DOUBLE_EQ(data(0, 0), -1.0);
    EXPECT_DOUBLE_EQ(data(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(data(2, 0), 1.0);

    // Col 1 should be -1, 0, 1
    EXPECT_DOUBLE_EQ(data(0, 1), -1.0);
    EXPECT_DOUBLE_EQ(data(1, 1), 0.0);
    EXPECT_DOUBLE_EQ(data(2, 1), 1.0);

    // Inverse transform
    scaler.inverse_transform_inplace(map_data);
    EXPECT_DOUBLE_EQ(data(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(data(2, 1), 8.0);
}


/**** @brief Test for ZScoreScaler with no centering and only scaling */
TEST(StandardizationTest, ZScoreScalerNoCentering) {
    Eigen::MatrixXd data(3, 1);
    data << 1.0, 3.0, 5.0; // std = 2.0 (bessel: sq_diff(2)=4, sq_diff(-2)=4 -> sum 8. 8/2 = 4 var, std = 2)
    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    ZScoreScaler scaler(false, true); // no mean, yes std
    scaler.fit(map_data);

    const auto& centers = scaler.get_centers();
    const auto& scales = scaler.get_scales();

    // If no centering, the mean recorded by the scaler is 0.0 internally if with_mean_ = false
    // But wait, the standard deviation WITHOUT mean subtraction is computed as:
    // variance = sum(X_i^2) / (n-1) = (1 + 9 + 25) / 2 = 35 / 2 = 17.5
    // std_val = sqrt(17.5) = 4.1833001326703778
    EXPECT_DOUBLE_EQ(centers(0), 0.0);
    EXPECT_NEAR(scales(0), 4.1833001326703778, 1e-12);

    scaler.transform_inplace(map_data);

    EXPECT_NEAR(data(0, 0), 1.0 / 4.1833001326703778, 1e-12);
    EXPECT_NEAR(data(1, 0), 3.0 / 4.1833001326703778, 1e-12);
    EXPECT_NEAR(data(2, 0), 5.0 / 4.1833001326703778, 1e-12);
}

/** @brief Test for ZScoreScaler with a constant column (should handle zero std) */
TEST(StandardizationTest, ZScoreScalerConstantColumn) {
    Eigen::MatrixXd data(3, 1);
    data << 42.0, 42.0, 42.0;
    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    ZScoreScaler scaler(true, true);
    scaler.fit(map_data);

    // Constant column has 0.0 std, so scale should be set to 1.0 internally.
    // It should also be marked as a dropped index.
    const auto& scales = scaler.get_scales();
    EXPECT_DOUBLE_EQ(scales(0), 1.0);
    EXPECT_EQ(scaler.get_dropped_indices().size(), 1);
    EXPECT_EQ(scaler.get_dropped_indices()[0], 0);

    scaler.transform_inplace(map_data);
    // sklearn semantics: the degenerate column is still centered (constant
    // becomes exactly 0), only the division is suppressed (scale = 1).
    EXPECT_DOUBLE_EQ(data(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(data(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(data(2, 0), 0.0);

    // The inverse restores the original constant.
    scaler.inverse_transform_inplace(map_data);
    EXPECT_DOUBLE_EQ(data(0, 0), 42.0);
    EXPECT_DOUBLE_EQ(data(2, 0), 42.0);
}


// ========================================================================================
// LpNormScaler Tests
// ========================================================================================

/** @brief Test for LpNormScaler with L2 norm */
TEST(StandardizationTest, LpNormScalerL2) {
    Eigen::MatrixXd data(3, 1);
    data << 1.0, 2.0, 3.0; // mean = 2, centered = -1, 0, 1 -> L2 norm = sqrt(1+1) = sqrt(2) = 1.414213562

    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    LpNormScaler scaler(LpNormScaler::NormType::L2, true, true);
    scaler.fit(map_data);

    const auto& centers = scaler.get_centers();
    const auto& scales = scaler.get_scales();

    EXPECT_DOUBLE_EQ(centers(0), 2.0);
    EXPECT_DOUBLE_EQ(scales(0), std::sqrt(2.0));

    scaler.transform_inplace(map_data);

    EXPECT_DOUBLE_EQ(data(0, 0), -1.0 / std::sqrt(2.0));
    EXPECT_DOUBLE_EQ(data(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(data(2, 0), 1.0 / std::sqrt(2.0));

    // Inverse
    scaler.inverse_transform_inplace(map_data);
    EXPECT_DOUBLE_EQ(data(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(data(2, 0), 3.0);
}


/** @brief Test for LpNormScaler with L1 norm */
TEST(StandardizationTest, LpNormScalerL1) {
    Eigen::MatrixXd data(3, 1);
    data << 1.0, 2.0, 3.0; // mean = 2, centered = -1, 0, 1 -> L1 norm = |-1| + 0 + |1| = 2.0

    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    LpNormScaler scaler(LpNormScaler::NormType::L1, true, true);
    scaler.fit(map_data);

    const auto& scales = scaler.get_scales();
    EXPECT_DOUBLE_EQ(scales(0), 2.0);

    scaler.transform_inplace(map_data);

    EXPECT_DOUBLE_EQ(data(0, 0), -0.5);
    EXPECT_DOUBLE_EQ(data(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(data(2, 0), 0.5);
}


/** @brief Test for LpNormScaler with no centering and only scaling */
TEST(StandardizationTest, LpNormScalerNoCenteringL2) {
    Eigen::MatrixXd data(3, 1);
    data << 3.0, 4.0, 0.0; // Norm is sqrt(9 + 16 + 0) = 5

    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    LpNormScaler scaler(LpNormScaler::NormType::L2, false, true); // No mean
    scaler.fit(map_data);

    EXPECT_DOUBLE_EQ(scaler.get_centers()(0), 0.0);
    EXPECT_DOUBLE_EQ(scaler.get_scales()(0), 5.0);

    scaler.transform_inplace(map_data);

    EXPECT_DOUBLE_EQ(data(0, 0), 0.6);
    EXPECT_DOUBLE_EQ(data(1, 0), 0.8);
    EXPECT_DOUBLE_EQ(data(2, 0), 0.0);
}


/** @brief Test for LpNormScaler with a constant column (should handle zero norm) */
TEST(StandardizationTest, LpNormScalerConstantColumn) {
    Eigen::MatrixXd data(3, 1);
    data << 5.0, 5.0, 5.0; // mean = 5. Centered: 0, 0, 0 -> Norm = 0. Scale should be 1.0.

    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    LpNormScaler scaler(LpNormScaler::NormType::L2, true, true);
    scaler.fit(map_data);

    // Constant column means centered values are 0, norm expands to 0.
    // The scaler should catch this, set scale to 1.0, and add to dropped indices.
    EXPECT_DOUBLE_EQ(scaler.get_scales()(0), 1.0);
    EXPECT_EQ(scaler.get_dropped_indices().size(), 1);
    EXPECT_EQ(scaler.get_dropped_indices()[0], 0);

    scaler.transform_inplace(map_data);

    // sklearn semantics: still centered (constant becomes 0), never divided.
    EXPECT_DOUBLE_EQ(data(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(data(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(data(2, 0), 0.0);

    scaler.inverse_transform_inplace(map_data);
    EXPECT_DOUBLE_EQ(data(0, 0), 5.0);
    EXPECT_DOUBLE_EQ(data(2, 0), 5.0);
}


// ========================================================================================
// Error handling
// ========================================================================================

/** @brief Transform/inverse before fit and column-count mismatches must throw. */
TEST(StandardizationTest, NotFittedAndDimensionMismatchThrow) {
    Eigen::MatrixXd data(3, 2);
    data << 1.0, 4.0,
            2.0, 6.0,
            3.0, 8.0;
    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    ZScoreScaler z_scaler;
    EXPECT_THROW(z_scaler.transform_inplace(map_data), std::logic_error);
    EXPECT_THROW(z_scaler.inverse_transform_inplace(map_data), std::logic_error);

    LpNormScaler lp_scaler;
    EXPECT_THROW(lp_scaler.transform_inplace(map_data), std::logic_error);
    EXPECT_THROW(lp_scaler.inverse_transform_inplace(map_data), std::logic_error);

    // Fitted on 2 columns, applied to 3 columns -> invalid_argument
    z_scaler.fit(map_data);
    Eigen::MatrixXd wide(3, 3);
    wide.setOnes();
    Eigen::Map<Eigen::MatrixXd> map_wide(wide.data(), wide.rows(), wide.cols());
    EXPECT_THROW(z_scaler.transform_inplace(map_wide), std::invalid_argument);
    EXPECT_THROW(z_scaler.inverse_transform_inplace(map_wide), std::invalid_argument);
}


/** @brief The three getters of the fitted state throw std::logic_error before fit() and name the scaler
 *         and the getter. They answer after fit(). */
TEST(StandardizationTest, GettersOfTheFittedStateThrowBeforeFit) {
    const auto text_of = [](const auto& call) -> std::string {
        try {
            call();
        } catch (const std::invalid_argument&) {
            return "std::invalid_argument";
        } catch (const std::logic_error& e) {
            return e.what();
        }
        return "no exception";
    };
    ZScoreScaler z_scaler;
    EXPECT_EQ(text_of([&] { (void)z_scaler.get_centers(); }), "ZScoreScaler: get_centers() called before fit().");
    EXPECT_EQ(text_of([&] { (void)z_scaler.get_scales(); }), "ZScoreScaler: get_scales() called before fit().");
    EXPECT_EQ(text_of([&] { (void)z_scaler.get_dropped_indices(); }),
              "ZScoreScaler: get_dropped_indices() called before fit().");
    LpNormScaler lp_scaler;
    EXPECT_EQ(text_of([&] { (void)lp_scaler.get_centers(); }), "LpNormScaler: get_centers() called before fit().");
    EXPECT_EQ(text_of([&] { (void)lp_scaler.get_scales(); }), "LpNormScaler: get_scales() called before fit().");
    EXPECT_EQ(text_of([&] { (void)lp_scaler.get_dropped_indices(); }),
              "LpNormScaler: get_dropped_indices() called before fit().");

    Eigen::MatrixXd data(3, 2);
    data << 1.0, 5.0,
            2.0, 5.0,
            3.0, 5.0;
    z_scaler.fit(data);
    EXPECT_EQ(z_scaler.get_centers().size(), 2);
    EXPECT_EQ(z_scaler.get_scales().size(), 2);
    ASSERT_EQ(z_scaler.get_dropped_indices().size(), 1u);   // the constant column
    EXPECT_EQ(z_scaler.get_dropped_indices()[0], 1u);
}


/**
 * @brief A single sample makes the Bessel-corrected standard deviation undefined
 *        (division by n - 1 = 0): fit must throw instead of emitting NaN scales.
 */
TEST(StandardizationTest, ZScoreScalerSingleSampleThrows) {
    Eigen::MatrixXd data(1, 3);
    data << 1.0, 2.0, 3.0;
    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    ZScoreScaler with_std(true, true);
    EXPECT_THROW(with_std.fit(map_data), std::invalid_argument);

    // Mean-only scaling has no n - 1 division and stays valid for a single sample.
    ZScoreScaler mean_only(true, false);
    EXPECT_NO_THROW(mean_only.fit(map_data));
}


/**
 * @brief Multi-column round trip with a constant (dropped) column in the middle:
 *        live columns standardise to mean 0 / unit SD and invert exactly; the
 *        dropped column is centered to exactly 0 (sklearn semantics) and
 *        restored by the inverse.
 */
TEST(StandardizationTest, MixedColumnsRoundTrip) {
    const Eigen::Index n = 5;
    Eigen::MatrixXd data(n, 3);
    data.col(0) = Eigen::VectorXd::LinSpaced(n, -2.0, 6.0);
    data.col(1) = Eigen::VectorXd::Constant(n, 7.0);   // constant -> dropped
    data.col(2) = Eigen::VectorXd::LinSpaced(n, 10.0, 2.0);
    Eigen::MatrixXd original = data;

    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    ZScoreScaler scaler(true, true);
    scaler.fit(map_data);
    ASSERT_EQ(scaler.get_dropped_indices().size(), 1);
    EXPECT_EQ(scaler.get_dropped_indices()[0], 1);

    scaler.transform_inplace(map_data);

    // Live columns: mean 0, Bessel-corrected SD 1
    for (Eigen::Index j : {Eigen::Index{0}, Eigen::Index{2}}) {
        EXPECT_NEAR(data.col(j).mean(), 0.0, 1e-12);
        const double sd = std::sqrt(data.col(j).squaredNorm()
                                    / static_cast<double>(n - 1));
        EXPECT_NEAR(sd, 1.0, 1e-12);
    }
    // Dropped column: centered to exactly 0, never divided
    EXPECT_TRUE(data.col(1).isZero(0.0));

    scaler.inverse_transform_inplace(map_data);
    EXPECT_TRUE(data.isApprox(original, 1e-12));
}


/**
 * @brief fit_transform_inplace mirrors R's scale(): one call fits and applies,
 *        and equals a separate fit() + transform_inplace().
 */
TEST(StandardizationTest, FitTransformInplaceMatchesRScale) {
    Eigen::MatrixXd data(4, 2);
    data << 1.0,  10.0,
            2.0,  20.0,
            3.0,  30.0,
            6.0,  60.0;
    Eigen::MatrixXd expected = data;

    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());
    Eigen::Map<Eigen::MatrixXd> map_expected(expected.data(),
                                             expected.rows(), expected.cols());

    ZScoreScaler one_call(true, true);
    one_call.fit_transform_inplace(map_data);

    ZScoreScaler two_calls(true, true);
    two_calls.fit(map_expected);
    two_calls.transform_inplace(map_expected);

    EXPECT_TRUE(one_call.is_fitted());
    EXPECT_TRUE(data.isApprox(expected, 0.0));

    // R reference: scale(c(1, 2, 3, 6)) -> mean 3, sd sqrt(14/3)
    EXPECT_DOUBLE_EQ(one_call.get_centers()(0), 3.0);
    EXPECT_NEAR(one_call.get_scales()(0), std::sqrt(14.0 / 3.0), 1e-15);
    EXPECT_NEAR(data(0, 0), (1.0 - 3.0) / std::sqrt(14.0 / 3.0), 1e-15);
}


// ========================================================================================
// Serialization Tests
// ========================================================================================

/** @brief Test for ZScoreScaler serialization and deserialization */
TEST(StandardizationTest, ZScoreScalerSerialization) {
    Eigen::MatrixXd data(3, 2);
    data << 1.0, 4.0,
            2.0, 6.0,
            3.0, 8.0;

    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    ZScoreScaler original_scaler(true, true);
    original_scaler.fit(map_data);

    std::stringstream ss;
    {
        cereal::PortableBinaryOutputArchive oarchive(ss);
        oarchive(original_scaler);
    }

    ZScoreScaler restored_scaler(false, false);
    {
        cereal::PortableBinaryInputArchive iarchive(ss);
        iarchive(restored_scaler);
    }

    EXPECT_TRUE(restored_scaler.is_fitted());
    EXPECT_EQ(original_scaler.get_centers(), restored_scaler.get_centers());
    EXPECT_EQ(original_scaler.get_scales(), restored_scaler.get_scales());
    EXPECT_EQ(original_scaler.get_dropped_indices(), restored_scaler.get_dropped_indices());
}


/** @brief Test for LpNormScaler serialization and deserialization */
TEST(StandardizationTest, LpNormScalerSerialization) {
    Eigen::MatrixXd data(3, 1);
    data << 1.0, 2.0, 3.0;
    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    LpNormScaler original_scaler(LpNormScaler::NormType::L2, true, true);
    original_scaler.fit(map_data);

    std::stringstream ss;
    {
        cereal::PortableBinaryOutputArchive oarchive(ss);
        oarchive(original_scaler);
    }

    LpNormScaler restored_scaler(LpNormScaler::NormType::L1, false, false);
    {
        cereal::PortableBinaryInputArchive iarchive(ss);
        iarchive(restored_scaler);
    }

    EXPECT_TRUE(restored_scaler.is_fitted());
    EXPECT_EQ(original_scaler.get_centers(), restored_scaler.get_centers());
    EXPECT_EQ(original_scaler.get_scales(), restored_scaler.get_scales());
    EXPECT_EQ(original_scaler.get_dropped_indices(), restored_scaler.get_dropped_indices());
}

/**
 * @brief The public save()/load() file API: round trip restores the fitted state,
 *        the type-name guard rejects archives written by a different scaler type,
 *        and loading a missing file throws.
 */
TEST(StandardizationTest, SaveLoadFileRoundTripAndTypeMismatch) {
    Eigen::MatrixXd data(4, 2);
    data << 1.0,  4.0,
            2.0,  6.0,
            3.0,  8.0,
            6.0, 12.0;
    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());

    ZScoreScaler original(true, true);
    original.fit(map_data);

    const std::string path = ::testing::TempDir() + "trex_zscore_scaler_test.bin";
    original.save(path);

    // Round trip through the file restores the fitted state exactly.
    ZScoreScaler restored(false, false);
    restored.load(path);
    EXPECT_TRUE(restored.is_fitted());
    EXPECT_EQ(original.get_centers(), restored.get_centers());
    EXPECT_EQ(original.get_scales(), restored.get_scales());
    EXPECT_EQ(original.get_dropped_indices(), restored.get_dropped_indices());
    EXPECT_EQ(restored.get_center(), original.get_center());
    EXPECT_EQ(restored.get_scale(), original.get_scale());

    // The restored scaler must transform identically to the original.
    Eigen::MatrixXd a = data, b = data;
    Eigen::Map<Eigen::MatrixXd> map_a(a.data(), a.rows(), a.cols());
    Eigen::Map<Eigen::MatrixXd> map_b(b.data(), b.rows(), b.cols());
    original.transform_inplace(map_a);
    restored.transform_inplace(map_b);
    EXPECT_TRUE(a.isApprox(b, 0.0));

    // Type-name guard: a ZScoreScaler archive must be rejected by LpNormScaler.
    LpNormScaler wrong_type;
    EXPECT_THROW(wrong_type.load(path), std::runtime_error);

    // Missing file throws.
    ZScoreScaler no_file;
    EXPECT_THROW(no_file.load(path + ".does_not_exist"), std::runtime_error);

    // A cut file is refused with the scaler and the file named.
    {
        std::ifstream is(path, std::ios::binary);
        const std::string bytes{std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>()};
        const std::string cut_path = path + ".cut";
        std::ofstream(cut_path, std::ios::binary | std::ios::trunc)
            .write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2));
        ZScoreScaler cut;
        try {
            cut.load(cut_path);
            ADD_FAILURE() << "a cut file loaded";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("ZScoreScaler: load() of '" + cut_path + "'"), std::string::npos)
                << e.what();
        }
        std::remove(cut_path.c_str());
    }

    std::remove(path.c_str());
}


/**
 * @brief A file with centers and scales of other lengths, or a dropped column beyond them, is refused as
 *        damaged, and the refused load leaves a fitted scaler as it was. The files follow the field order of
 *        the archive: the type name, centers, scales, the two flags, the dropped columns, fitted.
 */
TEST(StandardizationTest, ADamagedFileIsRefusedAndChangesNothing) {
    Eigen::MatrixXd data(4, 2);
    data << 1.0, 4.0, 2.0, 6.0, 3.0, 8.0, 6.0, 12.0;
    Eigen::Map<Eigen::MatrixXd> map_data(data.data(), data.rows(), data.cols());
    ZScoreScaler kept(true, true);
    kept.fit(map_data);
    const Eigen::VectorXd centers_before = kept.get_centers();

    auto write = [](const std::string& path, const Eigen::VectorXd& centers, const Eigen::VectorXd& scales,
                    const std::vector<std::size_t>& dropped) {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        cereal::PortableBinaryOutputArchive archive(ofs);
        const std::string type_name = "ZScoreScaler";
        const bool center = true, scale = true, fitted = true;
        archive(type_name, centers, scales, center, scale, dropped, fitted);
    };
    const std::string path = ::testing::TempDir() + "trex_zscore_scaler_damaged.bin";
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"lengths", "it holds 2 centers and 5 scales."},
        {"dropped", "it holds the dropped column 7 of 2 columns."}};
    for (const auto& [name, text] : cases) {
        SCOPED_TRACE(name);
        if (name == "lengths") {
            write(path, Eigen::VectorXd::Ones(2), Eigen::VectorXd::Ones(5), {});
        } else {
            write(path, Eigen::VectorXd::Ones(2), Eigen::VectorXd::Ones(2), {7});
        }
        try {
            kept.load(path);
            ADD_FAILURE() << "a damaged file loaded";
        } catch (const std::runtime_error& e) {
            EXPECT_EQ(std::string(e.what()), "ZScoreScaler: load() of '" + path + "': the file is damaged or is "
                                             "no file of this kind: " + text);
        }
        EXPECT_TRUE(kept.is_fitted());
        EXPECT_EQ(kept.get_centers(), centers_before);
    }
    std::remove(path.c_str());
}


/**
 * @brief transform(), fit_transform() and inverse_transform() return copies that equal the
 *        in-place forms bitwise, and leave their input unchanged (both scalers).
 */
TEST(StandardizationTest, CopiesMatchTheInplaceFormsAndKeepTheInput) {
    Eigen::MatrixXd data(5, 3);
    data << 1.0, 10.0, -2.0,
            2.0, 25.0,  0.5,
            4.0, 15.0,  3.0,
            7.0, 30.0, -1.0,
            3.0, 20.0,  2.5;
    const Eigen::MatrixXd original = data;

    auto check = [&](auto& scaler, auto& fitted_copy) {
        // fit_transform(): a copy, X unchanged, equal to fit + transform_inplace
        const Eigen::MatrixXd copied = scaler.fit_transform(data);
        EXPECT_TRUE(data.isApprox(original, 0.0));
        Eigen::MatrixXd inplace = original;
        Eigen::Map<Eigen::MatrixXd> inplace_map(inplace.data(), inplace.rows(), inplace.cols());
        fitted_copy.fit(original);
        fitted_copy.transform_inplace(inplace_map);
        EXPECT_TRUE(copied.isApprox(inplace, 0.0));

        // transform(): the same values from the fitted scaler
        EXPECT_TRUE(scaler.transform(data).isApprox(inplace, 0.0));
        EXPECT_TRUE(data.isApprox(original, 0.0));

        // inverse_transform(): back to the data, the input unchanged
        const Eigen::MatrixXd back = scaler.inverse_transform(copied);
        EXPECT_TRUE(back.isApprox(original, 1e-12));
        EXPECT_TRUE(copied.isApprox(inplace, 0.0));
    };
    ZScoreScaler z, z_ref;
    check(z, z_ref);
    LpNormScaler l, l_ref;
    check(l, l_ref);

    // transform() before fit() throws as transform_inplace() does
    ZScoreScaler unfitted;
    EXPECT_THROW(unfitted.transform(data), std::logic_error);
}

// ========================================================================================
} /* End of namespace trex::test::ml_methods::scaler_methods */
