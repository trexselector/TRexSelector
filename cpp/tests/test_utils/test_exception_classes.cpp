// ===================================================================================
// test_exception_classes.cpp
// ===================================================================================
/**
 * @file test_exception_classes.cpp
 *
 * @brief One exception class per kind of failure: std::invalid_argument for an argument,
 *        std::out_of_range for an index or a step, std::logic_error for an object in the
 *        wrong state, std::runtime_error for a failure of the data of a fit and for a file.
 *        Each test takes sites of several classes of the library for one kind.
 */
// ===================================================================================

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include <ml_methods/model_selection/post_selection_criteria.hpp>
#include <ml_methods/model_selection/ridge_cv_svd.hpp>
#include <ml_methods/pca/pca.hpp>
#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <utils/datageneration/utils_datagen.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>

namespace trex::test::utils::exception_classes {

namespace tc   = trex::trex_selector_methods::ad::trex_core;
namespace tg   = trex::trex_selector_methods::ad::trex_gvs;
namespace tt   = trex::trex_selector_methods::ad::trex_tikhonov;
namespace tb   = trex::trex_selector_methods::ad::trex_biobank_screening;
namespace tsp  = trex::trex_selector_methods::ad::trex_spca;
namespace ms   = trex::ml_methods::model_selection;
namespace mm   = trex::utils::memmap;
namespace lars = trex::tsolvers::ad::linear_model::lars_based;
using trex::tsolvers::ad::TSolverOptions;
using trex::utils::datageneration::datagen::SyntheticData;

namespace {

/** @brief n = 60, p = 12 with three active variables, and a dummy block of the width of X. */
struct Data {
    Eigen::MatrixXd X;
    Eigen::MatrixXd D;
    Eigen::VectorXd y;
    Eigen::Map<Eigen::MatrixXd> X_map;
    Eigen::Map<Eigen::MatrixXd> D_map;
    Eigen::Map<Eigen::VectorXd> y_map;
    Data() : Data(60, 12) {}
    Data(Eigen::Index n, Eigen::Index p)
        : X(make_X(n, p)), D(make_X(n, p, 7)), y(X.col(0) * 3.0 - X.col(1) * 2.0 + X.col(2) + D.col(0) * 0.1),
          X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols()), y_map(y.data(), y.size()) {}

    static Eigen::MatrixXd make_X(Eigen::Index n, Eigen::Index p, unsigned seed = 3)
    {
        SyntheticData data(static_cast<std::size_t>(n), static_cast<std::size_t>(p), {0}, {1.0}, 1.0, seed);
        return data.get_X();
    }
};

/** @brief True when @p call throws exactly @p Expected, and not a class that derives from it. */
template <class Expected, class Call>
::testing::AssertionResult throws_exactly(Call&& call)
{
    try {
        call();
    } catch (const std::exception& e) {
        if (typeid(e) == typeid(Expected)) { return ::testing::AssertionSuccess(); }
        return ::testing::AssertionFailure() << "another class, with the text: " << e.what();
    }
    return ::testing::AssertionFailure() << "no exception";
}

template <class Control>
Control quiet()
{
    Control control;
    control.K = 4;
    control.seed = 7;
    control.verbose = false;
    return control;
}

/** @brief A solver that reads X and D and writes nothing into them. */
TSolverOptions reader()
{
    TSolverOptions options;
    options.normalize = false;
    options.intercept = false;
    return options;
}

std::string temp_file(const char* name)
{
    return (std::filesystem::temp_directory_path() / name).string();
}

/** @brief Opens the constructor with a preset drop set, which the solvers by row augmentation use. */
struct PresetLARS : lars::TSolverLARS {
    PresetLARS(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::MatrixXd>& D, Eigen::Map<Eigen::VectorXd>& y,
               std::vector<std::size_t> dropped)
        : lars::TSolverLARS(X, D, y, reader(), lars::SolverTypeLarsBased::TLARS, std::move(dropped)) {}
};

} // namespace


/** @brief An argument that the call refuses on inspection is a std::invalid_argument: a field of a
 *  control, and a matrix that does not fit the solver it is handed to. */
TEST(ExceptionClasses, AnArgumentIsAnInvalidArgument) {
    Data d;
    auto control = quiet<tc::TRexControl>();
    control.K = 1;
    EXPECT_TRUE(throws_exactly<std::invalid_argument>([&] { tc::TRexSelector selector(d.X_map, d.y_map, control); }));

    lars::TSolverLARS solver(d.X_map, d.D_map, d.y_map, reader());
    solver.execute_step(2, true);
    Data other(40, 12);                                   // another number of rows
    EXPECT_TRUE(throws_exactly<std::invalid_argument>([&] { solver.reconnect(other.X_map, other.D_map); }));

    const std::string file = temp_file("trex_exception_classes_solver.bin");
    solver.save(file);
    EXPECT_TRUE(throws_exactly<std::invalid_argument>(
        [&] { (void)lars::TSolverLARS::load(file, other.X_map, other.D_map); }));
    std::filesystem::remove(file);
}


/** @brief An index or a step outside its range is a std::out_of_range. */
TEST(ExceptionClasses, AnIndexIsAnOutOfRange) {
    Data d;
    lars::TSolverLARS solver(d.X_map, d.D_map, d.y_map, reader());
    solver.execute_step(2, true);
    EXPECT_TRUE(throws_exactly<std::out_of_range>([&] { (void)solver.get_beta(1000000); }));

    const std::size_t beyond = static_cast<std::size_t>(d.X.cols() + d.D.cols());
    EXPECT_TRUE(throws_exactly<std::out_of_range>([&] { PresetLARS preset(d.X_map, d.D_map, d.y_map, {beyond}); }));

    EXPECT_TRUE(throws_exactly<std::out_of_range>(
        [&] { (void)ms::ols_refit(d.X, d.y, {static_cast<std::size_t>(d.X.cols())}); }));

    const std::string file = temp_file("trex_exception_classes_matrix.bin");
    {
        auto matrix = mm::MemoryMappedMatrix<double>::create(file, 3, 2, /*overwrite=*/true);
        EXPECT_TRUE(throws_exactly<std::out_of_range>([&] { (void)matrix(3, 0); }));
    }
    std::filesystem::remove(file);
}


/** @brief An object in a state that the call does not allow is a std::logic_error: before fit(), after its
 *  run, closed, opened ReadOnly, of the other form, or on a matrix that another holds. */
TEST(ExceptionClasses, AWrongStateIsALogicError) {
    Data d;

    // before fit()
    trex::ml_methods::pca::PCA pca;
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)pca.get_loadings(); }));
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)pca.transform(d.X); }));
    ms::RidgeCV ridge;
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)ridge.get_index_min(); }));

    // after the run, for the selector of the family and for the two composite selectors
    {
        Data run;
        tc::TRexSelector selector(run.X_map, run.y_map, quiet<tc::TRexControl>());
        selector.select();
        EXPECT_TRUE(throws_exactly<std::logic_error>([&] { selector.select(); }));
    }
    {
        Data run;
        auto control = quiet<tsp::TRexSPCAControl>();
        control.lambda2 = 1.0;
        tsp::TRexSPCASelector selector(run.X_map, control);
        selector.select();
        EXPECT_TRUE(throws_exactly<std::logic_error>([&] { selector.select(); }));
    }

    // a selector that gave X back before its run
    {
        Data run;
        tc::TRexSelector selector(run.X_map, run.y_map, quiet<tc::TRexControl>());
        selector.restore();
        EXPECT_TRUE(throws_exactly<std::logic_error>([&] { selector.select(); }));
    }

    // X held by another live selector
    {
        Data run;
        tc::TRexSelector first(run.X_map, run.y_map, quiet<tc::TRexControl>());
        EXPECT_TRUE(throws_exactly<std::logic_error>(
            [&] { tc::TRexSelector second(run.X_map, run.y_map, quiet<tc::TRexControl>()); }));
    }

    // the entry of the other form, and the pilot without its rule
    {
        Data run;
        tb::TRexBiobankScreeningSelector selector(run.X_map, run.y_map, quiet<tb::TRexBiobankScreeningControl>());
        EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)selector.screen_phenotypes(); }));
    }
    {
        Data run;
        auto control = quiet<tt::TRexTikhonovControl>();
        control.penalty_structure = tt::TikhonovPenaltyStructure::GROUP_CENTERING;
        control.prior_groups = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5};
        control.lambda2 = 1.0;                              // a fixed value, so no pilot is requested
        tt::TRexTikhonovSelector selector(run.X_map, run.y_map, control);
        EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)selector.run_pilot_only(); }));
    }

    // a memory-mapped matrix opened ReadOnly, and one that is closed
    const std::string file = temp_file("trex_exception_classes_state.bin");
    {
        auto matrix = mm::MemoryMappedMatrix<double>::create(file, 3, 2, /*overwrite=*/true);
        matrix.close();
        EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)matrix.get_map(); }));
    }
    {
        mm::MemoryMappedMatrix<double> read_only(file, 3, 2, mm::AccessMode::READ_ONLY);
        EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)read_only.get_map(); }));
    }
    std::filesystem::remove(file);
}


/** @brief A failure that the data of a fit decide is a std::runtime_error: a grid without an anchor, and
 *  a cross-validation rule that the sizes of the design leave without information. */
TEST(ExceptionClasses, AFailureOfTheDataIsARuntimeError) {
    Data d;
    ms::RidgeCV ridge;
    const Eigen::VectorXd constant = Eigen::VectorXd::Constant(d.X.rows(), 2.0);
    EXPECT_TRUE(throws_exactly<std::runtime_error>([&] { ridge.fit(d.X, constant); }));

    // n = 20, p = 40 in groups of two: the unpenalized block interpolates every training fold
    Data wide(20, 40);
    std::vector<Eigen::Index> pairs(40);
    for (Eigen::Index j = 0; j < 40; ++j) { pairs[static_cast<std::size_t>(j)] = j / 2; }
    {
        auto control = quiet<tg::TRexGVSControl>();
        control.gvs_type = tg::GVSType::IEN;
        control.prior_groups = pairs;
        control.lambda2_method = tg::GVSLambda2Method::CV_1SE_TIK_SVD;
        tg::TRexGVSSelector selector(wide.X_map, wide.y_map, control);
        EXPECT_TRUE(throws_exactly<std::runtime_error>([&] { selector.select(); }));
    }
    {
        Data wide_again(20, 40);
        auto control = quiet<tt::TRexTikhonovControl>();
        control.penalty_structure = tt::TikhonovPenaltyStructure::GROUP_CENTERING;
        control.prior_groups = pairs;
        control.lambda2_method = tt::TikhonovLambda2Method::CV_1SE_TIK_SVD;
        tt::TRexTikhonovSelector selector(wide_again.X_map, wide_again.y_map, control);
        EXPECT_TRUE(throws_exactly<std::runtime_error>([&] { selector.select(); }));
    }
}


/** @brief A file that is missing or of another size is a std::runtime_error. */
TEST(ExceptionClasses, AFileIsARuntimeError) {
    Data d;
    const std::string missing = temp_file("trex_exception_classes_no_such_file.bin");
    std::filesystem::remove(missing);
    EXPECT_TRUE(throws_exactly<std::runtime_error>(
        [&] { (void)lars::TSolverLARS::load(missing, d.X_map, d.D_map); }));
    EXPECT_TRUE(throws_exactly<std::runtime_error>(
        [&] { mm::MemoryMappedMatrix<double> matrix(missing, 3, 2, mm::AccessMode::READ_ONLY); }));

    const std::string file = temp_file("trex_exception_classes_file.bin");
    { auto matrix = mm::MemoryMappedMatrix<double>::create(file, 3, 2, /*overwrite=*/true); }
    EXPECT_TRUE(throws_exactly<std::runtime_error>(
        [&] { mm::MemoryMappedMatrix<double> matrix(file, 4, 2, mm::AccessMode::READ_ONLY); }));
    EXPECT_TRUE(throws_exactly<std::runtime_error>(
        [&] { (void)mm::MemoryMappedMatrix<double>::create(file, 3, 2, /*overwrite=*/false); }));
    std::filesystem::remove(file);
}

} // namespace trex::test::utils::exception_classes
