// ========================================================================================
// test_tsolvers_buffer_guard.cpp
// ========================================================================================
/**
 * @file test_tsolvers_buffer_guard.cpp
 *
 * @brief Tests for the shared-buffer claim of the T-solvers:
 *        the single-owner invariant for buffers preprocessed in place.
 *
 * @details A T-solver constructed with normalize = true or intercept = true
 *          is a WRITER: it transforms the caller's X and D in place and holds
 *          a claim on both buffers until restore() or destruction. A second
 *          writer on a claimed buffer throws, because a second in-place
 *          transformation is not idempotent (rounding moves the data, and
 *          downstream near-ties resolve differently — the T-Stagewise
 *          checkpoint finding). READERS (normalize = false, intercept =
 *          false) and solvers resumed from a checkpoint never claim. The
 *          registry is shared with the T-Rex selectors. The last test pins
 *          the recommended pipeline pattern: pre-scale once in front, then
 *          reference / checkpoint / resumed solvers on the same buffers as
 *          readers, bit-identical paths. The solvers by row augmentation
 *          standardize copies of their own and log no already-preprocessed
 *          warning.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>

// std includes
#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_stagewise.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet_aug.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_omp.hpp>
#include <tsolvers/ad/solver_utils/buffer_registry.hpp>

// selector include (shared registry)
#include <trex_selector_methods/ad/trex_core/trex.hpp>

// ml_methods includes
#include <ml_methods/scaler_methods/lp_norm_scaler.hpp>
#include <ml_methods/scaler_methods/z_score_scaler.hpp>
#include <ml_methods/pca/pca.hpp>

// utils includes
#include <utils/datageneration/utils_datagen.hpp>
#include <utils/logging/logger.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::tsolvers::ad::buffer_guard {

using namespace trex::tsolvers::ad::linear_model::lars_based;
using namespace trex::tsolvers::ad::linear_model::omp_based;
using trex::tsolvers::ad::TSolverOptions;
using trex::ml_methods::scaler_methods::LpNormScaler;
using trex::trex_selector_methods::ad::trex_core::TRexSelector;
using trex::trex_selector_methods::ad::trex_core::TRexControl;
using trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType;
namespace bufreg = trex::tsolvers::ad::solver_utils::buffer_registry;
namespace datagen = trex::utils::datageneration::datagen;
namespace fs = std::filesystem;

// ========================================================================================

class TSolverBufferGuardTest : public ::testing::Test {
protected:
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;

    void SetUp() override {
        datagen::SyntheticData data(
            100, 50, 50,
            {3, 10, 20},
            {3.0, -2.0, 2.5},
            1.0, 42, -1, -1,
            datagen::predictor_policy::Normal(),
            datagen::dummygen::DummyDistribution::normal(),
            datagen::noisegen::noise_policy::Normal()
        );
        X = data.get_X();
        D = data.get_D();
        y = data.get_y();
    }

    Eigen::Map<Eigen::MatrixXd> mapX() { return {X.data(), X.rows(), X.cols()}; }
    Eigen::Map<Eigen::MatrixXd> mapD() { return {D.data(), D.rows(), D.cols()}; }
    Eigen::Map<Eigen::VectorXd> mapY() { return {y.data(), y.size()}; }

    static TSolverOptions writer() {
        return TSolverOptions{.normalize = true, .intercept = true, .verbose = false};
    }
    static TSolverOptions reader() {
        return TSolverOptions{.normalize = false, .intercept = false, .verbose = false};
    }
};

// ========================================================================================
// Registry primitives
// ========================================================================================

/** @brief The registry itself: claim, double claim throws, release, RAII. */
TEST(BufferRegistry, ClaimReleaseAndRaii) {
    int dummy = 0;
    const void* ptr = &dummy;

    EXPECT_FALSE(bufreg::is_claimed(ptr));
    bufreg::claim_or_throw(ptr, "first");
    EXPECT_TRUE(bufreg::is_claimed(ptr));
    EXPECT_THROW(bufreg::claim_or_throw(ptr, "second"), std::logic_error);
    bufreg::release(ptr);
    EXPECT_FALSE(bufreg::is_claimed(ptr));

    // Null pointers are never claimed and never throw
    EXPECT_NO_THROW(bufreg::claim_or_throw(nullptr, "null"));
    EXPECT_FALSE(bufreg::is_claimed(nullptr));

    {
        bufreg::BufferClaim claim(ptr, "raii");
        EXPECT_TRUE(claim.active());
        EXPECT_TRUE(bufreg::is_claimed(ptr));

        // The claim travels with a move
        bufreg::BufferClaim moved(std::move(claim));
        EXPECT_FALSE(claim.active());
        EXPECT_TRUE(moved.active());
        EXPECT_TRUE(bufreg::is_claimed(ptr));

        moved.release();
        EXPECT_FALSE(moved.active());
        EXPECT_FALSE(bufreg::is_claimed(ptr));
        moved.release();   // idempotent
    }
    EXPECT_FALSE(bufreg::is_claimed(ptr));

    {
        bufreg::BufferClaim scoped(ptr, "scoped");
        EXPECT_TRUE(bufreg::is_claimed(ptr));
    }
    EXPECT_FALSE(bufreg::is_claimed(ptr));   // released by the destructor
}

// ========================================================================================
// Writer claims
// ========================================================================================

/** @brief A writer holds X and D while alive; a second writer throws. */
TEST_F(TSolverBufferGuardTest, SecondWriterOnLiveBufferThrows) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();

    TSolverStagewise first(Xm, Dm, ym, writer());
    EXPECT_TRUE(bufreg::is_claimed(X.data()));
    EXPECT_TRUE(bufreg::is_claimed(D.data()));

    // Same family or another family: the buffer is the buffer.
    EXPECT_THROW(TSolverStagewise second(Xm, Dm, ym, writer()), std::logic_error);
    EXPECT_THROW(TSolverLARS third(Xm, Dm, ym, writer()), std::logic_error);
    EXPECT_THROW(TSolverOMP fourth(Xm, Dm, ym, writer()), std::logic_error);

    // The message tells the user what to do
    try {
        TSolverLARS again(Xm, Dm, ym, writer());
        FAIL() << "expected a throw";
    } catch (const std::logic_error& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("already held"), std::string::npos);
        EXPECT_NE(msg.find("normalize = false"), std::string::npos);
        EXPECT_NE(msg.find("restore()"), std::string::npos);
    }

    // The failed constructions did not disturb the first writer's claim
    EXPECT_TRUE(bufreg::is_claimed(X.data()));
    EXPECT_TRUE(bufreg::is_claimed(D.data()));
}


/** @brief Intercept-only and normalize-only solvers are writers too. */
TEST_F(TSolverBufferGuardTest, InterceptOnlyAndNormalizeOnlyClaim) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    {
        TSolverLARS s(Xm, Dm, ym,
                       TSolverOptions{.normalize = false, .intercept = true, .verbose = false});
        EXPECT_TRUE(bufreg::is_claimed(X.data()));
        EXPECT_TRUE(bufreg::is_claimed(D.data()));
        s.restore(Xm, Dm, ym);
    }
    EXPECT_FALSE(bufreg::is_claimed(X.data()));
    {
        TSolverLARS s(Xm, Dm, ym,
                       TSolverOptions{.normalize = true, .intercept = false, .verbose = false});
        EXPECT_TRUE(bufreg::is_claimed(X.data()));
        EXPECT_TRUE(bufreg::is_claimed(D.data()));
    }
    EXPECT_FALSE(bufreg::is_claimed(X.data()));
    EXPECT_FALSE(bufreg::is_claimed(D.data()));
}


/** @brief restore() hands the buffers back: a new writer may claim them. */
TEST_F(TSolverBufferGuardTest, RestoreReleasesTheClaim) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    const Eigen::MatrixXd X0 = X, D0 = D;

    TSolverStagewise first(Xm, Dm, ym, writer());
    first.execute_step(5, true);
    first.restore(Xm, Dm, ym);
    EXPECT_FALSE(bufreg::is_claimed(X.data()));
    EXPECT_FALSE(bufreg::is_claimed(D.data()));
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_TRUE(D.isApprox(D0, 1e-12));

    // `first` is still alive but has released: a second writer is fine now
    EXPECT_NO_THROW({
        TSolverStagewise second(Xm, Dm, ym, writer());
        EXPECT_TRUE(bufreg::is_claimed(X.data()));
        second.restore(Xm, Dm, ym);
    });
    EXPECT_FALSE(bufreg::is_claimed(X.data()));
}


/** @brief restore() is idempotent and a no-op for readers and resumed
 *         solvers: only the object whose preprocessing is in effect writes
 *         back (holds_preprocessed()). A second restore() must not move X. */
TEST_F(TSolverBufferGuardTest, RestoreIsIdempotentAndOnlyTheWriterWritesBack) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    const Eigen::MatrixXd X0 = X, D0 = D;
    const std::string checkpoint = ::testing::TempDir() + "temp_guard_idempotent.bin";

    // A reader never holds and its restore() leaves the data untouched
    {
        TSolverStagewise r(Xm, Dm, ym, reader());
        EXPECT_FALSE(r.holds_preprocessed());
        r.restore(Xm, Dm, ym);
        EXPECT_EQ((X - X0).cwiseAbs().maxCoeff(), 0.0);
    }

    TSolverStagewise w(Xm, Dm, ym, writer());
    EXPECT_TRUE(w.holds_preprocessed());
    w.execute_step(3, true);
    w.save(checkpoint);

    // A solver resumed from the checkpoint is a reader: no claim, no write-back
    {
        TSolverStagewise resumed = TSolverStagewise::load(checkpoint, Xm, Dm);
        EXPECT_FALSE(resumed.holds_preprocessed());
        const Eigen::MatrixXd X_pre = X;
        resumed.restore(Xm, Dm, ym);
        EXPECT_EQ((X - X_pre).cwiseAbs().maxCoeff(), 0.0);   // untouched
        EXPECT_TRUE(bufreg::is_claimed(X.data()));            // still the writer's
    }

    // The writer restores once ...
    w.restore(Xm, Dm, ym);
    EXPECT_FALSE(w.holds_preprocessed());
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    const Eigen::MatrixXd X_restored = X, D_restored = D;

    // ... and a second restore() is a no-op (the former unconditional inverse
    // would have scaled and shifted the data a second time)
    w.restore(Xm, Dm, ym);
    EXPECT_EQ((X - X_restored).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((D - D_restored).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_FALSE(bufreg::is_claimed(X.data()));
    fs::remove(checkpoint);
}


/** @brief Destruction writes back and releases the claim (restore() not
 *         called): the caller's buffers never stay preprocessed without an
 *         owner. A derived constructor that throws after the base
 *         preprocessed is covered by the same destructor. */
TEST_F(TSolverBufferGuardTest, DestructionWritesBackAndReleasesTheClaim) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    const Eigen::MatrixXd X0 = X, D0 = D;
    {
        TSolverLARS s(Xm, Dm, ym, writer());
        EXPECT_TRUE(bufreg::is_claimed(X.data()));
        EXPECT_FALSE(X.isApprox(X0, 1e-12));   // preprocessed in place
    }
    EXPECT_FALSE(bufreg::is_claimed(X.data()));
    EXPECT_FALSE(bufreg::is_claimed(D.data()));
    EXPECT_TRUE(X.isApprox(X0, 1e-12));        // written back
    EXPECT_TRUE(D.isApprox(D0, 1e-12));

    // Claimable again, and the data is raw: no already-preprocessed warning
    {
        TSolverLARS again(Xm, Dm, ym, writer());
        EXPECT_TRUE(again.get_warnings().empty());
    }

    // A constructor that throws after the base preprocessed (TENET validates
    // lambda2 after the base constructor ran) leaves X and D restored.
    EXPECT_THROW(TSolverENET bad(Xm, Dm, ym,
                     TSolverOptions{.normalize = true, .intercept = true,
                                   .verbose = false, .lambda2 = -1.0}),
                 std::invalid_argument);
    EXPECT_FALSE(bufreg::is_claimed(X.data()));
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_TRUE(D.isApprox(D0, 1e-12));
}


/** @brief A moved-from solver hands its claim and its write-back duty to
 *         the moved-to object; the moved-from destructor must not restore. */
TEST_F(TSolverBufferGuardTest, MoveTransfersTheClaimAndTheWriteBack) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    const Eigen::MatrixXd X0 = X;
    {
        TSolverLARS src(Xm, Dm, ym, writer());
        TSolverLARS dst(std::move(src));
        EXPECT_FALSE(src.holds_preprocessed());   // NOLINT(bugprone-use-after-move)
        EXPECT_TRUE(dst.holds_preprocessed());
        EXPECT_TRUE(bufreg::is_claimed(X.data()));
        // dst owns the claim: a second writer still throws
        EXPECT_THROW(TSolverLARS w(Xm, Dm, ym, writer()), std::logic_error);
        // src is destroyed first (reverse order) and must leave X alone: the
        // data is still preprocessed when dst's destructor writes it back.
    }
    EXPECT_FALSE(bufreg::is_claimed(X.data()));
    EXPECT_TRUE(X.isApprox(X0, 1e-12));   // exactly one write-back
}

// ========================================================================================
// Readers
// ========================================================================================

/** @brief Readers never claim, and may coexist with a live writer. */
TEST_F(TSolverBufferGuardTest, ReadersNeverClaim) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();

    {
        TSolverStagewise r(Xm, Dm, ym, reader());
        EXPECT_FALSE(bufreg::is_claimed(X.data()));
        EXPECT_FALSE(bufreg::is_claimed(D.data()));
    }

    TSolverStagewise w(Xm, Dm, ym, writer());
    EXPECT_TRUE(bufreg::is_claimed(X.data()));

    // Readers on the writer's (now preprocessed) buffers are allowed
    EXPECT_NO_THROW({
        TSolverStagewise r1(Xm, Dm, ym, reader());
        TSolverLARS r2(Xm, Dm, ym, reader());
        r1.execute_step(3, true);
        r2.execute_step(3, true);
    });
    EXPECT_TRUE(bufreg::is_claimed(X.data()));   // still the writer's
}


/** @brief A solver resumed from a checkpoint is a reader: no claim. */
TEST_F(TSolverBufferGuardTest, LoadedSolverNeverClaims) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    const std::string checkpoint = ::testing::TempDir() + "temp_guard_checkpoint.bin";

    {
        TSolverStagewise w(Xm, Dm, ym, writer());
        w.execute_step(5, true);
        w.save(checkpoint);
        // Loading onto the writer's live buffers is the checkpoint pattern
        // and must not collide with the writer's claim.
        EXPECT_NO_THROW({
            TSolverStagewise resumed = TSolverStagewise::load(checkpoint, Xm, Dm);
            EXPECT_EQ(resumed.get_num_steps(), w.get_num_steps());
        });
        EXPECT_TRUE(bufreg::is_claimed(X.data()));
    }
    EXPECT_FALSE(bufreg::is_claimed(X.data()));

    {
        TSolverStagewise resumed = TSolverStagewise::load(checkpoint, Xm, Dm);
        EXPECT_FALSE(bufreg::is_claimed(X.data()));
        EXPECT_FALSE(bufreg::is_claimed(D.data()));
    }
    fs::remove(checkpoint);
}

// ========================================================================================
// Already-preprocessed warning
// ========================================================================================

/** @brief A writer on data that is already centered and unit-norm warns
 *         (does not throw): the caller probably preprocessed in front. */
TEST_F(TSolverBufferGuardTest, WriterOnPreprocessedDataWarns) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();

    // Raw data: no warning
    {
        TSolverLARS s(Xm, Dm, ym, writer());
        EXPECT_TRUE(s.get_warnings().empty());
        s.restore(Xm, Dm, ym);
    }

    // Pre-scaled once in front (centered, unit L2)
    LpNormScaler sx(LpNormScaler::NormType::L2, true, true);
    LpNormScaler sd(LpNormScaler::NormType::L2, true, true);
    sx.fit_transform_inplace(Xm);
    sd.fit_transform_inplace(Dm);

    {
        TSolverLARS s(Xm, Dm, ym, writer());   // a writer on preprocessed data
        ASSERT_GE(s.get_warnings().size(), 2u);   // one for X, one for D
        bool saw_x = false, saw_d = false;
        for (const auto& w : s.get_warnings()) {
            if (w.find("X") != std::string::npos && w.find("already") != std::string::npos) saw_x = true;
            if (w.find("D") != std::string::npos && w.find("already") != std::string::npos) saw_d = true;
        }
        EXPECT_TRUE(saw_x);
        EXPECT_TRUE(saw_d);
        s.restore(Xm, Dm, ym);
    }

    // A reader on preprocessed data is the intended pattern: silent
    {
        TSolverLARS r(Xm, Dm, ym, reader());
        EXPECT_TRUE(r.get_warnings().empty());
    }

    sx.inverse_transform_inplace(Xm);
    sd.inverse_transform_inplace(Dm);
}

/** @brief Number of recorded warnings that contain a text. */
std::size_t count_warnings(const std::vector<std::string>& warnings, const std::string& text) {
    return static_cast<std::size_t>(std::count_if(warnings.begin(), warnings.end(), [&](const std::string& w) {
        return w.find(text) != std::string::npos;
    }));
}

/**
 * @brief The solvers by row augmentation standardize copies of their own, so on centered X and D with
 *        intercept = true (the inputs of T-Rex+GVS) they log no already-preprocessed warning, while the
 *        pathwise twin, a writer on the caller's buffers, logs one for X and one for D. A constant column
 *        gives the drop warning in both.
 */
TEST_F(TSolverBufferGuardTest, AugmentedSolversSkipTheAlreadyPreprocessedWarning) {
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    X.rowwise() -= X.colwise().mean();
    D.rowwise() -= D.colwise().mean();
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    Eigen::VectorXi groups(X.cols());
    for (Eigen::Index j = 0; j < groups.size(); ++j) { groups(j) = static_cast<int>(j % 10); }
    const std::string already = "was already centered";

    for (double lambda2 : {0.0, 0.5}) {
        SCOPED_TRACE(::testing::Message() << "lambda2 " << lambda2);
        TSolverOptions o{.normalize = false, .intercept = true, .verbose = false};
        o.lambda2 = lambda2;
        {
            TSolverENET path(Xm, Dm, ym, o);
            EXPECT_EQ(count_warnings(path.get_warnings(), already), 2U);
        }
        {
            TSolverIENET path(Xm, Dm, ym, groups, o);
            EXPECT_EQ(count_warnings(path.get_warnings(), already), 2U);
        }
        TSolverENETAug en(Xm, Dm, ym, o);
        TSolverIENETAug ien(Xm, Dm, ym, groups, o);
        en.execute_step(3, true);
        ien.execute_step(3, true);
        EXPECT_EQ(count_warnings(en.get_warnings(), "already"), 0U);
        EXPECT_EQ(count_warnings(ien.get_warnings(), "already"), 0U);
    }

    // The drop warnings stay: a constant column under normalize
    X.col(4).setConstant(2.5);
    TSolverOptions o = writer();
    o.lambda2 = 0.5;
    const std::string dropped = "column 4 (0-based) has a variance below the tolerance and was dropped.";
    {
        TSolverENET path(Xm, Dm, ym, o);
        EXPECT_EQ(count_warnings(path.get_warnings(), dropped), 1U);
    }
    TSolverENETAug en(Xm, Dm, ym, o);
    TSolverIENETAug ien(Xm, Dm, ym, groups, o);
    EXPECT_EQ(count_warnings(en.get_warnings(), dropped), 1U);
    EXPECT_EQ(count_warnings(ien.get_warnings(), dropped), 1U);
}

// ========================================================================================
// Shared registry with the T-Rex selector
// ========================================================================================

/** @brief A live selector and a live writer solver share the registry. */
TEST_F(TSolverBufferGuardTest, SelectorAndWriterSolverShareTheRegistry) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();

    TRexControl ctrl;
    ctrl.K = 5;
    ctrl.max_dummy_multiplier = 2;
    ctrl.solver_type = TSolverType::TLARS;

    {
        ctrl.tFDR = 0.2;
        ctrl.seed = 7;
        ctrl.verbose = false;
        TRexSelector sel(Xm, ym, ctrl);
        EXPECT_TRUE(bufreg::is_claimed(X.data()));
        // A writer solver on the selector's X must throw
        EXPECT_THROW(TSolverLARS w(Xm, Dm, ym, writer()), std::logic_error);
        // A reader is fine
        EXPECT_NO_THROW(TSolverLARS r(Xm, Dm, ym, reader()));
    }
    EXPECT_FALSE(bufreg::is_claimed(X.data()));

    {
        TSolverLARS w(Xm, Dm, ym, writer());
        // A selector on the writer's X must throw
        ctrl.tFDR = 0.2;
        ctrl.seed = 7;
        ctrl.verbose = false;
        EXPECT_THROW(TRexSelector sel(Xm, ym, ctrl), std::logic_error);
        w.restore(Xm, Dm, ym);
        EXPECT_NO_THROW({
            ctrl.tFDR = 0.2;
            ctrl.seed = 7;
            ctrl.verbose = false;
            TRexSelector sel(Xm, ym, ctrl);
        });
    }
    EXPECT_FALSE(bufreg::is_claimed(X.data()));
}

// ========================================================================================
// The recommended pipeline pattern (A' of the T-Stagewise finding)
// ========================================================================================

/** @brief Pre-scale once, then reference / checkpoint / resumed solvers as
 *         readers on the SAME buffers: the paths are bit-identical. This is
 *         the pattern the demos use and the one that failed before with
 *         writers on shared maps (double preprocessing). */
TEST_F(TSolverBufferGuardTest, PreScaledSharedBufferCheckpointRoundTripIsBitIdentical) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    const Eigen::MatrixXd X0 = X, D0 = D;
    const std::string checkpoint = ::testing::TempDir() + "temp_guard_stagewise.bin";

    LpNormScaler sx(LpNormScaler::NormType::L2, true, true);
    LpNormScaler sd(LpNormScaler::NormType::L2, true, true);
    sx.fit_transform_inplace(Xm);
    sd.fit_transform_inplace(Dm);
    // The solver centers its own internal copy of y; nothing to do for y.

    constexpr int T_partial = 7, T_final = 15;

    // Reference: continuous run
    TSolverStagewise ref(Xm, Dm, ym, reader());
    ref.execute_step(T_final, true);

    // Checkpoint after T_partial, resume on the same buffers
    {
        TSolverStagewise part(Xm, Dm, ym, reader());
        part.execute_step(T_partial, true);
        part.save(checkpoint);
    }
    TSolverStagewise resumed = TSolverStagewise::load(checkpoint, Xm, Dm);
    resumed.execute_step(T_final, true);

    EXPECT_FALSE(bufreg::is_claimed(X.data()));
    EXPECT_FALSE(bufreg::is_claimed(D.data()));

    // Bit-identical: same actions, same coefficients
    EXPECT_EQ(ref.get_num_steps(), resumed.get_num_steps());
    EXPECT_EQ(ref.get_actions(), resumed.get_actions());
    const Eigen::VectorXd b_ref = ref.get_beta(-1);
    const Eigen::VectorXd b_res = resumed.get_beta(-1);
    ASSERT_EQ(b_ref.size(), b_res.size());
    EXPECT_EQ((b_ref - b_res).cwiseAbs().maxCoeff(), 0.0);

    // Restore in the scaler (the statistics live there) and clean up
    sx.inverse_transform_inplace(Xm);
    sd.inverse_transform_inplace(Dm);
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_TRUE(D.isApprox(D0, 1e-12));
    fs::remove(checkpoint);
}


/** @brief A claim is the address range of a matrix: a second writer on a view that shares memory with a
 *  claimed one is refused, a view beside it is not, and a claim of zero bytes claims nothing. */
TEST(BufferRegistryRanges, OverlappingViewsMeetAndAdjacentOnesDoNot) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(40, 30) + Eigen::MatrixXd::Constant(40, 30, 2.0);
    Eigen::VectorXd y = X.col(3) + Eigen::VectorXd::Random(40);
    const Eigen::MatrixXd X0 = X;
    Eigen::Map<Eigen::MatrixXd> left(X.data(), 40, 20);            // columns 0 to 19
    Eigen::Map<Eigen::MatrixXd> overlap(X.data() + 10 * 40, 40, 20);   // columns 10 to 29
    Eigen::Map<Eigen::MatrixXd> beside(X.data() + 20 * 40, 40, 10);    // columns 20 to 29
    Eigen::Map<Eigen::VectorXd> ym(y.data(), 40);
    TRexControl ctrl;
    ctrl.K = 3;
    ctrl.max_dummy_multiplier = 2;
    ctrl.seed = 1;
    ctrl.verbose = false;
    {
        TRexSelector first(left, ym, ctrl);
        try {
            TRexSelector second(overlap, ym, ctrl);
            FAIL() << "expected std::logic_error";
        } catch (const std::logic_error& e) {
            EXPECT_EQ(std::string(e.what()).rfind("TRexSelector: the input matrix X is already held by another "
                                                  "live T-Rex selector or T-solver", 0), 0u) << e.what();
        }
        EXPECT_NO_THROW({ TRexSelector third(beside, ym, ctrl); });
    }
    EXPECT_TRUE(X.isApprox(X0, 1e-12));

    bufreg::claim_or_throw(X.data(), 0, "zero bytes");
    EXPECT_FALSE(bufreg::is_claimed(X.data(), 8));
    bufreg::claim_or_throw(X.data(), 0, "zero bytes again");   // nothing was claimed, so nothing collides
}


/** @brief The in-place writers of the ML methods meet the claims: a scaler refuses to transform a design
 *  that a live selector holds, a PCA that centers it is refused, and a selector is refused on a design that a
 *  PCA holds. Once the holder is gone, each runs. */
TEST(BufferRegistryRanges, TheInPlaceMlWritersMeetTheClaims) {
    using trex::ml_methods::pca::PCA;
    using trex::ml_methods::scaler_methods::ZScoreScaler;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(40, 12) + Eigen::MatrixXd::Constant(40, 12, 2.0);
    Eigen::VectorXd y = X.col(2) + Eigen::VectorXd::Random(40);
    Eigen::Map<Eigen::MatrixXd> Xm(X.data(), 40, 12);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), 40);
    TRexControl ctrl;
    ctrl.K = 3;
    ctrl.max_dummy_multiplier = 2;
    ctrl.seed = 1;
    ctrl.verbose = false;

    ZScoreScaler scaler;
    scaler.fit(Xm);
    PCA pca;
    {
        TRexSelector holder(Xm, ym, ctrl);
        try {
            scaler.transform_inplace(Xm);
            FAIL() << "expected std::logic_error";
        } catch (const std::logic_error& e) {
            EXPECT_EQ(std::string(e.what()).rfind("ZScoreScaler: transform_inplace(): X is held by a live T-Rex "
                                                  "selector or T-solver or by a PCA", 0), 0u) << e.what();
        }
        EXPECT_THROW(scaler.inverse_transform_inplace(Xm), std::logic_error);
        EXPECT_THROW((void)pca.fit(Xm, 2), std::logic_error);
    }
    (void)pca.fit(Xm, 2);   // the selector gave X back, so the PCA centers it and holds it
    EXPECT_THROW({ TRexSelector refused(Xm, ym, ctrl); }, std::logic_error);
    pca.restore();
    EXPECT_NO_THROW({ TRexSelector runs(Xm, ym, ctrl); });
    EXPECT_NO_THROW(scaler.transform_inplace(Xm));
}

// ========================================================================================
} /* End of namespace trex::test::tsolvers::ad::buffer_guard */
