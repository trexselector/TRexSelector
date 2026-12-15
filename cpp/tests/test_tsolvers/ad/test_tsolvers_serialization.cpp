// ========================================================================================
// test_tsolvers_serialization.cpp
// ========================================================================================
/**
 * @file test_tsolvers_serialization.cpp
 *
 * @brief Unit tests verifying serialization and warm-start capabilities
 *        for TSolverBase via the concrete proxy TSolverLARS, the load of the
 *        two augmented solvers and of TSolverOMP into a built object, the
 *        save format of the augmented solvers, the size checks of
 *        reconnect(), and the refusal of damaged files.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>

// cereal includes
#include <cereal/archives/portable_binary.hpp>

// std includes
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_ncgmp.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet_aug.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_omp.hpp>
#include <tsolvers/ad/solver_utils/buffer_registry.hpp>

// utils includes
#include <utils/datageneration/utils_datagen.hpp>
#include <utils/logging/logger.hpp>

// test helpers
#include "rng_archive_text.hpp"

// ========================================================================================

// Embed into test namespace
namespace trex::test::tsolvers::ad::linear_model {

using namespace trex::tsolvers::ad::linear_model::lars_based;
using namespace trex::utils::datageneration::datagen;
namespace fs = std::filesystem;
namespace rng_text = trex::test::tsolvers::ad::rng_text;

// ========================================================================================

class TSolverSerializationTest : public ::testing::Test {
protected:
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;

    void SetUp() override {
        // Construct a small, well-behaved dataset for testing
        SyntheticData data(
            150, 40, 40,
            {5, 15, 25},
            {4.0, -2.5, 3.1},
            1.0, 42, -1, -1,
            predictor_policy::Normal(),
            dummygen::DummyDistribution::normal(),
            noisegen::noise_policy::Normal()
        );
        X = data.get_X();
        D = data.get_D();
        y = data.get_y();
    }
};

// ========================================================================================

/** @brief Under a global locale with digit grouping a text prints its numbers without separators, and save()
 *  writes a random state that a solver loads under the classic locale. Before, the text read "Got: 9,999" and
 *  the state carried the separators of the locale, so the file did not load elsewhere. */
TEST_F(TSolverSerializationTest, TextsAndFilesIgnoreTheGlobalLocale) {
    struct Grouping : std::numpunct<char> {
        char do_thousands_sep() const override { return ','; }
        std::string do_grouping() const override { return "\3"; }
    };
    struct RestoreLocale {
        std::locale saved;
        ~RestoreLocale() { std::locale::global(saved); }
    } restore{std::locale()};

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
    ::trex::tsolvers::ad::TSolverOptions options;
    options.normalize = false;
    options.intercept = false;
    options.tie_seed = 7;

    std::locale::global(std::locale(std::locale::classic(), new Grouping));
    TSolverLARS solver(X_map, D_map, y_map, options);
    solver.execute_step(3, true);
    try {
        solver.get_beta(9999);
        ADD_FAILURE() << "a step beyond the path was taken";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("Got: 9999"), std::string::npos) << error.what();
    }
    const std::string file = ::testing::TempDir() + "temp_tlars_locale.bin";
    solver.save(file);

    std::locale::global(std::locale::classic());
    TSolverLARS loaded = TSolverLARS::load(file, X_map, D_map);
    EXPECT_EQ(loaded.get_num_steps(), solver.get_num_steps());
    EXPECT_TRUE(loaded.get_beta().isApprox(solver.get_beta()));
    fs::remove(file);
}

/** @brief Verify resuming essentially replicates a continuous run */
TEST_F(TSolverSerializationTest, ExpectResumePathMatchesContinuousPath) {
    // CRUCIAL: TSolverBase mutates the input matrices via Eigen::Map because of normalization!
    // If we run `ref_solver` on X, X is permanently centered and scaled.
    // `partial_solver` would then receive ALREADY NORMALIZED data, calculate new normalization
    // weights, and diverge!
    // We must pass a copy to the second workflow.

    auto X2 = X; auto D2 = D; auto y2 = y;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    // 1. Continuous Reference execution to T_stop = 10
    TSolverLARS ref_solver(X_map, D_map, y_map);
    ref_solver.execute_step(10, true);

    Eigen::Map<Eigen::MatrixXd> X_map2(X2.data(), X2.rows(), X2.cols());
    Eigen::Map<Eigen::MatrixXd> D_map2(D2.data(), D2.rows(), D2.cols());
    Eigen::Map<Eigen::VectorXd> y_map2(y2.data(), y2.size());

    // 2. Partial execution followed by save and resume
    TSolverLARS partial_solver(X_map2, D_map2, y_map2);
    partial_solver.execute_step(5, true);

    std::string checkpoint = ::testing::TempDir() + "temp_tlars_checkpoint.bin";
    partial_solver.save(checkpoint);

    // Ensure checkpoint exists
    EXPECT_TRUE(fs::exists(checkpoint));

    // Reload from file (Provide the tracking maps which hold their internally preprocessed state)
    TSolverLARS resumed_solver = TSolverLARS::load(checkpoint, X_map2, D_map2);

    // Verify it picked up correctly
    EXPECT_EQ(resumed_solver.get_num_steps(), partial_solver.get_num_steps());

    // Continue execution to T_stop = 10
    resumed_solver.execute_step(10, true);

    // Assert parity against the uninterrupted run
    EXPECT_EQ(ref_solver.get_num_steps(), resumed_solver.get_num_steps());

    auto ref_beta = ref_solver.get_beta(-1);
    auto res_beta = resumed_solver.get_beta(-1);

    // Exact state mapping implies minimal floating point drift
    EXPECT_TRUE(ref_beta.isApprox(res_beta, 1e-9));

    // Cleanup
    fs::remove(checkpoint);
}

/** @brief reconnect() refuses a writer that holds X and D preprocessed, and no matrix is changed. */
TEST(TSolverReconnectTest, WriterRefusesReconnect) {
    const Eigen::Index n = 40, p = 6;
    const Eigen::MatrixXd X0 = Eigen::MatrixXd::Random(n, p).array() + 3.0;
    const Eigen::MatrixXd D0 = Eigen::MatrixXd::Random(n, p).array() + 2.0;
    Eigen::MatrixXd X = X0, D = D0, X2 = X0, D2 = D0;
    Eigen::VectorXd y = X0.col(0) * 2.0 + Eigen::VectorXd::Random(n);
    Eigen::Map<Eigen::MatrixXd> xm(X.data(), n, p), dm(D.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> x2m(X2.data(), n, p), d2m(D2.data(), n, p);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), n);
    {
        TSolverLARS writer(xm, dm, ym);  // normalize and intercept on: a writer
        ASSERT_TRUE(writer.holds_preprocessed());
        EXPECT_THROW(writer.reconnect(x2m, d2m), std::invalid_argument);
        EXPECT_TRUE(writer.holds_preprocessed());
    }
    // The writer gave its own matrices back, and the new ones were never touched
    EXPECT_LT((X - X0).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((D - D0).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_EQ((X2 - X0).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((D2 - D0).cwiseAbs().maxCoeff(), 0.0);
}


/** @brief A writer rebinds to the matrices it holds, as the R load() does, and writes them back. */
TEST(TSolverReconnectTest, WriterRebindsToItsOwnMatrices) {
    const Eigen::Index n = 40, p = 6;
    const Eigen::MatrixXd X0 = Eigen::MatrixXd::Random(n, p).array() + 3.0;
    const Eigen::MatrixXd D0 = Eigen::MatrixXd::Random(n, p).array() + 2.0;
    Eigen::MatrixXd X = X0, D = D0;
    Eigen::VectorXd y = X0.col(0) * 2.0 + Eigen::VectorXd::Random(n);
    Eigen::Map<Eigen::MatrixXd> xm(X.data(), n, p), dm(D.data(), n, p);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), n);
    {
        TSolverLARS writer(xm, dm, ym);
        Eigen::Map<Eigen::MatrixXd> same_x(X.data(), n, p), same_d(D.data(), n, p);
        EXPECT_NO_THROW(writer.reconnect(same_x, same_d));
        EXPECT_TRUE(writer.holds_preprocessed());
    }
    EXPECT_LT((X - X0).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((D - D0).cwiseAbs().maxCoeff(), 1e-12);
}


/** @brief is_preprocessed_like() tells the same data and options from other ones. */
TEST(TSolverReconnectTest, IsPreprocessedLike) {
    const Eigen::Index n = 40, p = 6;
    const Eigen::MatrixXd X0 = Eigen::MatrixXd::Random(n, p).array() + 3.0;
    const Eigen::MatrixXd D0 = Eigen::MatrixXd::Random(n, p).array() + 2.0;
    Eigen::MatrixXd Xa = X0, Da = D0, Xb = X0, Db = D0, Xc = X0, Dc = D0;
    Xc.col(2).array() += 1.0;
    Eigen::MatrixXd Xd = X0, Dd = D0;
    Eigen::VectorXd y = X0.col(0) + Eigen::VectorXd::Random(n);
    Eigen::Map<Eigen::MatrixXd> xa(Xa.data(), n, p), da(Da.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> xb(Xb.data(), n, p), db(Db.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> xc(Xc.data(), n, p), dc(Dc.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> xd(Xd.data(), n, p), dd(Dd.data(), n, p);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), n);

    TSolverLARS a(xa, da, ym);
    TSolverLARS same(xb, db, ym);
    TSolverLARS other_data(xc, dc, ym);
    trex::tsolvers::ad::TSolverOptions zscore;
    zscore.scaling_mode = trex::tsolvers::ad::TSolverScalingMode::ZSCORE;
    TSolverLARS other_options(xd, dd, ym, zscore);

    EXPECT_TRUE(a.is_preprocessed_like(same));
    EXPECT_TRUE(same.is_preprocessed_like(a));
    EXPECT_FALSE(a.is_preprocessed_like(other_data));
    EXPECT_FALSE(a.is_preprocessed_like(other_options));
}


/** @brief A reader and a restored writer hold nothing preprocessed and reconnect. */
TEST(TSolverReconnectTest, ReaderAndRestoredWriterReconnect) {
    const Eigen::Index n = 40, p = 6;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p), D = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd X2 = X, D2 = D;
    Eigen::VectorXd y = X.col(0) + Eigen::VectorXd::Random(n);
    Eigen::Map<Eigen::MatrixXd> xm(X.data(), n, p), dm(D.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> x2m(X2.data(), n, p), d2m(D2.data(), n, p);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), n);

    trex::tsolvers::ad::TSolverOptions reader_options;
    reader_options.normalize = false;
    reader_options.intercept = false;
    TSolverLARS reader(xm, dm, ym, reader_options);
    EXPECT_FALSE(reader.holds_preprocessed());
    EXPECT_NO_THROW(reader.reconnect(x2m, d2m));

    TSolverLARS writer(xm, dm, ym);
    writer.restore(xm, dm, ym);
    EXPECT_FALSE(writer.holds_preprocessed());
    EXPECT_NO_THROW(writer.reconnect(x2m, d2m));
}

// ========================================================================================
// Load of the augmented solvers into a built object
// ========================================================================================

namespace {

using trex::tsolvers::ad::TSolverOptions;
using trex::tsolvers::ad::TSolverScalingMode;
namespace bufreg = trex::tsolvers::ad::solver_utils::buffer_registry;

/** @brief Raw data and the group of each predictor (two per group). */
struct RawData {
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;
    Eigen::VectorXi groups;
};

/** @brief Columns with unequal means and spreads, so that the preprocessing of a writer changes every entry. */
RawData make_raw(Eigen::Index n, Eigen::Index p, Eigen::Index L, std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    RawData r;
    r.X.resize(n, p);
    r.D.resize(n, L);
    r.y.resize(n);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            r.X(i, j) = 3.0 + 0.5 * static_cast<double>(j) + (1.0 + 0.1 * static_cast<double>(j)) * u(gen);
        }
    }
    for (Eigen::Index j = 0; j < L; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            r.D(i, j) = -2.0 + 0.3 * static_cast<double>(j) + (0.5 + 0.05 * static_cast<double>(j)) * u(gen);
        }
    }
    for (Eigen::Index i = 0; i < n; ++i) { r.y(i) = 4.0 + 2.0 * r.X(i, 0) - 1.5 * r.X(i, 3) + 0.5 * u(gen); }
    r.groups.resize(p);
    for (Eigen::Index j = 0; j < p; ++j) { r.groups(j) = static_cast<int>(j / 2); }
    return r;
}

/** @brief Own copies of the data with views on them. */
struct Owned {
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;
    Eigen::Map<Eigen::MatrixXd> Xm, Dm;
    Eigen::Map<Eigen::VectorXd> ym;

    explicit Owned(const RawData& r)
        : X(r.X), D(r.D), y(r.y), Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols()),
          ym(y.data(), y.size()) {}
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
};

/** @brief Construction of an augmented solver from the data. */
template <class S>
struct Aug;

template <>
struct Aug<TSolverENETAug> {
    using Other = TSolverIENETAug;
    static constexpr const char* kArchive = "TENETAug_B_L2_u_l2_0_T2";
    static constexpr double kFormat = -1.0;
    static TSolverENETAug make(Owned& d, const RawData&, const TSolverOptions& o) {
        return TSolverENETAug(d.Xm, d.Dm, d.ym, o);
    }
};

template <>
struct Aug<TSolverIENETAug> {
    using Other = TSolverENETAug;
    static constexpr const char* kArchive = "TIENETAug_B_L2_u_l2_0_T2";
    static constexpr double kFormat = -2.0;
    static TSolverIENETAug make(Owned& d, const RawData& r, const TSolverOptions& o) {
        return TSolverIENETAug(d.Xm, d.Dm, d.ym, r.groups, o);
    }
};

/** @brief Options at lambda2 = 0 with normalize and intercept, the defaults, under which a pathwise solver writes. */
TSolverOptions writer_options(bool use_lars) {
    TSolverOptions o;
    o.lambda2 = 0.0;
    o.tenet_aug_use_lars = use_lars;
    return o;
}

/** @brief The bit patterns of doubles, so that a comparison is exact and NaN equals NaN. */
std::vector<std::uint64_t> bits(const double* v, std::size_t n) {
    std::vector<std::uint64_t> out(n);
    if (n > 0) { std::memcpy(out.data(), v, n * sizeof(double)); }
    return out;
}

/** @brief Every getter that a continuation depends on, doubles as bit patterns. */
struct State {
    std::size_t steps{0};
    std::vector<std::vector<int>> actions;
    std::vector<std::size_t> actives, inactives, dropped, dof;
    std::vector<std::uint64_t> path, beta, intercepts, rss, r2, cp, lambda, residuals, alpha;
};

/** @brief The state of a solver through its public getters. */
template <class S>
State state_of(const S& s) {
    State o;
    o.steps = s.get_num_steps();
    o.actions = s.get_actions();
    o.actives = s.get_actives();
    o.inactives = s.get_inactives();
    o.dropped = s.get_dropped_indices();
    o.dof = s.get_dof();
    const Eigen::MatrixXd path = s.get_beta_path().dense();
    o.path = bits(path.data(), static_cast<std::size_t>(path.size()));
    const Eigen::VectorXd beta = s.get_beta(-1);
    o.beta = bits(beta.data(), static_cast<std::size_t>(beta.size()));
    std::vector<double> intercepts;
    for (std::size_t k = 0; k <= o.steps; ++k) { intercepts.push_back(s.get_intercept(static_cast<int>(k))); }
    o.intercepts = bits(intercepts.data(), intercepts.size());
    o.rss = bits(s.get_rss().data(), s.get_rss().size());
    o.r2 = bits(s.get_r2().data(), s.get_r2().size());
    const std::vector<double> cp = s.get_cp();
    o.cp = bits(cp.data(), cp.size());
    o.lambda = bits(s.get_lambda().data(), s.get_lambda().size());
    const Eigen::VectorXd r = s.get_residuals();
    o.residuals = bits(r.data(), static_cast<std::size_t>(r.size()));
    if constexpr (requires { s.get_alpha(); }) {
        const double a = s.get_alpha();
        o.alpha = bits(&a, 1);
    }
    return o;
}

/** @brief Expect two states equal to the bit. */
void expect_same(const State& a, const State& b) {
    EXPECT_EQ(a.steps, b.steps);
    EXPECT_EQ(a.actions, b.actions);
    EXPECT_EQ(a.actives, b.actives);
    EXPECT_EQ(a.inactives, b.inactives);
    EXPECT_EQ(a.dropped, b.dropped);
    EXPECT_EQ(a.dof, b.dof);
    EXPECT_TRUE(a.path == b.path) << "beta path";
    EXPECT_TRUE(a.beta == b.beta) << "beta";
    EXPECT_TRUE(a.intercepts == b.intercepts) << "intercepts";
    EXPECT_TRUE(a.rss == b.rss) << "rss";
    EXPECT_TRUE(a.r2 == b.r2) << "r2";
    EXPECT_TRUE(a.cp == b.cp) << "cp";
    EXPECT_TRUE(a.lambda == b.lambda) << "lambda";
    EXPECT_TRUE(a.residuals == b.residuals) << "residuals";
    EXPECT_TRUE(a.alpha == b.alpha) << "alpha";
}

/** @brief Folder of one test with a random name under the temp folder, removed at the end. */
class TempDir {
public:
    TempDir() {
        std::random_device rd;
        dir_ = fs::temp_directory_path() / ("trex_aug_load_" + std::to_string(rd()) + "_" + std::to_string(rd()));
        fs::create_directory(dir_);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    /** @brief Path of a file in the folder. */
    fs::path file(const std::string& name) const { return dir_ / name; }

private:
    fs::path dir_;
};

/** @brief The bytes of a file. */
std::string file_bytes(const fs::path& file) {
    std::ifstream is(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>()};
}

/** @brief The archive of a solver as bytes: its whole serialized state, owned buffers included. */
template <class S>
std::string saved_bytes(const S& s, const fs::path& file) {
    s.save(file.string());
    return file_bytes(file);
}

/** @brief Load a file into a built solver, as the R binding and cereal on an object do. */
template <class S>
void load_in_place(S& s, const fs::path& file) {
    std::ifstream is(file, std::ios::binary);
    cereal::PortableBinaryInputArchive archive(is);
    archive(s);
}

/**
 * @brief An archive that runs the save branch of serialize() and keeps the address of the owned X buffer, the inner
 *        solver, the column means of X, the owned response and the format marker, which no getter shows.
 */
class Probe {
public:
    using is_loading = std::false_type;
    using is_saving = std::true_type;

    /** @brief Take the fields of one archive call. */
    template <class... Args>
    void operator()(Args&&... args) { (take(args), ...); }

    const double* x_data{nullptr};
    const trex::tsolvers::ad::linear_model::lars_based::TSolverLARS* inner{nullptr};
    Eigen::VectorXd meansx;
    Eigen::VectorXd y_aug;
    double format{0.0};

private:
    template <class T>
    void take(const cereal::NameValuePair<T>& nvp) {
        using V = std::remove_cvref_t<T>;
        if constexpr (std::is_same_v<V, Eigen::MatrixXd>) {
            if (std::string_view(nvp.name) == "X_aug_owned_") { x_data = nvp.value.data(); }
        } else if constexpr (std::is_same_v<V, Eigen::VectorXd>) {
            if (std::string_view(nvp.name) == "meansx_") { meansx = nvp.value; }
            if (std::string_view(nvp.name) == "y_aug_owned_") { y_aug = nvp.value; }
        } else if constexpr (std::is_same_v<V, double>) {
            if (std::string_view(nvp.name) == "format") { format = nvp.value; }
        } else if constexpr (std::is_same_v<V, std::unique_ptr<TSolverLARS>>) {
            inner = nvp.value.get();
        }
    }
    template <class T>
    void take(const T&) {}
};

/** @brief The owned X buffer and the inner solver of an augmented solver. */
template <class S>
Probe probe(S& s) {
    Probe p;
    cereal::access::member_serialize(p, s);
    return p;
}

/**
 * @brief A saving archive that writes the fields of a wrapper through a portable binary archive and puts a given
 *        value of type V in place of the field of one name, which makes a damaged file of the present layout.
 */
template <class V>
class Tamper {
public:
    using is_loading = std::false_type;
    using is_saving = std::true_type;

    Tamper(cereal::PortableBinaryOutputArchive& out, std::string field, V value)
        : out_(out), field_(std::move(field)), value_(std::move(value)) {}

    /** @brief Write the fields of one archive call. */
    template <class... Args>
    void operator()(Args&&... args) { (put(args), ...); }

private:
    template <class T>
    void put(const cereal::NameValuePair<T>& nvp) {
        if constexpr (std::is_same_v<std::remove_cvref_t<T>, V>) {
            if (field_ == nvp.name) {
                out_(cereal::make_nvp(nvp.name, value_));
                return;
            }
        }
        out_(nvp);
    }

    cereal::PortableBinaryOutputArchive& out_;
    std::string field_;
    V value_;
};

/** @brief The archive of a wrapper with @p value in place of its field @p field (no field: the archive as saved). */
template <class V, class S>
std::string tampered_bytes(S& s, const std::string& field, V value) {
    std::ostringstream os;
    {
        cereal::PortableBinaryOutputArchive out(os);
        Tamper<V> t(out, field, std::move(value));
        cereal::access::member_serialize(t, s);
    }
    return os.str();
}

/** @brief Write bytes to a file. */
void write_bytes(const fs::path& file, const std::string& bytes) {
    std::ofstream os(file, std::ios::binary | std::ios::trunc);
    os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

/** @brief Lines name|getter|values of an expected_values.txt, the values as text. */
std::map<std::string, std::string> read_value_lines(const fs::path& file) {
    std::map<std::string, std::string> out;
    std::ifstream is(file);
    std::string line;
    while (std::getline(is, line)) {
        if (line.empty() || line.front() == '#') { continue; }
        const std::size_t a = line.find('|');
        const std::size_t b = (a == std::string::npos) ? a : line.find('|', a + 1);
        if (b != std::string::npos) { out[line.substr(0, b)] = line.substr(b + 1); }
    }
    return out;
}

/** @brief The numbers of a values text. */
std::vector<double> numbers(const std::string& text) {
    std::istringstream is(text);
    std::vector<double> v;
    std::string token;
    while (is >> token) { v.push_back(std::stod(token)); }
    return v;
}

/** @brief Actions in the form of the value lines, {6}{16}{13 -19}. */
std::string actions_text(const std::vector<std::vector<int>>& actions) {
    std::string s;
    for (const std::vector<int>& step : actions) {
        s += "{";
        for (std::size_t i = 0; i < step.size(); ++i) { s += (i ? " " : "") + std::to_string(step[i]); }
        s += "}";
    }
    return s;
}

} // namespace

/** @brief The two augmented solvers, which own copies of their data. */
template <class S>
class AugmentedLoadTest : public ::testing::Test {};

using AugmentedSolvers = ::testing::Types<TSolverENETAug, TSolverIENETAug>;
TYPED_TEST_SUITE(AugmentedLoadTest, AugmentedSolvers);

/**
 * @brief A load into a built solver continues as the saver does in memory, to the bit, under every flag at
 *        lambda2 = 0 (where the released layout kept the statistics in the inner solver) and lambda2 > 0, with a
 *        T-LASSO and a T-LARS inside. The loaded inner solver is a reader and takes the thread budget.
 */
TYPED_TEST(AugmentedLoadTest, InPlaceLoadContinuesAsTheSaver) {
    using S = TypeParam;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 11);
    const TempDir tmp;
    const fs::path file = tmp.file("saved.bin");
    struct Flags {
        bool normalize, intercept, precentered;
    };
    const std::vector<Flags> flags = {{true, true, false}, {true, false, false}, {false, true, false},
                                      {false, false, true}};
    for (bool use_lars : {false, true}) {
        for (double lambda2 : {0.0, 0.1}) {
            for (TSolverScalingMode mode : {TSolverScalingMode::L2, TSolverScalingMode::ZSCORE}) {
                for (const Flags& f : flags) {
                    SCOPED_TRACE(::testing::Message() << "use_lars " << use_lars << ", lambda2 " << lambda2
                                                      << ", zscore " << (mode == TSolverScalingMode::ZSCORE)
                                                      << ", normalize " << f.normalize << ", intercept "
                                                      << f.intercept);
                    TSolverOptions o = writer_options(use_lars);
                    o.lambda2 = lambda2;
                    o.scaling_mode = mode;
                    o.normalize = f.normalize;
                    o.intercept = f.intercept;
                    o.precentered = f.precentered;

                    Owned d1(raw);
                    S saver = Aug<S>::make(d1, raw, o);
                    saver.execute_step(2, true);
                    const State at_save = state_of(saver);
                    saver.save(file.string());

                    // A built solver with a path of its own
                    Owned d2(raw);
                    S loader = Aug<S>::make(d2, raw, o);
                    loader.execute_step(1, true);
                    loader.set_num_threads(2);
                    load_in_place(loader, file);
                    expect_same(state_of(loader), at_save);
                    const Probe p = probe(loader);
                    ASSERT_NE(p.inner, nullptr);
                    EXPECT_FALSE(p.inner->holds_preprocessed());
                    EXPECT_EQ(p.inner->get_num_threads(), 2);

                    saver.execute_step(4, true);
                    loader.execute_step(4, true);
                    ASSERT_GT(saver.get_num_steps(), at_save.steps);
                    expect_same(state_of(loader), state_of(saver));
                    EXPECT_TRUE(saved_bytes(loader, tmp.file("a.bin")) == saved_bytes(saver, tmp.file("b.bin")));
                }
            }
        }
    }
}

/**
 * @brief A file whose buffers have another size (another n, a lambda2 > 0 file into a lambda2 = 0 solver) or
 *        the same number of entries in another shape loads into a built solver as the static load gives it.
 */
TYPED_TEST(AugmentedLoadTest, InPlaceLoadOfOtherSizesEqualsTheStaticLoad) {
    using S = TypeParam;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 11);
    const RawData other_n = make_raw(55, 8, 8, 12);
    // 20 x 16 has as many entries as 40 x 8
    const RawData other_shape = make_raw(20, 16, 16, 13);
    struct Source {
        const char* name;
        const RawData* data;
        double lambda2;
    };
    const std::vector<Source> sources = {
        {"another n", &other_n, 0.0}, {"lambda2 > 0", &raw, 0.1}, {"another shape", &other_shape, 0.0}};
    const TempDir tmp;
    const fs::path file = tmp.file("saved.bin");
    for (bool use_lars : {false, true}) {
        for (const Source& src : sources) {
            SCOPED_TRACE(::testing::Message() << "use_lars " << use_lars << ", " << src.name);
            const TSolverOptions o = writer_options(use_lars);
            TSolverOptions os = o;
            os.lambda2 = src.lambda2;
            {
                Owned ds(*src.data);
                S saver = Aug<S>::make(ds, *src.data, os);
                saver.execute_step(2, true);
                saver.save(file.string());
            }
            Owned d(raw);
            S built = Aug<S>::make(d, raw, o);
            built.execute_step(1, true);
            load_in_place(built, file);

            Owned df(*src.data);
            S fresh = S::load(file.string(), df.Xm, df.Dm);
            expect_same(state_of(built), state_of(fresh));
            EXPECT_TRUE(saved_bytes(built, tmp.file("a.bin")) == saved_bytes(fresh, tmp.file("b.bin")));

            built.execute_step(4, true);
            fresh.execute_step(4, true);
            expect_same(state_of(built), state_of(fresh));
            EXPECT_TRUE(saved_bytes(built, tmp.file("a.bin")) == saved_bytes(fresh, tmp.file("b.bin")));
        }
    }
}

/**
 * @brief A truncated file saved on other data of the same sizes throws and changes nothing: the owned buffer, the
 *        inner solver (a reader), the statistics of the standardization, the drop set and the warnings, and every
 *        getter stay, and the path continues as a twin's. The cuts lie in the metadata, the statistics, the owned
 *        X buffer and the inner solver.
 */
TYPED_TEST(AugmentedLoadTest, FailedLoadChangesNothing) {
    using S = TypeParam;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 11);
    const RawData other = make_raw(40, 8, 8, 21);
    const TempDir tmp;
    const fs::path full = tmp.file("full.bin");
    const fs::path cut = tmp.file("cut.bin");
    for (bool use_lars : {false, true}) {
        const TSolverOptions o = writer_options(use_lars);
        {
            Owned ds(other);
            S saver = Aug<S>::make(ds, other, o);
            saver.execute_step(3, true);
            saver.save(full.string());
        }
        const std::string bytes = file_bytes(full);
        std::vector<std::size_t> cuts;
        for (std::size_t keep = 5; keep < 600; keep += 23) { cuts.push_back(keep); }
        cuts.push_back(bytes.size() - 9);
        for (std::size_t keep : cuts) {
            SCOPED_TRACE(::testing::Message() << "use_lars " << use_lars << ", " << keep << " bytes");
            {
                std::ofstream os(cut, std::ios::binary | std::ios::trunc);
                os.write(bytes.data(), static_cast<std::streamsize>(keep));
            }
            Owned d(raw);
            S built = Aug<S>::make(d, raw, o);
            built.execute_step(2, true);
            Owned d2(raw);
            S twin = Aug<S>::make(d2, raw, o);
            twin.execute_step(2, true);

            const Probe before = probe(built);
            ASSERT_NE(before.inner, nullptr);
            ASSERT_FALSE(before.inner->holds_preprocessed());
            ASSERT_FALSE(bufreg::is_claimed(before.x_data));
            ASSERT_GT(before.meansx.size(), 0);
            const std::string archive_before = saved_bytes(built, tmp.file("before.bin"));

            EXPECT_ANY_THROW(load_in_place(built, cut));
            const Probe after = probe(built);
            EXPECT_EQ(after.x_data, before.x_data);
            EXPECT_EQ(after.inner, before.inner);
            EXPECT_FALSE(after.inner->holds_preprocessed());
            EXPECT_TRUE(after.meansx == before.meansx);
            EXPECT_TRUE(saved_bytes(built, tmp.file("after.bin")) == archive_before);
            expect_same(state_of(built), state_of(twin));

            built.execute_step(4, true);
            twin.execute_step(4, true);
            expect_same(state_of(built), state_of(twin));
            EXPECT_ANY_THROW((void)S::load(cut.string(), d.Xm, d.Dm));
        }
    }
}

/**
 * @brief The archives of commit 2dcd4745 at lambda2 = 0 in case B (cpp/tests/data/enet_quartet) load into a built
 *        solver with their saved getters and continue to T = 4 as the static load does, to the bit. The load
 *        migrates the statistics of the inner writer to the wrapper, and a save writes the present layout.
 */
TYPED_TEST(AugmentedLoadTest, LegacyArchiveLoadsIntoABuiltSolver) {
    using S = TypeParam;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const fs::path dir = fs::path(TREX_TEST_DATA_DIR) / "enet_quartet";
    const std::string name = Aug<S>::kArchive;
    const fs::path file = dir / (name + ".bin");
    ASSERT_TRUE(fs::exists(file)) << file;
    const std::map<std::string, std::string> values = read_value_lines(dir / "expected_values.txt");
    ASSERT_TRUE(values.count(name + "|num_steps") == 1) << "no values of " << name;
    // The archive with its engine text in the form of this standard library (libc++ wrote it)
    const TempDir tmp;
    const fs::path local = tmp.file("local.bin");
    write_bytes(local, rng_text::with_local_rng_text(file_bytes(file)));

    // The archive holds n = 60, p = L = 20 and groups j / 4; the built solver has these sizes and other data
    RawData raw = make_raw(60, 20, 20, 31);
    for (Eigen::Index j = 0; j < raw.groups.size(); ++j) { raw.groups(j) = static_cast<int>(j / 4); }
    const TSolverOptions o = writer_options(false);
    Owned d(raw);
    S built = Aug<S>::make(d, raw, o);
    built.execute_step(1, true);
    load_in_place(built, local);
    Owned df(raw);
    S fresh = S::load(local.string(), df.Xm, df.Dm);

    // The getters at the save
    const auto k = static_cast<std::size_t>(numbers(values.at(name + "|num_steps")).at(0));
    EXPECT_EQ(built.get_num_steps(), k);
    EXPECT_EQ(actions_text(built.get_actions()), values.at(name + "|actions"));
    const std::vector<double> beta_last = numbers(values.at(name + "|beta_last"));
    const Eigen::VectorXd beta = built.get_beta(-1);
    ASSERT_EQ(static_cast<std::size_t>(beta.size()), beta_last.size());
    for (Eigen::Index j = 0; j < beta.size(); ++j) { EXPECT_EQ(beta(j), beta_last[static_cast<std::size_t>(j)]); }
    EXPECT_EQ(built.get_rss(), numbers(values.at(name + "|rss")));
    const std::vector<double> dof = numbers(values.at(name + "|dof"));
    ASSERT_EQ(built.get_dof().size(), dof.size());
    for (std::size_t i = 0; i < dof.size(); ++i) { EXPECT_EQ(static_cast<double>(built.get_dof()[i]), dof[i]); }
    const std::vector<double> intercepts = numbers(values.at(name + "|intercepts"));
    ASSERT_EQ(intercepts.size(), k + 1);
    for (std::size_t i = 0; i <= k; ++i) {
        EXPECT_NEAR(built.get_intercept(static_cast<int>(i)), intercepts[i], 1e-12 * std::abs(intercepts[i]));
    }
    expect_same(state_of(built), state_of(fresh));
    const Probe migrated = probe(built);
    ASSERT_NE(migrated.inner, nullptr);
    EXPECT_FALSE(migrated.inner->holds_preprocessed());
    EXPECT_EQ(migrated.meansx.size(), 20);
    EXPECT_EQ(migrated.format, Aug<S>::kFormat);
    // The wrapper holds the centered response of the inner writer, as a fresh wrapper does
    ASSERT_EQ(migrated.y_aug.size(), 60);
    EXPECT_LE(std::abs(migrated.y_aug.sum()), 1e-12 * migrated.y_aug.lpNorm<1>());
    EXPECT_TRUE(migrated.y_aug == probe(fresh).y_aug);
    // A save writes the present layout, which loads back to the same state
    const fs::path resaved = tmp.file("resaved.bin");
    built.save(resaved.string());
    EXPECT_FALSE(file_bytes(resaved) == file_bytes(file));
    S back = S::load(resaved.string(), df.Xm, df.Dm);
    expect_same(state_of(back), state_of(built));

    // The continuation extends the saved path as the static load does
    built.execute_step(4, true);
    fresh.execute_step(4, true);
    ASSERT_GT(built.get_num_steps(), k);
    const std::vector<std::vector<int>> head(built.get_actions().begin(),
                                             built.get_actions().begin() + static_cast<std::ptrdiff_t>(k));
    EXPECT_EQ(actions_text(head), values.at(name + "|actions"));
    expect_same(state_of(built), state_of(fresh));
    EXPECT_TRUE(saved_bytes(built, tmp.file("a.bin")) == saved_bytes(fresh, tmp.file("b.bin")));
}

/**
 * @brief An archive without data, from a default-constructed solver, loads into a built solver as the static load
 *        gives it: no steps, no mirror of an inner solver and no inner solver.
 */
TYPED_TEST(AugmentedLoadTest, ArchiveWithoutDataLoadsAsTheStaticLoad) {
    using S = TypeParam;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 11);
    const TempDir tmp;
    const fs::path file = tmp.file("empty.bin");
    {
        const S empty;
        empty.save(file.string());
    }
    Owned d(raw);
    S built = Aug<S>::make(d, raw, writer_options(false));
    built.execute_step(2, true);
    ASSERT_GT(built.get_num_steps(), 0U);
    load_in_place(built, file);

    // The static load checks p = L = 0 of the archive
    Eigen::MatrixXd none;
    Eigen::Map<Eigen::MatrixXd> none_x(none.data(), 0, 0), none_d(none.data(), 0, 0);
    S fresh = S::load(file.string(), none_x, none_d);
    for (S* s : {&built, &fresh}) {
        EXPECT_EQ(s->get_num_steps(), 0U);
        EXPECT_TRUE(s->get_rss().empty());
        EXPECT_TRUE(s->get_r2().empty());
        EXPECT_TRUE(s->get_dof().empty());
        EXPECT_TRUE(s->get_actions().empty());
        EXPECT_TRUE(s->get_actives().empty());
        EXPECT_TRUE(s->get_inactives().empty());
        EXPECT_EQ(s->get_residuals().size(), 0);
        EXPECT_FALSE(s->is_connected());
        EXPECT_EQ(probe(*s).inner, nullptr);
    }
    EXPECT_TRUE(saved_bytes(built, tmp.file("a.bin")) == saved_bytes(fresh, tmp.file("b.bin")));
}

/**
 * @brief A new archive starts with the format marker and holds the statistics of the standardization: under every
 *        flag, both scaling modes, lambda2 of 0 and 0.1 and both inner solvers it loads back to the same state, the
 *        intercept included, saves to the same bytes and continues as the saver does, to the bit.
 */
TYPED_TEST(AugmentedLoadTest, NewArchiveRoundTrips) {
    using S = TypeParam;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 61);
    const TempDir tmp;
    const fs::path file = tmp.file("saved.bin");
    struct Flags {
        bool normalize, intercept, precentered;
    };
    const std::vector<Flags> flags = {{true, true, false}, {true, false, true}, {false, true, false},
                                      {false, false, false}};
    for (bool use_lars : {false, true}) {
        for (double lambda2 : {0.0, 0.1}) {
            for (TSolverScalingMode mode : {TSolverScalingMode::L2, TSolverScalingMode::ZSCORE}) {
                for (const Flags& f : flags) {
                    SCOPED_TRACE(::testing::Message() << "use_lars " << use_lars << ", lambda2 " << lambda2
                                                      << ", zscore " << (mode == TSolverScalingMode::ZSCORE)
                                                      << ", normalize " << f.normalize << ", intercept "
                                                      << f.intercept << ", precentered " << f.precentered);
                    TSolverOptions o = writer_options(use_lars);
                    o.lambda2 = lambda2;
                    o.scaling_mode = mode;
                    o.normalize = f.normalize;
                    o.intercept = f.intercept;
                    o.precentered = f.precentered;
                    Owned d(raw);
                    S saver = Aug<S>::make(d, raw, o);
                    saver.execute_step(3, true);
                    const std::string bytes = saved_bytes(saver, file);
                    EXPECT_EQ(probe(saver).format, Aug<S>::kFormat);

                    Owned d2(raw);
                    S loaded = S::load(file.string(), d2.Xm, d2.Dm);
                    expect_same(state_of(loaded), state_of(saver));
                    EXPECT_TRUE(probe(loaded).meansx == probe(saver).meansx);
                    EXPECT_TRUE(saved_bytes(loaded, tmp.file("again.bin")) == bytes);
                    // The DoF count the intercept of the centered data blocks once
                    const std::size_t iota = (f.intercept || f.precentered) ? 1U : 0U;
                    EXPECT_EQ(loaded.get_dof().front(), iota);
                    EXPECT_EQ(loaded.get_dof().back(), loaded.get_actives().size() + iota);

                    saver.execute_step(6, true);
                    loaded.execute_step(6, true);
                    expect_same(state_of(loaded), state_of(saver));
                }
            }
        }
    }
}

/** @brief An archive whose leading value is a negative marker of no known layout is refused with a message. */
TYPED_TEST(AugmentedLoadTest, UnknownArchiveFormatIsRefused) {
    using S = TypeParam;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 71);
    const TempDir tmp;
    const fs::path file = tmp.file("saved.bin");
    Owned d(raw);
    S saver = Aug<S>::make(d, raw, writer_options(false));
    saver.execute_step(2, true);
    std::string bytes = saved_bytes(saver, file);
    // PortableBinary writes one byte of endianness, then the marker as a little-endian double
    double marker = 0.0;
    std::memcpy(&marker, bytes.data() + 1, sizeof(double));
    ASSERT_EQ(marker, Aug<S>::kFormat);
    marker = -7.0;
    std::memcpy(bytes.data() + 1, &marker, sizeof(double));
    write_bytes(file, bytes);
    try {
        (void)S::load(file.string(), d.Xm, d.Dm);
        ADD_FAILURE() << "an archive of an unknown format loaded";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("unknown archive format"), std::string::npos) << e.what();
    }
    // The load into a built solver refuses it too and changes nothing
    const std::string before = saved_bytes(saver, tmp.file("before.bin"));
    EXPECT_THROW(load_in_place(saver, file), std::runtime_error);
    EXPECT_TRUE(saved_bytes(saver, tmp.file("after.bin")) == before);
}

/** @brief A file of the other augmented solver, of the same sizes, is refused by its marker and changes nothing. */
TYPED_TEST(AugmentedLoadTest, FileOfTheOtherWrapperIsRefused) {
    using S = TypeParam;
    using O = typename Aug<S>::Other;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 73);
    const TempDir tmp;
    const fs::path file = tmp.file("other.bin");
    for (double lambda2 : {0.0, 0.1}) {
        SCOPED_TRACE(::testing::Message() << "lambda2 " << lambda2);
        TSolverOptions o = writer_options(false);
        o.lambda2 = lambda2;
        {
            Owned d(raw);
            O other = Aug<O>::make(d, raw, o);
            other.execute_step(2, true);
            other.save(file.string());
        }
        Owned d(raw);
        S built = Aug<S>::make(d, raw, o);
        built.execute_step(2, true);
        try {
            (void)S::load(file.string(), d.Xm, d.Dm);
            ADD_FAILURE() << "a file of the other wrapper loaded";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("unknown archive format"), std::string::npos) << e.what();
        }
        const std::string before = saved_bytes(built, tmp.file("before.bin"));
        EXPECT_THROW(load_in_place(built, file), std::runtime_error);
        EXPECT_TRUE(saved_bytes(built, tmp.file("after.bin")) == before);
    }
}

/**
 * @brief A file of the present layout whose statistics, scaling mode or drop set do not fit its sizes is refused
 *        before the commit: the static load throws, and a load into a built solver throws and changes nothing.
 */
TYPED_TEST(AugmentedLoadTest, DamagedArchiveIsRefused) {
    using S = TypeParam;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 83);
    const TempDir tmp;
    Owned d(raw);
    S saver = Aug<S>::make(d, raw, writer_options(false));
    saver.execute_step(2, true);
    const std::string bytes = saved_bytes(saver, tmp.file("saved.bin"));
    // Without a replaced field the tampering archive writes the saved bytes
    ASSERT_TRUE(tampered_bytes(saver, "", Eigen::VectorXd()) == bytes);

    std::vector<std::pair<std::string, std::string>> damaged;
    for (const char* field : {"meansx_", "normsx_", "meansd_", "normsd_"}) {
        damaged.emplace_back(field, tampered_bytes(saver, field, Eigen::VectorXd(Eigen::VectorXd::Ones(7))));
    }
    damaged.emplace_back("scaling_mode", tampered_bytes(saver, "scaling_mode", 7));
    damaged.emplace_back("dropped_indices_",
                         tampered_bytes(saver, "dropped_indices_", std::vector<std::size_t>{16}));
    const std::string before = saved_bytes(saver, tmp.file("before.bin"));
    for (const auto& [field, damaged_bytes] : damaged) {
        SCOPED_TRACE(field);
        const fs::path file = tmp.file(field + ".bin");
        write_bytes(file, damaged_bytes);
        try {
            (void)S::load(file.string(), d.Xm, d.Dm);
            ADD_FAILURE() << "a damaged archive loaded";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(field), std::string::npos) << e.what();
        }
        EXPECT_THROW(load_in_place(saver, file), std::runtime_error);
        EXPECT_TRUE(saved_bytes(saver, tmp.file("after.bin")) == before);
    }
}

/**
 * @brief A T-IENET-Aug file whose group count M is not the largest group id + 1, or whose ids leave one out, is
 *        refused before the commit, also an M of 5e7 that would cost two vectors of that length per conversion
 *        of the statistics. The constructor never writes such a file. Nothing changes on a refusal.
 */
TEST(IENETAugLoadTest, GroupCountThatNoConstructorWritesIsRefused) {
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 85);
    const TempDir tmp;
    for (double lambda2 : {0.0, 0.1}) {
        SCOPED_TRACE(::testing::Message() << "lambda2 " << lambda2);
        TSolverOptions o = writer_options(false);
        o.lambda2 = lambda2;
        Owned d(raw);
        TSolverIENETAug saver = Aug<TSolverIENETAug>::make(d, raw, o);
        saver.execute_step(2, true);
        ASSERT_EQ(saver.get_num_groups(), 4U);
        const std::string before = saved_bytes(saver, tmp.file("before.bin"));
        Eigen::VectorXi gap(8);
        gap << 0, 0, 0, 0, 2, 2, 3, 3;
        const std::vector<std::pair<std::string, std::string>> damaged = {
            {"M 5e7", tampered_bytes(saver, "M_", std::size_t{50000000})},
            {"M 5", tampered_bytes(saver, "M_", std::size_t{5})},
            {"M 3", tampered_bytes(saver, "M_", std::size_t{3})},
            {"id 1 unused", tampered_bytes(saver, "groups_", gap)},
        };
        for (const auto& [name, bytes] : damaged) {
            SCOPED_TRACE(name);
            const fs::path file = tmp.file("damaged.bin");
            write_bytes(file, bytes);
            try {
                (void)TSolverIENETAug::load(file.string(), d.Xm, d.Dm);
                ADD_FAILURE() << "a damaged archive loaded";
            } catch (const std::runtime_error& e) {
                EXPECT_NE(std::string(e.what()).find("the groups"), std::string::npos) << e.what();
            }
            EXPECT_THROW(load_in_place(saver, file), std::runtime_error);
            EXPECT_TRUE(saved_bytes(saver, tmp.file("after.bin")) == before);
        }
    }
}

/** @brief reconnect() and the static load refuse another n, which the saved response fixes; nothing changes. */
TEST(TSolverReconnectTest, RefusesAnotherNumberOfRows) {
    const RawData raw = make_raw(40, 6, 6, 41);
    const RawData half = make_raw(20, 6, 6, 42);
    TSolverOptions reader_options;
    reader_options.normalize = false;
    reader_options.intercept = false;
    Owned d(raw);
    Owned h(half);
    TSolverLARS reader(d.Xm, d.Dm, d.ym, reader_options);
    reader.execute_step(2, true);
    TSolverLARS twin(d.Xm, d.Dm, d.ym, reader_options);
    twin.execute_step(2, true);

    EXPECT_THROW(reader.reconnect(h.Xm, h.Dm), std::invalid_argument);
    const TempDir tmp;
    const fs::path file = tmp.file("saved.bin");
    reader.save(file.string());
    EXPECT_THROW((void)TSolverLARS::load(file.string(), h.Xm, h.Dm), std::invalid_argument);

    // The refused reconnect kept the views on the own data
    reader.execute_step(4, true);
    twin.execute_step(4, true);
    expect_same(state_of(reader), state_of(twin));
}

/**
 * @brief A load into a built OMP solver replaces the cache of X_A^T y with the actives and the response: on the
 *        same X and D with another y it continues as the static load does.
 */
TEST(TSolverInPlaceLoadTest, OMPContinuesAsTheStaticLoad) {
    using trex::tsolvers::ad::linear_model::omp_based::TSolverOMP;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(60, 10, 10, 51);
    TSolverOptions reader_options;
    reader_options.normalize = false;
    reader_options.intercept = false;
    Owned d(raw);
    Eigen::VectorXd y2 = raw.y;
    for (Eigen::Index i = 0; i < y2.size(); ++i) { y2(i) = 2.0 * raw.X(i, 5) - 3.0 * raw.X(i, 7) + 0.1 * raw.y(i); }
    Eigen::Map<Eigen::VectorXd> y2m(y2.data(), y2.size());
    const TempDir tmp;
    const fs::path file = tmp.file("saved.bin");
    {
        TSolverOMP saver(d.Xm, d.Dm, y2m, reader_options);
        saver.execute_step(3, true);
        saver.save(file.string());
    }
    TSolverOMP built(d.Xm, d.Dm, d.ym, reader_options);
    built.execute_step(1, true);
    load_in_place(built, file);
    built.reconnect(d.Xm, d.Dm);
    TSolverOMP fresh = TSolverOMP::load(file.string(), d.Xm, d.Dm);
    ASSERT_GT(built.get_num_steps(), 1U);

    built.execute_step(5, true);
    fresh.execute_step(5, true);
    ASSERT_GT(built.get_num_steps(), 3U);
    EXPECT_EQ(built.get_actions(), fresh.get_actions());
    const Eigen::MatrixXd a = built.get_beta_path().dense();
    const Eigen::MatrixXd b = fresh.get_beta_path().dense();
    EXPECT_TRUE(bits(a.data(), static_cast<std::size_t>(a.size())) ==
                bits(b.data(), static_cast<std::size_t>(b.size())));
    EXPECT_TRUE(bits(built.get_rss().data(), built.get_rss().size()) ==
                bits(fresh.get_rss().data(), fresh.get_rss().size()));
}

// ========================================================================================
// The text of the tie-break engine
// ========================================================================================

namespace {

/** @brief Reader options: the solver runs on the data as given. */
TSolverOptions reader_options_of() {
    TSolverOptions o;
    o.normalize = false;
    o.intercept = false;
    return o;
}

/**
 * @brief The engine text of a saved archive with one word more (the position, as libstdc++ adds it to the text of
 *        libc++) and with one word less, the forms of another standard library.
 */
std::vector<std::string> foreign_variants(const std::string& bytes) {
    const rng_text::TextSpan at = rng_text::find_rng_text(bytes);
    if (at.offset == std::string::npos) { return {}; }
    const std::string text = bytes.substr(at.offset, at.length);
    return {rng_text::replace_rng_text(bytes, at, text + " 624"),
            rng_text::replace_rng_text(bytes, at, text.substr(0, text.rfind(' ')))};
}

/** @brief Expect a load to throw std::runtime_error whose message names the standard library. */
template <class F>
void expect_refused_as_foreign(F&& load) {
    try {
        load();
        ADD_FAILURE() << "the archive of another standard library loaded";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("standard library"), std::string::npos) << e.what();
    }
}

} // namespace

/**
 * @brief A save and load keeps the tie-break engine to the bit, also with a blank after its text, and the loaded
 *        solver continues as the saver does.
 */
TEST(TSolverRngTextTest, RoundTripKeepsTheEngine) {
    const RawData raw = make_raw(40, 6, 6, 71);
    Owned d(raw);
    TSolverLARS saver(d.Xm, d.Dm, d.ym, reader_options_of());
    saver.set_tie_seed(20261208U);
    saver.execute_step(2, true);
    const TempDir tmp;
    const fs::path file = tmp.file("saved.bin");
    saver.save(file.string());
    TSolverLARS back = TSolverLARS::load(file.string(), d.Xm, d.Dm);
    EXPECT_TRUE(back.get_rng() == saver.get_rng());

    const std::string bytes = file_bytes(file);
    const rng_text::TextSpan at = rng_text::find_rng_text(bytes);
    ASSERT_NE(at.offset, std::string::npos) << "no engine text in the archive";
    EXPECT_EQ(rng_text::word_count(bytes.substr(at.offset, at.length)), rng_text::local_word_count());
    const fs::path blank = tmp.file("blank.bin");
    write_bytes(blank, rng_text::replace_rng_text(bytes, at, bytes.substr(at.offset, at.length) + " "));
    const TSolverLARS spaced = TSolverLARS::load(blank.string(), d.Xm, d.Dm);
    EXPECT_TRUE(spaced.get_rng() == saver.get_rng());

    back.execute_step(4, true);
    saver.execute_step(4, true);
    expect_same(state_of(back), state_of(saver));
}

/**
 * @brief An engine text with one word more or one word less, the form of another standard library (libc++ writes
 *        624 words, libstdc++ 625), is refused by the static load with a message that names the standard library.
 */
TEST(TSolverRngTextTest, TextOfAnotherStandardLibraryIsRefused) {
    const RawData raw = make_raw(40, 6, 6, 72);
    Owned d(raw);
    TSolverLARS saver(d.Xm, d.Dm, d.ym, reader_options_of());
    saver.execute_step(2, true);
    const TempDir tmp;
    const fs::path file = tmp.file("saved.bin");
    saver.save(file.string());
    const std::vector<std::string> variants = foreign_variants(file_bytes(file));
    ASSERT_EQ(variants.size(), 2U) << "no engine text in the archive";
    const fs::path bad = tmp.file("bad.bin");
    for (const std::string& bytes : variants) {
        write_bytes(bad, bytes);
        expect_refused_as_foreign([&] { (void)TSolverLARS::load(bad.string(), d.Xm, d.Dm); });
    }
}

/**
 * @brief An archive whose inner engine text has the form of another standard library is refused by the static load
 *        and by the load into a built solver, which keeps its state, its buffers and its inner solver; the archive
 *        as saved loads into the same solver.
 */
TYPED_TEST(AugmentedLoadTest, EngineTextOfAnotherStandardLibraryIsRefused) {
    using S = TypeParam;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 81);
    const TempDir tmp;
    const fs::path good = tmp.file("good.bin");
    const fs::path bad = tmp.file("bad.bin");
    for (double lambda2 : {0.0, 0.1}) {
        SCOPED_TRACE(::testing::Message() << "lambda2 " << lambda2);
        TSolverOptions o = writer_options(false);
        o.lambda2 = lambda2;
        Owned ds(raw);
        S saver = Aug<S>::make(ds, raw, o);
        saver.execute_step(3, true);
        saver.save(good.string());
        const std::vector<std::string> variants = foreign_variants(file_bytes(good));
        ASSERT_EQ(variants.size(), 2U) << "no engine text in the archive";

        Owned d(raw);
        S built = Aug<S>::make(d, raw, o);
        built.execute_step(2, true);
        Owned d2(raw);
        S twin = Aug<S>::make(d2, raw, o);
        twin.execute_step(2, true);
        const Probe before = probe(built);
        const std::string archive_before = saved_bytes(built, tmp.file("before.bin"));
        for (const std::string& bytes : variants) {
            write_bytes(bad, bytes);
            expect_refused_as_foreign([&] { load_in_place(built, bad); });
            expect_refused_as_foreign([&] { (void)S::load(bad.string(), d.Xm, d.Dm); });
            const Probe after = probe(built);
            EXPECT_EQ(after.x_data, before.x_data);
            EXPECT_EQ(after.inner, before.inner);
            EXPECT_TRUE(saved_bytes(built, tmp.file("after.bin")) == archive_before);
            expect_same(state_of(built), state_of(twin));
        }

        load_in_place(built, good);
        expect_same(state_of(built), state_of(saver));
    }
}

// ========================================================================================
// Damaged files: every stored length is checked against the bytes left in the file
// ========================================================================================

namespace {

/** @brief Offset of the stored length of a vector of indices: the last place where the length and the values follow
 *         each other as 64-bit words in the byte order of this machine, or npos. */
std::size_t offset_of_length(const std::string& bytes, const std::vector<std::size_t>& values) {
    std::vector<std::uint64_t> pattern{values.size()};
    for (std::size_t v : values) { pattern.push_back(v); }
    const std::size_t width = sizeof(std::uint64_t) * pattern.size();
    std::size_t at = std::string::npos;
    for (std::size_t i = 0; i + width <= bytes.size(); ++i) {
        if (std::memcmp(bytes.data() + i, pattern.data(), width) == 0) { at = i; }
    }
    return at;
}

/** @brief The error of a static load of T-LARS from a file, or an empty string if it loads. */
std::string lars_load_error(const fs::path& file, Owned& d) {
    try {
        (void)TSolverLARS::load(file.string(), d.Xm, d.Dm);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}

}  // namespace

/**
 * @brief A stored length that the rest of the file cannot hold is refused before the allocation, and the error
 *        names the solver and the file. Before the checked archive, a length of 2^28 allocated 2 GiB before the
 *        read failed and a length of 2^40 ended the process with SIGKILL during the zero fill.
 */
TEST(TSolverDamagedFileTest, LengthBeyondTheFileIsRefusedBeforeTheAllocation) {
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 91);
    const TempDir tmp;
    Owned d(raw);
    TSolverLARS saver(d.Xm, d.Dm, d.ym);
    saver.execute_step(3, true);
    const std::string bytes = saved_bytes(saver, tmp.file("saved.bin"));
    const std::size_t at = offset_of_length(bytes, saver.get_actives());
    ASSERT_NE(at, std::string::npos);
    const fs::path file = tmp.file("damaged.bin");
    for (std::uint64_t length : {std::uint64_t{1} << 26, std::numeric_limits<std::uint64_t>::max()}) {
        SCOPED_TRACE(length);
        std::string damaged = bytes;
        std::memcpy(damaged.data() + at, &length, sizeof(length));
        write_bytes(file, damaged);
        const std::string msg = lars_load_error(file, d);
        EXPECT_NE(msg.find("TLARS: load() of '" + file.string() + "'"), std::string::npos) << msg;
        EXPECT_NE(msg.find("a length of " + std::to_string(length) + " elements exceeds"), std::string::npos)
            << msg;
    }
}

/** @brief A file starts with a marker and the class of the solver: a file of another class is refused by the
 *  static load() and by a load into a built object (the route of the R binding). A file of 1.0.3, without the
 *  head, loads as before. The class of NCGMP is the same for both of its variants. */
TEST(TSolverArchiveClassTest, AFileOfAnotherClassIsRefusedAndAFileOfAnEarlierVersionLoads) {
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 95);
    const TempDir tmp;
    Owned d(raw);
    trex::tsolvers::ad::TSolverOptions reader;
    reader.normalize = false;
    reader.intercept = false;
    TSolverLARS lars(d.Xm, d.Dm, d.ym, reader);
    lars.execute_step(3, true);
    const fs::path file = tmp.file("lars.bin");
    const std::string bytes = saved_bytes(lars, file);

    try {
        (void)TSolverLASSO::load(file.string(), d.Xm, d.Dm);
        FAIL() << "expected std::runtime_error";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find(": load(): the file holds a 'TSolverLARS' and not a 'TSolverLASSO'."),
                  std::string::npos) << e.what();
    }
    TSolverLASSO built(d.Xm, d.Dm, d.ym, reader);
    EXPECT_THROW(load_in_place(built, file), std::runtime_error);

    // The layout of 1.0.3: the byte-order mark, then the step, without the marker and the class
    std::uint64_t length = 0;
    std::memcpy(&length, bytes.data() + 9, sizeof(length));
    const std::string legacy = bytes.substr(0, 1) + bytes.substr(17 + static_cast<std::size_t>(length));
    const fs::path old_file = tmp.file("lars_1_0_3.bin");
    write_bytes(old_file, legacy);
    const TSolverLARS back = TSolverLARS::load(old_file.string(), d.Xm, d.Dm);
    EXPECT_EQ(back.get_actions(), lars.get_actions());

    trex::tsolvers::ad::TSolverOptions corrective = reader;
    corrective.ncgmp_variant = trex::tsolvers::ad::NCGMPVariant::FULLY_CORRECTIVE;
    trex::tsolvers::ad::linear_model::omp_based::TSolverNCGMP ncgmp(d.Xm, d.Dm, d.ym, corrective);
    ncgmp.execute_step(3, true);
    const fs::path ncgmp_file = tmp.file("ncgmp.bin");
    ncgmp.save(ncgmp_file.string());
    const auto ncgmp_back =
        trex::tsolvers::ad::linear_model::omp_based::TSolverNCGMP::load(ncgmp_file.string(), d.Xm, d.Dm);
    EXPECT_EQ(ncgmp_back.get_actions(), ncgmp.get_actions());
    EXPECT_EQ(ncgmp_back.solver_type_to_string(), "TNCGMP_FullyCorrective");
}

/** @brief A file cut anywhere, the empty file included, is refused with the solver and the file named. */
TEST(TSolverDamagedFileTest, TruncatedFileNamesTheSolverAndTheFile) {
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 92);
    const TempDir tmp;
    Owned d(raw);
    TSolverLARS saver(d.Xm, d.Dm, d.ym);
    saver.execute_step(3, true);
    const std::string bytes = saved_bytes(saver, tmp.file("saved.bin"));
    const fs::path file = tmp.file("cut.bin");
    for (std::size_t keep : {std::size_t{0}, std::size_t{1}, bytes.size() / 3, bytes.size() / 2, bytes.size() - 1}) {
        SCOPED_TRACE(keep);
        write_bytes(file, bytes.substr(0, keep));
        const std::string msg = lars_load_error(file, d);
        EXPECT_NE(msg.find("TLARS: load() of '" + file.string() + "': the file is damaged or is no file of this kind"),
                  std::string::npos) << msg;
    }
}

/** @brief A first byte that is no byte-order mark of the portable binary format (0 or 1) is refused. */
TEST(TSolverDamagedFileTest, FirstByteOtherThanTheByteOrderMarkIsRefused) {
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 93);
    const TempDir tmp;
    Owned d(raw);
    TSolverLARS saver(d.Xm, d.Dm, d.ym);
    saver.execute_step(2, true);
    std::string damaged = saved_bytes(saver, tmp.file("saved.bin"));
    ASSERT_LE(static_cast<unsigned char>(damaged[0]), 1u);
    damaged[0] = static_cast<char>(7);
    const fs::path file = tmp.file("mark.bin");
    write_bytes(file, damaged);
    const std::string msg = lars_load_error(file, d);
    EXPECT_NE(msg.find("TLARS: load() of '" + file.string() + "'"), std::string::npos) << msg;
    EXPECT_NE(msg.find("byte-order mark"), std::string::npos) << msg;
}

/** @brief The two augmented solvers refuse a cut file with their name and the file, at their own static load. */
TYPED_TEST(AugmentedLoadTest, TruncatedFileNamesTheSolverAndTheFile) {
    using S = TypeParam;
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    const RawData raw = make_raw(40, 8, 8, 94);
    const TempDir tmp;
    Owned d(raw);
    S saver = Aug<S>::make(d, raw, writer_options(false));
    saver.execute_step(2, true);
    const std::string bytes = saved_bytes(saver, tmp.file("saved.bin"));
    const fs::path file = tmp.file("cut.bin");
    for (std::size_t keep : {std::size_t{0}, bytes.size() / 2, bytes.size() - 1}) {
        SCOPED_TRACE(keep);
        write_bytes(file, bytes.substr(0, keep));
        try {
            (void)S::load(file.string(), d.Xm, d.Dm);
            ADD_FAILURE() << "a cut file loaded";
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find(saver.solver_type_to_string() + ": load() of '" + file.string() + "'"),
                      std::string::npos) << msg;
            EXPECT_NE(msg.find("the file is damaged"), std::string::npos) << msg;
        }
    }
}

// ========================================================================================
} /* End of namespace trex::test::tsolvers::ad::linear_model */
