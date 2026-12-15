// ========================================================================================
// test_tsolvers_enet_quartet.cpp
// ========================================================================================
/**
 * @file test_tsolvers_enet_quartet.cpp
 *
 * @brief Equivalence harness of the elastic-net quartet: each augmented solver against its
 *        pathwise twin, P1 = (TSolverENET, TSolverENETAug), P2 = (TSolverIENET, TSolverIENETAug).
 *
 * @details Data: n = 60, p = L = 20, and "_hd" with n = 30, p = 20, L = 40 (p + L > n). Cases:
 *  A pre-normalized data with the flags of the selectors (normalize = intercept = false,
 *  precentered = true), B raw data with the default flags, Cs the inputs and flags of T-Rex+GVS,
 *  Ds case A with the tolerance 1e-6 of the base selector, Lars case A with a T-LARS inner solver,
 *  F raw data under the other flag combinations. Each runs with lambda2 in {0, 0.1, 1} to T = 3,
 *  T = 8 and the full path, from T = 2 to 4, over T = 1, ..., L, and saved at T = 2, loaded and
 *  continued. A check gives EQUAL, DIFF, NA (a getter is absent) or OFF (nothing to compare);
 *  a cell whose status differs from kKnownCells fails, unless kKnownCells gives ANY (rounding
 *  decides). The path twin fills its rank bound at some step, n - i + M_A in the IEN pair at
 *  lambda2 > 0 (i the intercept_dof, M_A the groups with an active member) and n - i at
 *  lambda2 = 0. The step count, the actions, the active and dummy sets, the drops and the DoF are
 *  compared up to that step. The coefficient values and the statistics computed from them are
 *  compared up to the step before, because at the bound rounding decides between a drop and no
 *  drop and the values there are rounding noise. TREX_QUARTET_VERBOSE=1 prints each cell as
 *  `QUARTET|pair|case|scaling|lambda2|y|run|check|STATUS(detail)`. Scales are never converted:
 *  where a getter of one twin is on another scale, the detail gives the observed ratio. The knots
 *  of get_lambda() compare at lambda_tol(tol). Further tests pin the lambda length of every solver,
 *  the archives of the released layout under cpp/tests/data/enet_quartet (T-ENET and the two
 *  augmented solvers, which migrate on load) and the drop set of the augmented solvers. The archives
 *  load through a copy whose engine text has the form of the local standard library (local_archive()).
 *  RSS, R2 and Cp of both twins count the data rows, and Cp takes the rule of the base class.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

// Eigen includes
#include <Eigen/Dense>
#include <Eigen/Sparse>

// cereal includes
#include <cereal/archives/portable_binary.hpp>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_tiknet.hpp>

// utils includes
#include <utils/fp_classify/fp_classify.hpp>
#include <utils/logging/logger.hpp>

// test helpers
#include "rng_archive_text.hpp"

// ========================================================================================

// Embed into test namespace
namespace trex::test::tsolvers::ad::enet_quartet {

using namespace trex::tsolvers::ad::linear_model::lars_based;
using trex::tsolvers::ad::TSolverOptions;
using trex::tsolvers::ad::TSolverScalingMode;
namespace rng_text = trex::test::tsolvers::ad::rng_text;

namespace {

// ========================================================================================
// Data
// ========================================================================================

/** @brief Relative tolerance of every numeric comparison but the lambda knots. */
constexpr double kTol = 1e-9;

/** @brief Tolerance of a data-row RSS (relative to the first) and R2 of an archive, computed by the test from the
 *  recorded inner RSS and the penalty rows of its coefficients; the two sides round apart. */
constexpr double kStatTol = 1e-12;

/** @brief Tolerance of a lambda knot relative to lambda[0] at the solver tolerance machine epsilon. */
constexpr double kLambdaTol = 1e-12;

/** @brief Band of a lambda knot per unit of the solver tolerance: a tied entry moves a knot by O(tol). */
constexpr double kLambdaBand = 10.0;

/**
 * @brief Tolerance of a lambda knot relative to lambda[0] for a solver tolerance. Every knot is compared on the
 *        scale of lambda[0], which is the absolute floor of the terminal entries near zero.
 */
double lambda_tol(double tol) { return std::max(kLambdaTol, kLambdaBand * tol); }

/** @brief Whether every cell prints its line (TREX_QUARTET_VERBOSE=1). */
bool verbose() {
    static const bool on = [] {
        const char* v = std::getenv("TREX_QUARTET_VERBOSE");
        return v != nullptr && *v == '1';
    }();
    return on;
}

/**
 * @brief Normal draws by splitmix64 and Box-Muller. The integer stream is the same on every platform, the draws
 *        pass through std::log, std::sin and std::cos of the platform's math library and may differ in the last bit.
 */
class PortableNormal {
public:
    /** @brief Start the stream at a seed. */
    explicit PortableNormal(std::uint64_t seed) : state_(seed) {}

    /** @brief One standard normal draw. */
    double draw() {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        const double u1 = uniform();
        const double u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double t = 6.283185307179586 * u2;
        spare_ = r * std::sin(t);
        has_spare_ = true;
        return r * std::cos(t);
    }

private:
    /** @brief Next 64-bit word of splitmix64. */
    std::uint64_t next() {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    /** @brief Uniform draw in the open interval (0, 1). */
    double uniform() { return (static_cast<double>(next() >> 11) + 0.5) * 0x1.0p-53; }

    std::uint64_t state_;
    bool has_spare_{false};
    double spare_{0.0};
};

/** @brief Raw data of the harness: p = 20 in five groups of four, L = w p dummies in w layers. */
struct QuartetData {
    std::string suffix;
    Eigen::Index n{0}, p{20}, L{0};
    Eigen::MatrixXd X_raw, D_raw;
    Eigen::VectorXd y_raw;
    Eigen::VectorXi groups;
};

/** @brief Spread of the raw dummy column j. */
double dummy_sd(Eigen::Index j) { return 1.0 + 0.15 * static_cast<double>(j); }

/** @brief Columns with unequal means far from zero and unequal spreads; y with a mean near 29. */
QuartetData make_data(Eigen::Index n, Eigen::Index L, std::uint64_t seed, const std::string& suffix) {
    QuartetData q;
    q.suffix = suffix;
    q.n = n;
    q.L = L;
    PortableNormal rng(seed);
    q.X_raw.resize(q.n, q.p);
    q.D_raw.resize(q.n, q.L);
    q.y_raw.resize(q.n);
    for (Eigen::Index j = 0; j < q.p; ++j) {
        const auto dj = static_cast<double>(j);
        for (Eigen::Index i = 0; i < q.n; ++i) {
            q.X_raw(i, j) = 5.0 + 0.5 * dj + (0.5 + 0.2 * dj) * rng.draw();
        }
    }
    for (Eigen::Index j = 0; j < q.L; ++j) {
        const auto dj = static_cast<double>(j);
        for (Eigen::Index i = 0; i < q.n; ++i) {
            q.D_raw(i, j) = -3.0 + 0.3 * dj + dummy_sd(j) * rng.draw();
        }
    }
    Eigen::VectorXd beta = Eigen::VectorXd::Zero(q.p);
    beta(0) = 2.0;
    beta(5) = -1.5;
    beta(10) = 1.0;
    beta(15) = 0.8;
    for (Eigen::Index i = 0; i < q.n; ++i) {
        q.y_raw(i) = 10.0 + q.X_raw.row(i).dot(beta) + rng.draw();
    }
    q.groups.resize(q.p);
    for (Eigen::Index j = 0; j < q.p; ++j) { q.groups(j) = static_cast<int>(j / 4); }
    return q;
}

/** @brief The data set with n > p + L: n = 60, L = p. */
const QuartetData& low_dim() {
    static const QuartetData q = make_data(60, 20, 20261207ULL, "");
    return q;
}

/** @brief The data set with p + L > n and two dummy layers: n = 30, L = 2 p. */
const QuartetData& high_dim() {
    static const QuartetData q = make_data(30, 40, 20261208ULL, "_hd");
    return q;
}

/** @brief Center each column, then divide it by its L2 norm (or by its sample SD under ZSCORE). */
Eigen::MatrixXd standardize(const Eigen::MatrixXd& A, bool scale, TSolverScalingMode mode) {
    Eigen::MatrixXd B = A;
    const double sd_factor = (mode == TSolverScalingMode::ZSCORE)
        ? std::sqrt(static_cast<double>(A.rows() - 1)) : 1.0;
    for (Eigen::Index j = 0; j < B.cols(); ++j) {
        B.col(j).array() -= B.col(j).mean();
        if (scale) { B.col(j) /= B.col(j).norm() / sd_factor; }
    }
    return B;
}

/**
 * @brief Center (intercept) and scale (normalize) the columns as the shared routine of the solvers does on columns
 *        that are not degenerate; a degenerate column keeps scale 1 here (the harness data have none).
 */
Eigen::MatrixXd standardize_by_flags(const Eigen::MatrixXd& A, const TSolverOptions& o) {
    Eigen::MatrixXd B = A;
    if (!o.intercept && !o.normalize) { return B; }
    const double sd_factor = (o.scaling_mode == TSolverScalingMode::ZSCORE && B.rows() > 1)
        ? std::sqrt(static_cast<double>(B.rows() - 1)) : 1.0;
    for (Eigen::Index j = 0; j < B.cols(); ++j) {
        if (o.intercept) { B.col(j).array() -= B.col(j).mean(); }
        if (!o.normalize) { continue; }
        double scale_j = B.col(j).norm() / sd_factor;
        if (scale_j < o.tol) { scale_j = 1.0; }
        B.col(j) /= scale_j;
    }
    return B;
}

/** @brief Owned copies of X, D and y with views on them; a writer transforms only its own copies. */
struct Owned {
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;
    Eigen::Map<Eigen::MatrixXd> Xm, Dm;
    Eigen::Map<Eigen::VectorXd> ym;

    /** @brief Copy the inputs and view the copies. */
    Owned(const Eigen::MatrixXd& X0, const Eigen::MatrixXd& D0, const Eigen::VectorXd& y0)
        : X(X0), D(D0), y(y0), Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols()),
          ym(y.data(), y.size()) {}
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
};

/** @brief Folder of one test with a random name under the temp folder, removed at the end. */
class PrivateTempDir {
public:
    /** @brief Create the folder. */
    PrivateTempDir() {
        std::random_device rd;
        dir_ = std::filesystem::temp_directory_path() /
               ("trex_enet_quartet_" + std::to_string(rd()) + "_" + std::to_string(rd()));
        std::filesystem::create_directory(dir_);
    }

    /** @brief Remove the folder and its files. */
    ~PrivateTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    PrivateTempDir(const PrivateTempDir&) = delete;
    PrivateTempDir& operator=(const PrivateTempDir&) = delete;

    /** @brief Path of a file in the folder. */
    std::filesystem::path file(const std::string& name) const { return dir_ / name; }

private:
    std::filesystem::path dir_;
};

// ========================================================================================
// Cases
// ========================================================================================

/** @brief Kinds of input cases. */
enum class CaseKind { A, B, Cs, Ds, Lars, F };

/** @brief One case of the matrix: kind, data set, scaling mode, y, and the flags of case F. */
struct CaseSpec {
    CaseKind kind;
    bool high_dim;
    TSolverScalingMode scaling;
    bool y_centered;
    bool normalize{false};
    bool intercept{false};
    bool precentered{true};
};

/** @brief Name of a case in the cell lines, "_hd" for the high-dimensional data set. */
std::string case_name(const CaseSpec& cs) {
    std::string s;
    switch (cs.kind) {
        case CaseKind::A: s = "A"; break;
        case CaseKind::B: s = "B"; break;
        case CaseKind::Cs: s = "Cs"; break;
        case CaseKind::Ds: s = "Ds"; break;
        case CaseKind::Lars: s = "Lars"; break;
        case CaseKind::F:
            s = std::string("F-n") + (cs.normalize ? "1" : "0") + "i" + (cs.intercept ? "1" : "0") + "p" +
                (cs.precentered ? "1" : "0");
            break;
    }
    return s + (cs.high_dim ? "_hd" : "");
}

/** @brief Inputs of one solver: the matrices it gets its own copies of. */
struct Inputs {
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;
};

/** @brief Inputs of both solvers of a pair; they differ only for TSolverIENETAug in case Cs. */
struct PairInputs {
    Inputs path, aug;
};

/** @brief The matrices of a case: standardized in A, Ds and Lars, raw in B and F, GVS-like in Cs. */
PairInputs make_inputs(const QuartetData& q, const CaseSpec& cs, bool aug_takes_raw_dummies) {
    Inputs in;
    const Eigen::VectorXd y_c = (q.y_raw.array() - q.y_raw.mean()).matrix();
    in.y = cs.y_centered ? y_c : q.y_raw;
    switch (cs.kind) {
        case CaseKind::B:
        case CaseKind::F:
            in.X = q.X_raw;
            in.D = q.D_raw;
            return PairInputs{in, in};
        case CaseKind::Cs: {
            in.X = standardize(q.X_raw, true, cs.scaling);
            // Dummy entries of variance 1/(n-1) under L2 and 1 under z-score, the diagonal of X'X/(n-1)
            const double s = (cs.scaling == TSolverScalingMode::ZSCORE)
                ? 1.0 : std::sqrt(static_cast<double>(q.n - 1));
            Eigen::MatrixXd draw = q.D_raw;
            for (Eigen::Index j = 0; j < q.L; ++j) { draw.col(j) /= dummy_sd(j) * s; }
            // Center only, in the arithmetic of T-Rex+GVS
            in.D = draw;
            in.D.rowwise() -= in.D.colwise().mean();
            Inputs aug = in;
            if (aug_takes_raw_dummies) { aug.D = draw; }
            return PairInputs{in, aug};
        }
        case CaseKind::A:
        case CaseKind::Ds:
        case CaseKind::Lars:
            break;
    }
    in.X = standardize(q.X_raw, true, cs.scaling);
    in.D = standardize(q.D_raw, true, cs.scaling);
    return PairInputs{in, in};
}

/** @brief lambda2 of a case: T-Rex+GVS takes a fixed lambda2 times n - 1 under z-score. */
double effective_lambda2(const CaseSpec& cs, const QuartetData& q, double lambda2) {
    if (cs.kind == CaseKind::Cs && cs.scaling == TSolverScalingMode::ZSCORE) {
        return lambda2 * static_cast<double>(q.n - 1);
    }
    return lambda2;
}

/** @brief Flags of a case; `gvs_intercept` sets intercept = true in Cs, as T-Rex+GVS does for TSolverIENETAug. */
TSolverOptions case_options(const CaseSpec& cs, double lambda2, bool gvs_intercept) {
    TSolverOptions o;
    o.lambda2 = lambda2;
    o.scaling_mode = cs.scaling;
    switch (cs.kind) {
        case CaseKind::B:
            o.normalize = true;
            o.intercept = true;
            o.precentered = false;
            break;
        case CaseKind::F:
            o.normalize = cs.normalize;
            o.intercept = cs.intercept;
            o.precentered = cs.precentered;
            break;
        case CaseKind::A:
        case CaseKind::Cs:
        case CaseKind::Ds:
        case CaseKind::Lars:
            o.normalize = false;
            o.intercept = (cs.kind == CaseKind::Cs) && gvs_intercept;
            o.precentered = true;
            break;
    }
    if (cs.kind == CaseKind::Ds) { o.tol = 1e-6; }
    if (cs.kind == CaseKind::Lars) { o.tenet_aug_use_lars = true; }
    return o;
}

// ========================================================================================
// Runs and snapshots
// ========================================================================================

/** @brief Kinds of runs; T4 is the straight baseline of the continued and loaded runs. */
enum class RunKind { T3, T4, T8, FULL, CONT, LOAD, LOADINTO, SPLIT };

/** @brief Name of a run kind in the cell lines. */
std::string run_name(RunKind kind) {
    switch (kind) {
        case RunKind::T3: return "T3";
        case RunKind::T4: return "T4";
        case RunKind::T8: return "T8";
        case RunKind::FULL: return "full";
        case RunKind::CONT: return "cont2to4";
        case RunKind::LOAD: return "load2to4";
        case RunKind::LOADINTO: return "loadinto2to4";
        case RunKind::SPLIT: return "split1toL";
    }
    return "?";
}

/** @brief Solver-agnostic record of a solver state. */
struct Snapshot {
    std::size_t num_steps{0};
    std::vector<std::vector<int>> actions;
    std::vector<std::size_t> actives_sorted;
    std::size_t active_dummies{0};
    std::vector<std::size_t> dummies_per_step;
    std::size_t lasso_drops{0}, rejections{0}, num_dropped{0};
    std::vector<std::size_t> dropped_sorted;
    Eigen::MatrixXd path;
    Eigen::VectorXd beta_last;
    std::vector<double> intercepts, rss, r2, cp;
    std::vector<std::size_t> dof;
    Eigen::VectorXd residuals;
    bool residuals_in_cut{true};  // false once a cut ends before the last step, whose residual it is
    bool has_lambda{false};
    std::vector<double> lambda;
    bool has_alpha{false};
    double alpha{0.0};
};

/** @brief Count the negative actions as collinear rejections (the variable is dropped) or LASSO drops. */
void count_drops(Snapshot& o) {
    o.lasso_drops = 0;
    o.rejections = 0;
    for (const std::vector<int>& step : o.actions) {
        for (int a : step) {
            if (a >= 0) { continue; }
            const auto j = static_cast<std::size_t>(-a - 1);
            if (std::binary_search(o.dropped_sorted.begin(), o.dropped_sorted.end(), j)) {
                ++o.rejections;
            } else {
                ++o.lasso_drops;
            }
        }
    }
}

/** @brief Record every compared getter; get_lambda() and get_alpha() only where the class has them. */
template <class S>
Snapshot take_snapshot(const S& s, const QuartetData& q) {
    Snapshot o;
    o.num_steps = s.get_num_steps();
    o.actions = s.get_actions();
    o.actives_sorted = s.get_actives();
    std::sort(o.actives_sorted.begin(), o.actives_sorted.end());
    o.active_dummies = s.get_active_dummy_indices().size();
    o.path = s.get_beta_path().dense();
    for (Eigen::Index c = 0; c < o.path.cols(); ++c) {
        std::size_t cnt = 0;
        for (Eigen::Index r = q.p; r < o.path.rows(); ++r) {
            if (o.path(r, c) != 0.0) { ++cnt; }
        }
        o.dummies_per_step.push_back(cnt);
    }
    // A negative action is a collinear rejection when its variable is listed as dropped
    o.dropped_sorted = s.get_dropped_indices();
    std::sort(o.dropped_sorted.begin(), o.dropped_sorted.end());
    o.num_dropped = o.dropped_sorted.size();
    count_drops(o);
    o.beta_last = s.get_beta(-1);
    for (std::size_t k = 0; k <= o.num_steps; ++k) {
        o.intercepts.push_back(s.get_intercept(static_cast<int>(k)));
    }
    o.rss = s.get_rss();
    o.r2 = s.get_r2();
    o.dof = s.get_dof();
    o.cp = s.get_cp();
    o.residuals = s.get_residuals();
    if constexpr (requires { s.get_lambda(); }) {
        o.has_lambda = true;
        o.lambda = s.get_lambda();
    }
    if constexpr (requires { s.get_alpha(); }) {
        o.has_alpha = true;
        o.alpha = s.get_alpha();
    }
    return o;
}

/** @brief Drive a solver through the T-stops of a run kind; returns the step count after each call. */
template <class S>
std::vector<std::size_t> drive(S& s, RunKind kind, Eigen::Index num_dummies) {
    std::vector<std::size_t> steps;
    const auto call = [&](std::size_t T_stop, bool early_stop) {
        s.execute_step(T_stop, early_stop);
        steps.push_back(s.get_num_steps());
    };
    switch (kind) {
        case RunKind::T3: call(3, true); break;
        case RunKind::T4: call(4, true); break;
        case RunKind::T8: call(8, true); break;
        case RunKind::FULL: call(0, false); break;
        case RunKind::CONT:
        case RunKind::LOAD:
        case RunKind::LOADINTO:
            call(2, true);
            call(4, true);
            break;
        case RunKind::SPLIT:
            for (Eigen::Index t = 1; t <= num_dummies; ++t) { call(static_cast<std::size_t>(t), true); }
            call(0, false);
            break;
    }
    return steps;
}

/** @brief Result of one run: the final state, the saver and the loaded state, the steps per call. */
struct RunResult {
    Snapshot fin;
    Snapshot saver;
    Snapshot loaded;
    std::vector<std::size_t> steps;
    bool refused{false};
};

/** @brief Run one solver of a pair on its own copies of the inputs. */
template <class Pair, class S>
RunResult run_one(const QuartetData& q, const Inputs& in, const TSolverOptions& o, RunKind kind,
                  const std::filesystem::path& file) {
    RunResult r;
    Owned d(in.X, in.D, in.y);
    S s = Pair::template make<S>(d, q, o);
    if (kind != RunKind::LOAD && kind != RunKind::LOADINTO) {
        r.steps = drive(s, kind, q.L);
        r.fin = take_snapshot(s, q);
        return r;
    }
    // The saver stays alive and unrestored: a loaded solver reads X and D in their saved state
    s.execute_step(2, true);
    r.saver = take_snapshot(s, q);
    s.save(file.string());
    if (kind == RunKind::LOAD) {
        S loaded = S::load(file.string(), d.Xm, d.Dm);
        r.loaded = take_snapshot(loaded, q);
        loaded.execute_step(4, true);
        r.fin = take_snapshot(loaded, q);
    } else {
        // The load of the R binding: a solver built on the same data takes the state in place
        Owned d2(in.X, in.D, in.y);
        S t = Pair::template make<S>(d2, q, o);
        if (t.holds_preprocessed()) {
            const S saved = S::load(file.string(), d2.Xm, d2.Dm);
            r.refused = !t.is_preprocessed_like(saved);
        }
        if (!r.refused) {
            std::ifstream is(file, std::ios::binary);
            cereal::PortableBinaryInputArchive archive(is);
            archive(t);
            t.reconnect(d2.Xm, d2.Dm);
        }
        r.loaded = take_snapshot(t, q);
        t.execute_step(4, true);
        r.fin = take_snapshot(t, q);
    }
    std::filesystem::remove(file);
    return r;
}

/** @brief A hand-built inner solver on an augmented system, with its levels of max |x_j' r|. */
struct InnerReference {
    Snapshot snap;
    double cmax0{0.0};
    double level{0.0};
};

/** @brief Run an inner solver: cmax0 before the first step, the level over the actives after the last. */
template <class S>
void run_inner(S& s, const Owned& d, RunKind kind, const QuartetData& q, InnerReference& ref) {
    const Eigen::Index p = d.X.cols();
    const auto corr = [&](std::size_t j, const Eigen::VectorXd& r) {
        const auto jj = static_cast<Eigen::Index>(j);
        return std::abs(jj < p ? d.X.col(jj).dot(r) : d.D.col(jj - p).dot(r));
    };
    const auto cols = static_cast<std::size_t>(d.X.cols() + d.D.cols());
    // X and D hold the internal data of the reader
    const Eigen::VectorXd r0 = s.get_residuals();
    for (std::size_t j = 0; j < cols; ++j) { ref.cmax0 = std::max(ref.cmax0, corr(j, r0)); }
    drive(s, kind, q.L);
    ref.snap = take_snapshot(s, q);
    const Eigen::VectorXd r = s.get_residuals();
    const std::vector<std::size_t>& act = s.get_actives();
    if (act.empty()) {
        for (std::size_t j = 0; j < cols; ++j) { ref.level = std::max(ref.level, corr(j, r)); }
    } else {
        for (std::size_t j : act) { ref.level = std::max(ref.level, corr(j, r)); }
    }
}

/** @brief A TSolverLASSO on a hand-built system. */
InnerReference run_reference(const Eigen::MatrixXd& Xa, const Eigen::MatrixXd& Da, const Eigen::VectorXd& ya,
                             const TSolverOptions& io, RunKind kind, const QuartetData& q) {
    Owned d(Xa, Da, ya);
    InnerReference ref;
    TSolverLASSO s(d.Xm, d.Dm, d.ym, io);
    run_inner(s, d, kind, q, ref);
    return ref;
}

/**
 * @brief Inner options: a reader on the system of the standardized copies at every lambda2, with precentered set
 *        when the data blocks are centered (intercept or precentered), so that it counts the intercept itself.
 */
TSolverOptions inner_options(const TSolverOptions& ao) {
    TSolverOptions io;
    io.tol = ao.tol;
    io.tie_seed = ao.tie_seed;
    io.scaling_mode = ao.scaling_mode;
    io.normalize = false;
    io.intercept = false;
    io.precentered = ao.intercept || ao.precentered;
    return io;
}

/** @brief The response as the augmented solvers center it: minus its mean under intercept. */
Eigen::VectorXd center_by_flags(const Eigen::VectorXd& y, const TSolverOptions& o) {
    Eigen::VectorXd c = y;
    if (o.intercept) { c.array() -= c.mean(); }
    return c;
}

// ========================================================================================
// Pairs
// ========================================================================================

/** @brief P1: the native LARS-EN path and its augmented-LASSO wrapper. */
struct PairEN {
    static constexpr const char* kName = "P1";
    static constexpr bool kAugInterceptInGvs = false;
    static constexpr bool kAugTakesRawDummies = false;
    static constexpr bool kAlpha = true;
    static constexpr double kArchiveFormat = -1.0;
    using Path = TSolverENET;
    using Aug = TSolverENETAug;

    /** @brief Build a solver of the pair on owned copies. */
    template <class S>
    static S make(Owned& d, const QuartetData&, const TSolverOptions& o) {
        return S(d.Xm, d.Dm, d.ym, o);
    }

    /** @brief Factor between a knot of the inner augmented problem and the reported lambda: T-ENET reports the knot. */
    static double lambda_factor(double) { return 1.0; }

    /**
     * @brief Inner T-LASSO on d2 [X; d1 I; 0], d2 [D; 0; d1 I], [y; 0], with X, D and y centered and scaled by
     *        the flags first; at lambda2 = 0 on the standardized X, D and y alone.
     */
    static InnerReference augmented(const QuartetData& q, const Inputs& in, const TSolverOptions& ao, RunKind kind) {
        const TSolverOptions io = inner_options(ao);
        const Eigen::MatrixXd X_int = standardize_by_flags(in.X, ao);
        const Eigen::MatrixXd D_int = standardize_by_flags(in.D, ao);
        const Eigen::VectorXd y_int = center_by_flags(in.y, ao);
        if (ao.lambda2 == 0.0) { return run_reference(X_int, D_int, y_int, io, kind, q); }
        const double d1 = std::sqrt(ao.lambda2);
        const double d2 = 1.0 / std::sqrt(1.0 + ao.lambda2);
        const Eigen::Index n = q.n, p = q.p, L = q.L;
        Eigen::MatrixXd Xa = Eigen::MatrixXd::Zero(n + p + L, p);
        Xa.topRows(n) = d2 * X_int;
        for (Eigen::Index j = 0; j < p; ++j) { Xa(n + j, j) = d2 * d1; }
        Eigen::MatrixXd Da = Eigen::MatrixXd::Zero(n + p + L, L);
        Da.topRows(n) = d2 * D_int;
        for (Eigen::Index j = 0; j < L; ++j) { Da(n + p + j, j) = d2 * d1; }
        Eigen::VectorXd ya = Eigen::VectorXd::Zero(n + p + L);
        ya.head(n) = y_int;
        return run_reference(Xa, Da, ya, io, kind, q);
    }

    /** @brief Ridge part of the augmented RSS: lambda2 ||beta_naive||^2 with beta_naive = d2^2 beta. */
    static double penalty(const QuartetData&, const Eigen::VectorXd& beta, double lambda2) {
        const double d2sq = 1.0 / (1.0 + lambda2);
        return lambda2 * (d2sq * d2sq) * beta.squaredNorm();
    }

    /** @brief Bound of |A| of TSolverENET: every column for lambda2 > 0, else n - intercept_dof. */
    static std::size_t path_bound(const QuartetData& q, const TSolverOptions& o, std::size_t num_dropped) {
        const auto cols = static_cast<std::size_t>(q.p + q.L) - num_dropped;
        if (o.lambda2 > 0.0) { return cols; }
        const auto eff = static_cast<std::size_t>(q.n) - ((o.intercept || o.precentered) ? 1U : 0U);
        return std::min(cols, eff);
    }

    /** @brief Rank bound of |A| at a step: n - intercept_dof at lambda2 = 0, none (0) for lambda2 > 0 (full rank). */
    static std::size_t rank_bound(const QuartetData& q, const TSolverOptions& o, const Eigen::VectorXd&) {
        if (o.lambda2 > 0.0) { return 0; }
        return static_cast<std::size_t>(q.n) - ((o.intercept || o.precentered) ? 1U : 0U);
    }
};

/** @brief P2: the native LARS-IEN path and its row-augmented wrapper. */
struct PairIEN {
    static constexpr const char* kName = "P2";
    static constexpr bool kAugInterceptInGvs = true;
    static constexpr bool kAugTakesRawDummies = true;
    static constexpr bool kAlpha = false;
    static constexpr double kArchiveFormat = -2.0;
    using Path = TSolverIENET;
    using Aug = TSolverIENETAug;

    /** @brief Build a solver of the pair on owned copies. */
    template <class S>
    static S make(Owned& d, const QuartetData& q, const TSolverOptions& o) {
        return S(d.Xm, d.Dm, d.ym, q.groups, o);
    }

    /** @brief Factor between a knot of the inner augmented problem and the reported lambda: no global factor. */
    static double lambda_factor(double) { return 1.0; }

    /** @brief Number of groups M. */
    static Eigen::Index num_groups(const QuartetData& q) { return q.groups.maxCoeff() + 1; }

    /**
     * @brief Inner T-LASSO on [X_s; B], [D_s; B ... B], [y_c; 0] as built by TSolverIENETAug; at lambda2 = 0 on
     *        the standardized X, D and y alone.
     */
    static InnerReference augmented(const QuartetData& q, const Inputs& in, const TSolverOptions& ao, RunKind kind) {
        const TSolverOptions io = inner_options(ao);
        if (ao.lambda2 == 0.0) {
            return run_reference(standardize_by_flags(in.X, ao), standardize_by_flags(in.D, ao),
                                 center_by_flags(in.y, ao), io, kind, q);
        }
        const Eigen::Index n = q.n, p = q.p, L = q.L;
        const Eigen::Index M = num_groups(q);
        Eigen::VectorXd sizes = Eigen::VectorXd::Zero(M);
        for (Eigen::Index j = 0; j < p; ++j) { sizes(q.groups(j)) += 1.0; }
        Eigen::MatrixXd B = Eigen::MatrixXd::Zero(M, p);
        for (Eigen::Index j = 0; j < p; ++j) {
            B(q.groups(j), j) = std::sqrt(ao.lambda2) / std::sqrt(sizes(q.groups(j)));
        }
        Eigen::MatrixXd Xa(n + M, p);
        Xa.topRows(n) = standardize_by_flags(in.X, ao);
        Xa.bottomRows(M) = B;
        Eigen::MatrixXd Da(n + M, L);
        Da.topRows(n) = standardize_by_flags(in.D, ao);
        for (Eigen::Index layer = 0; layer < L / p; ++layer) { Da.block(n, layer * p, M, p) = B; }
        Eigen::VectorXd ya = Eigen::VectorXd::Zero(n + M);
        ya.head(n) = center_by_flags(in.y, ao);
        return run_reference(Xa, Da, ya, io, kind, q);
    }

    /** @brief Group-ridge part of the augmented RSS: lambda2 sum_m sigma_m^2 / p_m, over every dummy layer. */
    static double penalty(const QuartetData& q, const Eigen::VectorXd& beta, double lambda2) {
        const Eigen::Index M = num_groups(q);
        Eigen::VectorXd sigma = Eigen::VectorXd::Zero(M), sizes = Eigen::VectorXd::Zero(M);
        for (Eigen::Index j = 0; j < q.p; ++j) {
            sigma(q.groups(j)) += beta(j);
            sizes(q.groups(j)) += 1.0;
        }
        for (Eigen::Index l = 0; l < q.L; ++l) { sigma(q.groups(l % q.p)) += beta(q.p + l); }
        return lambda2 * (sigma.array().square() / sizes.array()).sum();
    }

    /** @brief Bound of |A| of TSolverIENET: n - intercept_dof, plus M for lambda2 > 0. */
    static std::size_t path_bound(const QuartetData& q, const TSolverOptions& o, std::size_t num_dropped) {
        const auto cols = static_cast<std::size_t>(q.p + q.L) - num_dropped;
        auto eff = static_cast<std::size_t>(q.n) - ((o.intercept || o.precentered) ? 1U : 0U);
        if (o.lambda2 > 0.0) { eff += static_cast<std::size_t>(num_groups(q)); }
        return std::min(cols, eff);
    }

    /**
     * @brief Local rank bound of |A| at a step with the coefficients beta: n - intercept_dof, plus the number of
     *        groups with a nonzero member for lambda2 > 0 (dummy t in the group of variable t mod p).
     */
    static std::size_t rank_bound(const QuartetData& q, const TSolverOptions& o, const Eigen::VectorXd& beta) {
        auto eff = static_cast<std::size_t>(q.n) - ((o.intercept || o.precentered) ? 1U : 0U);
        if (o.lambda2 == 0.0) { return eff; }
        std::vector<bool> active(static_cast<std::size_t>(num_groups(q)), false);
        for (Eigen::Index j = 0; j < beta.size(); ++j) {
            if (beta(j) != 0.0) { active[static_cast<std::size_t>(q.groups(j % q.p))] = true; }
        }
        return eff + static_cast<std::size_t>(std::count(active.begin(), active.end(), true));
    }
};

// ========================================================================================
// Comparisons
// ========================================================================================

/**
 * @brief Status of a cell: equal, different, a getter absent, or nothing to compare. ANY appears in the known
 *        cells alone: rounding decides the cell, so every status passes.
 */
enum class Status { EQUAL, DIFF, NA, OFF, ANY };

/** @brief Name of a status in the cell lines. */
std::string status_name(Status s) {
    switch (s) {
        case Status::EQUAL: return "EQUAL";
        case Status::DIFF: return "DIFF";
        case Status::NA: return "NA";
        case Status::OFF: return "OFF";
        case Status::ANY: return "ANY";
    }
    return "?";
}

/** @brief Result of one check: status and a detail without '|'. */
struct Cell {
    Status status;
    std::string detail;
};

/** @brief A deviation in scientific notation. */
std::string sci(double v) {
    std::ostringstream os;
    os << std::setprecision(3) << std::scientific << v;
    return os.str();
}

/** @brief A value with ten significant digits. */
std::string num(double v) {
    std::ostringstream os;
    os << std::setprecision(10) << v;
    return os.str();
}

/** @brief A count as text. */
std::string cnt(std::size_t v) { return std::to_string(v); }

/** @brief EQUAL or DIFF with a detail. */
Cell make_cell(bool equal, const std::string& detail) {
    return Cell{equal ? Status::EQUAL : Status::DIFF, detail};
}

/** @brief Range of the elementwise ratio b / a over entries that are nonzero on both sides. */
std::string ratio_range(const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
    if (a.size() != b.size() || a.size() == 0) { return "ratio n/a"; }
    const double fa = 1e-8 * std::max(a.cwiseAbs().maxCoeff(), 1e-300);
    const double fb = 1e-8 * std::max(b.cwiseAbs().maxCoeff(), 1e-300);
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    int m = 0;
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        if (std::abs(a(i)) > fa && std::abs(b(i)) > fb) {
            lo = std::min(lo, b(i) / a(i));
            hi = std::max(hi, b(i) / a(i));
            ++m;
        }
    }
    if (m == 0) { return "ratio n/a"; }
    return "ratio aug/path in [" + num(lo) + ", " + num(hi) + "] over " + std::to_string(m);
}

/** @brief Number of steps. */
Cell cmp_steps(const Snapshot& a, const Snapshot& b) {
    return make_cell(a.num_steps == b.num_steps, "path=" + cnt(a.num_steps) + ", aug=" + cnt(b.num_steps));
}

/** @brief One action entry as {a b ...}. */
std::string actions_str(const std::vector<int>& v) {
    std::string s = "{";
    for (std::size_t i = 0; i < v.size(); ++i) { s += (i ? " " : "") + std::to_string(v[i]); }
    return s + "}";
}

/** @brief Signed action streams, exact; the detail names the first step that differs. */
Cell cmp_actions(const Snapshot& a, const Snapshot& b) {
    if (a.actions == b.actions) { return make_cell(true, ""); }
    const std::size_t m = std::min(a.actions.size(), b.actions.size());
    std::size_t s = 0;
    while (s < m && a.actions[s] == b.actions[s]) { ++s; }
    std::string d = "first diff at step " + cnt(s + 1);
    if (s < m) { d += ": path " + actions_str(a.actions[s]) + " aug " + actions_str(b.actions[s]); }
    if (s == m && s < b.actions.size()) { d += ": aug " + actions_str(b.actions[s]); }
    if (s == m && s < a.actions.size()) { d += ": path " + actions_str(a.actions[s]); }
    d += ", lengths path=" + cnt(a.actions.size()) + " aug=" + cnt(b.actions.size());
    return make_cell(false, d);
}

/** @brief Final active sets, compared as sets. */
Cell cmp_actives(const Snapshot& a, const Snapshot& b) {
    return make_cell(a.actives_sorted == b.actives_sorted,
                     "|A| path=" + cnt(a.actives_sorted.size()) + ", aug=" + cnt(b.actives_sorted.size()));
}

/** @brief Final active dummy count and the dummy count of every path column. */
Cell cmp_dummies(const Snapshot& a, const Snapshot& b) {
    const bool per_step = (a.dummies_per_step == b.dummies_per_step);
    return make_cell(a.active_dummies == b.active_dummies && per_step,
                     "final path=" + cnt(a.active_dummies) + ", aug=" + cnt(b.active_dummies) + ", per-step counts " +
                     (per_step ? "equal" : "differ"));
}

/** @brief LASSO drops and collinear rejections, with the final |A| against the bound of the path solver. */
Cell cmp_drops(const Snapshot& a, const Snapshot& b, std::size_t bound) {
    return make_cell(a.lasso_drops == b.lasso_drops && a.rejections == b.rejections,
                     "lasso drops path=" + cnt(a.lasso_drops) + ", aug=" + cnt(b.lasso_drops) +
                     ", rejections path=" + cnt(a.rejections) + ", aug=" + cnt(b.rejections) + ", |A| path=" +
                     cnt(a.actives_sorted.size()) + " of bound " + cnt(bound) + ", aug=" +
                     cnt(b.actives_sorted.size()));
}

/** @brief Dense coefficient path, max abs deviation relative to the largest coefficient. */
Cell cmp_path(const Snapshot& a, const Snapshot& b) {
    const double scale = std::max(a.path.cwiseAbs().maxCoeff(), 1e-300);
    if (a.path.rows() != b.path.rows() || a.path.cols() != b.path.cols()) {
        const Eigen::Index c = std::min(a.path.cols(), b.path.cols());
        const double dev = (a.path.leftCols(c) - b.path.leftCols(c)).cwiseAbs().maxCoeff() / scale;
        return make_cell(false, "columns path=" + std::to_string(a.path.cols()) + ", aug=" +
                         std::to_string(b.path.cols()) + ", rel dev of the first " + std::to_string(c) +
                         " columns=" + sci(dev));
    }
    const double dev = (a.path - b.path).cwiseAbs().maxCoeff() / scale;
    std::string d = "rel dev=" + sci(dev);
    if (dev > kTol) {
        d += ", last column " + ratio_range(a.path.col(a.path.cols() - 1), b.path.col(b.path.cols() - 1));
    }
    return make_cell(dev <= kTol, d);
}

/** @brief get_beta(-1), max abs deviation relative to the largest coefficient. */
Cell cmp_beta_last(const Snapshot& a, const Snapshot& b) {
    const double scale = std::max(a.beta_last.cwiseAbs().maxCoeff(), 1e-300);
    if (a.beta_last.size() != b.beta_last.size()) { return make_cell(false, "sizes differ"); }
    const double dev = (a.beta_last - b.beta_last).cwiseAbs().maxCoeff() / scale;
    std::string d = "rel dev=" + sci(dev);
    if (dev > kTol) { d += ", " + ratio_range(a.beta_last, b.beta_last); }
    return make_cell(dev <= kTol, d);
}

/** @brief mean(y) - mean(X)'b - mean(D)'b of every path column, on the inputs of one solver. */
std::vector<double> implied_intercepts(const Inputs& in, const Snapshot& s) {
    const Eigen::Index p = in.X.cols(), L = in.D.cols();
    const Eigen::VectorXd mx = in.X.colwise().mean().transpose();
    const Eigen::VectorXd md = in.D.colwise().mean().transpose();
    const double my = in.y.mean();
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>(s.path.cols()));
    for (Eigen::Index c = 0; c < s.path.cols(); ++c) {
        out.push_back(my - mx.dot(s.path.col(c).head(p)) - md.dot(s.path.col(c).tail(L)));
    }
    return out;
}

/**
 * @brief Intercept of every step (the last one only when the step counts differ); OFF if neither fits one.
 *        If one side fits one, its intercept is checked against mean(y) - means'beta of its own inputs.
 */
Cell cmp_intercept(const Snapshot& a, const Snapshot& b, bool fit_a, bool fit_b, const Inputs& in_a,
                   const Inputs& in_b) {
    if (!fit_a && !fit_b) { return Cell{Status::OFF, "intercept off on both"}; }
    if (fit_a != fit_b) {
        const Snapshot& s = fit_a ? a : b;
        const std::vector<double> implied = implied_intercepts(fit_a ? in_a : in_b, s);
        double scale = 1.0, dev = 0.0;
        for (double v : implied) { scale = std::max(scale, std::abs(v)); }
        for (std::size_t k = 0; k < implied.size() && k < s.intercepts.size(); ++k) {
            dev = std::max(dev, std::abs(s.intercepts[k] - implied[k]));
        }
        dev /= scale;
        const std::string side = fit_a ? "path" : "aug";
        return make_cell(dev <= kTol && implied.size() == s.intercepts.size(),
                         "fitted by the " + side + " only, against mean(y) - means'beta of its inputs: rel dev=" +
                         sci(dev) + ", last " + side + "=" + num(s.intercepts.back()) + ", implied=" +
                         num(implied.back()));
    }
    const bool all = (a.intercepts.size() == b.intercepts.size());
    double scale = 1.0;
    for (double v : a.intercepts) { scale = std::max(scale, std::abs(v)); }
    double dev = 0.0;
    if (all) {
        for (std::size_t k = 0; k < a.intercepts.size(); ++k) {
            dev = std::max(dev, std::abs(a.intercepts[k] - b.intercepts[k]));
        }
    } else {
        dev = std::abs(a.intercepts.back() - b.intercepts.back());
    }
    dev /= scale;
    return make_cell(dev <= kTol, std::string(all ? "all steps" : "last step only") + ", rel dev=" + sci(dev) +
                     ", last path=" + num(a.intercepts.back()) + ", aug=" + num(b.intercepts.back()));
}

/** @brief The first RSS entry, the squared norm of the internal y. */
Cell cmp_rss0(const Snapshot& a, const Snapshot& b) {
    const double dev = std::abs(a.rss.front() - b.rss.front()) / std::max(std::abs(a.rss.front()), 1e-300);
    return make_cell(dev <= kTol, "path=" + num(a.rss.front()) + ", aug=" + num(b.rss.front()) +
                     ", ratio aug/path=" + num(b.rss.front() / a.rss.front()));
}

/** @brief RSS of every step, both on the data rows, relative to the first entry of the path twin. */
Cell cmp_rss(const Snapshot& a, const Snapshot& b) {
    const double scale = std::max(std::abs(a.rss.front()), 1e-300);
    const std::string d = "first path=" + num(a.rss.front()) + ", aug=" + num(b.rss.front()) +
                          ", last path=" + num(a.rss.back()) + ", aug=" + num(b.rss.back()) +
                          ", last ratio aug/path=" + num(b.rss.back() / a.rss.back());
    if (a.rss.size() != b.rss.size()) {
        return make_cell(false, "lengths path=" + cnt(a.rss.size()) + ", aug=" + cnt(b.rss.size()) + ", " + d);
    }
    double dev = 0.0;
    for (std::size_t k = 0; k < a.rss.size(); ++k) { dev = std::max(dev, std::abs(a.rss[k] - b.rss[k])); }
    dev /= scale;
    return make_cell(dev <= kTol, "rel dev=" + sci(dev) + ", " + d);
}

/**
 * @brief get_residuals() after the last step: n values on both sides, their sum of squares equal to the last
 *        RSS of the same side, and the two vectors equal, relative to the root of the first path RSS. A cut
 *        before the last step leaves the lengths alone to compare.
 */
Cell cmp_residuals(const Snapshot& a, const Snapshot& b, std::size_t n) {
    const auto len = [n](const Snapshot& s) { return static_cast<std::size_t>(s.residuals.size()) == n; };
    const std::string lengths = "lengths path=" + cnt(static_cast<std::size_t>(a.residuals.size())) + ", aug=" +
                                cnt(static_cast<std::size_t>(b.residuals.size())) + " of n=" + cnt(n);
    if (!len(a) || !len(b)) { return make_cell(false, lengths); }
    if (!a.residuals_in_cut || !b.residuals_in_cut) {
        return make_cell(true, lengths + ", values after the cut not compared");
    }
    const double rss0 = std::max(std::abs(a.rss.front()), 1e-300);
    const double ss_a = std::abs(a.residuals.squaredNorm() - a.rss.back()) / rss0;
    const double ss_b = std::abs(b.residuals.squaredNorm() - b.rss.back()) / rss0;
    const double dev = (a.residuals - b.residuals).cwiseAbs().maxCoeff() / std::sqrt(rss0);
    return make_cell(dev <= kTol && ss_a <= kTol && ss_b <= kTol,
                     lengths + ", rel dev=" + sci(dev) + ", |r|^2 - rss path=" + sci(ss_a) + ", aug=" + sci(ss_b));
}

/** @brief R2 of every step, absolute deviation. */
Cell cmp_r2(const Snapshot& a, const Snapshot& b) {
    if (a.r2.size() != b.r2.size()) { return make_cell(false, "lengths differ"); }
    double dev = 0.0;
    for (std::size_t k = 0; k < a.r2.size(); ++k) { dev = std::max(dev, std::abs(a.r2[k] - b.r2[k])); }
    return make_cell(dev <= kTol, "abs dev=" + sci(dev) + ", last path=" + num(a.r2.back()) +
                     ", aug=" + num(b.r2.back()));
}

/** @brief Degrees of freedom of every step, exact. */
Cell cmp_dof(const Snapshot& a, const Snapshot& b) {
    if (a.dof == b.dof) { return make_cell(true, "last=" + cnt(a.dof.back())); }
    const std::size_t m = std::min(a.dof.size(), b.dof.size());
    std::size_t k = 0;
    while (k < m && a.dof[k] == b.dof[k]) { ++k; }
    std::string d = "lengths path=" + cnt(a.dof.size()) + ", aug=" + cnt(b.dof.size());
    if (k < m) { d += ", first diff at entry " + cnt(k) + ": path=" + cnt(a.dof[k]) + ", aug=" + cnt(b.dof[k]); }
    return make_cell(false, d);
}

/** @brief Cp of every step; NaN equals NaN. */
Cell cmp_cp(const Snapshot& a, const Snapshot& b) {
    namespace fpc = trex::utils::fp_classify;
    std::size_t nan_a = 0, nan_b = 0;
    for (double v : a.cp) { nan_a += fpc::isnan(v) ? 1 : 0; }
    for (double v : b.cp) { nan_b += fpc::isnan(v) ? 1 : 0; }
    const std::string counts = "NaN path=" + cnt(nan_a) + " of " + cnt(a.cp.size()) + ", aug=" + cnt(nan_b) +
                               " of " + cnt(b.cp.size()) + ", first path=" + num(a.cp.front()) + ", aug=" +
                               num(b.cp.front());
    if (a.cp.size() != b.cp.size()) { return make_cell(false, "lengths differ, " + counts); }
    double scale = 1e-300, dev = 0.0;
    bool nan_mismatch = false;
    for (std::size_t k = 0; k < a.cp.size(); ++k) {
        const bool na = fpc::isnan(a.cp[k]), nb = fpc::isnan(b.cp[k]);
        if (na || nb) {
            nan_mismatch = nan_mismatch || (na != nb);
            continue;
        }
        scale = std::max(scale, std::abs(a.cp[k]));
        dev = std::max(dev, std::abs(a.cp[k] - b.cp[k]));
    }
    dev /= scale;
    return make_cell(!nan_mismatch && dev <= kTol, "rel dev=" + sci(dev) + ", " + counts);
}

/** @brief Lambda paths of the pair against each other, relative to lambda[0] within lambda_tol(tol). */
Cell cmp_lambda(const Snapshot& a, const Snapshot& b, double tol) {
    if (a.has_lambda && b.has_lambda) {
        if (a.lambda.size() != b.lambda.size()) {
            return make_cell(false, "lengths path=" + cnt(a.lambda.size()) + ", aug=" + cnt(b.lambda.size()) +
                             ", k=" + cnt(a.num_steps));
        }
        double dev = 0.0;
        for (std::size_t i = 0; i < a.lambda.size(); ++i) { dev = std::max(dev, std::abs(a.lambda[i] - b.lambda[i])); }
        dev /= std::max(a.lambda.empty() ? 0.0 : std::abs(a.lambda.front()), 1e-300);
        return make_cell(dev <= lambda_tol(tol), "rel dev=" + sci(dev) + " of " + sci(lambda_tol(tol)) + ", len=" +
                         cnt(a.lambda.size()) + ", k=" + cnt(a.num_steps));
    }
    return Cell{Status::NA, std::string("path ") + (a.has_lambda ? "len=" + cnt(a.lambda.size()) : "absent") +
                " k=" + cnt(a.num_steps) + ", aug " + (b.has_lambda ? "len=" + cnt(b.lambda.size()) : "absent")};
}

/**
 * @brief Lambda path of one solver against the knots of the inner problem times the factor of the pair:
 *        k values for k steps, lambda[0] = max |x_j' y| of the internal augmented system, within
 *        lambda_tol(tol).
 */
Cell cmp_lambda_ref(const Snapshot& s, const InnerReference& target, double factor, double tol) {
    if (!s.has_lambda) { return Cell{Status::NA, "absent"}; }
    const std::vector<double>& t = target.snap.lambda;
    const std::size_t m = std::min(s.lambda.size(), t.size());
    const double scale = std::max(factor * target.cmax0, 1e-300);
    double dev = 0.0;
    for (std::size_t i = 0; i < m; ++i) { dev = std::max(dev, std::abs(s.lambda[i] - factor * t[i])); }
    dev /= scale;
    const double dev0 = s.lambda.empty() ? std::numeric_limits<double>::infinity()
                                         : std::abs(s.lambda.front() - factor * target.cmax0) / scale;
    const bool len_ok = s.lambda.size() == s.num_steps && target.snap.num_steps == s.num_steps;
    const double lt = lambda_tol(tol);
    const std::string d = "len=" + cnt(s.lambda.size()) + ", k=" + cnt(s.num_steps) + ", inner k=" +
                          cnt(target.snap.num_steps) + ", knots rel dev=" + sci(dev) + " of " + sci(lt) + " over " +
                          cnt(m) + ", lambda[0] rel dev to max|x'y|=" + sci(dev0);
    return make_cell(len_ok && dev <= lt && dev0 <= lt, d);
}

/**
 * @brief get_alpha() against lambda1 / (lambda1 + lambda2), lambda1 = factor times the inner level after the
 *        last step. The tolerance carries the knot tolerance lambda_tol(tol) * lambda[0] through
 *        d alpha / d lambda1.
 */
Cell cmp_alpha(const Snapshot& s, const InnerReference& target, double factor, double lambda2, double tol) {
    if (!s.has_alpha) { return Cell{Status::NA, "absent"}; }
    const double l1 = factor * target.level;
    const double total = l1 + lambda2;
    const double expect = (total < tol) ? 1.0 : l1 / total;
    const double slope = (total > 0.0) ? lambda2 / (total * total) : 0.0;
    const double allowed = lambda_tol(tol) * (1.0 + slope * factor * target.cmax0);
    const double dev = std::abs(s.alpha - expect);
    return make_cell(dev <= allowed && target.snap.num_steps == s.num_steps,
                     "alpha=" + num(s.alpha) + ", from the inner level=" + num(expect) + ", abs dev=" + sci(dev) +
                     " of " + sci(allowed) + ", k=" + cnt(s.num_steps) + ", inner k=" + cnt(target.snap.num_steps));
}

/** @brief A continued, split or loaded state against a reference state of the same solver. */
Cell cmp_self(const Snapshot& run, const Snapshot& ref) {
    const bool same_shape = run.path.rows() == ref.path.rows() && run.path.cols() == ref.path.cols();
    if (!same_shape || run.actions != ref.actions || run.rss.size() != ref.rss.size() ||
        run.intercepts.size() != ref.intercepts.size()) {
        return make_cell(false, "steps run=" + cnt(run.num_steps) + ", reference=" + cnt(ref.num_steps) +
                         ", actions " + (run.actions == ref.actions ? "equal" : "differ"));
    }
    const double path_dev = (run.path - ref.path).cwiseAbs().maxCoeff() /
                            std::max(ref.path.cwiseAbs().maxCoeff(), 1e-300);
    double rss_dev = 0.0, lam_dev = 0.0, icp_dev = 0.0;
    for (std::size_t k = 0; k < run.rss.size(); ++k) { rss_dev = std::max(rss_dev, std::abs(run.rss[k] - ref.rss[k])); }
    rss_dev /= std::max(std::abs(ref.rss.front()), 1e-300);
    for (std::size_t k = 0; k < run.intercepts.size(); ++k) {
        icp_dev = std::max(icp_dev, std::abs(run.intercepts[k] - ref.intercepts[k]));
    }
    bool lam_ok = true;
    if (run.has_lambda) {
        lam_ok = run.lambda.size() == ref.lambda.size();
        for (std::size_t i = 0; lam_ok && i < run.lambda.size(); ++i) {
            lam_dev = std::max(lam_dev, std::abs(run.lambda[i] - ref.lambda[i]));
        }
    }
    const bool bitwise = path_dev == 0.0 && rss_dev == 0.0 && lam_dev == 0.0 && icp_dev == 0.0 && run.dof == ref.dof;
    return make_cell(lam_ok && run.dof == ref.dof && path_dev <= kTol && rss_dev <= kTol && lam_dev <= kTol &&
                     icp_dev <= kTol,
                     "steps=" + cnt(run.num_steps) + ", bitwise " + (bitwise ? "yes" : "no") + ", path rel dev=" +
                     sci(path_dev) + ", rss rel dev=" + sci(rss_dev) + ", lambda abs dev=" + sci(lam_dev) +
                     ", intercept abs dev=" + sci(icp_dev));
}

/**
 * @brief The first step whose coefficients fill the rank bound of the pair (Pair::rank_bound), or 0. At that step
 *        the active columns span the column space, and rounding decides between a drop and no drop (in the IEN
 *        pair every group with one active member ends at zero), so the twins may part after it. Its actions,
 *        sets and DoF are compared, its coefficient values are not.
 */
template <class Pair>
std::size_t bound_step(const QuartetData& q, const TSolverOptions& o, const Snapshot& s) {
    for (Eigen::Index k = 1; k < s.path.cols(); ++k) {
        const Eigen::VectorXd col = s.path.col(k);
        const std::size_t bound = Pair::rank_bound(q, o, col);
        if (bound > 0 && static_cast<std::size_t>((col.array() != 0.0).count()) >= bound) {
            return static_cast<std::size_t>(k);
        }
    }
    return 0;
}

/**
 * @brief The state of a snapshot after step k < num_steps, from its path and its records; alpha from the knot of
 *        step k + 1, the level after step k. Unchanged for k >= num_steps.
 */
Snapshot cut_snapshot(const Snapshot& s, std::size_t k, const QuartetData& q, double lambda2, double tol) {
    if (k >= s.num_steps) { return s; }
    const auto kk = static_cast<Eigen::Index>(k);
    Snapshot o = s;
    o.num_steps = k;
    o.residuals_in_cut = false;
    o.actions.resize(k);
    o.path = s.path.leftCols(kk + 1);
    o.beta_last = s.path.col(kk);
    o.actives_sorted.clear();
    o.active_dummies = 0;
    for (Eigen::Index j = 0; j < o.beta_last.size(); ++j) {
        if (o.beta_last(j) == 0.0) { continue; }
        o.actives_sorted.push_back(static_cast<std::size_t>(j));
        o.active_dummies += (j >= q.p) ? 1U : 0U;
    }
    const auto head = [k](auto& v) { if (v.size() > k + 1) { v.resize(k + 1); } };
    head(o.dummies_per_step);
    head(o.intercepts);
    head(o.rss);
    head(o.r2);
    head(o.dof);
    head(o.cp);
    count_drops(o);
    if (o.has_lambda && o.lambda.size() > k) {
        const double level = o.lambda[k];
        o.lambda.resize(k);
        if (o.has_alpha) { o.alpha = (level + lambda2 < tol) ? 1.0 : level / (level + lambda2); }
    }
    return o;
}

/** @brief A reference cut after step k: its snapshot and its level after step k, the knot of step k + 1. */
InnerReference cut_reference(const InnerReference& r, std::size_t k, const QuartetData& q, double tol) {
    if (k >= r.snap.num_steps) { return r; }
    InnerReference o = r;
    o.level = r.snap.lambda[k];
    o.snap = cut_snapshot(r.snap, k, q, 0.0, tol);
    return o;
}

/** @brief Both calls of a run from T = 2 to T = 4 advance the path. */
Cell cmp_progress(const std::vector<std::size_t>& steps) {
    const bool ok = steps.size() == 2 && steps[0] > 0 && steps[1] > steps[0];
    return make_cell(ok, steps.size() == 2
                         ? "steps after T=2: " + cnt(steps[0]) + ", after T=4: " + cnt(steps[1]) : "calls missing");
}

/** @brief Number of calls of a split run that advanced the path. */
std::string advanced_calls(const std::vector<std::size_t>& steps) {
    std::size_t prev = 0, adv = 0;
    for (std::size_t s : steps) {
        adv += (s > prev) ? 1 : 0;
        prev = s;
    }
    return ", calls that advanced=" + cnt(adv) + " of " + cnt(steps.size());
}

/** @brief lambda2 as printed in the cell lines. */
std::string lambda2_name(double lambda2) {
    std::ostringstream os;
    os << lambda2;
    return os.str();
}

/** @brief lambda2 in a match key: 0, or + and its value. */
std::string lambda2_class(double lambda2) { return lambda2 == 0.0 ? "0" : "+" + lambda2_name(lambda2); }

/** @brief Scaling mode as printed in the cell lines. */
std::string scaling_name(TSolverScalingMode mode) { return mode == TSolverScalingMode::ZSCORE ? "ZSCORE" : "L2"; }

// ========================================================================================
// Known cells
// ========================================================================================

/** @brief A cell pattern that is not EQUAL today; a field holds alternatives split by ',' with '*' and '?'. */
struct KnownCell {
    std::string pattern;
    Status status;
    const char* reason;
};

/** @brief The checks that follow the path: steps, actions, sets, drops, coefficients and DoF. */
const std::string kPathChecks = "num_steps,actions,actives,dummies,drops,path,beta_last,dof";

/** @brief The checks that follow the knots of the augmented solver: against its twin, the reference and alpha. */
const std::string kAugLambdaChecks = "lambda,lambda_ref_aug,alpha_aug";

/**
 * @brief Cells that are not EQUAL on the solvers as they stand; every other cell must be EQUAL.
 *
 * Keys read pair|case|scaling|lambda2|y|run|check, with lambda2 as 0 or +value (+0.1, +1, +5.9, ...).
 * The first matching pattern wins, so an EQUAL entry ahead of a broader one marks an exception.
 */
const std::vector<KnownCell> kKnownCells = {
    // Nothing to compare
    {"P?|A*,Ds*,Lars*,F-n?i0p?|*|*|*|*|intercept", Status::OFF, "neither solver fits an intercept"},
    {"P1|Cs*|*|*|*|*|intercept", Status::OFF, "neither solver fits an intercept"},
    // A T-LARS inner solver
    {"P1|Lars|*|0|*|full,split1toL|num_steps,actions,dummies,drops,path,dof,rss,r2,cp," + kAugLambdaChecks,
     Status::DIFF, "a T-LARS inner solver never drops a variable"},
    {"P1|Lars_hd|*|0|*|full,split1toL|" + kPathChecks + ",rss,r2,cp," + kAugLambdaChecks, Status::DIFF,
     "a T-LARS inner solver never drops a variable"},
    {"P1|Lars_hd|*|+0.1|*|full,split1toL|num_steps,actions,dummies,drops,path,dof,rss,r2,cp," + kAugLambdaChecks,
     Status::DIFF, "a T-LARS inner solver never drops a variable"},
    {"P2|Lars|*|*|*|full,split1toL|num_steps,actions,dummies,drops,path,dof,rss,r2,cp," + kAugLambdaChecks,
     Status::DIFF, "a T-LARS inner solver never drops a variable"},
    {"P2|Lars_hd|*|*|*|full,split1toL|" + kPathChecks + ",rss,r2,cp," + kAugLambdaChecks, Status::DIFF,
     "a T-LARS inner solver never drops a variable"},
};

/** @brief Glob match of one field: '*' any run of characters, '?' one character. */
bool glob_field(std::string_view p, std::string_view s) {
    std::size_t pi = 0, si = 0, star = std::string_view::npos, mark = 0;
    while (si < s.size()) {
        if (pi < p.size() && (p[pi] == '?' || p[pi] == s[si])) {
            ++pi;
            ++si;
        } else if (pi < p.size() && p[pi] == '*') {
            star = pi++;
            mark = si;
        } else if (star != std::string_view::npos) {
            pi = star + 1;
            si = ++mark;
        } else {
            return false;
        }
    }
    while (pi < p.size() && p[pi] == '*') { ++pi; }
    return pi == p.size();
}

/** @brief Split a key at '|'. */
std::vector<std::string_view> split_key(std::string_view k) {
    std::vector<std::string_view> f;
    std::size_t start = 0;
    for (std::size_t i = 0; i <= k.size(); ++i) {
        if (i == k.size() || k[i] == '|') {
            f.push_back(k.substr(start, i - start));
            start = i + 1;
        }
    }
    return f;
}

/** @brief Whether one of the ','-separated alternatives of a pattern field matches the key field. */
bool match_field(std::string_view p, std::string_view s) {
    std::size_t start = 0;
    for (std::size_t i = 0; i <= p.size(); ++i) {
        if (i == p.size() || p[i] == ',') {
            if (glob_field(p.substr(start, i - start), s)) { return true; }
            start = i + 1;
        }
    }
    return false;
}

/** @brief The first known cell whose pattern matches the key field by field, or none. */
const KnownCell* known_cell(const std::string& key) {
    const std::vector<std::string_view> kf = split_key(key);
    for (const KnownCell& c : kKnownCells) {
        const std::vector<std::string_view> pf = split_key(c.pattern);
        if (pf.size() != kf.size()) { continue; }
        bool all = true;
        for (std::size_t i = 0; all && i < pf.size(); ++i) { all = match_field(pf[i], kf[i]); }
        if (all) { return &c; }
    }
    return nullptr;
}

/** @brief Print a cell (verbose only) and expect the status the known cells give it. */
void record(const std::string& key, const std::string& match, const std::string& check, const Cell& c) {
    const std::string line = "QUARTET|" + key + "|" + check + "|" + status_name(c.status) +
                             (c.detail.empty() ? "" : "(" + c.detail + ")");
    if (verbose()) { std::cout << line << "\n"; }
    const KnownCell* k = known_cell(match + "|" + check);
    const Status expected = (k != nullptr) ? k->status : Status::EQUAL;
    if (expected == Status::ANY) { return; }
    EXPECT_EQ(status_name(c.status), status_name(expected))
        << line << "\n  pattern: " << (k != nullptr ? std::string(k->pattern) + " (" + k->reason + ")" : "none");
}

// ========================================================================================
// The matrix
// ========================================================================================

/** @brief Cells that reach a LASSO drop or the bound of |A| with equal actions on both twins. */
struct Coverage {
    int drop_cells{0};
    int bound_cells{0};
    int cut_cells{0};
};

/** @brief Run kinds of the matrix; the full path runs before the split run, which is compared with it. */
const std::vector<RunKind> kRunKinds = {RunKind::T3,   RunKind::T8,       RunKind::FULL, RunKind::CONT,
                                        RunKind::LOAD, RunKind::LOADINTO, RunKind::SPLIT};

/** @brief Run one pair over the given cases, every lambda2 and every run kind. */
template <class Pair>
Coverage run_pair(const std::vector<CaseSpec>& cases) {
    using Path = typename Pair::Path;
    using Aug = typename Pair::Aug;
    // Solver warnings stay recorded; they print with TREX_QUARTET_VERBOSE=1 only
    const trex::utils::logging::ScopedWarningsOff quiet(!verbose());
    const PrivateTempDir tmp;
    const std::filesystem::path file = tmp.file("state.bin");
    Coverage cov;
    for (const CaseSpec& cs : cases) {
        const QuartetData& q = cs.high_dim ? high_dim() : low_dim();
        const PairInputs in = make_inputs(q, cs, Pair::kAugTakesRawDummies);
        for (double base : {0.0, 0.1, 1.0}) {
            const double lambda2 = effective_lambda2(cs, q, base);
            const TSolverOptions po = case_options(cs, lambda2, false);
            const TSolverOptions ao = case_options(cs, lambda2, Pair::kAugInterceptInGvs);
            const std::string head = std::string(Pair::kName) + "|" + case_name(cs) + "|" + scaling_name(cs.scaling);
            const std::string y = cs.y_centered ? "c" : "u";
            const std::string cfg = head + "|" + lambda2_name(lambda2) + "|" + y;
            const std::string match = head + "|" + lambda2_class(lambda2) + "|" + y;
            const RunResult p4 = run_one<Pair, Path>(q, in.path, po, RunKind::T4, file);
            const RunResult a4 = run_one<Pair, Aug>(q, in.aug, ao, RunKind::T4, file);
            RunResult pfull, afull;
            for (RunKind kind : kRunKinds) {
                const std::string key = cfg + "|" + run_name(kind);
                const std::string mkey = match + "|" + run_name(kind);
                try {
                    const RunResult rp = run_one<Pair, Path>(q, in.path, po, kind, file);
                    const RunResult ra = run_one<Pair, Aug>(q, in.aug, ao, kind, file);
                    if (kind == RunKind::FULL) {
                        pfull = rp;
                        afull = ra;
                    }
                    // Steps, actions, sets and DoF up to the step that fills the rank bound (cut ss), the
                    // coefficient values and the statistics computed from them up to the step before (cut sv)
                    const std::size_t at_bound = bound_step<Pair>(q, po, rp.fin);
                    const std::size_t upto_sets = (at_bound > 0) ? at_bound : rp.fin.num_steps;
                    const std::size_t upto = (at_bound > 0) ? at_bound - 1 : rp.fin.num_steps;
                    const Snapshot ssp = cut_snapshot(rp.fin, upto_sets, q, lambda2, po.tol);
                    const Snapshot ssa = cut_snapshot(ra.fin, upto_sets, q, lambda2, ao.tol);
                    const Snapshot sp = cut_snapshot(rp.fin, upto, q, lambda2, po.tol);
                    const Snapshot sa = cut_snapshot(ra.fin, upto, q, lambda2, ao.tol);
                    const InnerReference target = cut_reference(Pair::augmented(q, in.aug, ao, kind), upto, q, ao.tol);
                    const double f = Pair::lambda_factor(lambda2);
                    const std::size_t bound = Pair::path_bound(q, po, ssp.num_dropped);
                    const Cell actions = cmp_actions(ssp, ssa);
                    Cell steps = cmp_steps(ssp, ssa);
                    if (at_bound > 0) {
                        steps.detail += ", rank bound filled at step " + cnt(at_bound) + ": steps, actions, sets and "
                                        "DoF compared up to it, values up to step " + cnt(upto) + " (steps path=" +
                                        cnt(rp.fin.num_steps) + ", aug=" + cnt(ra.fin.num_steps) + ")";
                    }
                    record(key, mkey, "num_steps", steps);
                    record(key, mkey, "actions", actions);
                    record(key, mkey, "actives", cmp_actives(ssp, ssa));
                    record(key, mkey, "dummies", cmp_dummies(ssp, ssa));
                    record(key, mkey, "drops", cmp_drops(ssp, ssa, bound));
                    record(key, mkey, "path", cmp_path(sp, sa));
                    record(key, mkey, "beta_last", cmp_beta_last(sp, sa));
                    record(key, mkey, "intercept",
                           cmp_intercept(sp, sa, po.intercept, ao.intercept, in.path, in.aug));
                    record(key, mkey, "rss0", cmp_rss0(sp, sa));
                    record(key, mkey, "rss", cmp_rss(sp, sa));
                    record(key, mkey, "r2", cmp_r2(sp, sa));
                    record(key, mkey, "residuals", cmp_residuals(sp, sa, static_cast<std::size_t>(q.n)));
                    record(key, mkey, "dof", cmp_dof(ssp, ssa));
                    record(key, mkey, "cp", cmp_cp(sp, sa));
                    record(key, mkey, "lambda", cmp_lambda(sp, sa, po.tol));
                    record(key, mkey, "lambda_ref_path", cmp_lambda_ref(sp, target, f, po.tol));
                    record(key, mkey, "lambda_ref_aug", cmp_lambda_ref(sa, target, f, ao.tol));
                    if constexpr (Pair::kAlpha) {
                        record(key, mkey, "alpha_path", cmp_alpha(sp, target, f, lambda2, po.tol));
                        record(key, mkey, "alpha_aug", cmp_alpha(sa, target, f, lambda2, ao.tol));
                    }
                    if (kind == RunKind::CONT) {
                        record(key, mkey, "progress_path", cmp_progress(rp.steps));
                        record(key, mkey, "progress_aug", cmp_progress(ra.steps));
                    }
                    if (kind == RunKind::LOAD || kind == RunKind::LOADINTO) {
                        Cell lp = cmp_self(rp.loaded, rp.saver);
                        Cell la = cmp_self(ra.loaded, ra.saver);
                        if (rp.refused) { lp = Cell{Status::DIFF, "load refused"}; }
                        if (ra.refused) { la = Cell{Status::DIFF, "load refused"}; }
                        record(key, mkey, "load_state_path", lp);
                        record(key, mkey, "load_state_aug", la);
                    }
                    if (kind == RunKind::CONT || kind == RunKind::LOAD || kind == RunKind::LOADINTO) {
                        record(key, mkey, "self_path", cmp_self(rp.fin, p4.fin));
                        record(key, mkey, "self_aug", cmp_self(ra.fin, a4.fin));
                    }
                    if (kind == RunKind::SPLIT) {
                        Cell cp = cmp_self(rp.fin, pfull.fin);
                        Cell ca = cmp_self(ra.fin, afull.fin);
                        cp.detail += advanced_calls(rp.steps);
                        ca.detail += advanced_calls(ra.steps);
                        record(key, mkey, "self_path", cp);
                        record(key, mkey, "self_aug", ca);
                    }
                    if (actions.status == Status::EQUAL && ssp.lasso_drops > 0) { ++cov.drop_cells; }
                    if (actions.status == Status::EQUAL && ssp.actives_sorted.size() == bound) { ++cov.bound_cells; }
                    if (at_bound > 0) { ++cov.cut_cells; }
                } catch (const std::exception& e) {
                    record(key, mkey, "run", Cell{Status::DIFF, std::string("exception: ") + e.what()});
                }
            }
        }
    }
    std::cout.flush();
    return cov;
}

/** @brief Cases of one kind over data sets, scaling modes and the state of y. */
std::vector<CaseSpec> grid(CaseKind kind, const std::vector<TSolverScalingMode>& modes, const std::vector<bool>& ys) {
    std::vector<CaseSpec> out;
    for (bool hd : {false, true}) {
        for (TSolverScalingMode m : modes) {
            for (bool yc : ys) { out.push_back(CaseSpec{kind, hd, m, yc}); }
        }
    }
    return out;
}

/** @brief Both scaling modes. */
const std::vector<TSolverScalingMode> kBothModes = {TSolverScalingMode::L2, TSolverScalingMode::ZSCORE};

/** @brief Case F: raw data, uncentered y, every flag combination except the defaults of case B. */
std::vector<CaseSpec> flag_grid() {
    std::vector<CaseSpec> out;
    for (int bits = 0; bits < 8; ++bits) {
        const bool nz = (bits & 4) != 0, ic = (bits & 2) != 0, pc = (bits & 1) != 0;
        if (nz && ic && !pc) { continue; }
        for (TSolverScalingMode m : kBothModes) { out.push_back(CaseSpec{CaseKind::F, false, m, false, nz, ic, pc}); }
    }
    return out;
}

/** @brief Length of get_lambda() against get_num_steps() for one solver and one run. */
template <class S>
void record_lambda_length(const std::string& name, const std::string& lambda2, const std::string& l2_class, S& s,
                          const std::string& run) {
    const std::size_t len = s.get_lambda().size();
    const std::size_t k = s.get_num_steps();
    record(name + "|B|L2|" + lambda2 + "|u|" + run, name + "|B|L2|" + l2_class + "|u|" + run, "lambda_len",
           make_cell(len == k, "len=" + cnt(len) + ", k=" + cnt(k)));
}

/** @brief Name of an archive at T = 2 of the fixture, without the extension. */
std::string fixture_name(const std::string& solver, const CaseSpec& cs, double lambda2) {
    return solver + "_" + case_name(cs) + "_" + scaling_name(cs.scaling) + "_" + (cs.y_centered ? "c" : "u") +
           "_l2_" + lambda2_name(lambda2) + "_T2";
}

/** @brief Write one archive at T = 2 and the getter values of its solver. */
template <class Pair, class S>
void write_fixture(const std::filesystem::path& out, std::ofstream& values, const std::string& solver,
                   const CaseSpec& cs, double lambda2) {
    const QuartetData& q = low_dim();
    const PairInputs in = make_inputs(q, cs, false);
    const TSolverOptions o = case_options(cs, lambda2, false);
    Owned d(in.path.X, in.path.D, in.path.y);
    S s = Pair::template make<S>(d, q, o);
    s.execute_step(2, true);
    const std::string name = fixture_name(solver, cs, lambda2);
    s.save((out / (name + ".bin")).string());
    const Snapshot snap = take_snapshot(s, q);
    values << std::setprecision(17);
    values << name << "|num_steps|" << snap.num_steps << "\n" << name << "|actions|";
    for (const std::vector<int>& a : snap.actions) { values << actions_str(a); }
    values << "\n";
    const auto list = [&](const char* label, const auto& v) {
        values << name << "|" << label << "|";
        for (std::size_t i = 0; i < static_cast<std::size_t>(v.size()); ++i) { values << (i ? " " : "") << v[i]; }
        values << "\n";
    };
    if (snap.has_lambda) { list("lambda", snap.lambda); }
    if (snap.has_alpha) { values << name << "|alpha|" << snap.alpha << "\n"; }
    list("beta_last", snap.beta_last);
    list("intercepts", snap.intercepts);
    list("rss", snap.rss);
    list("dof", snap.dof);
}

/** @brief Numbers of each line name|getter|values of an expected_values.txt, keyed by name|getter. */
std::map<std::string, std::vector<double>> read_expected_values(const std::filesystem::path& file) {
    std::map<std::string, std::vector<double>> out;
    std::ifstream is(file);
    std::string line;
    while (std::getline(is, line)) {
        if (line.empty() || line.front() == '#') { continue; }
        const std::size_t a = line.find('|');
        const std::size_t b = (a == std::string::npos) ? a : line.find('|', a + 1);
        if (b == std::string::npos) { continue; }
        // Lines of other numbers, such as the actions {6}{16}, give no values
        std::istringstream vs(line.substr(b + 1));
        std::vector<double> v;
        std::string token;
        while (vs >> token) {
            try {
                v.push_back(std::stod(token));
            } catch (const std::exception&) {
                v.clear();
                break;
            }
        }
        out[line.substr(0, b)] = v;
    }
    return out;
}

/** @brief The bytes of a file. */
std::string file_bytes(const std::filesystem::path& file) {
    std::ifstream is(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>()};
}

/**
 * @brief The bytes of an archive without the head that a save writes since 1.1.0, the marker 0x5452455854534F4C and
 *        the class name with its 8-byte length, so in the layout of the versions before. The byte-order mark of the
 *        portable archive stays first. An archive without the head comes back as it is.
 */
std::string without_archive_head(const std::string& bytes) {
    constexpr std::uint64_t kMarker = 0x5452455854534F4CULL;
    std::uint64_t marker = 0;
    if (bytes.size() < 17) { return bytes; }
    std::memcpy(&marker, bytes.data() + 1, sizeof(marker));
    if (marker != kMarker) { return bytes; }
    std::uint64_t length = 0;
    std::memcpy(&length, bytes.data() + 9, sizeof(length));
    return bytes.substr(0, 1) + bytes.substr(17 + static_cast<std::size_t>(length));
}

/**
 * @brief The bytes of an archive without the text of the tie rng and its 8-byte length. Each standard library
 *        writes std::mt19937 in a form of its own (libc++ 624 words, libstdc++ 625), so only the other bytes are
 *        the same on every platform. Empty when the archive holds no such text.
 */
std::string without_rng_text(const std::string& bytes) {
    const rng_text::TextSpan at = rng_text::find_rng_text(bytes);
    if (at.offset == std::string::npos) { return {}; }
    return bytes.substr(0, at.offset - 8) + bytes.substr(at.offset + at.length);
}

/**
 * @brief A copy of a committed archive in @p tmp with its engine text in the form of this standard library
 *        (rng_text::with_local_rng_text()): libc++ wrote the archives, and a load refuses the form of another
 *        standard library. Under libc++ the copy equals the archive.
 */
std::filesystem::path local_archive(const std::filesystem::path& file, const PrivateTempDir& tmp) {
    const std::filesystem::path out = tmp.file("local_" + file.filename().string());
    const std::string bytes = rng_text::with_local_rng_text(file_bytes(file));
    std::ofstream os(out, std::ios::binary | std::ios::trunc);
    os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return out;
}

/**
 * @brief Whether this platform repeats the arithmetic of the machine that wrote the T-ENET archives (Apple silicon
 *        with Accelerate): the products X'y and D'y of the data agree with the recorded ones to the bit. The
 *        products are the kernels of every LARS step and do not depend on the solver code.
 */
bool repeats_writer_arithmetic(const Inputs& in, const std::map<std::string, std::vector<double>>& values,
                               const std::string& data_name) {
#if defined(__APPLE__) && defined(__aarch64__)
    const Eigen::VectorXd xty = in.X.transpose() * in.y;
    const Eigen::VectorXd dty = in.D.transpose() * in.y;
    const auto same = [](const Eigen::VectorXd& v, const std::vector<double>& r) {
        return static_cast<std::size_t>(v.size()) == r.size() && std::equal(r.begin(), r.end(), v.data());
    };
    return same(xty, values.at(data_name + "|Xty")) && same(dty, values.at(data_name + "|Dty"));
#else
    // Other platforms differ in the compiler (contraction of multiply-adds) or the BLAS (order of sums)
    (void)in;
    (void)values;
    (void)data_name;
    return false;
#endif
}

/** @brief T-ENET whose knot vector can drop its spare capacity, so that one entry more would move its buffer. */
class TENETFullKnots : public TSolverENET {
public:
    using TSolverENET::TSolverENET;

    /** @brief Shrink the capacity of the knot vector to its size. */
    void fill_knot_capacity() { lambda_.shrink_to_fit(); }
};

/** @brief Largest absolute difference of two knot sequences relative to the first knot; infinite for other lengths. */
double knot_dev(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) { return std::numeric_limits<double>::infinity(); }
    double dev = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) { dev = std::max(dev, std::abs(a[i] - b[i])); }
    return a.empty() ? 0.0 : dev / std::max(std::abs(a.front()), 1e-300);
}

/** @brief Folder of the committed archives of T-ENET in the layout of the released versions. */
std::filesystem::path legacy_tenet_dir() { return std::filesystem::path(TREX_TEST_DATA_DIR) / "enet_quartet"; }

/** @brief The text after name|getter| of each line of an expected_values.txt, keyed by name|getter. */
std::map<std::string, std::string> read_expected_text(const std::filesystem::path& file) {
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

/** @brief Actions as the value lines write them, {6}{16}{13 -19}. */
std::string actions_text(const std::vector<std::vector<int>>& actions) {
    std::string out;
    for (const std::vector<int>& a : actions) { out += actions_str(a); }
    return out;
}

/** @brief Every recorded getter of two snapshots equal to the bit, Cp aside (NaN). */
bool same_bits(const Snapshot& a, const Snapshot& b) {
    const auto eq = [](const Eigen::MatrixXd& x, const Eigen::MatrixXd& y) {
        return x.rows() == y.rows() && x.cols() == y.cols() && (x.array() == y.array()).all();
    };
    return a.num_steps == b.num_steps && a.actions == b.actions && a.actives_sorted == b.actives_sorted &&
           a.dropped_sorted == b.dropped_sorted && eq(a.path, b.path) && eq(a.beta_last, b.beta_last) &&
           a.intercepts == b.intercepts && a.rss == b.rss && a.r2 == b.r2 && a.dof == b.dof && a.lambda == b.lambda &&
           (!a.has_alpha || a.alpha == b.alpha);
}

/** @brief Largest absolute difference of two value sequences relative to the largest magnitude of the second. */
template <class A>
double rel_dev(const A& a, const std::vector<double>& b) {
    if (static_cast<std::size_t>(a.size()) != b.size()) { return std::numeric_limits<double>::infinity(); }
    double scale = 1e-300, dev = 0.0;
    for (std::size_t i = 0; i < b.size(); ++i) {
        scale = std::max(scale, std::abs(b[i]));
        dev = std::max(dev, std::abs(a[i] - b[i]));
    }
    return dev / scale;
}

/** @brief The first value of an archive is the format marker (< 0) of the present layout, or lambda2 (>= 0). */
double leading_value(const std::filesystem::path& file) {
    std::ifstream is(file, std::ios::binary);
    cereal::PortableBinaryInputArchive archive(is);
    double v = 0.0;
    archive(v);
    return v;
}

/**
 * @brief One archive of an augmented solver in the released layout: the static load and the load into a built
 *        solver give the getters at the save, both continue to T = 4 as the library before the change of the
 *        route did, and a save writes the present layout, which loads back to the same state.
 */
template <class Pair>
void check_legacy_wrapper(const std::filesystem::path& dir, const std::map<std::string, std::vector<double>>& values,
                          const std::map<std::string, std::string>& text, const PrivateTempDir& tmp,
                          const char* solver, const CaseSpec& cs, double lambda2) {
    using S = typename Pair::Aug;
    const QuartetData& q = low_dim();
    const std::string name = fixture_name(solver, cs, lambda2);
    SCOPED_TRACE(name);
    const std::filesystem::path file = dir / (name + ".bin");
    ASSERT_TRUE(std::filesystem::exists(file)) << file;
    ASSERT_GE(leading_value(file), 0.0) << "not an archive of the released layout";
    const PairInputs in = make_inputs(q, cs, false);
    const TSolverOptions o = case_options(cs, lambda2, false);

    const std::filesystem::path local = local_archive(file, tmp);
    Owned d(in.aug.X, in.aug.D, in.aug.y);
    S loaded = S::load(local.string(), d.Xm, d.Dm);
    Owned d2(in.aug.X, in.aug.D, in.aug.y);
    S built = Pair::template make<S>(d2, q, o);
    built.execute_step(1, true);
    {
        std::ifstream is(local, std::ios::binary);
        cereal::PortableBinaryInputArchive archive(is);
        archive(built);
    }
    const Snapshot at = take_snapshot(loaded, q);
    EXPECT_TRUE(same_bits(take_snapshot(built, q), at)) << "the load into a built solver differs";

    // The getters at the save, to the bit
    EXPECT_EQ(at.num_steps, static_cast<std::size_t>(values.at(name + "|num_steps").at(0)));
    EXPECT_EQ(actions_text(at.actions), text.at(name + "|actions"));
    EXPECT_EQ(rel_dev(at.beta_last, values.at(name + "|beta_last")), 0.0);
    EXPECT_EQ(rel_dev(at.intercepts, values.at(name + "|intercepts")), 0.0);
    // RSS and R2 of the data rows: the recorded inner RSS less the penalty rows of the coefficients at the save
    // (on the inner scale: these archives hold no column scales at lambda2 > 0)
    std::vector<double> rss_data = values.at(name + "|rss");
    ASSERT_EQ(rss_data.size(), static_cast<std::size_t>(at.path.cols()));
    for (std::size_t k = 0; lambda2 > 0.0 && k < rss_data.size(); ++k) {
        const double ridge = Pair::penalty(q, at.path.col(static_cast<Eigen::Index>(k)), lambda2);
        rss_data[k] = std::max(rss_data[k] - ridge, 0.0);
    }
    EXPECT_LE(rel_dev(at.rss, rss_data), lambda2 > 0.0 ? kStatTol : 0.0);
    ASSERT_EQ(at.r2.size(), rss_data.size());
    EXPECT_EQ(at.r2.front(), 0.0);
    for (std::size_t k = 1; k < rss_data.size(); ++k) {
        EXPECT_NEAR(at.r2[k], 1.0 - rss_data[k] / rss_data.front(), kStatTol) << "step " << k;
    }
    std::vector<double> dof(at.dof.begin(), at.dof.end());
    EXPECT_EQ(dof, values.at(name + "|dof"));
    EXPECT_EQ(at.dof.back(), at.actives_sorted.size() + ((o.intercept || o.precentered) ? 1U : 0U));

    // The continuation of the library before the change of the route
    loaded.execute_step(4, true);
    built.execute_step(4, true);
    const Snapshot t4 = take_snapshot(loaded, q);
    EXPECT_TRUE(same_bits(take_snapshot(built, q), t4)) << "the continuations differ";
    EXPECT_EQ(t4.num_steps, static_cast<std::size_t>(values.at(name + "|num_steps_T4").at(0)));
    EXPECT_EQ(actions_text(t4.actions), text.at(name + "|actions_T4"));
    dof.assign(t4.dof.begin(), t4.dof.end());
    EXPECT_EQ(dof, values.at(name + "|dof_T4"));
    EXPECT_LE(rel_dev(t4.beta_last, values.at(name + "|beta_last_T4")), kTol);
    EXPECT_LE(rel_dev(t4.intercepts, values.at(name + "|intercepts_T4")), kTol);

    // Where the present route builds the same system (lambda2 = 0, or the reader flags of case A), a fresh run
    // continues alike; the archives of case B at lambda2 > 0 keep the scale of their time
    if (lambda2 == 0.0 || cs.kind == CaseKind::A) {
        Owned d3(in.aug.X, in.aug.D, in.aug.y);
        S fresh = Pair::template make<S>(d3, q, o);
        fresh.execute_step(4, true);
        const Snapshot f4 = take_snapshot(fresh, q);
        EXPECT_EQ(cmp_actions(f4, t4).status, Status::EQUAL);
        EXPECT_EQ(cmp_path(f4, t4).status, Status::EQUAL);
        EXPECT_EQ(cmp_dof(f4, t4).status, Status::EQUAL);
        if (o.intercept) {
            EXPECT_LE(rel_dev(f4.intercepts, t4.intercepts), kTol);
        }
    }

    // A save writes the present layout, which loads back to the same state and bytes
    const std::filesystem::path again = tmp.file(name + "_again.bin");
    loaded.save(again.string());
    EXPECT_EQ(leading_value(again), Pair::kArchiveFormat);
    S back = S::load(again.string(), d.Xm, d.Dm);
    EXPECT_TRUE(same_bits(take_snapshot(back, q), t4)) << "the present layout does not load back";
    const std::filesystem::path twice = tmp.file(name + "_twice.bin");
    back.save(twice.string());
    EXPECT_TRUE(file_bytes(again) == file_bytes(twice)) << "a second save changes the bytes";
}

} // namespace

// ========================================================================================
// Tests
// ========================================================================================

/** @brief P1 in case A; the full paths reach LASSO drops and the bound of |A|. */
TEST(TSolverENETQuartet, P1CaseA) {
    const Coverage c = run_pair<PairEN>(grid(CaseKind::A, kBothModes, {true, false}));
    EXPECT_GT(c.drop_cells, 0) << "no cell with a LASSO drop and equal actions";
    EXPECT_GT(c.bound_cells, 0) << "no cell at the bound of |A| with equal actions";
}

/** @brief P1 in case B: raw data, the default flags, L2 and z-score. */
TEST(TSolverENETQuartet, P1CaseB) { run_pair<PairEN>(grid(CaseKind::B, kBothModes, {true, false})); }

/** @brief P1 with the inputs and flags of T-Rex+GVS. */
TEST(TSolverENETQuartet, P1CaseCs) { run_pair<PairEN>(grid(CaseKind::Cs, kBothModes, {true})); }

/** @brief P1 with the flags and the tolerance of the base selector. */
TEST(TSolverENETQuartet, P1CaseDs) { run_pair<PairEN>(grid(CaseKind::Ds, kBothModes, {true})); }

/** @brief P1 with a T-LARS inner solver in the augmented solver. */
TEST(TSolverENETQuartet, P1Lars) { run_pair<PairEN>(grid(CaseKind::Lars, {TSolverScalingMode::L2}, {true})); }

/** @brief P1 on raw data under every other combination of normalize, intercept and precentered. */
TEST(TSolverENETQuartet, P1FlagGrid) { run_pair<PairEN>(flag_grid()); }

/** @brief P2 in case A; the full paths reach LASSO drops and the bound of |A|. */
TEST(TSolverENETQuartet, P2CaseA) {
    const Coverage c = run_pair<PairIEN>(grid(CaseKind::A, kBothModes, {true, false}));
    EXPECT_GT(c.drop_cells, 0) << "no cell with a LASSO drop and equal actions";
    EXPECT_GT(c.bound_cells, 0) << "no cell at the bound of |A| with equal actions";
}

/** @brief P2 in case B: raw data, the default flags, L2 and z-score. */
TEST(TSolverENETQuartet, P2CaseB) { run_pair<PairIEN>(grid(CaseKind::B, kBothModes, {true, false})); }

/** @brief P2 with the inputs and flags of T-Rex+GVS (raw dummies and intercept = true on TSolverIENETAug). */
TEST(TSolverENETQuartet, P2CaseCs) { run_pair<PairIEN>(grid(CaseKind::Cs, kBothModes, {true})); }

/** @brief P2 with the flags and the tolerance of the base selector. */
TEST(TSolverENETQuartet, P2CaseDs) { run_pair<PairIEN>(grid(CaseKind::Ds, kBothModes, {true})); }

/** @brief P2 with a T-LARS inner solver in the augmented solver. */
TEST(TSolverENETQuartet, P2Lars) { run_pair<PairIEN>(grid(CaseKind::Lars, {TSolverScalingMode::L2}, {true})); }

/** @brief P2 on raw data under every other combination of normalize, intercept and precentered. */
TEST(TSolverENETQuartet, P2FlagGrid) { run_pair<PairIEN>(flag_grid()); }

/** @brief Every known-cell pattern has the seven fields of a key and a reason; a malformed one never matches. */
TEST(TSolverENETQuartet, KnownCellsAreWellFormed) {
    for (const KnownCell& c : kKnownCells) {
        EXPECT_EQ(split_key(c.pattern).size(), 7U) << c.pattern;
        EXPECT_FALSE(std::string(c.reason).empty()) << c.pattern;
    }
}

/** @brief get_lambda() holds k values for k steps, on every solver that has it, the wrappers included. */
TEST(TSolverENETQuartet, LambdaLengthMatchesSteps) {
    const trex::utils::logging::ScopedWarningsOff quiet(!verbose());
    const QuartetData& q = low_dim();
    Eigen::SparseMatrix<double> K(q.p, q.p);
    K.setIdentity();
    const std::vector<std::pair<std::string, int>> runs = {{"T3", 3}, {"T8", 8}, {"full", 0}};
    for (const auto& [run, T] : runs) {
        const bool early = T > 0;
        const auto T_stop = static_cast<std::size_t>(T);
        // lambda2 = 0.1 as the cell lines name it; T-LARS and T-LASSO ignore it
        TSolverOptions o;
        o.lambda2 = 0.1;
        {
            Owned d(q.X_raw, q.D_raw, q.y_raw);
            TSolverLARS s(d.Xm, d.Dm, d.ym, o);
            s.execute_step(T_stop, early);
            record_lambda_length("TLARS", "-", "-", s, run);
        }
        {
            Owned d(q.X_raw, q.D_raw, q.y_raw);
            TSolverLASSO s(d.Xm, d.Dm, d.ym, o);
            s.execute_step(T_stop, early);
            record_lambda_length("TLASSO", "-", "-", s, run);
        }
        {
            Owned d(q.X_raw, q.D_raw, q.y_raw);
            TSolverENET s(d.Xm, d.Dm, d.ym, o);
            s.execute_step(T_stop, early);
            record_lambda_length("TENET", "0.1", "+0.1", s, run);
        }
        {
            Owned d(q.X_raw, q.D_raw, q.y_raw);
            TSolverENETAug s(d.Xm, d.Dm, d.ym, o);
            s.execute_step(T_stop, early);
            record_lambda_length("TENETAug", "0.1", "+0.1", s, run);
        }
        {
            Owned d(q.X_raw, q.D_raw, q.y_raw);
            TSolverIENET s(d.Xm, d.Dm, d.ym, q.groups, o);
            s.execute_step(T_stop, early);
            record_lambda_length("TIENET", "0.1", "+0.1", s, run);
        }
        {
            Owned d(q.X_raw, q.D_raw, q.y_raw);
            TSolverIENETAug s(d.Xm, d.Dm, d.ym, q.groups, o);
            s.execute_step(T_stop, early);
            record_lambda_length("TIENETAug", "0.1", "+0.1", s, run);
        }
        {
            Owned d(q.X_raw, q.D_raw, q.y_raw);
            TSolverTIKNET s(d.Xm, d.Dm, d.ym, K, o);
            s.execute_step(T_stop, early);
            record_lambda_length("TIKNET", "0.1", "+0.1", s, run);
        }
    }
    std::cout.flush();
}

/**
 * @brief Write archives at T = 2 of the four solvers, with their getter values, into TREX_QUARTET_FIXTURE_DIR,
 *        so that a later save format can be tested against files of the present one. The committed T-ENET
 *        archives under cpp/tests/data/enet_quartet are frozen: this test wrote them with the library of commit
 *        2dcd4745, whose lambda line held k + 1 values, and it does not regenerate them.
 */
TEST(TSolverENETQuartet, WriteLegacyFixture) {
    const char* dir = std::getenv("TREX_QUARTET_FIXTURE_DIR");
    if (dir == nullptr || *dir == '\0') {
        GTEST_SKIP() << "TREX_QUARTET_FIXTURE_DIR not set: no archives written";
    }
    const trex::utils::logging::ScopedWarningsOff quiet(!verbose());
    const std::filesystem::path out(dir);
    std::filesystem::create_directories(out);
    std::ofstream values(out / "expected_values.txt");
    values << "# Archives at T = 2, written by test_tsolvers_enet_quartet (WriteLegacyFixture).\n"
           << "# Data: make_data(n = 60, L = 20, seed 20261207) of the harness, p = 20, groups j / 4.\n"
           << "# Case A: pre-normalized X and D, centered y, normalize = intercept = false, precentered = true.\n"
           << "# Case B: raw X, D and y, normalize = intercept = true, precentered = false.\n"
           << "# A loader of a case-B archive of a pathwise solver passes X and D preprocessed by a writer.\n"
           << "# Lines: name|getter|values, doubles with 17 significant digits.\n";
    const CaseSpec a{CaseKind::A, false, TSolverScalingMode::L2, true};
    const CaseSpec b{CaseKind::B, false, TSolverScalingMode::L2, false};
    for (const CaseSpec& cs : {a, b}) {
        for (double lambda2 : {0.0, 0.1}) {
            write_fixture<PairEN, TSolverENET>(out, values, "TENET", cs, lambda2);
            write_fixture<PairEN, TSolverENETAug>(out, values, "TENETAug", cs, lambda2);
            write_fixture<PairIEN, TSolverIENET>(out, values, "TIENET", cs, lambda2);
            write_fixture<PairIEN, TSolverIENETAug>(out, values, "TIENETAug", cs, lambda2);
        }
    }
    values.flush();
    EXPECT_TRUE(values.good());
}

/**
 * @brief The committed T-ENET archives of the released layout (k knots and the current lambda1 in one slot) load
 *        with their knots and alpha bit for bit and save back to the same bytes, the text of the tie rng aside
 *        (to the last byte under libc++, which wrote them). They continue to T = 4 as a straight run does, and
 *        on a platform that repeats the writer's arithmetic (repeats_writer_arithmetic) to the values that the
 *        library of commit 2dcd4745 reached from them, to the bit. Elsewhere the last bits may differ.
 */
TEST(TSolverENETQuartet, LegacyTENETArchives) {
    const trex::utils::logging::ScopedWarningsOff quiet(!verbose());
    const std::filesystem::path dir = legacy_tenet_dir();
    const std::map<std::string, std::vector<double>> values = read_expected_values(dir / "expected_values.txt");
    ASSERT_FALSE(values.empty()) << "no values in " << dir;
    const PrivateTempDir tmp;
    const QuartetData& q = low_dim();
    const CaseSpec a{CaseKind::A, false, TSolverScalingMode::L2, true};
    const CaseSpec b{CaseKind::B, false, TSolverScalingMode::L2, false};
    int archives = 0;
    int bitwise = 0;
    for (const CaseSpec& cs : {a, b}) {
        for (double lambda2 : {0.0, 0.1}) {
            const std::string name = fixture_name("TENET", cs, lambda2);
            SCOPED_TRACE(name);
            const std::filesystem::path file = dir / (name + ".bin");
            ASSERT_TRUE(std::filesystem::exists(file)) << file;
            const std::vector<double>& slot = values.at(name + "|lambda");
            const auto k = static_cast<std::size_t>(values.at(name + "|num_steps").at(0));
            const double alpha = values.at(name + "|alpha").at(0);
            ASSERT_EQ(slot.size(), k + 1) << "the archive holds the knots and the current lambda1";
            const std::vector<double> knots(slot.begin(), slot.end() - 1);

            // A writer in case B: the archive then reads X and D as the writer preprocessed them
            const PairInputs in = make_inputs(q, cs, false);
            const std::string data_name = "data_" + case_name(cs) + "_" + scaling_name(cs.scaling) + "_" +
                                          (cs.y_centered ? "c" : "u");
            const bool same_bits = repeats_writer_arithmetic(in.path, values, data_name);
            const TSolverOptions o = case_options(cs, lambda2, false);
            Owned d(in.path.X, in.path.D, in.path.y);
            TSolverENET straight(d.Xm, d.Dm, d.ym, o);
            TSolverENET loaded = TSolverENET::load(local_archive(file, tmp).string(), d.Xm, d.Dm);

            // The slot splits into the knots and the current lambda1
            EXPECT_EQ(loaded.get_num_steps(), k);
            EXPECT_EQ(loaded.get_lambda(), knots);
            EXPECT_EQ(loaded.get_alpha(), alpha);
            const std::filesystem::path again = tmp.file(name + ".bin");
            loaded.save(again.string());
            const std::string archived = file_bytes(file);
            const std::string resaved = without_archive_head(file_bytes(again));   // a save writes the head
            const std::string portable = without_rng_text(archived);
            ASSERT_FALSE(portable.empty()) << "no rng text in the archive";
            EXPECT_TRUE(without_rng_text(resaved) == portable) << "a save changes the bytes of the archive";
#if defined(_LIBCPP_VERSION)
            EXPECT_TRUE(resaved == archived) << "a save changes the rng text of the archive";
#endif

            // A straight run takes each knot as the level its step uses, the archive the recursion
            straight.execute_step(2, true);
            ASSERT_EQ(straight.get_num_steps(), k);
            EXPECT_LE(knot_dev(straight.get_lambda(), knots), kLambdaTol);
            EXPECT_NEAR(straight.get_alpha(), alpha, kLambdaTol);

            // Both continue to T = 4 on one path
            loaded.execute_step(4, true);
            straight.execute_step(4, true);
            EXPECT_GT(loaded.get_num_steps(), k);
            EXPECT_EQ(loaded.get_actions(), straight.get_actions());
            EXPECT_EQ(loaded.get_lambda().size(), loaded.get_num_steps());
            EXPECT_LE(knot_dev(loaded.get_lambda(), straight.get_lambda()), kLambdaTol);
            EXPECT_NEAR(loaded.get_alpha(), straight.get_alpha(), kLambdaTol);
            const Eigen::MatrixXd pl = loaded.get_beta_path().dense();
            const Eigen::MatrixXd ps = straight.get_beta_path().dense();
            ASSERT_EQ(pl.cols(), ps.cols());
            EXPECT_LE((pl - ps).cwiseAbs().maxCoeff(), kTol * ps.cwiseAbs().maxCoeff());

            // The values that the library of commit 2dcd4745 reached from the archive, to the bit
            const std::vector<double>& last = values.at(name + "|beta_last_T4");
            EXPECT_EQ(loaded.get_num_steps(), static_cast<std::size_t>(values.at(name + "|num_steps_T4").at(0)));
            ASSERT_EQ(static_cast<std::size_t>(pl.rows()), last.size());
            if (same_bits) {
                EXPECT_EQ(loaded.get_alpha(), values.at(name + "|alpha_T4").at(0));
                for (Eigen::Index r = 0; r < pl.rows(); ++r) {
                    EXPECT_EQ(pl(r, pl.cols() - 1), last[static_cast<std::size_t>(r)]) << "row " << r;
                }
                ++bitwise;
            }
            ++archives;
        }
    }
    EXPECT_EQ(archives, 4);
    std::cout << "[ INFO     ] continuations compared to the bit: " << bitwise << " of " << archives
              << (bitwise < archives ? " (the arithmetic of this platform differs from the writer's)" : "") << "\n";
}

/**
 * @brief A save leaves the knots in the buffer that get_lambda() returns, also when the knot vector has no spare
 *        capacity, and the file loads back to the same knots and alpha.
 */
TEST(TSolverENETQuartet, TENETSaveKeepsTheKnotBuffer) {
    const trex::utils::logging::ScopedWarningsOff quiet(!verbose());
    const PrivateTempDir tmp;
    const std::filesystem::path file = tmp.file("knots.bin");
    const QuartetData& q = low_dim();
    const CaseSpec a{CaseKind::A, false, TSolverScalingMode::L2, true};
    const PairInputs in = make_inputs(q, a, false);
    Owned d(in.path.X, in.path.D, in.path.y);
    TENETFullKnots s(d.Xm, d.Dm, d.ym, case_options(a, 0.1, false));
    for (std::size_t T = 1; T <= 4; ++T) {
        s.execute_step(T, true);
        s.fill_knot_capacity();
        const std::vector<double> knots = s.get_lambda();
        const double* at = s.get_lambda().data();
        s.save(file.string());
        EXPECT_EQ(s.get_lambda().data(), at) << "k=" << s.get_num_steps();
        EXPECT_EQ(s.get_lambda(), knots);
        const TSolverENET back = TSolverENET::load(file.string(), d.Xm, d.Dm);
        EXPECT_EQ(back.get_lambda(), knots);
        EXPECT_EQ(back.get_alpha(), s.get_alpha());
    }
}

/**
 * @brief An archive saved before the first step holds an empty lambda slot, as the released versions write it:
 *        it loads with no knot and alpha 1, and continues as the fresh solver does.
 */
TEST(TSolverENETQuartet, UnrunTENETArchive) {
    const trex::utils::logging::ScopedWarningsOff quiet(!verbose());
    const PrivateTempDir tmp;
    const std::filesystem::path file = tmp.file("unrun.bin");
    const QuartetData& q = low_dim();
    const CaseSpec a{CaseKind::A, false, TSolverScalingMode::L2, true};
    const PairInputs in = make_inputs(q, a, false);
    const TSolverOptions o = case_options(a, 0.1, false);
    Owned d(in.path.X, in.path.D, in.path.y);
    TSolverENET fresh(d.Xm, d.Dm, d.ym, o);
    EXPECT_EQ(fresh.get_alpha(), 1.0);
    fresh.save(file.string());

    TSolverENET loaded = TSolverENET::load(file.string(), d.Xm, d.Dm);
    EXPECT_EQ(loaded.get_num_steps(), 0U);
    EXPECT_TRUE(loaded.get_lambda().empty());
    EXPECT_EQ(loaded.get_alpha(), 1.0);

    loaded.execute_step(4, true);
    fresh.execute_step(4, true);
    ASSERT_GT(loaded.get_num_steps(), 0U);
    EXPECT_EQ(loaded.get_actions(), fresh.get_actions());
    EXPECT_EQ(loaded.get_lambda(), fresh.get_lambda());
    EXPECT_EQ(loaded.get_lambda().size(), loaded.get_num_steps());
    EXPECT_EQ(loaded.get_alpha(), fresh.get_alpha());
    EXPECT_TRUE(loaded.get_beta_path().dense() == fresh.get_beta_path().dense());
}

/**
 * @brief A lambda slot that fits neither layout is refused: here the k knots alone, as T-LASSO writes its slot,
 *        followed by the fields of T-ENET.
 */
TEST(TSolverENETQuartet, TENETArchiveWithoutTheCurrentLambda1IsRefused) {
    const trex::utils::logging::ScopedWarningsOff quiet(!verbose());
    const PrivateTempDir tmp;
    const std::filesystem::path file = tmp.file("knots_only.bin");
    const QuartetData& q = low_dim();
    const CaseSpec a{CaseKind::A, false, TSolverScalingMode::L2, true};
    const PairInputs in = make_inputs(q, a, false);
    const double lambda2 = 0.1;
    const TSolverOptions o = case_options(a, lambda2, false);
    Owned d(in.path.X, in.path.D, in.path.y);
    TSolverLASSO lasso(d.Xm, d.Dm, d.ym, o);
    lasso.execute_step(2, true);
    ASSERT_GT(lasso.get_num_steps(), 0U);
    ASSERT_EQ(lasso.get_lambda().size(), lasso.get_num_steps());
    {
        std::ofstream os(file, std::ios::binary);
        cereal::PortableBinaryOutputArchive archive(os);
        const double d1 = std::sqrt(lambda2), d2 = 1.0 / std::sqrt(1.0 + lambda2), l1norm = 0.0;
        archive(lasso);
        archive(lambda2, d1, d2, l1norm);
    }
    // In the released layout, without the head and its class name, as a TENET archive of 1.0.3 begins
    {
        const std::string legacy = without_archive_head(file_bytes(file));
        std::ofstream os(file, std::ios::binary | std::ios::trunc);
        os << legacy;
    }
    try {
        (void)TSolverENET::load(file.string(), d.Xm, d.Dm);
        ADD_FAILURE() << "an archive with k knots and no current lambda1 loaded";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("lambda values"), std::string::npos) << e.what();
    }
}

/**
 * @brief The archives of the two augmented solvers in the released layout (cpp/tests/data/enet_quartet, cases A and
 *        B at lambda2 of 0 and 0.1) migrate on load: the getters at the save and the continuation to T = 4 are
 *        those of the library before the change of the route, and a save writes the present layout.
 */
TEST(TSolverENETQuartet, LegacyWrapperArchives) {
    const trex::utils::logging::ScopedWarningsOff quiet(!verbose());
    const std::filesystem::path dir = legacy_tenet_dir();
    const std::map<std::string, std::vector<double>> values = read_expected_values(dir / "expected_values.txt");
    const std::map<std::string, std::string> text = read_expected_text(dir / "expected_values.txt");
    const PrivateTempDir tmp;
    const CaseSpec a{CaseKind::A, false, TSolverScalingMode::L2, true};
    const CaseSpec b{CaseKind::B, false, TSolverScalingMode::L2, false};
    for (const CaseSpec& cs : {a, b}) {
        for (double lambda2 : {0.0, 0.1}) {
            check_legacy_wrapper<PairEN>(dir, values, text, tmp, "TENETAug", cs, lambda2);
            check_legacy_wrapper<PairIEN>(dir, values, text, tmp, "TIENETAug", cs, lambda2);
        }
    }
}

/**
 * @brief Archives of the released layout on the high-dimensional data at lambda2 = 0.1 count the intercept in the
 *        inner solver after the load: the DoF stay |A| + 1, the active set of TSolverIENETAug stays within the row
 *        bound n - 1 + M, and the continued path is that of a fresh run of the present route, up to the step
 *        before the bound (case B in actions and DoF, its coefficients keep the standardized scale of their time).
 *        TSolverENETAug continues to T = 4 as the library before the change did.
 */
TEST(TSolverENETQuartet, LegacyWrapperArchivesTakeTheRowBound) {
    const trex::utils::logging::ScopedWarningsOff quiet(!verbose());
    const std::filesystem::path dir = legacy_tenet_dir();
    const std::map<std::string, std::vector<double>> values = read_expected_values(dir / "expected_values.txt");
    const std::map<std::string, std::string> text = read_expected_text(dir / "expected_values.txt");
    const PrivateTempDir tmp;
    const QuartetData& q = high_dim();
    const double lambda2 = 0.1;
    const auto bound = static_cast<std::size_t>(q.n - 1 + PairIEN::num_groups(q));
    const CaseSpec a{CaseKind::A, true, TSolverScalingMode::L2, true};
    const CaseSpec b{CaseKind::B, true, TSolverScalingMode::L2, false};
    for (const CaseSpec& cs : {a, b}) {
        const std::string name = fixture_name("TIENETAug", cs, lambda2);
        SCOPED_TRACE(name);
        const PairInputs in = make_inputs(q, cs, false);
        const TSolverOptions o = case_options(cs, lambda2, false);
        Owned d(in.aug.X, in.aug.D, in.aug.y);
        TSolverIENETAug loaded = TSolverIENETAug::load(local_archive(dir / (name + ".bin"), tmp).string(), d.Xm,
                                                        d.Dm);
        const Snapshot at = take_snapshot(loaded, q);
        EXPECT_EQ(actions_text(at.actions), text.at(name + "|actions"));
        EXPECT_EQ(rel_dev(at.beta_last, values.at(name + "|beta_last")), 0.0);
        std::vector<double> dof(at.dof.begin(), at.dof.end());
        EXPECT_EQ(dof, values.at(name + "|dof"));

        loaded.execute_step(0, false);
        const Snapshot full = take_snapshot(loaded, q);
        EXPECT_EQ(full.dof.back(), full.actives_sorted.size() + 1);
        for (Eigen::Index k = 0; k < full.path.cols(); ++k) {
            EXPECT_LE(static_cast<std::size_t>((full.path.col(k).array() != 0.0).count()), bound) << "step " << k;
        }

        Owned d2(in.aug.X, in.aug.D, in.aug.y);
        TSolverIENETAug fresh(d2.Xm, d2.Dm, d2.ym, q.groups, o);
        fresh.execute_step(0, false);
        const Snapshot ff = take_snapshot(fresh, q);
        const std::size_t at_bound = bound_step<PairIEN>(q, o, ff);
        ASSERT_GT(at_bound, 0U) << "the fresh path does not reach the row bound";
        const Snapshot fc = cut_snapshot(ff, at_bound - 1, q, lambda2, o.tol);
        const Snapshot lc = cut_snapshot(full, at_bound - 1, q, lambda2, o.tol);
        EXPECT_EQ(cmp_actions(fc, lc).status, Status::EQUAL) << cmp_actions(fc, lc).detail;
        EXPECT_EQ(cmp_dof(fc, lc).status, Status::EQUAL) << cmp_dof(fc, lc).detail;
        // An archive of case B holds no statistics and keeps the standardized scale of its time
        if (cs.kind == CaseKind::A) {
            EXPECT_EQ(cmp_path(fc, lc).status, Status::EQUAL) << cmp_path(fc, lc).detail;
        }
    }

    // TSolverENETAug, whose bound stays p + L
    const std::string name = fixture_name("TENETAug", a, lambda2);
    SCOPED_TRACE(name);
    const PairInputs in = make_inputs(q, a, false);
    Owned d(in.aug.X, in.aug.D, in.aug.y);
    TSolverENETAug loaded = TSolverENETAug::load(local_archive(dir / (name + ".bin"), tmp).string(), d.Xm, d.Dm);
    std::vector<double> dof(loaded.get_dof().begin(), loaded.get_dof().end());
    EXPECT_EQ(dof, values.at(name + "|dof"));
    loaded.execute_step(4, true);
    const Snapshot t4 = take_snapshot(loaded, q);
    EXPECT_EQ(actions_text(t4.actions), text.at(name + "|actions_T4"));
    dof.assign(t4.dof.begin(), t4.dof.end());
    EXPECT_EQ(dof, values.at(name + "|dof_T4"));
    EXPECT_LE(rel_dev(t4.beta_last, values.at(name + "|beta_last_T4")), kTol);
}

/**
 * @brief Degenerate columns, a constant one in X and in D, stay out of the inner problem of both augmented solvers:
 *        they share the drop set of the pathwise twin from the start, and the paths agree (with T-LASSO inside).
 *        The drop warnings appear once, also after further steps and a save and load.
 */
TEST(TSolverENETQuartet, DroppedColumnsStayOutOfTheInnerProblem) {
    const trex::utils::logging::ScopedWarningsOff quiet(!verbose());
    const PrivateTempDir tmp;
    const QuartetData& q = low_dim();
    Inputs in{q.X_raw, q.D_raw, q.y_raw};
    in.X.col(3).setConstant(7.0);
    in.D.col(5).setConstant(-2.0);
    const std::vector<std::size_t> expected = {3, static_cast<std::size_t>(q.p) + 5};
    const std::string warning = "column 3 (0-based) has a variance below the tolerance and was dropped.";
    const auto count = [&](const std::vector<std::string>& w) { return std::count(w.begin(), w.end(), warning); };
    for (bool use_lars : {false, true}) {
        for (double lambda2 : {0.0, 0.1}) {
            SCOPED_TRACE(::testing::Message() << "use_lars " << use_lars << ", lambda2 " << lambda2);
            TSolverOptions o;
            o.lambda2 = lambda2;
            o.tenet_aug_use_lars = use_lars;
            Owned dp(in.X, in.D, in.y), da(in.X, in.D, in.y), dq(in.X, in.D, in.y), db(in.X, in.D, in.y);
            TSolverENET en(dp.Xm, dp.Dm, dp.ym, o);
            TSolverENETAug en_aug(da.Xm, da.Dm, da.ym, o);
            TSolverIENET ien(dq.Xm, dq.Dm, dq.ym, q.groups, o);
            TSolverIENETAug ien_aug(db.Xm, db.Dm, db.ym, q.groups, o);
            EXPECT_EQ(en.get_dropped_indices(), expected);
            EXPECT_EQ(en_aug.get_dropped_indices(), expected);
            EXPECT_EQ(ien.get_dropped_indices(), expected);
            EXPECT_EQ(ien_aug.get_dropped_indices(), expected);
            for (std::size_t T : {std::size_t{3}, std::size_t{8}}) {
                en.execute_step(T, true);
                en_aug.execute_step(T, true);
                ien.execute_step(T, true);
                ien_aug.execute_step(T, true);
            }
            EXPECT_EQ(count(en_aug.get_warnings()), 1);
            EXPECT_EQ(count(ien_aug.get_warnings()), 1);
            EXPECT_EQ(en_aug.get_dropped_indices(), en.get_dropped_indices());
            EXPECT_EQ(ien_aug.get_dropped_indices(), ien.get_dropped_indices());
            if (!use_lars) {
                const Snapshot sp = take_snapshot(en, q), sa = take_snapshot(en_aug, q);
                EXPECT_EQ(cmp_actions(sp, sa).status, Status::EQUAL) << cmp_actions(sp, sa).detail;
                EXPECT_EQ(cmp_path(sp, sa).status, Status::EQUAL) << cmp_path(sp, sa).detail;
                const Snapshot ip = take_snapshot(ien, q), ia = take_snapshot(ien_aug, q);
                EXPECT_EQ(cmp_actions(ip, ia).status, Status::EQUAL) << cmp_actions(ip, ia).detail;
                EXPECT_EQ(cmp_path(ip, ia).status, Status::EQUAL) << cmp_path(ip, ia).detail;
            }
            for (const Eigen::VectorXd& beta : {en_aug.get_beta(-1), ien_aug.get_beta(-1)}) {
                EXPECT_EQ(beta(3), 0.0);
                EXPECT_EQ(beta(q.p + 5), 0.0);
            }

            // The load keeps the wrapper's drops and warnings without a second copy of the inner ones
            const std::filesystem::path file = tmp.file("dropped.bin");
            ien_aug.save(file.string());
            TSolverIENETAug back = TSolverIENETAug::load(file.string(), db.Xm, db.Dm);
            EXPECT_EQ(back.get_dropped_indices(), ien_aug.get_dropped_indices());
            EXPECT_EQ(back.get_warnings(), ien_aug.get_warnings());
            back.execute_step(10, true);
            ien_aug.execute_step(10, true);
            EXPECT_EQ(back.get_warnings(), ien_aug.get_warnings());
            EXPECT_EQ(count(back.get_warnings()), 1);
        }
    }
}

/**
 * @brief The twins speak in one voice. An augmented solver runs an inner T-LASSO or T-LARS, and an error or a
 *        warning of that inner solver carries the tag of the augmented solver, with the sentence of the
 *        pathwise twin. The record of the warnings holds the sentence alone. A saved state holds no tag,
 *        so the same holds for a loaded twin, and a setter of a twin speaks under the tag as well.
 */
TEST(TSolverENETQuartet, TheInnerSolverSpeaksUnderTheTagOfItsWrapper) {
    const QuartetData& q = low_dim();
    Inputs in{q.X_raw, q.D_raw, q.y_raw};
    in.X.col(1) = in.X.col(0);  // a duplicate predictor: collinear at lambda2 = 0
    const std::string collinear = " (0-based) is collinear with the active set and was dropped.";
    // The text of a step beyond the path, without the tag and without the length of the path
    const auto refusal = [](const auto& solver, const std::string& tag) -> std::string {
        try {
            (void)solver.get_beta(9999);
        } catch (const std::out_of_range& e) {
            const std::string text = e.what();
            const std::string head = tag + ": get_beta(): step must be in [0, ";
            const std::string tail = "]. Got: 9999";
            const bool fits = text.rfind(head, 0) == 0 && text.size() > head.size() + tail.size() &&
                              text.compare(text.size() - tail.size(), tail.size(), tail) == 0;
            return fits ? "as expected" : text;
        }
        return "no error";
    };
    // The printed warnings of one solver on the collinear copy, as "<tag>: variable <j><collinear>"
    const auto printed_by = [&](const std::vector<std::string>& printed, const std::string& tag) {
        return std::count_if(printed.begin(), printed.end(), [&](const std::string& text) {
            return text.rfind(tag + ": variable ", 0) == 0 && text.size() > collinear.size() &&
                   text.compare(text.size() - collinear.size(), collinear.size(), collinear) == 0;
        });
    };
    // The two setters with a check: both refuse under the tag, and the solver keeps its values
    const auto setter_refusals = [](auto& solver, const std::string& tag) -> std::string {
        const int threads = solver.get_num_threads();
        try {
            solver.set_tolerance(-1.0);
            return "set_tolerance(-1) passed";
        } catch (const std::invalid_argument& e) {
            if (e.what() != tag + ": tol must be positive and finite. Got: -1") { return e.what(); }
        }
        try {
            solver.set_num_threads(0);
            return "set_num_threads(0) passed";
        } catch (const std::invalid_argument& e) {
            if (e.what() != tag + ": n_threads must be >= 1. Got: 0") { return e.what(); }
        }
        return solver.get_num_threads() == threads ? "as expected" : "the thread budget moved";
    };
    for (bool use_lars : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "use_lars " << use_lars);
        TSolverOptions o;
        o.lambda2 = 0.0;
        o.tenet_aug_use_lars = use_lars;
        Owned dp(in.X, in.D, in.y), da(in.X, in.D, in.y), dq(in.X, in.D, in.y), db(in.X, in.D, in.y);
        trex::utils::logging::ScopedWarningCollector collector;
        TSolverENET en(dp.Xm, dp.Dm, dp.ym, o);
        TSolverENETAug en_aug(da.Xm, da.Dm, da.ym, o);
        TSolverIENET ien(dq.Xm, dq.Dm, dq.ym, q.groups, o);
        TSolverIENETAug ien_aug(db.Xm, db.Dm, db.ym, q.groups, o);
        en.execute_step(4, true);
        en_aug.execute_step(4, true);
        ien.execute_step(4, true);
        ien_aug.execute_step(4, true);

        // An error that the inner solver raises
        EXPECT_EQ(refusal(en, "TENET"), "as expected");
        EXPECT_EQ(refusal(en_aug, "TENETAug"), "as expected");
        EXPECT_EQ(refusal(ien, "TIENET"), "as expected");
        EXPECT_EQ(refusal(ien_aug, "TIENETAug"), "as expected");

        // A warning that the inner solver prints: under the tag of its wrapper, never under its own
        const std::vector<std::string> printed = collector.take();
        for (const char* tag : {"TENET", "TENETAug", "TIENET", "TIENETAug"}) {
            EXPECT_EQ(printed_by(printed, tag), 1) << tag;
        }
        for (const std::string& text : printed) {
            EXPECT_NE(text.rfind("TLASSO: ", 0), 0u) << text;
            EXPECT_NE(text.rfind("TLARS: ", 0), 0u) << text;
        }

        // The record holds the sentence alone, the same one in a twin pair with T-LASSO inside
        const auto recorded = [&](const std::vector<std::string>& warnings) {
            std::vector<std::string> out;
            for (const std::string& text : warnings) {
                if (text.rfind("variable ", 0) == 0) { out.push_back(text); }
            }
            return out;
        };
        EXPECT_EQ(recorded(en_aug.get_warnings()).size(), 1u);
        EXPECT_EQ(recorded(ien_aug.get_warnings()).size(), 1u);
        if (!use_lars) {
            EXPECT_EQ(recorded(en_aug.get_warnings()), recorded(en.get_warnings()));
            EXPECT_EQ(recorded(ien_aug.get_warnings()), recorded(ien.get_warnings()));
        }

        // A setter of a twin checks under the tag, on the wrapper and on its inner solver
        EXPECT_EQ(setter_refusals(en_aug, "TENETAug"), "as expected");
        EXPECT_EQ(setter_refusals(ien_aug, "TIENETAug"), "as expected");

        // The same after a load: twins saved before their first step, loaded and run
        const PrivateTempDir tmp;
        Owned ds(in.X, in.D, in.y), dt(in.X, in.D, in.y);
        TSolverENETAug en_saved(ds.Xm, ds.Dm, ds.ym, o);
        TSolverIENETAug ien_saved(dt.Xm, dt.Dm, dt.ym, q.groups, o);
        en_saved.save(tmp.file("en_aug.bin").string());
        ien_saved.save(tmp.file("ien_aug.bin").string());
        TSolverENETAug en_back = TSolverENETAug::load(tmp.file("en_aug.bin").string(), ds.Xm, ds.Dm);
        TSolverIENETAug ien_back = TSolverIENETAug::load(tmp.file("ien_aug.bin").string(), dt.Xm, dt.Dm);
        (void)collector.take();
        en_back.execute_step(4, true);
        ien_back.execute_step(4, true);
        EXPECT_EQ(refusal(en_back, "TENETAug"), "as expected");
        EXPECT_EQ(refusal(ien_back, "TIENETAug"), "as expected");
        const std::vector<std::string> printed_back = collector.take();
        EXPECT_EQ(printed_back.size(), 2u);
        EXPECT_EQ(printed_by(printed_back, "TENETAug"), 1);
        EXPECT_EQ(printed_by(printed_back, "TIENETAug"), 1);
        EXPECT_EQ(recorded(en_back.get_warnings()).size(), 1u);
        EXPECT_EQ(recorded(ien_back.get_warnings()).size(), 1u);
        EXPECT_EQ(setter_refusals(en_back, "TENETAug"), "as expected");
        EXPECT_EQ(setter_refusals(ien_back, "TIENETAug"), "as expected");
    }
}

/**
 * @brief A loaded inner solver speaks under the tag of its wrapper from its first check on. The file is spliced:
 *        the wrapper part of a twin on 20 predictors with the inner T-LASSO of a twin on 10, which the reconnect
 *        of the inner solver refuses during the load.
 */
TEST(TSolverENETQuartet, TheInnerSolverOfALoadSpeaksUnderTheTagFromItsFirstCheck) {
    const QuartetData& q = low_dim();
    const Eigen::Index p_small = 10;  // L = 20 stays a multiple of p, as TIENETAug asks
    const PrivateTempDir tmp;
    const auto bytes_of = [](const std::filesystem::path& file) {
        std::ifstream in(file, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    // The inner solver stands last in the file of a twin: its polymorphic id (4 bytes), the length field of
    // its registered name (8 bytes) and the name
    const std::string inner_name = "trex::tsolvers::ad::linear_model::lars_based::TLASSO_Solver";
    const auto splice = [&](const std::string& wrapper, const std::string& inner) -> std::string {
        const std::size_t cut_wrapper = wrapper.find(inner_name);
        const std::size_t cut_inner = inner.find(inner_name);
        if (cut_wrapper == std::string::npos || cut_inner == std::string::npos || cut_wrapper < 12 ||
            cut_inner < 12) {
            return {};
        }
        return wrapper.substr(0, cut_wrapper - 12) + inner.substr(cut_inner - 12);
    };
    // Save both twins of one kind, splice their files, and give the text of the refused load
    const auto refusal = [&](const auto& big, const auto& small, const std::string& stem,
                             const auto& load) -> std::string {
        big.save(tmp.file(stem + "_big.bin").string());
        small.save(tmp.file(stem + "_small.bin").string());
        const std::string bytes = splice(bytes_of(tmp.file(stem + "_big.bin")),
                                         bytes_of(tmp.file(stem + "_small.bin")));
        if (bytes.empty()) { return "the name of the inner solver is not in the file"; }
        const std::filesystem::path file = tmp.file(stem + "_spliced.bin");
        std::ofstream(file, std::ios::binary) << bytes;
        try {
            load(file.string());
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "no error";
    };
    TSolverOptions o;
    o.lambda2 = 0.5;
    const Eigen::MatrixXd X_small = q.X_raw.leftCols(p_small);
    const Eigen::VectorXi groups_small = q.groups.head(p_small);
    const std::string tail = ": reconnect(): X must have the 10 columns of the saved state and at least one row. "
                             "Got: ";
    {
        Owned db(q.X_raw, q.D_raw, q.y_raw), ds(X_small, q.D_raw, q.y_raw);
        const TSolverENETAug big(db.Xm, db.Dm, db.ym, o), small(ds.Xm, ds.Dm, ds.ym, o);
        const std::string text = refusal(big, small, "en_aug", [&](const std::string& file) {
            (void)TSolverENETAug::load(file, db.Xm, db.Dm);
        });
        EXPECT_EQ(text.rfind("TENETAug" + tail, 0), 0u) << text;
    }
    {
        Owned db(q.X_raw, q.D_raw, q.y_raw), ds(X_small, q.D_raw, q.y_raw);
        const TSolverIENETAug big(db.Xm, db.Dm, db.ym, q.groups, o), small(ds.Xm, ds.Dm, ds.ym, groups_small, o);
        const std::string text = refusal(big, small, "ien_aug", [&](const std::string& file) {
            (void)TSolverIENETAug::load(file, db.Xm, db.Dm);
        });
        EXPECT_EQ(text.rfind("TIENETAug" + tail, 0), 0u) << text;
    }
}

// ========================================================================================
} /* End of namespace trex::test::tsolvers::ad::enet_quartet */
