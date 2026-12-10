// ========================================================================================
// test_trex_enet_quartet_selectors.cpp
// ========================================================================================
/**
 * @file test_trex_enet_quartet_selectors.cpp
 *
 * @brief The selectors that build T-ENET, T-ENET-Aug, T-IENET or T-IENET-Aug (the base selector, T-Rex+DA,
 *        T-Rex+Screening and T-Rex+GVS) select as they did before the four solvers followed one standard.
 *
 * @details The standard changes no selection while no path of T-IENET-Aug reaches its guard n - 1 + M before its
 *  T-th dummy. T-Rex+GVS hands T-IENET-Aug the inputs and options of T-IENET, which changes its selections under
 *  NONE on data that are not centered, onto those of T-IENET. The tests compare memory-mapped runs, which save
 *  and load the solvers at every T step, with in-memory runs, each augmented solver with its pathwise twin inside
 *  the selectors, and check that no experiment of T-Rex+GVS on the IEN reaches the guard at lambda2 > 0. The
 *  last test pins seeded selections and, for T-Rex+GVS on the IEN, the largest active set and the step count of
 *  every experiment, all recorded with the library before the standard. Data come from splitmix64 and
 *  Box-Muller. The dummies come from std::normal_distribution, whose draws depend on the standard library, so the
 *  pins are compared on Apple silicon only. TREX_QUARTET_PRINT_PINS=1 prints the pins of the library under test
 *  instead.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// project trex includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>

// project utils includes
#include <utils/logging/logger.hpp>

// ========================================================================================

namespace trex::test::trex_selector_methods::ad::enet_quartet_selectors {

namespace tc = trex::trex_selector_methods::ad::trex_core;
namespace gvs = trex::trex_selector_methods::ad::trex_gvs;
namespace da = trex::trex_selector_methods::ad::trex_da;
namespace scr = trex::trex_selector_methods::ad::trex_screening;
namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;
namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
namespace er = trex::trex_selector_methods::ad::utils::experiment_runner;
using disp::TSolverType;

namespace {

constexpr std::size_t kK = 10;
constexpr int kSeed = 42;

// ========================================================================================
// Data
// ========================================================================================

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

/** @brief Design matrix, response and, for T-Rex+GVS, the M groups of the columns. */
struct Design {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    std::vector<Eigen::Index> groups;
    Eigen::Index M{0};
};

/** @brief Independent columns and a response, both with an offset, and six active variables of the given
 *  strength. */
Design plain(Eigen::Index n, Eigen::Index p, double strength, std::uint64_t seed) {
    PortableNormal g(seed);
    Design d{Eigen::MatrixXd(n, p), Eigen::VectorXd::Zero(n), {}, 0};
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) { d.X(i, j) = g.draw() + 0.3; }
    }
    for (Eigen::Index j = 0; j < 6; ++j) { d.y += strength * ((j % 2) != 0 ? -0.7 : 0.8) * d.X.col(j); }
    for (Eigen::Index i = 0; i < n; ++i) { d.y(i) += g.draw() + 1.0; }
    return d;
}

/** @brief Groups of gs columns around a latent factor each, groups 0 and 3 active, offsets on X and y. */
Design grouped(Eigen::Index n, Eigen::Index p, Eigen::Index gs, std::uint64_t seed) {
    PortableNormal g(seed);
    const Eigen::Index M = (p + gs - 1) / gs;
    Design d{Eigen::MatrixXd(n, p), Eigen::VectorXd::Zero(n), {}, M};
    Eigen::MatrixXd Z(n, M);
    for (Eigen::Index m = 0; m < M; ++m) {
        for (Eigen::Index i = 0; i < n; ++i) { Z(i, m) = g.draw() * (m == 0 ? 2.0 : 1.0); }
    }
    for (Eigen::Index j = 0; j < p; ++j) {
        d.groups.push_back(j / gs);
        for (Eigen::Index i = 0; i < n; ++i) { d.X(i, j) = Z(i, j / gs) + 0.5 * g.draw() + 0.2; }
    }
    for (Eigen::Index j = 0; j < p; ++j) {
        if (j / gs == 0) { d.y += 0.25 * d.X.col(j); }
        if (j / gs == 3) { d.y -= 0.35 * d.X.col(j); }
    }
    for (Eigen::Index i = 0; i < n; ++i) { d.y(i) += 1.2 * g.draw() + 0.5; }
    return d;
}

/** @brief Centered unit-L2 columns and a centered response, the input that ScalingMode::NONE expects. */
Design prenormalized(Design d) {
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
        d.X.col(j).array() -= d.X.col(j).mean();
        d.X.col(j) /= d.X.col(j).norm();
    }
    d.y.array() -= d.y.mean();
    return d;
}

/** @brief The designs by name: B1 (n = 100, p = 50), B2 (n = 50, p = 100), the grouped G1 (n = 100, p = 50,
 *  M = 10), G2 (n = 30, p = 80, M = 16), G3 (n = 100, p = 45, M = 9, odd) and G5 (n = 20, p = 60, M = 6), a
 *  suffix "p" pre-normalized. */
const Design& design(const std::string& name) {
    static const std::map<std::string, Design> designs = [] {
        std::map<std::string, Design> m;
        m["B1"] = plain(100, 50, 1.0, 501);
        m["B2"] = plain(50, 100, 2.0, 502);
        m["G1"] = grouped(100, 50, 5, 601);
        m["G2"] = grouped(30, 80, 5, 602);
        m["G3"] = grouped(100, 45, 5, 603);
        m["G5"] = grouped(20, 60, 10, 605);
        for (const char* base : {"B1", "B2", "G1", "G3", "G5"}) { m[std::string(base) + "p"] = prenormalized(m[base]); }
        return m;
    }();
    return designs.at(name);
}

// ========================================================================================
// Runs
// ========================================================================================

/** @brief A number in the shortest form, for the keys and messages. */
std::string num(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", v);
    return buf;
}

/** @brief Name of a scaling mode in the keys and messages. */
const char* scaling_name(dn::ScalingMode sm) {
    return sm == dn::ScalingMode::L2 ? "L2" : (sm == dn::ScalingMode::ZSCORE ? "ZSCORE" : "NONE");
}

/** @brief Name of a solver type in the keys and messages. */
const char* solver_name(TSolverType st) {
    switch (st) {
        case TSolverType::TENET: return "TENET";
        case TSolverType::TENET_AUG: return "TENET_AUG";
        case TSolverType::TIENET: return "TIENET";
        case TSolverType::TIENET_AUG: return "TIENET_AUG";
        default: return "other";
    }
}

/** @brief Seeded run of the base selector (tFDR = 0.2), in memory or memory-mapped. */
tc::TRexResult run_base(const Design& d, TSolverType st, dn::ScalingMode sm, double lambda2, bool mm) {
    Eigen::MatrixXd X = d.X;
    Eigen::VectorXd y = d.y;
    Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> ym(y.data(), y.size());
    tc::TRexControl c;
    c.K = kK;
    c.solver_type = st;
    c.solver_params.lambda2 = lambda2;
    c.scaling_mode = sm;
    c.use_memory_mapping = mm;
    c.tFDR = 0.2;
    c.seed = kSeed;
    c.verbose = false;
    tc::TRexSelector s(Xm, ym, c);
    return s.select();
}

/** @brief Seeded run of T-Rex+DA (tFDR = 0.2, lambda2 = 0.1). */
tc::TRexResult run_da(const Design& d, TSolverType st, da::DAMethod method) {
    Eigen::MatrixXd X = d.X;
    Eigen::VectorXd y = d.y;
    Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> ym(y.data(), y.size());
    da::TRexDAControl c;
    c.K = kK;
    c.solver_type = st;
    c.solver_params.lambda2 = 0.1;
    c.da_method = method;
    c.tFDR = 0.2;
    c.seed = kSeed;
    c.verbose = false;
    da::TRexDASelector s(Xm, ym, c);
    return s.select();
}

/** @brief Seeded run of T-Rex+Screening without the bootstrap. */
scr::TRexScreeningResult run_screening(const Design& d, TSolverType st, dn::ScalingMode sm, double lambda2) {
    Eigen::MatrixXd X = d.X;
    Eigen::VectorXd y = d.y;
    Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> ym(y.data(), y.size());
    scr::TRexScreeningControl c;
    c.K = kK;
    c.solver_type = st;
    c.solver_params.lambda2 = lambda2;
    c.scaling_mode = sm;
    c.seed = kSeed;
    c.verbose = false;
    scr::TRexScreeningSelector s(Xm, ym, c);
    s.select();
    return s.get_result();
}

/**
 * @brief T-Rex+GVS that records, per experiment, the largest active set and the step count of the solver path over
 *        the run. The solvers stay cached across the T steps of one L step and are read after each step.
 */
class GVSCertificateProbe : public gvs::TRexGVSSelector {
public:
    using gvs::TRexGVSSelector::TRexGVSSelector;

    /** @brief Largest active set per experiment, over every path of the run. */
    std::vector<std::size_t> largest_active;

    /** @brief Largest step count per experiment, over every path of the run. */
    std::vector<std::size_t> most_steps;

protected:
    /** @brief The step of the base class, then the record of the cached solvers. */
    StepView evaluate_step(std::size_t num_dummies, std::size_t T_stop, bool use_warm_start,
                           er::ExperimentStrategy strategy, std::size_t seed_factor,
                           std::size_t existing_on_disk) override {
        StepView view = gvs::TRexGVSSelector::evaluate_step(num_dummies, T_stop, use_warm_start, strategy,
                                                            seed_factor, existing_on_disk);
        largest_active.resize(solvers_cache_.size(), 0);
        most_steps.resize(solvers_cache_.size(), 0);
        for (std::size_t k = 0; k < solvers_cache_.size(); ++k) {
            if (!solvers_cache_[k]) { continue; }
            const auto path = solvers_cache_[k]->get_beta_path();
            for (const auto& step : path.steps) { largest_active[k] = std::max(largest_active[k], step.idx.size()); }
            if (!path.steps.empty()) { most_steps[k] = std::max(most_steps[k], path.steps.size() - 1); }
        }
        return view;
    }
};

/** @brief Result of a run of T-Rex+GVS with the record of its experiments. */
struct GVSRun {
    gvs::TRexGVSResult result;
    std::vector<std::size_t> largest_active, most_steps;
};

/** @brief Seeded run of T-Rex+GVS with the prior groups of the design and a fixed lambda2. */
GVSRun run_gvs(const Design& d, gvs::GVSType type, TSolverType st, dn::ScalingMode sm, double lambda2,
               double tFDR, bool precentered = false) {
    Eigen::MatrixXd X = d.X;
    Eigen::VectorXd y = d.y;
    Eigen::Map<Eigen::MatrixXd> Xm(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> ym(y.data(), y.size());
    gvs::TRexGVSControl c;
    c.K = kK;
    c.gvs_type = type;
    c.solver_type = st;
    c.prior_groups = d.groups;
    c.lambda2 = lambda2;
    c.scaling_mode = sm;
    c.precentered = precentered;
    c.tFDR = tFDR;
    c.seed = kSeed;
    c.verbose = false;
    GVSCertificateProbe s(Xm, ym, c);
    s.select();
    return GVSRun{s.get_result(), s.largest_active, s.most_steps};
}

/** @brief The target FDR of the grouped designs: 0.2 for the high-dimensional G2, else 0.1. */
double gvs_tFDR(const std::string& name) { return name == "G2" ? 0.2 : 0.1; }

// ========================================================================================
// Outcomes
// ========================================================================================

/** @brief The discrete outcome of a selection in printable form, the fields that a pin compares. */
struct Outcome {
    std::string selected;
    std::size_t T_stop{0}, T_star{0}, L{0}, num_dummies{0};
    std::string votes;        // K Phi at T_stop, one digit per variable, A for 10
    std::string experiments;  // T-Rex+GVS: largest active set / steps per experiment
};

/** @brief Outcome of a result, the record of the experiments added by the caller. */
Outcome outcome_of(const tc::TRexResult& r) {
    Outcome o;
    for (Eigen::Index j = 0; j < r.selected_var.size(); ++j) {
        if (r.selected_var(j) != 0) { o.selected += (o.selected.empty() ? "" : " ") + std::to_string(j); }
    }
    o.T_stop = r.T_stop;
    o.T_star = r.T_star;
    o.L = r.dummy_multiplier_L;
    o.num_dummies = r.num_dummies;
    const auto row = static_cast<Eigen::Index>(r.T_stop) - 1;
    if (row >= 0 && row < r.Phi_mat.rows()) {
        for (Eigen::Index j = 0; j < r.Phi_mat.cols(); ++j) {
            const double v = static_cast<double>(kK) * r.Phi_mat(row, j);
            const long c = std::lround(v);
            const bool lattice = std::abs(v - static_cast<double>(c)) < 1e-9 && c >= 0 && c <= 10;
            o.votes += !lattice ? '?' : (c < 10 ? static_cast<char>('0' + c) : 'A');
        }
    }
    return o;
}

/** @brief Outcome of a run of T-Rex+GVS with the record of its experiments. */
Outcome outcome_of(const GVSRun& run) {
    Outcome o = outcome_of(static_cast<const tc::TRexResult&>(run.result));
    for (std::size_t k = 0; k < run.largest_active.size(); ++k) {
        o.experiments += (k ? " " : "") + std::to_string(run.largest_active[k]) + "/" +
                         std::to_string(run.most_steps[k]);
    }
    return o;
}

/** @brief The outcome fields one by one, each with the key of the configuration. */
void expect_same(const Outcome& a, const Outcome& b, const std::string& key) {
    EXPECT_EQ(a.selected, b.selected) << key;
    EXPECT_EQ(a.T_stop, b.T_stop) << key;
    EXPECT_EQ(a.T_star, b.T_star) << key;
    EXPECT_EQ(a.L, b.L) << key;
    EXPECT_EQ(a.num_dummies, b.num_dummies) << key;
    EXPECT_EQ(a.votes, b.votes) << key;
    EXPECT_EQ(a.experiments, b.experiments) << key;
}

/** @brief Same shape and the same bits, NaN included. */
bool same_bits(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           std::memcmp(a.data(), b.data(), sizeof(double) * static_cast<std::size_t>(a.size())) == 0;
}

/** @brief Largest deviation of b from a relative to the largest entry of a (absolute when a is zero). */
double relative_deviation(const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
    if (a.size() == 0) { return 0.0; }
    const double scale = a.cwiseAbs().maxCoeff();
    const double dev = (a - b).cwiseAbs().maxCoeff();
    return scale > 0.0 ? dev / scale : dev;
}

// ========================================================================================
// Pins
// ========================================================================================

/** @brief An outcome recorded with the library before the standard (commit 2dcd4745, Apple silicon). */
struct Pin {
    const char* key;
    const char* selected;
    std::size_t T_stop, T_star, L, num_dummies;
    const char* votes;
    const char* experiments;
};

// Printed by TREX_QUARTET_PRINT_PINS=1 with the library of commit 2dcd4745
const Pin kPins[] = {
    {"base B1 L2 lambda2=0.1 TENET", "0 1 2 3 4 5 24", 7, 6, 2, 100,
     "AAAAAA00A000000000001000A0000000200001000000001000",
     ""},
    {"base B1 L2 lambda2=0.1 TENET_AUG", "0 1 2 3 4 5 24", 7, 6, 2, 100,
     "AAAAAA00A000000000001000A0000000200001000000001000",
     ""},
    {"base B2 L2 lambda2=1 TENET_AUG memory-mapped", "0 5 51", 6, 5, 3, 300,
     "A6A01A000000000000000000000A20000000000A00009000000A000000000000000000000000000000000000000000000000",
     ""},
    {"base B1p NONE lambda2=0 TENET", "0 1 2 3 4 5", 5, 4, 1, 50,
     "AAAAAA00A200000000002000A0000200600001000000005100",
     ""},
    {"da B1 BT TENET_AUG", "0 1 4 5", 3, 2, 6, 300,
     "",
     ""},
    {"da B1 EQUI TENET", "0 1 2 3 4 5 24", 7, 6, 2, 100,
     "AAAAAA00A000000000001000A0000000200001000000001000",
     ""},
    {"screening B1 L2 lambda2=0.1 TENET", "0 1 2 3 4 5", 1, 1, 1, 50,
     "8AA8AA00300000000000000040000000000000000000000000",
     ""},
    {"screening B2 ZSCORE lambda2=0.1 TENET_AUG", "0 2 5", 1, 1, 1, 100,
     "A2602A0000000000000000000002000000000003000030000000000000000000000000000000000000000000000000000000",
     ""},
    {"gvs G1 L2 lambda2=0.5 EN TENET", "0 1 2 3 4 9 15 16 17 18 19", 4, 2, 1, 50,
     "AAAAA4040A20000AAAAA000000000000000005040406900200",
     "24/24 17/17 15/15 16/16 22/22 16/16 16/16 24/24 22/22 18/18"},
    {"gvs G1 L2 lambda2=0.5 EN TENET_AUG", "0 1 2 3 4 9 15 16 17 18 19", 4, 2, 1, 50,
     "AAAAA4040A20000AAAAA000000000000000005040406900200",
     "24/24 17/17 15/15 16/16 22/22 16/16 16/16 24/24 22/22 18/18"},
    {"gvs G2 ZSCORE lambda2=0.5 EN TENET_AUG", "0 1 2 16 17 18 19 29 31 55", 5, 2, 1, 80,
     "AAA980000000000AAAAA000000000A0A00000000000000000000000A000000000000000003000207",
     "19/19 20/20 18/18 17/17 20/22 21/21 18/18 18/18 18/20 20/22"},
    {"gvs G1 L2 lambda2=0.5 IEN TIENET", "0 2 3 15 16 17 19", 11, 8, 2, 100,
     "A0A961000A00010AAA4A010000000012010009000108600000",
     "22/24 22/22 24/26 25/25 22/22 24/27 23/23 22/22 23/23 23/23"},
    {"gvs G1 L2 lambda2=0.5 IEN TIENET_AUG", "0 2 3 15 16 17 19", 11, 8, 2, 100,
     "A0A961000A00010AAA4A010000000012010009000108600000",
     "22/24 22/22 24/26 25/25 22/22 24/27 23/23 22/22 23/23 23/23"},
    {"gvs G1 L2 lambda2=0 IEN TIENET_AUG", "0 2 3 4 15 16 17 18 19", 6, 4, 1, 50,
     "A0AAA6000700050AAA9A03000200000601000700000A200000",
     "22/24 19/19 18/18 18/18 23/23 18/20 18/22 22/22 22/22 18/18"},
    {"gvs G1p NONE lambda2=0 IEN TIENET_AUG", "0 2 3 4 15 16 17 18 19", 6, 4, 1, 50,
     "A0AAA6000700050AAA9A03000200000601000700000A200000",
     "22/24 19/19 18/18 18/18 23/23 18/20 18/22 22/22 22/22 18/18"},
    {"gvs G1 ZSCORE lambda2=0.5 IEN TIENET_AUG", "0 2 3 4 15 16 17 18 19", 6, 4, 1, 50,
     "A0AAA7000700050AAA9A03000200000600000700000A200000",
     "22/24 19/19 18/18 18/18 22/22 18/20 19/23 22/22 22/22 18/18"},
    {"gvs G2 L2 lambda2=0.5 IEN TIENET", "0 1 16 18 19", 5, 4, 2, 160,
     "AA30000000000000A4AA00000A000208000000000000000000000004000000000000000003000000",
     "14/14 14/14 13/13 11/11 13/15 15/18 13/13 14/16 15/17 12/12"},
    {"gvs G2 L2 lambda2=0.5 IEN TIENET_AUG", "0 1 16 18 19", 5, 4, 2, 160,
     "AA30000000000000A4AA00000A000208000000000000000000000004000000000000000003000000",
     "14/14 14/14 13/13 11/11 13/15 15/18 13/13 14/16 15/17 12/12"},
    {"gvs G3 L2 lambda2=0.5 IEN TIENET_AUG", "0 1 3 4 15 16 17 18", 4, 3, 1, 45,
     "AA2AA0000300000AAAA4003000000000000430AA00060",
     "19/21 15/15 14/16 17/19 17/19 15/17 16/18 15/15 17/19 20/22"},
    {"gvs G3 ZSCORE lambda2=0 IEN TIENET", "0 1 3 4 15 16 17 18", 5, 4, 1, 45,
     "AAAAA2000000000AAAA2009000200000000131A9000A0",
     "17/19 18/18 19/21 18/20 20/22 20/22 18/20 20/20 18/22 21/23"},
};

/** @brief The pinned configurations: the four solver types at every site, high and low dimensions, odd M. */
std::vector<std::pair<std::string, std::function<Outcome()>>> pinned_configurations() {
    using dn::ScalingMode;
    std::vector<std::pair<std::string, std::function<Outcome()>>> c;
    auto base = [&c](const char* d, ScalingMode sm, double l2, TSolverType st, bool mm) {
        c.emplace_back(std::string("base ") + d + " " + scaling_name(sm) + " lambda2=" + num(l2) + " " +
                           solver_name(st) + (mm ? " memory-mapped" : ""),
                       [=] { return outcome_of(run_base(design(d), st, sm, l2, mm)); });
    };
    auto dsel = [&c](const char* d, da::DAMethod m, TSolverType st) {
        c.emplace_back(std::string("da ") + d + (m == da::DAMethod::BT ? " BT " : " EQUI ") + solver_name(st),
                       [=] { return outcome_of(run_da(design(d), st, m)); });
    };
    auto screening = [&c](const char* d, ScalingMode sm, double l2, TSolverType st) {
        c.emplace_back(std::string("screening ") + d + " " + scaling_name(sm) + " lambda2=" + num(l2) +
                           " " + solver_name(st),
                       [=] { return outcome_of(run_screening(design(d), st, sm, l2)); });
    };
    auto grouped_run = [&c](const char* d, ScalingMode sm, double l2, gvs::GVSType type, TSolverType st) {
        const std::string base_name = std::string(d).substr(0, 2);
        c.emplace_back(std::string("gvs ") + d + " " + scaling_name(sm) + " lambda2=" + num(l2) +
                           (type == gvs::GVSType::EN ? " EN " : " IEN ") + solver_name(st),
                       [=] { return outcome_of(run_gvs(design(d), type, st, sm, l2, gvs_tFDR(base_name))); });
    };
    base("B1", ScalingMode::L2, 0.1, TSolverType::TENET, false);
    base("B1", ScalingMode::L2, 0.1, TSolverType::TENET_AUG, false);
    base("B2", ScalingMode::L2, 1.0, TSolverType::TENET_AUG, true);
    base("B1p", ScalingMode::NONE, 0.0, TSolverType::TENET, false);
    dsel("B1", da::DAMethod::BT, TSolverType::TENET_AUG);
    dsel("B1", da::DAMethod::EQUI, TSolverType::TENET);
    screening("B1", ScalingMode::L2, 0.1, TSolverType::TENET);
    screening("B2", ScalingMode::ZSCORE, 0.1, TSolverType::TENET_AUG);
    grouped_run("G1", ScalingMode::L2, 0.5, gvs::GVSType::EN, TSolverType::TENET);
    grouped_run("G1", ScalingMode::L2, 0.5, gvs::GVSType::EN, TSolverType::TENET_AUG);
    grouped_run("G2", ScalingMode::ZSCORE, 0.5, gvs::GVSType::EN, TSolverType::TENET_AUG);
    grouped_run("G1", ScalingMode::L2, 0.5, gvs::GVSType::IEN, TSolverType::TIENET);
    grouped_run("G1", ScalingMode::L2, 0.5, gvs::GVSType::IEN, TSolverType::TIENET_AUG);
    grouped_run("G1", ScalingMode::L2, 0.0, gvs::GVSType::IEN, TSolverType::TIENET_AUG);
    grouped_run("G1p", ScalingMode::NONE, 0.0, gvs::GVSType::IEN, TSolverType::TIENET_AUG);
    grouped_run("G1", ScalingMode::ZSCORE, 0.5, gvs::GVSType::IEN, TSolverType::TIENET_AUG);
    grouped_run("G2", ScalingMode::L2, 0.5, gvs::GVSType::IEN, TSolverType::TIENET);
    grouped_run("G2", ScalingMode::L2, 0.5, gvs::GVSType::IEN, TSolverType::TIENET_AUG);
    grouped_run("G3", ScalingMode::L2, 0.5, gvs::GVSType::IEN, TSolverType::TIENET_AUG);
    grouped_run("G3", ScalingMode::ZSCORE, 0.0, gvs::GVSType::IEN, TSolverType::TIENET);
    return c;
}

/** @brief One pin in the form of kPins, wrapped at the ruler. */
void print_pin(const std::string& key, const Outcome& o) {
    std::cout << "    {\"" << key << "\", \"" << o.selected << "\", " << o.T_stop << ", " << o.T_star << ", " << o.L
              << ", " << o.num_dummies << ",\n     \"" << o.votes << "\",\n     \"" << o.experiments << "\"},\n";
}

}  // namespace

// ========================================================================================
// Tests
// ========================================================================================

/** @brief The memory-mapped route saves each solver after a T step and loads it before the next. With T-ENET
 *  and T-ENET-Aug under L2 and z-score scaling and lambda2 in {0, 0.1, 1} it selects as the in-memory route,
 *  every output to the bit, and every run continues past T = 1. */
TEST(TRexEnetQuartetSelectorsTest, MemoryMappedRunsEqualInMemoryRuns) {
    for (const char* d : {"B1", "B2"}) {
        for (TSolverType st : {TSolverType::TENET, TSolverType::TENET_AUG}) {
            for (dn::ScalingMode sm : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE}) {
                for (double l2 : {0.0, 0.1, 1.0}) {
                    const std::string key = std::string(d) + " " + solver_name(st) + " " + scaling_name(sm) +
                                            " lambda2=" + num(l2);
                    const tc::TRexResult mem = run_base(design(d), st, sm, l2, false);
                    const tc::TRexResult map = run_base(design(d), st, sm, l2, true);
                    EXPECT_GT(mem.T_stop, 1U) << key << ": no T step continues a solver";
                    expect_same(outcome_of(mem), outcome_of(map), key);
                    EXPECT_EQ(std::memcmp(&mem.v_thresh, &map.v_thresh, sizeof(double)), 0) << key;
                    EXPECT_TRUE(same_bits(mem.Phi_mat, map.Phi_mat)) << key;
                    EXPECT_TRUE(same_bits(mem.FDP_hat_mat, map.FDP_hat_mat)) << key;
                    EXPECT_TRUE(same_bits(mem.R_mat, map.R_mat)) << key;
                    EXPECT_TRUE(same_bits(mem.Phi_prime, map.Phi_prime)) << key;
                }
            }
        }
    }
}

/** @brief Inside the base selector, T-Rex+DA and T-Rex+Screening, T-ENET-Aug selects as T-ENET, under L2 and
 *  z-score scaling and under NONE on pre-normalized data. T-Rex+Screening also reads the coefficients of the last
 *  step, which agree to 1e-10 relative to the largest. */
TEST(TRexEnetQuartetSelectorsTest, EnetTwinsSelectAlikeInsideTheSelectors) {
    const std::vector<std::pair<const char*, dn::ScalingMode>> cases = {
        {"B1", dn::ScalingMode::L2}, {"B1", dn::ScalingMode::ZSCORE}, {"B1p", dn::ScalingMode::NONE},
        {"B2", dn::ScalingMode::L2}, {"B2", dn::ScalingMode::ZSCORE}, {"B2p", dn::ScalingMode::NONE}};
    for (const auto& [d, sm] : cases) {
        for (double l2 : {0.0, 0.1, 1.0}) {
            const std::string key = std::string(d) + " " + scaling_name(sm) + " lambda2=" + num(l2);
            const tc::TRexResult path = run_base(design(d), TSolverType::TENET, sm, l2, false);
            const tc::TRexResult aug = run_base(design(d), TSolverType::TENET_AUG, sm, l2, false);
            expect_same(outcome_of(path), outcome_of(aug), "base " + key);
            EXPECT_TRUE(same_bits(path.Phi_mat, aug.Phi_mat)) << "base " << key;
            EXPECT_TRUE(same_bits(path.FDP_hat_mat, aug.FDP_hat_mat)) << "base " << key;

            const scr::TRexScreeningResult spath = run_screening(design(d), TSolverType::TENET, sm, l2);
            const scr::TRexScreeningResult saug = run_screening(design(d), TSolverType::TENET_AUG, sm, l2);
            expect_same(outcome_of(spath), outcome_of(saug), "screening " + key);
            ASSERT_EQ(spath.avg_beta.size(), saug.avg_beta.size()) << "screening " << key;
            ASSERT_EQ(spath.dummy_betas.size(), saug.dummy_betas.size()) << "screening " << key;
            EXPECT_LE(relative_deviation(spath.avg_beta, saug.avg_beta), 1e-10) << "screening " << key;
            EXPECT_LE(relative_deviation(spath.dummy_betas, saug.dummy_betas), 1e-10) << "screening " << key;
        }
    }
    for (da::DAMethod m : {da::DAMethod::BT, da::DAMethod::EQUI}) {
        const std::string key = std::string("da B1 ") + (m == da::DAMethod::BT ? "BT" : "EQUI");
        expect_same(outcome_of(run_da(design("B1"), TSolverType::TENET, m)),
                    outcome_of(run_da(design("B1"), TSolverType::TENET_AUG, m)), key);
    }
}

/** @brief Inside T-Rex+GVS each augmented solver selects as its pathwise twin, on the low-dimensional G1, the
 *  high-dimensional G2 and G3 with an odd M, under L2, z-score and NONE (raw and pre-normalized data), with
 *  lambda2 in {0, 0.5}. On the IEN the experiments match path for path, and no path passes the guard
 *  n - iota + M (n - iota at lambda2 = 0, iota = 0 under NONE). At lambda2 > 0 none reaches it, so the guard of
 *  T-IENET-Aug, which moved from n + M to n - 1 + M, never ended a path. */
TEST(TRexEnetQuartetSelectorsTest, TwinsSelectAlikeInsideTRexGVS) {
    const std::vector<std::pair<const char*, dn::ScalingMode>> cases = {
        {"G1", dn::ScalingMode::L2}, {"G1", dn::ScalingMode::ZSCORE}, {"G1", dn::ScalingMode::NONE},
        {"G1p", dn::ScalingMode::NONE}, {"G2", dn::ScalingMode::L2}, {"G2", dn::ScalingMode::ZSCORE},
        {"G2", dn::ScalingMode::NONE}, {"G3", dn::ScalingMode::L2}, {"G3", dn::ScalingMode::ZSCORE},
        {"G3", dn::ScalingMode::NONE}, {"G3p", dn::ScalingMode::NONE}};
    // Raw data under NONE, outside its contract on purpose: the twins agree there too
    const trex::utils::logging::ScopedWarningsOff quiet(true);
    struct Pair { gvs::GVSType type; TSolverType path, aug; };
    for (const auto& [d, sm] : cases) {
        const Design& data = design(d);
        const double tFDR = gvs_tFDR(std::string(d).substr(0, 2));
        for (double l2 : {0.0, 0.5}) {
            for (Pair pr : {Pair{gvs::GVSType::EN, TSolverType::TENET, TSolverType::TENET_AUG},
                            Pair{gvs::GVSType::IEN, TSolverType::TIENET, TSolverType::TIENET_AUG}}) {
                const std::string key = std::string(d) + " " + scaling_name(sm) + " lambda2=" + num(l2) +
                                        " " + solver_name(pr.aug);
                const GVSRun path = run_gvs(data, pr.type, pr.path, sm, l2, tFDR);
                const GVSRun aug = run_gvs(data, pr.type, pr.aug, sm, l2, tFDR);
                Outcome po = outcome_of(path), ao = outcome_of(aug);
                if (pr.type == gvs::GVSType::EN) { po.experiments.clear(); ao.experiments.clear(); }
                expect_same(po, ao, key);
                EXPECT_TRUE(same_bits(path.result.Phi_mat, aug.result.Phi_mat)) << key;
                if (pr.type != gvs::GVSType::IEN) { continue; }

                // iota = 1 where the data are centered (precentered), so under every mode but NONE
                const auto n = static_cast<std::size_t>(data.X.rows());
                const auto rows = l2 > 0.0 ? static_cast<std::size_t>(data.M) : 0U;
                const std::size_t guard = n - (sm == dn::ScalingMode::NONE ? 0U : 1U) + rows;
                ASSERT_FALSE(aug.largest_active.empty()) << key;
                for (std::size_t k = 0; k < aug.largest_active.size(); ++k) {
                    EXPECT_LE(path.largest_active[k], guard) << key << ", experiment " << k;
                    EXPECT_LE(aug.largest_active[k], guard) << key << ", experiment " << k;
                    if (l2 > 0.0) { EXPECT_LT(aug.largest_active[k], guard) << key << ", experiment " << k; }
                }
            }
        }
    }
}

/** @brief Under NONE with the control's precentered, T-Rex+GVS on the pre-normalized G5 runs the paths of L2 on the raw
 *  G5 experiment by experiment, for all four solvers at lambda2 = 0: the same guard n - 1 caps the active set. G5
 *  (n = 20, p = 60) reaches the rank n - 1 = 19 of the centered data, where without the field the guard is n and the
 *  path of one experiment ran on (25 against 39 steps on Apple silicon). */
TEST(TRexEnetQuartetSelectorsTest, NoneWithPrecenteredRunsThePathsOfL2) {
    struct Run { gvs::GVSType type; TSolverType st; };
    for (Run r : {Run{gvs::GVSType::EN, TSolverType::TENET}, Run{gvs::GVSType::EN, TSolverType::TENET_AUG},
                  Run{gvs::GVSType::IEN, TSolverType::TIENET}, Run{gvs::GVSType::IEN, TSolverType::TIENET_AUG}}) {
        const std::string key = std::string("G5 lambda2=0 ") + solver_name(r.st);
        const GVSRun l2 = run_gvs(design("G5"), r.type, r.st, dn::ScalingMode::L2, 0.0, 0.5);
        const GVSRun none = run_gvs(design("G5p"), r.type, r.st, dn::ScalingMode::NONE, 0.0, 0.5, /*precentered=*/true);
        expect_same(outcome_of(l2), outcome_of(none), key);
        EXPECT_TRUE(same_bits(l2.result.Phi_mat, none.result.Phi_mat)) << key;
        const auto top = *std::max_element(l2.largest_active.begin(), l2.largest_active.end());
        EXPECT_LE(top, 19U) << key;
        RecordProperty(solver_name(r.st), static_cast<int>(top));
    }
}

/** @brief At the step that fills the guard n - 1 + M, T-IENET and the inner T-LASSO of T-IENET-Aug take the same step,
 *  the full least-squares step that a LASSO drop can end (R lars, tlars). In this run the twins parted there before:
 *  T-IENET dropped a variable at step 49 of experiment 9, T-IENET-Aug stopped at an entry time. Compared on Apple
 *  silicon, where the dummies are those of the recorded run. */
TEST(TRexEnetQuartetSelectorsTest, TwinsAgreeAtTheStepThatFillsTheGuard) {
#if !(defined(__APPLE__) && defined(__aarch64__))
    GTEST_SKIP() << "The recorded path holds the dummies of libc++ and the arithmetic of Apple silicon.";
#endif
    const Design d = grouped(12, 60, 10, 703);
    const GVSRun path = run_gvs(d, gvs::GVSType::IEN, TSolverType::TIENET, dn::ScalingMode::L2, 0.5, 0.5);
    const GVSRun aug = run_gvs(d, gvs::GVSType::IEN, TSolverType::TIENET_AUG, dn::ScalingMode::L2, 0.5, 0.5);
    expect_same(outcome_of(path), outcome_of(aug), "n=12 p=60 M=6 seed=703");
    EXPECT_TRUE(same_bits(path.result.Phi_mat, aug.result.Phi_mat));
}

/** @brief Seeded selections of the four solver types at every site, and for T-Rex+GVS on the IEN the largest
 *  active set and the step count of every experiment, equal the outcomes recorded with the library before the
 *  standard. Compared on Apple silicon, where the dummies and the arithmetic are those of the recording. */
TEST(TRexEnetQuartetSelectorsTest, SelectionsAsBeforeTheStandard) {
    const char* env = std::getenv("TREX_QUARTET_PRINT_PINS");
    const bool print = env != nullptr && *env == '1';
#if !(defined(__APPLE__) && defined(__aarch64__))
    if (!print) {
        GTEST_SKIP() << "The pins hold the dummies of libc++ and the arithmetic of Apple silicon.";
    }
#endif
    std::map<std::string, const Pin*> pins;
    for (const Pin& p : kPins) { pins[p.key] = &p; }
    for (const auto& [key, run] : pinned_configurations()) {
        const Outcome o = run();
        if (print) {
            print_pin(key, o);
            continue;
        }
        const auto it = pins.find(key);
        ASSERT_NE(it, pins.end()) << "no pin for " << key;
        const Pin& p = *it->second;
        expect_same(o, Outcome{p.selected, p.T_stop, p.T_star, p.L, p.num_dummies, p.votes, p.experiments}, key);
    }
}

}  // namespace trex::test::trex_selector_methods::ad::enet_quartet_selectors
