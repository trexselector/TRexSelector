// =================================================================================
// test_trex_vd.cpp
// =================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen include
#include <Eigen/Dense>

// std includes
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// project trex includes
#include <trex_selector_methods/vd/trex_vd/trex_vd.hpp>

// =================================================================================

// Embed into test namespace
namespace trex::test::trex_selector_methods::vd::trex_vd {

// Namespace aliases for convenience
using namespace trex::trex_selector_methods::vd::trex_vd;
namespace vds = trex::tsolvers::vd;

// =================================================================================
// Test fixture: sparse linear model with preprocessed design
// =================================================================================

class TRexVDTest : public ::testing::Test {
protected:
    // Problem sizes kept small so the whole suite stays fast.
    static constexpr int n_ = 120;
    static constexpr int p_ = 80;
    static constexpr int s_ = 5;      // true support: features 0..4

    MatC X_;
    Vec  y_;
    Vec  beta_true_;

    void SetUp() override {
        std::mt19937_64 rng(42);
        std::normal_distribution<double> N01(0.0, 1.0);

        X_.resize(n_, p_);
        for (int j = 0; j < p_; ++j)
            for (int i = 0; i < n_; ++i)
                X_(i, j) = N01(rng);

        // Preprocessing contract of the VD solvers:
        // X column-centered and unit-L2 normalized, y centered.
        for (int j = 0; j < p_; ++j) {
            X_.col(j).array() -= X_.col(j).mean();
            const double nrm = X_.col(j).norm();
            if (nrm > 1e-12) X_.col(j) /= nrm;
        }

        beta_true_ = Vec::Zero(p_);
        for (int j = 0; j < s_; ++j) beta_true_(j) = 1.0;

        y_ = X_ * beta_true_;
        for (int i = 0; i < n_; ++i) y_(i) += 0.1 * N01(rng);
        y_.array() -= y_.mean();
    }
};

// =================================================================================
// VD solver smoke tests
// =================================================================================

TEST_F(TRexVDTest, VDLarsRunsAndRealizesDummies) {
    vds::VDOptions o;
    o.T_stop = 10;
    o.seed = 123;
    o.dummy_law = vds::VDDummyLaw::Spherical;

    vds::VD_LARS solver(X_, y_, /*num_dummies=*/5 * p_, o);
    solver.run(/*T=*/3);

    EXPECT_EQ(solver.n_samples(), n_);
    EXPECT_EQ(solver.n_features(), p_);
    EXPECT_EQ(solver.num_dummies(), 5 * p_);
    EXPECT_GE(solver.num_realized_dummies(), 3);
    EXPECT_LE(solver.num_realized_dummies(), o.T_stop);

    // The strong true support should enter before 3 dummies are realized.
    Vec beta = solver.beta_real();
    int true_hits = 0;
    for (int j = 0; j < s_; ++j)
        if (std::abs(beta(j)) > 1e-12) ++true_hits;
    EXPECT_GE(true_hits, s_ - 1);
}

TEST_F(TRexVDTest, VDOmpAndAfsRun) {
    vds::VDOptions o;
    o.T_stop = 5;
    o.seed = 7;

    vds::VD_OMP omp_solver(X_, y_, 3 * p_, o);
    omp_solver.run(2);
    EXPECT_GE(omp_solver.num_realized_dummies(), 2);

    o.rho = 0.7;
    vds::VD_AFS afs_solver(X_, y_, 3 * p_, o);
    afs_solver.run(2);
    EXPECT_GE(afs_solver.num_realized_dummies(), 2);
}

TEST_F(TRexVDTest, VDLarsIsDeterministicForFixedSeed) {
    vds::VDOptions o;
    o.T_stop = 5;
    o.seed = 99;

    vds::VD_LARS s1(X_, y_, 3 * p_, o);
    vds::VD_LARS s2(X_, y_, 3 * p_, o);
    s1.run(2);
    s2.run(2);

    EXPECT_TRUE(s1.beta_real().isApprox(s2.beta_real()));
    EXPECT_EQ(s1.num_realized_dummies(), s2.num_realized_dummies());
}

/** @brief VDOptions::T_stop is the ceiling of the realized dummies, which beta_dummy_ holds. A run beyond it
 *  is refused before the solver starts, and a run at the ceiling takes no further step. A stand-alone run
 *  beyond the ceiling wrote past beta_dummy_ before. */
TEST_F(TRexVDTest, ARunNeverPassesTheCeilingOfRealizedDummies) {
    vds::VDOptions o;
    o.T_stop = 2;
    o.seed = 11;
    o.rho = 0.7;
    const auto beyond = [](vds::VD_Base& solver, const std::string& name) {
        try {
            solver.run(3);
            ADD_FAILURE() << name << ": run(3) passed the ceiling";
        } catch (const std::invalid_argument& error) {
            EXPECT_EQ(std::string(error.what()),
                      name + ": run(): T must be <= T_stop of the options. Got: T = 3, T_stop = 2");
        }
    };
    const auto at_ceiling = [&](vds::VD_Base& solver, const std::string& name) {
        beyond(solver, name);
        solver.run(1);
        solver.run(2);
        ASSERT_EQ(solver.num_realized_dummies(), 2) << name;
        const Vec before = solver.beta_real();
        const MatC path = solver.run(2);
        EXPECT_EQ(path.cols(), 1) << name;
        EXPECT_EQ(solver.num_realized_dummies(), 2) << name;
        EXPECT_TRUE(solver.beta_real() == before) << name;
    };
    vds::VD_LARS lars(X_, y_, 3 * p_, o);
    at_ceiling(lars, "VD_LARS");
    vds::VD_OMP omp(X_, y_, 3 * p_, o);
    at_ceiling(omp, "VD_OMP");
    vds::VD_AFS afs(X_, y_, 3 * p_, o);
    at_ceiling(afs, "VD_AFS");
    vds::VD_AFS_Logistic logistic(X_, y_, 3 * p_, o);
    beyond(logistic, "VD_AFS_Logistic");
}

// =================================================================================
// TRexVD end-to-end smoke tests
// =================================================================================

TEST_F(TRexVDTest, EndToEndCalibrateTRecoversSupport) {
    TRexVDOptions opt;
    opt.tFDR = 0.2;
    opt.K = 10;
    opt.L_factor = 5;
    opt.solver = SolverType::LARS;
    opt.calib = CalibMode::CalibrateT;
    opt.dummy_law = VDDummyLaw::Spherical;
    opt.seed = 42;
    opt.verbose = false;

    TRexVD selector(opt);
    TRexVDResult result = selector.run(X_, y_);

    // The 5 strong true features should be selected; with tFDR = 0.2 the
    // selection may carry at most a couple of extras on this easy problem.
    ASSERT_GE(result.selected_var.size(), s_);
    std::vector<int> sel(result.selected_var.data(),
                         result.selected_var.data() + result.selected_var.size());
    for (int j = 0; j < s_; ++j)
        EXPECT_TRUE(std::find(sel.begin(), sel.end(), j) != sel.end())
            << "true support feature " << j << " missing from selection";

    const int false_hits = (int)sel.size() - s_;
    EXPECT_LE(false_hits, 3);

    // Result bookkeeping
    EXPECT_GT(result.T_stop, 0);
    EXPECT_EQ(result.num_dummies, opt.L_factor * p_);
    EXPECT_EQ(result.K, opt.K);
    EXPECT_GT(result.v_thresh, 0.5);
    EXPECT_EQ(result.Phi_mat.cols(), p_);
    EXPECT_EQ(result.FDP_hat_mat.rows(), result.T_stop);
}

TEST_F(TRexVDTest, PhiPrimeIsCappedAtOne) {
    TRexVDOptions opt;
    opt.tFDR = 0.2;
    opt.K = 10;
    opt.L_factor = 5;
    opt.calib = CalibMode::CalibrateT;
    opt.seed = 42;
    opt.verbose = false;

    TRexVD selector(opt);
    TRexVDResult result = selector.run(X_, y_);

    // Deliberate deviation from the vd_selectors reference (kept in line with
    // trex_core::compute_Phi_prime): Phi_prime is capped at 1, and the FDP
    // estimates stay inside [0, 1].
    ASSERT_GT(result.Phi_prime.size(), 0);
    EXPECT_LE(result.Phi_prime.maxCoeff(), 1.0);
    EXPECT_GE(result.FDP_hat_mat.minCoeff(), 0.0);
    EXPECT_LE(result.FDP_hat_mat.maxCoeff(), 1.0);
}

TEST_F(TRexVDTest, EndToEndIsDeterministicForFixedSeed) {
    TRexVDOptions opt;
    opt.tFDR = 0.2;
    opt.K = 8;
    opt.L_factor = 4;
    opt.calib = CalibMode::CalibrateT;
    opt.seed = 1234;
    opt.verbose = false;
    opt.n_threads = 1;  // single-threaded for a bitwise-reproducible run

    TRexVD s1(opt);
    TRexVD s2(opt);
    TRexVDResult r1 = s1.run(X_, y_);
    TRexVDResult r2 = s2.run(X_, y_);

    ASSERT_EQ(r1.selected_var.size(), r2.selected_var.size());
    for (int i = 0; i < (int)r1.selected_var.size(); ++i)
        EXPECT_EQ(r1.selected_var(i), r2.selected_var(i));
    EXPECT_DOUBLE_EQ(r1.v_thresh, r2.v_thresh);
    EXPECT_EQ(r1.T_stop, r2.T_stop);
}

TEST_F(TRexVDTest, FixedTLModeRuns) {
    TRexVDOptions opt;
    opt.tFDR = 0.2;
    opt.K = 8;
    opt.L_factor = 4;
    opt.T_stop = 3;
    opt.calib = CalibMode::FixedTL;
    opt.seed = 5;
    opt.verbose = false;

    TRexVD selector(opt);
    TRexVDResult result = selector.run(X_, y_);

    EXPECT_EQ(result.T_stop, 3);
    EXPECT_EQ(result.Phi_mat.rows(), 1);   // fixed-T mode records final T only
    EXPECT_GE(result.selected_var.size(), 0);
}

// =================================================================================
// Voting grid, the run without a feasible cell, the check of K
// =================================================================================

/** @brief The voting grid of the T-Rex paper: each level is the one division (K + 2i) / (2K), up to
 *         the last level below 1. A tie Phi = m / K with a level is not above it (K = 24 has such
 *         ties that the sum 0.5 + i / K misses by one unit in the last place).
 */
TEST_F(TRexVDTest, VotingGridEndsAtTheLastLevelBelowOne) {
    for (int K : {20, 5, 2, 24}) {
        TRexVDOptions opt;
        opt.tFDR = 0.2;
        opt.K = K;
        opt.L_factor = 4;
        opt.calib = CalibMode::CalibrateT;
        opt.seed = 42;
        opt.verbose = false;

        TRexVD selector(opt);
        const TRexVDResult result = selector.run(X_, y_);

        const Vec& V = result.V;
        ASSERT_EQ(V.size(), (K + 1) / 2) << "K = " << K;
        for (int i = 0; i < (int)V.size(); ++i) {
            EXPECT_EQ(V(i), double(K + 2 * i) / double(2 * K)) << "K = " << K << ", level " << i;
            if (K % 2 == 0) {
                const int m = K / 2 + i;   // the count whose share m / K equals the level
                EXPECT_FALSE(double(m) / double(K) > V(i)) << "K = " << K << ", tie at level " << i;
            }
        }
        EXPECT_LT(V(V.size() - 1), 1.0) << "K = " << K;
        EXPECT_EQ(result.FDP_hat_mat.cols(), V.size()) << "K = " << K;

        const bool on_grid = (V.array() == result.v_thresh).any();
        EXPECT_TRUE(on_grid || (result.v_thresh == 1.0 && result.selected_var.size() == 0))
            << "K = " << K << ", v_thresh " << result.v_thresh;
    }
}

/** @brief Without a feasible cell the selection is empty and v_thresh is exactly 1. A target of 0
 *         admits the empty cells alone, and the true support fills every level in every row.
 */
TEST_F(TRexVDTest, NoFeasibleCellGivesVThreshOne) {
    struct Mode { CalibMode calib; bool posthoc; int T_stop; };
    for (const Mode& mode : {Mode{CalibMode::CalibrateT, false, -1}, Mode{CalibMode::CalibrateT, true, 3},
                             Mode{CalibMode::FixedTL, false, 1}}) {
        TRexVDOptions opt;
        opt.tFDR = 0.0;
        opt.K = 10;
        opt.L_factor = 4;
        opt.T_stop = mode.T_stop;
        opt.calib = mode.calib;
        opt.posthoc_mode = mode.posthoc;
        opt.seed = 42;
        opt.verbose = false;

        TRexVD selector(opt);
        const TRexVDResult result = selector.run(X_, y_);

        // Some variable is in all K experiments in every row, so no level is empty
        ASSERT_GT(result.Phi_mat.rows(), 0);
        ASSERT_EQ(result.Phi_mat.rowwise().maxCoeff().minCoeff(), 1.0);
        ASSERT_GT(result.FDP_hat_mat.minCoeff(), 0.0);

        EXPECT_EQ(result.selected_var.size(), 0);
        EXPECT_EQ(result.v_thresh, 1.0);
    }
}

/** @brief K below 2 is refused, as in the AD selector. */
TEST_F(TRexVDTest, RefusesFewerThanTwoExperiments) {
    for (int K : {1, 0}) {
        TRexVDOptions opt;
        opt.K = K;
        opt.L_factor = 4;
        opt.seed = 42;
        opt.verbose = false;

        TRexVD selector(opt);
        EXPECT_THROW(selector.run(X_, y_), std::invalid_argument) << "K = " << K;
    }
}

// =================================================================================
// The jackknife of the FDP estimate over the K random experiments
// =================================================================================

namespace {

/** @brief An execution path of TRexVD: the calibration mode, the post-hoc switch, the T ceiling and the
 *         stride of the early stop.
 */
struct JackknifePath {
    const char* name;
    CalibMode   calib;
    bool        posthoc;
    int         T_stop;
    int         stride;

    /** @brief True for the two modes that run at a fixed T and keep one stopping time. */
    bool fixed_T() const { return calib == CalibMode::FixedTL || calib == CalibMode::CalibrateL; }
};

/** @brief Every execution path: fixed T with a fixed and a calibrated L, and the (T, v) search with the
 *         early stop and post hoc, each with a fixed and a calibrated L.
 */
const std::vector<JackknifePath>& jackknife_paths() {
    static const std::vector<JackknifePath> paths = {
        {"FixedTL, T = 1", CalibMode::FixedTL, false, 1, 1},
        {"FixedTL, T = 3", CalibMode::FixedTL, false, 3, 1},
        {"CalibrateL, T = 2", CalibMode::CalibrateL, false, 2, 1},
        {"CalibrateT, early stop", CalibMode::CalibrateT, false, -1, 1},
        {"CalibrateT, early stop, stride 3", CalibMode::CalibrateT, false, -1, 3},
        {"CalibrateT, post hoc", CalibMode::CalibrateT, true, 6, 1},
        {"CalibrateBoth, early stop", CalibMode::CalibrateBoth, false, -1, 1},
        {"CalibrateBoth, post hoc", CalibMode::CalibrateBoth, true, 6, 1},
    };
    return paths;
}

/** @brief Options of the jackknife tests on a path: K experiments, a seeded run, no output. */
TRexVDOptions jackknife_options(const JackknifePath& path, SolverType solver, int K = 8) {
    TRexVDOptions opt;
    opt.tFDR         = 0.2;
    opt.K            = K;
    opt.L_factor     = 4;
    opt.max_L_factor = 10;
    opt.T_stop       = path.T_stop;
    opt.stride_width = path.stride;
    opt.posthoc_mode = path.posthoc;
    opt.solver       = solver;
    opt.calib        = path.calib;
    opt.rho          = (solver == SolverType::AFS) ? 0.7 : 1.0;
    opt.seed         = 42;
    opt.verbose      = false;
    return opt;
}

/** @brief Column of v_thresh in the voting grid, -1 when it is no level of the grid. */
Eigen::Index v_index(const TRexVDResult& r) {
    for (Eigen::Index i = 0; i < r.V.size(); ++i) {
        if (r.V(i) == r.v_thresh) { return i; }
    }
    return -1;
}

/** @brief Row of the selected cell in FDP_hat_mat and Phi_mat: the one row of a fixed-T run, else T_star - 1. */
Eigen::Index cell_row(const TRexVDResult& r, bool fixed_T) {
    return fixed_T ? 0 : static_cast<Eigen::Index>(r.T_star) - 1;
}

/** @brief TRexVD with a look at the records that its jackknife read and at its estimator. */
class ProbeVD : public TRexVD {
public:
    using TRexVD::TRexVD;

    /** @brief The outcomes of the K experiments that the jackknife of the run read. */
    fj::ExperimentRecords records;

    /** @brief Number of stopping times that the estimate of the cell read. */
    int T_history = 0;

    /** @brief The estimate of the selected cell for a history, with the occurrences of the run held. */
    double estimate_at_cell(const MatC& phi_T_mat, const TRexVDResult& r) const {
        const int T = static_cast<int>(phi_T_mat.cols());
        const Vec Phi_held = r.Phi_mat.row(T - 1).transpose();
        const Vec Phi_prime =
            Phi_prime_fun_(static_cast<int>(r.Phi_mat.cols()), T, r.num_dummies, phi_T_mat, Phi_held);
        return fdp_hat_(r.V, Phi_held, Phi_prime)(v_index(r));
    }

    /** @brief The jackknife step of the class on given records and a given cell of `out`. */
    void jackknife(const fj::ExperimentRecords& given_records, int given_T_history, TRexVDResult& out) {
        run_FDP_hat_jackknife_(given_records, given_T_history, out);
    }

protected:
    void run_FDP_hat_jackknife_(const fj::ExperimentRecords& run_records, int run_T_history,
                                TRexVDResult& out) override {
        records   = run_records;
        T_history = run_T_history;
        TRexVD::run_FDP_hat_jackknife_(run_records, run_T_history, out);
    }
};

/** @brief Mean and standard error of the jackknife by a plain recomputation: every leave-one-out history is
 *         counted anew from the records of the other experiments.
 *
 * @param theta    The estimate from all experiments.
 * @param estimate The estimate of the selected cell as a function of the p x T relative occurrences.
 *
 * @return The mean of the pseudo-values, cut to [0, 1], and their standard deviation over sqrt(K).
 */
template <class Estimate>
std::pair<double, double> plain_jackknife(const fj::ExperimentRecords& records, std::size_t p, std::size_t T,
                                          double theta, Estimate estimate) {
    const std::size_t K = records.size();
    std::vector<double> pseudo(K);
    double sum = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        MatC less = MatC::Zero(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(T));
        for (std::size_t other = 0; other < K; ++other) {
            if (other == k) { continue; }
            for (std::size_t t = 0; t < T; ++t) {
                for (const std::size_t j : records[other][t]) {
                    less(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(t)) += 1.0;
                }
            }
        }
        less /= static_cast<double>(K - 1);
        pseudo[k] = static_cast<double>(K) * theta - static_cast<double>(K - 1) * estimate(less);
        sum += pseudo[k];
    }
    const double mean = sum / static_cast<double>(K);
    double ssq = 0.0;
    for (const double f : pseudo) { ssq += (f - mean) * (f - mean); }
    const double se = std::sqrt(ssq / static_cast<double>(K - 1) / static_cast<double>(K));
    return {std::max(0.0, std::min(1.0, mean)), se};
}

/** @brief The cell of the (T, v) search, written out from its rule: among the rows up to the last one with
 *         a feasible level, the feasible cell with the most selected variables, at equal counts the highest
 *         level and then the latest row.
 *
 * @return The stopping time of the cell and the column of its level, (0, -1) without a feasible cell.
 */
std::pair<int, Eigen::Index> cell_by_the_rule(const TRexVDResult& r, double tFDR) {
    Eigen::Index last_feasible_row = -1;
    for (Eigen::Index t = 0; t < r.FDP_hat_mat.rows(); ++t) {
        if ((r.FDP_hat_mat.row(t).array() <= tFDR).any()) { last_feasible_row = t; }
    }
    int best_T = 0;
    Eigen::Index best_v = -1;
    Eigen::Index best_count = -1;
    for (Eigen::Index t = 0; t <= last_feasible_row; ++t) {
        for (Eigen::Index v = 0; v < r.V.size(); ++v) {
            if (r.FDP_hat_mat(t, v) > tFDR) { continue; }
            const Eigen::Index count = (r.Phi_mat.row(t).array() > r.V(v)).count();
            const bool wins = count > best_count
                              || (count == best_count && (v > best_v || (v == best_v && t + 1 > best_T)));
            if (wins) { best_count = count; best_T = static_cast<int>(t) + 1; best_v = v; }
        }
    }
    return {best_T, best_v};
}

/** @brief A result with what the jackknife step reads, made from records by hand: their relative occurrences
 *         per stopping time, the voting grid of their K experiments, the cell (v_thresh, T) and the dummies.
 */
TRexVDResult result_of_records(const fj::ExperimentRecords& records, int p, int T, int num_dummies,
                               double v_thresh) {
    const int K = static_cast<int>(records.size());
    TRexVDResult r;
    r.K           = K;
    r.num_dummies = num_dummies;
    r.T_stop      = T;
    r.T_star      = T;
    r.v_thresh    = v_thresh;
    r.V.resize((K + 1) / 2);
    for (int i = 0; i < (K + 1) / 2; ++i) { r.V(i) = double(K + 2 * i) / double(2 * K); }
    const MatC counts =
        fj::occurrence_counts(records, static_cast<std::size_t>(p), static_cast<std::size_t>(T));
    r.Phi_mat = (counts / double(K)).transpose();
    return r;
}

}  // namespace

/** @brief Before a run the cell is 0 and the two numbers of the jackknife are NaN. */
TEST_F(TRexVDTest, JackknifeNumbersAreNaNBeforeARun) {
    const TRexVDResult result;
    EXPECT_EQ(result.T_star, 0);
    EXPECT_TRUE(std::isnan(result.mean_FDP_hat));
    EXPECT_TRUE(std::isnan(result.sd_FDP_hat));
}

/**
 * @brief The jackknife step on records made by hand, K = 4 experiments at one stopping time.
 *
 * Variable 0 is active in all four experiments and variable 1 in the first three, with p = 4 and L = 4.
 * At the level 0.5 both are selected, the estimate is 13/32, the pseudo-values are 1/4, 1/4, 1/4 and 7/8,
 * their mean is the estimate (the selection is the set above 0.5, the linear case) and the standard error
 * is 5/32. At the level 0.75 variable 0 alone is selected, the estimate is 9/28, the pseudo-values are
 * 33/140 three times and 15/28, their mean is 87/280 and the standard error 3/40.
 */
TEST_F(TRexVDTest, JackknifeStepOnRecordsMadeByHand) {
    const fj::ExperimentRecords records = {{{0, 1}}, {{0, 1}}, {{0, 1}}, {{0}}};
    ProbeVD selector(TRexVDOptions{});

    TRexVDResult low = result_of_records(records, 4, 1, 4, 0.5);
    selector.jackknife(records, 1, low);
    MatC phi_all(4, 1);
    phi_all << 1.0, 0.75, 0.0, 0.0;
    EXPECT_NEAR(selector.estimate_at_cell(phi_all, low), 13.0 / 32.0, 1e-15);
    EXPECT_NEAR(low.mean_FDP_hat, 13.0 / 32.0, 1e-14);
    EXPECT_NEAR(low.sd_FDP_hat, 5.0 / 32.0, 1e-14);

    TRexVDResult high = result_of_records(records, 4, 1, 4, 0.75);
    selector.jackknife(records, 1, high);
    EXPECT_NEAR(selector.estimate_at_cell(phi_all, high), 9.0 / 28.0, 1e-15);
    EXPECT_NEAR(high.mean_FDP_hat, 87.0 / 280.0, 1e-14);
    EXPECT_NEAR(high.sd_FDP_hat, 3.0 / 40.0, 1e-14);
}

/**
 * @brief The mean of the pseudo-values is cut to [0, 1], on records made by hand with K = 4 experiments.
 *
 * Above 1: the records of the test before with p = 15 and L = 7 at the level 0.75. The estimate is cut to 1
 * with and without one of the first three experiments and is 13/14 without the last one, so the
 * pseudo-values are 1, 1, 1 and 17/14 with the mean 59/56, and the standard error is 3/56.
 * Below 0: two stopping times, p = 4, L = 7, the level 0.75, which selects variable 1 alone. The estimate
 * is 25/168 and it is 1/48, 25/189, 95/168 and 17/105 without one experiment, so the pseudo-values are
 * 179/336, 25/126, -185/168 and 23/210 with a mean below 0.
 */
TEST_F(TRexVDTest, JackknifeMeanIsCutToTheUnitInterval) {
    ProbeVD selector(TRexVDOptions{});

    const fj::ExperimentRecords above = {{{0, 1}}, {{0, 1}}, {{0, 1}}, {{0}}};
    TRexVDResult capped = result_of_records(above, 15, 1, 7, 0.75);
    selector.jackknife(above, 1, capped);
    EXPECT_EQ(capped.mean_FDP_hat, 1.0);
    EXPECT_NEAR(capped.sd_FDP_hat, 3.0 / 56.0, 1e-14);

    const fj::ExperimentRecords below = {
        {{1}, {1, 2}}, {{}, {0, 1, 3}}, {{0, 2, 3}, {0, 1, 2, 3}}, {{}, {0, 1, 2, 3}}};
    TRexVDResult floored = result_of_records(below, 4, 2, 7, 0.75);
    selector.jackknife(below, 2, floored);
    MatC phi_all(4, 2);
    phi_all << 0.25, 0.75,
               0.25, 1.0,
               0.25, 0.75,
               0.25, 0.75;
    EXPECT_NEAR(selector.estimate_at_cell(phi_all, floored), 25.0 / 168.0, 1e-15);
    EXPECT_EQ(floored.mean_FDP_hat, 0.0);

    const std::vector<double> pseudo = {179.0 / 336.0, 25.0 / 126.0, -185.0 / 168.0, 23.0 / 210.0};
    double mean = 0.0;
    for (const double f : pseudo) { mean += f / 4.0; }
    ASSERT_LT(mean, 0.0);
    double ssq = 0.0;
    for (const double f : pseudo) { ssq += (f - mean) * (f - mean); }
    EXPECT_NEAR(floored.sd_FDP_hat, std::sqrt(ssq / 3.0 / 4.0), 1e-14);
}

/**
 * @brief The jackknife of every execution path against the estimator and against a plain recomputation.
 *
 * The records give the relative occurrences of the run, the estimator applied to them gives FDP_hat_mat at
 * the selected cell bit for bit, and the two numbers equal a recomputation that counts every leave-one-out
 * history anew, within 1e-12 because it is compiled apart from the library. On the response of the fixture
 * the five true variables carry the whole signal, so a cell below the target exists in every run. A second
 * response with three times the noise gives cells with more variables of a partial occurrence, and a run
 * of it without a cell is checked for its zeros.
 */
TEST_F(TRexVDTest, JackknifeAgreesWithTheEstimatorAndAPlainRecomputationOnEveryPath) {
    std::mt19937_64 rng(11);
    std::normal_distribution<double> N01(0.0, 1.0);
    Vec y_noisy = X_ * beta_true_;
    for (int i = 0; i < n_; ++i) { y_noisy(i) += 0.3 * N01(rng); }
    y_noisy.array() -= y_noisy.mean();

    int cells_compared = 0;
    int cells_with_a_positive_error = 0;
    int runs_without_cell = 0;

    // One run: true if its cell was compared, false if it has no cell and reports the zeros
    const auto check_run = [&](const Vec& y, const JackknifePath& path, SolverType solver, bool cell_is_sure) {
        ProbeVD selector(jackknife_options(path, solver));
        const TRexVDResult result = selector.run(X_, y);

        if (result.T_star == 0) {
            EXPECT_FALSE(cell_is_sure);
            EXPECT_EQ(result.selected_var.size(), 0);
            EXPECT_EQ(result.mean_FDP_hat, 0.0);
            EXPECT_EQ(result.sd_FDP_hat, 0.0);
            ++runs_without_cell;
            return;
        }
        const Eigen::Index v_idx = v_index(result);
        ASSERT_GE(v_idx, 0);
        const Eigen::Index row = cell_row(result, path.fixed_T());
        ASSERT_LT(row, result.FDP_hat_mat.rows());

        // The records: one stopping time at a fixed T, else every stopping time of the run
        const std::size_t K = selector.records.size();
        ASSERT_EQ(K, 8U);
        const std::size_t kept = path.fixed_T() ? 1U : static_cast<std::size_t>(result.T_stop);
        for (std::size_t k = 0; k < K; ++k) {
            ASSERT_EQ(selector.records[k].size(), kept) << "experiment " << k;
        }
        ASSERT_EQ(selector.T_history, path.fixed_T() ? 1 : result.T_star);
        const std::size_t p = static_cast<std::size_t>(p_);
        const std::size_t T = static_cast<std::size_t>(selector.T_history);

        // The records give the occurrences of the run at every stopping time that the estimate reads
        MatC phi_all = fj::occurrence_counts(selector.records, p, T);
        phi_all /= static_cast<double>(K);
        for (std::size_t t = 0; t < T; ++t) {
            const Eigen::Index phi_row = path.fixed_T() ? 0 : static_cast<Eigen::Index>(t);
            for (Eigen::Index j = 0; j < phi_all.rows(); ++j) {
                ASSERT_EQ(phi_all(j, static_cast<Eigen::Index>(t)), result.Phi_mat(phi_row, j))
                    << "variable " << j << ", stopping time " << t + 1;
            }
        }

        // The estimator on them is the stored estimate of the selected cell
        const double theta = selector.estimate_at_cell(phi_all, result);
        EXPECT_EQ(theta, result.FDP_hat_mat(row, v_idx));

        const auto estimate = [&](const MatC& phi) { return selector.estimate_at_cell(phi, result); };
        const std::pair<double, double> plain = plain_jackknife(selector.records, p, T, theta, estimate);
        EXPECT_NEAR(result.mean_FDP_hat, plain.first, 1e-12);
        EXPECT_NEAR(result.sd_FDP_hat, plain.second, 1e-12);
        ++cells_compared;
        if (result.sd_FDP_hat > 0.0) { ++cells_with_a_positive_error; }
    };

    for (const JackknifePath& path : jackknife_paths()) {
        for (const SolverType solver : {SolverType::LARS, SolverType::OMP, SolverType::AFS}) {
            {
                SCOPED_TRACE(testing::Message() << "strong signal, " << path.name << ", solver "
                                                << static_cast<int>(solver));
                check_run(y_, path, solver, true);
            }
            SCOPED_TRACE(testing::Message() << "noisy response, " << path.name << ", solver "
                                            << static_cast<int>(solver));
            check_run(y_noisy, path, solver, false);
        }
    }
    RecordProperty("cells_compared", cells_compared);
    RecordProperty("cells_with_a_positive_error", cells_with_a_positive_error);
    RecordProperty("runs_without_cell", runs_without_cell);
    // 24 runs on each response, and every run of the strong signal has a cell
    EXPECT_EQ(cells_compared + runs_without_cell, 48);
    EXPECT_GE(cells_compared, 24);
}

/** @brief T_star points at the cell that gives the reported selection: the variables whose occurrence in the
 *         row of the cell exceeds v_thresh are the selected ones, the estimate of the cell meets the target,
 *         and on the (T, v) grid the cell is the one that the rule of the search names.
 */
TEST_F(TRexVDTest, TStarPointsAtTheCellOfTheSelection) {
    for (const JackknifePath& path : jackknife_paths()) {
        for (const SolverType solver : {SolverType::LARS, SolverType::OMP, SolverType::AFS}) {
            for (const double tFDR : {0.2, 0.05}) {
                SCOPED_TRACE(testing::Message() << path.name << ", solver " << static_cast<int>(solver)
                                                << ", tFDR " << tFDR);
                TRexVDOptions opt = jackknife_options(path, solver);
                opt.tFDR = tFDR;
                TRexVD selector(opt);
                const TRexVDResult result = selector.run(X_, y_);

                if (path.fixed_T()) {
                    // One row: the cell is at T_stop, or there is none
                    ASSERT_EQ(result.FDP_hat_mat.rows(), 1);
                    const bool feasible = (result.FDP_hat_mat.row(0).array() <= tFDR).any();
                    EXPECT_EQ(result.T_star, feasible ? result.T_stop : 0);
                } else {
                    ASSERT_EQ(result.FDP_hat_mat.rows(), result.T_stop);
                    const std::pair<int, Eigen::Index> cell = cell_by_the_rule(result, tFDR);
                    EXPECT_EQ(result.T_star, cell.first);
                    EXPECT_EQ(v_index(result), cell.second);
                    EXPECT_LE(result.T_star, result.T_stop);
                }
                if (result.T_star == 0) {
                    EXPECT_EQ(result.selected_var.size(), 0);
                    EXPECT_EQ(result.v_thresh, 1.0);
                    continue;
                }

                const Eigen::Index v_idx = v_index(result);
                ASSERT_GE(v_idx, 0);
                const Eigen::Index row = cell_row(result, path.fixed_T());
                ASSERT_LT(row, result.Phi_mat.rows());
                EXPECT_LE(result.FDP_hat_mat(row, v_idx), tFDR);
                std::vector<int> from_cell;
                for (int j = 0; j < p_; ++j) {
                    if (result.Phi_mat(row, j) > result.v_thresh) { from_cell.push_back(j); }
                }
                const std::vector<int> selected(result.selected_var.data(),
                                                result.selected_var.data() + result.selected_var.size());
                EXPECT_EQ(from_cell, selected);
            }
        }
    }
}

/** @brief A run without a feasible cell: at the target 0 the true support fills every level in every row
 *         with a positive estimate, so T_star is 0, the selection is empty and both numbers are 0.
 */
TEST_F(TRexVDTest, NoFeasibleCellGivesZeroForTheJackknife) {
    for (const JackknifePath& path : jackknife_paths()) {
        SCOPED_TRACE(path.name);
        TRexVDOptions opt = jackknife_options(path, SolverType::LARS, 10);
        opt.tFDR = 0.0;
        TRexVD selector(opt);
        const TRexVDResult result = selector.run(X_, y_);

        // Some variable is in all K experiments in every row, so no level is empty
        ASSERT_GT(result.Phi_mat.rows(), 0);
        ASSERT_EQ(result.Phi_mat.rowwise().maxCoeff().minCoeff(), 1.0);
        ASSERT_GT(result.FDP_hat_mat.minCoeff(), 0.0);

        EXPECT_EQ(result.T_star, 0);
        EXPECT_EQ(result.selected_var.size(), 0);
        EXPECT_EQ(result.v_thresh, 1.0);
        EXPECT_EQ(result.mean_FDP_hat, 0.0);
        EXPECT_EQ(result.sd_FDP_hat, 0.0);
    }
}

/** @brief An empty selection has the estimate 0, so both numbers are 0. On a response of noise alone and at
 *         the target 1e-12 a cell with a selected variable has an estimate far above the target, so every
 *         run ends without a cell or at an empty one, whatever the dummies are.
 */
TEST_F(TRexVDTest, EmptySelectionGivesZeroForTheJackknife) {
    std::mt19937_64 rng(7);
    std::normal_distribution<double> N01(0.0, 1.0);
    Vec noise(n_);
    for (int i = 0; i < n_; ++i) { noise(i) = N01(rng); }
    noise.array() -= noise.mean();

    int empty_cells = 0;
    for (const JackknifePath& path : jackknife_paths()) {
        for (const SolverType solver : {SolverType::LARS, SolverType::OMP}) {
            SCOPED_TRACE(testing::Message() << path.name << ", solver " << static_cast<int>(solver));
            TRexVDOptions opt = jackknife_options(path, solver);
            opt.tFDR = 1e-12;
            opt.max_L_factor = 2;
            TRexVD selector(opt);
            const TRexVDResult result = selector.run(X_, noise);

            EXPECT_EQ(result.selected_var.size(), 0);
            EXPECT_EQ(result.mean_FDP_hat, 0.0);
            EXPECT_EQ(result.sd_FDP_hat, 0.0);
            if (result.T_star > 0) { ++empty_cells; }
        }
    }
    RecordProperty("runs_that_end_at_an_empty_cell", empty_cells);
}

/** @brief The cell and the two numbers are equal bit for bit for one, two and four threads of the K-loop. */
TEST_F(TRexVDTest, JackknifeNumbersDoNotDependOnTheThreadCount) {
    for (const JackknifePath& path : jackknife_paths()) {
        for (const SolverType solver : {SolverType::LARS, SolverType::AFS}) {
            SCOPED_TRACE(testing::Message() << path.name << ", solver " << static_cast<int>(solver));
            TRexVDOptions opt = jackknife_options(path, solver, 12);
            opt.n_threads = 1;
            TRexVD serial(opt);
            const TRexVDResult reference = serial.run(X_, y_);
            ASSERT_GT(reference.T_star, 0);
            ASSERT_TRUE(std::isfinite(reference.mean_FDP_hat));
            ASSERT_TRUE(std::isfinite(reference.sd_FDP_hat));

            for (const int threads : {2, 4}) {
                opt.n_threads = threads;
                TRexVD selector(opt);
                const TRexVDResult result = selector.run(X_, y_);
                EXPECT_EQ(result.T_star, reference.T_star) << threads << " threads";
                EXPECT_EQ(result.v_thresh, reference.v_thresh) << threads << " threads";
                EXPECT_EQ(result.mean_FDP_hat, reference.mean_FDP_hat) << threads << " threads";
                EXPECT_EQ(result.sd_FDP_hat, reference.sd_FDP_hat) << threads << " threads";
                EXPECT_TRUE(result.Phi_mat == reference.Phi_mat) << threads << " threads";
                EXPECT_TRUE(result.FDP_hat_mat == reference.FDP_hat_mat) << threads << " threads";
            }
        }
    }
}

/** @brief The mean lies in [0, 1] and the standard error is finite and not negative, on every path and for
 *         an even, an odd and the smallest number of experiments.
 */
TEST_F(TRexVDTest, JackknifeMeanLiesInTheUnitIntervalAndTheErrorIsNotNegative) {
    for (const JackknifePath& path : jackknife_paths()) {
        for (const int K : {2, 9, 20}) {
            for (const double tFDR : {0.05, 0.2, 0.5}) {
                SCOPED_TRACE(testing::Message() << path.name << ", K " << K << ", tFDR " << tFDR);
                TRexVDOptions opt = jackknife_options(path, SolverType::LARS, K);
                opt.tFDR = tFDR;
                TRexVD selector(opt);
                const TRexVDResult result = selector.run(X_, y_);

                EXPECT_TRUE(std::isfinite(result.mean_FDP_hat));
                EXPECT_TRUE(std::isfinite(result.sd_FDP_hat));
                EXPECT_GE(result.mean_FDP_hat, 0.0);
                EXPECT_LE(result.mean_FDP_hat, 1.0);
                EXPECT_GE(result.sd_FDP_hat, 0.0);
            }
        }
    }
}

}  // namespace trex::test::trex_selector_methods::vd::trex_vd
