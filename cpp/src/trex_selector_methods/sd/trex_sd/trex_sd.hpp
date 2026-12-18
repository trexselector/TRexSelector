// ===================================================================================
// trex_sd.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_TREX_SD_HPP
#define TREX_SELECTOR_METHODS_TREX_SD_HPP
// ===================================================================================
/**
 * @file trex_sd.hpp
 *
 * @brief Sparse-Dummy T-Rex Selector (TRexSD): K-experiment orchestrator over
 *        the SD solver family. Two orthogonal solver switches: the dummy law
 *        (General k / Pair / PairGeometric) and the selection algorithm
 *        (LARS / OMP / AFS), nine combinations in total.
 *
 * @details Runs K random experiments (independent sparse-Rademacher dummy
 *          streams), accumulates the relative occurrences Phi_j(T) of every
 *          original variable, and calibrates (v*, T*) against the target FDR
 *          with the T-Rex FDP estimator. The statistical machinery
 *          (voting grid, Phi_prime, FDP_hat, (T, v) search, early-stop /
 *          posthoc execution) is kept verbatim from TRexVD for parity — the
 *          two selectors differ only in the inner solver family.
 *
 *          Contract: X centered with equal-norm columns (unit-L2 or
 *          z-scored), y centered — the SD solver contract. X is not copied
 *          and not modified; the non-const reference is required by the SD
 *          solver map API.
 *
 *          rho_d = 0 auto-calibrates the dummy sparsity once (sd_calibration
 *          at the chosen budget L, stopped at its first feasible level) and
 *          reuses it for all K experiments.
 *
 *          After the selection a jackknife over the K random experiments
 *          gives mean_FDP_hat and sd_FDP_hat of the result: each experiment
 *          is left out once, and the FDP estimate of the selected cell
 *          (v_thresh, T_star) is formed again from the others with the
 *          selection held. The step reads the outcomes of the experiments of
 *          the final run and changes no other result.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// OpenMP compatibility layer
#include <utils/openmp/utils_openmp.hpp>

// SD solver includes (umbrella: bases, all six solvers, calibration)
#include <tsolvers/sd.hpp>

// Jackknife of an estimate over the random experiments
#include <trex_selector_methods/trex_utils/trex_fdp_jackknife.hpp>
#include <utils/fp_classify/fp_classify.hpp>

// ===================================================================================

namespace trex::trex_selector_methods::sd::trex_sd {

// Namespace alias for the jackknife over the random experiments
namespace fj = trex::trex_selector_methods::utils::fdp_jackknife;

// ---------- Enums ----------
// Dummy law of the inner solvers.
//
// WARNING: Pair and PairGeometric (the k = 1 law) are research/validation
// devices, NOT valid selectors at scale — at p = 10^4 both catastrophically
// exceed the target FDR (empirical FDR up to 0.73 / 0.54 at target 0.2): the
// pair null's top quantiles are rare atoms, so dummies are under-represented
// among the extremes and FDP-hat grossly underestimates. Use General (with
// auto-calibrated k) for anything beyond moderate p/n; see trex_sd.md §8.
enum class SDSolverType : uint8_t { General = 0, Pair = 1, PairGeometric = 2 };

// Selection algorithm of the inner solvers (mirrors trex_vd::SolverType):
// LARS equiangular path, OMP greedy full-refit, AFS blended forward stepwise
// (rho = 1 reduces AFS to OMP).
enum class SDAlgo : uint8_t { LARS = 0, OMP = 1, AFS = 2 };

// FixedTL:       user-specified T ceiling and L, calibrate v only.
// CalibrateT:    fix L = L_factor * p, search the (T, v) grid.
// CalibrateL:    L-loop (L = p, 2p, ... until FDP_hat(T=1, v=0.75) <= tFDR),
//                then fixed-T at that L.
// CalibrateBoth: L-loop first, then the (T, v) grid search.
enum class CalibMode : uint8_t { FixedTL = 0, CalibrateT = 1,
                                 CalibrateL = 2, CalibrateBoth = 3 };

// ---------- Options ----------
struct TRexSDOptions {
    double tFDR      = 0.2;
    int    K         = 20;     // number of random experiments, at least 2
    int    L_factor  = 2;      // L = L_factor * p (sparse dummies are cheap)
    int    max_L_factor = 10;  // L-loop ceiling (classic max_dummy_multiplier)
    double rho_d     = 0.0;    // 0 = auto-calibrate once (General solver only)
    int    T_stop    = -1;     // -1 = auto: min(L, ceil(n/2))

    int    stride_width      = 1;
    bool   posthoc_mode      = false;

    // T-loop stagnation stop (dummy-burn guard). Tri-state mirroring the
    // classic TRexControl::tloop_stagnation_stop: nullopt ("auto")
    // resolves by algorithm — DISABLED for LARS (the equiangular path
    // terminates properly on its own; matches the 1.x versions and the T-Rex
    // paper), ENABLED for the greedy solvers (OMP/AFS otherwise run into a
    // noise trap and burn dummies up to the T ceiling).
    std::optional<bool> stagnation_stop = std::nullopt;
    int    max_stale_strides = 5;    // classic recommendation: {3, 5, 7}

    double eps               = 1e-12;
    bool   verbose           = true;
    unsigned long long seed  = 0ULL;

    SDSolverType solver = SDSolverType::General;
    SDAlgo       algo   = SDAlgo::LARS;
    double       rho    = 0.3;   // AFS blend fraction (ignored by LARS/OMP)
    // CalibrateBoth = the genuine T-Rex procedure (adaptive L-loop, then the
    // (T, v) grid) — classic-parity default; fixed-L modes are for studies.
    CalibMode    calib  = CalibMode::CalibrateBoth;

    // Threads of the K-loop: 1 (default) runs the experiments in sequence,
    // the count is capped at K; values below 1 throw.
    int n_threads = 1;
    // Budget of the solvers' own regions (the step-length search): 1
    // (default) serial, at least 1. Serial inside a parallel K-loop.
    int n_inner_threads = 1;
};

// ---------- Result ----------
struct TRexSDResult {
    Eigen::VectorXi selected_var;
    double          v_thresh    = 0.0;   // voting level of the selection, 1 without a feasible cell
    int             T_stop      = 0;
    int             num_dummies = 0;
    double          rho_d_used  = 0.0;
    std::size_t     k_used      = 0;
    Eigen::VectorXd V;             // voting levels 0.5, 0.5 + 1/K, ... up to the last level below 1
    Eigen::MatrixXd FDP_hat_mat;   // (T_stop × |V|), one row in the fixed-T modes
    Eigen::MatrixXd Phi_mat;       // (T_stop × p), one row in the fixed-T modes
    Eigen::VectorXd Phi_prime;
    int             K = 0;

    /** @brief Stopping time T* of the selection: the selected variables are those whose relative
     *  occurrence at T_star dummies exceeds v_thresh. It is the stopping time of the cell (v*, T*)
     *  that the calibration picks: between 1 and T_stop in the modes that search the (T, v) grid,
     *  where row T_star - 1 of FDP_hat_mat and Phi_mat is the row of the cell, and T_stop in the
     *  fixed-T modes, whose matrices hold the one row of T_stop. 0 when no cell satisfies the FDP
     *  constraint: the selection is then empty and v_thresh is 1. */
    int T_star = 0;

    /** @brief Mean of the FDP estimate of the selection over the K random experiments: the mean of
     *  the K jackknife pseudo-values at the cell (v_thresh, T_star), cut to [0, 1]. Each pseudo-value
     *  leaves one experiment out and keeps the selection of the run. 0 for an empty selection. It is
     *  no part of the selection rule and can lie above tFDR. NaN before a run. */
    double mean_FDP_hat = trex::utils::fp_classify::quiet_nan();

    /** @brief Standard error of the FDP estimate of the selection with respect to the K random
     *  experiments: the standard deviation of the pseudo-values over sqrt(K). It describes the
     *  influence of the dummies on the estimate and carries no confidence level. It rests on K - 1
     *  degrees of freedom. 0 for an empty selection, NaN before a run. */
    double sd_FDP_hat = trex::utils::fp_classify::quiet_nan();
};

// ---------- Selector ----------
class TRexSD {
public:
    explicit TRexSD(const TRexSDOptions& opts);

    virtual ~TRexSD() = default;

    /**
     * @brief Run the K random experiments, calibrate and select.
     *
     * @details The calibration mode of the options sets the execution path: a fixed T, or the search
     *  over the (T, v) grid with the early stop or post hoc. After the selection a jackknife over the
     *  K random experiments gives mean_FDP_hat and sd_FDP_hat: each experiment is left out once, and
     *  the FDP estimate of the selected cell is formed again from the others with the selection held.
     *  The step reads the outcomes of the experiments and changes no other result.
     *
     * @param X Design on the contract of the SD solvers (n × p). It is not copied and not modified.
     * @param y Centered response (length n).
     *
     * @return The selection, the cell (v_thresh, T_star), the matrices of the calibration and the
     *         two numbers of the jackknife.
     */
    TRexSDResult run(Eigen::MatrixXd& X, const Eigen::VectorXd& y);

protected:
    // ---- Estimator of the FDP, also read by the jackknife (verbatim parity with trex_vd) ----

    /**
     * @brief Calibrated relative occurrences Phi' that enter the FDP estimate.
     *
     * @details Phi is read only to form the set of the variables above 0.5. The jackknife passes the
     *  occurrences of the full run for it, together with a history without one experiment.
     *
     * @param p           Number of original variables.
     * @param T_stop      Number of stopping times of the history (columns of phi_T_mat).
     * @param num_dummies Number of dummies L.
     * @param phi_T_mat   Relative occurrences per stopping time (p × T_stop).
     * @param Phi         Relative occurrences that form the set above 0.5 (length p).
     *
     * @return Phi' (length p), at most 1 and possibly negative.
     */
    Eigen::VectorXd Phi_prime_fun_(int p, int T_stop, int num_dummies,
                                   const Eigen::MatrixXd& phi_T_mat,
                                   const Eigen::VectorXd& Phi) const;

    /**
     * @brief FDP estimate per voting level: the mean of 1 - Phi' over the variables above the level.
     *
     * @details Phi is read only to form the selection of each level. The estimate is at most 1, and
     *  0 for a level without a selected variable.
     *
     * @param V         Voting levels.
     * @param Phi       Relative occurrences that form the selection of each level (length p).
     * @param Phi_prime Calibrated relative occurrences (length p).
     *
     * @return The estimate per voting level (length of V).
     */
    Eigen::VectorXd fdp_hat_(const Eigen::VectorXd& V, const Eigen::VectorXd& Phi,
                             const Eigen::VectorXd& Phi_prime) const;

    /**
     * @brief Jackknife of the FDP estimate of the selected cell over the K random experiments.
     *
     * @details Called by every execution path after its selection. It sets mean_FDP_hat and
     *  sd_FDP_hat of `out` and changes nothing else. Each experiment is left out once, in the order
     *  of the experiments, and the estimate of Phi_prime_fun_() and fdp_hat_() at (v_thresh, T_star)
     *  is formed again from the others, with the relative occurrences of the full run held for the
     *  selection and for the set above 0.5. No experiment runs again, and the numbers do not depend
     *  on the thread count. Without a feasible cell (T_star = 0) both numbers are 0.
     *
     * @param records   records[k][t - 1], the original variables active in experiment k at the t-th
     *                  stopping time that the run kept: t dummies in the modes that search the (T, v)
     *                  grid, and the one stopping time T_stop in the fixed-T modes.
     * @param T_history Number of stopping times that the estimate of the cell reads: T_star on the
     *                  (T, v) grid, and 1 in the fixed-T modes, which form the estimate from a
     *                  history of one column.
     * @param out       The result of the run, which receives the two numbers.
     */
    virtual void run_FDP_hat_jackknife_(const fj::ExperimentRecords& records, int T_history,
                                        TRexSDResult& out);

private:
    TRexSDOptions opt_;
    double        rho_d_resolved_{0.0};
    std::size_t   k_resolved_{0};
    int           n_inner_resolved_{1};   // the solvers' budget of this run

    // ---- Solver factory ----
    std::unique_ptr<tsolvers::sd::SDTSolver_Base> make_solver_(
        Eigen::Map<Eigen::MatrixXd>& Xm, Eigen::Map<Eigen::VectorXd>& ym,
        int num_dummies, unsigned long long seed, int T_stop) const;

    // ---- Execution paths ----
    TRexSDResult run_fixed_T_(
        Eigen::Map<Eigen::MatrixXd>& Xm, Eigen::Map<Eigen::VectorXd>& ym,
        int T_fixed, int num_dummies, int n_threads, const Eigen::VectorXd& V);

    TRexSDResult run_posthoc_(
        Eigen::Map<Eigen::MatrixXd>& Xm, Eigen::Map<Eigen::VectorXd>& ym,
        int Tstop, int num_dummies, int n_threads, const Eigen::VectorXd& V);

    TRexSDResult run_early_stop_(
        Eigen::Map<Eigen::MatrixXd>& Xm, Eigen::Map<Eigen::VectorXd>& ym,
        int Tstop, int num_dummies, int n_threads, const Eigen::VectorXd& V);

    // ---- L calibration (the T-Rex L-loop) ----
    int calibrate_L_(
        Eigen::Map<Eigen::MatrixXd>& Xm, Eigen::Map<Eigen::VectorXd>& ym,
        int p, int n_threads);

    // ---- Statistical helpers (verbatim parity with trex_vd) ----
    Eigen::VectorXd make_V_(int K) const;

    /** @brief The selection of the (T, v) search and its cell. */
    struct SelectResult {
        Eigen::VectorXi selected_var;
        double v_thresh;
        int    T_star = 0;   // stopping time of the cell (its row + 1), 0 without a feasible cell
    };

    SelectResult select_var_(int p, double tFDR, int T_stop,
                             const Eigen::MatrixXd& FDP_hat_mat,
                             const Eigen::MatrixXd& Phi_mat,
                             const Eigen::VectorXd& V) const;

    // ---- Seeds ----
    std::vector<unsigned long long> make_seeds_(int K) const;
};

}  // namespace trex::trex_selector_methods::sd::trex_sd

// ===================================================================================
#endif /* TREX_SELECTOR_METHODS_TREX_SD_HPP */
// ===================================================================================
