// ===================================================================================
// trex_vd.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_TREX_VD_HPP
#define TREX_SELECTOR_METHODS_TREX_VD_HPP
// ===================================================================================
/**
 * @file trex_vd.hpp
 *
 * @brief Virtual-Dummy T-Rex Selector (TRexVD) with solver dispatch and
 *        calibration modes.
 *
 * @details Ported from the virtual-dummies project (Koka, Machkour, Muma).
 *          The calibration logic is kept verbatim for parity with the
 *          reference implementation, with these deliberate deviations.
 *          Phi_prime is capped at 1 like in trex_core (see compute_Phi_prime
 *          there for the rationale). The voting grid is the one of the T-Rex
 *          paper, 0.5, 0.5 + 1/K, ... up to the last level below 1, each level
 *          one division (K + 2i) / (2K), while the reference adds 0.5 + i / K
 *          and closes the grid with 1 - eps. v_thresh is 1 when no cell meets
 *          the target FDR, and K below 2 is refused.
 *
 * Solver dispatch: SolverType selects LARS / OMP / AFS via VD_Base.
 *
 * Calibration modes:
 *   FixedTL:       user-specified T and L, calibrate v only.
 *   CalibrateT:    fix L = L_factor * p, search (T, v) grid with early stopping.
 *   CalibrateL:    fix T, scan L = p, 2p, ... until FDP_hat(T=1, v=0.75) < alpha.
 *   CalibrateBoth: calibrate L first, then search (T, v).
 *
 * Parallelism: OpenMP (falls back to sequential when not available).
 *
 * After the selection a jackknife over the K random experiments gives
 * mean_FDP_hat and sd_FDP_hat of the result: each experiment is left out
 * once, and the FDP estimate of the selected cell (v_thresh, T_star) is
 * formed again from the others with the selection held. The step reads the
 * outcomes of the experiments of the final run and changes no other result.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// OpenMP compatibility layer
#include <utils/openmp/utils_openmp.hpp>

// VD solver includes
#include <tsolvers/vd.hpp>

// Jackknife of an estimate over the random experiments
#include <trex_selector_methods/trex_utils/trex_fdp_jackknife.hpp>
#include <utils/fp_classify/fp_classify.hpp>

// ===================================================================================

// Embedded into namespace trex::trex_selector_methods::vd::trex_vd
namespace trex::trex_selector_methods::vd::trex_vd {

// Namespace alias for the VD solver family
namespace vd = trex::tsolvers::vd;

// Namespace alias for the jackknife over the random experiments
namespace fj = trex::trex_selector_methods::utils::fdp_jackknife;

using vd::MatC;
using vd::Vec;
using vd::VDDummyLaw;
using vd::VDOptions;

// ---------- Enums ----------
enum class SolverType : uint8_t { LARS = 0, OMP = 1, AFS = 2, AFS_Logistic = 3 };
enum class CalibMode  : uint8_t { FixedTL = 0, CalibrateT = 1, CalibrateL = 2, CalibrateBoth = 3 };

// ---------- Options ----------
struct TRexVDOptions {
    double tFDR         = 0.2;
    int    K            = 20;        // number of random experiments, at least 2
    int    L_factor     = 10;        // L = L_factor * p  (when L is fixed)
    int    T_stop       = -1;        // -1 = auto (min(L, n/2)); >0 = explicit ceiling/fixed T
    int    max_L_factor = 50;        // ceiling for L calibration

    int    stride_width  = 1;        // steps between early-stop checks
    bool   posthoc_mode  = false;    // posthoc (no early stop) vs strided early-stop
    int    max_stale_strides = 3;    // stop if no new reals enter for this many strides
    int    max_vd_proj   = 100;
    double eps           = 1e-12;
    bool   verbose       = true;
    unsigned long long seed = 0ULL;

    SolverType solver    = SolverType::LARS;
    CalibMode  calib     = CalibMode::CalibrateBoth;
    VDDummyLaw dummy_law = VDDummyLaw::Spherical;
    double     rho       = 1.0;      // AFS shrinkage

    // Threads of the K-loop: 1 (default) runs the experiments in sequence,
    // the count is capped at K; values below 1 throw.
    int n_threads       = 1;
};

// ---------- Result ----------
struct TRexVDResult {
    Eigen::VectorXi selected_var;
    double          v_thresh      = 0.0;   // voting level of the selection, 1 without a feasible cell
    int             T_stop        = 0;
    int             num_dummies   = 0;
    int             L_calibrated  = 0;
    Eigen::VectorXd V;              // voting levels 0.5, 0.5 + 1/K, ... up to the last level below 1
    Eigen::MatrixXd FDP_hat_mat;    // (T_stop × |V|), one row in the fixed-T modes
    Eigen::MatrixXd Phi_mat;        // (T_stop × p), one row in the fixed-T modes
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
class TRexVD {
public:
    explicit TRexVD(const TRexVDOptions& opts);

    virtual ~TRexVD() = default;

    /**
     * @brief Run the K random experiments, calibrate and select.
     *
     * @details The calibration mode of the options sets the execution path: a fixed T, or the search
     *  over the (T, v) grid with the early stop or post hoc. After the selection a jackknife over the
     *  K random experiments gives mean_FDP_hat and sd_FDP_hat: each experiment is left out once, and
     *  the FDP estimate of the selected cell is formed again from the others with the selection held.
     *  The step reads the outcomes of the experiments and changes no other result.
     *
     * @param X Design (n × p), prepared as the VD solvers take it. It is read and not changed.
     * @param y Response (length n).
     *
     * @return The selection, the cell (v_thresh, T_star), the matrices of the calibration and the
     *         two numbers of the jackknife.
     */
    TRexVDResult run(const Eigen::Ref<const MatC>& X,
                     const Eigen::Ref<const Vec>&  y);

protected:
    // ---- Estimator of the FDP, also read by the jackknife ----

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
    Vec Phi_prime_fun_(int p, int T_stop, int num_dummies,
                       const MatC& phi_T_mat, const Vec& Phi) const;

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
    Vec fdp_hat_(const Vec& V, const Vec& Phi, const Vec& Phi_prime) const;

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
                                        TRexVDResult& out);

private:
    TRexVDOptions opt_;

    // ---- Solver factory ----
    std::unique_ptr<vd::VD_Base> make_solver_(
        const Eigen::Ref<const MatC>& X,
        const Eigen::Ref<const Vec>& y,
        int num_dummies, unsigned long long seed, int T_stop) const;

    VDOptions make_vd_opts_(unsigned long long seed, int T_stop, int n) const;

    // ---- Execution paths ----
    TRexVDResult run_fixed_T_(
        const Eigen::Ref<const MatC>& X, const Eigen::Ref<const Vec>& y,
        int T_fixed, int num_dummies, int n_threads, const Vec& V);

    TRexVDResult run_posthoc_(
        const Eigen::Ref<const MatC>& X, const Eigen::Ref<const Vec>& y,
        int Tstop, int num_dummies, int n_threads, const Vec& V);

    TRexVDResult run_early_stop_(
        const Eigen::Ref<const MatC>& X, const Eigen::Ref<const Vec>& y,
        int Tstop, int num_dummies, int n_threads, const Vec& V);

    // ---- L calibration ----
    int calibrate_L_(
        const Eigen::Ref<const MatC>& X, const Eigen::Ref<const Vec>& y,
        int p, int n_threads);

    // ---- Statistical helpers ----
    Vec make_V_(int K) const;

    /** @brief The selection of the (T, v) search and its cell. */
    struct SelectResult {
        Eigen::VectorXi selected_var;
        double v_thresh;
        int    T_star = 0;   // stopping time of the cell (its row + 1), 0 without a feasible cell
    };

    SelectResult select_var_(int p, double tFDR, int T_stop,
                             const Eigen::MatrixXd& FDP_hat_mat,
                             const Eigen::MatrixXd& Phi_mat,
                             const Vec& V) const;

    // ---- Seeds ----
    std::vector<unsigned long long> make_seeds_(int K) const;
};

}  // namespace trex::trex_selector_methods::vd::trex_vd

// ===================================================================================
#endif /* TREX_SELECTOR_METHODS_TREX_VD_HPP */
// ===================================================================================
