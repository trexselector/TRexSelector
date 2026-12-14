// ===================================================================================
// tik_lambda2_power_rule.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_TREX_TIKHONOV_TIK_LAMBDA2_POWER_RULE_HPP
#define TREX_SELECTOR_METHODS_TREX_TIKHONOV_TIK_LAMBDA2_POWER_RULE_HPP
// ===================================================================================
/**
 * @file tik_lambda2_power_rule.hpp
 *
 * @brief Data-driven lambda2 for the Tikhonov T-Rex (and for the elastic-net
 *        ridge weight of the GVS T-Rex) by the selector's own principle: on a
 *        grid of lambda2 values, take the smallest one whose
 *        selection is within a tolerance of the LARGEST (the knee).
 *
 * @details
 *   **Why not a fit criterion.** In the Tikhonov T-Rex the quadratic weight
 *   lambda2 does not decide how much noise enters the selection — the dummies
 *   do that, at every lambda2 — it decides how many true members of a
 *   structured group the path reaches before the dummies stop it. Prediction
 *   criteria (cross-validation of the ridge or of a post-selection refit, BIC
 *   and its relatives) judge a fitted estimate and are known to land two
 *   orders of magnitude above the selection-optimal range on K_center, or to
 *   fall back to the lasso support wherever the extra members carry
 *   coefficients an individual fit cannot justify. The T-Rex calibration
 *   itself chooses its internal parameters (the stopping time and the voting
 *   level) by maximizing the number of selected variables subject to the
 *   estimated FDP;
 *   this header applies the same rule to lambda2.
 *
 *   **The rule.** For every lambda2 on a user grid one full selection is run
 *   with the SAME seed, so the probes differ by the penalty alone (common
 *   dummies: the base DummyGenerator's HCONCAT streams are prefix-stable in
 *   the seed). A negative seed of the control draws one seed for all probes,
 *   and the result reports it. With `n_k = |selection at grid point k|` the pick is the knee,
 *   the smallest k with n_k >= max_k n_k - knee_tolerance (the "minimum
 *   sufficient shrinkage" reading of the profile); `knee_tolerance = 0`
 *   reads the largest selection, ties resolved toward the smallest lambda2
 *   (the least reliance on the prior). The knee at tolerance 1 is the
 *   default: in simulations it kept the power of the largest selection and
 *   halved the excess FDR the largest selection pays at high SNR.
 *
 *   The result carries the whole profile — every probe's selection, stopping
 *   time and cost — so criteria that need the selections (a refit, an
 *   information criterion, a prediction error) can be evaluated on the same
 *   runs without repeating them.
 *
 *   **FDR status.** Every probe is a selection that aims to control the FDR at the
 *   target. The pick over the grid depends on y and therefore lies OUTSIDE
 *   the setting of a fixed lambda2; under the global null the union bound gives
 *   P(any selection) <= |grid| x P(any selection at one lambda2), and under
 *   an alternative the exposure is the spread of the counts across the grid,
 *   which on structured designs is dominated by true positives. The rule is
 *   validated in simulations. A sample-splitting use (pick on one half of
 *   the rows, select on the other) restores the setting of a fixed lambda2
 *   at a power cost.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Core>

// T-Rex selector includes
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/tik_lambda2_pick.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include <utils/logging/logger.hpp>

// ===================================================================================

namespace trex {
namespace trex_selector_methods {
namespace ad {
namespace trex_tikhonov {

// ===================================================================================
// Control (the rule enum and the pick live in tik_lambda2_pick.hpp)
// ===================================================================================

/** @brief The control of the rule: the grid and the knee. The control of the
 *  selector, the second input of the rule, holds everything the probes share. */
struct Lambda2PowerRuleControl {

    /** @brief lambda2 candidates (>= 0, finite; sorted ascending and
     *  de-duplicated by the driver), stated for columns of unit L2 norm.
     *  Under ScalingMode::ZSCORE the probes run at these values times
     *  n - 1, as the pilot rule does. Include 0 when "no penalty" must be
     *  an admissible answer — a prior that misfits the truth loses power
     *  monotonically and the rule then switches it off. Default:
     *  `default_lambda2_grid()`, the grid of the pilot rule. */
    std::vector<double> grid = default_lambda2_grid();

    /** @brief How many selections below the maximum still count as "on the
     *  plateau". Default: 1; 0 reads the largest selection. */
    double knee_tolerance = 1.0;
};

/** @brief Old name of Lambda2PowerRuleControl.
 *  @deprecated Use Lambda2PowerRuleControl. */
using Lambda2PowerRuleConfig [[deprecated("Use Lambda2PowerRuleControl")]] = Lambda2PowerRuleControl;


// ===================================================================================
// Results
// ===================================================================================

/** @brief One grid point's selection. */
struct Lambda2Probe {

    /** @brief The lambda2 this probe ran at: the grid value times
     *  `Lambda2PowerRuleResult::grid_scale`. */
    double lambda2 = 0.0;

    /** @brief The selected original variables (0-based, ascending). */
    std::vector<std::size_t> selected_indices;

    /** @brief The calibrated stopping time T_stop of the run. */
    std::size_t T_stop = 0;

    /** @brief Wall-clock seconds of the run. */
    double seconds = 0.0;
};

/** @brief The profile and the pick. */
struct Lambda2PowerRuleResult {

    /** @brief The chosen lambda2, on the working scale of the runs. Supplied
     *  as `lambda2`, it reproduces the selection at the pick. */
    double lambda2 = 0.0;

    /** @brief The factor between the grid of the rule control and the values
     *  the probes ran at: n - 1 under ScalingMode::ZSCORE, 1 otherwise. */
    double grid_scale = 1.0;

    /** @brief The seed every probe ran with: the seed of the control, or the
     *  seed drawn for a negative one. A control with this seed repeats the
     *  profile. -1 when the probes were run by run_lambda2_power_rule()
     *  directly. */
    int seed = -1;

    /** @brief Index of the pick into `probes`. */
    std::size_t index = 0;

    /** @brief Every grid point's selection, ascending in lambda2. */
    std::vector<Lambda2Probe> probes;

    /** @brief The pick diagnostics. */
    Lambda2PickInfo pick;

    /** @brief The pick sits on the first grid point. */
    bool at_lower_end = false;

    /** @brief The pick sits on the last grid point, a boundary solution:
     *  widen the grid before trusting it. */
    bool at_upper_end = false;

    /** @brief Wall-clock seconds of the whole profile. */
    double seconds = 0.0;

    /** @brief The selection at the chosen lambda2. */
    [[nodiscard]] const std::vector<std::size_t>& selection() const { return probes[index].selected_indices; }

    /** @brief The selection counts, ascending in lambda2. */
    [[nodiscard]] std::vector<std::size_t> counts() const
    {
        std::vector<std::size_t> c(probes.size());
        for (std::size_t k = 0; k < probes.size(); ++k) { c[k] = probes[k].selected_indices.size(); }
        return c;
    }
};


// ===================================================================================
// The grid and the seed
// ===================================================================================

/** @brief The validated, ascending, de-duplicated grid (tik_lambda2_pick.hpp). */
inline std::vector<double> lambda2_power_rule_grid(const Lambda2PowerRuleControl& rule_control)
{
    return validate_lambda2_grid(rule_control.grid);
}

/**
 * @brief The seed that every probe of a profile shares, because the probes
 *        share their dummies through it: a seed >= 0 as it is, and for a
 *        negative one a seed drawn once from the hardware entropy source.
 */
inline int shared_probe_seed(int seed)
{
    if (seed >= 0) {
        return seed;
    }
    return static_cast<int>(std::random_device{}() & 0x7FFFFFFFu);
}

/**
 * @brief The refusal of a negative seed by the released power rules.
 * @deprecated The power rules draw one shared seed for a negative seed
 *             (shared_probe_seed()).
 *
 * @throws std::invalid_argument when seed < 0.
 */
[[deprecated("The power rules draw one shared seed for a negative seed, see shared_probe_seed()")]]
inline void require_shared_seed(int seed, const char* who)
{
    if (seed < 0) {
        throw std::invalid_argument(
            std::string(who) + ": seed must be >= 0. The probes share their "
            "dummies through the seed, and a negative seed draws fresh "
            "dummies for every probe. Got: " + std::to_string(seed));
    }
}


// ===================================================================================
// The driver
// ===================================================================================

/**
 * @brief Profile a selector over the grid and pick.
 *
 * @tparam Probe  Callable `Lambda2Probe(double lambda2)` running ONE full
 *                selection at the given lambda2 (same data, same seed) and
 *                returning at least `selected` and `T_stop`; `lambda2` and
 *                `seconds` are filled in here.
 * @param rule_control The grid and the tolerance of the knee.
 * @param probe  The callable that runs one selection.
 * @param grid_scale The factor from the grid to the working scale of the
 *                runs (lambda2_scale_factor()). The probe receives the grid
 *                value times this factor. Default 1.
 * @param verbose Print one line per grid point (default: false).
 */
template <typename Probe>
Lambda2PowerRuleResult run_lambda2_power_rule(const Lambda2PowerRuleControl& rule_control, Probe&& probe,
                                              double grid_scale = 1.0, bool verbose = false)
{
    const std::vector<double> grid = lambda2_power_rule_grid(rule_control);
    const auto t_all = std::chrono::steady_clock::now();

    Lambda2PowerRuleResult res;
    res.grid_scale = grid_scale;
    res.probes.reserve(grid.size());
    for (const double grid_value : grid) {
        const double l2 = grid_value * grid_scale;
        const auto t0 = std::chrono::steady_clock::now();
        Lambda2Probe pr = probe(l2);
        pr.lambda2 = l2;
        pr.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::sort(pr.selected_indices.begin(), pr.selected_indices.end());
        if (verbose) {
            TREX_INFO("[lambda2 power rule] grid point " << (res.probes.size() + 1) << " / " << grid.size()
                      << ": lambda2 = " << l2 << ", " << pr.selected_indices.size() << " selected, "
                      << pr.seconds << " s");
        }
        res.probes.push_back(std::move(pr));
    }

    res.pick         = pick_lambda2_index(res.counts(), rule_control.knee_tolerance);
    res.index        = res.pick.index;
    res.lambda2      = res.probes[res.index].lambda2;
    res.at_lower_end = (res.index == 0);
    res.at_upper_end = (res.index + 1 == res.probes.size());
    res.seconds      = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    return res;
}


// ===================================================================================
// The rule on the two selectors
// ===================================================================================

/**
 * @brief The rule on a TRexTikhonovSelector, on the caller's buffers.
 *
 * @param X     Design (n x p), mapped: every probe normalizes it in place
 *              and hands it back on return (the selector's select()
 *              contract), so X is unchanged after the call and never copied.
 * @param y     Response (n), mapped.
 * @param tikhonov_control The control of every probe. `lambda2` is
 *              overwritten per probe, and the rest (the target `tFDR`, the
 *              penalty structure, K, groups, dummies and the base settings) is
 *              shared. The probes share the `seed` too, and a negative seed
 *              draws one, which the result reports. `verbose` prints one line
 *              per grid point while the probes run quiet.
 * @param rule_control The grid and the tolerance of the knee.
 */
inline Lambda2PowerRuleResult tikhonov_lambda2_power_rule(Eigen::Map<Eigen::MatrixXd> X,
                                                          Eigen::Map<Eigen::VectorXd> y,
                                                          TRexTikhonovControl tikhonov_control,
                                                          const Lambda2PowerRuleControl& rule_control =
                                                              Lambda2PowerRuleControl())
{
    const bool verbose = tikhonov_control.verbose;
    tikhonov_control.seed    = shared_probe_seed(tikhonov_control.seed);
    tikhonov_control.verbose = false;
    const double grid_scale = lambda2_scale_factor(
        tikhonov_control.scaling_mode ==
            trex::trex_selector_methods::ad::utils::data_normalizer::ScalingMode::ZSCORE,
        static_cast<std::size_t>(X.rows()));
    Lambda2PowerRuleResult res = run_lambda2_power_rule(rule_control, [&](double l2) {
        tikhonov_control.lambda2 = l2;
        TRexTikhonovSelector selector(X, y, tikhonov_control);
        selector.select();
        Lambda2Probe pr;
        pr.selected_indices = selector.get_selected_indices();
        pr.T_stop   = selector.get_T_stop();
        return pr;
    }, grid_scale, verbose);
    res.seed = tikhonov_control.seed;
    return res;
}

/** @brief The rule on owned matrices: X and y are copied once, the copies
 *  carry the probes. */
inline Lambda2PowerRuleResult tikhonov_lambda2_power_rule(const Eigen::MatrixXd& X,
                                                          const Eigen::VectorXd& y,
                                                          TRexTikhonovControl tikhonov_control,
                                                          const Lambda2PowerRuleControl& rule_control =
                                                              Lambda2PowerRuleControl())
{
    Eigen::MatrixXd Xc = X;
    Eigen::VectorXd yc = y;
    Eigen::Map<Eigen::MatrixXd> X_map(Xc.data(), Xc.rows(), Xc.cols());
    Eigen::Map<Eigen::VectorXd> y_map(yc.data(), yc.size());
    return tikhonov_lambda2_power_rule(X_map, y_map, std::move(tikhonov_control), rule_control);
}

/**
 * @brief The rule on a TRexGVSSelector (the elastic-net / informed-elastic-net
 *        ridge weight), on the caller's buffers. Same contract as the
 *        Tikhonov overload; `lambda2 = 0` on the grid is the plain lasso
 *        T-Rex, and the selector's warning on lambda2 = 0 stays off there.
 */
inline Lambda2PowerRuleResult gvs_lambda2_power_rule(Eigen::Map<Eigen::MatrixXd> X,
                                                     Eigen::Map<Eigen::VectorXd> y,
                                                     trex_gvs::TRexGVSControl gvs_control,
                                                     const Lambda2PowerRuleControl& rule_control =
                                                         Lambda2PowerRuleControl())
{
    const bool verbose = gvs_control.verbose;
    gvs_control.seed    = shared_probe_seed(gvs_control.seed);
    gvs_control.verbose = false;
    const double grid_scale = lambda2_scale_factor(
        gvs_control.scaling_mode ==
            trex::trex_selector_methods::ad::utils::data_normalizer::ScalingMode::ZSCORE,
        static_cast<std::size_t>(X.rows()));
    Lambda2PowerRuleResult res = run_lambda2_power_rule(rule_control, [&](double l2) {
        gvs_control.lambda2 = l2;
        // lambda2 = 0 is a grid point of the rule (the plain lasso T-Rex), not a request for
        // cross-validation, so the constructor's warning on it stays off
        trex::utils::logging::ScopedWarningsOff quiet(l2 == 0.0);
        trex_gvs::TRexGVSSelector selector(X, y, gvs_control);
        quiet.restore();
        selector.select();
        Lambda2Probe pr;
        pr.selected_indices = selector.get_selected_indices();
        pr.T_stop   = selector.get_result().T_stop;
        return pr;
    }, grid_scale, verbose);
    res.seed = gvs_control.seed;
    return res;
}

/** @brief The GVS rule on owned matrices: X and y are copied once. */
inline Lambda2PowerRuleResult gvs_lambda2_power_rule(const Eigen::MatrixXd& X,
                                                     const Eigen::VectorXd& y,
                                                     trex_gvs::TRexGVSControl gvs_control,
                                                     const Lambda2PowerRuleControl& rule_control =
                                                         Lambda2PowerRuleControl())
{
    Eigen::MatrixXd Xc = X;
    Eigen::VectorXd yc = y;
    Eigen::Map<Eigen::MatrixXd> X_map(Xc.data(), Xc.rows(), Xc.cols());
    Eigen::Map<Eigen::VectorXd> y_map(yc.data(), yc.size());
    return gvs_lambda2_power_rule(X_map, y_map, std::move(gvs_control), rule_control);
}

/** @brief Refuses a derived control when the program compiles: TRexSPCAControl belongs to TRexSPCASelector,
 *  and the GVS rule would drop its own fields. The base part passes with a cast to `const TRexGVSControl&`.
 *  @tparam Control A control that derives from TRexGVSControl. */
template <class XType, class YType, class Control,
          std::enable_if_t<tc::is_derived_control_v<Control, trex_gvs::TRexGVSControl>, int> = 0>
Lambda2PowerRuleResult gvs_lambda2_power_rule(XType&&, YType&&, const Control&,
                                              const Lambda2PowerRuleControl& = Lambda2PowerRuleControl())
{
    static_assert(!tc::is_derived_control_v<Control, trex_gvs::TRexGVSControl>,
                  "gvs_lambda2_power_rule takes a TRexGVSControl. A derived control, such as TRexSPCAControl, "
                  "belongs to its own selector, such as TRexSPCASelector. The base part passes with "
                  "static_cast<const TRexGVSControl&>(control).");
    return {};
}


// ===================================================================================
// The released forms
// ===================================================================================

/** @brief The released form of the Tikhonov rule on the caller's buffers.
 *  @deprecated Use tikhonov_lambda2_power_rule(X, y, tikhonov_control,
 *  rule_control) with the fields tFDR, seed and verbose of the control. The
 *  arguments overwrite these fields of a copy of tikhonov_control. */
[[deprecated("Use tikhonov_lambda2_power_rule(X, y, tikhonov_control, rule_control) with "
             "tikhonov_control.tFDR, .seed and .verbose")]]
inline Lambda2PowerRuleResult tikhonov_lambda2_power_rule(Eigen::Map<Eigen::MatrixXd> X,
                                                          Eigen::Map<Eigen::VectorXd> y,
                                                          double tFDR,
                                                          TRexTikhonovControl tikhonov_control,
                                                          int seed,
                                                          const Lambda2PowerRuleControl& rule_control,
                                                          bool verbose = false)
{
    return tikhonov_lambda2_power_rule(
        X, y, tc::control_with_arguments(std::move(tikhonov_control), tFDR, seed, verbose), rule_control);
}

/** @brief The released form of the Tikhonov rule on owned matrices.
 *  @deprecated Use tikhonov_lambda2_power_rule(X, y, tikhonov_control,
 *  rule_control) with the fields tFDR, seed and verbose of the control. */
[[deprecated("Use tikhonov_lambda2_power_rule(X, y, tikhonov_control, rule_control) with "
             "tikhonov_control.tFDR, .seed and .verbose")]]
inline Lambda2PowerRuleResult tikhonov_lambda2_power_rule(const Eigen::MatrixXd& X,
                                                          const Eigen::VectorXd& y,
                                                          double tFDR,
                                                          TRexTikhonovControl tikhonov_control,
                                                          int seed,
                                                          const Lambda2PowerRuleControl& rule_control,
                                                          bool verbose = false)
{
    return tikhonov_lambda2_power_rule(
        X, y, tc::control_with_arguments(std::move(tikhonov_control), tFDR, seed, verbose), rule_control);
}

/** @brief The released form of the GVS rule on the caller's buffers.
 *  @deprecated Use gvs_lambda2_power_rule(X, y, gvs_control, rule_control)
 *  with the fields tFDR, seed and verbose of the control. The arguments
 *  overwrite these fields of a copy of gvs_control. */
[[deprecated("Use gvs_lambda2_power_rule(X, y, gvs_control, rule_control) with "
             "gvs_control.tFDR, .seed and .verbose")]]
inline Lambda2PowerRuleResult gvs_lambda2_power_rule(Eigen::Map<Eigen::MatrixXd> X,
                                                     Eigen::Map<Eigen::VectorXd> y,
                                                     double tFDR,
                                                     trex_gvs::TRexGVSControl gvs_control,
                                                     int seed,
                                                     const Lambda2PowerRuleControl& rule_control,
                                                     bool verbose = false)
{
    return gvs_lambda2_power_rule(
        X, y, tc::control_with_arguments(std::move(gvs_control), tFDR, seed, verbose), rule_control);
}

/** @brief The released form of the GVS rule on owned matrices.
 *  @deprecated Use gvs_lambda2_power_rule(X, y, gvs_control, rule_control)
 *  with the fields tFDR, seed and verbose of the control. */
[[deprecated("Use gvs_lambda2_power_rule(X, y, gvs_control, rule_control) with "
             "gvs_control.tFDR, .seed and .verbose")]]
inline Lambda2PowerRuleResult gvs_lambda2_power_rule(const Eigen::MatrixXd& X,
                                                     const Eigen::VectorXd& y,
                                                     double tFDR,
                                                     trex_gvs::TRexGVSControl gvs_control,
                                                     int seed,
                                                     const Lambda2PowerRuleControl& rule_control,
                                                     bool verbose = false)
{
    return gvs_lambda2_power_rule(
        X, y, tc::control_with_arguments(std::move(gvs_control), tFDR, seed, verbose), rule_control);
}

/** @brief Refuses a derived control in the released forms of the GVS rule as well, with the text of the form
 *  with the control.
 *  @tparam Control A control that derives from TRexGVSControl. */
template <class XType, class YType, class Control,
          std::enable_if_t<tc::is_derived_control_v<Control, trex_gvs::TRexGVSControl>, int> = 0>
Lambda2PowerRuleResult gvs_lambda2_power_rule(XType&& X, YType&& y, double, const Control& control, int,
                                              const Lambda2PowerRuleControl& rule_control, bool = false)
{
    return gvs_lambda2_power_rule(std::forward<XType>(X), std::forward<YType>(y), control, rule_control);
}

}  // namespace trex_tikhonov
}  // namespace ad
}  // namespace trex_selector_methods
}  // namespace trex

#endif  // TREX_SELECTOR_METHODS_TREX_TIKHONOV_TIK_LAMBDA2_POWER_RULE_HPP
