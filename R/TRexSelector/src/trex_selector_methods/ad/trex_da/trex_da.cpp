// ===================================================================================
// trex_da.cpp
// ===================================================================================
/**
 * @file trex_da.cpp
 *
 * @brief Implementation of the dependency-aware T-Rex selector (T-Rex+DA).
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// T-Rex+DA header
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include <utils/fp_classify/fp_classify.hpp>

// AR(1) window shared with the screening selector
#include <trex_selector_methods/ad/trex_utils/trex_da_window.hpp>

// Warning stream
#include <utils/logging/logger.hpp>

// Real numbers of the texts, independent of the locale
#include <utils/number_text.hpp>

// ===================================================================================

namespace trex::trex_selector_methods::ad::trex_da {

// Namespace aliases
namespace text = trex::utils::text;
namespace tc   = trex::trex_selector_methods::ad::trex_core;
namespace dn   = trex::trex_selector_methods::ad::utils::data_normalizer;
namespace er   = trex::trex_selector_methods::ad::utils::experiment_runner;
namespace dw   = trex::trex_selector_methods::ad::utils::da_window;
namespace hac  = trex::ml_methods::clustering::hierarchical::agglomerative;


// ===================================================================================
// Constructor
// ===================================================================================

namespace {

/** @brief Base control of a T-Rex+DA run: a band left to the selector gets the DA width. */
tc::TRexControl with_dependency_aware_band(tc::TRexControl ctrl) {
    if (ctrl.solver_params.exch_tie_alpha < 0.0) {
        ctrl.solver_params.exch_tie_alpha = DA_EXCH_TIE_ALPHA;
    }
    return ctrl;
}

/**
 * @brief Resolves the defaults of a T-Rex+DA control and checks its own fields.
 *
 * @details Runs inside the base constructor, behind its checks and before X is standardized.
 *
 * @param da_control The control: supplied prior groups set the method, and a grid length of 0
 *        becomes min(20, p).
 * @param p Number of predictors.
 *
 * @throws std::invalid_argument for a value out of range.
 */
void resolve_and_validate_da_control(TRexDAControl& da_control, std::size_t p) {

    const std::string who = "TRexDASelector: ";
    using ::trex::utils::text::number;

    // Prior groups override method
    if (!da_control.prior_groups.empty()) {
        da_control.da_method = DAMethod::PRIOR_GROUPS;
    }

    // Supplied groups set PRIOR_GROUPS above, so the method without groups
    // was chosen by hand.
    // BT cuts a hierarchical clustering of the columns, which needs two of them
    if (da_control.da_method == DAMethod::BT && p < 2) {
        throw std::invalid_argument(
            who + "da_method = BT clusters the columns, which needs at least 2 of them. Got: p = " +
            std::to_string(p));
    }
    if (da_control.da_method == DAMethod::PRIOR_GROUPS &&
        da_control.prior_groups.empty()) {
        throw std::invalid_argument(
            who + "da_method = PRIOR_GROUPS needs prior_groups. The selector sets the method itself when "
            "prior_groups is supplied.");
    }

    if (!da_control.prior_groups.empty()) {
        for (const auto& level : da_control.prior_groups) {
            if (level.size() != p) {
                throw std::invalid_argument(
                    who + "every level of prior_groups must have one entry per predictor. Got: " +
                    std::to_string(level.size()) + " entries and " + std::to_string(p) + " predictors.");
            }
            for (const auto label : level) {
                if (label < 0) {
                    throw std::invalid_argument(
                        who + "the labels of prior_groups must be >= 0. Got: " + std::to_string(label));
                }
            }
        }
    }

    // Written so that a NaN fails the check as well.
    if (!(da_control.rho_thresh_da >= 0.0 && da_control.rho_thresh_da <= 1.0)) {
        throw std::invalid_argument(
            who + "rho_thresh_da must be in [0, 1]. Got: " + number(da_control.rho_thresh_da));
    }

    // AR1: a threshold of 1 gives a window of half-width 0, which holds no
    // neighbor and switches the correction off.
    if (da_control.da_method == DAMethod::AR1 && da_control.rho_thresh_da >= 1.0) {
        throw std::invalid_argument(
            who + "rho_thresh_da must be in [0, 1) for da_method = AR1. Got: " +
            number(da_control.rho_thresh_da));
    }

    // Check linkage method is one of the supported ones (BT and PRIOR_GROUPS
    // both run hierarchical clustering with this linkage).
    if (da_control.da_method == DAMethod::BT ||
        da_control.da_method == DAMethod::PRIOR_GROUPS) {
        auto lm = da_control.hc_linkage;
        if (lm != hac::LinkageMethod::SINGLE &&
            lm != hac::LinkageMethod::COMPLETE &&
            lm != hac::LinkageMethod::AVERAGE &&
            lm != hac::LinkageMethod::WPGMA) {
            throw std::invalid_argument(who + "hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA.");
        }
    }

    // The full grid of BT and of prior groups has p thresholds (p - 1 merge
    // heights and rho = 1), so a longer grid repeats thresholds. NN shares
    // the bound.
    const bool uses_grid = da_control.da_method == DAMethod::BT ||
                           da_control.da_method == DAMethod::NN ||
                           da_control.da_method == DAMethod::PRIOR_GROUPS;
    if (uses_grid && da_control.hc_grid_length > p) {
        throw std::invalid_argument(
            who + "hc_grid_length must be in [1, p], or 0 for min(20, p). Got: hc_grid_length = " +
            std::to_string(da_control.hc_grid_length) + ", p = " + std::to_string(p));
    }
    if (da_control.hc_grid_length == 0) {
        da_control.hc_grid_length = std::min<std::size_t>(20, p);
    }
}

} // namespace



TRexDASelector::TRexDASelector(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::VectorXd>& y,
    TRexDAControl da_control
) :
    TRexSelector(X, y, with_dependency_aware_band(da_control),
                 [&da_control](const tc::TRexControl& base, std::size_t, std::size_t p) {
                     tc::refuse_foreign_solver(base.solver_type, "TRexDASelector");
                     resolve_and_validate_da_control(da_control, p);
                 },
                 "TRexDASelector"),
    da_control_(std::move(da_control))
{
}


// ===================================================================================
// Hook override: on_select_begin — dependency-structure setup before the L-loop
// ===================================================================================

void TRexDASelector::on_select_begin() {

    if (verbose_) { print_progress("DA: Building dependency structure..."); }
    setup_da();

    if (verbose_) {
        std::string method_str;
        switch (da_control_.da_method) {
            case DAMethod::AR1:          method_str = "AR1";          break;
            case DAMethod::EQUI:         method_str = "EQUI";         break;
            case DAMethod::BT:           method_str = "BT";           break;
            case DAMethod::NN:           method_str = "NN";           break;
            case DAMethod::PRIOR_GROUPS: method_str = "PRIOR_GROUPS"; break;
        }
        print_progress("DA: Method = " + method_str +
                      (da_setup_.use_bt_style
                          ? " (BT-style, rho_grid_len = " +
                            std::to_string(da_setup_.rho_grid_len) + ")"
                          : ""));
    }
}


// ===================================================================================
// Hook override: evaluate_step — experiment + DA deflation + FDP
// ===================================================================================

TRexDASelector::StepView TRexDASelector::evaluate_step(
    std::size_t num_dummies,
    std::size_t T_stop,
    bool use_warm_start,
    er::ExperimentStrategy strategy,
    std::size_t seed_factor,
    std::size_t existing_on_disk)
{
    auto cfg = build_runner_config(num_dummies, T_stop, use_warm_start,
                                 strategy, seed_factor, existing_on_disk);

    StepView view;
    view.exp_results = experiment_runner_->run(cfg);

    // DA deflation
    DACorrectionResult da_corr = da_correct(view.exp_results.phi_T_mat,
                                           view.exp_results.Phi,
                                           T_stop);

    if (da_setup_.use_bt_style) {
        auto [phi_prime_bt,
              fdp_hat_bt] = compute_FDP_bt(da_corr, num_dummies);

        Phi_bt_last_       = std::move(da_corr.Phi_bt);
        Phi_prime_bt_last_ = std::move(phi_prime_bt);
        FDP_hat_bt_last_   = std::move(fdp_hat_bt);

        const auto opt_bt = static_cast<Eigen::Index>(da_setup_.opt_point_bt);
        view.Phi       = Phi_bt_last_.col(opt_bt);
        view.Phi_prime = Phi_prime_bt_last_.col(opt_bt);
        view.FDP_hat   = FDP_hat_bt_last_.col(opt_bt);
    } else {
        view.Phi       = da_corr.Phi;
        view.Phi_prime = compute_Phi_prime(da_corr.phi_T_mat,
                                         da_corr.Phi,
                                         num_dummies);
        view.FDP_hat   = compute_FDP_hat(voting_grid_,
                                       view.Phi,
                                       view.Phi_prime);
    }

    Phi_prime_last_ = view.Phi_prime;
    return view;
}


// ===================================================================================
// Overrides: T-loop accumulators (extend base with BT side accumulators)
// ===================================================================================

void TRexDASelector::init_T_accumulators(std::size_t capacity, std::size_t v_len) {
    TRexSelector::init_T_accumulators(capacity, v_len);

    if (da_setup_.use_bt_style) {
        const auto cap_idx = static_cast<Eigen::Index>(capacity);
        const auto p_idx   = static_cast<Eigen::Index>(p_);
        const auto v_idx   = static_cast<Eigen::Index>(v_len);

        phi_acc_bt_.assign(da_setup_.rho_grid_len,
                           Eigen::MatrixXd::Zero(cap_idx, p_idx));
        fdp_acc_bt_.assign(da_setup_.rho_grid_len,
                           Eigen::MatrixXd::Zero(cap_idx, v_idx));
    } else {
        phi_acc_bt_.clear();
        fdp_acc_bt_.clear();
    }
}


void TRexDASelector::grow_T_accumulators(std::size_t old_capacity,
                                       std::size_t new_capacity) {
    TRexSelector::grow_T_accumulators(old_capacity, new_capacity);

    if (!da_setup_.use_bt_style) return;

    const auto old_cap = static_cast<Eigen::Index>(old_capacity);
    const auto new_cap = static_cast<Eigen::Index>(new_capacity);
    for (std::size_t r = 0; r < da_setup_.rho_grid_len; ++r) {
        phi_acc_bt_[r].conservativeResize(new_cap, Eigen::NoChange);
        fdp_acc_bt_[r].conservativeResize(new_cap, Eigen::NoChange);
        phi_acc_bt_[r].bottomRows(new_cap - old_cap).setZero();
        fdp_acc_bt_[r].bottomRows(new_cap - old_cap).setZero();
    }
}


void TRexDASelector::append_T_row(Eigen::Index row_idx, const StepView& view) {
    TRexSelector::append_T_row(row_idx, view);

    if (!da_setup_.use_bt_style) return;

    for (std::size_t r = 0; r < da_setup_.rho_grid_len; ++r) {
        const auto rc = static_cast<Eigen::Index>(r);
        phi_acc_bt_[r].row(row_idx) = Phi_bt_last_.col(rc).transpose();
        fdp_acc_bt_[r].row(row_idx) = FDP_hat_bt_last_.col(rc).transpose();
    }
}


void TRexDASelector::trim_T_accumulators(Eigen::Index n_rows) {
    TRexSelector::trim_T_accumulators(n_rows);

    if (!da_setup_.use_bt_style) return;

    for (std::size_t r = 0; r < da_setup_.rho_grid_len; ++r) {
        phi_acc_bt_[r].conservativeResize(n_rows, Eigen::NoChange);
        fdp_acc_bt_[r].conservativeResize(n_rows, Eigen::NoChange);
    }
}


// ===================================================================================
// Hook override: finalize_selection_result — DA selection + result widening
// ===================================================================================
//
// The inherited select() has already run the standard pipeline: it computed a
// raw (undeflated) Phi_prime_, a base 2D selection on the canonical channel,
// and stored both into `base_result`. This hook replaces them with the
// DA-corrected quantities: the deflated Phi_prime from the last evaluate_step,
// and the 3D (T, v, rho) selection for BT-style methods. Cleanup and X
// denormalization remain with the inherited select().

void TRexDASelector::run_FDP_hat_jackknife(tc::TRexResult& /*result*/) {
    // The cell of this class is selected in finalize_selection_result(), which runs the jackknife
}


void TRexDASelector::jackknife_selected_cell() {

    const tc::fj::ExperimentRecords records = take_experiment_records();

    double mean = trex::utils::fp_classify::quiet_nan();
    double se   = trex::utils::fp_classify::quiet_nan();

    const std::size_t T = da_result_.T_star;
    const bool use_bt = da_setup_.use_bt_style;

    if (T == 0 || da_result_.selected_indices.empty()) {
        // An empty selection has the estimate 0 from every set of experiments
        mean = 0.0;
        se   = 0.0;
    } else if (records.size() >= 2) {

        // Voting level and rho level of the selection on their grids
        Eigen::Index v_idx = -1;
        for (Eigen::Index i = 0; i < voting_grid_.size(); ++i) {
            if (voting_grid_(i) == da_result_.v_thresh) { v_idx = i; break; }
        }
        Eigen::Index r_idx = use_bt ? -1 : 0;
        if (use_bt) {
            for (Eigen::Index i = 0; i < da_setup_.rho_grid.size(); ++i) {
                if (da_setup_.rho_grid(i) == da_result_.rho_thresh) { r_idx = i; break; }
            }
        }

        const auto row = static_cast<Eigen::Index>(T) - 1;
        const bool has_row = use_bt
            ? (r_idx >= 0 && static_cast<std::size_t>(r_idx) < phi_acc_bt_.size()
               && row < phi_acc_bt_[static_cast<std::size_t>(r_idx)].rows())
            : (row < Phi_mat_.rows());

        if (v_idx >= 0 && has_row) {
            // The deflated occurrences of the full run hold the selection and the set above 0.5
            const Eigen::VectorXd Phi_held = use_bt
                ? Eigen::VectorXd(phi_acc_bt_[static_cast<std::size_t>(r_idx)].row(row).transpose())
                : Eigen::VectorXd(Phi_mat_.row(row).transpose());

            const auto estimate = [&](const Eigen::MatrixXd& phi_T_mat) {
                // Deflation factors from the occurrences of this history, as in evaluate_step()
                const Eigen::VectorXd Phi_last = phi_T_mat.col(phi_T_mat.cols() - 1);
                const DACorrectionResult da_corr = da_correct(
                    phi_T_mat, Phi_last, T,
                    use_bt ? std::optional<std::size_t>(static_cast<std::size_t>(r_idx)) : std::nullopt);
                const Eigen::MatrixXd& deflated = use_bt
                    ? da_corr.phi_T_array_bt[static_cast<std::size_t>(r_idx)]
                    : da_corr.phi_T_mat;
                const Eigen::VectorXd Phi_prime = compute_Phi_prime(deflated, Phi_held, num_dummies_);
                return compute_FDP_hat(voting_grid_, Phi_held, Phi_prime)(v_idx);
            };
            const tc::fj::JackknifeResult jack =
                tc::fj::jackknife_over_experiments(records, p_, T, estimate);
            mean = std::max(0.0, std::min(1.0, jack.mean));
            se   = jack.standard_error;
        }
    }

    mean_FDP_hat_           = mean;
    sd_FDP_hat_             = se;
    da_result_.mean_FDP_hat = mean;
    da_result_.sd_FDP_hat   = se;
}


tc::TRexResult TRexDASelector::finalize_selection_result(
    tc::TRexResult&& base_result)
{
    const bool use_bt = da_setup_.use_bt_style;

    // 1. Final Phi_prime: overwrite the raw value the base pipeline computed
    //    with the deflated one cached by evaluate_step().
    if (use_bt) {
        Phi_prime_ = Phi_prime_bt_last_.col(
            static_cast<Eigen::Index>(da_setup_.opt_point_bt));
    } else {
        Phi_prime_ = Phi_prime_last_;
    }

    // 2. Variable selection
    if (use_bt) {
        // 3D argmax over (T, v, rho); discards the base 2D selection that
        // the inherited select() computed on the canonical opt-rho channel.
        da_result_ = select_variables_bt(
            fdp_acc_bt_,
            phi_acc_bt_,
            voting_grid_,
            da_setup_.rho_grid,
            T_stop_);
    } else {
        // AR1/EQUI: the base 2D selection in `base_result` was computed on
        // the DEFLATED accumulators (evaluate_step feeds deflated rows), so
        // it is already the DA selection — adopt it.
        da_result_.selected_var = base_result.selected_var;
        da_result_.selected_indices = base_result.selected_indices;
        da_result_.v_thresh     = base_result.v_thresh;
        da_result_.R_mat        = base_result.R_mat;
        da_result_.T_star       = base_result.T_star;
        da_result_.rho_thresh   = tc::AUTO_ESTIMATE_CORRELATION;
    }

    // 3. Common fields
    da_result_.T_stop         = T_stop_;
    da_result_.num_dummies    = num_dummies_;
    da_result_.dummy_multiplier_L = dummy_multiplier_L_;
    da_result_.Phi_prime      = Phi_prime_;
    da_result_.voting_grid    = voting_grid_;
    da_result_.da_method_used         = da_control_.da_method;
    // AR1 and EQUI work with a coefficient. The other methods use none and report 0
    const bool uses_coefficient =
        da_control_.da_method == DAMethod::AR1 || da_control_.da_method == DAMethod::EQUI;
    da_result_.corr_coef_used       = uses_coefficient ? da_setup_.corr_coef_used : 0.0;
    da_result_.rho_grid       = da_setup_.rho_grid;

    if (use_bt) {
        da_result_.FDP_hat_mat      = Eigen::MatrixXd();  // Not used for BT
        da_result_.Phi_mat          = Eigen::MatrixXd();
        da_result_.FDP_hat_array_bt = fdp_acc_bt_;
        da_result_.Phi_array_bt     = phi_acc_bt_;
    } else {
        da_result_.FDP_hat_mat = FDP_hat_mat_;
        da_result_.Phi_mat     = Phi_mat_;
    }

    // Re-store: for BT-style this replaces the base 2D selection recorded by
    // the inherited select() with the DA selection.
    store_results(da_result_);

    // Jackknife of the deflated FDP estimate at the selected cell (reads the outcomes of the
    // last step and the accumulators, changes no other result)
    jackknife_selected_cell();

    if (verbose_) {
        print_progress("DA: Selection complete. Selected " +
                      std::to_string(get_num_selected()) + " variables.");
    }

    // 4. Return the base-sliced result (cleanup + denormalization follow in
    //    the inherited select()).
    base_result.selected_var   = da_result_.selected_var;
    base_result.selected_indices = da_result_.selected_indices;
    base_result.v_thresh       = da_result_.v_thresh;
    base_result.R_mat          = da_result_.R_mat;
    base_result.T_stop         = da_result_.T_stop;
    base_result.T_star         = da_result_.T_star;
    base_result.num_dummies    = da_result_.num_dummies;
    base_result.dummy_multiplier_L = da_result_.dummy_multiplier_L;
    base_result.FDP_hat_mat    = da_result_.FDP_hat_mat;
    base_result.Phi_mat        = da_result_.Phi_mat;
    base_result.Phi_prime      = da_result_.Phi_prime;
    base_result.voting_grid    = da_result_.voting_grid;
    base_result.mean_FDP_hat   = da_result_.mean_FDP_hat;
    base_result.sd_FDP_hat     = da_result_.sd_FDP_hat;
    return base_result;
}



// ===================================================================================
// DA Setup — Dispatcher
// ===================================================================================

void TRexDASelector::setup_da() {
    if (!da_control_.prior_groups.empty()) {
        setup_da_prior_groups();
    } else {
        switch (da_control_.da_method) {
            case DAMethod::BT:           setup_da_bt();   break;
            case DAMethod::NN:           setup_da_nn();   break;
            case DAMethod::AR1:          setup_da_ar1();  break;
            case DAMethod::EQUI:         setup_da_equi(); break;
            case DAMethod::PRIOR_GROUPS:
                throw std::logic_error("TRexDASelector: da_method = PRIOR_GROUPS needs prior_groups.");
        }
    }
}


// ===================================================================================
// DA Setup 1: Prior Groups (constrained sub-clustering)
// ===================================================================================
//
// The prior groups are merge CONSTRAINTS on the dependency structure, not
// deflation neighborhoods. The nearest-partner penalty Psi (Definition 1 of
// the T-Rex+DA paper) assumes tight neighborhoods in which the closest-Phi
// member is a genuine shadow.
// Inside a large user group nearly every variable has SOME member with an
// almost identical Phi, so delta -> 2 uniformly and the shadow/active ranking is
// left invariant.
// Sub-clustering within each group restores the deflation's operating assumptions:
// HAC on the correlation distance runs per group (merges across group boundaries
// are structurally impossible), and the rho grid spans from whole-group
// neighborhoods (coarsest cut) down to the conservative rho = 1 singleton
// anchor, exactly like DA-BT.

void TRexDASelector::setup_da_prior_groups() {
    const auto p = static_cast<Eigen::Index>(p_);
    const std::size_t grid_len = da_control_.hc_grid_length;
    const auto& levels = da_control_.prior_groups;

    // 1. Constraint partition: finest common refinement of all levels. Two
    //    variables share a constraint group iff they share a label on EVERY
    //    level; composite keys are mapped to consecutive ids.
    std::vector<Eigen::Index> constraint(static_cast<std::size_t>(p));
    {
        std::map<std::vector<Eigen::Index>, Eigen::Index> ids;
        std::vector<Eigen::Index> key(levels.size());
        for (Eigen::Index j = 0; j < p; ++j) {
            for (std::size_t l = 0; l < levels.size(); ++l) {
                key[l] = levels[l][static_cast<std::size_t>(j)];
            }
            const auto it = ids.try_emplace(
                key, static_cast<Eigen::Index>(ids.size())).first;
            constraint[static_cast<std::size_t>(j)] = it->second;
        }
    }
    const auto constraint_groups =
        hac::DendrogramUtils::group_indices_by_label(constraint);
    const std::size_t num_groups = constraint_groups.size();

    // 2. Constrained HAC: one dendrogram per constraint group; pool the merge
    //    heights for the global rho grid.
    std::vector<std::vector<hac::MergeStep>> merges(num_groups);
    std::vector<double> pooled_heights;
    pooled_heights.reserve(static_cast<std::size_t>(p));
    for (std::size_t g = 0; g < num_groups; ++g) {
        if (constraint_groups[g].size() < 2) { continue; }
        merges[g] = cluster_columns(constraint_groups[g]);
        for (const auto& m : merges[g]) {
            pooled_heights.push_back(m.distance);
        }
    }
    std::sort(pooled_heights.begin(), pooled_heights.end());

    // 3. Global rho grid from the pooled heights (ascending correlation
    //    levels), terminated by the rho = 1 singleton anchor where all
    //    neighborhoods are empty and the paper's conservative Psi = 1/2
    //    penalty applies everywhere.
    std::vector<double> rho_grid_full;
    rho_grid_full.reserve(pooled_heights.size() + 1);
    for (auto it = pooled_heights.rbegin(); it != pooled_heights.rend(); ++it) {
        rho_grid_full.push_back(1.0 - *it);
    }
    rho_grid_full.push_back(1.0);

    da_setup_.rho_grid.resize(static_cast<Eigen::Index>(grid_len));
    if (grid_len == 1 || rho_grid_full.size() == 1) {
        da_setup_.rho_grid.setConstant(rho_grid_full.back());
    } else {
        for (std::size_t i = 0; i < grid_len; ++i) {
            double frac = static_cast<double>(i)
                        * static_cast<double>(rho_grid_full.size() - 1)
                        / static_cast<double>(grid_len - 1);
            std::size_t idx = static_cast<std::size_t>(std::round(frac));
            if (idx >= rho_grid_full.size()) { idx = rho_grid_full.size() - 1; }
            da_setup_.rho_grid(static_cast<Eigen::Index>(i)) = rho_grid_full[idx];
        }
    }

    da_setup_.use_bt_style = true;
    da_setup_.rho_grid_len = grid_len;
    // Reference element round(0.75 * L) counted from 1, so the index is raw - 1.
    // std::round takes a half up. The 1.x versions of the R package round it to
    // the even number and take one element lower for L = 6, 14, 22, 30, ...
    {
        std::size_t raw = static_cast<std::size_t>(
            std::round(0.75 * static_cast<double>(grid_len)));
        da_setup_.opt_point_bt = (raw > 0) ? raw - 1 : 0;
    }
    if (da_setup_.opt_point_bt >= grid_len) {
        da_setup_.opt_point_bt = grid_len - 1;
    }
    da_setup_.corr_coef_used = da_control_.corr_coef;
    da_setup_.kap = 0;

    // 4. Per-rho neighborhoods: cut each group's dendrogram at 1 - rho and
    //    record the resulting tight clusters (local -> global indices).
    da_setup_.gr_j_list.assign(
        p_, std::vector<std::vector<Eigen::Index>>(grid_len));
    for (std::size_t r = 0; r < grid_len; ++r) {
        const double cut_height =
            1.0 - da_setup_.rho_grid(static_cast<Eigen::Index>(r));
        for (std::size_t g = 0; g < num_groups; ++g) {
            const auto& members = constraint_groups[g];
            const auto m = static_cast<Eigen::Index>(members.size());
            if (m < 2) { continue; }
            const auto labels =
                hac::DendrogramUtils::cut_tree_by_height(
                    merges[g], m, cut_height
                );
            const auto clusters =
                hac::DendrogramUtils::group_indices_by_label(labels);
            for (const auto& cluster : clusters) {
                if (cluster.size() < 2) { continue; }
                for (const auto local_j : cluster) {
                    auto& mates = da_setup_.gr_j_list
                        [static_cast<std::size_t>(
                            members[static_cast<std::size_t>(local_j)])][r];
                    for (const auto local_k : cluster) {
                        if (local_k != local_j) {
                            mates.push_back(
                                members[static_cast<std::size_t>(local_k)]);
                        }
                    }
                }
            }
        }
    }

    if (verbose_) {
        print_progress(
            "DA-PRIOR_GROUPS: constrained sub-clustering complete. " +
            std::to_string(num_groups) + " constraint groups, grid length = " +
            std::to_string(grid_len) + ", rho_grid in [" +
            text::number(da_setup_.rho_grid(0)) + ", " +
            text::number(da_setup_.rho_grid(
                static_cast<Eigen::Index>(grid_len - 1))) + "]");
    }
}


// ===================================================================================
// DA Setup 2: BT (dendrogram-based)
// ===================================================================================

void TRexDASelector::setup_da_bt() {
    const auto p = static_cast<Eigen::Index>(p_);
    const std::size_t grid_len = da_control_.hc_grid_length;

    // Run hierarchical clustering using correlation distance
    auto merges = run_clustering();

    // Build rho_grid from dendrogram heights
    // heights are sorted ascending (merge distances in [0, 1] for correlation)
    // rho_grid_full = { 1 - heights[p-2], ..., 1 - heights[0], 1.0 }
    //               = correlation levels from low to high
    std::vector<double> rho_grid_full;
    rho_grid_full.reserve(static_cast<std::size_t>(p));
    for (auto it = merges.rbegin(); it != merges.rend(); ++it) {
        rho_grid_full.push_back(1.0 - it->distance);
    }
    rho_grid_full.push_back(1.0);
    // rho_grid_full now has p elements, sorted ascending

    // Subsample to grid_len evenly spaced indices.
    // Guard against grid_len == 1 (would divide by zero below): use the
    // highest-correlation point as a single-element grid.
    da_setup_.rho_grid.resize(static_cast<Eigen::Index>(grid_len));
    if (grid_len == 1) {
        da_setup_.rho_grid(0) = rho_grid_full.back();
    } else {
        for (std::size_t i = 0; i < grid_len; ++i) {
            double frac = static_cast<double>(i) * static_cast<double>(p_ - 1)
                        / static_cast<double>(grid_len - 1);
            std::size_t idx = static_cast<std::size_t>(std::round(frac));
            if (idx >= rho_grid_full.size()) idx = rho_grid_full.size() - 1;
            da_setup_.rho_grid(static_cast<Eigen::Index>(i)) = rho_grid_full[idx];
        }
    }

    da_setup_.use_bt_style = true;
    da_setup_.rho_grid_len = grid_len;
    // Reference element round(0.75 * L) counted from 1, so the index is raw - 1.
    // std::round takes a half up. The 1.x versions of the R package round it to
    // the even number and take one element lower for L = 6, 14, 22, 30, ...
    {
        std::size_t raw = static_cast<std::size_t>(
            std::round(0.75 * static_cast<double>(grid_len)));
        da_setup_.opt_point_bt = (raw > 0) ? raw - 1 : 0;
    }
    if (da_setup_.opt_point_bt >= grid_len) {
        da_setup_.opt_point_bt = grid_len - 1;
    }
    da_setup_.corr_coef_used = da_control_.corr_coef;
    da_setup_.kap = 0;

    // For each rho level, cut dendrogram and build group-mate lists
    da_setup_.gr_j_list.resize(p_);
    for (Eigen::Index j = 0; j < p; ++j) {
        da_setup_.gr_j_list[j].resize(grid_len);
    }

    for (std::size_t r = 0; r < grid_len; ++r) {
        double cut_height = 1.0 - da_setup_.rho_grid(static_cast<Eigen::Index>(r));
        auto labels = hac::DendrogramUtils::cut_tree_by_height(
            merges, p, cut_height);
        auto groups = hac::DendrogramUtils::group_indices_by_label(labels);

        for (Eigen::Index j = 0; j < p; ++j) {
            Eigen::Index label_j = labels[static_cast<std::size_t>(j)];
            const auto& cluster = groups[static_cast<std::size_t>(label_j)];
            for (auto idx : cluster) {
                if (idx != j) {
                    da_setup_.gr_j_list[j][r].push_back(idx);
                }
            }
        }
    }

    if (verbose_) {
        print_progress("DA-BT: Clustering complete. Grid length = " +
                      std::to_string(grid_len) + ", rho_grid in [" +
                      text::number(da_setup_.rho_grid(0)) + ", " +
                      text::number(da_setup_.rho_grid(
                          static_cast<Eigen::Index>(grid_len - 1))) + "]");
    }
}


// ===================================================================================
// DA Setup 3: NN (nearest-neighbor threshold sweep)
// ===================================================================================

void TRexDASelector::setup_da_nn() {
    const auto p = static_cast<Eigen::Index>(p_);
    const std::size_t grid_len = da_control_.hc_grid_length;

    // Build rho_grid = linspace(0, 1, grid_len)
    da_setup_.rho_grid = Eigen::VectorXd::LinSpaced(
        static_cast<Eigen::Index>(grid_len), 0.0, 1.0);

    da_setup_.use_bt_style = true;
    da_setup_.rho_grid_len = grid_len;
    // Reference element round(0.75 * L) counted from 1, so the index is raw - 1.
    // std::round takes a half up. The 1.x versions of the R package round it to
    // the even number and take one element lower for L = 6, 14, 22, 30, ...
    {
        std::size_t raw = static_cast<std::size_t>(
            std::round(0.75 * static_cast<double>(grid_len)));
        da_setup_.opt_point_bt = (raw > 0) ? raw - 1 : 0;
    }
    if (da_setup_.opt_point_bt >= grid_len) {
        da_setup_.opt_point_bt = grid_len - 1;
    }
    da_setup_.corr_coef_used = da_control_.corr_coef;
    da_setup_.kap = 0;

    // Build gr_j_list per variable: for each j, compute the true Pearson
    // correlation |<x_j, x_k>| / (||x_j|| ||x_k||) against every k != j, and
    // for every rho level r where |cor| >= rho_grid(r) record k as a
    // neighbor of j.
    //
    // This avoids materialising the full p x p correlation matrix
    // (X^T * X), which would dominate memory at large p. Each row j scans
    // ALL k != j (each dot product is computed twice overall) so that the
    // loop writes only gr_j_list[j] — race-free under the OpenMP
    // parallelisation below, which is what matters at screening scale.
    da_setup_.gr_j_list.assign(
        p_, std::vector<std::vector<Eigen::Index>>(grid_len));

    // Precompute per-column inverse norms so the pairwise correlation is a true
    // Pearson correlation independent of the scaling mode. X is already centered
    // by the base normalizer; under ScalingMode::L2 the norms are ~1 (this
    // reduces to the raw dot product), while under ScalingMode::ZSCORE the
    // columns carry a common sqrt(n-1) scale that must be divided out. A
    // near-zero norm (constant column) yields inv_norm = 0 so it has no
    // neighbors at any positive rho threshold.
    const Eigen::VectorXd col_norms = X_->colwise().norm();
    Eigen::VectorXd inv_norms(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        inv_norms(j) = (col_norms(j) > eps_) ? (1.0 / col_norms(j)) : 0.0;
    }

    // Team of the correlation scan: the selector's inner budget, or 1 below
    // the work threshold (p * p dot products of length n)
    [[maybe_unused]] const int nt = trex::utils::openmp::threads_for(
        trex_control_.max_inner_threads,
        static_cast<double>(p) * static_cast<double>(p) * static_cast<double>(X_->rows()));

    #pragma omp parallel for schedule(dynamic) num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < p; ++j) {
        trex::utils::openmp::team_probe::record();
        for (Eigen::Index k = 0; k < p; ++k) {
            if (k == j) { continue; }
            const double abs_cor =
                std::abs(X_->col(j).dot(X_->col(k))) *
                           inv_norms(j) *
                           inv_norms(k);
            for (std::size_t r = 0; r < grid_len; ++r) {
                const double rho_threshold =
                    da_setup_.rho_grid(static_cast<Eigen::Index>(r));
                if (abs_cor >= rho_threshold) {
                    da_setup_.gr_j_list[j][r].push_back(k);
                } else {
                    // rho_grid is ascending: no higher level can match.
                    break;
                }
            }
        }
    }

    if (verbose_) {
        print_progress(
            "DA-NN: Pairwise correlations computed. Grid length = " +
            std::to_string(grid_len)
        );
    }
}


// ===================================================================================
// DA Setup 4: AR(1)
// ===================================================================================

void TRexDASelector::setup_da_ar1() {
    da_setup_.use_bt_style = false;
    da_setup_.rho_grid_len = 0;
    da_setup_.kap = 0;

    // Estimate AR(1) coefficient if not supplied or not usable
    if (estimates_corr()) {
        da_setup_.corr_coef_used = estimate_ar1_corr();
    } else {
        da_setup_.corr_coef_used = da_control_.corr_coef;
    }

    // Window half-width kap = ceil(log(rho_thresh_da) / log(|corr_coef|)), from the
    // function shared with the screening selector.
    da_setup_.kap = dw::ar1_half_width(da_setup_.corr_coef_used, da_control_.rho_thresh_da, p_);

    if (verbose_) {
        print_progress(
            "DA-AR1: corr_coef = " + text::number(da_setup_.corr_coef_used) +
            ", kap = " + std::to_string(da_setup_.kap)
        );
    }
}


// ===================================================================================
// DA Setup 5: Equicorrelation
// ===================================================================================

void TRexDASelector::setup_da_equi() {
    da_setup_.use_bt_style = false;
    da_setup_.rho_grid_len = 0;
    da_setup_.kap = 0;

    // Estimate equicorrelation if not supplied or not usable
    if (estimates_corr()) {
        da_setup_.corr_coef_used = estimate_equi_corr();
    } else {
        da_setup_.corr_coef_used = da_control_.corr_coef;
    }

    if (verbose_) {
        print_progress(
            "DA-EQUI: corr_coef = " + text::number(da_setup_.corr_coef_used) +
            " (threshold = " + text::number(da_control_.rho_thresh_da) + ")"
        );
    }
}


// ===================================================================================
// Correlation: supplied or estimated
// ===================================================================================

bool TRexDASelector::estimates_corr() const {
    const double supplied = da_control_.corr_coef;
    if (supplied == tc::AUTO_ESTIMATE_CORRELATION) { return true; }
    if (dw::is_corr_coef(supplied)) { return false; }

    TREX_WARN("TRexDASelector: corr_coef = " << ::trex::utils::text::number(supplied)
        << " is not a correlation coefficient in [-1, 1], so the coefficient is estimated from the data. "
           "Set corr_coef = -2 to request the estimate.");
    return true;
}


// ===================================================================================
// Correlation Estimation — AR(1)
// ===================================================================================

double TRexDASelector::estimate_ar1_corr() const {
    // Row-wise Yule-Walker:
    // --------------------
    // ρ̂_i = Σ_{t=0}^{p-2} x_{i, t} * x_{i, t + 1} / Σ_{t=0}^{p-1} x_{i, t}^2
    // (X is already centered)
    //
    // A note on the Scaling-mode: this estimator is only *approximately* invariant
    // to the per-column scaling. Each column t carries its own scale factor s_t,
    // so the ratio above cancels it exactly only when the factors are (near) constant
    // across the lag — which holds for the stationary AR(1) design this method
    // targets (all columns share ~equal variance/norm). It is therefore left
    // unnormalized on purpose; do NOT "fix" it by dividing per-column without
    // re-validating the AR1 FDR/TPR numbers.

    const auto n = static_cast<Eigen::Index>(n_);
    const auto p = static_cast<Eigen::Index>(p_);

    double sum_rho = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        double numer = 0.0;
        double denom = 0.0;
        for (Eigen::Index t = 0; t < p; ++t) {
            double x_t = (*X_)(i, t);
            denom += x_t * x_t;
            if (t < p - 1) {
                numer += x_t * (*X_)(i, t + 1);
            }
        }
        if (denom > eps_) {
            sum_rho += numer / denom;
        }
    }

    return std::abs(sum_rho / static_cast<double>(n));
}


// ===================================================================================
// Correlation Estimation — Equicorrelation
// ===================================================================================

double TRexDASelector::estimate_equi_corr() const {
    // Mean of the off-diagonal entries of the Pearson correlation matrix.
    //
    // Let u_j = x_j / ||x_j|| be the unit-norm version of each (already
    // centered) column. Then corr_jk = u_j · u_k, the full sum of the
    // correlation matrix equals || Σ_j u_j ||², and its diagonal is exactly p
    // (u_j · u_j = 1). This holds regardless of the scaling mode: under
    // ScalingMode::L2 the columns are already unit-norm, while under
    // ScalingMode::ZSCORE the common sqrt(n-1) scale is divided out here.

    const auto p = static_cast<Eigen::Index>(p_);

    // Accumulate the row sums of the unit-norm columns: Σ_j x_j / ||x_j||.
    // Near-zero-norm (constant) columns have no defined correlation; they are
    // excluded from the accumulation AND from the pair count below, so they
    // do not bias the mean towards zero.
    Eigen::VectorXd row_sums = Eigen::VectorXd::Zero(X_->rows());
    Eigen::Index num_valid = 0;
    for (Eigen::Index j = 0; j < p; ++j) {
        const double norm_j = X_->col(j).norm();
        if (norm_j > eps_) {
            row_sums += X_->col(j) / norm_j;
            ++num_valid;
        }
    }
    if (num_valid < 2) { return 0.0; }  // no correlated pair exists

    const double sum_all = row_sums.squaredNorm();
    const double q = static_cast<double>(num_valid);

    // Mean off-diagonal = (Σ_all - diag_sum) / (q * (q - 1)), diag_sum = q
    // (each valid unit-norm column contributes u_j · u_j = 1).
    return (sum_all - q) / (q * (q - 1.0));
}


// ===================================================================================
// Clustering Dispatch
// ===================================================================================

std::vector<hac::MergeStep> TRexDASelector::run_clustering() const {
    using MapType = Eigen::Map<Eigen::MatrixXd>;
    using CorrDist = hac::DistancePolicy<MapType, hac::DistanceMetric::CORRELATION>;

    switch (da_control_.hc_linkage) {
        case hac::LinkageMethod::SINGLE:
            return hac::AgglomerativeClustering::cluster<
                MapType, CorrDist, hac::LinkageMethod::SINGLE>(*X_,
                    false, verbose_);

        case hac::LinkageMethod::COMPLETE:
            return hac::AgglomerativeClustering::cluster<
                MapType, CorrDist, hac::LinkageMethod::COMPLETE>(*X_,
                    false, verbose_);

        case hac::LinkageMethod::AVERAGE:
            return hac::AgglomerativeClustering::cluster<
                MapType, CorrDist, hac::LinkageMethod::AVERAGE>(*X_,
                    false, verbose_);

        case hac::LinkageMethod::WPGMA:
            return hac::AgglomerativeClustering::cluster<
                MapType, CorrDist, hac::LinkageMethod::WPGMA>(*X_,
                    false, verbose_);

        default:
            throw std::logic_error("TRexDASelector: hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA.");
    }
}


std::vector<hac::MergeStep> TRexDASelector::cluster_columns(
    const std::vector<Eigen::Index>& cols) const
{
    // Materialise the column subset; the correlation distance is invariant to
    // the base normaliser's per-column scaling, so a plain copy suffices.
    Eigen::MatrixXd sub(X_->rows(), static_cast<Eigen::Index>(cols.size()));
    for (std::size_t c = 0; c < cols.size(); ++c) {
        sub.col(static_cast<Eigen::Index>(c)) = X_->col(cols[c]);
    }

    using CorrDist =
        hac::DistancePolicy<Eigen::MatrixXd, hac::DistanceMetric::CORRELATION>;

    switch (da_control_.hc_linkage) {
        case hac::LinkageMethod::SINGLE:
            return hac::AgglomerativeClustering::cluster<
                Eigen::MatrixXd, CorrDist, hac::LinkageMethod::SINGLE>(
                    sub, false, false);

        case hac::LinkageMethod::COMPLETE:
            return hac::AgglomerativeClustering::cluster<
                Eigen::MatrixXd, CorrDist, hac::LinkageMethod::COMPLETE>(
                    sub, false, false);

        case hac::LinkageMethod::AVERAGE:
            return hac::AgglomerativeClustering::cluster<
                Eigen::MatrixXd, CorrDist, hac::LinkageMethod::AVERAGE>(
                    sub, false, false);

        case hac::LinkageMethod::WPGMA:
            return hac::AgglomerativeClustering::cluster<
                Eigen::MatrixXd, CorrDist, hac::LinkageMethod::WPGMA>(
                    sub, false, false);

        default:
            throw std::logic_error("TRexDASelector: hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA.");
    }
}


// ===================================================================================
// DA Correction
// ===================================================================================

DACorrectionResult TRexDASelector::da_correct(
    const Eigen::MatrixXd& phi_T_mat,
    const Eigen::VectorXd& Phi,
    std::size_t T_stop,
    std::optional<std::size_t> only_level) const
{
    DACorrectionResult result;
    result.phi_T_mat = phi_T_mat;  // copy, deflated below for AR1 and EQUI
    result.Phi = Phi;              // copy

    const auto p = static_cast<Eigen::Index>(p_);
    const auto T = static_cast<Eigen::Index>(T_stop);


    // ── AR1 and EQUI ────────────────────────────────────────────────────────
    const bool is_ar1  = da_control_.da_method == DAMethod::AR1;
    const bool is_equi = da_control_.da_method == DAMethod::EQUI &&
                         std::abs(da_setup_.corr_coef_used) > da_control_.rho_thresh_da;

    if (!da_setup_.use_bt_style && (is_ar1 || is_equi)) {
        // Comparison set of j: the window [j - kap, j + kap] for AR1 and all
        // variables for EQUI, without j itself.
        const auto kap = static_cast<Eigen::Index>(da_setup_.kap);

        // delta = 1 / Psi of the last step (Phi) deflates every step, which
        // keeps the increments of the history non-negative. A penalty per
        // step takes the FDP estimator out of its range (see the class docs).
        for (Eigen::Index j = 0; j < p; ++j) {
            const Eigen::Index lo = is_ar1 ? std::max<Eigen::Index>(0, j - kap) : 0;
            const Eigen::Index hi = is_ar1 ? std::min(p - 1, j + kap) : p - 1;
            double min_diff = 2.0;
            for (Eigen::Index k = lo; k <= hi; ++k) {
                if (k != j) {
                    min_diff = std::min(min_diff, std::abs(Phi(j) - Phi(k)));
                }
            }
            // An empty comparison set gives delta = 0 and leaves the row as it is.
            const double delta = 2.0 - min_diff;
            if (delta > eps_) {
                result.phi_T_mat.row(j) /= delta;
                result.Phi(j) /= delta;
            }
        }
    }


    // ── BT-style (BT, NN, PRIOR_GROUPS) ─────────────────────────────────────
    if (da_setup_.use_bt_style) {
        const std::size_t rho_grid_len = da_setup_.rho_grid_len;

        // Levels to deflate: all of them, or the one a caller asks for
        const auto wanted = [&only_level](std::size_t r) { return !only_level || *only_level == r; };

        // DA_delta_mat_BT: p x rho_grid_len.
        // delta = 1/Psi from Definition 1 of the T-Rex+DA paper (Machkour et
        // al., Signal Processing 234 (2025) 109990): Psi = 1/(2 - min |Phi_j -
        // Phi_j'|) over the group mates, and Psi = 1/2 for an EMPTY group.
        // Hence delta stays at 2.0 for group-less variables — dividing by 2 IS
        // the paper's maximal penalty (it anchors the FDR proof at
        // rho_thresh = 1, where all groups are empty), not a "skip".
        Eigen::MatrixXd delta_bt = Eigen::MatrixXd::Constant(
            p, static_cast<Eigen::Index>(rho_grid_len), 2.0);

        for (Eigen::Index j = 0; j < p; ++j) {
            for (std::size_t r = 0; r < rho_grid_len; ++r) {
                if (!wanted(r)) { continue; }
                const auto& group_mates = da_setup_.gr_j_list[j][r];
                if (!group_mates.empty()) {
                    double min_diff = 2.0;
                    for (auto k : group_mates) {
                        double diff = std::abs(Phi(j) - Phi(k));
                        if (diff < min_diff) { min_diff = diff; }
                    }
                    delta_bt(j, static_cast<Eigen::Index>(r)) = 2.0 - min_diff;
                }
                // else: delta stays at 2.0 == the empty-group penalty
                //       Psi = 1/2 of Definition 1 (see block comment above).
            }
        }

        // phi_T_array_bt: for each rho level, phi_T_mat / delta_col (broadcast across T).
        // delta comes from the last step (Phi) and deflates every step, as for
        // AR1 and EQUI above. This keeps the increments of the history
        // non-negative (see the class docs for the per-step alternative).
        result.phi_T_array_bt.resize(rho_grid_len);
        for (std::size_t r = 0; r < rho_grid_len; ++r) {
            if (!wanted(r)) { continue; }
            result.phi_T_array_bt[r].resize(p, T);
            for (Eigen::Index j = 0; j < p; ++j) {
                double d = delta_bt(j, static_cast<Eigen::Index>(r));
                if (d > eps_) {
                    result.phi_T_array_bt[r].row(j) = phi_T_mat.row(j) / d;
                } else {
                    result.phi_T_array_bt[r].row(j) = phi_T_mat.row(j);
                }
            }
        }

        // Phi_bt: p x rho_grid_len (a level that is not wanted holds NaN)
        result.Phi_bt.resize(p, static_cast<Eigen::Index>(rho_grid_len));
        if (only_level) { result.Phi_bt.setConstant(trex::utils::fp_classify::quiet_nan()); }
        for (std::size_t r = 0; r < rho_grid_len; ++r) {
            if (!wanted(r)) { continue; }
            for (Eigen::Index j = 0; j < p; ++j) {
                double d = delta_bt(j, static_cast<Eigen::Index>(r));
                if (d > eps_) {
                    result.Phi_bt(j, static_cast<Eigen::Index>(r)) = Phi(j) / d;
                } else {
                    result.Phi_bt(j, static_cast<Eigen::Index>(r)) = Phi(j);
                }
            }
        }
    }

    return result;
}


// ===================================================================================
// FDP Computation for BT-style
// ===================================================================================

std::pair<Eigen::MatrixXd, Eigen::MatrixXd> TRexDASelector::compute_FDP_bt(
    const DACorrectionResult& da_corr,
    std::size_t num_dummies) const
{
    const std::size_t rho_grid_len = da_setup_.rho_grid_len;
    const auto p = static_cast<Eigen::Index>(p_);
    const auto v_len = static_cast<Eigen::Index>(voting_grid_.size());

    // Phi_prime_bt: p x rho_grid_len
    Eigen::MatrixXd Phi_prime_bt(p, static_cast<Eigen::Index>(rho_grid_len));

    // FDP_hat_bt: v_len x rho_grid_len
    Eigen::MatrixXd FDP_hat_bt(v_len, static_cast<Eigen::Index>(rho_grid_len));

    for (std::size_t r = 0; r < rho_grid_len; ++r) {
        Eigen::VectorXd phi_prime_r = compute_Phi_prime(
            da_corr.phi_T_array_bt[r],
            da_corr.Phi_bt.col(static_cast<Eigen::Index>(r)),
            num_dummies);

        Eigen::VectorXd fdp_hat_r = compute_FDP_hat(
            voting_grid_,
            da_corr.Phi_bt.col(static_cast<Eigen::Index>(r)),
            phi_prime_r);

        Phi_prime_bt.col(static_cast<Eigen::Index>(r)) = phi_prime_r;
        FDP_hat_bt.col(static_cast<Eigen::Index>(r)) = fdp_hat_r;
    }

    return {Phi_prime_bt, FDP_hat_bt};
}


// ===================================================================================
// Variable Selection for BT-style
// ===================================================================================

TRexDAResult TRexDASelector::select_variables_bt(
    const std::vector<Eigen::MatrixXd>& FDP_hat_array_bt,
    const std::vector<Eigen::MatrixXd>& Phi_array_bt,
    const Eigen::VectorXd& voting_grid,
    const Eigen::VectorXd& rho_grid,
    std::size_t T_stop) const
{
    // FDP_hat_array_bt[rho] = (T_stop × V_len)
    // Phi_array_bt[rho]     = (T_stop × p)
    const auto p = static_cast<Eigen::Index>(p_);
    const std::size_t rho_grid_len = static_cast<std::size_t>(rho_grid.size());
    const auto v_len = static_cast<Eigen::Index>(voting_grid.size());

    // Number of T rows to use (remove last if T_stop > 1, matching R convention)
    std::size_t n_T = (T_stop > 1) ? (T_stop - 1) : T_stop;
    // don't exceed actual rows
    if (!FDP_hat_array_bt.empty()) {
        n_T = std::min(n_T, static_cast<std::size_t>(FDP_hat_array_bt[0].rows()));
    }

    // Build R_array (counts of variables with Phi > V).
    std::vector<Eigen::MatrixXd> R_array(rho_grid_len);
    for (std::size_t r = 0; r < rho_grid_len; ++r) {
        R_array[r] = Eigen::MatrixXd::Zero(
            static_cast<Eigen::Index>(n_T), v_len);
        for (Eigen::Index TT = 0; TT < static_cast<Eigen::Index>(n_T); ++TT) {
            for (Eigen::Index VV = 0; VV < v_len; ++VV) {
                R_array[r](TT, VV) = static_cast<double>(
                    (Phi_array_bt[r].row(TT).array() > voting_grid(VV)).count());
            }
        }
    }

    // Argmax selection (cf. R's select_var_fun_DA_BT):
    //   1. val_max = max of R over FDP-FEASIBLE cells (FDP_hat <= tFDR).
    //   2. Candidate set among cells whose R count equals val_max — either
    //      FDP-feasible only (default, the rule of Algorithm 1) or ALL cells
    //      including infeasible ones (RFaithful, deprecated, the 1.x versions
    //      scan the whole R_array). See bt_selection_mode.
    //   3. Tie-break among candidates: max VV, then max RR (rho), then max TT.

    // Step 1: val_max over feasible cells only.
    double val_max = -1.0;
    bool any_feasible = false;
    for (std::size_t r = 0; r < rho_grid_len; ++r) {
        for (Eigen::Index TT = 0; TT < static_cast<Eigen::Index>(n_T); ++TT) {
            for (Eigen::Index VV = 0; VV < v_len; ++VV) {
                if (FDP_hat_array_bt[r](TT, VV) <= tFDR_) {
                    any_feasible = true;
                    if (R_array[r](TT, VV) > val_max) {
                        val_max = R_array[r](TT, VV);
                    }
                }
            }
        }
    }

    TRexDAResult result;
    result.R_array_bt = R_array;

    if (!any_feasible) {
        // No FDP-feasible cell exists -> no selection.
        result.selected_var = Eigen::VectorXi::Zero(p);
        result.v_thresh = 1.0;
        result.rho_thresh = tc::AUTO_ESTIMATE_CORRELATION;
        return result;
    }

    // Steps 2-3: scan the R_array for cells equal to val_max and pick the winner
    // by tie-break priority max VV -> max RR (rho) -> max TT. Candidate eligibility
    // depends on da_control_.bt_selection_mode: FeasibleOnly (default) restricts to
    // FDP-feasible cells (the rule of Algorithm 1). RFaithful (deprecated) also admits
    // infeasible cells, as the 1.x versions of the R package do.
    const bool feasible_only =
        (da_control_.bt_selection_mode == BTSelectionMode::FeasibleOnly);

    bool found = false;
    Eigen::Index best_TT = 0, best_VV = -1;
    std::size_t best_RR = 0;
    for (std::size_t r = 0; r < rho_grid_len; ++r) {
        for (Eigen::Index TT = 0; TT < static_cast<Eigen::Index>(n_T); ++TT) {
            for (Eigen::Index VV = 0; VV < v_len; ++VV) {
                if (R_array[r](TT, VV) != val_max) {
                    continue;
                }
                if (feasible_only &&
                    FDP_hat_array_bt[r](TT, VV) > tFDR_) {
                    continue;
                }
                if (!found ||
                    VV > best_VV ||
                    (VV == best_VV && r > best_RR) ||
                    (VV == best_VV && r == best_RR && TT > best_TT)) {
                    best_VV = VV;
                    best_RR = r;
                    best_TT = TT;
                    found = true;
                }
            }
        }
    }

    // Select variables & compile results
    double best_threshold = voting_grid(best_VV);
    result.selected_var = Eigen::VectorXi::Zero(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (Phi_array_bt[best_RR](best_TT, j) > best_threshold) {
            result.selected_var(j) = 1;
        }
    }
    result.selected_indices = tc::selected_indices_of(result.selected_var);

    result.v_thresh = best_threshold;
    result.T_star = static_cast<std::size_t>(best_TT) + 1;   // the stopping time of the winning cell
    result.rho_thresh = rho_grid(static_cast<Eigen::Index>(best_RR));
    // populate base R_mat with selected rho level
    result.R_mat = R_array[best_RR];

    return result;
}


// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_da */
// ===================================================================================
