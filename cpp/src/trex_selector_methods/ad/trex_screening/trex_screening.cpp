// ===================================================================================
// trex_screening.cpp
// ===================================================================================
/**
 * @file trex_screening.cpp
 *
 * @brief T-Rex+Screening Selector implementation.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

// Boost Math (probit via erf_inv)
#include <boost/math/special_functions/erf.hpp>

// Header
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>

// AR(1) window shared with the dependency-aware selector
#include <trex_selector_methods/ad/trex_utils/trex_da_window.hpp>

// Warning stream
#include <utils/logging/logger.hpp>

// Real numbers of the texts, independent of the locale
#include <utils/number_text.hpp>

// ===================================================================================

namespace trex::trex_selector_methods::ad::trex_screening {

// Namespace aliases
namespace text     = trex::utils::text;
namespace tc       = trex::trex_selector_methods::ad::trex_core;
namespace dn       = trex::trex_selector_methods::ad::utils::data_normalizer;
namespace er       = trex::trex_selector_methods::ad::utils::experiment_runner;
namespace dw       = trex::trex_selector_methods::ad::utils::da_window;
namespace dummygen = trex::utils::datageneration::dummygen;

// ===================================================================================
// Constructor
// ===================================================================================

// Static helper: prepare the base control parameters before they are
// frozen into the base class. Screening runs a SINGLE pass at exactly
// L = p dummies (select() forces num_dummies_ = p_, T_stop_ = 1), so the
// L-loop growth ceiling is meaningless here — but the base constructor
// sizes the memory-mapped D files at max_dummy_multiplier * p. Pin the
// multiplier to 1 so biobank-scale memmap runs are not sized (and their
// address space not reserved) at 10x the width screening can ever use.
static tc::TRexControl prepare_screening_base_control(tc::TRexControl ctrl)
{
    ctrl.max_dummy_multiplier = 1;
    // T-Rex+Screening estimates the FDR and does not use a target
    ctrl.tFDR = 0.0;
    return ctrl;
}


TRexScreeningSelector::TRexScreeningSelector(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::VectorXd>& y,
    TRexScreeningControl screening_control,
    int seed,
    std::optional<bool> verbose
) : TRexScreeningSelector(X, y, [&] {
        screening_control.seed = seed;
        if (verbose) screening_control.verbose = *verbose;
        return std::move(screening_control);
    }())
{
}


TRexScreeningSelector::TRexScreeningSelector(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::VectorXd>& y,
    TRexScreeningControl screening_control
) : tc::TRexSelector(X, y, prepare_screening_base_control(screening_control),
                     [&screening_control](const tc::TRexControl&, std::size_t, std::size_t p) {
                         validate_screening_control(screening_control, p, "TRexScreeningSelector");
                     },
                     "TRexScreeningSelector"),
    screening_control_(std::move(screening_control))
{
}


// ===================================================================================
// Validation
// ===================================================================================

void validate_screening_control(const TRexScreeningControl& screening_control, std::size_t p,
                                const char* selector) {

    const std::string who = std::string(selector) + ": ";

    tc::refuse_foreign_solver(screening_control.solver_type, selector);

    // Screening is a SINGLE experiment pass at L = p, T = 1 (select() forces
    // num_dummies_ = p_, T_stop_ = 1). Supported:
    //   STANDARD           - K independent matrices, stored.
    //   SEEDED             - the same draws keyed on (k, L step 1),
    //                        regenerated from the seed one D_k at a time
    //                        in the serial runner loop; nothing stored
    //                        (storage-free twin of STANDARD, bit-identical
    //                        results).
    //   PERMUTATION        - one stored base D_1, D_k = Perm(D_1).
    //   PERMUTATION_SEEDED - same experiments, base re-derived from the
    //                        seed; stateless (no persistent base matrix).
    // HCONCAT and SKIPL describe L-loop GROWTH (append per L-iteration /
    // jump to max_dummy_multiplier * p) and have no meaning at a single
    // L step; they are rejected so a user setting is never silently ignored.
    switch (screening_control.lloop_strategy) {
        case tc::LLoopStrategy::STANDARD:
        case tc::LLoopStrategy::SEEDED:
        case tc::LLoopStrategy::PERMUTATION:
        case tc::LLoopStrategy::PERMUTATION_SEEDED:
            break;  // Supported
        default:
            throw std::invalid_argument(
                who + "lloop_strategy must be STANDARD, SEEDED, PERMUTATION or PERMUTATION_SEEDED. Screening runs a "
                "single pass at L = p and T = 1, and HCONCAT and SKIPL describe the growth of the L-loop. Got: " +
                tc::lloop_strategy_name(screening_control.lloop_strategy));
    }

    // Written so that a NaN fails the check as well.
    const double rho_thresh = screening_control.rho_thresh_da;
    if (!(rho_thresh >= 0.0 && rho_thresh <= 1.0)) {
        throw std::invalid_argument(
            who + "rho_thresh_da must be in [0, 1]. Got: " + ::trex::utils::text::number(rho_thresh));
    }

    // TREX_DA_AR1 and TREX_DA_NN: a threshold of 1 leaves no lag for the window.
    const bool uses_window =
        screening_control.screening_method == ScreeningMethod::TREX_DA_AR1 ||
        screening_control.screening_method == ScreeningMethod::TREX_DA_NN;
    if (uses_window && rho_thresh >= 1.0) {
        throw std::invalid_argument(
            who + "rho_thresh_da must be in [0, 1) for screening_method = TREX_DA_AR1 and TREX_DA_NN. Got: " +
            ::trex::utils::text::number(rho_thresh));
    }

    // TREX_DA_BLOCK_EQUI: the block sizes divide p by n_blocks.
    const std::size_t n_blocks = screening_control.n_blocks;
    if (screening_control.screening_method == ScreeningMethod::TREX_DA_BLOCK_EQUI &&
        (n_blocks < 1 || n_blocks > p)) {
        throw std::invalid_argument(
            who + "n_blocks must be in [1, p] for screening_method = TREX_DA_BLOCK_EQUI. Got: n_blocks = " +
            std::to_string(n_blocks) + ", p = " + std::to_string(p));
    }

    // The standard error of the bootstrap needs two resamples.
    if (screening_control.R_boot < 2) {
        throw std::invalid_argument(
            who + "R_boot must be >= 2. Got: " + std::to_string(screening_control.R_boot));
    }

    // The grid over the confidence level advances by this step. Written so
    // that a NaN fails the check as well.
    const double step = screening_control.ci_grid_step;
    if (!(step > 0.0 && step <= 1.0)) {
        throw std::invalid_argument(who + "ci_grid_step must be in (0, 1]. Got: " + ::trex::utils::text::number(step));
    }
}


// ===================================================================================
// Main method: select()
// ===================================================================================

tc::TRexResult TRexScreeningSelector::select() {

    begin_run();
    const GiveXBackOnError give_x_back(*this);

    // 1. Enforce T-Rex+Screening fixed parameters: T = 1, L = p
    T_stop_             = 1;
    num_dummies_        = p_;
    dummy_multiplier_L_ = 1;

    if (verbose_) {
        const std::string mode =
            screening_control_.use_bootstrap_ci ? "Confidence-Based" : "Ordinary";
        std::string variant = "TRex";
        if (screening_control_.screening_method == ScreeningMethod::TREX_DA_AR1) {
            variant = "DA-AR1";
        } else if (screening_control_.screening_method == ScreeningMethod::TREX_DA_EQUI) {
            variant = "DA-EQUI";
        } else if (screening_control_.screening_method == ScreeningMethod::TREX_DA_BLOCK_EQUI) {
            variant = "DA-BLOCK-EQUI";
        } else if (screening_control_.screening_method == ScreeningMethod::TREX_DA_NN) {
            variant = "DA-NN";
        }
        print_progress("Starting T-Rex+Screening [" + mode + ", " + variant
                      + "] (T=1, L=p=" + std::to_string(p_) + ")...");
    }

    // 2. Run K experiments at T=1, L=p; collect phi, beta sums, dummy betas
    er::ExperimentResults exp_results = run_screening_experiments();

    // 3. Compute statistics
    //    beta_means: average over K experiments
    const Eigen::VectorXd beta_means =
        accumulated_beta_mat_.col(0) / static_cast<double>(trex_control_.K);

    //    Phi: relative occurrences at T=1 (p × 1)
    Eigen::VectorXd Phi = exp_results.phi_T_mat.col(0);

    // 4. Dependency-Aware adjustment (modifies Phi in-place)
    if (screening_control_.screening_method != ScreeningMethod::TREX) {
        apply_dependency_aware_adjustment(Phi);
    }

    // 5. Selection
    if (screening_control_.use_bootstrap_ci) {
        perform_bootstrap_selection(Phi, beta_means, screening_result_);
    } else {
        perform_ordinary_selection(Phi, screening_result_);
    }

    // 6. Estimated FDR = min(1, R) / max(1, R)
    compute_estimated_FDR(screening_result_);

    // 6b. Always store collected dummy betas in result (needed by biobank bootstrap reuse)
    if (!collected_dummy_betas_.empty()) {
        screening_result_.dummy_betas = Eigen::Map<Eigen::VectorXd>(
            collected_dummy_betas_.data(),
            static_cast<Eigen::Index>(collected_dummy_betas_.size()));
    }

    // 7. Populate TRexResult fields
    screening_result_.T_stop         = 1;
    screening_result_.T_star         = 1;   // the screening runs at one stopping time
    screening_result_.num_dummies    = p_;
    screening_result_.dummy_multiplier_L = 1;
    screening_result_.v_thresh       = 0.5;
    screening_result_.avg_beta       = beta_means;

    // Phi_mat: T_stop × p = 1 × p
    screening_result_.Phi_mat = Phi.transpose();

    // Phi_prime: approximation for T=1 (equals Phi; Phi_prime is unused in selection)
    screening_result_.Phi_prime = Phi;

    // R_mat: 1 × 1 with the number of selected variables
    screening_result_.R_mat =
        Eigen::MatrixXd::Ones(1, 1)
        * static_cast<double>(screening_result_.selected_var.sum());

    // FDP_hat_mat: not calibrated for T-Rex+Screening (no T-loop / FDR sweep)
    screening_result_.FDP_hat_mat = Eigen::MatrixXd::Zero(1, 1);

    // voting_grid: standard K-grid (for downstream compatibility)
    screening_result_.voting_grid = create_voting_grid();

    // 8. Sync base class result members accessible via getters
    Phi_mat_     = screening_result_.Phi_mat;
    FDP_hat_mat_ = screening_result_.FDP_hat_mat;
    Phi_prime_   = screening_result_.Phi_prime;
    voting_grid_ = screening_result_.voting_grid;

    // 9. Store via base class (updates selected_var_, selected_indices_,
    //    v_thresh_, R_mat_)
    store_results(screening_result_);

    if (verbose_) {
        print_progress("T-Rex+Screening: selected "
                      + std::to_string(get_num_selected()) + " variables.");
    }

    // 10. Cleanup helpers
    warm_start_mgr_.cleanup();
    if (memmap_mgr_) { memmap_mgr_->cleanup(); }

    // 11. Restore X to original scale (and release the shared-buffer claim)
    denormalize_and_release_X();

    return static_cast<tc::TRexResult>(screening_result_);
}


// ===================================================================================
// Public getter
// ===================================================================================

const TRexScreeningResult& TRexScreeningSelector::get_result() const {
    return screening_result_;
}


TRexScreeningResult TRexScreeningSelector::apply_bootstrap_to_ordinary_result(
    const TRexScreeningResult& ordinary_result
) {
    // Restore collected_dummy_betas_ from the ordinary result
    const Eigen::VectorXd& db = ordinary_result.dummy_betas;
    collected_dummy_betas_.assign(db.data(), db.data() + db.size());

    // Extract Phi (1 × p row → p × 1 column) and beta_means from ordinary result
    const Eigen::VectorXd Phi        = ordinary_result.Phi_mat.row(0).transpose();
    const Eigen::VectorXd& beta_means = ordinary_result.avg_beta;

    // Perform bootstrap selection using the shared experiment data
    TRexScreeningResult bootstrap_result;
    perform_bootstrap_selection(Phi, beta_means, bootstrap_result);
    compute_estimated_FDR(bootstrap_result);

    // Copy structural fields from the ordinary result
    bootstrap_result.T_stop         = ordinary_result.T_stop;
    bootstrap_result.T_star         = ordinary_result.T_star;
    bootstrap_result.num_dummies    = ordinary_result.num_dummies;
    bootstrap_result.dummy_multiplier_L = ordinary_result.dummy_multiplier_L;
    bootstrap_result.v_thresh       = ordinary_result.v_thresh;
    bootstrap_result.avg_beta       = ordinary_result.avg_beta;
    bootstrap_result.Phi_mat        = ordinary_result.Phi_mat;
    bootstrap_result.Phi_prime      = ordinary_result.Phi_prime;
    bootstrap_result.R_mat          = Eigen::MatrixXd::Ones(1, 1)
        * static_cast<double>(bootstrap_result.selected_var.sum());
    bootstrap_result.FDP_hat_mat    = Eigen::MatrixXd::Zero(1, 1);
    bootstrap_result.voting_grid    = ordinary_result.voting_grid;
    bootstrap_result.corr_coef_used = ordinary_result.corr_coef_used;

    return bootstrap_result;
}


// ===================================================================================
// Core: run_screening_experiments
// ===================================================================================

er::ExperimentResults TRexScreeningSelector::run_screening_experiments() {

    // Reset storage
    accumulated_beta_mat_.resize(static_cast<Eigen::Index>(p_), 1);
    accumulated_beta_mat_.setZero();
    collected_dummy_betas_.clear();

    // Map lloop_strategy to ExperimentStrategy and pre-generate dummies.
    // Memory-mapped path generates directly into mmap files via ExperimentRunner;
    // in-memory path needs dummies pre-generated into DummyGenerator storage.
    er::ExperimentStrategy strategy;
    const bool use_memory_mapping = trex_control_.use_memory_mapping;

    switch (trex_control_.lloop_strategy) {
        case tc::LLoopStrategy::STANDARD: {
            strategy = er::ExperimentStrategy::STANDARD;
            if (!use_memory_mapping) {
                // Retained solvers would view the stored buffers; screening
                // runs without warm start, but keep the documented pairing
                // (see DummyGenerator::generate_and_store's @warning).
                warm_start_mgr_.invalidate();
                // The single pass is the first L step: tag 1, as the core
                // selector keys its first STANDARD iteration
                dummy_gen_.generate_and_store(trex_control_.K, p_, /*l_tag=*/1);
            }
            break;
        }
        case tc::LLoopStrategy::SEEDED: {
            // Storage-free twin of STANDARD: the identical draws keyed on
            // (k, L step 1), regenerated one D_k at a time in the runner's
            // serial loop and never stored — bit-identical screening results.
            strategy = er::ExperimentStrategy::SEEDED;
            break;
        }
        case tc::LLoopStrategy::PERMUTATION: {
            strategy = er::ExperimentStrategy::PERMUTATION;
            // Generate and store the base dummy matrix for row-permutation.
            // Uses the base class's resolved 64-bit `permutation_base_seed_`
            // (NOT a locally re-derived 32-bit draw), so this stored path and
            // the stateless PERMUTATION_SEEDED below produce bit-identical
            // experiments — including for seed_ < 0, where a local
            // random_device draw would diverge and lose half the entropy.
            // Retained solvers would view the base buffer; screening runs
            // without warm start, but keep the documented pairing intact.
            warm_start_mgr_.invalidate();
            Eigen::MatrixXd base = dummy_gen_.generate(p_, permutation_base_seed_);
            dummy_gen_.store_base_dummies(std::move(base), permutation_base_seed_);
            break;
        }
        case tc::LLoopStrategy::PERMUTATION_SEEDED: {
            // Stateless twin of PERMUTATION: the runner re-derives the base
            // D_1 from cfg.permutation_base_id (set by build_runner_config from
            // the same `permutation_base_seed_`) and forms D_k = Perm(D_1).
            // Nothing is stored, so the DummyGenerator carries no persistent
            // n x p base through the DA / bootstrap tail — the preferred
            // choice at biobank scale.
            strategy = er::ExperimentStrategy::PERMUTATION_SEEDED;
            break;
        }
        default:
            // validate_screening_control() at construction prevents reaching here
            throw std::logic_error("TRexScreeningSelector: unsupported L-loop strategy.");
    }

    // Build ExperimentRunnerConfig: T=1, L=p, no warm-start, beta collection on
    auto cfg = build_runner_config(
        p_,       // num_dummies = p  (L = p)
        1,        // T_stop = 1
        false,    // no warm start
        strategy,
        1         // seed_factor: the first L step, the tag of the stored STANDARD draws
    );
    cfg.collect_screening_betas = true;

    // Run K experiments via ExperimentRunner
    er::ExperimentResults results = experiment_runner_->run(cfg);

    // Extract beta statistics from the extended result fields
    accumulated_beta_mat_.col(0) = results.beta_sums;
    collected_dummy_betas_       = std::move(results.dummy_betas);

    return results;
}


// ===================================================================================
// Selection Logic
// ===================================================================================

void TRexScreeningSelector::perform_ordinary_selection(
    const Eigen::VectorXd&    Phi,
    TRexScreeningResult& result_out
) const {
    result_out.bootstrap_used   = false;
    result_out.confidence_level = 0.0;
    result_out.selected_var     = (Phi.array() > 0.5).cast<int>();
    result_out.selected_indices = tc::selected_indices_of(result_out.selected_var);
}


void TRexScreeningSelector::compute_estimated_FDR(
    TRexScreeningResult& result_out
) const {
    // min(1, R) / max(1, R): one false discovery is expected, and R variables hold at most R of them,
    // so an empty selection, which makes no false discovery, reports 0
    const double R = static_cast<double>(result_out.selected_var.sum());
    result_out.estimated_FDR = std::min(1.0, R) / std::max(1.0, R);
}


// ===================================================================================
// Bootstrap Helpers
// ===================================================================================

double TRexScreeningSelector::probit(double p) const {
    if (p <= 0.0 || p >= 1.0) { return 0.0; }
    return std::sqrt(2.0) * boost::math::erf_inv(2.0 * p - 1.0);
}


void TRexScreeningSelector::perform_bootstrap_selection(
    const Eigen::VectorXd&    Phi,
    const Eigen::VectorXd&    beta_means,
    TRexScreeningResult& result
) {
    result.bootstrap_used = true;

    // Ordinary selection count as upper-bound constraint
    const long R_ordinary =
        static_cast<long>((Phi.array() > 0.5).count());

    const std::size_t n_dummies = collected_dummy_betas_.size();
    if (n_dummies == 0) {
        if (verbose_) {
            print_progress("No dummies selected during experiments. "
                          "Falling back to ordinary selection.");
        }
        result.bootstrap_used = false;
        result.selected_var   = (Phi.array() > 0.5).cast<int>();
        result.selected_indices = tc::selected_indices_of(result.selected_var);
        return;
    }

    // Original statistic t0 = mean of active dummy betas (for bias correction)
    const double t0 = std::accumulate(
        collected_dummy_betas_.begin(), collected_dummy_betas_.end(), 0.0)
        / static_cast<double>(n_dummies);

    // Bootstrap resampling of non-zero dummy betas
    std::vector<double> boot_means;
    boot_means.reserve(screening_control_.R_boot);

    std::mt19937_64 gen(
        seed_ >= 0 ? static_cast<uint64_t>(seed_)
                   : static_cast<uint64_t>(std::random_device{}()));
    std::uniform_int_distribution<std::size_t> dist(0, n_dummies - 1);

    for (std::size_t r = 0; r < screening_control_.R_boot; ++r) {
        double sum = 0.0;
        for (std::size_t i = 0; i < n_dummies; ++i) {
            sum += collected_dummy_betas_[dist(gen)];
        }
        boot_means.push_back(sum / static_cast<double>(n_dummies));
    }

    // Grid search: smallest gamma where selection count <= R_ordinary
    bool found             = false;
    double optimal_gamma   = 0.0;
    Eigen::VectorXi optimal_mask =
        Eigen::VectorXi::Zero(static_cast<Eigen::Index>(p_));

    // The levels k * step below 1, a product rather than a running sum, so a level carries no
    // rounding drift and a step such as 0.1 gives no stray level just below 1
    for (std::size_t k = 0;; ++k) {
        const double gamma = static_cast<double>(k) * screening_control_.ci_grid_step;
        if (gamma >= 1.0) break;

        const auto ci = calculate_bootstrap_ci(
            boot_means, t0, gamma);
        const double lower   = ci.first;
        const double upper   = ci.second;

        long count = 0;
        Eigen::VectorXi current_mask =
            Eigen::VectorXi::Zero(static_cast<Eigen::Index>(p_));

        for (Eigen::Index j = 0; j < static_cast<Eigen::Index>(p_); ++j) {
            if (beta_means(j) < lower || beta_means(j) > upper) {
                ++count;
                current_mask(j) = 1;
            }
        }

        if (count <= R_ordinary) {
            optimal_gamma = gamma;
            optimal_mask  = current_mask;
            found         = true;
            break;
        }
    }

    if (!found) {
        optimal_gamma = 1.0;
        optimal_mask.setZero();
    }

    result.selected_var     = optimal_mask;
    result.selected_indices = tc::selected_indices_of(result.selected_var);
    result.confidence_level = optimal_gamma;
    result.dummy_betas      = Eigen::Map<Eigen::VectorXd>(
        collected_dummy_betas_.data(),
        static_cast<Eigen::Index>(collected_dummy_betas_.size()));
}


std::pair<double, double> TRexScreeningSelector::calculate_bootstrap_ci(
    const std::vector<double>& boot_means,
    double t0,
    double confidence_level
) const {
    /*
        Bias-corrected normal CI (matches R's boot::boot.ci type="norm"):
            center = 2·t₀ − mean(t*)
            CI     = center ± z · se(t*)
    */
    const double n   = static_cast<double>(boot_means.size());
    const double sum = std::accumulate(
        boot_means.begin(), boot_means.end(), 0.0);
    const double boot_mean = sum / n;

    double sq_sum = 0.0;
    for (const double v : boot_means) {
        const double d = v - boot_mean;
        sq_sum += d * d;
    }
    const double sd = std::sqrt(sq_sum / (n - 1.0));

    // Bias-corrected center: 2·t₀ − mean(t*)
    const double center = 2.0 * t0 - boot_mean;

    const double alpha = (1.0 - confidence_level) / 2.0;
    const double z     = probit(1.0 - alpha);

    return {center - z * sd, center + z * sd};
}


// ===================================================================================
// Dependency-Aware Adjustment
// ===================================================================================

void TRexScreeningSelector::apply_dependency_aware_adjustment(Eigen::VectorXd& Phi) {

    // Use the supplied correlation, or estimate it when the sentinel is set
    // or the supplied value is not a correlation coefficient.
    double rho = screening_control_.corr_coef;
    bool estimate = (rho == tc::AUTO_ESTIMATE_CORRELATION);
    if (!estimate && !dw::is_corr_coef(rho)) {
        TREX_WARN("TRexScreeningSelector: corr_coef = " << ::trex::utils::text::number(rho)
            << " is not a correlation coefficient in [-1, 1], so the coefficient is estimated from the data. "
               "Set corr_coef = -2 to request the estimate.");
        estimate = true;
    }
    if (estimate) {
        switch (screening_control_.screening_method) {
            case ScreeningMethod::TREX_DA_AR1:
            case ScreeningMethod::TREX_DA_NN:
                rho = estimate_ar1_corr();
                break;
            case ScreeningMethod::TREX_DA_EQUI:
                rho = estimate_equi_corr();
                break;
            case ScreeningMethod::TREX_DA_BLOCK_EQUI:
                rho = estimate_block_equi_corr();
                break;
            default:
                throw std::logic_error(
                    "TRexScreeningSelector: screening_method has no dependency-aware adjustment.");
        }
    }
    screening_result_.corr_coef_used = rho;

    if (verbose_) {
        print_progress("DA: rho = " + text::number(rho));
    }

    // Compute adjustment deltas
    const Eigen::VectorXd DA_delta = [&]() -> Eigen::VectorXd {
        switch (screening_control_.screening_method) {
            case ScreeningMethod::TREX_DA_AR1:
                return compute_da_ar1_delta(Phi, rho);
            case ScreeningMethod::TREX_DA_EQUI:
                return compute_da_equi_delta(Phi, rho);
            case ScreeningMethod::TREX_DA_BLOCK_EQUI:
                return compute_da_block_equi_delta(Phi, rho);
            case ScreeningMethod::TREX_DA_NN:
                return compute_da_nn_delta(Phi, rho);
            default:
                throw std::logic_error(
                    "TRexScreeningSelector: screening_method has no dependency-aware adjustment.");
        }
    }();

    // Apply: Phi[j] /= DA_delta[j]
    for (Eigen::Index j = 0; j < static_cast<Eigen::Index>(p_); ++j) {
        if (DA_delta(j) > eps_) {
            Phi(j) /= DA_delta(j);
        }
    }
}


// ===================================================================================
// Correlation Estimation
// ===================================================================================

double TRexScreeningSelector::estimate_ar1_corr() const {
    /*
        AR(1) Yule-Walker estimator per row, averaged over n rows:
            ρ̂ = Σ(x_t · x_{t-1}) / Σ(x_t²)
        Returns |mean ρ̂|.

        No row-mean centering: matches the 1.x versions, which fit
        arima(row, order=c(1,0,0), include.mean=FALSE) on column-
        centered (but not row-centered) data.
    */
    double total_rho = 0.0;

    for (std::size_t i = 0; i < n_; ++i) {
        double numerator   = 0.0;
        double denominator = 0.0;

        double x_prev = (*X_)(static_cast<Eigen::Index>(i), 0);
        denominator  += x_prev * x_prev;

        for (std::size_t j = 1; j < p_; ++j) {
            const double x_curr =
                (*X_)(static_cast<Eigen::Index>(i),
                      static_cast<Eigen::Index>(j));
            denominator += x_curr * x_curr;
            numerator   += x_curr * x_prev;
            x_prev       = x_curr;
        }

        if (denominator > eps_) {
            total_rho += numerator / denominator;
        }
    }

    return std::abs(total_rho / static_cast<double>(n_));
}


double TRexScreeningSelector::estimate_equi_corr() const {
    /*
        Let u_j = x_j / ‖x_j‖ be the unit-norm version of each (already
        centered) column. Then corr_jk = u_j · u_k, the full sum of the
        correlation matrix equals ‖Σ_j u_j‖², and its diagonal is exactly p
        (u_j · u_j = 1). This holds regardless of the scaling mode: under
        ScalingMode::L2 the columns are already unit-norm, while under
        ScalingMode::ZSCORE the common sqrt(n-1) scale is divided out here
        (matches TRexDASelector::estimate_equi_corr).
            → ρ̄ = (‖Σ_j u_j‖² − p) / (p(p−1))
        Sequential column access — cache-friendly for memory-mapped X.
    */
    Eigen::VectorXd row_sums =
        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n_));

    for (std::size_t j = 0; j < p_; ++j) {
        const double norm_j = X_->col(static_cast<Eigen::Index>(j)).norm();
        if (norm_j > eps_) {
            row_sums.noalias() += X_->col(static_cast<Eigen::Index>(j)) / norm_j;
        }
    }

    const double sum_sq    = row_sums.squaredNorm();
    const double numerator = sum_sq - static_cast<double>(p_);
    const double denom =
        static_cast<double>(p_) * static_cast<double>(p_ - 1);

    if (denom < eps_) { return 0.0; }
    return numerator / denom;
}


// ===================================================================================
// DA Delta Computation
// ===================================================================================

Eigen::VectorXd TRexScreeningSelector::compute_da_ar1_delta(
    const Eigen::VectorXd& Phi,
    double rho
) const {
    /*
        Window half-width κ = ⌈log(ρ_thr_DA) / log(|ρ|)⌉, from the function
        shared with TRexDASelector. For each j:
            DA_delta[j] = 2 − min_{k ∈ [j−κ, j+κ], k≠j} |Phi[j] − Phi[k]|
    */
    const auto kap = static_cast<long>(
        dw::ar1_half_width(rho, screening_control_.rho_thresh_da, p_));

    if (verbose_) {
        print_progress("DA-AR1: window size kappa = " + std::to_string(kap));
    }

    Eigen::VectorXd DA_delta =
        Eigen::VectorXd::Ones(static_cast<Eigen::Index>(p_));

    for (std::size_t j = 0; j < p_; ++j) {
        double min_diff = 2.0;

        const long start = std::max(0L, static_cast<long>(j) - kap);
        const long end   = std::min(static_cast<long>(p_) - 1,
                                    static_cast<long>(j) + kap);

        for (long k = start; k <= end; ++k) {
            if (k != static_cast<long>(j)) {
                min_diff = std::min(min_diff,
                    std::abs(Phi(static_cast<Eigen::Index>(j))
                           - Phi(static_cast<Eigen::Index>(k))));
            }
        }

        DA_delta(static_cast<Eigen::Index>(j)) =
            2.0 - (min_diff > 1.5 ? 0.0 : min_diff);
    }

    return DA_delta;
}


Eigen::VectorXd TRexScreeningSelector::compute_da_nn_delta(
    const Eigen::VectorXd& Phi,
    double rho
) const {
    /*
        Group of j: the variables k in the AR(1) window [j−κ, j+κ], k≠j,
        whose sample correlation |corr(x_j, x_k)| reaches ρ_thr_DA.
            DA_delta[j] = 2 − min_{k in group} |Phi[j] − Phi[k]|
        An empty group gives DA_delta[j] = 1: the variable keeps its Phi.
        corr_jk = u_j · u_k with the unit-norm columns u_j = x_j / ‖x_j‖
        of the centered X, as in estimate_equi_corr().
    */
    const auto p = static_cast<Eigen::Index>(p_);
    const double rho_thresh = screening_control_.rho_thresh_da;
    const auto kap = static_cast<Eigen::Index>(dw::ar1_half_width(rho, rho_thresh, p_));

    if (verbose_) {
        print_progress("DA-NN: window size kappa = " + std::to_string(kap));
    }

    Eigen::VectorXd inv_norms(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        const double norm_j = X_->col(j).norm();
        inv_norms(j) = norm_j > eps_ ? 1.0 / norm_j : 0.0;
    }

    Eigen::VectorXd DA_delta = Eigen::VectorXd::Ones(p);

    for (Eigen::Index j = 0; j < p; ++j) {
        double min_diff = 2.0;
        bool has_neighbor = false;

        const Eigen::Index start = std::max<Eigen::Index>(0, j - kap);
        const Eigen::Index end   = std::min<Eigen::Index>(p - 1, j + kap);

        for (Eigen::Index k = start; k <= end; ++k) {
            if (k == j) { continue; }
            const double corr = X_->col(j).dot(X_->col(k)) * inv_norms(j) * inv_norms(k);
            if (std::abs(corr) >= rho_thresh) {
                has_neighbor = true;
                min_diff = std::min(min_diff, std::abs(Phi(j) - Phi(k)));
            }
        }

        if (has_neighbor) { DA_delta(j) = 2.0 - min_diff; }
    }

    return DA_delta;
}


Eigen::VectorXd TRexScreeningSelector::compute_da_equi_delta(
    const Eigen::VectorXd& Phi,
    double rho
) const {
    /*
        Exact O(p²) global comparison.  For each j:
            DA_delta[j] = 2 − min_{k≠j} |Phi[j] − Phi[k]|
        Skipped when |ρ| ≤ ρ_thr_DA (no significant global correlation).
    */
    Eigen::VectorXd DA_delta =
        Eigen::VectorXd::Ones(static_cast<Eigen::Index>(p_));

    if (std::abs(rho) <= screening_control_.rho_thresh_da) {
        if (verbose_) {
            print_progress("DA-EQUI: skipped (|rho| = "
                + text::number(std::abs(rho)) + " <= rho_thr_DA = "
                + text::number(screening_control_.rho_thresh_da) + ").");
        }
        return DA_delta;
    }

    if (verbose_) {
        print_progress("DA-EQUI: computing exact O(p^2) adjustment.");
    }

    for (std::size_t j = 0; j < p_; ++j) {
        Eigen::VectorXd diffs =
            (Phi.array() - Phi(static_cast<Eigen::Index>(j))).abs();
        diffs(static_cast<Eigen::Index>(j)) =
            std::numeric_limits<double>::max();

        const double min_diff = diffs.minCoeff();
        DA_delta(static_cast<Eigen::Index>(j)) =
            2.0 - (min_diff > 1.5 ? 0.0 : min_diff);
    }

    return DA_delta;
}

// ===================================================================================
// Block-Equicorrelation Estimation and Delta
// ===================================================================================

double TRexScreeningSelector::estimate_block_equi_corr() const {
    /*
        Average within-block equi-correlation.
        Partition p columns into n_blocks contiguous blocks.
        For each block k of size b_k, accumulate UNIT-NORM columns
        u_j = x_j / ‖x_j‖ (scale-mode agnostic — see estimate_equi_corr):
            row_sums_k = sum of u_j for j in block k
            rho_k = (||row_sums_k||^2 - b_k) / (b_k * (b_k - 1))
        Return weighted average: sum(b_k * rho_k) / p.
    */
    const std::size_t n_blocks = screening_control_.n_blocks;
    const std::size_t base_size = p_ / n_blocks;
    const std::size_t remainder = p_ % n_blocks;

    double weighted_rho = 0.0;
    std::size_t col_start = 0;

    for (std::size_t k = 0; k < n_blocks; ++k) {
        const std::size_t bk = base_size + (k < remainder ? 1 : 0);
        if (bk < 2) {
            col_start += bk;
            continue;
        }

        Eigen::VectorXd row_sums =
            Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n_));
        for (std::size_t j = col_start; j < col_start + bk; ++j) {
            const double norm_j = X_->col(static_cast<Eigen::Index>(j)).norm();
            if (norm_j > eps_) {
                row_sums.noalias() += X_->col(static_cast<Eigen::Index>(j)) / norm_j;
            }
        }

        const double sum_sq = row_sums.squaredNorm();
        const double bk_d   = static_cast<double>(bk);
        const double denom  = bk_d * (bk_d - 1.0);
        const double rho_k  = (sum_sq - bk_d) / denom;

        weighted_rho += bk_d * rho_k;
        col_start += bk;
    }

    return weighted_rho / static_cast<double>(p_);
}


Eigen::VectorXd TRexScreeningSelector::compute_da_block_equi_delta(
    const Eigen::VectorXd& Phi,
    double rho
) const {
    /*
        Within-block neighbors only.  For each variable j in block k:
            DA_delta[j] = 2 - min_{m in block(k), m != j} |Phi[j] - Phi[m]|
        Skipped when |rho| <= rho_thresh_da.
    */
    Eigen::VectorXd DA_delta =
        Eigen::VectorXd::Ones(static_cast<Eigen::Index>(p_));

    if (std::abs(rho) <= screening_control_.rho_thresh_da) {
        if (verbose_) {
            print_progress("DA-BLOCK-EQUI: skipped (|rho| = "
                + text::number(std::abs(rho)) + " <= rho_thresh_da = "
                + text::number(screening_control_.rho_thresh_da) + ").");
        }
        return DA_delta;
    }

    const std::size_t n_blocks = screening_control_.n_blocks;
    const std::size_t base_size = p_ / n_blocks;
    const std::size_t remainder = p_ % n_blocks;

    if (verbose_) {
        print_progress("DA-BLOCK-EQUI: computing within-block adjustment ("
            + std::to_string(n_blocks) + " blocks).");
    }

    std::size_t col_start = 0;
    for (std::size_t k = 0; k < n_blocks; ++k) {
        const std::size_t bk = base_size + (k < remainder ? 1 : 0);

        for (std::size_t j = col_start; j < col_start + bk; ++j) {
            double min_diff = 2.0;
            const auto j_idx = static_cast<Eigen::Index>(j);

            for (std::size_t m = col_start; m < col_start + bk; ++m) {
                if (m != j) {
                    const double diff = std::abs(
                        Phi(j_idx) - Phi(static_cast<Eigen::Index>(m)));
                    min_diff = std::min(min_diff, diff);
                }
            }

            DA_delta(j_idx) = 2.0 - (min_diff > 1.5 ? 0.0 : min_diff);
        }

        col_start += bk;
    }

    return DA_delta;
}


// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_screening */
// ===================================================================================
