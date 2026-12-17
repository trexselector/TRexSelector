// ===================================================================================
// trex_biobank_screening.cpp
// ===================================================================================
/**
 * @file trex_biobank_screening.cpp
 *
 * @brief Biobank screening implementation (Algorithm 1).
 */
// ===================================================================================

// std includes
#include <cstdint>
#include <utils/logging/logger.hpp>
#include <utils/fp_classify/fp_classify.hpp>
#include <iomanip>
#include <iostream>
#include <stdexcept>

// Header
#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>

// ===================================================================================

namespace trex::trex_selector_methods::ad::trex_biobank_screening {

// Namespace aliases
namespace tc = trex::trex_selector_methods::ad::trex_core;
namespace ts = trex::trex_selector_methods::ad::trex_screening;
namespace dn  = trex::trex_selector_methods::ad::utils::data_normalizer;
namespace fpc = trex::utils::fp_classify;

// ===================================================================================
// ======================================================================
// Constructors
// ======================================================================

namespace {

// The control of a call of the released form: the seed of the call, and its output where the call gives it
TRexBiobankScreeningControl with_seed_and_output(TRexBiobankScreeningControl control, int seed,
                                                 std::optional<bool> verbose)
{
    control.seed = seed;
    if (verbose) control.verbose = *verbose;
    return control;
}

// The lines of the result of one phenotype, in a run on one phenotype and in a run over a response matrix
void print_phenotype_result(const TRexBiobankScreeningResult& res)
{
    TREX_INFO( " Method: " << res.method_used );
    TREX_INFO( " Selected: " << res.selected_indices.size() );
    TREX_INFO( " Est. FDR: " << std::fixed << std::setprecision(4) << res.estimated_FDR );
    TREX_INFO( "  alpha_hat (ordinary): " << std::fixed << std::setprecision(4) << res.estimated_FDR_ordinary );
    TREX_INFO( "  alpha_hat_C (bootstrap): " << std::fixed << std::setprecision(4)
              << res.estimated_FDR_bootstrap << "\n" );
}

} // namespace


TRexBiobankScreeningSelector::TRexBiobankScreeningSelector(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::VectorXd>& y,
    TRexBiobankScreeningControl biobank_screening_control,
    int seed,
    std::optional<bool> verbose
) : TRexBiobankScreeningSelector(X, y, with_seed_and_output(std::move(biobank_screening_control), seed, verbose))
{
}


TRexBiobankScreeningSelector::TRexBiobankScreeningSelector(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& Y,
    TRexBiobankScreeningControl biobank_screening_control,
    int seed,
    std::optional<bool> verbose
) : TRexBiobankScreeningSelector(X, Y, with_seed_and_output(std::move(biobank_screening_control), seed, verbose))
{
}


TRexBiobankScreeningSelector::TRexBiobankScreeningSelector(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::VectorXd>& y,
    TRexBiobankScreeningControl biobank_screening_control
) : X_(&X),
    y_(y),
    Y_(nullptr),
    tFDR_(biobank_screening_control.tFDR),
    biobank_screening_control_(std::move(biobank_screening_control)),
    seed_(biobank_screening_control_.seed),
    verbose_(biobank_screening_control_.verbose)
{
    validate_biobank_strategy();
    validate_at_construction();
    print_progress_message(
        "Biobank screening: Single phenotype mode"
    );
}


TRexBiobankScreeningSelector::TRexBiobankScreeningSelector(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& Y,
    TRexBiobankScreeningControl biobank_screening_control
) : X_(&X),
    y_(),
    Y_(&Y),
    tFDR_(biobank_screening_control.tFDR),
    biobank_screening_control_(std::move(biobank_screening_control)),
    seed_(biobank_screening_control_.seed),
    verbose_(biobank_screening_control_.verbose)
{
    validate_biobank_strategy();
    validate_at_construction();
    print_progress_message(
        "Biobank screening: Multiple phenotype mode"
    );
}


// ======================================================================
// Validation
// ======================================================================

void TRexBiobankScreeningSelector::validate_biobank_strategy() const {
    // Mirror TRexScreeningSelector's gate HERE: the per-phenotype selectors are
    // only constructed inside screen_phenotype()/screenAllPhenotypes(), so an
    // unsupported strategy would otherwise surface mid-loop — after
    // phenotype 0 has already been screened.
    switch (biobank_screening_control_.lloop_strategy) {
        case tc::LLoopStrategy::STANDARD:
        case tc::LLoopStrategy::SEEDED:
        case tc::LLoopStrategy::PERMUTATION:
        case tc::LLoopStrategy::PERMUTATION_SEEDED:
            break;  // Supported (see validate_screening_control())
        default:
            throw std::invalid_argument(
                std::string("TRexBiobankScreeningSelector: ") +
                "lloop_strategy must be STANDARD, SEEDED, PERMUTATION or PERMUTATION_SEEDED. Screening runs a "
                "single pass at L = p and T = 1, and HCONCAT and SKIPL describe the growth of the L-loop. Got: " +
                tc::lloop_strategy_name(biobank_screening_control_.lloop_strategy));
    }
}


void TRexBiobankScreeningSelector::validate_at_construction() const {

    const char* const selector = "TRexBiobankScreeningSelector";
    const std::string who = std::string(selector) + ": ";
    const auto n = static_cast<std::size_t>(X_->rows());
    const auto p = static_cast<std::size_t>(X_->cols());

    // The sizes and the responses, with the texts of the selectors that run inside select()
    if (n == 0 || p == 0) {
        throw std::invalid_argument(who + "X must have at least one row and one column. Got: " +
                                    std::to_string(n) + " x " + std::to_string(p));
    }
    if (Y_ == nullptr) {
        if (static_cast<std::size_t>(y_.size()) != n) {
            throw std::invalid_argument(
                who + "y must have one entry per row of X. Got: " + std::to_string(y_.size()) +
                " entries and " + std::to_string(n) + " rows.");
        }
        if (!fpc::all_finite(y_)) {
            Eigen::Index row = 0;
            while (fpc::isfinite(y_(row))) { ++row; }
            throw std::invalid_argument(who + "y(" + std::to_string(row) +
                                        ") is not finite (NaN or Inf; 0-based index).");
        }
    } else {
        if (static_cast<std::size_t>(Y_->rows()) != n) {
            throw std::invalid_argument(
                who + "Y must have the rows of X. Got: " + std::to_string(Y_->rows()) + " rows of Y and " +
                std::to_string(n) + " rows of X.");
        }
        // Read in place, one entry at a time: Y may be a memory-mapped file
        for (Eigen::Index j = 0; j < Y_->cols(); ++j) {
            for (Eigen::Index i = 0; i < Y_->rows(); ++i) {
                if (!fpc::isfinite((*Y_)(i, j))) {
                    throw std::invalid_argument(
                        who + "Y(" + std::to_string(i) + ", " + std::to_string(j) +
                        ") is not finite (NaN or Inf; 0-based indices).");
                }
            }
        }
    }

    // The base part of the control, which the fallback T-Rex selector reads in full, and the
    // screening part, which every phenotype reads
    tc::validate_trex_control(biobank_screening_control_, selector);
    ts::validate_screening_control(biobank_screening_control_, p, selector);

    // The accepted range of the FDR estimate. Written so that a NaN fails the check as well.
    const double lower = biobank_screening_control_.lower_bound_FDR;
    const double upper = biobank_screening_control_.upper_bound_FDR;
    if (!(lower >= 0.0 && lower <= upper && upper <= 1.0)) {
        throw std::invalid_argument(
            who + "the FDR bounds must satisfy 0 <= lower_bound_FDR <= upper_bound_FDR <= 1. Got: "
            "lower_bound_FDR = " + ::trex::utils::text::number(lower) + ", upper_bound_FDR = " +
            ::trex::utils::text::number(upper));
    }

    // The design, read only: a non-finite entry or a dead column would stop the first phenotype
    (void)dn::validate_X(*X_, biobank_screening_control_.solver_params.tol,
                         biobank_screening_control_.scaling_mode,
                         biobank_screening_control_.max_inner_threads, selector);
}


// ======================================================================
// Main Screening Methods
// ======================================================================

void TRexBiobankScreeningSelector::begin_run() {
    if (has_run_) {
        throw std::logic_error(
            "TRexBiobankScreeningSelector: this selector has run already and can no longer run. "
            "Construct a new one.");
    }
    has_run_ = true;
}


TRexBiobankScreeningResult TRexBiobankScreeningSelector::screen_phenotype() {
    if (Y_ != nullptr) {
        throw std::logic_error(
            "TRexBiobankScreeningSelector: screen_phenotype() called on a selector with a response "
            "matrix Y. Use screen_phenotypes()."
        );
    }

    begin_run();
    TRexBiobankScreeningResult result = screen_single_phenotype(y_, 0);
    if (verbose_) {
        print_phenotype_result(result);
    }
    return result;
}


std::vector<TRexBiobankScreeningResult> TRexBiobankScreeningSelector::select() {
    if (Y_ == nullptr) {
        std::vector<TRexBiobankScreeningResult> results;
        results.push_back(screen_phenotype());
        return results;
    }
    return screen_phenotypes();
}


std::vector<TRexBiobankScreeningResult> TRexBiobankScreeningSelector::screen_phenotypes() {
    if (Y_ == nullptr) {
        throw std::logic_error(
            "TRexBiobankScreeningSelector: screen_phenotypes() called on a selector with a response "
            "vector y. Use screen_phenotype()."
        );
    }

    begin_run();
    const std::size_t num_phenotypes = Y_->cols();
    std::vector<TRexBiobankScreeningResult> results;
    results.reserve(num_phenotypes);

    if (verbose_) {
        TREX_INFO( "=== Biobank screening (Algorithm 1) ===" );
        TREX_INFO( "Phenotypes: " << num_phenotypes );
        TREX_INFO( "FDR range: [" << biobank_screening_control_.lower_bound_FDR
                  << ", " << biobank_screening_control_.upper_bound_FDR << "]" );
        TREX_INFO( "Fallback target FDR: " << tFDR_ << "\n" );
    }

    for (std::size_t pheno_idx = 0; pheno_idx < num_phenotypes; ++pheno_idx) {
        if (verbose_) {
            print_progress_message(
                "Screening phenotype " + std::to_string(pheno_idx + 1) +
                "/" + std::to_string(num_phenotypes)
            );
        }

        Eigen::VectorXd y_col = Y_->col(static_cast<Eigen::Index>(pheno_idx));
        results.push_back(screen_single_phenotype(y_col, pheno_idx));

        if (verbose_) {
            print_phenotype_result(results.back());
        }
    }

    return results;
}


// ======================================================================
// Seed per phenotype
// ======================================================================

int TRexBiobankScreeningSelector::phenotype_seed(std::size_t phenotype_index) const {
    // A negative seed lets every selector draw its own entropy.
    if (seed_ < 0) { return seed_; }

    // seed + index, wrapped so that it stays a non-negative int.
    const std::uint64_t shifted =
        static_cast<std::uint64_t>(seed_) + static_cast<std::uint64_t>(phenotype_index);
    return static_cast<int>(shifted % 2147483648ULL);
}


// ======================================================================
// Algorithm 1
// ======================================================================

TRexBiobankScreeningResult TRexBiobankScreeningSelector::screen_single_phenotype(
    const Eigen::VectorXd& y,
    std::size_t phenotype_index
) {
    // Create non-const map for y
    Eigen::Map<Eigen::VectorXd> y_map(
        const_cast<double*>(y.data()),
        static_cast<Eigen::Index>(y.size())
    );

    // =========================================================
    // 2.1: Run T-Rex+Screening ONCE (ordinary mode) and derive
    //      both α̂ (ordinary) and α̂_C (bootstrap) from the
    //      same K experiments (Algorithm 1, Step 2.1).
    // =========================================================

    if (verbose_) {
        print_progress_message("  Running T-Rex+Screening (K experiments)...");
    }

    // Run ordinary T-Rex+Screening (collects Phi, avg_beta, dummy_betas)
    biobank_screening_control_.use_bootstrap_ci = false;

    // The selector takes the screening part of the control, the seed of the phenotype and no output
    ts::TRexScreeningControl screening_control = biobank_screening_control_;
    screening_control.seed    = phenotype_seed(phenotype_index);
    screening_control.verbose = false;
    ts::TRexScreeningSelector sctrex(*X_, y_map, screening_control);

    sctrex.select();
    auto result_sct_ordinary = sctrex.get_result();

    // Derive bootstrap result from the SAME experiment data
    if (verbose_) {
        print_progress_message("  Applying bootstrap screening to shared data...");
    }

    auto result_sct_bootstrap =
        sctrex.apply_bootstrap_to_ordinary_result(result_sct_ordinary);


    // =========================================================
    // 2.2: Apply Algorithm 1 decision logic
    // =========================================================

    return apply_decision_logic(
        result_sct_bootstrap,
        result_sct_ordinary,
        y,
        phenotype_index
    );
}


TRexBiobankScreeningResult TRexBiobankScreeningSelector::run_fallback_trex_selector(
    const Eigen::VectorXd& y,
    std::size_t phenotype_index
) {
    // Create non-const map for y (T-Rex)
    Eigen::Map<Eigen::VectorXd> y_map(
        const_cast<double*>(y.data()),
        static_cast<Eigen::Index>(y.size())
    );

    // Run T-Rex selector on the base part of the control, at the target tFDR_ of the control
    tc::TRexControl trex_control = biobank_screening_control_;
    trex_control.seed    = phenotype_seed(phenotype_index);
    trex_control.verbose = false;
    tc::TRexSelector trex_selector(*X_, y_map, trex_control);

    // Execute selection
    trex_selector.select();

    // Prepare result structure
    TRexBiobankScreeningResult result;
    result.phenotype_index = phenotype_index;
    result.selected_indices = trex_selector.get_selected_indices();
    result.estimated_FDR = tFDR_;
    result.method_used = "T-Rex (fallback)";
    result.fallback_used = true;
    return result;
}


std::vector<std::size_t> TRexBiobankScreeningSelector::selected_vars_to_indices(
    const Eigen::VectorXi& mask
) const {
    std::vector<std::size_t> indices;
    indices.reserve(mask.sum());

    for (int i = 0; i < mask.size(); ++i) {
        if (mask(i) == 1) {
            indices.push_back(static_cast<std::size_t>(i));
        }
    }
    return indices;
}


TRexBiobankScreeningResult TRexBiobankScreeningSelector::apply_decision_logic(
    const ts::TRexScreeningResult& sctrex_result_bootstrap,
    const ts::TRexScreeningResult& sctrex_result_ordinary,
    const Eigen::VectorXd& y,
    std::size_t phenotype_index
) {
    // 1. Initialize result structure and store diagnostics
    TRexBiobankScreeningResult final_result;
    final_result.phenotype_index = phenotype_index;
    final_result.fallback_used = false;

    // FDR bounds from control
    const double alpha_l = biobank_screening_control_.lower_bound_FDR;
    const double alpha_u = biobank_screening_control_.upper_bound_FDR;

    // Alpha estimates (Diagnostic storage)
    const double alpha_hat = sctrex_result_ordinary.estimated_FDR;
    const double alpha_hat_C = sctrex_result_bootstrap.estimated_FDR;

    final_result.estimated_FDR_ordinary = alpha_hat;
    final_result.estimated_FDR_bootstrap = alpha_hat_C;

    // Store selected indices from both methods
    final_result.selected_indices_ordinary =
        selected_vars_to_indices(sctrex_result_ordinary.selected_var);
    final_result.selected_indices_bootstrap =
        selected_vars_to_indices(sctrex_result_bootstrap.selected_var);


    // ==================================================
    // Algorithm 1: Step 2.2 Decision Logic
    // ==================================================
    auto alpha_in_bounds = [&](double alpha_val) {
        return (alpha_l <= alpha_val) && (alpha_val <= alpha_u);
    };


    // ---------------------------------------------------
    // Case 1: Bootstrap-CI T-Rex+Screening
    // Condition: α_l ≤ α̂_C ≤ α_u AND
    //            max{α̂_C, α̂·I(α̂ ≤ α_u)} = α̂_C
    // ---------------------------------------------------
    if (alpha_in_bounds(alpha_hat_C)) {

        // Compute max{α̂_C, α̂·I(α̂ ≤ α_u)}
        const double alpha_hat_weighted = (alpha_hat <= alpha_u) ? alpha_hat : 0.0;
        const double max_val_bootstrap = std::max(alpha_hat_C, alpha_hat_weighted);

        if (std::abs(max_val_bootstrap - alpha_hat_C) <= 1e-10) {
            // Step 2.3: an accepted empty set goes to the fallback
            if (final_result.selected_indices_bootstrap.empty()) {
                return run_fallback_after_empty_set(final_result, y, phenotype_index);
            }
            final_result.selected_indices = final_result.selected_indices_bootstrap;
            final_result.estimated_FDR = alpha_hat_C;
            final_result.method_used = "Screen-TRex (bootstrap-CI)";
            return final_result;
        }
    }

    // ---------------------------------------------------
    // Case 2: Ordinary T-Rex+Screening
    // Condition: α_l ≤ α̂ ≤ α_u AND
    //            max{α̂_C·I(α̂_C ≤ α_u), α̂} = α̂
    // ---------------------------------------------------
    if (alpha_in_bounds(alpha_hat)) {

        // Compute max{α̂_C·I(α̂_C ≤ α_u), α̂}
        const double alpha_hat_C_weighted = (alpha_hat_C <= alpha_u) ? alpha_hat_C : 0.0;
        const double max_val_ordinary = std::max(alpha_hat, alpha_hat_C_weighted);

        if (std::abs(max_val_ordinary - alpha_hat) <= 1e-10) {
            // Step 2.3: an accepted empty set goes to the fallback
            if (final_result.selected_indices_ordinary.empty()) {
                return run_fallback_after_empty_set(final_result, y, phenotype_index);
            }
            final_result.selected_indices = final_result.selected_indices_ordinary;
            final_result.estimated_FDR = alpha_hat;
            final_result.method_used = "Screen-TRex (ordinary)";
            return final_result;
        }
    }


    // ---------------------------------------------------
    // Case 3: Neither condition met -> Fallback to T-Rex
    // ---------------------------------------------------
    if (verbose_) {
        // The two estimates with four fixed digits, the bounds as the header line prints them
        TREX_INFO( "  [Info] T-Rex+Screening estimates (Ord: " << std::fixed << std::setprecision(4) << alpha_hat
                  << ", Boot: " << alpha_hat_C << std::defaultfloat << std::setprecision(6)
                  << ") outside bounds [" << alpha_l << ", " << alpha_u << "]. Running Fallback T-Rex..." );
    }

    return merge_fallback(final_result, y, phenotype_index);
}


TRexBiobankScreeningResult TRexBiobankScreeningSelector::run_fallback_after_empty_set(
    TRexBiobankScreeningResult& final_result,
    const Eigen::VectorXd& y,
    std::size_t phenotype_index
) {
    if (verbose_) {
        TREX_INFO( "  [Info] The accepted T-Rex+Screening set is empty. Running Fallback T-Rex..." );
    }
    return merge_fallback(final_result, y, phenotype_index);
}


TRexBiobankScreeningResult TRexBiobankScreeningSelector::merge_fallback(
    TRexBiobankScreeningResult& final_result,
    const Eigen::VectorXd& y,
    std::size_t phenotype_index
) {
    TRexBiobankScreeningResult trex_res = run_fallback_trex_selector(y, phenotype_index);

    // The diagnostics of the screening stay, the selection is the one of the fallback
    final_result.selected_indices = trex_res.selected_indices;
    final_result.estimated_FDR = trex_res.estimated_FDR;
    final_result.method_used = trex_res.method_used;
    final_result.fallback_used = true;

    return final_result;
}


// ======================================================================
// Statistics
// ======================================================================

TRexBiobankScreeningStatistics TRexBiobankScreeningSelector::get_statistics(
    const std::vector<TRexBiobankScreeningResult>& results
) const {
    TRexBiobankScreeningStatistics stats;
    stats.num_phenotypes = results.size();

    if (results.empty()) {
        stats.avg_estimated_FDR = 0.0;
        stats.avg_num_selected = 0.0;
        return stats;
    }

    double sum_fdr = 0.0;
    double sum_selected = 0.0;

    for (const auto& res : results) {
        sum_fdr += res.estimated_FDR;
        sum_selected += static_cast<double>(res.selected_indices.size());

        // Count which method was used
        if (res.fallback_used) {
            ++stats.num_trex_used;
        } else if (res.method_used.find("bootstrap") != std::string::npos) {
            ++stats.num_bootstrap_used;
        } else {
            ++stats.num_ordinary_used;
        }

    }

    stats.avg_estimated_FDR = sum_fdr / static_cast<double>(results.size());
    stats.avg_num_selected = sum_selected / static_cast<double>(results.size());

    return stats;
}


// ======================================================================
// Utilities
// ======================================================================

void TRexBiobankScreeningSelector::print_progress_message(const std::string& msg) const {
    if (verbose_) {
        TREX_INFO( msg );
    }
}

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_biobank_screening */
