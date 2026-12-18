// ===================================================================================
// trex_experiment_runner.hpp
// ===================================================================================
#ifndef TREX_TREX_SELECTOR_METHODS_UTILS_EXPERIMENT_RUNNER_HPP
#define TREX_TREX_SELECTOR_METHODS_UTILS_EXPERIMENT_RUNNER_HPP
// ===================================================================================
/**
 * @file trex_experiment_runner.hpp
 *
 * @brief Administration of the K random experiments:
 * - generate dummies
 * - dispatch solvers
 * - aggregate beta paths into phi_T_mat
 *
 * @details
 * A single run() method accepts an ExperimentRunnerConfig and dispatches
 * to the appropriate internal path. The runner holds non-owning references
 * to:
 *      - DummyGenerator&    (generates / retrieves D matrices)
 *      - wsm::WarmStartManager&  (manages solver warm-start state)
 *      - mm::MemmapManager*     (optional, for memory-mapped D storage)
 *      - disp::SolverConfig template fields (from TRexControl)
 *
 *   Ressources are owned by the TRexSelector only.
 *
 *  Split X / D:
 *    - X is passed as Eigen::Map<Eigen::MatrixXd>& (non-owning view).
 *    - D is obtained from DummyGenerator (in-memory) or MemmapManager (memory-mapped).
 *    - Both are passed to dispatch_by_type() via disp::SolverConfig.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// utils inclues: OpenMP
#include <utils/openmp/utils_openmp.hpp>

// TRex helper modules
#include <trex_selector_methods/ad/trex_utils/trex_solver_dispatch.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_warm_start_manager.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_memmap_manager.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_dummy_generator.hpp>
#include <trex_selector_methods/trex_utils/trex_fdp_jackknife.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_region_error.hpp>

// ===================================================================================

// Embedded into namespace trex::trex_selector_methods::ad::utils::experiment_runner
namespace trex::trex_selector_methods::ad::utils::experiment_runner {

// Namespace alias: the jackknife helper that the selector families share
namespace fj = trex::trex_selector_methods::utils::fdp_jackknife;

// Alias namespaces
namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;
namespace dg = trex::trex_selector_methods::ad::utils::dummy_generator;
namespace wsm = trex::trex_selector_methods::ad::utils::warm_start_manager;
namespace mm = trex::trex_selector_methods::ad::utils::memmap_manager;

// ===================================================================================

// ===================================================================================
// ExperimentStrategy: handles how dummies are provided per experiment
// ===================================================================================

enum class ExperimentStrategy {
    STANDARD,             // Pre-generated K dummy matrices (stored in DummyGenerator).
    PERMUTATION,          // Row permutations of a STORED base dummy matrix.
    PERMUTATION_SEEDED,  // Row permutations of a seed-derived base; nothing stored.
    SEEDED,              // On-the-fly seed-based independent dummies per experiment.

    // old names, kept for one release
    Standard [[deprecated("Use STANDARD")]] = STANDARD,
    Permutation [[deprecated("Use PERMUTATION")]] = PERMUTATION,
    PermutationSeeded [[deprecated("Use PERMUTATION_SEEDED")]] = PERMUTATION_SEEDED,
    Seeded [[deprecated("Use SEEDED")]] = SEEDED
};


// ===================================================================================
// ExperimentRunnerConfig: everything the runner needs per invocation
// ===================================================================================

/**
 * @brief Configuration for a single run() invocation.
 */
struct ExperimentRunnerConfig {

    // --- Experiment dimensions ---
    std::size_t K = 0;              // Number of random experiments.
    std::size_t num_dummies = 0;    // Number of dummy columns for this iteration.
    std::size_t T_stop = 0;         // Early stopping threshold.
    std::size_t p = 0;              // Number of original predictors (for phi_T_mat).

    // --- Strategy ---
    ExperimentStrategy strategy = ExperimentStrategy::STANDARD;

    // --- L-loop seed tag (for deterministic dummy regeneration) ---
    std::size_t seed_factor = 0;    ///< L-loop tag (l_tag) for block seed derivation.
                                    ///< 0 for the prefix-stable HCONCAT; the
                                    ///< L-iteration for STANDARD / SKIPL / SEEDED.

    // --- HCONCAT: number of previously written columns already on disk ---
    std::size_t existing_cols_on_disk = 0;  ///< For HCONCAT memmap: columns from prior L.

    // --- PERMUTATION_SEEDED: seed id of the shared base ---
    /** @brief Base id for the stateless permutation strategy: the base is
     *  re-derived as generate(num_dummies, permutation_base_id) and the per-k
     *  permutation engines are keyed mix_seed64(permutation_base_id, k) —
     *  matching the stored PERMUTATION path for the same id. */
    std::uint64_t permutation_base_id = 0;

    // --- Solver ---
    disp::TSolverType solver_type = disp::TSolverType::TLARS;
    disp::TSolverParams solver_params{};

    /** @brief Base for deterministic per-experiment tie-break seeds
     *  (< 0 = nondeterministic: the solvers are seeded from
     *  std::random_device, like the unseeded selector's dummies).
     *  Set from the user's selector seed; experiment k receives
     *  mix_seed64(tie_seed_base, k) so reproducible runs get reproducible
     *  tie-break shuffles in prune_tied_dummies. */
    long long tie_seed_base = -1;

    // --- Scaling ---
    /** @brief Internal column-scaling mode applied by each solver.
     *  L2 (default) preserves prior behaviour; ZSCORE makes solvers z-score
     *  their own columns (needed for augmented-EN consistency). */
    trex::tsolvers::ad::TSolverScalingMode scaling_mode = trex::tsolvers::ad::TSolverScalingMode::L2;

    /** @brief X and y were centered by the selector (the dummies always
     *  are): the solvers cap their active sets at n - 1, the rank of the
     *  centered design (TSolverOptions::precentered). */
    bool precentered = false;

    // --- Warm start ---
    bool use_warm_start = false;

    // --- Memory mapping ---
    bool use_memory_mapping = false;

    // --- Threads ---
    /** @brief Threads of the K-loop of the stored strategies (1: the
     *  experiments run in sequence). The selector passes 1 unless
     *  parallel_rnd_experiments is set; the runner caps the count at K. */
    int max_outer_threads = 1;

    /** @brief Budget of the solvers' own regions (TSolverOptions::n_threads);
     *  every solver pins Eigen's thread count to it for its own call and
     *  keeps its regions serial inside a parallel K-loop. */
    int max_inner_threads = 1;

    // --- General-Tikhonov penalty (TIKNET dispatch) ---
    /** @brief Non-owning pointer to the Tikhonov matrix K (nullptr = none).
     *  Set by TRexTikhonovSelector::build_runner_config(); forwarded verbatim
     *  into SolverConfig::tikhonov_K. Must outlive the run() call. */
    const Eigen::SparseMatrix<double>* tikhonov_K = nullptr;

    /** @brief tikhonov_K was checked by the selector; forwarded verbatim
     *  into SolverConfig::tikhonov_K_validated. */
    bool tikhonov_K_validated = false;

    // --- Diagnostics ---
    bool verbose = false;
    double eps = std::numeric_limits<double>::epsilon();

    // --- T-Rex+Screening beta collection ---
    /** @brief If true, also accumulate per-experiment beta sums and non-zero dummy betas.
     *  Used by TRexScreeningSelector for bootstrap and mean-coefficient computation.
     *  Only meaningful when T_stop == 1. */
    bool collect_screening_betas = false;
};


// ===================================================================================
// ExperimentResults: output of a run() invocation
// ===================================================================================

/**
 * @brief Streaming reduction of one experiment's beta path: everything the
 * aggregation consumes, extracted as soon as the solver finishes so the
 * O(steps^2) path itself can be freed. Peak path memory is therefore one
 * path per concurrently running experiment instead of all K.
 */
struct ExperimentSummary {

    /** @brief selected[t-1] = original-variable indices (< p) active at the
     *  first step where >= t dummies are included; empty when the path
     *  terminated before reaching t dummies (zero contribution — the
     *  conservative choice, see summarize_path()). */
    std::vector<std::vector<std::size_t>> selected;

    /** @brief Last-step original-variable coefficients (index, value), only
     *  filled when ExperimentRunnerConfig::collect_screening_betas is true. */
    std::vector<std::pair<std::size_t, double>> last_orig_betas;

    /** @brief Last-step non-zero dummy coefficients (index, value), sorted
     *  by index; only filled when collect_screening_betas is true. */
    std::vector<std::pair<std::size_t, double>> last_dummy_betas;
};


/** @brief Aggregated results from K random experiments. */
struct ExperimentResults {

    /** @brief Relative occurrence matrix (p × T_stop). */
    Eigen::MatrixXd phi_T_mat;

    /** @brief Phi vector = phi_T_mat.col(T_stop - 1). */
    Eigen::VectorXd Phi;

    /** @brief Sum of original-feature betas over K experiments (p × 1).
     *  Non-empty only when ExperimentRunnerConfig::collect_screening_betas is true. */
    Eigen::VectorXd beta_sums;

    /** @brief All non-zero dummy betas across K experiments.
     *  Non-empty only when ExperimentRunnerConfig::collect_screening_betas is true. */
    std::vector<double> dummy_betas;
};


// ===================================================================================
// ExperimentRunner
// ===================================================================================

class ExperimentRunner {
public:

    // ==========================================================================
    // Construction
    // ==========================================================================

    /**
     * @brief Construct an ExperimentRunner.
     *
     * @param X Non-owning reference to normalized design matrix.
     * @param y Non-owning reference to centered response vector.
     * @param dummy_gen DummyGenerator for creating / retrieving D matrices.
     * @param warm_start_mgr WarmStartManager for solver state persistence.
     * @param memmap_mgr Optional MemmapManager for memory-mapped D storage
     *                   (nullptr if not using memory mapping).
     */
    ExperimentRunner(Eigen::Map<Eigen::MatrixXd>& X,
                     Eigen::VectorXd& y,
                     dg::DummyGenerator& dummy_gen,
                     wsm::WarmStartManager& warm_start_mgr,
                     mm::MemmapManager* memmap_mgr = nullptr)
        : X_(X),
          y_(y),
          dummy_gen_(dummy_gen),
          warm_start_mgr_(warm_start_mgr),
          memmap_mgr_(memmap_mgr)
    {}


    // ==========================================================================
    // Main entry point
    // ==========================================================================

    /**
     * @brief Run K random experiments and aggregate results.
     *
     * @param cfg Configuration for this run.
     *
     * @return ExperimentResults containing phi_T_mat and Phi vector.
     */
    ExperimentResults run(const ExperimentRunnerConfig& cfg) {

        // The outcomes of an earlier call are released before this one runs
        last_records_.clear();

        // Initialize the checkpoint directory if serialized warm-starts are
        // requested (IN_MEMORY retention needs no disk space).
        if (cfg.use_warm_start
            && warm_start_mgr_.mode() == wsm::WarmStartMode::SERIALIZED) {
            warm_start_mgr_.initialize_temp_directory();
        }

        // Dispatch to strategy-specific runner. Each experiment's beta path
        // is reduced to an ExperimentSummary as soon as its solver finishes
        // (streaming aggregation) — the runners never hold K full paths.
        std::vector<ExperimentSummary> summaries;

        if (cfg.use_memory_mapping && memmap_mgr_ != nullptr) {
            // Memory-mapped path
            summaries = run_memory_mapped(cfg);
        } else {
            // In-memory path
            switch (cfg.strategy) {
                case ExperimentStrategy::STANDARD:
                    summaries = run_standard(cfg);
                    break;
                case ExperimentStrategy::PERMUTATION:
                    summaries = run_permutation(cfg);
                    break;
                case ExperimentStrategy::PERMUTATION_SEEDED:
                    summaries = run_permutation_seeded(cfg);
                    break;
                case ExperimentStrategy::SEEDED:
                    summaries = run_seeded(cfg);
                    break;
            }
        }

        // Merge the per-experiment summaries (k-order, deterministic)
        ExperimentResults results = aggregate_results(summaries, cfg);

        // Keep the outcomes of this call for the jackknife of the FDP estimate
        last_records_.resize(summaries.size());
        for (std::size_t k = 0; k < summaries.size(); ++k) {
            last_records_[k] = std::move(summaries[k].selected);
        }
        return results;
    }

    /**
     * @brief Hand out the outcomes of the K experiments of the last run() call.
     *
     * @details records[k][t - 1] lists the original variables active in experiment k when t dummies
     *          are included, for t up to the T_stop of that call. The runner keeps nothing afterwards.
     *
     * @return The records, empty when no call ran since the last hand-out.
     */
    fj::ExperimentRecords take_experiment_records() noexcept {
        fj::ExperimentRecords records = std::move(last_records_);
        last_records_.clear();
        return records;
    }


private:

    // ==========================================================================
    // Data reference members
    // ==========================================================================

    /** @brief Non-owning reference to normalized design matrix. */
    Eigen::Map<Eigen::MatrixXd>& X_;

    /** @brief Non-owning reference to centered response vector. */
    Eigen::VectorXd& y_;

    /** @brief DummyGenerator for creating / retrieving D matrices. */
    dg::DummyGenerator& dummy_gen_;

    /** @brief WarmStartManager for solver state persistence. */
    wsm::WarmStartManager& warm_start_mgr_;

    /** @brief Optional MemmapManager for memory-mapped D storage. */
    mm::MemmapManager* memmap_mgr_;

    /** @brief Outcomes of the K experiments of the last run() call, until they are handed out. */
    fj::ExperimentRecords last_records_;


    // ==========================================================================
    // In-memory strategies
    // ==========================================================================

    /**
     * @brief STANDARD/HCONCAT/SKIP: K pre-stored dummy matrices.
     *        Supports serial and parallel execution over K experiments.
     *
     * @param cfg ExperimentRunnerConfig with strategy = STANDARD/HCONCAT/SKIP.
     *
     * @return Vector of K experiment summaries (one per experiment; each
     *         beta path is reduced and freed inside its loop iteration, so
     *         at most max_outer_threads paths are alive at once).
     */
    std::vector<ExperimentSummary> run_standard(const ExperimentRunnerConfig& cfg) {

        // Validate that K dummies are stored
        if (!dummy_gen_.has_stored(cfg.K)) {
            throw std::logic_error(
                "T-Rex selector (experiment runner): the dummy generator does not hold the " +
                std::to_string(cfg.K) + " stored dummy matrices of the run."
            );
        }

        std::vector<ExperimentSummary> summaries(cfg.K);

        // One owner of the cores: the K-loop takes its team size from the
        // outer option (capped at K); inside the team every solver stays
        // serial (its regions test omp_in_parallel()), so no nested team
        // forms and no per-thread setting is written. With one thread the
        // region is inactive and the solvers' budget is live.
        const int outer_threads = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(std::max(1, cfg.max_outer_threads)),
                                  cfg.K));
        [[maybe_unused]] const bool do_parallel = (outer_threads > 1);

        // An exception may not leave an OpenMP structured block — even an
        // INACTIVE region (if(false), single thread): the runtime calls
        // std::terminate, killing the host process (observed from R).
        // Record the first error, drain the remaining iterations, and
        // throw it again after the region.
        region_error::RegionError first_error;

        #pragma omp parallel if(do_parallel) num_threads(outer_threads)
        {
            #pragma omp for schedule(dynamic)
            for (std::size_t k = 0; k < cfg.K; ++k) {
                if (first_error.raised()) { continue; }
                try {
                    summaries[k] = summarize_path(
                        run_single_experiment(k, dummy_gen_.get_stored(k), cfg),
                        cfg);
                } catch (...) {
                    first_error.capture();
                }
            }
        }

        first_error.rethrow();
        return summaries;
    }


    /**
     * @brief PERMUTATION: Sequential, base-permuted dummies.
     *
     * @param cfg ExperimentRunnerConfig with strategy = PERMUTATION.
     *
     * @return Vector of K experiment summaries (one per experiment).
     */
    std::vector<ExperimentSummary> run_permutation(const ExperimentRunnerConfig& cfg) {

        std::vector<ExperimentSummary> summaries(cfg.K);

        // Sequential by design; get_permuted() returns a fresh permuted
        // copy per k (base + one working copy alive at a time). The solvers
        // run with their budget cfg.max_inner_threads.
        for (std::size_t k = 0; k < cfg.K; ++k) {
            summaries[k] = run_with_temporary_dummies(
                k, cfg,
                [&]() { return dummy_gen_.get_permuted(k, cfg.num_dummies); });
        }

        return summaries;
    }


    /**
     * @brief SEEDED: Sequential, on-the-fly seed-based independent dummies.
     *
     * @param cfg ExperimentRunnerConfig with strategy = Seeded.
     *
     * @return Vector of K experiment summaries (one per experiment).
     */
    std::vector<ExperimentSummary> run_seeded(const ExperimentRunnerConfig& cfg) {

        std::vector<ExperimentSummary> summaries(cfg.K);

        // Sequential experiments; the solvers run with their budget
        // cfg.max_inner_threads. The draws are keyed on (k, L step) like
        // STANDARD's stored matrices.
        for (std::size_t k = 0; k < cfg.K; ++k) {
            summaries[k] = run_with_temporary_dummies(
                k, cfg,
                [&]() { return dummy_gen_.generate_seeded(cfg.num_dummies, k, cfg.seed_factor); });
        }

        return summaries;
    }


    /**
     * @brief PERMUTATION_SEEDED: seed-derived base + per-k row permutations.
     *
     * @details Statistically identical to PERMUTATION (same base id ⇒ bit-
     *          identical experiments), but stateless: the base is re-derived
     *          from cfg.permutation_base_id at every call instead of being
     *          stored in the DummyGenerator. generate() is prefix-stable under
     *          l_tag = 0, so re-derivation at any L/T step reproduces exactly
     *          the base an incremental stored build would hold. One transient
     *          base materialization per call, then K cheap permutations.
     *
     * @param cfg ExperimentRunnerConfig with strategy = PermutationSeeded.
     *
     * @return Vector of K experiment summaries (one per experiment).
     */
    std::vector<ExperimentSummary> run_permutation_seeded(
        const ExperimentRunnerConfig& cfg) {

        std::vector<ExperimentSummary> summaries(cfg.K);

        // Sequential experiments; the solvers run with their budget
        // cfg.max_inner_threads. Transient base for this step only, dropped
        // on return.
        const Eigen::MatrixXd base = dummy_gen_.generate(
            cfg.num_dummies,
            static_cast<std::size_t>(cfg.permutation_base_id));

        for (std::size_t k = 0; k < cfg.K; ++k) {
            summaries[k] = run_with_temporary_dummies(
                k, cfg,
                [&]() {
                    return dummy_gen_.permute_copy(base, k,
                                                  cfg.permutation_base_id);
                });
        }

        return summaries;
    }


    /**
     * @brief Run experiment k for strategies whose D_k is a per-call temporary
     *        (PERMUTATION, SEEDED), handling in-memory warm-start retention.
     *
     * @details When a retained solver exists for slot k, the (expensive)
     *          dummy generation is skipped entirely: the solver already holds
     *          a view of its D_k, whose buffer the WarmStartManager co-retains.
     *          Otherwise the dummies are produced via `make_dummies`, the
     *          experiment runs, and — if dispatch_for_experiment stored a fresh
     *          solver for this slot — the D_k buffer is moved into the manager
     *          so the solver's non-owning view stays valid across T-steps
     *          (moving an Eigen::MatrixXd transfers the heap buffer without
     *          changing its address).
     *
     * @param k            Experiment index.
     * @param cfg          Runner configuration.
     * @param make_dummies Callable producing the dummy matrix for slot k.
     *
     * @return Experiment summary (the solver's beta path is reduced and
     *         freed before returning).
     */
    template <typename MakeDummiesFn>
    ExperimentSummary run_with_temporary_dummies(std::size_t k,
                                              const ExperimentRunnerConfig& cfg,
                                              MakeDummiesFn&& make_dummies) {

        const bool in_memory =
            warm_start_mgr_.mode() == wsm::WarmStartMode::IN_MEMORY;

        if (cfg.use_warm_start && in_memory && warm_start_mgr_.has_solver(k)) {
            // Warm continuation — cfg.D is unused on this path.
            Eigen::MatrixXd D_unused(0, 0);
            return summarize_path(run_single_experiment(k, D_unused, cfg), cfg);
        }

        Eigen::MatrixXd D_k = make_dummies();
        ExperimentSummary summary =
            summarize_path(run_single_experiment(k, D_k, cfg), cfg);

        // dispatch_for_experiment retained a fresh solver iff has_solver(k) now
        // holds; co-retain D_k's buffer so the solver's view stays valid.
        if (cfg.use_warm_start && in_memory && warm_start_mgr_.has_solver(k)) {
            warm_start_mgr_.retain_dummies(k, std::move(D_k));
        }

        return summary;
    }


    // ==========================================================================
    // Memory-mapped path
    // ==========================================================================

    /**
     * @brief Run experiments using memory-mapped D files.
     *
     * @details Strategy determines whether D files are shared (sequential)
     *          or per-experiment (parallel).
     *
     * @param cfg ExperimentRunnerConfig with use_memory_mapping = true.
     *
     * @return Vector of K experiment summaries (one per experiment).
     */
    std::vector<ExperimentSummary> run_memory_mapped(const ExperimentRunnerConfig& cfg) {

        if (!memmap_mgr_->is_initialized()) {
            throw std::logic_error(
                "T-Rex selector (experiment runner): the memory-mapped dummy files are not initialized.");
        }

        std::vector<ExperimentSummary> summaries(cfg.K);

        // Parallel only over per-experiment files (a shared file is written
        // in sequence); the team size is the outer option capped at K, and
        // the solvers stay serial inside the team (see run_standard).
        const bool shared = (memmap_mgr_->num_files() == 1);
        const int outer_threads = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(std::max(1, cfg.max_outer_threads)),
                                  cfg.K));
        [[maybe_unused]] const bool do_parallel = !shared && (outer_threads > 1);

        // Same OpenMP exception discipline as run_standard: record, drain,
        // throw again after the region (an escaping exception terminates).
        region_error::RegionError first_error;

        #pragma omp parallel if(do_parallel) num_threads(outer_threads)
        {
            #pragma omp for schedule(dynamic)
            for (std::size_t k = 0; k < cfg.K; ++k) {
                if (first_error.raised()) { continue; }
                try {
                // Get memory-mapped D region for experiment k
                auto D_map = memmap_mgr_->get_D_map(k, cfg.num_dummies);

                // Write dummies into the memory-mapped region
                write_dummies_to_map(k, cfg, D_map);

                // Create y map
                Eigen::Map<Eigen::VectorXd> y_map(y_.data(), y_.size());

                // Build SolverConfig, dispatch, and reduce the path
                summaries[k] = summarize_path(
                    dispatch_for_experiment(k, X_, D_map, y_map, cfg), cfg);

                // Flush this experiment's dirty dummy pages to the backing
                // file and drop their residency — otherwise the K written D
                // regions stay resident for the whole selector run (K * n *
                // num_dummies * 8 B; a jetsam kill at large scale). Later
                // T-steps refault the data from disk.
                memmap_mgr_->release_residency(k);
                } catch (...) {
                    first_error.capture();
                }
            }
        }

        first_error.rethrow();
        return summaries;
    }


    // ==========================================================================
    // Single experiment dispatch
    // ==========================================================================

    /**
     * @brief Run a single in-memory experiment: build SolverConfig and dispatch.
     *
     * @param k Experiment index.
     * @param D_k Dummy matrix for this experiment (n × num_dummies).
     * @param cfg Runner configuration.
     *
     * @return Sparse beta path.
     */
    disp::SparseBetaPath run_single_experiment(
        std::size_t k,
        const Eigen::MatrixXd& D_k,
        const ExperimentRunnerConfig& cfg) {

        // Create Eigen::Maps for the solver
        Eigen::Map<Eigen::MatrixXd> D_map(
                const_cast<double*>(D_k.data()),
                D_k.rows(), D_k.cols());

        Eigen::Map<Eigen::VectorXd> y_map(y_.data(), y_.size());

        return dispatch_for_experiment(k, X_, D_map, y_map, cfg);
    }


    /**
     * @brief Build SolverConfig and call dispatch_by_type for experiment k.
     *
     * @details Warm-start wiring (active only when cfg.use_warm_start):
     *          - IN_MEMORY mode: if a solver is retained for slot k, it is
     *            resumed via SolverConfig::warm_solver; otherwise the freshly
     *            constructed solver is captured through
     *            SolverConfig::retain_sink and stored for the next T-step.
     *          - SERIALIZED mode: the deterministic checkpoint path is passed
     *            as SolverConfig::solver_file (dispatch_solver loads from it
     *            when a saved state is registered, and always re-saves); after
     *            the run the path is registered so has_solver(k) reports a
     *            resumable state.
     *
     * @param k Experiment index.
     * @param X Map of the original design matrix (n × p).
     * @param D Map of the dummy matrix for this experiment (n × num_dummies).
     * @param y Map of the response vector (n).
     * @param cfg Runner configuration.
     *
     * @return Sparse beta path from the solver.
     */
    disp::SparseBetaPath dispatch_for_experiment(
        std::size_t k,
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::MatrixXd>& D,
        Eigen::Map<Eigen::VectorXd>& y,
        const ExperimentRunnerConfig& cfg) {

        const bool warm_available =
            cfg.use_warm_start && warm_start_mgr_.has_solver(k);

        disp::SolverConfig solver_cfg{
            .X = X,
            .D = D,
            .y = y,
            .normalize = false,
            .intercept = false,
            .precentered = cfg.precentered,
            .verbose = false,
            .scaling_mode = cfg.scaling_mode,
            .T_stop = cfg.T_stop,
            .early_stop = true,
            .use_warm_start = warm_available,
            .solver_file = {},
            .hyperparams = cfg.solver_params,
            // Per-experiment deterministic tie-break seed (user-seeded runs);
            // -1 (unseeded selector) seeds the solver from random_device.
            .tie_seed = (cfg.tie_seed_base >= 0)
                ? static_cast<long long>(
                      trex::utils::datageneration::dummygen::mix_seed64(
                          static_cast<std::uint64_t>(cfg.tie_seed_base), k)
                      & 0x7FFFFFFFULL)
                : -1LL,
            // The inner split of the cores is the solver's budget; inside a
            // parallel K-loop the solver's regions stay serial anyway.
            .n_threads = cfg.max_inner_threads,
            .tikhonov_K = cfg.tikhonov_K,
            .tikhonov_K_validated = cfg.tikhonov_K_validated
        };

        std::unique_ptr<trex::tsolvers::ad::TSolverBase> retained;
        if (cfg.use_warm_start) {
            if (warm_start_mgr_.mode() == wsm::WarmStartMode::IN_MEMORY) {
                if (warm_available) {
                    solver_cfg.warm_solver = warm_start_mgr_.get_solver(k);
                } else {
                    solver_cfg.retain_sink = &retained;
                }
            } else {  // SERIALIZED
                solver_cfg.solver_file = warm_start_mgr_.planned_solver_file(k);
            }
        }

        disp::SparseBetaPath path = dispatch_by_type(cfg.solver_type, solver_cfg);

        // Register the produced warm-start state (per-slot writes; safe for
        // distinct k inside the OpenMP loops — vectors are pre-allocated).
        if (retained) {
            warm_start_mgr_.store_solver(k, std::move(retained));
        }
        if (cfg.use_warm_start
            && warm_start_mgr_.mode() == wsm::WarmStartMode::SERIALIZED
            && !solver_cfg.solver_file.empty()) {
            warm_start_mgr_.register_solver_file(k);
        }

        return path;
    }


    // ==========================================================================
    // Memory-mapped dummy writing
    // ==========================================================================

    /**
     * @brief Generate dummies directly into a memory-mapped D region.
     *
     * @details All strategies write directly into D_map without intermediate
     *          RAM allocation.
     *
     *  Standard (incl. SKIP):
     *    Generates all num_dummies columns from scratch into D_map.
     *    Seed derivation mirrors generate_and_store() via seed_factor.
     *
     *  HCONCAT (Standard with existing_cols_on_disk > 0):
     *    The first `existing_cols_on_disk` columns are already on disk
     *    from the prior L-loop iteration.  Only the new rightmost columns
     *    are generated via expand_into().
     *
     *  Permutation:
     *    Row-permutes the base dummy matrix directly into D_map.
     *    Requires one base matrix in RAM.
     *
     *  Direct:
     *    Generates from seed directly into D_map.
     *
     * @param k     Experiment index.
     * @param cfg   Runner configuration.
     * @param D_map Map over the memory-mapped D region for experiment k.
     */
    void write_dummies_to_map(std::size_t k,
                           const ExperimentRunnerConfig& cfg,
                           Eigen::Map<Eigen::MatrixXd>& D_map
    ) {

        // Everything already on disk (T-loop steps after the L-loop wrote
        // the full width): dummy generation is deterministic per (k, L), so
        // rewriting would re-dirty the whole region for identical content.
        if (cfg.existing_cols_on_disk >= cfg.num_dummies) { return; }

        switch (cfg.strategy) {
            case ExperimentStrategy::STANDARD: {
                if (cfg.existing_cols_on_disk > 0) {
                    // HCONCAT: expand — only write new rightmost columns.
                    // Seeded under the same per-experiment base with global
                    // column offsets (prefix-stable, collision-free).
                    dummy_gen_.expand_into(
                        D_map,
                        cfg.existing_cols_on_disk,
                        k
                    );
                } else {
                    // Full generation (Standard / SKIP / HCONCAT re-derivation;
                    // for HCONCAT cfg.seed_factor is 0, which reproduces the
                    // incrementally expanded matrix bit-exactly)
                    dummy_gen_.generate_into(D_map,
                                            k,
                                            cfg.seed_factor);
                }
                break;
            }

            case ExperimentStrategy::PERMUTATION: {
                dummy_gen_.permute_into(D_map, k, cfg.num_dummies);
                break;
            }

            case ExperimentStrategy::PERMUTATION_SEEDED: {
                // Stateless: re-derive the base (prefix-stable), permute into
                // the map. Regenerated per k — the shared-file mmap layout for
                // permutation strategies is sequential anyway.
                const Eigen::MatrixXd base = dummy_gen_.generate(
                    cfg.num_dummies,
                    static_cast<std::size_t>(cfg.permutation_base_id));
                dummy_gen_.permute_copy_into(base, D_map, k,
                                           cfg.permutation_base_id);
                break;
            }

            case ExperimentStrategy::SEEDED: {
                dummy_gen_.generate_seeded_into(D_map, k, cfg.seed_factor);
                break;
            }

        }
    }


    // ==========================================================================
    // Result aggregation (streaming)
    // ==========================================================================

    /**
     * @brief Reduce one experiment's sparse beta path to the data the
     * aggregation consumes — called as soon as the solver finishes so the
     * O(steps^2) path is freed inside the experiment loop.
     *
     * @details For each T from 1...T_stop: find the first step where at
     *          least T dummies are active and record which original
     *          predictors (j < p) have nonzero coefficients at that step.
     *          When cfg.collect_screening_betas is set, the last step's
     *          coefficients are captured as well (T-Rex+Screening).
     *
     * @param bp Sparse beta path from the solver (consumed by value).
     * @param cfg Runner configuration (for p, T_stop, eps).
     *
     * @return ExperimentSummary for deterministic k-order merging.
     */
    ExperimentSummary summarize_path(disp::SparseBetaPath bp,
                                    const ExperimentRunnerConfig& cfg) const {

        const std::size_t p = cfg.p;
        const std::size_t T_stop = cfg.T_stop;

        ExperimentSummary summary;
        summary.selected.resize(T_stop);

        const std::size_t num_steps = bp.steps.size();
        if (num_steps == 0) { return summary; }

        // Count dummies included at each step (support scan only; the
        // eps filter matches the former dense |coefficient| threshold)
        std::vector<int> dummy_count(num_steps, 0);
        for (std::size_t step = 0; step < num_steps; ++step) {
            const auto& st = bp.steps[step];
            for (std::size_t e = 0; e < st.idx.size(); ++e) {
                if (st.idx[e] >= p && std::abs(st.val[e]) > cfg.eps) {
                    ++dummy_count[step];
                }
            }
        }

        // For each T from 1 to T_stop
        for (std::size_t t = 1; t <= T_stop; ++t) {
            // Note: R uses strict equality (== t), we use >= t for
            // robustness (greedy solvers can admit several dummies in one
            // step, skipping the exact count).
            //
            // Deliberate difference to R when NO step reaches t dummies
            // (solver terminated early): R falls back to the LAST path
            // column with a warning, inflating Phi with whatever was
            // active at termination; we skip the experiment for this t
            // (empty selection = zero contribution), which biases Phi
            // downward and is the conservative choice.
            std::size_t step_idx = 0;
            bool found = false;
            for (std::size_t s = 0; s < num_steps; ++s) {
                if (static_cast<std::size_t>(dummy_count[s]) >= t) {
                    step_idx = s;
                    found = true;
                    break;
                }
            }
            if (!found) { continue; }

            // Record original predictors with nonzero coefficients
            const auto& st = bp.steps[step_idx];
            for (std::size_t e = 0; e < st.idx.size(); ++e) {
                if (st.idx[e] < p && std::abs(st.val[e]) > cfg.eps) {
                    summary.selected[t - 1].push_back(st.idx[e]);
                }
            }
        }

        // --- Optional T-Rex+Screening beta collection (last path step) ---
        if (cfg.collect_screening_betas) {
            const auto& last = bp.steps.back();
            for (std::size_t e = 0; e < last.idx.size(); ++e) {
                if (last.idx[e] < p) {
                    summary.last_orig_betas.emplace_back(last.idx[e],
                                                         last.val[e]);
                } else if (std::abs(last.val[e]) > cfg.eps) {
                    summary.last_dummy_betas.emplace_back(last.idx[e],
                                                          last.val[e]);
                }
            }
            // Ascending index order (matching the former dense row scan)
            std::sort(summary.last_dummy_betas.begin(),
                      summary.last_dummy_betas.end());
        }

        return summary;
    }


    /**
     * @brief Merge the K experiment summaries into the final results.
     *
     * @details Votes are accumulated as exact counts (+1.0 per experiment,
     *          exact in double) and divided by K ONCE at the end, so every
     *          entry is the correctly rounded value of m / K -- the same
     *          number R's rowMeans() produces. Accumulating 1/K per vote
     *          instead leaves a rounding residue (15 x 0.05 = 0.75 + 1 ulp),
     *          and because the voting grid lives on the same 1/K lattice
     *          (create_voting_grid), that residue decided the strict `Phi > v`
     *          comparison at the ties the lattice makes routine: the classical
     *          runner selected at exact ties, the GVS K-loop (and R) did not
     *          (the Tikhonov-vs-GVS L-loop divergence).
     *
     * @param summaries Vector of K experiment summaries.
     * @param cfg Runner configuration (for p, T_stop, K).
     *
     * @return ExperimentResults with phi_T_mat (p × T_stop) and Phi.
     */
    ExperimentResults aggregate_results(
        const std::vector<ExperimentSummary>& summaries,
        const ExperimentRunnerConfig& cfg
    ) const {

        const std::size_t p = cfg.p;
        const std::size_t T_stop = cfg.T_stop;

        Eigen::MatrixXd phi_T_mat = Eigen::MatrixXd::Zero(
            static_cast<Eigen::Index>(p),
            static_cast<Eigen::Index>(T_stop)
        );

        for (std::size_t k = 0; k < cfg.K; ++k) {
            const ExperimentSummary& summary = summaries[k];
            for (std::size_t t = 0; t < summary.selected.size(); ++t) {
                for (std::size_t j : summary.selected[t]) {
                    phi_T_mat(static_cast<Eigen::Index>(j),
                              static_cast<Eigen::Index>(t)) += 1.0;
                }
            }
        }
        phi_T_mat /= static_cast<double>(cfg.K);

        ExperimentResults results;
        results.phi_T_mat = std::move(phi_T_mat);
        results.Phi = results.phi_T_mat.col(static_cast<Eigen::Index>(T_stop - 1));

        // --- Optional T-Rex+Screening beta collection ---
        if (cfg.collect_screening_betas) {
            Eigen::VectorXd b_sums =
                Eigen::VectorXd::Zero(static_cast<Eigen::Index>(p));
            std::vector<double> d_betas;

            for (std::size_t k = 0; k < cfg.K; ++k) {
                for (const auto& [idx, v] : summaries[k].last_orig_betas) {
                    b_sums(static_cast<Eigen::Index>(idx)) += v;
                }
                for (const auto& [idx, v] : summaries[k].last_dummy_betas) {
                    d_betas.push_back(v);
                }
            }

            results.beta_sums   = std::move(b_sums);
            results.dummy_betas = std::move(d_betas);
        }

        return results;
    }
// -------------------------------------------------------------------------
}; /* End of class ExperimentRunner */

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::utils::experiment_runner */
// ===================================================================================
#endif /* End of TREX_TREX_SELECTOR_METHODS_UTILS_EXPERIMENT_RUNNER_HPP */
