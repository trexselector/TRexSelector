// =========================================================================================
// rcpp_trex_selector.cpp - Rcpp bindings for core TRexSelector class.
// =========================================================================================

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "rcpp_mem_holders.h"
#include "rcpp_option_strings.h"
#include "rcpp_trex_warnings.h"
#include "rcpp_checked_numbers.h"
#include "rcpp_trex_selector.h"

// std includes
#include <unordered_map>
#include <cstring>
#include <string>

// project trex includes
#include <trex_selector_methods/ad/trex_utils/trex_solver_dispatch.hpp>

// project utils includes
#include <utils/memmap/memory_mapped_matrix.hpp>
#include <utils/datageneration/utils_dummygen.hpp>

// =========================================================================================

// Namespace convenience
using namespace Rcpp;
using namespace trex::trex_selector_methods::ad::trex_core;
using trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType;

// =========================================================================================

/**
 * @brief Fills the base part of a control from an R list: the fields of trex_control(), such as
 *        the target, the L-loop strategy, the solver type, the threads, the solver
 *        hyperparameters, the seed and the output.
 *
 * @details The control of every method carries these fields behind its own. A field that is
 *  missing from the list keeps the value of `params`, so a method keeps its own defaults.
 *
 * @param control List of parameters passed from R.
 * @param params  The control whose base part is filled.
 * @param own     Fields that belong to the method in its list (lambda2, tenet_aug_use_lars) and
 *                are not read into the base part.
 */
void fill_base_fields(const Rcpp::List& control, TRexControl& params, std::initializer_list<const char*> own) {
    auto has = [&](const char* name) {
        for (const char* o : own) {
            if (std::strcmp(name, o) == 0) {
                return false;
            }
        }
        return control.containsElementNamed(name);
    };

    // Target, seed and output
    if (has("tFDR")) {
        params.tFDR = Rcpp::as<double>(control["tFDR"]);
    }
    if (has("seed")) {
        params.seed = Rcpp::as<int>(control["seed"]);
    }
    if (has("verbose")) {
        params.verbose = Rcpp::as<bool>(control["verbose"]);
    }

    // Experiment Configuration
    // The counts are checked before the conversion: a negative value or NA has no unsigned value
    if (has("K")) {
        params.K = trex_r::checked_count(Rcpp::as<double>(control["K"]), "trex_control: K");
    }
    if (has("max_dummy_multiplier")) {
        params.max_dummy_multiplier =
            trex_r::checked_count(Rcpp::as<double>(control["max_dummy_multiplier"]),
                                  "trex_control: max_dummy_multiplier");
    }
    if (has("use_max_T_stop")) {
        params.use_max_T_stop = control["use_max_T_stop"];
    }
    if (has("opt_thresh")) {
        params.opt_thresh = control["opt_thresh"];
    }

    // L-Loop Strategy
    if (has("lloop_strategy")) {
        const std::string strategy_written = Rcpp::as<std::string>(control["lloop_strategy"]);
        std::string strategy = trex_r::option_upper(strategy_written);
        if (strategy == "SKIPL") {
            params.lloop_strategy = LLoopStrategy::SKIPL;
        } else if (strategy == "STANDARD") {
            params.lloop_strategy = LLoopStrategy::STANDARD;
        } else if (strategy == "HCONCAT") {
            params.lloop_strategy = LLoopStrategy::HCONCAT;
        } else if (strategy == "PERMUTATION") {
            params.lloop_strategy = LLoopStrategy::PERMUTATION;
        } else if (strategy == "PERMUTATION_SEEDED") {
            params.lloop_strategy = LLoopStrategy::PERMUTATION_SEEDED;
        } else if (strategy == "SEEDED") {
            params.lloop_strategy = LLoopStrategy::SEEDED;
        } else {
            Rcpp::stop(trex_r::option_text(
                "trex_control", "lloop_strategy",
                R"("SKIPL", "STANDARD", "HCONCAT", "PERMUTATION", "PERMUTATION_SEEDED", "SEEDED")", strategy_written));
        }
    }

    // Working-design convention: L2 (default) / ZSCORE center and
    // scale inside the selector; NONE takes X and y as supplied.
    if (has("scaling_mode")) {
        namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
        const std::string mode_written = Rcpp::as<std::string>(control["scaling_mode"]);
        std::string mode = trex_r::option_upper(mode_written);
        if (mode == "L2") {
            params.scaling_mode = dn::ScalingMode::L2;
        } else if (mode == "ZSCORE") {
            params.scaling_mode = dn::ScalingMode::ZSCORE;
        } else if (mode == "NONE") {
            params.scaling_mode = dn::ScalingMode::NONE;
        } else {
            Rcpp::stop(trex_r::option_text("trex_control", "scaling_mode",
                                           R"("L2", "ZSCORE", "NONE")", mode_written));
        }
    }
    // Under NONE: the caller centered X and y (TRexControl::precentered)
    if (has("precentered")) {
        params.precentered = Rcpp::as<bool>(control["precentered"]);
    }

    // T-Loop Early Stopping; NULL leaves the core's solver rule in charge
    if (has("tloop_stagnation_stop") &&
        !Rf_isNull(control["tloop_stagnation_stop"])) {
        params.tloop_stagnation_stop = Rcpp::as<bool>(control["tloop_stagnation_stop"]);
    }
    if (has("tloop_max_stagnant_steps")) {
        params.tloop_max_stagnant_steps = trex_r::checked_count(
            Rcpp::as<double>(control["tloop_max_stagnant_steps"]), "trex_control: tloop_max_stagnant_steps");
    }

    // Threads: the K-loop team and the solvers' budget (a value below 1 is
    // refused by the selector constructor)
    if (has("parallel_rnd_experiments")) {
        params.parallel_rnd_experiments = control["parallel_rnd_experiments"];
    }
    if (has("max_outer_threads")) {
        params.max_outer_threads = Rcpp::as<int>(control["max_outer_threads"]);
    }
    if (has("max_inner_threads")) {
        params.max_inner_threads = Rcpp::as<int>(control["max_inner_threads"]);
    }
    if (has("use_memory_mapping")) {
        params.use_memory_mapping = control["use_memory_mapping"];
    }

    // Solver Type mapping
    if (has("solver_type")) {
        const std::string solver_written = Rcpp::as<std::string>(control["solver_type"]);
        std::string solver = trex_r::option_upper(solver_written);

        static const std::unordered_map<std::string, TSolverType> solver_map = {
            {"TLARS",      TSolverType::TLARS},
            {"TLASSO",     TSolverType::TLASSO},
            {"TENET",      TSolverType::TENET},
            {"TSTEPWISE",  TSolverType::TSTEPWISE},
            {"TSTAGEWISE", TSolverType::TSTAGEWISE},
            {"TOMP",       TSolverType::TOMP},
            {"TGP",        TSolverType::TGP},
            {"TACGP",      TSolverType::TACGP},
            {"TMP",        TSolverType::TMP},
            {"TNCGMP",     TSolverType::TNCGMP},
            {"TOOLS",     TSolverType::TOOLS},
            {"TAFS",      TSolverType::TAFS},
            {"TENET_AUG", TSolverType::TENET_AUG},
            // IEN family: names of T-Rex+GVS, accepted so the full enum
            // vocabulary parses (gvs_type = "IEN" + this solver field).
            // The constructors of the other selectors refuse them.
            {"TIENET",    TSolverType::TIENET},
            {"TIENET_AUG", TSolverType::TIENET_AUG},
            // Tikhonov family: needs a penalty matrix K, dispatchable only
            // inside TRexTikhonovSelector (same gate).
            {"TIKNET",    TSolverType::TIKNET}
        };

        auto it = solver_map.find(solver);
        if (it != solver_map.end()) {
            params.solver_type = it->second;
        } else {
            Rcpp::stop(trex_r::option_text(
                "trex_control", "solver_type",
                R"("TLARS", "TLASSO", "TENET", "TSTEPWISE", "TSTAGEWISE", "TOMP", "TGP", "TACGP", "TMP", )"
                R"("TNCGMP", "TOOLS", "TAFS", "TENET_AUG", "TIENET", "TIENET_AUG", "TIKNET")", solver_written));
        }
    }

    // Hyperparameters
    if (has("lambda2")) {
        params.solver_params.lambda2 = control["lambda2"];
    }
    if (has("rho_afs")) {
        params.solver_params.rho_afs = control["rho_afs"];
    }
    if (has("ncgmp_variant")) {
        params.solver_params.ncgmp_variant = control["ncgmp_variant"];
    }
    if (has("tol")) {
        params.solver_params.tol = control["tol"];
    }
    if (has("exch_tie_alpha")) {
        params.solver_params.exch_tie_alpha = control["exch_tie_alpha"];
    }
    if (has("exch_tie_floor")) {
        params.solver_params.exch_tie_floor = control["exch_tie_floor"];
    }
    if (has("tenet_aug_use_lars")) {
        params.solver_params.tenet_aug_use_lars =
            Rcpp::as<bool>(control["tenet_aug_use_lars"]);
    }

    // Dummy variable distribution
    if (has("dummy_distribution")) {
        using namespace trex::utils::datageneration::dummygen;
        Rcpp::List dd = control["dummy_distribution"];
        check_control_fields(dd, {"type", "a", "df", "location", "scale", "b", "c", "dim", "s", "p1",
            "p2"}, "trex_dummy_distribution");
        const std::string type_str_written = Rcpp::as<std::string>(dd["type"]);
        std::string type_str = trex_r::option_upper(type_str_written);

        if (type_str == "NORMAL") {
            params.dummy_distribution = DummyDistribution::normal();
        } else if (type_str == "UNIFORM") {
            double a = dd.containsElementNamed("a") ?
                            (double)dd["a"] : std::sqrt(3.0);
            params.dummy_distribution = DummyDistribution::uniform(a);
        } else if (type_str == "RADEMACHER") {
            params.dummy_distribution = DummyDistribution::rademacher();
        } else if (type_str == "STUDENT_T") {
            double df = dd.containsElementNamed("df") ?
                            (double)dd["df"] : 5.0;
            params.dummy_distribution = DummyDistribution::student_t(df);
        } else if (type_str == "LAPLACE") {
            double loc   = dd.containsElementNamed("location") ?
                            (double)dd["location"] : 0.0;
            double scale = dd.containsElementNamed("scale")    ?
                            (double)dd["scale"]    : 1.0 / std::sqrt(2.0);
            params.dummy_distribution = DummyDistribution::laplace(loc, scale);
        } else if (type_str == "GUMBEL") {
            double loc   = dd.containsElementNamed("location") ?
                            (double)dd["location"] : 0.0;
            double scale = dd.containsElementNamed("scale")    ?
                            (double)dd["scale"]    : 1.0;
            params.dummy_distribution = DummyDistribution::gumbel(loc, scale);
        } else if (type_str == "TRIANGLE") {
            double a = dd.containsElementNamed("a") ? (double)dd["a"] : -std::sqrt(6.0);
            double b = dd.containsElementNamed("b") ? (double)dd["b"] : 0.0;
            double c = dd.containsElementNamed("c") ? (double)dd["c"] : std::sqrt(6.0);
            params.dummy_distribution = DummyDistribution::triangle(a, b, c);
        } else if (type_str == "UNIFORM_SPHERE") {
            int dim = dd.containsElementNamed("dim") ? (int)dd["dim"] : 3;
            params.dummy_distribution = DummyDistribution::uniform_sphere(dim);
        } else if (type_str == "MAMMEN") {
            // the two probabilities keep the defaults of the core unless given
            const DummyDistribution def = DummyDistribution::mammen();
            double p1 = dd.containsElementNamed("p1") ? (double)dd["p1"] : def.mammen_param_p1;
            double p2 = dd.containsElementNamed("p2") ? (double)dd["p2"] : def.mammen_param_p2;
            params.dummy_distribution = DummyDistribution::mammen(p1, p2);
        } else if (type_str == "CONSTRAINED_SPARSE_RADEMACHER") {
            // the default of s is the one of the core
            params.dummy_distribution = dd.containsElementNamed("s")
                ? DummyDistribution::constrained_sparse_rademacher((double)dd["s"])
                : DummyDistribution::constrained_sparse_rademacher();
        } else if (type_str == "LOGISTIC") {
            double loc   = dd.containsElementNamed("location") ?
                            (double)dd["location"] : 0.0;
            double scale = dd.containsElementNamed("scale")    ?
                            (double)dd["scale"]    : std::sqrt(3.0) / std::numbers::pi;
            params.dummy_distribution = DummyDistribution::logistic(loc, scale);
        } else {
            Rcpp::stop(trex_r::option_text(
                "trex_dummy_distribution", "type",
                R"("NORMAL", "UNIFORM", "RADEMACHER", "STUDENT_T", "LAPLACE", "GUMBEL", "TRIANGLE", )"
                R"("UNIFORM_SPHERE", "MAMMEN", "CONSTRAINED_SPARSE_RADEMACHER", "LOGISTIC")", type_str_written));
        }
    }

    // The thread options are resolved by the selector constructor
}

/**
 * @brief Parses the list of trex_control() into a TRexControl.
 */
TRexControl parse_control_parameter(const Rcpp::List& control) {
    TRexControl params;
    check_control_fields(control, {}, "trex_control", true);
    fill_base_fields(control, params, {});
    return params;
}


//' @noRd
// [[Rcpp::export]]
XPtr<RTRexSelector> trex_selector_create(
    Rcpp::NumericMatrix X,
    Rcpp::NumericVector y,
    const Rcpp::List& control_list
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::MatrixXd> X_map(X.begin(), X.nrow(), X.ncol());
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        TRexControl control = parse_control_parameter(control_list);
        // The prot slot pins X and y until the finalizer has run: the selector's
        // destructor writes the de-normalized X back through the stored map, so
        // the R buffers must survive it (GC finalizer order is unspecified).
        return writer_xptr<RTRexSelector>(new RTRexSelector(X_map, y_map, control), Rcpp::List::create(X, y));
    });
}


//' @title Create TRexSelector from mmap
//'
//' @param X_ptr Pointer to MemoryMappedMatrix (n × p).
//' @param y Response vector (n).
//' @param control List of control parameters (see details).
//'
//' @noRd
// [[Rcpp::export]]
XPtr<RTRexSelector> trex_selector_mmap_create(
    XPtr<trex::utils::memmap::MemoryMappedMatrix<double>> X_ptr, // NOLINT (performance-unnecessary-value-param)
    Rcpp::NumericVector y,
    const Rcpp::List& control_list
) {
    return trex_r::with_library_warnings([&]() {
        Eigen::Map<Eigen::VectorXd> y_map(y.begin(), y.size());
        TRexControl control = parse_control_parameter(control_list);
        // Pin the mmap holder and y until the finalizer has run (see above).
        return writer_xptr<RTRexSelector>(new RTRexSelector(mapped_design_for(*X_ptr, control), y_map, control),
                                          Rcpp::List::create(hold_mmap(X_ptr), y));
    });
}


//' @title Run TRexSelector
//'
//' @param r_ptr Pointer to RTRexSelector instance.
//'
//' @noRd
// [[Rcpp::export]]
void trex_selector_select(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    trex_r::with_library_warnings([&]() {
        r_ptr->select();
    });
}

//' @title Give X back before select()
//'
//' @details Undoes the in-place normalization applied at construction and
//'   releases the buffer claim (idempotent; a no-op after select()). A
//'   restored selector cannot run: select() then errors.
//' @noRd
// [[Rcpp::export]]
void trex_selector_restore(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    r_ptr->restore();
}


// =========================================================================================
// Getters
// =========================================================================================

//' @title Get Selected Variables
//'
//' @param r_ptr Pointer to RTRexSelector instance.
//'
//' @noRd
// [[Rcpp::export]]
LogicalVector trex_selector_get_selected_var(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    auto var = r_ptr->get_selected_var();
    LogicalVector res(static_cast<int>(var.size()));
    for (Eigen::Index i = 0; i < var.size(); ++i) {
        res[static_cast<int>(i)] = static_cast<bool>(var[i]);
    }
    return res;
}


//' @title Get Selected Indices
//'
//' @param r_ptr Pointer to RTRexSelector instance.
//'
//' @noRd
// [[Rcpp::export]]
IntegerVector trex_selector_get_selected_indices(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    auto indices = r_ptr->get_selected_indices();
    IntegerVector res(static_cast<int>(indices.size()));
    for(size_t i = 0; i < indices.size(); ++i) {
        // 1-based indexing for R
        res[static_cast<int>(i)] = static_cast<int>(indices[i] + 1);
    }
    return res;
}


//' @title Get Voting Threshold
//' @noRd
// [[Rcpp::export]]
double trex_selector_get_voting_threshold(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return r_ptr->get_v_thresh();
}


//' @title Whether select() can still run
//' @noRd
// [[Rcpp::export]]
bool trex_selector_can_select(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return r_ptr->get()->can_select();
}


//' @title Get Stopping Time T
//' @noRd
// [[Rcpp::export]]
int trex_selector_get_t_stop(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return static_cast<int>(r_ptr->get_T_stop());
}


//' @title Get the stopping time T* of the selection
//' @noRd
// [[Rcpp::export]]
int trex_selector_get_t_star(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return static_cast<int>(r_ptr->get_T_star());
}


//' @title Get Dummy Multiplier L
//' @noRd
// [[Rcpp::export]]
int trex_selector_get_dummy_multiplier_l(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return static_cast<int>(r_ptr->get_dummy_multiplier_L());
}

//' @title Get Voting Grid
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd trex_selector_get_voting_grid(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return r_ptr->get_voting_grid();
}


//' @title Get FDP Hat Matrix
//' @noRd
// [[Rcpp::export]]
Rcpp::NumericMatrix trex_selector_get_fdp_hat_mat(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    // Wrapped once from the const reference (a by-value return would copy
    // the T_stop x p matrix twice).
    return Rcpp::wrap(r_ptr->get_FDP_hat_mat());
}


//' @title Get Phi Matrix
//' @noRd
// [[Rcpp::export]]
Rcpp::NumericMatrix trex_selector_get_phi_mat(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    // Wrapped once from the const reference (a by-value return would copy
    // the T_stop x p matrix twice).
    return Rcpp::wrap(r_ptr->get_Phi_mat());
}


//' @title Get R Matrix
//' @noRd
// [[Rcpp::export]]
Rcpp::NumericMatrix trex_selector_get_r_mat(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    // Wrapped once from the const reference (a by-value return would copy
    // the T_stop x p matrix twice).
    return Rcpp::wrap(r_ptr->get_R_mat());
}


//' @title Get Phi Prime
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd trex_selector_get_phi_prime(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return r_ptr->get_Phi_prime();
}


//' @title Get the mean of the FDP estimate of the selection over the K random experiments
//' @noRd
// [[Rcpp::export]]
double trex_selector_get_mean_fdp_hat(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return r_ptr->get_mean_FDP_hat();
}


//' @title Get the standard error of the FDP estimate of the selection over the K random experiments
//' @noRd
// [[Rcpp::export]]
double trex_selector_get_sd_fdp_hat(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return r_ptr->get_sd_FDP_hat();
}


//' @title Get X Means
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd trex_selector_get_x_means(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return r_ptr->get_X_means();
}


//' @title Get X L2 Norms
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd trex_selector_get_x_l2_norms(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return r_ptr->get_X_scales();
}


//' @title Get y Mean
//' @noRd
// [[Rcpp::export]]
double trex_selector_get_y_mean(
    XPtr<RTRexSelector> r_ptr // NOLINT (performance-unnecessary-value-param)
) {
    return r_ptr->get_y_mean();
}


// ==============================================================================
// The control getters of the wrapper, and the number of dummies of the last
// select().
// ==============================================================================

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
double trex_selector_get_tfdr(XPtr<RTRexSelector> r_ptr) {
    return r_ptr->get_tFDR();
}
// NOLINTEND(performance-unnecessary-value-param)

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
int trex_selector_get_k(XPtr<RTRexSelector> r_ptr) {
    return static_cast<int>(r_ptr->get_K());
}
// NOLINTEND(performance-unnecessary-value-param)

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
int trex_selector_get_max_num_dummies(XPtr<RTRexSelector> r_ptr) {
    return static_cast<int>(r_ptr->get_max_dummy_multiplier());
}
// NOLINTEND(performance-unnecessary-value-param)

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
bool trex_selector_get_max_t_stop(XPtr<RTRexSelector> r_ptr) {
    return r_ptr->get_use_max_T_stop();
}
// NOLINTEND(performance-unnecessary-value-param)

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
bool trex_selector_get_stagnation_check(XPtr<RTRexSelector> r_ptr) {
    return r_ptr->get_tloop_stagnation_stop();
}
// NOLINTEND(performance-unnecessary-value-param)

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
int trex_selector_get_num_selected(XPtr<RTRexSelector> r_ptr) {
    return static_cast<int>(r_ptr->get_num_selected());
}
// NOLINTEND(performance-unnecessary-value-param)

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
int trex_selector_get_num_dummies(XPtr<RTRexSelector> r_ptr) {
    return static_cast<int>(r_ptr->get()->get_num_dummies());
}
// NOLINTEND(performance-unnecessary-value-param)
