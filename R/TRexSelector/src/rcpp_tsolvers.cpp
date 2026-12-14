// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "rcpp_mem_holders.h"
#include "rcpp_trex_warnings.h"
#include "rcpp_checked_numbers.h"
#include "rcpp_option_strings.h"
#include "TRexSelector_types.h"   // TSolverRcpp, the zero-copy holder
#include <cctype>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <cereal/archives/portable_binary.hpp>
#include <tsolvers/ad/tsolver_base.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_stepwise.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_stagewise.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_omp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_gp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_acgp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_mp.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_ools.hpp>
#include <tsolvers/ad/linear_model/omp_based/tsolver_ncgmp.hpp>
#include <tsolvers/ad/linear_model/afs_based/tsolver_afs.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_tiknet.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>

// ==============================================================================

/*
 * Note on Roxygen Documentation:
 * All functions exported via Rcpp in this file are documented using standard Roxygen tags
 * but strictly include the `@noRd` tag. These are internal C++ bindings that are wrapped
 * by user-friendly R6 classes and R functions in the package namespace. Generating `.Rd`
 * manuals for these endpoints would clutter the public API.
 */

using namespace Rcpp;
using namespace trex::utils::memmap;
using namespace trex::tsolvers::ad;
using namespace trex::tsolvers::ad::linear_model::lars_based;
using namespace trex::tsolvers::ad::linear_model::omp_based;
using namespace trex::tsolvers::ad::linear_model::afs_based;

// ==============================================================================
// TSolverRcpp — zero-copy holder, defined once in TRexSelector_types.h
// ==============================================================================
//
// The holder keeps the Eigen maps over the R matrices (or the mmap file) and
// owns the solver; RcppExports.cpp instantiates the XPtr finalizer from the
// same definition. See the header for the in-place contract.

/**
 * @brief Eigen::Map of X or D of a solver, without a copy.
 *
 * @param m      R double matrix (in memory) or mmap_matrix (the handle of a
 *               memory-mapped file).
 * @param writes Whether the solver writes the matrix. A writer needs a memory-mapped
 *               file opened "READ_WRITE", a reader takes one opened "READ_ONLY" as well.
 * @param name   Argument name for the message.
 *
 * @return Eigen::Map of the R matrix or of the memory-mapped file.
 */
static Eigen::Map<Eigen::MatrixXd> design_map_of(SEXP m, bool writes, const char* name) {
    if (Rf_inherits(m, "mmap_matrix")) {
        XPtr<MemoryMappedMatrix<double>> ptr(m);
        return ptr->get_map_for(writes);
    }
    if (!Rf_isMatrix(m) || TYPEOF(m) != REALSXP) {
        stop("T-solver: " + std::string(name) +
             " must be a matrix in double storage or a memory-mapped matrix.");
    }
    return {REAL(m), Rf_nrows(m), Rf_ncols(m)};
}

/** @brief design_map_of() for the options of a new solver, which writes X and D as a writer. */
static Eigen::Map<Eigen::MatrixXd> design_map_of(SEXP m, const TSolverOptions& opts, const char* name) {
    return design_map_of(m, opts.writes_design(), name);
}

/** @brief Map an R double vector without copying. */
static Eigen::Map<Eigen::VectorXd> map_of(Rcpp::NumericVector& v) {
    return {v.begin(), v.size()};
}

// ==============================================================================
// TSolver Instance Creators
// ==============================================================================
//
// Every solver is constructed as (X, D, y, options) — plus the 1-based group
// vector of the IEN solvers (TIENETAug, TIENET) or the Tikhonov
// matrix of the sparse-K solver TIKNET — where
// `options` is the R list built by tsolver_options().
// parse_solver_options() maps it onto the C++ TSolverOptions; absent fields
// keep the C++ defaults.

/**
 * @brief Parse the tsolver_options() list into trex::tsolvers::ad::TSolverOptions.
 */
TSolverOptions parse_solver_options(const Rcpp::List& o) {
    TSolverOptions opts;
    auto has = [&](const char* name) { return o.containsElementNamed(name); };

    if (has("normalize")) opts.normalize = Rcpp::as<bool>(o["normalize"]);
    if (has("intercept")) opts.intercept = Rcpp::as<bool>(o["intercept"]);
    if (has("precentered")) opts.precentered = Rcpp::as<bool>(o["precentered"]);
    if (has("verbose"))   opts.verbose   = Rcpp::as<bool>(o["verbose"]);
    if (has("scaling_mode")) {
        const std::string m_written = Rcpp::as<std::string>(o["scaling_mode"]);
        const std::string m = trex_r::option_upper(m_written);
        if (m == "L2")          opts.scaling_mode = TSolverScalingMode::L2;
        else if (m == "ZSCORE") opts.scaling_mode = TSolverScalingMode::ZSCORE;
        else Rcpp::stop(trex_r::option_text("tsolver_options", "scaling_mode", R"("L2", "ZSCORE")", m_written));
    }
    if (has("tol"))            opts.tol            = Rcpp::as<double>(o["tol"]);
    if (has("tie_seed")) {
        opts.tie_seed = trex_r::checked_whole(Rcpp::as<double>(o["tie_seed"]), "tsolver_options: tie_seed");
    }
    if (has("n_threads"))      opts.n_threads      = Rcpp::as<int>(o["n_threads"]);
    if (has("exch_tie_alpha")) opts.exch_tie_alpha = Rcpp::as<double>(o["exch_tie_alpha"]);
    if (has("exch_tie_floor")) opts.exch_tie_floor = Rcpp::as<double>(o["exch_tie_floor"]);
    if (has("lambda2"))        opts.lambda2        = Rcpp::as<double>(o["lambda2"]);
    if (has("rho_afs"))        opts.rho_afs        = Rcpp::as<double>(o["rho_afs"]);
    if (has("ncgmp_variant")) {
        const std::string v_written = Rcpp::as<std::string>(o["ncgmp_variant"]);
        const std::string v = trex_r::option_upper(v_written);
        if (v == "LINE_SEARCH")           opts.ncgmp_variant = NCGMPVariant::LINE_SEARCH;
        else if (v == "FULLY_CORRECTIVE") opts.ncgmp_variant = NCGMPVariant::FULLY_CORRECTIVE;
        else Rcpp::stop(trex_r::option_text("tsolver_options", "ncgmp_variant",
                                            R"("LINE_SEARCH", "FULLY_CORRECTIVE")", v_written));
    }
    if (has("tenet_aug_use_lars")) opts.tenet_aug_use_lars = Rcpp::as<bool>(o["tenet_aug_use_lars"]);
    if (has("tikhonov_validated")) opts.tikhonov_validated = Rcpp::as<bool>(o["tikhonov_validated"]);
    return opts;
}

/** @brief 1-based R group ids -> 0-based contiguous ids (the solver contract). */
static Eigen::VectorXi groups_from_r(const IntegerVector& groups) {
    Eigen::VectorXi c_groups(groups.size());
    for (int i = 0; i < groups.size(); ++i) c_groups[i] = groups[i] - 1;
    return c_groups;
}

/** @brief A Tikhonov matrix from R: a Matrix::dgCMatrix (S4) or a dense
 *  matrix (converted via sparseView()); same contract as the Tikhonov
 *  selector's tikhonov_K. */
static Eigen::SparseMatrix<double> tsolver_as_sparse_matrix(SEXP m) {
    if (Rf_isS4(m)) {
        return Rcpp::as<Eigen::SparseMatrix<double>>(m);
    }
    const Eigen::MatrixXd dense = Rcpp::as<Eigen::MatrixXd>(m);
    return dense.sparseView();
}

// ==============================================================================
// Instance creators (X and D: an R matrix in memory or a memory-mapped file)
// ==============================================================================

//' @title Create TSolverLARS
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_lars_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverLARS(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverLASSO
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tlasso_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverLASSO(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverStepwise
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tstepwise_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverStepwise(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverStagewise
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tstagewise_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverStagewise(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverENET
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tenet_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverENET(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverENETAug
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tenet_aug_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverENETAug(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverIENETAug
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param groups 1-based group ids, one per predictor
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tienet_aug_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    IntegerVector groups,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverIENETAug(h->X_map_, h->D_map_, h->y_map_, groups_from_r(groups), opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverIENET
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param groups 1-based group ids, one per predictor
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tienet_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    IntegerVector groups,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverIENET(h->X_map_, h->D_map_, h->y_map_, groups_from_r(groups), opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverTIKNET
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param tikhonov_K p x p PSD Tikhonov matrix (dgCMatrix or dense)
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tiknet_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    SEXP tikhonov_K,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverTIKNET(h->X_map_, h->D_map_, h->y_map_, tsolver_as_sparse_matrix(tikhonov_K), opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverOMP
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_omp_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverOMP(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverGP
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tgp_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverGP(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverACGP
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tacgp_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverACGP(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverMP
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tmp_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverMP(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverOOLS
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tools_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverOOLS(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverNCGMP
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tncgmp_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverNCGMP(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

//' @title Create TSolverAFS
//'
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//' @param y Response vector
//' @param options List from tsolver_options()
//'
//' @return XPtr to TSolverRcpp
//' @noRd
// [[Rcpp::export]]
XPtr<TSolverRcpp> tsolver_tafs_create(
    SEXP X,
    SEXP D,
    Rcpp::NumericVector y,
    Rcpp::List options
) {
    return trex_r::with_library_warnings([&]() {
        const TSolverOptions opts = parse_solver_options(options);
        auto h = std::make_unique<TSolverRcpp>(design_map_of(X, opts, "X"), design_map_of(D, opts, "D"),
                                               map_of(y));
        h->solver_ = new TSolverAFS(h->X_map_, h->D_map_, h->y_map_, opts);
        // The protection slot pins X, D and y until the finalizer has run (a
        // writer's restore() writes back through the maps).
        return XPtr<TSolverRcpp>(h.release(), true, R_NilValue,
                                 Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), y));
    });
}

// ==============================================================================
// Common TSolver API endpoints (called via XPtr<TSolverRcpp>)
// ==============================================================================

//' @title Execute Step in TSolver
//'
//' @param ptr TSolverRcpp holder pointer
//' @param T_stop Count of active dummies at which the solver stops, 0 for the full path
//' @param early_stop Whether to stop early based on constraints
//' @noRd
// [[Rcpp::export]]
void tsolver_execute_step(
    XPtr<TSolverRcpp> ptr, // NOLINT(performance-unnecessary-value-param)
    double T_stop,
    bool early_stop = true
) {
    // The R method has mapped a negative value to 0 with its warning, so NA is what is refused here
    const std::size_t count = trex_r::checked_count(
        T_stop, ptr->solver_->solver_type_to_string() + ": execute_step(): T_stop");
    trex_r::with_library_warnings([&]() { ptr->solver_->execute_step(count, early_stop); });
}


//' @title Get Beta from TSolver
//'
//' @param ptr TSolverRcpp holder pointer
//' @param step Step to retrieve beta for
//'
//' @return Beta vector
//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd tsolver_get_beta(
    XPtr<TSolverRcpp> ptr, // NOLINT(performance-unnecessary-value-param)
    int step = -1
) {
    return ptr->solver_->get_beta(step);
}


//' @title Get Cp scores from TSolver
//'
//' @param ptr TSolverRcpp holder pointer
//' @return Numeric vector of Cp scores
//' @noRd
// [[Rcpp::export]]
NumericVector tsolver_get_cp(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    auto cp = ptr->solver_->get_cp();
    return Rcpp::wrap(cp);
}


//' @title Get RSS from TSolver
//'
//' @param ptr TSolverRcpp holder pointer
//' @return Numeric vector of RSS scores
//' @noRd
// [[Rcpp::export]]
NumericVector tsolver_get_rss(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return Rcpp::wrap(ptr->solver_->get_rss());
}


//' @title Get R2 from TSolver
//'
//' @param ptr TSolverRcpp holder pointer
//' @return Numeric vector of R2 scores
//' @noRd
// [[Rcpp::export]]
NumericVector tsolver_get_r2(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return Rcpp::wrap(ptr->solver_->get_r2());
}


//' @title Get Degrees of Freedom from TSolver
//'
//' @param ptr TSolverRcpp holder pointer
//' @return Numeric vector of DoF
//' @noRd
// [[Rcpp::export]]
NumericVector tsolver_get_dof(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return Rcpp::wrap(ptr->solver_->get_dof());
}


//' @title Get Active Set from TSolver
//'
//' @param ptr TSolverRcpp holder pointer
//' @return Numeric vector of active variable indices
//' @noRd
// [[Rcpp::export]]
NumericVector tsolver_get_actives(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return Rcpp::wrap(ptr->solver_->get_actives());
}


//' @title Get Inactive Set from TSolver
//'
//' @param ptr TSolverRcpp holder pointer
//' @return Numeric vector of inactive variable indices
//' @noRd
// [[Rcpp::export]]
NumericVector tsolver_get_inactives(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return Rcpp::wrap(ptr->solver_->get_inactives());
}


//' @title Get Intercept from TSolver
//'
//' @param ptr TSolverRcpp holder pointer
//' @param step Step to retrieve the intercept for
//' @return Numeric intercept value
//' @noRd
// [[Rcpp::export]]
double tsolver_get_intercept(
    XPtr<TSolverRcpp> ptr, // NOLINT(performance-unnecessary-value-param)
    int step = -1
) {
    return ptr->solver_->get_intercept(step);
}


//' @noRd
// [[Rcpp::export]]
int tsolver_get_num_steps(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    return static_cast<int>(ptr->solver_->get_num_steps());
}


//' @noRd
// [[Rcpp::export]]
double tsolver_get_memory_bytes(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    // double: a byte count overflows R's 32-bit integers at 2 GiB
    return static_cast<double>(ptr->solver_->get_memory_bytes());
}


//' @noRd
// [[Rcpp::export]]
List tsolver_get_actions(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    const auto& actions = ptr->solver_->get_actions();
    List result(actions.size());
    for (std::size_t i = 0; i < actions.size(); ++i)
        result[i] = Rcpp::wrap(actions[i]);
    return result;
}


// ==============================================================================
// Solver-Specific API Endpoints
// ==============================================================================

//' @noRd
// [[Rcpp::export]]
NumericVector tsolver_get_lambda(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    if (auto* p = dynamic_cast<TSolverLARS*>(ptr->solver_)) {
        return Rcpp::wrap(p->get_lambda());
    }
    // The two wrappers derive from TSolverBase and report the knots of their inner solver
    if (auto* p = dynamic_cast<TSolverENETAug*>(ptr->solver_)) {
        return Rcpp::wrap(p->get_lambda());
    }
    if (auto* p = dynamic_cast<TSolverIENETAug*>(ptr->solver_)) {
        return Rcpp::wrap(p->get_lambda());
    }
    stop("T-solver: get_lambda(): this solver has no lambda path.");
}


//' @noRd
// [[Rcpp::export]]
int tsolver_get_num_removals(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    // The counters live in TSolverLARS: TLASSO, TSTAGEWISE, TENET, TIENET and TIKNET remove variables
    if (auto* p = dynamic_cast<TSolverLARS*>(ptr->solver_)) {
        return static_cast<int>(p->get_num_removals());
    }
    stop("T-solver: get_num_removals(): this solver does not track removals.");
}


//' @noRd
// [[Rcpp::export]]
double tsolver_get_cycling_ratio(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    if (auto* p = dynamic_cast<TSolverLARS*>(ptr->solver_)) {
        return p->get_cycling_ratio();
    }
    stop("T-solver: get_cycling_ratio(): this solver does not track removals.");
}


//' @noRd
// [[Rcpp::export]]
double tsolver_tienet_aug_get_lambda2(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    if (auto* p = dynamic_cast<TSolverIENETAug*>(ptr->solver_)) {
        return p->get_lambda2();
    }
    stop("T-solver: get_lambda2(): this solver is not a TSolverIENETAug.");
}


//' @noRd
// [[Rcpp::export]]
IntegerVector tsolver_tienet_aug_get_groups(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    if (auto* p = dynamic_cast<TSolverIENETAug*>(ptr->solver_)) {
        // Solver stores 0-based group ids; return 1-based (package convention).
        const Eigen::VectorXi& g = p->get_groups();
        IntegerVector out(g.size());
        for (Eigen::Index i = 0; i < g.size(); ++i) out[i] = g[i] + 1;
        return out;
    }
    stop("T-solver: get_groups(): this solver is not a TSolverIENETAug.");
}


//' @noRd
// [[Rcpp::export]]
int tsolver_tienet_aug_get_num_groups(
    XPtr<TSolverRcpp> ptr // NOLINT(performance-unnecessary-value-param)
) {
    if (auto* p = dynamic_cast<TSolverIENETAug*>(ptr->solver_)) {
        return static_cast<int>(p->get_num_groups());
    }
    stop("T-solver: get_num_groups(): this solver is not a TSolverIENETAug.");
}


/** @brief Write the state of the solver of a holder into a file: the dispatch of tsolver_save(). */
static void save_solver(
    XPtr<TSolverRcpp> ptr, // NOLINT(performance-unnecessary-value-param)
    const std::string& filename
) {
    TSolverBase* s = ptr->solver_;
    // save() of the solver opens the file with the text of the library, writes the archive and prints its
    // line under verbose. Derived classes must be checked before their base classes.
    // LARS family
    if (auto* p = dynamic_cast<TSolverStagewise*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverENETAug*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverIENETAug*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverIENET*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverTIKNET*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverENET*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverLASSO*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverStepwise*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverLARS*>(s)) {
        p->save(filename);
    // OMP family
    } else if (auto* p = dynamic_cast<TSolverACGP*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverGP*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverMP*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverOOLS*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverOMP*>(s)) {
        p->save(filename);
    // Independent families
    } else if (auto* p = dynamic_cast<TSolverNCGMP*>(s)) {
        p->save(filename);
    } else if (auto* p = dynamic_cast<TSolverAFS*>(s)) {
        p->save(filename);
    } else {
        stop("T-solver: save(): this solver type cannot be saved.");
    }
}

//' @title Save TSolver to File
//'
//' @param ptr TSolverRcpp holder pointer
//' @param filename Output filename
//' @noRd
// [[Rcpp::export]]
void tsolver_save(
    XPtr<TSolverRcpp> ptr, // NOLINT(performance-unnecessary-value-param)
    const std::string& filename
) {
    trex_r::with_library_warnings([&]() { save_solver(ptr, filename); });
}


//' @title Restore the caller's X and D and release the solver's claim
//'
//' @param ptr XPtr to TSolverRcpp
//'
//' @details Undoes the in-place centering/scaling a writer solver
//'   (normalize or intercept TRUE) applied to X and D at construction and
//'   releases its claim on the buffers, so that another writer may take
//'   them; y is never modified. No-op for a reader.
//' @noRd
// [[Rcpp::export]]
void tsolver_restore(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    trex_r::with_library_warnings([&]() { ptr->solver_->restore(ptr->X_map_, ptr->D_map_, ptr->y_map_); });
}

/**
 * @brief Load a saved state into a solver of a holder.
 *
 * @details The file is read once, and a copy loads its bytes and reconnects first, so a broken
 *  file or other sizes (the augmented solvers take another n) fail before the solver changes.
 *  A writer keeps the duty to write X and D back with the loaded statistics, so the copy must
 *  also preprocess as it does. The solver then loads in place from the same bytes and keeps
 *  its thread budget and tie band.
 */
template <class Derived>
void load_into(TSolverRcpp* holder, Derived* solver, const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    const std::string context = solver->solver_type_to_string() + ": load() of '" + filename + "'";
    {
        Derived saved;
        std::istringstream is(bytes);
        trex::utils::serialization::load_checked(is, context, [&saved](auto& archive) { archive(saved); });
        saved.reconnect(holder->X_map_, holder->D_map_);
        if (solver->holds_preprocessed() && !solver->is_preprocessed_like(saved)) {
            throw std::logic_error(
                context + ": this solver holds X and D preprocessed and keeps the duty to write them back, "
                "and the saved solver was built on other data or with other options. Load into a writer "
                "built on the same data with the same options, or into a reader (normalize and intercept "
                "FALSE) on data in the saved state.");
        }
    }
    std::istringstream is(bytes);
    trex::utils::serialization::load_checked(is, context, [solver](auto& archive) { archive(*solver); });
    // X_ and D_ are not serialised; reconnect to the holder's stable maps.
    solver->reconnect(holder->X_map_, holder->D_map_);
}

//' @title Bind a solver to other X and D
//'
//' @param ptr TSolverRcpp holder pointer
//' @param X Design matrix or mmap_matrix
//' @param D Dummy matrix or mmap_matrix
//'
//' @details A writer that holds X and D preprocessed rebinds only to the same
//'   matrices (the C++ reconnect() refuses other ones). A refused call changes nothing.
//' @noRd
// [[Rcpp::export]]
void tsolver_reconnect(XPtr<TSolverRcpp> ptr, SEXP X, SEXP D) { // NOLINT(performance-unnecessary-value-param)
    TSolverRcpp* h = ptr.get();
    // Only a writer that holds X and D preprocessed writes through the views
    const bool writes = h->solver_->holds_preprocessed();
    Eigen::Map<Eigen::MatrixXd> X_map = design_map_of(X, writes, "X");
    Eigen::Map<Eigen::MatrixXd> D_map = design_map_of(D, writes, "D");
    const Rcpp::List old_held(R_ExternalPtrProtected(ptr));
    Rcpp::List held = Rcpp::List::create(hold_if_mmap(X), hold_if_mmap(D), old_held[2]);
    try {
        trex_r::with_library_warnings([&]() { h->solver_->reconnect(X_map, D_map); });
    } catch (...) {
        // The new holds are not taken, so they give their counts back at once
        release_if_token(held[0]);
        release_if_token(held[1]);
        throw;
    }
    // The holder keeps the views for restore() and load(), and its slot the new matrices
    new (&h->X_map_) Eigen::Map<Eigen::MatrixXd>(X_map.data(), X_map.rows(), X_map.cols());
    new (&h->D_map_) Eigen::Map<Eigen::MatrixXd>(D_map.data(), D_map.rows(), D_map.cols());
    R_SetExternalPtrProtected(ptr, held);
    // The old holds give their counts back now, not at the next garbage collection
    release_if_token(old_held[0]);
    release_if_token(old_held[1]);
}

/** @brief Load a file into the solver of a holder: the dispatch of tsolver_load(). */
static void load_solver(
    XPtr<TSolverRcpp> ptr, // NOLINT(performance-unnecessary-value-param)
    const std::string& filename
) {
    if (!std::ifstream(filename, std::ios::binary).is_open()) {
        throw std::runtime_error(
            ptr->solver_->solver_type_to_string() + ": load(): cannot open '" + filename + "' for reading.");
    }
    TSolverBase* s = ptr->solver_;
    TSolverRcpp* h = ptr.get();
    // Derived classes must be checked before their base classes.
    // LARS family
    if (auto* p = dynamic_cast<TSolverStagewise*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverENETAug*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverIENETAug*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverIENET*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverTIKNET*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverENET*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverLASSO*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverStepwise*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverLARS*>(s)) {
        load_into(h, p, filename);
    // OMP family
    } else if (auto* p = dynamic_cast<TSolverACGP*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverGP*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverMP*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverOOLS*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverOMP*>(s)) {
        load_into(h, p, filename);
    // Independent families
    } else if (auto* p = dynamic_cast<TSolverNCGMP*>(s)) {
        load_into(h, p, filename);
    } else if (auto* p = dynamic_cast<TSolverAFS*>(s)) {
        load_into(h, p, filename);
    } else {
        stop("T-solver: load(): this solver type cannot be loaded.");
    }
}

//' @title Load TSolver from File
//'
//' @param ptr TSolverRcpp holder pointer
//' @param filename Input filename
//' @noRd
// [[Rcpp::export]]
void tsolver_load(
    XPtr<TSolverRcpp> ptr, // NOLINT(performance-unnecessary-value-param)
    const std::string& filename
) {
    trex_r::with_library_warnings([&]() { load_solver(ptr, filename); });
}


// ==============================================================================
// Family getters of TIENET and of the sparse-K solver
// ==============================================================================

//' @title TIENET: group-ridge penalty used
//' @noRd
// [[Rcpp::export]]
double tsolver_tienet_get_lambda2(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    if (auto* p = dynamic_cast<TSolverIENET*>(ptr->solver_)) return p->get_lambda2();
    stop("T-solver: get_lambda2(): this solver is not a TSolverIENET.");
}

//' @title TIENET: 1-based group ids, one per predictor
//' @noRd
// [[Rcpp::export]]
IntegerVector tsolver_tienet_get_groups(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    if (auto* p = dynamic_cast<TSolverIENET*>(ptr->solver_)) {
        const Eigen::VectorXi& g = p->get_groups();
        IntegerVector out(g.size());
        for (Eigen::Index i = 0; i < g.size(); ++i) out[i] = g[i] + 1;
        return out;
    }
    stop("T-solver: get_groups(): this solver is not a TSolverIENET.");
}

//' @title TIENET: number of groups
//' @noRd
// [[Rcpp::export]]
int tsolver_tienet_get_num_groups(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    if (auto* p = dynamic_cast<TSolverIENET*>(ptr->solver_)) return static_cast<int>(p->get_num_groups());
    stop("T-solver: get_num_groups(): this solver is not a TSolverIENET.");
}

//' @title TIKNET: quadratic penalty weight lambda_2
//' @noRd
// [[Rcpp::export]]
double tsolver_tik_get_lambda2(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    if (auto* p = dynamic_cast<TSolverTIKNET*>(ptr->solver_)) return p->get_lambda2();
    stop("T-solver: get_lambda2(): this solver is not a TSolverTIKNET.");
}


// ==============================================================================
// The base methods shared with the Python binding, plus the family getters.
// ==============================================================================

//' @noRd
// [[Rcpp::export]]
Eigen::VectorXd tsolver_get_residuals(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    return ptr->solver_->get_residuals();
}

//' @noRd
// [[Rcpp::export]]
Eigen::MatrixXd tsolver_get_beta_path(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    return ptr->solver_->get_beta_path().dense();
}

//' @noRd
// [[Rcpp::export]]
std::vector<double> tsolver_get_cp_with_sigma(XPtr<TSolverRcpp> ptr,
    double sigma_hat_sq) { // NOLINT(performance-unnecessary-value-param)
    return ptr->solver_->get_cp(sigma_hat_sq);
}

//' @noRd
// [[Rcpp::export]]
std::string tsolver_solver_type_to_string(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    return ptr->solver_->solver_type_to_string();
}

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
std::vector<std::size_t> tsolver_get_dropped_indices(XPtr<TSolverRcpp> ptr) {
    return ptr->solver_->get_dropped_indices();
}
// NOLINTEND(performance-unnecessary-value-param)

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
std::vector<std::size_t> tsolver_get_active_predictor_indices(XPtr<TSolverRcpp> ptr) {
    return ptr->solver_->get_active_predictor_indices();
}
// NOLINTEND(performance-unnecessary-value-param)

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
std::vector<std::size_t> tsolver_get_active_dummy_indices(XPtr<TSolverRcpp> ptr) {
    return ptr->solver_->get_active_dummy_indices();
}
// NOLINTEND(performance-unnecessary-value-param)

//' @noRd
// [[Rcpp::export]]
int tsolver_get_num_actives(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    return static_cast<int>(ptr->solver_->get_num_actives());
}

//' @noRd
// [[Rcpp::export]]
int tsolver_get_dummy_start_index(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    return static_cast<int>(ptr->solver_->get_dummy_start_index());
}

//' @noRd
// [[Rcpp::export]]
bool tsolver_holds_preprocessed(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    return ptr->solver_->holds_preprocessed();
}

//' @title Whether the solver is connected to its data views
//' @noRd
// [[Rcpp::export]]
bool tsolver_is_connected(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    return ptr->solver_->is_connected();
}

//' @noRd
// [[Rcpp::export]]
void tsolver_set_tolerance(XPtr<TSolverRcpp> ptr, double tol) { // NOLINT(performance-unnecessary-value-param)
    ptr->solver_->set_tolerance(tol);
}

//' @noRd
// [[Rcpp::export]]
void tsolver_set_tie_seed(XPtr<TSolverRcpp> ptr, double seed) { // NOLINT(performance-unnecessary-value-param)
    ptr->solver_->set_tie_seed(trex_r::checked_seed(
        seed, ptr->solver_->solver_type_to_string() + ": set_tie_seed(): seed"));
}

//' @noRd
// [[Rcpp::export]]
void tsolver_set_num_threads(XPtr<TSolverRcpp> ptr, int n_threads) { // NOLINT(performance-unnecessary-value-param)
    ptr->solver_->set_num_threads(n_threads);
}

//' @noRd
// [[Rcpp::export]]
int tsolver_get_num_threads(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    return ptr->solver_->get_num_threads();
}

//' @noRd
// [[Rcpp::export]]
void tsolver_set_exchangeable_tie(XPtr<TSolverRcpp> ptr, double alpha,
    double floor) { // NOLINT(performance-unnecessary-value-param)
    ptr->solver_->set_exchangeable_tie(alpha, floor);
}

//' @noRd
// [[Rcpp::export]]
std::vector<std::string> tsolver_get_warnings(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    return ptr->solver_->get_warnings();
}

//' @noRd
// [[Rcpp::export]]
void tsolver_clear_warnings(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    ptr->solver_->clear_warnings();
}

// ---- family getters ----------------------------------------------------------

//' @noRd
// [[Rcpp::export]]
int tsolver_lars_get_kahan_refresh_interval(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    auto* s = dynamic_cast<TSolverLARS*>(ptr->solver_);
    if (s == nullptr) stop("T-solver: get_kahan_refresh_interval(): this solver is not of the LARS family.");
    return static_cast<int>(s->get_kahan_refresh_interval());
}

//' @noRd
// [[Rcpp::export]]
void tsolver_lars_set_kahan_refresh_interval(XPtr<TSolverRcpp> ptr,
    double interval) { // NOLINT(performance-unnecessary-value-param)
    auto* s = dynamic_cast<TSolverLARS*>(ptr->solver_);
    if (s == nullptr) stop("T-solver: set_kahan_refresh_interval(): this solver is not of the LARS family.");
    const std::size_t count = trex_r::checked_count(
        interval, ptr->solver_->solver_type_to_string() + ": set_kahan_refresh_interval(): interval");
    trex_r::with_library_warnings([&]() { s->set_kahan_refresh_interval(count); });
}

//' @noRd
// [[Rcpp::export]]
double tsolver_tenet_get_lambda2(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    if (auto* s = dynamic_cast<TSolverENET*>(ptr->solver_)) return s->get_lambda2();
    if (auto* s = dynamic_cast<TSolverENETAug*>(ptr->solver_)) return s->get_lambda2();
    stop("T-solver: get_lambda2(): this solver is not a TSolverENET or a TSolverENETAug.");
}

//' @noRd
// [[Rcpp::export]]
double tsolver_tenet_get_alpha(XPtr<TSolverRcpp> ptr) { // NOLINT(performance-unnecessary-value-param)
    if (auto* s = dynamic_cast<TSolverENET*>(ptr->solver_)) return s->get_alpha();
    if (auto* s = dynamic_cast<TSolverENETAug*>(ptr->solver_)) return s->get_alpha();
    stop("T-solver: get_alpha(): this solver is not a TSolverENET or a TSolverENETAug.");
}

//' @noRd
// NOLINTBEGIN(performance-unnecessary-value-param)
// [[Rcpp::export]]
Eigen::SparseMatrix<double> tsolver_tik_get_tikhonov_k(XPtr<TSolverRcpp> ptr) {
    if (auto* a = dynamic_cast<TSolverTIKNET*>(ptr->solver_)) return a->get_tikhonov_K();
    stop("T-solver: get_tikhonov_K(): this solver is not a TSolverTIKNET.");
}
// NOLINTEND(performance-unnecessary-value-param)

