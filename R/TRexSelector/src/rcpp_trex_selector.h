// ==============================================================================
// rcpp_trex_selector.h - Safe bindings wrappers for TRex objects
// ==============================================================================
#ifndef RCPP_TREX_SELECTOR_H
#define RCPP_TREX_SELECTOR_H
// ==============================================================================
/**
 * @file rcpp_trex_selector.h
 *
 * @brief Bindings wrappers for TRex objects.
 */
// ==============================================================================

// std includes
#include <algorithm>
#include "rcpp_option_strings.h"
#include <cctype>
#include <memory>
#include <string>

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>

// TRex includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_types.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>

// ==============================================================================

// Namespace usage for convenience
using namespace trex::trex_selector_methods::ad::trex_core;

// ==============================================================================

/**
 * @brief Eigen::Map of a memory-mapped design for a selector.
 *
 * Under ScalingMode::NONE a selector writes nothing into the design, so a
 * file opened ReadOnly serves. L2 and ZSCORE standardize the design in place
 * and restore it, which needs a file opened ReadWrite.
 *
 * @param X       Memory-mapped design.
 * @param control Control parameters that hold the scaling mode.
 *
 * @return Eigen::Map of the memory-mapped design.
 *
 * @throws std::logic_error for a file opened ReadOnly under L2 or ZSCORE.
 */
inline Eigen::Map<Eigen::MatrixXd> mapped_design_for(
    trex::utils::memmap::MemoryMappedMatrix<double>& X,
    const TRexControl& control
) {
    namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
    return X.get_map_for(dn::writes_design(control.scaling_mode));
}

// ==============================================================================

/**
 * @brief Rcpp wrapper class for TRexSelector leveraging zero-copy references.
 */
class RTRexSelector {
protected:

    /** @brief Default constructor */
    RTRexSelector() = default;

public:

    /** @brief Virtual destructor */
    virtual ~RTRexSelector() = default;

protected:
    /** @brief Unique ptr to Eigen::Map for the design matrix. */
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> X_map_;

    /** @brief Unique ptr to Eigen::Map for the response vector. */
    std::unique_ptr<Eigen::Map<Eigen::VectorXd>> y_map_;

    /** @brief Unique ptr to the underlying TRexSelector instance. */
    std::unique_ptr<TRexSelector> selector_;

public:
    /** @brief Constructor
     *
     * @param X Design matrix (n x p).
     * @param y Response vector (n).
     * @param trex_control TRex control parameters, the target, the seed and the output included.
     */
    RTRexSelector(
        Eigen::Map<Eigen::MatrixXd> X, // NOLINT (performance-unnecessary-value-param)
        Eigen::Map<Eigen::VectorXd> y, // NOLINT (performance-unnecessary-value-param)
        const TRexControl& trex_control
    ) {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X);
        y_map_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(y);

        selector_ = std::make_unique<TRexSelector>(
            *X_map_, *y_map_, trex_control
        );
    }

    /** @brief Get the underlying TRexSelector instance. */
    TRexSelector* get() const { return selector_.get(); }

    /** @brief Run the selection process. */
    virtual TRexResult select() { return selector_->select(); }

    /** @brief Give X back before select() (idempotent; no-op after select()). */
    void restore() { selector_->restore(); }

    // ============================================================
    // Public Getters
    // ============================================================

    /** @brief Get the target FDR level. */
    double get_tFDR() const noexcept { return selector_->get_tFDR(); }

    /** @brief Get the number of random experiments. */
    std::size_t get_K() const noexcept { return selector_->get_K(); }

    /** @brief Get the maximum dummy multiplier. */
    std::size_t get_max_dummy_multiplier() const noexcept { return selector_->get_max_dummy_multiplier(); }

    /** @brief Get the maximum T stop value. */
    std::size_t get_use_max_T_stop() const noexcept { return selector_->get_use_max_T_stop(); }

    /** @brief Check if stagnation check is enabled. */
    bool get_tloop_stagnation_stop() const noexcept { return selector_->get_tloop_stagnation_stop(); }

    /** @brief Get the selected variables. */
    const Eigen::VectorXi& get_selected_var() const noexcept { return selector_->get_selected_var(); }

    /** @brief Get the indices of the selected variables. */
    const std::vector<std::size_t>& get_selected_indices() const noexcept {
        return selector_->get_selected_indices(); }

    /** @brief Get the number of selected variables. */
    std::size_t get_num_selected() const noexcept { return selector_->get_num_selected(); }

    /** @brief Get the T stop value. */
    std::size_t get_T_stop() const noexcept { return selector_->get_T_stop(); }

    /** @brief Get the stopping time T* of the selection. */
    std::size_t get_T_star() const noexcept { return selector_->get_T_star(); }

    /** @brief Get the voting grid. */
    const Eigen::VectorXd& get_voting_grid() const noexcept { return selector_->get_voting_grid(); }

    /** @brief Get the voting threshold. */
    double get_v_thresh() const noexcept { return selector_->get_v_thresh(); }

    /** @brief Get means of the design matrix columns. */
    const Eigen::VectorXd& get_X_means() const noexcept { return selector_->get_X_means(); }

    /** @brief Get L2 norms of the design matrix columns. */
    const Eigen::VectorXd& get_X_scales() const noexcept { return selector_->get_X_scales(); }

    /** @brief Get mean of the response vector. */
    double get_y_mean() const noexcept { return selector_->get_y_mean(); }

    /** @brief Get FDP hat matrix. */
    const Eigen::MatrixXd& get_FDP_hat_mat() const noexcept { return selector_->get_FDP_hat_mat(); }

    /** @brief Get Phi matrix. */
    const Eigen::MatrixXd& get_Phi_mat() const noexcept { return selector_->get_Phi_mat(); }

    /** @brief Get selection frequency matrix R. */
    const Eigen::MatrixXd& get_R_mat() const noexcept { return selector_->get_R_mat(); }

    /** @brief Get Phi prime vector. */
    const Eigen::VectorXd& get_Phi_prime() const noexcept { return selector_->get_Phi_prime(); }

    /** @brief Get the mean of the FDP estimate of the selection over the K random experiments. */
    double get_mean_FDP_hat() const noexcept { return selector_->get_mean_FDP_hat(); }

    /** @brief Get the standard error of the FDP estimate of the selection over the K random experiments. */
    double get_sd_FDP_hat() const noexcept { return selector_->get_sd_FDP_hat(); }

    /** @brief Get dummy multiplier L. */
    std::size_t get_dummy_multiplier_L() const noexcept { return selector_->get_dummy_multiplier_L(); }
};

// ==============================================================================

/**
 * @brief Linkage of an R control, from its name.
 *
 * @details The controls spell the names in upper case. The capitalized names
 *  of TRexSelector 2.0.1 are accepted as well.
 *
 * @param name  Linkage name of the library, in any case.
 * @param function The control function of R that documents the field, named in the error message.
 *
 * @return The linkage method.
 */
inline trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod
parse_hc_linkage(std::string name, const std::string& function) {
    namespace hac = trex::ml_methods::clustering::hierarchical::agglomerative;
    // Every linkage of the library is a name. The selector refuses the ones it cannot use
    const std::string written = name;
    name = trex_r::option_upper(std::move(name));
    if (name == "SINGLE")   { return hac::LinkageMethod::SINGLE; }
    if (name == "COMPLETE") { return hac::LinkageMethod::COMPLETE; }
    if (name == "AVERAGE")  { return hac::LinkageMethod::AVERAGE; }
    if (name == "WPGMA")    { return hac::LinkageMethod::WPGMA; }
    if (name == "WARD")     { return hac::LinkageMethod::WARD; }
    if (name == "MEDIAN")   { return hac::LinkageMethod::MEDIAN; }
    if (name == "CENTROID") { return hac::LinkageMethod::CENTROID; }
    Rcpp::stop(trex_r::option_text(
        function, "hc_linkage", R"("SINGLE", "COMPLETE", "AVERAGE", "WPGMA", "WARD", "MEDIAN", "CENTROID")", written));
}
/**
 * @brief The fields of trex_control(), which the control of every method carries behind its own.
 */
inline const std::vector<std::string>& trex_control_fields() {
    static const std::vector<std::string> fields = {"tFDR", "solver_type", "K", "max_dummy_multiplier",
        "use_max_T_stop", "opt_thresh", "lloop_strategy", "tloop_stagnation_stop", "tloop_max_stagnant_steps",
        "parallel_rnd_experiments", "use_memory_mapping", "max_outer_threads", "max_inner_threads", "tol", "lambda2",
        "rho_afs", "ncgmp_variant", "exch_tie_alpha", "exch_tie_floor", "tenet_aug_use_lars", "dummy_distribution",
        "scaling_mode", "precentered", "seed", "verbose"};
    return fields;
}

/**
 * @brief Stop on a field of a control list that the parser does not know.
 *
 * @details The control functions of R build the lists, so an unknown field is a list built by
 *  hand, often with an old name, which the parser would otherwise drop without a word.
 *
 * @param control   The list.
 * @param known     The fields of the method that the parser reads.
 * @param function  The control function that builds the list.
 * @param with_base Whether the list carries the fields of trex_control() as well.
 */
inline void check_control_fields(const Rcpp::List& control, std::initializer_list<const char*> known,
                                 const std::string& function, bool with_base = false) {
    if (control.size() == 0 || Rf_isNull(control.names())) {
        return;
    }
    const Rcpp::CharacterVector names = control.names();
    for (R_xlen_t i = 0; i < names.size(); ++i) {
        const std::string name(names[i]);
        bool found = false;
        for (const char* k : known) {
            found = found || name == k;
        }
        if (with_base) {
            for (const std::string& k : trex_control_fields()) {
                found = found || name == k;
            }
        }
        if (!found) {
            Rcpp::stop(function + ": the list has the field '" + name +
                       "', which the package does not know. Build the list with " + function + "().");
        }
    }
}

/**
 * @brief Fills the base part of a control from an R list (rcpp_trex_selector.cpp). A field named
 *        in `own` belongs to the method there and is not read into the base part.
 */
void fill_base_fields(const Rcpp::List& control, trex::trex_selector_methods::ad::trex_core::TRexControl& params,
                      std::initializer_list<const char*> own);

// ==============================================================================
#endif /* End of RCPP_TREX_SELECTOR_H */
