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
 * @throws std::runtime_error for a file opened ReadOnly under L2 or ZSCORE.
 */
inline Eigen::Map<Eigen::MatrixXd> mapped_design_for(
    trex::utils::memmap::MemoryMappedMatrix<double>& X,
    const TRexControl& control
) {
    namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
    return X.get_map_for(dn::writes_design(control.scaling_mode));
}

/**
 * @brief The control that the library takes: the fields of the method from `control` and
 *        `base` as its base part. R passes the control of the method and the base control
 *        as two lists.
 */
template <class Control>
Control with_base_control(const Control& control,
                          const trex::trex_selector_methods::ad::trex_core::TRexControl& base) {
    Control flat = control;
    static_cast<trex::trex_selector_methods::ad::trex_core::TRexControl&>(flat) = base;
    return flat;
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
     * @param tFDR Target FDR level.
     * @param trex_control TRex control parameters.
     * @param seed Random seed.
     * @param verbose Verbosity flag.
     */
    RTRexSelector(
        Eigen::Map<Eigen::MatrixXd> X, // NOLINT (performance-unnecessary-value-param)
        Eigen::Map<Eigen::VectorXd> y, // NOLINT (performance-unnecessary-value-param)
        double tFDR,
        const TRexControl& trex_control,
        int seed,
        bool verbose
    ) {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(X);
        y_map_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(y);

        selector_ = std::make_unique<TRexSelector>(
            *X_map_, *y_map_, tFDR, trex_control, seed, verbose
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

    /** @brief Get dummy multiplier L. */
    std::size_t get_dummy_multiplier_L() const noexcept { return selector_->get_dummy_multiplier_L(); }
};

// ==============================================================================

/**
 * @brief Linkage of an R control, from its name.
 *
 * @details The controls spell the names in lower case. The capitalized names
 *  of TRexSelector 2.0.1 are accepted as well.
 *
 * @param name  Linkage name: "single", "complete", "average" or "wpgma".
 * @param owner Selector named in the error message.
 *
 * @return The linkage method.
 */
inline trex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod
parse_hc_linkage(std::string name, const std::string& owner) {
    namespace hac = trex::ml_methods::clustering::hierarchical::agglomerative;
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (name == "single")   { return hac::LinkageMethod::SINGLE; }
    if (name == "complete") { return hac::LinkageMethod::COMPLETE; }
    if (name == "average")  { return hac::LinkageMethod::AVERAGE; }
    if (name == "wpgma")    { return hac::LinkageMethod::WPGMA; }
    Rcpp::stop("Unsupported linkage method for " + owner + ": " + name +
               "\nSupported: single, complete, average, wpgma.");
}
/**
 * @brief Stop on a field of a control list that the parser does not know.
 *
 * @details The control functions of R build the lists, so an unknown field is a list built by
 *  hand, often with an old name, which the parser would otherwise drop without a word.
 *
 * @param control  The list.
 * @param known    The fields the parser reads.
 * @param function The control function that builds the list.
 */
inline void check_control_fields(const Rcpp::List& control, std::initializer_list<const char*> known,
                                 const std::string& function) {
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
        if (!found) {
            Rcpp::stop("The list of " + function + "() has the field '" + name +
                       "', which the package does not know. Build the list with " + function + "().");
        }
    }
}
// ==============================================================================
#endif /* End of RCPP_TREX_SELECTOR_H */
