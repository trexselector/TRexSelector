// ===================================================================================
// metrics.hpp
// ===================================================================================
#ifndef TREX_METRICS_METRICS_HPP
#define TREX_METRICS_METRICS_HPP
// ===================================================================================
/**
 * @file metrics.hpp
 *
 * @brief Metrics that evaluate a selection against the true support: the counts of
 *        true positives, false positives and false negatives, the false discovery
 *        proportion (FDP), the true positive proportion (TPP), precision, recall,
 *        the F1 score and the summary of all of them.
 *
 * @details The index vectors `selected_indices` and `true_support` hold every index once, and
 *          the functions do not check this. A repeated index of the selection counts once as a
 *          true positive and each time as a false positive, so the precision and the FDP of
 *          such a selection no longer sum to one.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

// Eigen includes
#include <Eigen/Core>
#include <Eigen/Dense>

// ===================================================================================

// Embedded into namespace trex::metrics
namespace trex::metrics {

// ===================================================================================

// Counts
// ===========================================================

/**
 * @brief Number of true positives in a vector of selected indices.
 *
 * @param selected_indices Proposed selected variable indices.
 * @param true_support Indices of true active variables.
 *
 * @return Number of true positives.
 */
inline std::size_t true_positives(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (selected_indices.empty() || true_support.empty()) {
        return 0;
    }

    // Convert selected to set for O(1) lookup
    std::unordered_set<std::size_t> selected_set(
        selected_indices.begin(),
        selected_indices.end()
    );

    // Count true positives: in true_support AND selected
    std::size_t num_true_positives = 0;
    for (auto idx : true_support) {
        if (selected_set.find(idx) != selected_set.end()) {
            ++num_true_positives;
        }
    }

    return num_true_positives;
}


/**
 * @brief Number of false positives in a vector of selected indices.
 *
 * @param selected_indices Proposed selected variable indices.
 * @param true_support Indices of true active variables.
 *
 * @return Number of false positives.
 */
inline std::size_t false_positives(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (selected_indices.empty()) {
        return 0;
    }

    // Convert true support to set for O(1) lookup
    std::unordered_set<std::size_t> true_support_set(
        true_support.begin(), true_support.end()
    );

    // Count false positives: selected but not in true support
    std::size_t num_false_positives = 0;
    for (auto idx : selected_indices) {
        if (true_support_set.find(idx) == true_support_set.end()) {
            ++num_false_positives;
        }
    }

    return num_false_positives;
}


/**
 * @brief Number of false negatives in a vector of selected indices.
 *
 * @param selected_indices Proposed selected variable indices.
 * @param true_support Indices of true active variables.
 *
 * @return Number of false negatives.
 */
inline std::size_t false_negatives(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (true_support.empty()) {
        return 0;
    }

    // Convert selected to set for O(1) lookup
    std::unordered_set<std::size_t> selected_set(
        selected_indices.begin(),
        selected_indices.end()
    );

    // Count false negatives: in true_support but not selected
    std::size_t num_false_negatives = 0;
    for (auto idx : true_support) {
        if (selected_set.find(idx) == selected_set.end()) {
            ++num_false_negatives;
        }
    }

    return num_false_negatives;
}


// FDP and TPP of index sets
// ===========================================================

/**
 * @brief False discovery proportion (FDP) of a set of selected indices.
 *
 * @param selected_indices Indices of selected variables.
 * @param true_support Indices of true active variables.
 *
 * @return FDP = |false positives| / max(|selected variables|, 1)
 */
inline double fdp(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (selected_indices.empty()) {
        return 0.0;
    }

    // Count false positives: selected but not in true support
    // (empty true support means every selection is a false positive)
    std::size_t num_false_positives = false_positives(
        selected_indices, true_support
    );

    // Compute FDP
    return static_cast<double>(num_false_positives) /
           static_cast<double>(selected_indices.size());
}


/**
 * @brief True positive proportion (TPP) of a set of selected indices.
 *
 * @param selected_indices Indices of selected variables.
 * @param true_support Indices of true active variables.
 *
 * @return TPP = |true positives| / max(|active variables|, 1)
 */
inline double tpp(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (true_support.empty() || selected_indices.empty()) {
        return 0.0;
    }

    // Count true positives: in true_support AND selected
    std::size_t num_true_positives = true_positives(
        selected_indices, true_support
    );

    return static_cast<double>(num_true_positives) /
           static_cast<double>(true_support.size());
}


// FDP and TPP of coefficient vectors
// ===========================================================

/**
 * @brief False discovery proportion (FDP) of an estimated coefficient vector.
 *
 * @details
 * Computes the FDP based on estimated and true regression coefficients.
 * FDP = (# false positives) / max(# selected variables, 1)
 *
 * @param beta_hat Estimated regression coefficient vector (Map-compatible)
 * @param beta True regression coefficient vector (Map-compatible)
 * @param eps Magnitude threshold: a coefficient with |value| <= eps counts as zero
 *            (default: machine epsilon)
 *
 * @return False discovery proportion (FDP)
 */
template <typename Derived1, typename Derived2>
inline double fdp_dense(const Eigen::MatrixBase<Derived1>& beta_hat,
                        const Eigen::MatrixBase<Derived2>& beta,
                        double eps = std::numeric_limits<double>::epsilon()) {

    // Input validation
    if (beta_hat.size() != beta.size()) {
        throw std::invalid_argument("fdp_dense: beta_hat and beta must have the same size. Got: " +
            std::to_string(beta_hat.size()) + " and " + std::to_string(beta.size()));
    }

    // Count selected variables: |beta_hat| > eps
    int num_selected_var = (beta_hat.array().abs() > eps).count();

    // Count false positives: |beta| <= eps && AND |beta_hat| > eps
    int num_false_positives = ((beta.array().abs() <= eps) &&
                              (beta_hat.array().abs() > eps)).count();

    // Compute FDP
    if (num_selected_var == 0) {
        return 0.0; // Define FDP as 0 when no variables are selected
    } else {
        return static_cast<double>(num_false_positives) / static_cast<double>(num_selected_var);
    }
}


/**
 * @brief True positive proportion (TPP) of an estimated coefficient vector.
 *
 * @details
 * Computes the TPP (sensitivity/recall) based on estimated and true regression coefficients
 * vectors.
 * TPP = (# true positives) / max(# active variables, 1)
 *
 * @param beta_hat Estimated regression coefficient vector (Map-compatible).
 * @param beta True regression coefficient vector (Map-compatible).
 * @param eps Magnitude threshold: a coefficient with |value| <= eps counts as zero
 *            (default: machine epsilon)
 *
 * @return True positive proportion (TPP)
 */
template <typename Derived1, typename Derived2>
inline double tpp_dense(const Eigen::MatrixBase<Derived1>& beta_hat,
                        const Eigen::MatrixBase<Derived2>& beta,
                        double eps = std::numeric_limits<double>::epsilon()) {

    // Input validation
    if (beta_hat.size() != beta.size()) {
        throw std::invalid_argument("tpp_dense: beta_hat and beta must have the same size. Got: " +
            std::to_string(beta_hat.size()) + " and " + std::to_string(beta.size()));
    }

    // Count active variables: |beta| > eps
    int num_active_vars = (beta.array().abs() > eps).count();

    // Count true positives: |beta| > eps && AND |beta_hat| > eps
    int num_true_positives = ((beta.array().abs() > eps) &&
                              (beta_hat.array().abs() > eps)).count();

    // Compute TPP
    if (num_active_vars == 0) {
        return 0.0; // Define TPP as 0 when no active variables
    } else {
        return static_cast<double>(num_true_positives) / static_cast<double>(num_active_vars);
    }
}


// Precision and Recall
// ===========================================================

/**
 * @brief Computes the precision based on selected indices and true support.
 *
 * @param selected_indices Proposed selected variable indices.
 * @param true_support Indices of true active variables.
 *
 * @return Precision = |true positives| / max(|selected variables|, 1)
 */
inline double precision(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (selected_indices.empty()) {
        return 0.0;
    }

    // Count true positives
    std::size_t num_true_positives = true_positives(
        selected_indices, true_support
    );

    return static_cast<double>(num_true_positives) /
           static_cast<double>(selected_indices.size());
}


/**
 * @brief Computes the recall based on selected indices and true support.
 *
 * @param selected_indices Proposed selected variable indices.
 * @param true_support Indices of true active variables.
 *
 * @return Recall = |true positives| / max(|active variables|, 1), which equals the TPP
 */
inline double recall(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (true_support.empty()) {
        return 0.0;
    }

    // Count true positives
    std::size_t num_true_positives = true_positives(
        selected_indices, true_support
    );

    return static_cast<double>(num_true_positives) /
           static_cast<double>(true_support.size());
}


// F1 score
// ===========================================================

/**
 * @brief F1 score of two given values, the harmonic mean of a precision and
 *        a recall. f1() computes it for a set of selected indices.
 *
 * @param precision The precision value.
 * @param recall The recall value.
 *
 * @return The computed F1 score, and 0 when both values are 0.
 */
inline double f1_score(
    double precision,
    double recall
) {
    if (precision + recall == 0.0) {
        return 0.0;
    } else {
        return 2.0 * (precision * recall) / (precision + recall);
    }
}


/**
 * @brief F1 score of a set of selected indices, the harmonic mean of its
 *        precision and its recall.
 *
 * @param selected_indices Indices of selected variables.
 * @param true_support Indices of true active variables.
 *
 * @return F1 = 2 * precision * recall / (precision + recall), and 0 when
 *         no selected variable is active.
 */
inline double f1(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    return f1_score(precision(selected_indices, true_support),
                    recall(selected_indices, true_support));
}


// Summary
// ===========================================================

/**
 * @brief The counts and the rates of a selection against the true support.
 */
struct MetricsSummary {
    /** @brief Number of selected variables that are active. */
    std::size_t true_positives = 0;

    /** @brief Number of selected variables that are not active. */
    std::size_t false_positives = 0;

    /** @brief Number of active variables that are not selected. */
    std::size_t false_negatives = 0;

    /** @brief False discovery proportion, fdp(). */
    double fdp = 0.0;

    /** @brief True positive proportion, tpp(). It equals the recall. */
    double tpp = 0.0;

    /** @brief Precision, precision(). */
    double precision = 0.0;

    /** @brief F1 score, f1(). */
    double f1 = 0.0;
};


/**
 * @brief All counts and rates of a selection in one call, for the loop of a
 *        simulation study.
 *
 * @details Every field has the value of the function of its name, with the
 *  same conventions for an empty selection and an empty support.
 *
 * @param selected_indices Indices of selected variables.
 * @param true_support Indices of true active variables.
 *
 * @return MetricsSummary with the three counts, FDP, TPP, precision and F1.
 */
inline MetricsSummary summary(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    MetricsSummary result;
    result.true_positives = true_positives(selected_indices, true_support);
    result.false_positives = false_positives(selected_indices, true_support);
    result.false_negatives = false_negatives(selected_indices, true_support);
    result.fdp = fdp(selected_indices, true_support);
    result.tpp = tpp(selected_indices, true_support);
    result.precision = precision(selected_indices, true_support);
    result.f1 = f1(selected_indices, true_support);
    return result;
}

// ===================================================================================
} /* End of namespace trex::metrics */
// ===================================================================================
#endif /* End of TREX_METRICS_METRICS_HPP */
