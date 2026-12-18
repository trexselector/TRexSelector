// ===================================================================================
// trex_fdp_jackknife.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_UTILS_TREX_FDP_JACKKNIFE_HPP
#define TREX_SELECTOR_METHODS_UTILS_TREX_FDP_JACKKNIFE_HPP
// ===================================================================================
/**
 * @file trex_fdp_jackknife.hpp
 *
 * @brief Jackknife of an estimate over the K random experiments of a T-Rex selector.
 *
 * @details
 *  A T-Rex selector forms its FDP estimate once, from the relative occurrences
 *  of the variables over all K random experiments. The jackknife tells how much
 *  that estimate depends on the single experiments: it leaves one experiment
 *  out, forms the occurrences of the other K - 1, evaluates the estimate again
 *  and turns the K results into the pseudo-values
 *
 *      f_k = K * theta - (K - 1) * theta_(-k),   k = 1, ..., K.
 *
 *  Their mean is the bias-corrected estimate, and their standard deviation
 *  divided by sqrt(K) is the standard error of the estimate with respect to
 *  the random experiments.
 *
 *  The estimate is passed as a callable, so the functions of the selector are
 *  evaluated and no formula is repeated here. The functions of this file read
 *  their inputs and keep no state. No experiment is run again. The selector
 *  families ad, vd and sd share this file, which is why it lies beside them.
 */
// ===================================================================================

// std includes
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

// Eigen includes
#include <Eigen/Dense>
#include <utils/fp_classify/fp_classify.hpp>

// ===================================================================================

// Embedded into namespace trex::trex_selector_methods::utils::fdp_jackknife
namespace trex::trex_selector_methods::utils::fdp_jackknife {

/**
 * @brief Outcomes of the K random experiments of one runner call.
 *
 * records[k][t - 1] lists the original variables (indices below p, each once)
 * that are active in experiment k when t dummies are included.
 */
using ExperimentRecords = std::vector<std::vector<std::vector<std::size_t>>>;

/** @brief Result of the jackknife. The numbers are NaN when fewer than two experiments are given. */
struct JackknifeResult {

    /** @brief The estimate from all K experiments. */
    double estimate = trex::utils::fp_classify::quiet_nan();

    /** @brief Mean of the K pseudo-values, the bias-corrected estimate. */
    double mean = trex::utils::fp_classify::quiet_nan();

    /** @brief Standard error of the estimate: the standard deviation of the pseudo-values over sqrt(K). */
    double standard_error = trex::utils::fp_classify::quiet_nan();
};

/**
 * @brief Counts of the experiments in which a variable is active, per stopping time.
 *
 * @param records Outcomes of the K experiments.
 * @param p       Number of original variables (rows).
 * @param T       Number of stopping times used (columns). Later ones of the records are ignored.
 *
 * @return p x T matrix of counts, each an integer between 0 and K held exactly in a double.
 */
inline Eigen::MatrixXd occurrence_counts(const ExperimentRecords& records, std::size_t p, std::size_t T) {
    Eigen::MatrixXd counts = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(T));
    for (const auto& experiment : records) {
        const std::size_t steps = experiment.size() < T ? experiment.size() : T;
        for (std::size_t t = 0; t < steps; ++t) {
            for (const std::size_t j : experiment[t]) {
                counts(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(t)) += 1.0;
            }
        }
    }
    return counts;
}

/**
 * @brief Jackknife of an estimate over the random experiments.
 *
 * @details Every relative occurrence is formed by one division of an exact
 *  count, m / K for all experiments and (m - 1) / (K - 1) or m / (K - 1)
 *  without one of them. The experiments are left out in their order, so the
 *  result does not depend on a thread count.
 *
 * @tparam Estimate Callable `double(const Eigen::MatrixXd& phi_T_mat)`.
 *
 * @param records  Outcomes of the K experiments.
 * @param p        Number of original variables.
 * @param T        Number of stopping times the estimate reads (columns of phi_T_mat).
 * @param estimate The estimate as a function of the p x T relative occurrences. The selector holds the
 *                 selection and the other quantities of the full run inside the callable.
 *
 * @return The estimate from all experiments, the mean of the pseudo-values and the standard error.
 */
template <typename Estimate>
JackknifeResult jackknife_over_experiments(
    const ExperimentRecords& records,
    std::size_t p,
    std::size_t T,
    Estimate&& estimate)
{
    JackknifeResult result;
    const std::size_t K = records.size();
    if (K < 2 || T == 0) { return result; }

    const Eigen::MatrixXd counts = occurrence_counts(records, p, T);
    const double K_all  = static_cast<double>(K);
    const double K_less = static_cast<double>(K - 1);

    Eigen::MatrixXd phi_T_mat = counts;
    phi_T_mat /= K_all;
    const double theta = estimate(phi_T_mat);

    // Occurrences without one experiment: only the entries of that experiment change
    phi_T_mat = counts;
    phi_T_mat /= K_less;

    std::vector<double> pseudo(K);
    double sum = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        const auto& experiment = records[k];
        const std::size_t steps = experiment.size() < T ? experiment.size() : T;
        for (std::size_t t = 0; t < steps; ++t) {
            for (const std::size_t j : experiment[t]) {
                const auto row = static_cast<Eigen::Index>(j);
                const auto col = static_cast<Eigen::Index>(t);
                phi_T_mat(row, col) = (counts(row, col) - 1.0) / K_less;
            }
        }

        pseudo[k] = K_all * theta - K_less * estimate(phi_T_mat);
        sum += pseudo[k];

        for (std::size_t t = 0; t < steps; ++t) {
            for (const std::size_t j : experiment[t]) {
                const auto row = static_cast<Eigen::Index>(j);
                const auto col = static_cast<Eigen::Index>(t);
                phi_T_mat(row, col) = counts(row, col) / K_less;
            }
        }
    }

    const double mean = sum / K_all;
    double ssq = 0.0;
    for (const double f : pseudo) { ssq += (f - mean) * (f - mean); }

    result.estimate       = theta;
    result.mean           = mean;
    result.standard_error = std::sqrt(ssq / K_less / K_all);
    return result;
}

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::utils::fdp_jackknife */
// ===================================================================================
#endif /* End of TREX_SELECTOR_METHODS_UTILS_TREX_FDP_JACKKNIFE_HPP */
