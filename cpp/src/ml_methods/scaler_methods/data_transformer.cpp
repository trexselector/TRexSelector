// ===================================================================================
// data_transformer.cpp
// ===================================================================================
/**
 * @file data_transformer.cpp
 *
 * @brief Shared fit/transform machinery for column-wise data transformations.
 *
 * @details Implements the template-method core used by every scaler: fit()
 * computes per-column centers and delegates the scale statistic to the derived
 * class; transform_inplace()/inverse_transform_inplace() apply the affine
 * column map and its inverse.
 */
// ===================================================================================

#include <algorithm>

#include <ml_methods/scaler_methods/data_transformer.hpp>
#include <utils/buffer_registry.hpp>
#include <utils/openmp/utils_openmp.hpp>

// ===================================================================================

namespace trex {
namespace ml_methods {
namespace scaler_methods {

// ===================================================================================

DataTransformer& DataTransformer::fit(const Eigen::Ref<const Eigen::MatrixXd>& X,
                                      double thresh) {
    // Read-only: a const Ref binds to a mutable or a const map (a read-only
    // memory-mapped file included) without a copy.

    const Eigen::Index ncols = X.cols();
    const Eigen::Index nrows = X.rows();

    if (nrows == 0 || ncols == 0) {
        throw std::invalid_argument(get_name() + ": fit(): X must not be empty. Got: " + std::to_string(nrows) +
                                    " x " + std::to_string(ncols));
    }
    check_fit_preconditions(nrows);

    // Allocate storage
    centers_.resize(ncols);
    scales_.resize(ncols);
    dropped_indices_.clear();

    // Team of the column pass: the budget, or 1 below the work threshold
    [[maybe_unused]] const int nt = trex::utils::openmp::threads_for(
        n_threads_, static_cast<double>(nrows) * static_cast<double>(ncols));

    #pragma omp parallel num_threads(nt) if (nt > 1)
    {
        trex::utils::openmp::team_probe::record();
        // Thread-local storage for degenerate column indices
        std::vector<std::size_t> thread_dropped;

        #pragma omp for schedule(static) nowait
        for (Eigen::Index j = 0; j < ncols; ++j) {

            // Compute center
            centers_[j] = center_ ? X.col(j).mean() : 0.0;

            // Compute the scale statistic around the applied center
            if (scale_) {
                double stat = compute_scale_stat(X.col(j), centers_[j]);

                // Degenerate column: force scale 1.0 (still centered, never
                // divided) and report it — sklearn behavior.
                if (stat < thresh) {
                    thread_dropped.push_back(static_cast<std::size_t>(j));
                    scales_[j] = 1.0;
                } else {
                    scales_[j] = stat;
                }
            } else {
                scales_[j] = 1.0;  // No scaling
            }
        }

        // Merge thread-local degenerate indices
        if (!thread_dropped.empty()) {
            #pragma omp critical
            {
                dropped_indices_.insert(dropped_indices_.end(),
                                        thread_dropped.begin(),
                                        thread_dropped.end());
            }
        }
    }

    // Sort degenerate indices for consistent ordering
    std::sort(dropped_indices_.begin(), dropped_indices_.end());

    fitted_ = true;
    return *this;  // Enable method chaining
}


void DataTransformer::transform_inplace(Eigen::Map<Eigen::MatrixXd>& X) const {

    if (!fitted_) {
        throw std::logic_error(get_name() + ": transform_inplace() called before fit().");
    }

    if (X.cols() != static_cast<Eigen::Index>(scales_.size())) {
        throw std::invalid_argument(
            get_name() + ": transform_inplace(): X must have the " +
            std::to_string(scales_.size()) + " columns of the fit. Got: " +
            std::to_string(X.cols()));
    }
    if (::trex::utils::buffer_registry::is_claimed(
            X.data(), static_cast<std::size_t>(X.size()) * sizeof(double))) {
        throw std::logic_error(
            get_name() + ": transform_inplace(): X is held by a live T-Rex selector or T-solver or by a PCA, "
            "which preprocessed it in place, so a write into it would corrupt both. Transform a copy, or "
            "restore() that object first.");
    }

    // Degenerate columns need no special-casing: their scale factor is 1.0,
    // so they are centered like every other column and never divided.
    [[maybe_unused]] const int nt = trex::utils::openmp::threads_for(
        n_threads_, static_cast<double>(X.rows()) * static_cast<double>(X.cols()));
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        trex::utils::openmp::team_probe::record();

        // Center
        if (center_) {
            X.col(j).array() -= centers_[j];
        }

        // Scale (fit guarantees scales_[j] >= thresh or == 1.0)
        if (scale_) {
            X.col(j).array() /= scales_[j];
        }
    }
}


void DataTransformer::inverse_transform_inplace(
    Eigen::Map<Eigen::MatrixXd>& X_scaled) const {

    if (!fitted_) {
        throw std::logic_error(get_name() + ": inverse_transform_inplace() called before fit().");
    }

    if (X_scaled.cols() != static_cast<Eigen::Index>(scales_.size())) {
        throw std::invalid_argument(
            get_name() + ": inverse_transform_inplace(): X_scaled must have the " +
            std::to_string(scales_.size()) + " columns of the fit. Got: " +
            std::to_string(X_scaled.cols()));
    }
    if (::trex::utils::buffer_registry::is_claimed(
            X_scaled.data(), static_cast<std::size_t>(X_scaled.size()) * sizeof(double))) {
        throw std::logic_error(
            get_name() + ": inverse_transform_inplace(): X_scaled is held by a live T-Rex selector or T-solver or "
            "by a PCA, which preprocessed it in place, so a write into it would corrupt both. Transform a copy, "
            "or restore() that object first.");
    }

    [[maybe_unused]] const int nt = trex::utils::openmp::threads_for(
        n_threads_, static_cast<double>(X_scaled.rows()) *
                        static_cast<double>(X_scaled.cols()));
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < X_scaled.cols(); ++j) {
        trex::utils::openmp::team_probe::record();

        // Unscale (inverse order of transform)
        if (scale_) {
            X_scaled.col(j).array() *= scales_[j];
        }

        // Uncenter
        if (center_) {
            X_scaled.col(j).array() += centers_[j];
        }
    }
}

// ===================================================================================

} /* End of namespace scaler_methods */
} /* End of namespace ml_methods */
} /* End of namespace trex */
