// ===================================================================================
// data_transformer.hpp
// ===================================================================================
/**
 * @file data_transformer.hpp
 *
 * @brief Abstract base class for column-wise data normalization and transformation.
 */
// ===================================================================================
#ifndef ML_METHODS_SCALER_METHODS_DATA_TRANSFORMER_HPP
#define ML_METHODS_SCALER_METHODS_DATA_TRANSFORMER_HPP
// ===================================================================================

// std includes
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// Cereal serialization includes
#include <cereal/archives/portable_binary.hpp>
#include <utils/serialization/utils_cereal_checked_archive.hpp>
#include <cereal/types/vector.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/polymorphic.hpp>

// utils includes
#include <utils/serialization/utils_cereal_eigen.hpp>
#include <utils/openmp/utils_openmp.hpp>

// ===================================================================================

// Namespace embedding: trex::ml_methods::scaler_methods
namespace trex {
namespace ml_methods {
namespace scaler_methods {

// ===================================================================================

/**
 * @brief Abstract base class for column-wise data transformations.
 *
 * @details Implements the shared center/scale machinery once (template-method
 * pattern): fit() computes per-column centers and scale statistics, and
 * transform_inplace() / inverse_transform_inplace() apply x' = (x - center) / scale
 * and its inverse. Derived classes only define the scale statistic of a single
 * column (e.g. Bessel-corrected SD, Lp norm) via compute_scale_stat().
 *
 * The `center` / `scale` switches follow R's scale() and sklearn's scalers:
 *  - center: subtract the column mean (centers are 0 when disabled).
 *  - scale:  divide by the column's scale statistic, computed around the
 *            APPLIED center. As in R, disabling `center` while keeping `scale`
 *            therefore scales by the statistic around 0 (root-mean-square for
 *            the z-score scaler), not around the mean.
 *
 * Degenerate columns (statistic below the fit threshold) follow sklearn:
 * their scale factor is forced to 1.0 so they are still centered but never
 * divided; their indices are reported via get_dropped_indices(). The threshold
 * is the absolute bound `thresh` of fit(), 1e-12 unless given. PCA and RidgeCV
 * keep a constant column by rules of their own, which their classes describe.
 *
 * Supports both in-memory and memory-mapped data via Eigen::Map, is designed
 * for high-dimensional data (p >> n), and transforms strictly in place.
 */
class DataTransformer {

protected:

    // ========================================================================
    // State Variables
    // ========================================================================

    /** @brief Per-column centers (zeros if `center` is disabled). */
    Eigen::VectorXd centers_;

    /** @brief Per-column scale factors (ones if `scale` is disabled). */
    Eigen::VectorXd scales_;

    /** @brief Whether fit()/transform() center each column. */
    bool center_{true};

    /** @brief Whether fit()/transform() scale each column. */
    bool scale_{true};

    /** @brief Indices of degenerate columns (scale statistic below threshold;
     *  scale factor forced to 1.0, still centered). */
    std::vector<std::size_t> dropped_indices_;

    /** @brief Whether the transformer has been fitted. */
    bool fitted_{false};

    /** @brief Thread budget of the column passes (>= 1). Not serialized: a
     *  loaded transformer starts at the library's default budget. */
    int n_threads_{1};

    // ========================================================================
    // Protected constructors to support inheritance and prevent slicing
    // ========================================================================

    /** @brief Construct with the standard center/scale switches and the thread
     *  budget of the column passes (the library's default budget unless given). */
    explicit DataTransformer(bool center = true, bool scale = true,
                             int n_threads = ::trex::utils::openmp::get_num_threads())
        : center_(center), scale_(scale), n_threads_(n_threads) {
        if (n_threads < 1) {
            throw std::invalid_argument("scaler: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
    }

    /** @brief Default copy constructor */
    DataTransformer(const DataTransformer&) = default;

    /** @brief Default copy assignment */
    DataTransformer& operator=(const DataTransformer&) = default;

    /** @brief Default move constructor */
    DataTransformer(DataTransformer&&) noexcept = default;

    /** @brief Default move assignment */
    DataTransformer& operator=(DataTransformer&&) noexcept = default;

    // ========================================================================
    // Template-Method Hooks
    // ========================================================================

    /**
     * @brief Compute the scale statistic of one column around the applied center.
     *
     * @param col Column view into the data matrix.
     * @param center The center that transform_inplace() will subtract
     *               (0.0 when centering is disabled).
     *
     * @return The (non-negative) scale statistic.
     */
    virtual double compute_scale_stat(const Eigen::Ref<const Eigen::VectorXd>& col,
                                    double center) const = 0;

    /** @brief Old name of compute_scale_stat(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use compute_scale_stat(). */
    [[deprecated("Use compute_scale_stat()")]]
    virtual double computeScaleStat(const Eigen::Ref<const Eigen::VectorXd>& col, double center) const final {
        return compute_scale_stat(col, center);
    }

    /**
     * @brief Validate fit() preconditions beyond non-emptiness.
     *
     * @param nrows Number of samples in the matrix passed to fit().
     * @throws std::invalid_argument if the derived statistic is undefined.
     */
    virtual void check_fit_preconditions(Eigen::Index nrows) const { (void)nrows; }

    /** @brief Old name of check_fit_preconditions(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use check_fit_preconditions(). */
    [[deprecated("Use check_fit_preconditions()")]]
    virtual void checkFitPreconditions(Eigen::Index nrows) const final { return check_fit_preconditions(nrows); }

public:

    /** @brief Virtual destructor */
    virtual ~DataTransformer() = default;

    // ========================================================================
    // Core Interface
    // ========================================================================

    /**
     * @brief Fit the transformer to the input data (read-only).
     *
     * Computes per-column centers and scale statistics without modifying X.
     *
     * @param X Input data matrix (n_samples x n_features).
     * @param thresh Minimum scale statistic; columns below it are treated
     *                  as degenerate (scale factor 1.0, reported as dropped).
     *
     * @return Reference to the transformer for chaining.
     */
    DataTransformer& fit(const Eigen::Ref<const Eigen::MatrixXd>& X, double thresh = 1e-12);

    /**
     * @brief Apply the transformation in place: x' = (x - center) / scale.
     *
     * @param X Input/output matrix to transform.
     */
    void transform_inplace(Eigen::Map<Eigen::MatrixXd>& X) const;

    /**
     * @brief Apply the inverse transformation in place: x = x' * scale + center.
     *
     * @param X_scaled Input/output matrix, as transform_inplace() left it.
     */
    void inverse_transform_inplace(Eigen::Map<Eigen::MatrixXd>& X_scaled) const;

    /**
     * @brief Fit and transform in one call (R's scale()).
     *
     * @param X Input/output matrix; fitted read-only, then transformed in place.
     * @param thresh Minimum scale statistic (see fit()).
     *
     * @return Reference to the transformer for chaining.
     */
    DataTransformer& fit_transform_inplace(Eigen::Map<Eigen::MatrixXd>& X,
                                           double thresh = 1e-12) {
        fit(X, thresh);
        transform_inplace(X);
        return *this;
    }

    /**
     * @brief Return a transformed copy of X: x' = (x - center) / scale. X stays unchanged.
     *
     * @param X Input matrix (n_samples x n_features).
     *
     * @return The transformed copy.
     */
    Eigen::MatrixXd transform(const Eigen::Ref<const Eigen::MatrixXd>& X) const {
        Eigen::MatrixXd out = X;
        Eigen::Map<Eigen::MatrixXd> out_map(out.data(), out.rows(), out.cols());
        transform_inplace(out_map);
        return out;
    }

    /**
     * @brief Return an inverse-transformed copy: x = x' * scale + center. The input stays unchanged.
     *
     * @param X_scaled Matrix that transform() returned (n_samples x n_features).
     *
     * @return The copy on the original scale.
     */
    Eigen::MatrixXd inverse_transform(const Eigen::Ref<const Eigen::MatrixXd>& X_scaled) const {
        Eigen::MatrixXd out = X_scaled;
        Eigen::Map<Eigen::MatrixXd> out_map(out.data(), out.rows(), out.cols());
        inverse_transform_inplace(out_map);
        return out;
    }

    /**
     * @brief Fit on X, then return a transformed copy of it. X stays unchanged.
     *
     * @param X Input matrix (n_samples x n_features).
     * @param thresh Minimum scale statistic (see fit()).
     *
     * @return The transformed copy.
     */
    Eigen::MatrixXd fit_transform(const Eigen::Ref<const Eigen::MatrixXd>& X, double thresh = 1e-12) {
        fit(X, thresh);
        return transform(X);
    }

    // ========================================================================
    // Accessors
    // ========================================================================

    /** @brief Get per-column centers (zeros if `center` is disabled).
     *  @throws std::logic_error if called before fit(). */
    const Eigen::VectorXd& get_centers() const {
        require_fitted("get_centers");
        return centers_;
    }

    /** @brief Get per-column scale factors (ones if `scale` is disabled).
     *  @throws std::logic_error if called before fit(). */
    const Eigen::VectorXd& get_scales() const {
        require_fitted("get_scales");
        return scales_;
    }

    /** @brief Whether columns are centered. */
    bool get_center() const noexcept { return center_; }

    /** @brief Whether columns are scaled. */
    bool get_scale() const noexcept { return scale_; }

    /** @brief The thread budget of the column passes. */
    int get_num_threads() const noexcept { return n_threads_; }

    /** @brief Set the thread budget of the column passes (>= 1). */
    void set_num_threads(int n_threads) {
        if (n_threads < 1) {
            throw std::invalid_argument(
                get_name() + ": n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        n_threads_ = n_threads;
    }

    /** @brief Get transformer name for serialization */
    virtual std::string get_name() const = 0;

    /** @brief Get indices of degenerate columns (empty if none).
     *  @throws std::logic_error if called before fit(). */
    const std::vector<std::size_t>& get_dropped_indices() const {
        require_fitted("get_dropped_indices");
        return dropped_indices_;
    }

    /** @brief Check if transformer has been fitted */
    bool is_fitted() const noexcept {
        return fitted_;
    }

    /** @brief Refuse the getter of a fitted quantity before fit().
     *  @throws std::logic_error if the scaler is not fitted. */
    void require_fitted(const char* getter) const {
        if (!fitted_) {
            throw std::logic_error(get_name() + ": " + getter + "() called before fit().");
        }
    }

    // ========================================================================
    // De-/Serialization (Public Interface)
    // ========================================================================

    /**
     * @brief Save the transformer state to a binary file.
     *
     * @param filename Path to output file.
     * @throws std::runtime_error if the file cannot be opened.
     */
    void save(const std::string& filename) const {
        std::ofstream ofs(filename, std::ios::binary);
        if (!ofs) {
            throw std::runtime_error(
                get_name() + ": save(): cannot open '" + filename + "' for writing.");
        }
        cereal::PortableBinaryOutputArchive archive(ofs);
        std::string type_name = get_name();
        archive(CEREAL_NVP(type_name));
        serialize_to(archive);
    }

    /**
     * @brief Load the transformer state from a binary file.
     *
     * @param filename Path to input file.
     * @details A load that throws leaves the scaler as it was.
     *
     * @throws std::runtime_error if the file cannot be opened, the stored type
     *         does not match, the file is damaged (centers and scales of other
     *         lengths, a dropped index beyond them), or the loaded state is not
     *         fitted.
     */
    void load(const std::string& filename) {
        std::ifstream ifs(filename, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error(
                get_name() + ": load(): cannot open '" + filename + "' for reading.");
        }
        // The state before the load, read back when the load throws
        std::stringstream before;
        {
            cereal::PortableBinaryOutputArchive snapshot(before);
            serialize_to(snapshot);
        }
        try {
            trex::utils::serialization::load_checked(
                ifs, get_name() + ": load() of '" + filename + "'", [this](auto& archive) {
                    std::string type_name;
                    archive(CEREAL_NVP(type_name));
                    if (type_name != get_name()) {
                        throw std::runtime_error(
                            get_name() + ": load(): the file holds a '" + type_name +
                            "' and not a '" + get_name() + "'.");
                    }
                    serialize_from(archive);
                    check_loaded_lengths_();
                });
            if (!is_fitted()) {
                throw std::runtime_error(get_name() + ": load(): the file holds a scaler that is not fitted.");
            }
        } catch (...) {
            trex::utils::serialization::load_checked(
                before, get_name() + ": load()", [this](auto& archive) { serialize_from(archive); });
            throw;
        }
    }

protected:

    // ========================================================================
    // De-/Serialization
    // ========================================================================

    /** @brief Write the full (base + derived) state to an output archive. */
    virtual void serialize_to(cereal::PortableBinaryOutputArchive& archive) const = 0;

    /** @brief Read the full (base + derived) state from an input archive. */
    virtual void serialize_from(trex::utils::serialization::CheckedInputArchive& archive) = 0;

    /** @brief Refuse loaded centers and scales of other lengths, or a dropped index beyond them: a
     *  transform reads centers_[j] for every column of scales_.
     *  @throws cereal::Exception, which load() reports as a damaged file. */
    void check_loaded_lengths_() const {
        if (centers_.size() != scales_.size()) {
            throw cereal::Exception("it holds " + std::to_string(centers_.size()) + " centers and " +
                                    std::to_string(scales_.size()) + " scales.");
        }
        for (const std::size_t j : dropped_indices_) {
            if (j >= static_cast<std::size_t>(scales_.size())) {
                throw cereal::Exception("it holds the dropped column " + std::to_string(j) + " of " +
                                        std::to_string(scales_.size()) + " columns.");
            }
        }
    }

    /**
     * @brief Serialize the base-class state.
     *
     * @note Derived classes call this first inside their template serialize().
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(CEREAL_NVP(centers_),
                CEREAL_NVP(scales_),
                CEREAL_NVP(center_),
                CEREAL_NVP(scale_),
                CEREAL_NVP(dropped_indices_),
                CEREAL_NVP(fitted_)
            );
    }

    // Grant Cereal access
    friend class cereal::access;
};

// ===================================================================================
} /* End of namespace scaler_methods */
} /* End of namespace ml_methods */
} /* End of namespace trex */
// ===================================================================================
#endif /* End of ML_METHODS_SCALER_METHODS_DATA_TRANSFORMER_HPP */
