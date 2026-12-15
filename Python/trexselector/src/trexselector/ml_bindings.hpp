// =====================================================================================
// ml_bindings.hpp - C++ bindings for machine learning utilities used in TRexSelector.
// =====================================================================================
#ifndef TREX_PYTHON_ML_BINDINGS_HPP
#define TREX_PYTHON_ML_BINDINGS_HPP
// =====================================================================================
/**
 * @file ml_bindings.hpp
 *
 * @brief Pybind11 bindings for machine learning utilities used in the T-Rex Selector
 *        package.
 *
 * @details This file defines pybind11 bindings for various machine learning utilities
 *          that are used across different components of the T-Rex Selector, such as:
 *          - Data standardization
 *          - Ridge regression model selection
 *          - Singular value decomposition (SVD)
 *          - Principal component analysis (PCA)
 *          - Ridge regression
 *          The bindings are organized into a function `bind_ml_methods` that can be
 *          called from the main binding module to expose these utilities to Python.
 */
// =====================================================================================

// pybind11 includes
#include <optional>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

// the design argument that is read without a copy
#include "design_views.hpp"

// ml_methods includes
#include <ml_methods/scaler_methods/z_score_scaler.hpp>
#include <ml_methods/scaler_methods/lp_norm_scaler.hpp>
#include <ml_methods/scaler_methods/data_transformer.hpp>
// ml_methods includes (model_selection: the former ridge_cv/ridge_gcv were
// moved to TRex_Research; the SVD-path ridge CV and the CCD elastic-net remain)
#include <ml_methods/model_selection/ridge_cv_svd.hpp>
#include <ml_methods/model_selection/enet_cv_ccd.hpp>
#include <ml_methods/svd/svd.hpp>
#include <ml_methods/pca/pca.hpp>
#include <ml_methods/ridge_regression/ridge.hpp>

// =====================================================================================

namespace py = pybind11;

// =====================================================================================

/**
 * @brief The scalers' transform(), fit_transform() and inverse_transform() of the
 *        library, which return copies, beside the zero-copy `*_inplace` methods.
 *
 * @details A `const Eigen::Ref<const Eigen::MatrixXd>&` parameter accepts any
 *          2-D float64 numpy array regardless of memory order — pybind copies
 *          when the layout/dtype does not match — so the caller's array is
 *          never mutated. Returning an `Eigen::MatrixXd` by value yields a
 *          fresh (column-major) numpy array. This restores the natural
 *          "transform and assign" idiom (`Xt = scaler.transform(X)`) that the
 *          in-place API cannot offer, and sidesteps the requirement that the
 *          input be a writeable Fortran-ordered buffer.
 */
template <typename Scaler>
Eigen::MatrixXd scaler_transform_copy(Scaler& self,
                                      const Eigen::Ref<const Eigen::MatrixXd>& X) {
    return self.transform(X);
}

template <typename Scaler>
Eigen::MatrixXd scaler_fit_transform_copy(Scaler& self,
                                          const Eigen::Ref<const Eigen::MatrixXd>& X,
                                          double thresh) {
    return self.fit_transform(X, thresh);
}

template <typename Scaler>
Eigen::MatrixXd scaler_inverse_transform_copy(const Scaler& self,
                                              const Eigen::Ref<const Eigen::MatrixXd>& X) {
    return self.inverse_transform(X);
}

/**
 * @brief Bind machine learning methods to a Python module.
 *
 * @param m The Python module to which the methods will be bound.
 */
inline void bind_ml_methods(py::module& m) {

    // =================================================================================
    // Data Standardization bindings
    // =================================================================================
    using namespace trex::ml_methods::scaler_methods;

    // Abstract DataTransformer can't bind easily without trampoline class.

    /**
     * @brief Standardizes features by removing the mean and scaling to unit variance.
     *
     * @details This scaler provides similar functionality to
     *          `sklearn.preprocessing.StandardScaler` with R's scale() argument
     *          names: `center` subtracts the column mean, `scale` divides by the
     *          Bessel-corrected SD (around 0 when `center` is disabled, as in R).
     *          It computes the statistics on a training set so they can later be
     *          applied to a validation or test set via `transform_inplace`.
     *
     * @note Two families of methods are provided. The `transform` /
     *       `fit_transform` / `inverse_transform` methods accept an array of
     *       any memory order and RETURN a new transformed array, leaving the
     *       input untouched (the ergonomic default). The `*_inplace` methods
     *       mutate the passed array directly (zero-copy) and therefore require
     *       a writeable Fortran-ordered float64 array (e.g. np.asfortranarray(X)).
     *       fit() reads its array without a copy and refuses another layout or type.
     */
    py::class_<ZScoreScaler>(m, "ZScoreScaler",
        "Column standardization: center subtracts the column mean, scale divides by the\n"
        "Bessel-corrected standard deviation (around 0 when center is off).\n"
        "\n"
        "A column whose scale statistic lies below thresh of fit() (an absolute bound, 1e-12\n"
        "unless given) keeps the scale 1: it is centered and not divided, and\n"
        "get_dropped_indices() names it. PCA and RidgeCV keep a constant column by rules of\n"
        "their own, which their classes describe.\n")
        .def(py::init([](bool center, bool scale, std::optional<int> n_threads) {
                 return ZScoreScaler(center, scale,
                                     n_threads.value_or(trex::utils::openmp::get_num_threads()));
             }),
             py::arg("center") = true, py::arg("scale") = true,
             py::arg("n_threads") = py::none(),
             "n_threads: the thread budget of the column passes (None: the library's "
             "default budget, utils.get_num_threads(), initially 1).")
        .def("set_num_threads", &ZScoreScaler::set_num_threads, py::arg("n_threads"),
             "Set the thread budget of the column passes (>= 1).")
        .def("get_num_threads", &ZScoreScaler::get_num_threads,
             "The thread budget of the column passes.")
        .def("fit",
            [](ZScoreScaler& self, const DesignArgument& X, double thresh) -> ZScoreScaler& {
                // X is read as it is: an array that needs a copy is refused
                self.fit(X.ref("X"), thresh);
            return self;
        }, py::arg("X"), py::arg("thresh") = 1e-12,
           py::return_value_policy::reference_internal,
           ("Compute the centers and the scales of the columns of X and return the scaler." +
            kConstDesignDoc).c_str())
        .def("transform", &scaler_transform_copy<ZScoreScaler>, py::arg("X"),
             "Return a scaled copy of X (any memory order accepted; X unchanged).")
        .def("fit_transform", &scaler_fit_transform_copy<ZScoreScaler>,
             py::arg("X"), py::arg("thresh") = 1e-12,
             "Fit on X, then return a scaled copy (any memory order; X unchanged).")
        .def("inverse_transform", &scaler_inverse_transform_copy<ZScoreScaler>,
             py::arg("X_scaled"),
             "Return an unscaled copy of X_scaled (any memory order; input unchanged).")
        .def("transform_inplace",
            [](ZScoreScaler& self, Eigen::Ref<Eigen::MatrixXd> X) {
            Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
            self.transform_inplace(X_map);
        }, py::arg("X"),
           "Scale X in place: x' = (x - center) / scale. X is a writeable Fortran-ordered float64 array, "
           "and no copy is made.")
        .def("inverse_transform_inplace",
            [](const ZScoreScaler& self, Eigen::Ref<Eigen::MatrixXd> X) {
            Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
            self.inverse_transform_inplace(X_map);
        }, py::arg("X_scaled"),
           "Undo the scaling in place: x = x' * scale + center. X_scaled is a writeable Fortran-ordered "
           "float64 array, as transform_inplace() left it.")
        .def("fit_transform_inplace",
            [](ZScoreScaler& self, Eigen::Ref<Eigen::MatrixXd> X, double thresh) -> ZScoreScaler& {
            Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
            self.fit_transform_inplace(X_map, thresh);
            return self;
        }, py::arg("X"), py::arg("thresh") = 1e-12,
           py::return_value_policy::reference_internal,
           "Fit on X, then scale it in place, and return the scaler. X is a writeable Fortran-ordered "
           "float64 array.")
        .def("is_fitted", &ZScoreScaler::is_fitted,
             "Whether the scaler has been fitted.")
        .def("get_dropped_indices", &ZScoreScaler::get_dropped_indices,
             "Indices of the degenerate columns, counted from 0 (empty if none): the columns whose scale statistic "
             "lies below thresh of fit(). Raises RuntimeError before fit().")
        .def("get_centers", &ZScoreScaler::get_centers,
             "The centers of the columns (zeros if center is off). Raises RuntimeError before fit().")
        .def("get_scales", &ZScoreScaler::get_scales,
             "The scale factors of the columns (ones if scale is off). Raises RuntimeError before fit().")
        .def("get_center", &ZScoreScaler::get_center,
             "Whether the columns are centered.")
        .def("get_scale", &ZScoreScaler::get_scale,
             "Whether the columns are scaled.")
        .def("save", &ZScoreScaler::save, py::arg("filename"),
             "Save the state of the scaler to a binary file. Raises RuntimeError if the file cannot be opened.")
        .def("load", &ZScoreScaler::load, py::arg("filename"),
             "Load the state of a scaler from a binary file. Raises RuntimeError if the file cannot be opened,\n"
             "holds another type of scaler or holds a scaler that is not fitted.");


    /**
     * @brief Defines the type of mathematical norm used for Lp-normalization.
     *
     * @details Contains L1 (sum of absolute values) and L2 (Euclidean norm) options.
     */
    py::enum_<LpNormScaler::NormType>(m, "NormType", "Norm of LpNormScaler.")
        .value("L1", LpNormScaler::NormType::L1, "Sum of the absolute values.")
        .value("L2", LpNormScaler::NormType::L2, "Euclidean norm.")
        .export_values();


    /**
     * @brief Scales input features to unit norm based on the chosen L1 or L2 formulation.
     *
     * @details Depending on the chosen `NormType`, this scaler normalizes the data such
     *          that the Lp norm of each column is exactly one. The `center`/`scale`
     *          switches follow R's scale(): the norm is computed around the applied
     *          center (around 0 when `center` is disabled).
     *
     * @note Two families of methods are provided. The `transform` /
     *       `fit_transform` / `inverse_transform` methods accept an array of
     *       any memory order and RETURN a new transformed array, leaving the
     *       input untouched (the ergonomic default). The `*_inplace` methods
     *       mutate the passed array directly (zero-copy) and therefore require
     *       a writeable Fortran-ordered float64 array (e.g. np.asfortranarray(X)).
     *       fit() reads its array without a copy and refuses another layout or type.
     */
    py::class_<LpNormScaler>(m, "LpNormScaler",
        "Column normalization: center subtracts the column mean, scale divides by the L1 or the\n"
        "L2 norm of the column.\n"
        "\n"
        "A column whose scale statistic lies below thresh of fit() (an absolute bound, 1e-12\n"
        "unless given) keeps the scale 1: it is centered and not divided, and\n"
        "get_dropped_indices() names it. PCA and RidgeCV keep a constant column by rules of\n"
        "their own, which their classes describe.\n")
        .def(py::init([](LpNormScaler::NormType norm_type, bool center, bool scale,
                         std::optional<int> n_threads) {
                 return LpNormScaler(norm_type, center, scale,
                                     n_threads.value_or(trex::utils::openmp::get_num_threads()));
             }),
             py::arg("norm_type") = LpNormScaler::NormType::L2,
             py::arg("center") = true,
             py::arg("scale") = true,
             py::arg("n_threads") = py::none(),
             "n_threads: the thread budget of the column passes (None: the library's "
             "default budget, utils.get_num_threads(), initially 1).")
        .def("set_num_threads", &LpNormScaler::set_num_threads, py::arg("n_threads"),
             "Set the thread budget of the column passes (>= 1).")
        .def("get_num_threads", &LpNormScaler::get_num_threads,
             "The thread budget of the column passes.")
        .def("fit", [](LpNormScaler& self,
            const DesignArgument& X, double thresh) -> LpNormScaler& {
                // X is read as it is: an array that needs a copy is refused
                self.fit(X.ref("X"), thresh);
                return self;
        }, py::arg("X"), py::arg("thresh") = 1e-12,
           py::return_value_policy::reference_internal,
           ("Compute the centers and the norms of the columns of X and return the scaler." +
            kConstDesignDoc).c_str())
        .def("transform", &scaler_transform_copy<LpNormScaler>, py::arg("X"),
             "Return a normalized copy of X (any memory order accepted; X unchanged).")
        .def("fit_transform", &scaler_fit_transform_copy<LpNormScaler>,
             py::arg("X"), py::arg("thresh") = 1e-12,
             "Fit on X, then return a normalized copy (any memory order; X unchanged).")
        .def("inverse_transform", &scaler_inverse_transform_copy<LpNormScaler>,
             py::arg("X_scaled"),
             "Return a denormalized copy of X_scaled (any memory order; input unchanged).")
        .def("transform_inplace",
             [](LpNormScaler& self, Eigen::Ref<Eigen::MatrixXd> X) {
            Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
            self.transform_inplace(X_map);
        }, py::arg("X"),
           "Scale X in place: x' = (x - center) / scale. X is a writeable Fortran-ordered float64 array, "
           "and no copy is made.")
        .def("inverse_transform_inplace",
             [](const LpNormScaler& self, Eigen::Ref<Eigen::MatrixXd> X) {
            Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
            self.inverse_transform_inplace(X_map);
        }, py::arg("X_scaled"),
           "Undo the scaling in place: x = x' * scale + center. X_scaled is a writeable Fortran-ordered "
           "float64 array, as transform_inplace() left it.")
        .def("fit_transform_inplace",
             [](LpNormScaler& self, Eigen::Ref<Eigen::MatrixXd> X, double thresh) -> LpNormScaler& {
            Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
            self.fit_transform_inplace(X_map, thresh);
            return self;
        }, py::arg("X"), py::arg("thresh") = 1e-12,
           py::return_value_policy::reference_internal,
           "Fit on X, then scale it in place, and return the scaler. X is a writeable Fortran-ordered "
           "float64 array.")
        .def("is_fitted", &LpNormScaler::is_fitted,
             "Whether the scaler has been fitted.")
        .def("get_dropped_indices", &LpNormScaler::get_dropped_indices,
             "Indices of the degenerate columns, counted from 0 (empty if none): the columns whose scale statistic "
             "lies below thresh of fit(). Raises RuntimeError before fit().")
        .def("get_centers", &LpNormScaler::get_centers,
             "The centers of the columns (zeros if center is off). Raises RuntimeError before fit().")
        .def("get_scales", &LpNormScaler::get_scales,
             "The norms of the columns (ones if scale is off). Raises RuntimeError before fit().")
        .def("get_center", &LpNormScaler::get_center,
             "Whether the columns are centered.")
        .def("get_scale", &LpNormScaler::get_scale,
             "Whether the columns are scaled.")
        .def("get_norm_type", &LpNormScaler::get_norm_type,
             "The norm of the scaler, NormType.L1 or NormType.L2.")
        .def("save", &LpNormScaler::save, py::arg("filename"),
             "Save the state of the scaler to a binary file. Raises RuntimeError if the file cannot be opened.")
        .def("load", &LpNormScaler::load, py::arg("filename"),
             "Load the state of a scaler from a binary file. Raises RuntimeError if the file cannot be opened,\n"
             "holds another type of scaler or holds a scaler that is not fitted.");

    // =================================================================================


    // =========================================================================
    // Model selection: Ridge CV (SVD path) and Elastic-Net (CCD path + CV)
    // =========================================================================
    using trex::ml_methods::model_selection::RidgeCV;
    using trex::ml_methods::model_selection::ElasticNet;
    using trex::ml_methods::model_selection::ElasticNetCV;

    /**
     * @brief K-fold cross-validated ridge regression (SVD path per fold).
     *
     * @details Selects the ridge penalty by K-fold CV over a log-spaced grid,
     *          returning glmnet-style lambda.min / lambda.1se. Mirrors the R
     *          RidgeCV R6 class. Indices are 0-based (add 1 for R parity).
     */
    py::class_<RidgeCV>(m, "RidgeCV",
        "K-fold cross-validated ridge regression (SVD path per fold).\n"
        "\n"
        "A column whose L2 norm after centering lies below 1e-10 times the largest column norm\n"
        "keeps the scale 1, on the full data and in every fold, so it is centered and not\n"
        "divided. The bound is relative and fixed, and no method names such a column. The\n"
        "scalers take an absolute bound from the caller and name the columns.\n"
        "\n"
        "References\n"
        "----------\n"
        "A. E. Hoerl and R. W. Kennard, \"Ridge regression: Biased estimation for nonorthogonal\n"
        "  problems,\" Technometrics, vol. 42, no. 1, pp. 80–86, 2000,\n"
        "  doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970 article in the Special 40th\n"
        "  Anniversary Issue).\n"
        "G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.\n")
        .def(py::init([](bool low_memory, std::optional<int> n_threads) {
                 RidgeCV cv(low_memory);
                 cv.set_num_threads(n_threads.value_or(trex::utils::openmp::get_num_threads()));
                 return cv;
             }),
             py::arg("low_memory") = false, py::arg("n_threads") = py::none(),
             "low_memory=True: the dual (kernel) fold engine — n x n kernels accumulated "
             "from column blocks of X read in place, no p-dimensional coefficients; same "
             "estimator, grid and rank rule, agreement to numerical precision; memory "
             "O(n^2) instead of O(n p), the route for p >> n. n_threads: the thread budget "
             "(None: the library's default budget, utils.get_num_threads(), initially 1). A fit runs "
             "its products at one Eigen thread, so its numbers are the same for every budget.")
        .def("set_num_threads", &RidgeCV::set_num_threads, py::arg("n_threads"),
             "Set the thread budget (>= 1). A fit runs at one Eigen thread, so the budget changes nothing.")
        .def("get_num_threads", &RidgeCV::get_num_threads,
             "The thread budget that set_num_threads() stored.")
        .def("set_low_memory", &RidgeCV::set_low_memory, py::arg("low_memory"),
             "Switch the fold engine; takes effect at the next fit().")
        .def("is_low_memory", &RidgeCV::is_low_memory,
             "Whether the kernel fold engine is selected.")
        .def("is_interpolating", &RidgeCV::is_interpolating,
             "Whether the smallest training fold has p >= n_train, so the lambda -> 0 end of the grid interpolates.")
        .def("is_selection_at_grid_edge", &RidgeCV::is_selection_at_grid_edge,
             "Whether lambda.min or lambda.1se sits on the first or last grid point.")
        .def("fit",
            [](RidgeCV& self, const DesignArgument& X,
               Eigen::Ref<const Eigen::VectorXd> y, int n_folds,
               Eigen::Index n_lambda, double lambda_ratio, unsigned int seed)
               -> RidgeCV& {
                self.fit(X.ref("X"), y, n_folds, n_lambda, lambda_ratio, seed);
                return self;
            },
            py::arg("X"), py::arg("y"), py::arg("n_folds") = 10,
            py::arg("n_lambda") = 100, py::arg("lambda_ratio") = 1000.0,
            py::arg("seed") = 0, py::return_value_policy::reference_internal,
            ("Fit K-fold CV over a log-spaced ridge grid." + kConstDesignDoc).c_str())
        .def("get_cv_min", &RidgeCV::get_cv_min,
             "lambda minimizing mean CV MSE, on the scale of the grid of get_lambdas(). It is not the lambda2 "
             "of a T-Rex selector: T-Rex+GVS multiplies the pick of its rule by p / 2 to get its lambda2, and "
             "by n - 1 as well under ScalingMode.ZSCORE.")
        .def("get_cv_1se", &RidgeCV::get_cv_1se,
             "Largest lambda within 1 SE of the min, on the scale of get_cv_min().")
        .def("get_index_min", &RidgeCV::get_index_min, "0-based index of lambda.min.")
        .def("get_index_1se", &RidgeCV::get_index_1se, "0-based index of lambda.1se.")
        .def("get_lambdas", &RidgeCV::get_lambdas, "Lambda grid used (ascending).")
        .def("get_cv_mse", &RidgeCV::get_cv_mse, "Mean CV MSE per lambda.")
        .def("get_cv_sem", &RidgeCV::get_cv_sem, "Standard error of the CV MSE per lambda.");

    /**
     * @brief Elastic-net coordinate-descent path (glmnet-equivalent).
     *
     * @details Fits the EN coefficient path over an auto-generated glmnet-style
     *          lambda grid, or over an explicit grid via fit_grid(). Reports
     *          coefficients in the ORIGINAL predictor scale, intercepts, the
     *          deviance-ratio path, and predictions for new data.
     */
    py::class_<ElasticNet>(m, "ElasticNet",
        "Elastic-net coordinate-descent path (glmnet-equivalent).\n"
        "\n"
        "References\n"
        "----------\n"
        "H. Zou and T. Hastie, \"Regularization and variable selection via the elastic net,\" J. R.\n"
        "  Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,\n"
        "  doi: 10.1111/j.1467-9868.2005.00503.x.\n"
        "J. Friedman, T. Hastie, and R. Tibshirani, \"Regularization paths for generalized linear\n"
        "  models via coordinate descent,\" J. Stat. Softw., vol. 33, no. 1, pp. 1–22, 2010,\n"
        "  doi: 10.18637/jss.v033.i01.\n")
        .def(py::init([](bool low_memory, std::optional<int> n_threads) {
                 ElasticNet path(low_memory);
                 path.set_num_threads(n_threads.value_or(trex::utils::openmp::get_num_threads()));
                 return path;
             }),
             py::arg("low_memory") = false, py::arg("n_threads") = py::none(),
             "low_memory=False (default): the coordinate descent runs on a centered and "
             "standardized working copy of X (one n x p matrix while fitting). "
             "low_memory=True: it runs on X itself through the caller's view (a "
             "MemoryMappedMatrix.to_numpy() view included) with no allocation of the size "
             "of X; same estimator and grid, the two engines agree to rounding (about "
             "1e-12 in the coefficients). n_threads: the thread budget of the fit's matrix "
             "products (None: the library's default budget, utils.get_num_threads(), "
             "initially 1).")
        .def("set_num_threads", &ElasticNet::set_num_threads, py::arg("n_threads"),
             "Set the thread budget of the fit's matrix products (>= 1).")
        .def("get_num_threads", &ElasticNet::get_num_threads,
             "The thread budget of the fit's matrix products.")
        .def("set_low_memory", &ElasticNet::set_low_memory, py::arg("low_memory"),
             "Switch the engine; takes effect at the next fit().")
        .def("is_low_memory", &ElasticNet::is_low_memory,
             "Whether the raw-X (no working copy) engine is selected.")
        .def("fit",
            [](ElasticNet& self, const DesignArgument& X,
               Eigen::Ref<const Eigen::VectorXd> y, double alpha,
               Eigen::Index n_lambda, double lambda_min_ratio, bool standardize,
               bool intercept, bool use_strong_rule, int max_iter, double tol)
               -> ElasticNet& {
                self.fit(X.ref("X"), y, alpha, n_lambda, lambda_min_ratio, standardize,
                         intercept, use_strong_rule, max_iter, tol);
                return self;
            },
            py::arg("X"), py::arg("y"), py::arg("alpha") = 1.0,
            py::arg("n_lambda") = 100, py::arg("lambda_min_ratio") = -1.0,
            py::arg("standardize") = true, py::arg("intercept") = true,
            py::arg("use_strong_rule") = false, py::arg("max_iter") = 100000,
            py::arg("tol") = 1e-7, py::return_value_policy::reference_internal,
            ("Fit the EN path over an auto-generated glmnet-style lambda grid "
             "(alpha: 1 = lasso, 0 = ridge)." + kConstDesignDoc).c_str())
        .def("fit_grid",
            [](ElasticNet& self, const DesignArgument& X,
               Eigen::Ref<const Eigen::VectorXd> y,
               Eigen::Ref<const Eigen::VectorXd> lambda_grid, double alpha,
               bool standardize, bool intercept, bool use_strong_rule,
               int max_iter, double tol) -> ElasticNet& {
                self.fit_grid(X.ref("X"), y, lambda_grid, alpha, standardize, intercept,
                              use_strong_rule, max_iter, tol);
                return self;
            },
            py::arg("X"), py::arg("y"), py::arg("lambda_grid"),
            py::arg("alpha") = 1.0, py::arg("standardize") = true,
            py::arg("intercept") = true, py::arg("use_strong_rule") = false,
            py::arg("max_iter") = 100000, py::arg("tol") = 1e-7,
            py::return_value_policy::reference_internal,
            ("Fit the EN path at an explicit lambda grid (sorted descending "
             "internally); use to evaluate at exactly glmnet's lambda sequence." + kConstDesignDoc).c_str())
        .def("get_coef", &ElasticNet::get_coef,
             "Coefficient path in original predictor scale (p x n_lambda).")
        .def("get_intercepts", &ElasticNet::get_intercepts,
             "Intercept per lambda (zero if intercept=False).")
        .def("get_lambdas", &ElasticNet::get_lambdas, "Lambda grid used (descending).")
        .def("get_dev_ratio", &ElasticNet::get_dev_ratio,
             "Fraction of null deviance explained per fitted lambda (glmnet %Dev).")
        .def("get_converged", &ElasticNet::get_converged,
             "True if every lambda reached the convergence tolerance.")
        .def("get_num_nonconverged", &ElasticNet::get_num_nonconverged,
             "Number of lambda points that hit max_iter without converging.")
        .def("predict",
            [](const ElasticNet& self, const DesignArgument& X_new) {
                return self.predict(X_new.ref("X_new"));
            },
            py::arg("X_new"),
            ("Predictions per lambda: (X_new @ coef) + intercept." + kConstDesignDoc).c_str());

    /**
     * @brief K-fold cross-validated elastic net (coordinate-descent per fold).
     *
     * @details Selects the elastic-net penalty by K-fold CV over a shared
     *          glmnet-style grid, returning lambda.min / lambda.1se. The mixing
     *          alpha defaults to 0 (ridge), matching the C++ default. Indices
     *          are 0-based (add 1 for R parity).
     */
    py::class_<ElasticNetCV>(m, "ElasticNetCV",
        "K-fold cross-validated elastic net (coordinate-descent per fold).\n"
        "\n"
        "References\n"
        "----------\n"
        "H. Zou and T. Hastie, \"Regularization and variable selection via the elastic net,\" J. R.\n"
        "  Stat. Soc. Ser. B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005,\n"
        "  doi: 10.1111/j.1467-9868.2005.00503.x.\n"
        "J. Friedman, T. Hastie, and R. Tibshirani, \"Regularization paths for generalized linear\n"
        "  models via coordinate descent,\" J. Stat. Softw., vol. 33, no. 1, pp. 1–22, 2010,\n"
        "  doi: 10.18637/jss.v033.i01.\n"
        "R. Tibshirani, J. Bien, J. Friedman, T. Hastie, N. Simon, J. Taylor, and R. J.\n"
        "  Tibshirani, \"Strong rules for discarding predictors in lasso-type problems,\" J. R.\n"
        "  Stat. Soc. Ser. B Stat. Methodol., vol. 74, no. 2, pp. 245–266, 2012,\n"
        "  doi: 10.1111/j.1467-9868.2011.01004.x.\n"
        "L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, Classification and regression\n"
        "  trees. Wadsworth, Belmont, CA, 1984.\n")
        .def(py::init([](bool low_memory, std::optional<int> n_threads) {
                 ElasticNetCV cv(low_memory);
                 cv.set_num_threads(n_threads.value_or(trex::utils::openmp::get_num_threads()));
                 return cv;
             }),
             py::arg("low_memory") = false, py::arg("n_threads") = py::none(),
             "low_memory=True runs the full-data fit and every fold on X itself with a 0/1 "
             "training mask (no allocation of the size of X); see ElasticNet. n_threads: "
             "the thread budget (None: the library's default budget, utils.get_num_threads(), "
             "initially 1). The fit and its folds run their products at one Eigen thread, so the "
             "numbers are the same for every budget.")
        .def("set_num_threads", &ElasticNetCV::set_num_threads, py::arg("n_threads"),
             "Set the thread budget (>= 1). The fit and its folds run at one Eigen thread, so the budget "
             "changes nothing.")
        .def("get_num_threads", &ElasticNetCV::get_num_threads,
             "The thread budget that set_num_threads() stored.")
        .def("set_low_memory", &ElasticNetCV::set_low_memory, py::arg("low_memory"),
             "Switch the engine; takes effect at the next fit().")
        .def("is_low_memory", &ElasticNetCV::is_low_memory,
             "Whether the raw-X engine is selected.")
        .def("is_selection_at_grid_edge", &ElasticNetCV::is_selection_at_grid_edge,
             "Whether lambda.min or lambda.1se sits on the first or last grid point.")
        .def("is_grid_truncated", &ElasticNetCV::is_grid_truncated,
             "Whether the deviance rules stopped the path before the requested n_lambda.")
        .def("fit",
            [](ElasticNetCV& self, const DesignArgument& X,
               Eigen::Ref<const Eigen::VectorXd> y, double alpha, int n_folds,
               Eigen::Index n_lambda, double lambda_min_ratio, unsigned int seed,
               bool standardize, bool intercept, int max_iter, double tol)
               -> ElasticNetCV& {
                self.fit(X.ref("X"), y, alpha, n_folds, n_lambda, lambda_min_ratio, seed,
                         standardize, intercept, max_iter, tol);
                return self;
            },
            py::arg("X"), py::arg("y"), py::arg("alpha") = 0.0,
            py::arg("n_folds") = 10, py::arg("n_lambda") = 100,
            py::arg("lambda_min_ratio") = -1.0, py::arg("seed") = 0,
            py::arg("standardize") = true, py::arg("intercept") = true,
            py::arg("max_iter") = 100000, py::arg("tol") = 1e-7,
            py::return_value_policy::reference_internal,
            ("Fit K-fold CV over a glmnet-style EN grid (alpha: 1 = lasso, "
             "0 = ridge)." + kConstDesignDoc).c_str())
        .def("get_cv_min", &ElasticNetCV::get_cv_min,
             "lambda minimizing mean CV MSE, on the scale of glmnet. At alpha = 0 the same holds as for "
             "RidgeCV: it is not the lambda2 of a T-Rex selector, and T-Rex+GVS multiplies the pick of its "
             "rule by p / 2 to get its lambda2, and by n - 1 as well under ScalingMode.ZSCORE.")
        .def("get_cv_1se", &ElasticNetCV::get_cv_1se,
             "Largest lambda within 1 SE of the min, on the scale of get_cv_min().")
        .def("get_index_min", &ElasticNetCV::get_index_min, "0-based index of lambda.min.")
        .def("get_index_1se", &ElasticNetCV::get_index_1se, "0-based index of lambda.1se.")
        .def("get_lambdas", &ElasticNetCV::get_lambdas, "Lambda grid used (descending).")
        .def("get_cv_mse", &ElasticNetCV::get_cv_mse, "Mean CV MSE per lambda.")
        .def("get_cv_sem", &ElasticNetCV::get_cv_sem, "Standard error of the CV MSE per lambda.");


    // =================================================================================
    // SVD Solver
    // =================================================================================
    using namespace trex::ml_methods::svd;

    /**
     * @brief Container for a truncated SVD decomposition.
     *
     * @details Returned by SVD::compute(). Holds U (n × M), S (M), V (p × M).
     */
    py::class_<SVDResult>(m, "SVDResult",
        "Truncated SVD of a matrix, the result of SVD.compute(): U (n x M), S (M) and V (p x M).")
        .def(py::init<>())
        .def_readonly("U", &SVDResult::U, "Left singular vectors (n x M), read-only.")
        .def_readonly("S", &SVDResult::S, "Singular values (M), read-only.")
        .def_readonly("V", &SVDResult::V, "Right singular vectors (p x M), read-only.");

    /**
     * @brief Computes the top-M truncated SVD of a matrix.
     *
     * @details Dispatches among direct (tall), Gram (wide), and randomized paths
     *          based on matrix shape.
     */
    py::class_<SVD>(m, "SVD",
        "Computes the top-M truncated SVD of a matrix.\n"
        "\n"
        "References\n"
        "----------\n"
        "G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.\n")
        .def(py::init<>())
        .def(py::init([](Eigen::Index min_dim_thresh, Eigen::Index block_size,
                         std::optional<int> n_threads) {
                 return SVD(min_dim_thresh, block_size,
                                  n_threads.value_or(trex::utils::openmp::get_num_threads()));
             }),
             py::arg("min_dim_thresh") = 10000, py::arg("block_size") = 1024,
             py::arg("n_threads") = py::none(),
             "n_threads: the thread budget of the matrix products (None: the library's "
             "default budget, utils.get_num_threads(), initially 1). "
             "Dispatch thresholds: the direct Jacobi path copies X "
             "and computes every singular triplet; when min(n, p) exceeds min_dim_thresh "
             "and M < min(n, p) / 10 the randomized path runs two block-wise passes over X "
             "(no copy; the route for a memory-mapped X), and p > 2n always takes the Gram "
             "path. Lowering min_dim_thresh selects the randomized path for smaller "
             "designs; block_size is the column block of the block-wise passes.")
        .def("set_num_threads", &SVD::set_num_threads, py::arg("n_threads"),
             "Set the thread budget of the matrix products (>= 1).")
        .def("get_num_threads", &SVD::get_num_threads,
             "The thread budget of the matrix products.")
        .def("compute",
            [](SVD& self, const DesignArgument& X, Eigen::Index M) {
                return self.compute(X.ref("X"), M);
            },
            py::arg("X"), py::arg("M"),
            ("The top M singular triplets of X, as an SVDResult." + kConstDesignDoc).c_str());


    // =================================================================================
    // PCA
    // =================================================================================
    using namespace trex::ml_methods::pca;

    /**
     * @brief Container for a PCA fit result.
     *
     * @details Holds Z (n × M scores), V (p × M loadings), and explained_variance (M).
     */
    py::class_<PCAResult>(m, "PCAResult",
        "Result of PCA.fit(): the scores Z (n x M), the loadings V (p x M) and explained_variance (M).")
        .def(py::init<>())
        .def_readonly("Z", &PCAResult::Z, "Scores (n x M), read-only.")
        .def_readonly("V", &PCAResult::V, "Loadings (p x M), read-only.")
        .def_readonly("explained_variance", &PCAResult::explained_variance,
                      "Explained variance of each component (M), read-only.");

    /**
     * @brief Principal component analysis: the settings in the constructor, the data in fit().
     *
     * @details fit(X, M) preprocesses a writable X in place, and restore() or the end of the
     *          object gives X back. A read-only X is fitted without a write when center and
     *          normalize are off.
     */
    py::class_<PCA>(m, "PCA",
        "Principal component analysis by a truncated SVD. The constructor takes the settings,\n"
        "and fit(X, M) takes the data. fit() centers and normalizes a writable X in place, and\n"
        "restore() or the end of the object gives X back.\n"
        "\n"
        "With normalize=True a column whose L2 norm after centering lies below 1e-10 keeps the\n"
        "norm 1, so it is not divided. The bound is absolute and fixed, and no method names such\n"
        "a column. The scalers take their bound from the caller and name the columns.\n"
        "\n"
        "References\n"
        "----------\n"
        "G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.\n")
        .def(py::init([](bool center, bool normalize, std::optional<int> n_threads) {
                 return std::make_unique<PCA>(
                     center, normalize, n_threads.value_or(trex::utils::openmp::get_num_threads()));
             }),
             py::arg("center") = true, py::arg("normalize") = true,
             py::arg("n_threads") = py::none(),
             "n_threads: the thread budget of the matrix products of fit() and transform() "
             "(None: the library's default budget, utils.get_num_threads(), initially 1).")
        .def("set_num_threads", &PCA::set_num_threads, py::arg("n_threads"),
             "Set the thread budget of fit() and transform() (>= 1).")
        .def("get_num_threads", &PCA::get_num_threads,
             "The thread budget of the matrix products.")
        .def("fit",
            [](PCA& self, Eigen::Ref<Eigen::MatrixXd> X, Eigen::Index M) {
                return self.fit(X, M);
            },
            py::arg("X"), py::arg("M"), py::keep_alive<1, 2>(),
            "Fit the top M components of X (n x p, float64, Fortran order). A writable X is centered\n"
            "and normalized in place and stays so until restore() or the end of the object. A second\n"
            "fit() gives the matrix of the first one back and fits the new data.")
        .def("fit",
            [](PCA& self, const DesignArgument& X, Eigen::Index M) {
                return self.fit_read_only(X.ref("X"), M);
            },
            py::arg("X"), py::arg("M"), py::keep_alive<1, 2>(),
            "A read-only X, such as a memory-mapped array opened for reading, is fitted without a\n"
            "write. It requires center=False and normalize=False, and restore() has nothing to undo.")
        .def("transform",
            [](const PCA& self, const DesignArgument& X_new) {
                return self.transform(X_new.ref("X_new"));
            },
            py::arg("X_new"),
            ("Scores of new rows (m x p) under the means, norms and loadings of the fit." +
             kConstDesignDoc).c_str())
        .def("restore", [](PCA& self) { self.restore(); },
             "Give X back by undoing the in-place preprocessing of fit(). A second call does nothing,\n"
             "and so does a call before fit() or after the fit of a read-only X.")
        .def("get_means",              &PCA::get_means,
             "Column means of the fitted X (zeros when center is off). Raises RuntimeError before the data\n"
             "were preprocessed.")
        .def("get_norms",              &PCA::get_norms,
             "Column L2 norms of the fitted X (ones when normalize is off). Raises RuntimeError before the\n"
             "data were preprocessed.")
        .def("get_loadings",           &PCA::get_loadings,
             "Principal component loadings (p x M), the right singular vectors. Raises RuntimeError before\n"
             "fit().")
        .def("get_explained_variance", &PCA::get_explained_variance,
             "Explained variance of each component, the eigenvalues of the sample covariance. Raises\n"
             "RuntimeError before fit().")
        .def("get_scores",             &PCA::get_scores,
             "Principal component scores of the fitted X (n x M), the Z of the result of fit().");


    // =================================================================================
    // Ridge Regression (standalone solver)
    // =================================================================================
    using namespace trex::ml_methods::ridge;

    /**
     * @brief Solves ridge regression for a single lambda value.
     *
     * @details Dispatches between primal (n >= p) and dual (n < p) Cholesky solvers.
     */
    py::class_<Ridge>(m, "Ridge",
        "Solves ridge regression for a single lambda value.\n"
        "\n"
        "References\n"
        "----------\n"
        "A. E. Hoerl and R. W. Kennard, \"Ridge regression: Biased estimation for nonorthogonal\n"
        "  problems,\" Technometrics, vol. 42, no. 1, pp. 80–86, 2000,\n"
        "  doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970 article in the Special 40th\n"
        "  Anniversary Issue).\n")
        .def(py::init<>())
        .def_static("solve",
            [](const DesignArgument& X,
               Eigen::Ref<const Eigen::VectorXd> y, // NOLINT(performance-unnecessary-value-param)
               double lambda, std::optional<int> n_threads) {
                return Ridge::solve(X.ref("X"), y, lambda,
                                          n_threads.value_or(trex::utils::openmp::get_num_threads()));
            },
            py::arg("X"), py::arg("y"), py::arg("lambda_"), py::arg("n_threads") = py::none(),
            ("n_threads: the thread budget of the matrix products (None: the library's "
             "default budget, utils.get_num_threads(), initially 1)." + kConstDesignDoc).c_str());


// =====================================================================================
}

// =====================================================================================
#endif /* End of TREX_PYTHON_ML_BINDINGS_HPP */
