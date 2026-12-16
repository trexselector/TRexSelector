# The ML methods {#ml_methods}

[TOC]

## The building blocks

The ML methods are the numerical building blocks the selectors use: scalers, ridge and elastic-net
regression with cross-validation (the \f$\lambda_2\f$ tuners), the SVD and the PCA behind T-Rex+SPCA,
and the hierarchical clustering that the dependency-aware and the grouped selectors run. They are exposed
as classes and functions of their own in the namespace `trex::ml_methods` under `src/ml_methods/`.
The headers and names of this page:

\snippet{trimleft} ml_methods.cpp includes

The data are drawn with a fixed seed into an Eigen matrix. The in-place methods take an
`Eigen::Map` of it and share its memory without a copy.

\snippet{trimleft} ml_methods.cpp data

## Scalers

\ref trex::ml_methods::scaler_methods::ZScoreScaler "ZScoreScaler" centers and divides by the sample
standard deviation, \ref trex::ml_methods::scaler_methods::LpNormScaler "LpNormScaler" centers and
divides by the L1 or L2 norm. Both work in place on an `Eigen::Map` of a double matrix (a memory-mapped
one included) and can undo their transformation.

\snippet{trimleft} ml_methods.cpp zscore
\output{ml_methods.zscore.txt}

`fit_transform_inplace()` does both in one call, `get_dropped_indices()` names constant columns, and
`save()` / `load()` persist the statistics.

\snippet{trimleft} ml_methods.cpp lpnorm
\output{ml_methods.lpnorm.txt}

## Ridge regression

\ref trex::ml_methods::ridge::Ridge "Ridge" solves
\f$\min_{\boldsymbol\beta} \|\boldsymbol y - \boldsymbol X \boldsymbol\beta\|_2^2 +
\lambda \|\boldsymbol\beta\|_2^2\f$ for one penalty \cite hoerl2000ridge, by the primal or the
dual Cholesky path depending on the shape of `X`. The class
\ref trex::ml_methods::model_selection::RidgeCV "RidgeCV" chooses the penalty
by \f$K\f$-fold cross-validation over a geometric grid and reports the minimum and the
one-standard-error rule. It centers the columns and scales them to unit L2 norm in every fold, so its
\f$\lambda\f$ is on the scale of these columns, not on that of the raw `X` in `Ridge`.

\snippet{trimleft} ml_methods.cpp ridge
\output{ml_methods.ridge.txt}

The cross-validation curve is available through `get_lambdas()`, `get_cv_mse()` and `get_cv_sem()`. The
one-standard-error choice is the largest penalty whose error stays within one standard error of the
minimum.

\snippet{trimleft} ml_methods.cpp ridge-curve
\output{ml_methods.ridge-curve.txt}

\image html ml_methods_ridge.png "Figure 1: Cross-validation error of the ridge penalty with the minimum and the one-standard-error choice." width=80%

`RidgeCV` with `low_memory = true` in its constructor runs the dual (kernel) form on column blocks of
`X` read in place, with memory \f$O(n^2)\f$ instead of \f$O(np)\f$, the route for \f$p \gg n\f$.

## The elastic net

The class \ref trex::ml_methods::model_selection::ElasticNet "ElasticNet" fits the
elastic-net path \cite zou2005elasticnet by coordinate descent over a glmnet-style grid
\cite friedman2010glmnet. At each point of the grid it solves

\f[
\min_{\beta_0, \boldsymbol\beta}\ \frac{1}{2n} \sum_{i=1}^{n} (y_i - \beta_0 - \mathbf{x}_i^\top \boldsymbol\beta)^2 +
\lambda \Big( \frac{1 - \alpha}{2} \|\boldsymbol\beta\|_2^2 + \alpha \|\boldsymbol\beta\|_1 \Big).
\f]

The factor \f$1/(2n)\f$ puts its \f$\lambda\f$ on another scale than the \f$\lambda\f$ of Ridge.
`alpha = 1` is the lasso, `alpha = 0` the ridge. The coefficients are reported on the original scale.
The strong rules \cite tibshirani2012strong are available through `use_strong_rule` of `fit()` and are
off by default.

\snippet{trimleft} ml_methods.cpp enet
\output{ml_methods.enet.txt}

The class \ref trex::ml_methods::model_selection::ElasticNetCV "ElasticNetCV" selects the penalty by
cross-validation on a shared grid.

\snippet{trimleft} ml_methods.cpp enet-cv
\output{ml_methods.enet-cv.txt}

Both classes take `low_memory = true` in their constructor and then run on `X` itself, a
memory-mapped matrix included, without an allocation of the size of `X`.

## SVD and PCA

The `compute(X, M)` method of \ref trex::ml_methods::svd::SVD "SVD" returns the
top-\f$M\f$ truncated SVD as an \ref trex::ml_methods::svd::SVDResult "SVDResult" with `U`, `S` and
`V`, by a direct, a Gram or a randomized path depending on the shape of `X`.

\snippet{trimleft} ml_methods.cpp svd
\output{ml_methods.svd.txt}

The constructor of \ref trex::ml_methods::pca::PCA "PCA" takes the settings, and `fit(X, M)` takes the
data and fits the top-\f$M\f$ components. It centers and normalizes `X` in place, the same rule as the
T-solvers, and returns the result, and `restore()` undoes the preprocessing.
`get_explained_variance()` returns the variance of each component, the eigenvalue of the sample
covariance of the preprocessed `X`, not its share. `fit_read_only(X, M)` fits a matrix that is never
written, such as a memory-mapped file opened for reading, when both settings are off.

\snippet{trimleft} ml_methods.cpp pca
\output{ml_methods.pca.txt}

## Hierarchical clustering

`agglomerative_cluster()` of the header
`ml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp` runs agglomerative
clustering on the rows of a matrix with a linkage from the `LinkageMethod` enum (Ward, average,
complete, single, weighted pair group method with arithmetic mean (WPGMA), median, centroid) and a
metric from the `DistanceMetric` enum (squared Euclidean, correlation, Manhattan, and two
locality-sensitive hashing (LSH) variants of the correlation distance for very wide data). Single
linkage runs the SLINK algorithm \cite sibson1973slink. The other linkages update their distances by the
Lance-Williams formula \cite lance1967linkage and run the nearest-neighbor chain
\cite benzecri1982nnchain, \cite murtagh2012overview, apart from the centroid and the median linkage,
which run the generic algorithm of Müllner \cite muellner2011modern. The result is the linkage matrix of
the R and Python packages, with one row per merge, which holds the two cluster ids, their distance and
the size of the new cluster, and `cut_tree()` cuts it into a given number of clusters
(`cut_tree_by_height()` at a height).

\snippet{trimleft} ml_methods.cpp hac
\output{ml_methods.hac.txt}

To cluster variables instead of observations, cluster the columns of the design with the correlation
distance, which is what the grouped and the dependency-aware selectors do. The engine behind
`agglomerative_cluster()`, the static `cluster()` function of `AgglomerativeClustering` in the namespace
\ref trex::ml_methods::clustering::hierarchical::agglomerative "agglomerative", clusters the columns of
the matrix it is given, with the linkage and the metric chosen at compile time through the template
arguments and a `DistancePolicy`. It returns the chronological vector of merge steps, each a
`MergeStep`, and `DendrogramUtils::cut_tree()` cuts them.

\snippet{trimleft} ml_methods.cpp hac-vars
\output{ml_methods.hac-vars.txt}

The argument `use_memory_mapping = true` of both keeps the intermediate distances in memory-mapped
files, and a data matrix in such a file is clustered in place.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of the scalers, ridge and elastic-net
cross-validation, PCA, SVD and clustering, with their results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/ml_methods),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/ml_methods) and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/ml_methods).