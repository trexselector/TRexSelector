# T-Rex+GVS: grouped variable selection {#trex_gvs}

[TOC]

## Groups of correlated variables

In genomics and finance, variables come in groups of highly correlated members that carry the same
signal. The lasso picks one member of a group and drops the others, while the elastic net
\cite zou2005elasticnet spreads the coefficient over the group and lets the members enter together. The
T-Rex selector for grouped variable selection (GVS) \cite machkour2022gvs runs the terminating elastic
net (T-ENET) inside the random experiments and draws its dummies in groups too, so that they mirror the
group structure of the null variables. The informed elastic net (IEN) \cite machkour2023ien goes one
step further and encodes the known or estimated groups in the penalty. It keeps the grouping effect of
the elastic net at a lower computation time, and it is the elastic net when every variable is its own
group.

## Data with groups

The headers and names of this page, and a helper that prints a selection in sorted order:

\snippet{trimleft} trex_gvs.cpp includes

\snippet{trimleft} trex_gvs.cpp helpers

Twenty groups of five variables, each driven by one latent factor. The first two groups are active. The
group labels and the variable indices are 0-based.

\snippet{trimleft} trex_gvs.cpp data

\snippet{trimleft} trex_gvs.cpp corr

\image html trex_gvs_corr.png "Figure 1: Absolute correlations of the variables. The twenty groups of five show as blocks along the diagonal, and green ticks mark the active variables." width=60%

## The elastic net policy

`gvs_type` chooses the penalty with the GVSType enum, the elastic net `EN` (the default) or the informed
elastic net `IEN`. Each penalty comes with two solvers that select the same variables. The homotopy
algorithm works on the data as they are, and the row-augmented form runs T-LASSO on data with extra rows
that encode the penalty.

| `gvs_type`     | Penalty              | Homotopy algorithm | Row-augmented form | Chosen in                         |
| -------------- | -------------------- | ------------------ | ------------------ | --------------------------------- |
| `EN` (default) | elastic net          | `TENET` (default)  | `TENET_AUG`        | `en_solver_type` (`ENSolverType`) |
| `IEN`          | informed elastic net | `TIENET`           | `TIENET_AUG`       | `solver_type` (`TSolverType`)     |

Under `IEN` the solver has no default and must be named. Under `EN` the selector clusters the variables
by correlation (single linkage, cut at `corr_max`) and draws its dummies per cluster. The penalty
\f$\lambda_2\f$ is fixed in the example below. The control of TRexGVSSelector is TRexGVSControl, which
sets the options of T-Rex+GVS and also holds the settings of TRexControl, such as `K`. The selector
refuses the values `PERMUTATION` and `PERMUTATION_SEEDED` of `lloop_strategy`. `get_result()` returns
the `TRexGVSResult` after `select()`. Each group field of that result is a getter of the selector as
well, such as `get_num_groups()`.

\snippet{trimleft} trex_gvs.cpp en
\output{trex_gvs.en.txt}

The result records the clustering and the penalty.

\snippet{trimleft} trex_gvs.cpp en-result
\output{trex_gvs.en-result.txt}

## Choosing λ₂

A negative `lambda2` (the default `-1`) lets the selector determine the penalty, and `lambda2_method`
names the rule with the GVSLambda2Method enum. For the elastic net the rules use one of two
formalisms. The CCD rules cross-validate the elastic net of glmnet \cite friedman2010glmnet by cyclic
coordinate descent (CCD) with glmnet's `alpha = 0`, as the 1.x versions do. The SVD rules cross-validate
ridge regression in closed form through the SVD. The two differ in their grid and their standardization,
and both read the error curve with the one-standard-error rule or at the minimum.

| Formalism                     | One-standard-error rule | Minimum      |
| ----------------------------- | ----------------------- | ------------ |
| elastic net of glmnet, by CCD | `CV_1SE_CCD` (default)  | `CV_MIN_CCD` |
| ridge regression, by SVD      | `CV_1SE_SVD`            | `CV_MIN_SVD` |

The one-standard-error rule is preferred because the minimum tends to pin the penalty to the floor of the
grid. `cv_n_folds`, `cv_n_lambda` and `cv_seed` control the cross-validation.
`get_lambda2_cv_diagnostics()` (also `lambda2_cv_diagnostics` of the result) is the health record of the
tuner: whether it ran, its seconds, and `num_profile_at_edge`, the number of \f$\lambda_2\f$ values whose
profiled \f$\lambda_1\f$ optimum sat on a truncation edge of the path (0 is healthy).

\snippet{trimleft} trex_gvs.cpp cv
\output{trex_gvs.cv.txt}

`grid_index` is the position of the chosen penalty on the tuner's grid of `grid_size` points, counted
from 0, and `boundary_pick` says whether the pick sits on an edge of its grid, which the selector
reports with a warning. The example lowers `cv_n_lambda` from its default of 1,000 to 100, so the page
builds fast.

`gvs_lambda2_power_rule()` chooses the penalty by the selector's own principle instead. It runs one
selection per value of a grid with common dummies and returns the smallest \f$\lambda_2\f$ whose
selection is at most one variable smaller than the largest, together with the selection of every grid
value.

## The informed elastic net

`gvs_type = GVSType::IEN` encodes the groups in the penalty. They come from `prior_groups` in the
control (one label per variable, numbered 0 to \f$M - 1\f$ without gaps) or from the correlation
clustering. The solver is named in `solver_type`, as the table above shows. The IEN rules of
`lambda2_method` (`CV_1SE_IEN_CCD`, the default on this track, `CV_MIN_IEN_CCD`, `CV_1SE_TIK_SVD`,
`CV_MIN_TIK_SVD`) consume the group structure and return \f$\lambda_2\f$ on the solver scale. The rules
`CV_1SE_IEN_CCD` and `CV_MIN_IEN_CCD` read the grids `cv_n_lambda2` and `cv_n_lambda1` instead of
`cv_n_lambda`. The penalty is left to the IEN rule here.

\snippet{trimleft} trex_gvs.cpp ien
\output{trex_gvs.ien.txt}

Both tracks recover the two active groups on these data.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+GVS on block designs of several
kinds, with their results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_gvs),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_gvs)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_gvs).