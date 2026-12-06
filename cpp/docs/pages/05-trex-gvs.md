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

`gvs_type = GVSType::EN` is the default. The selector clusters the variables by correlation (single
linkage, cut at `corr_max`), draws its dummies per cluster and runs the T-ENET solver chosen by
`en_solver_type` (`ENSolverType::TENET` by default and `TENET_AUG`, the row-augmented form, which select
the same variables). The elastic-net penalty \f$\lambda_2\f$ is fixed here. The control of
TRexGVSSelector is TRexGVSControl, which also holds the settings of TRexControl, such as `K`.
`get_result()` returns the `TRexGVSResult` after `select()`. Each group field of that result is a getter
of the selector as well, such as `get_num_groups()`.

Two base settings follow a rule of this selector.

| Field            | Rule under T-Rex+GVS                                                           |
| ---------------- | ------------------------------------------------------------------------------ |
| `solver_type`    | With `EN` it is derived from `en_solver_type`. With `IEN` it names the solver. |
| `lloop_strategy` | `PERMUTATION` and `PERMUTATION_SEEDED` are refused.                            |

TRexGVSControl starts with `TSolverType::TENET`, where TRexControl starts with `TLARS`. Under `EN` the
field stays at that default, because a value that conflicts with `en_solver_type` is refused.

\snippet{trimleft} trex_gvs.cpp en
\output{trex_gvs.en.txt}

The result records the clustering and the penalty.

\snippet{trimleft} trex_gvs.cpp en-result
\output{trex_gvs.en-result.txt}

## Choosing λ₂

A negative `lambda2` (the default `-1`) lets the selector determine the penalty. `lambda2_method` names
the rule. For the elastic net the default is `GVSLambda2Method::CV_1SE_CCD`, a ridge cross-validation by
coordinate descent read with the one-standard-error rule, with `CV_MIN_CCD`, `CV_1SE_SVD` and
`CV_MIN_SVD` as alternatives. The one-standard-error rule is preferred because the minimum tends to pin
the penalty to the floor of the grid. `cv_n_folds`, `cv_n_lambda` and `cv_seed` control the
cross-validation. `get_lambda2_cv_diagnostics()` (also `lambda2_cv_diagnostics` of the result) is the
health record of the tuner: whether it ran, its seconds, and `num_profile_at_edge`, the number of
\f$\lambda_2\f$ values whose profiled \f$\lambda_1\f$ optimum sat on a truncation edge of the path (0 is
healthy).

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
clustering. The solver of this track is named in `solver_type` of the control, `TSolverType::TIENET`
(the native pathwise form) or `TIENET_AUG` (row augmented). The selector refuses every other solver
there, so `gvs_type = GVSType::IEN` needs one of the two. The IEN rules of `lambda2_method`
(`CV_1SE_IEN_CCD`, the default on this track, `CV_MIN_IEN_CCD`, `CV_1SE_TIK_SVD`, `CV_MIN_TIK_SVD`)
consume the group structure and return \f$\lambda_2\f$ on the solver scale. The rules `CV_1SE_IEN_CCD`
and `CV_MIN_IEN_CCD` read the grids `cv_n_lambda2` and `cv_n_lambda1` instead of `cv_n_lambda`. The
penalty is left to the IEN rule here.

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