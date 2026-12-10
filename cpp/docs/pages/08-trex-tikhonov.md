# T-Rex+Tikhonov: a general penalty matrix {#trex_tikhonov}

[TOC]

## From the elastic net to a penalty matrix

The elastic net adds the ridge penalty \f$\frac{\lambda_2}{2} \|\boldsymbol\beta\|_2^2\f$ to the
lasso. Tikhonov regularization in general form \cite tikhonov1963regularization and
\cite park2018tikhonov replaces it by
\f$\frac{\lambda_2}{2} \|\boldsymbol\Gamma \boldsymbol\beta\|_2^2 =
\frac{\lambda_2}{2} \boldsymbol\beta^\top \boldsymbol K \boldsymbol\beta\f$
with \f$\boldsymbol K = \boldsymbol\Gamma^\top \boldsymbol\Gamma\f$. The matrix encodes what the
analyst knows about the coefficients. \f$\boldsymbol K = \boldsymbol I\f$ gives the ridge penalty of
the elastic net, a first-difference operator \f$\boldsymbol\Gamma\f$ gives the graph Laplacian of a
chain and asks neighboring coefficients to be equal (smoothness), a graph Laplacian in general
\cite smola2003graphkernels and \cite chung1997spectral couples the variables along the edges of a
graph, a group-mean matrix reproduces the penalty of the informed elastic net, and a block-diagonal
centering matrix asks the members of a group to share a coefficient. The Tikhonov T-Rex selector
runs the terminating Tikhonov-net solver (TIKNET), a pathwise homotopy algorithm, with such a
matrix inside the random experiments.

The headers and names of this page:

\snippet{trimleft} trex_tikhonov.cpp includes

A small helper prints index vectors:

\snippet{trimleft} trex_tikhonov.cpp helpers

## A smooth coefficient profile

The active variables are a contiguous block with equal coefficients, the case a chain Laplacian is
made for. Neighboring variables correlate with \f$\rho = 0.5\f$, an autoregressive design of order one, and
the coefficients are small, 0.4. The data are drawn with a fixed seed, and the indices are 0-based.

\snippet{trimleft} trex_tikhonov.cpp data

`TRexTikhonovSelector::gamma_to_K()` builds \f$\boldsymbol K\f$ from a sparse operator
\f$\boldsymbol\Gamma\f$ and returns it pruned and compressed. The penalty matrix is an
`Eigen::SparseMatrix<double>` everywhere, in the control and in the solvers.

\snippet{trimleft} trex_tikhonov.cpp penalty
\output{trex_tikhonov.penalty.txt}

\snippet{trimleft} trex_tikhonov.cpp profile

\image html trex_tikhonov_profile.png "Figure 1: The true coefficients, a block of ten equal values (left), and the chain Laplacian K on the first twelve variables (right). Its band couples every variable with its two neighbors." width=90%

## Running the selector

The control of TRexTikhonovSelector is TRexTikhonovControl, which also holds the settings of
TRexControl, such as `K`. It is required, because it carries the penalty matrix \f$\boldsymbol K\f$. The
penalty weight is fixed here.

\snippet{trimleft} trex_tikhonov.cpp run
\output{trex_tikhonov.run.txt}

TRexTikhonovSelector inherits the getters of TRexSelector and adds `get_lambda2_used()`,
`get_lambda2_cv_diagnostics()`, `get_lambda2_pilot()` and `get_dummy_clusters()`. `get_result()` returns
a TRexTikhonovResult, the result of the T-Rex selector with these four fields. A selector runs once, as
all of them do.

## Choosing λ₂

`lambda2 < 0` (the default) hands the choice to `lambda2_method`, a `TikhonovLambda2Method`. Two kinds
of rules are values of the field, and the power rule is a function beside it.

- `PILOT_KNEE` (the default) reads \f$\lambda_2\f$ off a few random experiments per candidate of
  `pilot_grid`, by the selector's own principle. Its pick is the smallest \f$\lambda_2\f$ whose pilot
  selection count is within `pilot_knee_tolerance` of the largest, the knee of the profile. `pilot_K`,
  `pilot_T` and `pilot_dummy_multiplier` size the pilot, `pilot_statistic` names the count
  (`PilotStatistic::MAJORITY`, `CALIBRATED`, `GROUP_MAJORITY`), and `run_pilot_only()` runs it without
  the selection and returns its record.
- The k-fold cross-validation rules consume \f$\boldsymbol K\f$: `CV_1SE_IEN_CCD`, `CV_MIN_IEN_CCD`,
  `CV_1SE_TIK_SVD` and `CV_MIN_TIK_SVD`. `cv_n_folds`, `cv_n_lambda1`, `cv_n_lambda2`, `cv_dfmax_ratio`
  and `cv_seed` control them. They judge a fitted estimate, so on structured designs they tend to pick
  the edges of their grid.
- `tikhonov_lambda2_power_rule()` runs one full selection per grid value with common dummies and takes
  the knee of that profile. It is the reference rule behind the pilot, at the cost of one selection per
  grid value, and it returns every probe's selection. Its grid and tolerance come in a
  `Lambda2PowerRuleControl`, whose grid defaults to `default_lambda2_grid()`, the grid of the pilot rule.
  The probes share the seed of the selector control, and a negative seed draws one, which the result
  reports.
  `gvs_lambda2_power_rule()` applies it to the T-Rex+GVS selector.

A supplied `lambda2` is used as it is, on the scale of the standardized columns. A grid, `pilot_grid` or
that of a power rule, is stated for columns of unit norm. Under `ScalingMode::ZSCORE` they have the
squared norm \f$n - 1\f$, so the rules run at the grid times \f$n - 1\f$, and one grid means the same
shrinkage under every scaling mode. Every rule reports its pick on the scale of a supplied value, so
`get_lambda2_used()` can be passed as `lambda2`.

\snippet{trimleft} trex_tikhonov.cpp pilot
\output{trex_tikhonov.pilot.txt}

\snippet{trimleft} trex_tikhonov.cpp power-rule
\output{trex_tikhonov.power-rule.txt}

On these data both rules pick a positive \f$\lambda_2\f$ inside the grid, so the penalty matrix takes part in
the selection.

## Dummies for a structured penalty

The T-Rex selector aims to control the false discovery rate (FDR) with dummies that are exchangeable
with the null variables under the penalty. Two mechanisms take care of that. `cluster_dummies = true`
(default) draws the dummies as per-cluster colored layers on a correlation clustering of the variables
(`prior_groups`, or a hierarchical one with `corr_max` and `hc_linkage`), and every dummy joins the
\f$\boldsymbol K\f$-coupling of the variable it mirrors (the folded coupling). `cluster_dummies = false`
exists for validation runs. `get_dummy_clusters()` reports the clusters of a run.

## Group centering

`penalty_structure = TikhonovPenaltyStructure::GROUP_CENTERING` lets the selector build
\f$\boldsymbol K\f$ itself as the block-diagonal centering penalty
\f$\boldsymbol I - \boldsymbol J / p_m\f$ over the groups of `prior_groups`, so the members of a
group share a coefficient. The structure needs `prior_groups` (0-based group ids, one per variable),
and the selector refuses it without them. An all-singleton partition is legitimate, the penalty
vanishes and the path is the lasso on per-variable cluster dummies.
`TRexTikhonovSelector::build_group_centering_K()` returns this matrix for a group assignment.

\snippet{trimleft} trex_tikhonov.cpp group-centering
\output{trex_tikhonov.group-centering.txt}

## The solver

The selector runs `TSolverType::TIKNET`, the pathwise homotopy algorithm of the Tikhonov net. Two
base settings follow a rule of this selector.

| Field            | Rule under T-Rex+Tikhonov                                                            |
| ---------------- | ------------------------------------------------------------------------------------ |
| `solver_type`    | `TIKNET`, the default of a fresh TRexTikhonovControl. Every other solver is refused. |
| `lloop_strategy` | `PERMUTATION` and `PERMUTATION_SEEDED` are refused while `cluster_dummies` is on.    |

A fresh TRexControl names `TLARS`.
