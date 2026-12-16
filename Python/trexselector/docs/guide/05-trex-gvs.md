---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# T-Rex+GVS: grouped variable selection

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## Groups of correlated variables

In genomics and finance, variables come in groups of highly correlated members that carry the same
signal. The lasso picks one member of a group and drops the others, while the elastic net
{cite}`zou2005elasticnet` spreads the coefficient over the group and lets the members enter together.
The T-Rex selector for grouped variable selection (GVS) {cite}`machkour2022gvs` runs the terminating
elastic net (T-ENET) inside the random experiments and draws its dummies in groups too, so that they
mirror the group structure of the null variables. The informed elastic net (IEN) {cite}`machkour2023ien`
goes one step further and encodes the known or estimated groups in the penalty. It keeps the grouping
effect of the elastic net at a lower computation time, and it is the elastic net when every variable is
its own group.

## Data with groups

Twenty groups of five variables, each driven by one latent factor. The first two groups are active. The
group labels and the variable indices are 0-based.

```{code-cell} python
import numpy as np
import trexselector as tsn
from trexselector import metrics

rng = np.random.default_rng(11)
n, p, group_size = 100, 100, 5
groups = np.repeat(np.arange(p // group_size), group_size)
latent = rng.standard_normal((n, groups.max() + 1))
X = np.asfortranarray(0.9 * latent[:, groups] + np.sqrt(1 - 0.9**2) * rng.standard_normal((n, p)))
true_support = np.flatnonzero(np.isin(groups, [0, 1])).tolist()
beta = np.zeros(p)
beta[true_support] = 1.0
y = X @ beta + rng.standard_normal(n)
```

```{code-cell} python
:mystnb:
:  figure:
:    caption: |
:      Figure 1: Absolute correlations of the variables. The twenty groups of five show as blocks along the
:      diagonal, and green ticks mark the active variables.
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

teal = LinearSegmentedColormap.from_list("teal", ["#FFFFFF", "#BFDDDA", "#6BB2AD", "#336C68", "#1E3F3C"])
corr = np.abs(np.corrcoef(X, rowvar=False))   # absolute correlations of the columns
w = len(corr)
fig, ax = plt.subplots(figsize=(5.2, 4.4))
im = ax.imshow(corr, cmap=teal, vmin=0, vmax=1, interpolation="nearest")
ax.vlines(true_support, -0.5 - 0.06 * w, -0.5, colors="#1A9850", linewidth=2, clip_on=False)
ax.set_ylim(w - 0.5, -0.5 - 0.07 * w)
ax.grid(False)
ax.set_xlabel("Variable")
ax.set_ylabel("Variable")
fig.colorbar(im, ax=ax, label="|correlation|")
plt.show()
```

## The elastic net policy

`gvs_type` chooses the penalty with the `GVSType` enum, the elastic net `EN` (the default) or the
informed elastic net `IEN`. Each penalty comes with two solvers that select the same variables. The
homotopy algorithm works on the data as they are, and the row-augmented form runs T-LASSO on data with
extra rows that encode the penalty.

| `gvs_type`     | Penalty              | Homotopy algorithm | Row-augmented form |
| -------------- | -------------------- | ------------------ | ------------------ |
| `EN` (default) | elastic net          | `TENET` (default)  | `TENET_AUG`        |
| `IEN`          | informed elastic net | `TIENET` (default) | `TIENET_AUG`       |

`solver_type` (`TSolverType`) names the solver, and its default is the homotopy algorithm of the penalty.
On both tracks the selector takes the groups from `prior_groups` (one label per variable, numbered 0 to
$M - 1$ without gaps) or, without them, clusters the variables by correlation (single linkage, cut at
`corr_max`), and it draws its dummies per group. The penalty $\lambda_2$ is fixed in the example below. The control of
`TRexGVSSelector` is `TRexGVSControl`, which sets the options of T-Rex+GVS and also holds the settings of
`TRexControl`, such as `K`. The selector refuses the values `PERMUTATION` and `PERMUTATION_SEEDED` of
`lloop_strategy`. `select()` returns a `TRexGVSResult`, as `get_result()` does after the run. Each group
field of that result is an attribute of the selector as well, such as `num_groups`.

```{code-cell} python
gvs_control = tsn.TRexGVSControl()
gvs_control.gvs_type = tsn.GVSType.EN
gvs_control.lambda2 = 1.0
gvs_control.K = 10
gvs_control.seed = 5
gvs_control.verbose = False
gvs = tsn.TRexGVSSelector(X, y, gvs_control)
res = gvs.select()
print("selected:", sorted(gvs.selected_indices))
print("FDP:", metrics.fdp(gvs.selected_indices, true_support))
print("TPP:", metrics.tpp(gvs.selected_indices, true_support))
```

The result records the clustering and the penalty.

```{code-cell} python
print("gvs_type:       ", res.gvs_type.name)
print("num_groups:     ", res.num_groups)
print("hc_linkage_used:", res.hc_linkage_used)
print("lambda2_used:   ", res.lambda2_used)
labels, counts = np.unique(res.assigned_groups, return_counts=True)
print("first clusters:", dict(zip(labels[:5].tolist(), counts[:5].tolist())))
```

## Choosing $\lambda_2$

A negative `lambda2` (the default `-1`) lets the selector determine the penalty, and `lambda2_method`
names the rule with the `GVSLambda2Method` enum. For the elastic net the rules use one of two
formalisms. The CCD rules cross-validate the elastic net of glmnet {cite}`friedman2010glmnet` by cyclic
coordinate descent (CCD) with its `alpha = 0`, as the 1.x versions do. The SVD rules cross-validate
ridge regression in closed form through the SVD. The two differ in their grid and their standardization,
and both read the error curve with the one-standard-error rule or at the minimum.

| Formalism                     | One-standard-error rule | Minimum      |
| ----------------------------- | ----------------------- | ------------ |
| elastic net of glmnet, by CCD | `CV_1SE_CCD` (default)  | `CV_MIN_CCD` |
| ridge regression, by SVD      | `CV_1SE_SVD`            | `CV_MIN_SVD` |

The one-standard-error rule is preferred because the minimum tends to pin the penalty to the floor of the
grid. `cv_n_folds`, `cv_n_lambda` and `cv_seed` control the cross-validation. `lambda2_cv_diagnostics`
of the result is the health record of the tuner: whether it ran, its seconds and the position of its pick.

```{code-cell} python
cv_control = tsn.TRexGVSControl()
cv_control.gvs_type = tsn.GVSType.EN
cv_control.K = 10
cv_control.seed = 5
cv_control.verbose = False
cv = tsn.TRexGVSSelector(X, y, cv_control)
cv_res = cv.select()
diag = cv_res.lambda2_cv_diagnostics
print("lambda2_used:     ", round(cv_res.lambda2_used, 3))
print("ran:              ", diag.ran)
print("seconds:          ", round(diag.seconds, 3))
print("grid position:    ", diag.grid_index, "of", diag.grid_size)
print("boundary_pick:    ", diag.boundary_pick)
```

`grid_index` is the position of the chosen penalty on the tuner's grid of `grid_size` points, counted
from 0, and `boundary_pick` says whether the pick sits on an edge of its grid, which the selector
reports with a warning.

`gvs_lambda2_power_rule()` chooses the penalty by the selector's own principle instead. It runs one
selection per value of a grid with common dummies and returns the smallest $\lambda_2$ whose selection
is at most one variable smaller than the largest, together with the selection of every grid value. The
result of the rule and the record of the tuner can be pickled, and a pickle loads in the version of the
package that wrote it.

## The informed elastic net

`gvs_type = GVSType.IEN` also encodes these groups in the penalty. The solver is named in `solver_type`,
as the table above shows. The IEN rules of `lambda2_method`
(`CV_1SE_IEN_CCD`, the default on this track, `CV_MIN_IEN_CCD`, `CV_1SE_TIK_SVD`, `CV_MIN_TIK_SVD`)
consume the group structure and return $\lambda_2$ on the solver scale. The rules `CV_1SE_IEN_CCD` and
`CV_MIN_IEN_CCD` read the grids `cv_n_lambda2` and `cv_n_lambda1` instead of `cv_n_lambda`. Their record
also counts in `num_profile_at_edge` the $\lambda_2$ values whose profiled $\lambda_1$ optimum sat on a
truncation edge of the path (0 is healthy). The penalty is left to the IEN rule here.

```{code-cell} python
ien_control = tsn.TRexGVSControl()
ien_control.gvs_type = tsn.GVSType.IEN
ien_control.prior_groups = groups.tolist()
ien_control.solver_type = tsn.TSolverType.TIENET
ien_control.K = 10
ien_control.seed = 5
ien_control.verbose = False
ien = tsn.TRexGVSSelector(X, y, ien_control)
ien_res = ien.select()
print("selected:    ", sorted(ien.selected_indices))
print("lambda2_used:", round(ien_res.lambda2_used, 4))
print("num_profile_at_edge:", ien_res.lambda2_cv_diagnostics.num_profile_at_edge)
print("FDP:", metrics.fdp(ien.selected_indices, true_support))
print("TPP:", metrics.tpp(ien.selected_indices, true_support))
```

Both tracks recover the two active groups on these data.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+GVS on block designs of several
kinds, with their results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_gvs),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_gvs)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_gvs).