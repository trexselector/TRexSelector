---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# T-Rex+Tikhonov: a general penalty matrix

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## From the elastic net to a penalty matrix

The elastic net adds the ridge penalty $\frac{\lambda_2}{2} \|\boldsymbol\beta\|_2^2$ to the lasso.
Tikhonov regularization in general form {cite}`tikhonov1963regularization,park2018tikhonov` replaces
it by
$\frac{\lambda_2}{2} \|\boldsymbol\Gamma \boldsymbol\beta\|_2^2 =
\frac{\lambda_2}{2} \boldsymbol\beta^\top \boldsymbol K \boldsymbol\beta$
with $\boldsymbol K = \boldsymbol\Gamma^\top \boldsymbol\Gamma$. The matrix encodes what the analyst
knows about the coefficients. $\boldsymbol K = \boldsymbol I$ gives the ridge penalty of the elastic
net, a first-difference operator $\boldsymbol\Gamma$ gives the graph Laplacian of a chain and asks
neighboring coefficients to be equal (smoothness), a graph Laplacian in general
{cite}`smola2003graphkernels,chung1997spectral` couples the variables along the edges of a graph, a
group-mean matrix reproduces the penalty of the informed elastic net, and a block-diagonal centering
matrix asks the members of a group to share a coefficient. The Tikhonov T-Rex selector runs the
terminating Tikhonov-net solver (TIKNET), a pathwise homotopy algorithm, with such a matrix inside the
random experiments.

## A smooth coefficient profile

The active variables are a contiguous block with equal coefficients, the case a chain Laplacian is
made for. Neighboring variables correlate with $\rho = 0.5$, an autoregressive design of order one, and
the coefficients are small, 0.4. The data are drawn with a fixed seed, and the indices are 0-based.

```{code-cell} python
import numpy as np
import trexselector as tsn

rng = np.random.default_rng(2718)
n = 120
p = 60
rho = 0.5
true_support = list(range(20, 30))
beta = np.zeros(p)
beta[true_support] = 0.4
X = np.asfortranarray(rng.standard_normal((n, p)))
for j in range(1, p):
    X[:, j] = rho * X[:, j - 1] + np.sqrt(1 - rho**2) * X[:, j]   # neighbors correlate with rho
y = X @ beta + rng.standard_normal(n)
```

`gamma_to_K()` builds $\boldsymbol K$ from an operator $\boldsymbol\Gamma$ and returns a sparse
matrix of SciPy. A dense array is accepted everywhere a penalty matrix is.

```{code-cell} python
gamma = np.diff(np.eye(p), axis=0)    # first differences, (p - 1) x p
K_chain = tsn.gamma_to_K(gamma)
print(type(K_chain).__name__, K_chain.shape, "with", K_chain.nnz, "non-zero entries")
print(K_chain[:4, :4].toarray())
```

```{code-cell} python
:mystnb:
:  figure:
:    caption: |
:      Figure 1: The true coefficients, a block of ten equal values (left), and the chain Laplacian
:      $\boldsymbol K$ on the first twelve variables (right). Its band couples every variable with its two
:      neighbors.
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
variable = np.arange(p)
on = np.isin(variable, true_support)
ax1.vlines(variable[on], 0, beta[on], colors="#1A9850", linewidth=2)
ax1.plot(variable[on], beta[on], "o", color="#1A9850", markersize=5)
ax1.axhline(0, color="0.4", linewidth=0.8)
ax1.set_xlim(-1, p)
ax1.set_xlabel("Variable")
ax1.set_ylabel("True coefficient")
corner = K_chain[:12, :12].toarray()                 # the chain Laplacian on the first twelve variables
diverging = LinearSegmentedColormap.from_list("div", ["#D95F02", "#FFFFFF", "#336C68"])
ax2.imshow(corner, cmap=diverging, vmin=-2, vmax=2, interpolation="nearest")
for i, j in zip(*np.nonzero(corner)):
    ax2.text(j, i, f"{corner[i, j]:g}", ha="center", va="center", fontsize=8)
ax2.grid(False)
ax2.set_xlabel("Variable")
ax2.set_ylabel("Variable")
plt.show()
```

## Running the selector

The control of `TRexTikhonovSelector` is `TRexTikhonovControl`, which also holds the settings of
`TRexControl`, such as `K`. It is required, because it carries the penalty matrix $\boldsymbol K$. The
penalty weight is fixed here.

```{code-cell} python
from trexselector import metrics

tikhonov_control = tsn.TRexTikhonovControl()
tikhonov_control.tikhonov_K = K_chain
tikhonov_control.lambda2 = 1.0
tikhonov_control.K = 10

tikhonov_control.seed = 4
tikhonov_control.verbose = False
tik = tsn.TRexTikhonovSelector(X, y, tikhonov_control)
tik.select()
print("selected:", tik.selected_indices)
print("FDP:", round(metrics.fdp(tik.selected_indices, true_support), 3))
print("TPP:", round(metrics.tpp(tik.selected_indices, true_support), 3))
print("lambda2 used:", tik.lambda2_used)
```

`TRexTikhonovSelector` inherits the attributes of `TRexSelector` and adds `lambda2_used`,
`lambda2_cv_diagnostics`, `lambda2_pilot` and `dummy_clusters`. `select()` and `get_result()` return a
`TRexTikhonovResult`, the result of the T-Rex selector with these four fields. A selector runs once, as
all of them do.

## Choosing $\lambda_2$

`lambda2 < 0` (the default) hands the choice to `lambda2_method`, a `TikhonovLambda2Method`. Two kinds
of rules are values of the field, and the power rule is a function beside it.

- `PILOT_KNEE` (the default) reads $\lambda_2$ off a few random experiments per candidate of
  `pilot_grid`, by the selector's own principle. Its pick is the smallest $\lambda_2$ whose pilot
  selection count is within `pilot_knee_tolerance` of the largest, the knee of the profile. `pilot_K`,
  `pilot_T` and `pilot_dummy_multiplier` size the pilot, `pilot_statistic` names the count
  (`PilotStatistic.MAJORITY`, `CALIBRATED`, `GROUP_MAJORITY`), and `run_pilot_only()` runs it without
  the selection and returns its record.
- The k-fold cross-validation rules consume $\boldsymbol K$: `CV_1SE_IEN_CCD`, `CV_MIN_IEN_CCD`,
  `CV_1SE_TIK_SVD` and `CV_MIN_TIK_SVD`. `cv_n_folds`, `cv_n_lambda1`, `cv_n_lambda2`, `cv_dfmax_ratio`
  and `cv_seed` control them. They judge a fitted estimate.
- `tikhonov_lambda2_power_rule()` runs one full selection per grid value with common dummies and takes
  the knee of that profile. It is the reference rule behind the pilot, at the cost of one selection per
  grid value, and it returns every probe's selection. Its grid and tolerance come in a
  `Lambda2PowerRuleControl`, whose grid defaults to `default_lambda2_grid()`, the grid of the pilot rule.
  The probes share the seed of the selector control, and a negative seed draws one, which the result
  reports. `gvs_lambda2_power_rule()` applies it to the T-Rex+GVS selector.

The result of the power rule and the record of the pilot can be pickled, and a pickle loads in the
version of the package that wrote it.

A supplied `lambda2` is used as it is, on the scale of the standardized columns. A grid, `pilot_grid` or
that of a power rule, is stated for columns of unit norm. Under `ScalingMode.ZSCORE` they have the
squared norm $n - 1$, so the rules run at the grid times $n - 1$, and one grid means the same shrinkage
under every scaling mode. Every rule reports its pick on the scale of a supplied value, so
`lambda2_used` can be passed as `lambda2`.

```{code-cell} python
pilot_control = tsn.TRexTikhonovControl()
pilot_control.tikhonov_K = K_chain
pilot_control.pilot_grid = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0]
pilot_control.pilot_K = 4
pilot_control.pilot_T = 2
pilot_control.K = 10

pilot_control.seed = 4
pilot_control.verbose = False
pilot = tsn.TRexTikhonovSelector(X, y, pilot_control)
pilot.select()
print("lambda2 used:", pilot.lambda2_used)
print("grid:  ", pilot.lambda2_pilot.grid)
print("counts:", pilot.lambda2_pilot.counts)
```

```{code-cell} python
profile_control = tsn.TRexTikhonovControl()   # the control of every probe, its lambda2 is replaced per probe
profile_control.tikhonov_K = K_chain
profile_control.K = 10
profile_control.seed = 4                       # one seed for every probe, a negative one draws it
profile_control.verbose = False
rule_control = tsn.Lambda2PowerRuleControl(grid=[0.0, 0.3, 1.0, 3.0, 10.0, 30.0])   # the grid and the knee
profile = tsn.tikhonov_lambda2_power_rule(X, y, profile_control, rule_control)
print("lambda2:", profile.lambda2)
print("counts:  ", profile.counts())
```

On these data both rules pick a positive $\lambda_2$ inside the grid, so the penalty matrix takes part in
the selection.

## Dummies for a structured penalty

The T-Rex selector aims to control the FDR with dummies that are exchangeable with the null variables
under the penalty. Two mechanisms take care of that. `cluster_dummies = True` (default) draws the
dummies per cluster of a correlation clustering of the variables (`prior_groups`, or a hierarchical one
with `corr_max` and `hc_linkage`), from a multivariate normal distribution with the sample covariance of
the cluster, and every dummy joins the $\boldsymbol K$-coupling of the variable it mirrors (the folded
coupling). `cluster_dummies = False`
exists for validation runs. `dummy_clusters` reports the clusters of a run.

## Group centering

`penalty_structure = TikhonovPenaltyStructure.GROUP_CENTERING` lets the selector build $\boldsymbol K$
itself as the block-diagonal centering penalty $\boldsymbol I - \boldsymbol J / p_m$ over the groups
of `prior_groups`, so the members of a group share a coefficient. The structure needs `prior_groups`
(0-based group ids, one per variable), and the selector refuses it without them. An all-singleton
partition is legitimate, the penalty vanishes and the path is the lasso on per-variable cluster
dummies. `build_group_centering_K()` returns this matrix for a group assignment.

```{code-cell} python
groups = np.repeat(np.arange(6), 10)

gc_control = tsn.TRexTikhonovControl()
gc_control.penalty_structure = tsn.TikhonovPenaltyStructure.GROUP_CENTERING
gc_control.prior_groups = groups
gc_control.lambda2 = 1.0
gc_control.K = 10

gc_control.seed = 4
gc_control.verbose = False
gc = tsn.TRexTikhonovSelector(X, y, gc_control)
gc.select()
gc.selected_indices
```

## The solver

The selector runs `TSolverType.TIKNET`, the pathwise homotopy algorithm of the Tikhonov net. Two
base settings follow a rule of this selector.

| Field            | Rule under T-Rex+Tikhonov                                                                |
| ---------------- | ---------------------------------------------------------------------------------------- |
| `solver_type`    | `TIKNET`, the default of a fresh `TRexTikhonovControl()`. Every other solver is refused. |
| `lloop_strategy` | `PERMUTATION` and `PERMUTATION_SEEDED` are refused while `cluster_dummies` is on.        |

A fresh `TRexControl()` names `TLARS`.
