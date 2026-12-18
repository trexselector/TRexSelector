---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# T-Rex+DA: dependent variables

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## Why dependent variables need a correction

The T-Rex selector aims to control the FDR through dummies that behave like the
null variables along the solution path, and independent dummies do so for independent null variables.
When the variables are strongly dependent, a null variable correlated with an active one enters the path
earlier than an independent dummy would. The dummies then no longer mirror the null variables, and the
estimate of the FDP becomes anti-conservative. The dependency-aware T-Rex
selector (T-Rex+DA) {cite}`machkour2025datrex` accounts for this by estimating the dependency structure
and deflating the vote within groups of dependent variables. It has been applied to sparse index
tracking with autoregressive and nearest-neighbor stock dependency models
{cite}`machkour2025indextracking,machkour2024ar1`.

## An autoregressive design

The variables follow a first-order autoregressive (AR(1)) process across the columns with
coefficient 0.7, and five of them are active. The data are drawn with a fixed seed, the indices are
0-based, and the design is created in Fortran order, the layout the core reads without a copy.

```{code-cell} python
import numpy as np
import trexselector as tsn
from trexselector import metrics

rng = np.random.default_rng(329)
n, p, rho = 100, 100, 0.7
X = np.zeros((n, p), order="F")
X[:, 0] = rng.standard_normal(n)
for j in range(1, p):
    X[:, j] = rho * X[:, j - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
true_support = [9, 29, 49, 69, 89]
beta = np.zeros(p)
beta[true_support] = 2.0
y = X @ beta + rng.standard_normal(n)
```

```{code-cell} python
:mystnb:
:  figure:
:    caption: |
:      Figure 1: Absolute correlations of the variables. The AR(1) dependence shows as a band along the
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

The example runs the plain selector and the dependency-aware selector on the same data with the same
seed. The control of `TRexDASelector` is `TRexDAControl`, which also holds the settings of
`TRexControl`, such as `K`.

```{code-cell} python
control = tsn.TRexControl()
control.K = 10
control.seed = 7
control.verbose = False
plain = tsn.TRexSelector(X, y, control)
plain.select()

da_control = tsn.TRexDAControl()
da_control.K = 10
da_control.da_method = tsn.DAMethod.BT
da_control.seed = 7
da_control.verbose = False
da = tsn.TRexDASelector(X, y, da_control)
da_result = da.select()

print(f"{'selector':<10} {'selected':>8} {'FDP':>6} {'TPP':>6}")
for name, s in (("T-Rex", plain), ("T-Rex+DA", da)):
    print(f"{name:<10} {len(s.selected_indices):>8} "
          f"{metrics.fdp(s.selected_indices, true_support):>6.2f} "
          f"{metrics.tpp(s.selected_indices, true_support):>6.2f}")
```

`TRexDASelector` inherits the attributes of `TRexSelector` (`selected_indices`, `FDP_hat_mat`,
`T_stop`, `dummy_multiplier_L`, ...), and its `select()` returns a `TRexDAResult` with the record of the
dependency estimation, as `get_result()` does after the run. Each field of that record is an attribute
of the selector as well, such as `da_method_used`.

```{code-cell} python
print(da_result.da_method_used)
print(round(da_result.rho_thresh, 4))
print(np.array2string(da_result.rho_grid.ravel(), precision=3, floatmode="fixed"))
```

## The dependency methods

`da_method` of `TRexDAControl` chooses how the dependency is handled, with the `DAMethod`
enum.

| Method         | Dependency model                                                                                     | Parameters                                         |
| -------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `BT` (default) | binary tree, hierarchical clustering of the variables at correlation thresholds calibrated on a grid | `hc_linkage`, `hc_grid_length`                     |
| `NN`           | nearest neighbors, a correlation-threshold sweep of the same form                                    | `hc_grid_length`                                   |
| `AR1`          | first-order autoregressive, each variable compared with its neighbors inside a window                | `corr_coef` (estimated when `-2`), `rho_thresh_da` |
| `EQUI`         | equi-correlated, each variable compared with all others                                              | `corr_coef` (estimated when `-2`), `rho_thresh_da` |

Each listed method stands for a dependency model and is made for data that follow it. All four draw
independent dummies as the T-Rex selector does and penalize the relative occurrence of a variable through
a comparison within its group, as the next section shows. They differ in how the groups arise. The
binary tree and nearest-neighbor methods build them on a grid of correlation thresholds, and the
selection chooses the grid point. The autoregressive and equi-correlated methods derive them from one
correlation coefficient `corr_coef` and a fixed threshold `rho_thresh_da`.

The binary tree method follows the hierarchical graphical model of {cite}`machkour2025datrex`. It is
made for disjoint groups of highly correlated variables and was studied with one active variable per
group. It clusters the columns by correlation distance with the linkage `hc_linkage`
(`LinkageMethod.SINGLE` by default) and takes its thresholds from the merge heights of the dendrogram.

The nearest-neighbor method follows {cite}`machkour2025indextracking`. It is made for overlapping groups
of highly correlated variables, as they are characteristic of stock returns. Its thresholds are evenly
spaced from 0 to 1, and at each of them a variable is grouped with all others whose absolute correlation
with it reaches that value.

The binary tree and nearest-neighbor methods use `hc_grid_length` thresholds, between 1 and $p$, and the
default `0` lets the core take $\min(20, p)$. Together with the prior groups, they evaluate every step
at all thresholds. The L-loop and the T-loop read the FDP estimate at one of them, the reference
threshold, which sits at three quarters of the grid (the fifteenth of the default 20). The selection
then searches all cells of stopping time, voting level and threshold, and `rho_thresh` belongs to the
cell it takes. The attributes `FDP_hat_mat`, `Phi_mat` and `Phi_prime` of the selector therefore hold
the values at the reference threshold, while `R_mat`, `v_thresh` and the selection belong to
`rho_thresh`. `mean_FDP_hat` and `sd_FDP_hat` belong to the selected cell as well, and so to
`rho_thresh`. The values at every threshold are in `FDP_hat_array_bt`, `Phi_array_bt` and `R_array_bt`
of the result, whose `FDP_hat_mat` and `Phi_mat` are empty for these methods.

The autoregressive method follows {cite}`machkour2024ar1`. It is made for variables whose correlation
decays with their distance in the column order, as in a first-order autoregressive process, and it does
not assume one active variable per group. It compares a variable with those inside a window that reaches
`ceil(log(rho_thresh_da) / log(abs(corr_coef)))` columns to each side, up to the first lag whose
correlation `abs(corr_coef)**lag` has fallen to `rho_thresh_da`, a threshold in $[0, 1)$.

The equi-correlated method is made for variables that all share one correlation, a model that
{cite}`machkour2025datrex` names among those T-Rex+DA can take in. It compares a variable with all
others and is skipped when `abs(corr_coef)` does not exceed `rho_thresh_da`. A selection is rare with
this method, because the active variables are compared with each other and deflate each other, and
where one exists `sd_FDP_hat` of a single run is 0 in most runs and says little.

The autoregressive and equi-correlated methods use the magnitude of `corr_coef`. Setting it to `-2`
estimates the coefficient from the data, and any other value outside $[-1, 1]$ gives a warning and is
replaced by the estimate.

```{code-cell} python
ar1_control = tsn.TRexDAControl()
ar1_control.K = 10
ar1_control.da_method = tsn.DAMethod.AR1
ar1_control.seed = 7
ar1_control.verbose = False
ar1 = tsn.TRexDASelector(X, y, ar1_control)
ar1_result = ar1.select()
print(ar1.selected_indices)
print(round(ar1_result.corr_coef_used, 3))
```

## The penalty of the last step

The four methods and the prior groups penalize the relative occurrences in the same way. With
$\Phi_t(j)$ the relative occurrence of variable $j$ after $t$ included dummies (step $t$ of the T-loop)
and $T$ the stopping time at which the path is evaluated, its last step, the selector works with

$$
\Phi_t^{\mathrm{DA}}(j) = \Psi_T(j) \, \Phi_t(j), \qquad
\Psi_T(j) = \frac{1}{2 - \min_{j'} |\Phi_T(j) - \Phi_T(j')|}, \qquad t = 1, \dots, T,
$$

where $j'$ runs over the variables that $j$ is compared with, its group, its window or all other
variables. A variable without a group gets $\Psi_T(j) = 1/2$.

This is a deliberate deviation from the papers. Read literally, they recompute the penalty at every
step, $\Psi_t(j)$ from $\Phi_t$, while the selector keeps $\Psi_T(j)$ fixed along the path. The reason
is the FDP estimator, which sums the increments $\Phi_t^{\mathrm{DA}}(j) - \Phi_{t-1}^{\mathrm{DA}}(j)$
and counts expected false discoveries only while no increment is negative. A fixed penalty per variable
keeps the increments non-negative. A recomputed one does not, since it changes along the path, and the
FDP estimate then becomes too small.

A Monte Carlo comparison with 1,000 runs per setting on block, autoregressive and independent designs
supports the choice. With the nearest-neighbor method the recomputed penalty exceeded a target FDR of
0.1, reaching 0.15 on an independent design and 0.13 on a block design, where the fixed one gave 0.00
and 0.03. The reverse, a fixed penalty above the target with a recomputed one below it, occurred in no
setting. The recomputed variant selected more variables only where its estimate was invalid, and on
autoregressive designs the fixed variant had the higher true positive rate. The methods `AR1` and `EQUI`
recomputed the penalty up to trexselector 1.0.0, so their selections can differ slightly from earlier
versions, while `BT`, `NN` and the prior groups have always kept it fixed.

## Prior groups

When the groups of dependent variables are known, pass them as `prior_groups`, a list of integer
sequences of length $p$ with a group label per variable. The dependency estimation then runs within the
given groups, with hierarchical clustering inside each of them, and the calibration grid is built from
the within-group dendrogram heights. The deflation acts on data-driven neighborhoods inside the known
groups, never on the raw groups themselves. Several levels can be supplied, and their finest common
refinement is the constraint. The result then reports `DAMethod.PRIOR_GROUPS` as the method applied.

```{code-cell} python
blocks = np.repeat(np.arange(1, 11), 10).tolist()
pg_control = tsn.TRexDAControl()
pg_control.K = 10
pg_control.prior_groups = [blocks]
pg_control.seed = 7
pg_control.verbose = False
pg = tsn.TRexDASelector(X, y, pg_control)
pg_result = pg.select()
print(pg.selected_indices)
print(pg_result.da_method_used)
```

## Greedy solvers under T-Rex+DA

The deflation relies on the spread of occurrences within a group of dependent variables. A greedy solver
(`TOMP`, `TOOLS`, `TGP`, `TACGP`, `TMP`, `TNCGMP` and `TAFS`) picks the top candidate of a tie
deterministically and removes that spread. The exchangeable-tie band restores it, since statistically
indistinguishable top candidates within a correlated cluster are then picked uniformly at random per
step. T-Rex+DA therefore runs a greedy solver with a band of 0.25 unless the control sets it.
`exch_tie_alpha` of the solver hyperparameters, `solver_params` of `TRexControl`, takes another width,
and 0 switches the band off. The path solvers and the stepwise and stagewise solvers ignore the option.

Without the band the greedy solvers can exceed the target FDR at a high correlation. In a Monte Carlo
study with the method `AR1` on AR(1) designs with a correlation of 0.9 (1,000 runs per setting, target
FDR 0.2) each of the seven greedy solvers had an FDR of 0.21 to 0.27 without the band and of 0.13 to
0.17 with it, at a true positive rate lower by 0.07 to 0.13. At correlations up to 0.8 the target held
without the band as well, and there the band cost 0.03 to 0.05 of the true positive rate at 0.8 and at
most 0.01 at 0.7 and below.

The study shows the control up to a correlation of 0.9. At 0.95 the target no longer held (500 runs
per setting), with an FDR of up to 0.23 for the path solver `TLARS` and of up to 0.30 for `TOMP` with the
band.

```{code-cell} python
greedy_control = tsn.TRexDAControl()
greedy_control.solver_type = tsn.TSolverType.TOMP
greedy_control.K = 10
greedy_control.da_method = tsn.DAMethod.BT
greedy_control.seed = 7
greedy_control.verbose = False
greedy = tsn.TRexDASelector(X, y, greedy_control)
greedy.select()
greedy.selected_indices
```

## T-Rex+DA in a small simulation

A Monte Carlo study of 25 trials on the design of this page compares the plain selector with T-Rex+DA
under the methods `BT` and `AR1` at a target FDR of 0.1. Every trial draws its own data and its own dummies.

```{code-cell} python
MC = 25
runs = {"T-Rex": None, "T-Rex+DA, BT": tsn.DAMethod.BT, "T-Rex+DA, AR1": tsn.DAMethod.AR1}
fdp = np.empty((MC, len(runs)))
tpp = np.empty_like(fdp)
for mc in range(MC):
    rng_mc = np.random.default_rng(1000 + mc + 1)
    X_mc = np.zeros((n, p), order="F")
    X_mc[:, 0] = rng_mc.standard_normal(n)
    for j in range(1, p):
        X_mc[:, j] = rho * X_mc[:, j - 1] + np.sqrt(1 - rho**2) * rng_mc.standard_normal(n)
    y_mc = X_mc @ beta + rng_mc.standard_normal(n)
    for k, method in enumerate(runs.values()):   # one selector after the other, each standardizes X_mc in place
        if method is None:
            control = tsn.TRexControl()
            control.K = 10
            control.seed = mc + 1
            control.verbose = False
            s = tsn.TRexSelector(X_mc, y_mc, control)
        else:
            control = tsn.TRexDAControl()
            control.K = 10
            control.da_method = method
            control.seed = mc + 1
            control.verbose = False
            s = tsn.TRexDASelector(X_mc, y_mc, control)
        s.select()
        m = metrics.summary(s.selected_indices, true_support)
        fdp[mc, k], tpp[mc, k] = m.fdp, m.tpp
for name, f, t in zip(runs, fdp.mean(axis=0), tpp.mean(axis=0)):
    print(f"{name:<14} FDR {f:.3f}   TPR {t:.3f}")
```

On this design the plain selector exceeds the target, while T-Rex+DA lowers the FDR to about the target
or below and selects fewer of the active variables. With 25 trials the averages carry a Monte Carlo
error of a few hundredths. Over 400 data sets of this design the method `BT` averaged an FDR of 0.07 and
`AR1` of 0.00, both at a TPR of about 0.7.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+DA under autoregressive, block,
heavy-tailed, grouped, nearest-neighbor and equi-correlated dependency, with their results and a
README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_da),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_da)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_da).