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

The false discovery rate (FDR) guarantee of the T-Rex selector rests on the exchangeability of the
null variables and the dummies along the solution path. Independent dummies are exchangeable with
independent null variables. When the variables are strongly dependent, a null variable that is
correlated with an active one enters the path earlier than an independent dummy would, so the
dummies no longer mirror the nulls and the false discovery proportion (FDP) estimate becomes
anti-conservative. The dependency-aware T-Rex selector (T-Rex+DA) {cite}`machkour2025datrex`
restores the control by estimating the dependency structure and by deflating the vote within groups
of dependent variables. It has been applied to sparse index tracking with autoregressive and
nearest-neighbor stock dependency models {cite}`machkour2025indextracking,machkour2024ar1`.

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

The plain selector and the dependency-aware selector on the same data and the same seed. The
control of `TRexDASelector` is a `TRexDAControl`. It holds the settings of the base control
`TRexControl` and the dependency-aware settings on one level, so the number of random experiments `K`
is set there. T-Rex+DA puts no restriction on a base setting.

```{code-cell} python
control = tsn.TRexControl()
control.K = 10
plain = tsn.TRexSelector(X, y, tFDR=0.1, trex_control=control, seed=7, verbose=False)
plain.select()

da_control = tsn.TRexDAControl()
da_control.K = 10
da_control.da_method = tsn.DAMethod.BT
da = tsn.TRexDASelector(X, y, tFDR=0.1, da_control=da_control, seed=7, verbose=False)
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
print(np.round(da_result.rho_grid.ravel(), 3))
```

## The dependency methods

`da_method` of `TRexDAControl` chooses how the dependency is handled, with the `DAMethod`
enum.

| Method | Dependency model | Parameters |
| --- | --- | --- |
| `BT` (default) | binary tree: hierarchical clustering of the variables at correlation thresholds, the threshold is calibrated on a grid | `hc_linkage`, `hc_grid_length` |
| `NN` | nearest neighbors: a correlation-threshold sweep of the same form | `hc_grid_length` |
| `AR1` | first-order autoregressive: a variable is compared with its neighbors inside a window | `corr_coef` (estimated when `-2`), `rho_thresh_da` |
| `EQUI` | equi-correlated: a variable is compared with all other variables | `corr_coef` (estimated when `-2`), `rho_thresh_da` |

Each method stands for the dependency model of its paper and is made for data that follow that
model. The binary tree method follows the hierarchical graphical model of
{cite}`machkour2025datrex`. It is made for variables that form disjoint groups of highly correlated
variables, and it was studied with one active variable per group. The autoregressive method follows
{cite}`machkour2024ar1`. It is made for variables whose correlation decays with their distance in
the column order, as in a first-order autoregressive process, and it does not assume one active
variable per group. The nearest-neighbor method follows {cite}`machkour2025indextracking`. It is
made for overlapping groups of highly correlated variables, as they are characteristic for stock
returns. The equi-correlated method is made for variables that all share one correlation.

The binary tree method clusters the variables by correlation distance with the linkage `hc_linkage`
(`LinkageMethod.SINGLE` by default), evaluates the FDP estimate at `hc_grid_length` correlation
thresholds (the default `0` lets the core take $\min(20, p)$ points) and keeps the threshold
`rho_thresh`.

The binary tree method, the nearest-neighbor method and the prior groups evaluate every step on the
whole grid of correlation thresholds. The L-loop and the T-loop read the FDP estimate at one of them,
the reference threshold, which sits at three quarters of the grid (element 15 of the default 20). The
selection then searches all cells of stopping time, voting level and threshold, and `rho_thresh` is
the threshold of the cell it takes. The attributes `FDP_hat_mat`, `Phi_mat` and `Phi_prime` of the
selector therefore hold the values at the reference threshold, while `R_mat`, `v_thresh` and the
selection belong to `rho_thresh`. The values at every threshold are in `FDP_hat_array_bt`,
`Phi_array_bt` and `R_array_bt` of the result, whose `FDP_hat_mat` and `Phi_mat` are empty for these
methods.

The autoregressive and equi-correlated methods draw the same independent dummies as the other methods
and penalize the relative occurrences. The autoregressive method compares a variable with the
neighbors inside a window that reaches `ceil(log(rho_thresh_da) / log(abs(corr_coef)))` columns to each
side, up to the first lag whose correlation `abs(corr_coef)**lag` has fallen to `rho_thresh_da`, a
threshold in $[0, 1)$. The equi-correlated method compares a variable with all other variables and is
skipped when `abs(corr_coef)` does not exceed `rho_thresh_da`. Both methods use the magnitude of the
coefficient. Setting `corr_coef` to `-2` estimates the coefficient from the data, and any other value
outside $[-1, 1]$ gives a warning and is replaced by the estimate.

```{code-cell} python
ar1_control = tsn.TRexDAControl()
ar1_control.K = 10
ar1_control.da_method = tsn.DAMethod.AR1
ar1 = tsn.TRexDASelector(X, y, tFDR=0.1, da_control=ar1_control, seed=7, verbose=False)
ar1_result = ar1.select()
print(ar1.selected_indices)
print(round(ar1_result.corr_coef_used, 3))
```

## The penalty of the last step

All five methods penalize the relative occurrences in the same way. With $\Phi_t(j)$ the relative
occurrence of variable $j$ after $t$ included dummies (step $t$ of the T-loop) and $T$ the stopping
time at which the path is evaluated, its last step, the selector works with

$$
\Phi_t^{\mathrm{DA}}(j) = \Psi_T(j) \, \Phi_t(j), \qquad
\Psi_T(j) = \frac{1}{2 - \min_{j'} |\Phi_T(j) - \Phi_T(j')|}, \qquad t = 1, \dots, T,
$$

where $j'$ runs over the variables that $j$ is compared with, its group, its window or all other
variables. A variable without a group gets $\Psi_T(j) = 1/2$.

This is a deliberate deviation from the papers. Read literally, they recompute the penalty at every
step, $\Psi_t(j)$ from $\Phi_t$, while the selector takes the penalty of the last step for all
steps. The reason is the FDP estimator. It sums over the increments
$\Phi_t^{\mathrm{DA}}(j) - \Phi_{t-1}^{\mathrm{DA}}(j)$ and counts expected false discoveries only
while no increment is negative. One penalty per variable keeps the increments non-negative. A
penalty per step does not, because the penalty of a variable changes from step to step, and the FDP
estimate then becomes too small.

A Monte Carlo comparison of the two constructions with 1,000 runs per setting on block,
autoregressive and independent designs supports the choice. With the nearest-neighbor method the
per-step penalty exceeded a target FDR of 0.1, with 0.15 on an independent design and 0.13 on a
block design, where the last-step penalty gave 0.00 and 0.03. No setting had the last-step penalty
above the target and the per-step penalty below it. The per-step penalty selected more variables
only where its estimate was invalid, and on autoregressive designs the last-step penalty had the
higher true positive rate. The methods `AR1` and `EQUI` used the per-step penalty up to trexselector
1.0.0, so their selections can differ slightly from earlier versions, while `BT`, `NN` and the prior
groups have always used the penalty of the last step.

## Prior groups

When the groups of dependent variables are known, pass them as `prior_groups`, a list of integer
sequences of length $p$ with a group label per variable. The dependency estimation then runs within
the given groups, with hierarchical clustering inside each group, and the calibration grid is built
from the within-group dendrogram heights. The deflation acts on data-driven neighborhoods inside
the known groups, never on the raw groups themselves. Several levels can be supplied, and their
finest common refinement is the constraint. The result then reports `DAMethod.PRIOR_GROUPS` as the
method applied.

```{code-cell} python
blocks = np.repeat(np.arange(1, 11), 10).tolist()
pg_control = tsn.TRexDAControl()
pg_control.K = 10
pg_control.prior_groups = [blocks]
pg = tsn.TRexDASelector(X, y, tFDR=0.1, da_control=pg_control, seed=7, verbose=False)
pg_result = pg.select()
print(pg.selected_indices)
print(pg_result.da_method_used)
```

## Greedy solvers under T-Rex+DA

The deflation relies on the spread of occurrences within a group of dependent variables. A greedy
solver (`TOMP`, `TOOLS`, `TGP`, `TACGP`, `TMP`, `TNCGMP` and `TAFS`) picks the top candidate of a tie
deterministically and removes that spread. The exchangeable-tie band restores it, since statistically
indistinguishable top candidates within a correlated cluster are then picked uniformly at random per
step. T-Rex+DA therefore runs a greedy solver with a band of 0.25 unless the control sets it.
`exch_tie_alpha` of the solver hyperparameters, `solver_params` of `TRexControl`, takes another
width, and 0 switches the band off. The path solvers ignore the option.

Without the band the greedy solvers can exceed the target FDR at a high correlation. In a Monte Carlo
study on AR(1) designs with a correlation of 0.9 (1,000 runs per setting, target FDR 0.2) each of the
seven greedy solvers had an FDR of 0.21 to 0.27 without the band and of 0.13 to 0.17 with it, at a
true positive rate lower by 0.07 to 0.13. At correlations up to 0.8 the target held without the band
as well, and the band cost 0.03 to 0.05 of the true positive rate there.

The study shows the control up to a correlation of 0.9. At 0.95 the target no longer held (500 runs
per setting), with an FDR of up to 0.23 for the path solver `TLARS` and of up to 0.30 for `TOMP` with the
band.

```{code-cell} python
bt_control = tsn.TRexDAControl()
bt_control.solver_type = tsn.TSolverType.TOMP
bt_control.K = 10
bt_control.da_method = tsn.DAMethod.BT
greedy = tsn.TRexDASelector(X, y, tFDR=0.1, da_control=bt_control, seed=7, verbose=False)
greedy.select()
greedy.selected_indices
```

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+DA under autoregressive, block,
heavy-tailed, grouped, nearest-neighbor and equi-correlated dependency, with their results and a
README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_da),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_da)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_da).