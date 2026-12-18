---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# The T-Rex selector

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## How the selector works

The T-Rex selector turns a forward selection method, which grows a model one variable at a time, into a
procedure that aims to control the FDR at a target set by the user {cite}`machkour2025trex`. It lets dummy
variables, drawn independently of the data, compete with the original variables. The
[dimensionality page](02-dimensionality.md) defines the FDR and the TPR. The selector proceeds in five
steps.

1. Generate $K$ dummy matrices $\boldsymbol D_1, \ldots, \boldsymbol D_K$ with $L$ columns of independent
   standard normal entries each.
2. Append each dummy matrix to $\boldsymbol X$, which gives the enlarged designs
   $[\boldsymbol X \; \boldsymbol D_k]$ with $p + L$ columns.
3. Run the forward selection method on each enlarged design and terminate it as soon as $T$ dummies have
   entered. The original variables included up to that point form the candidate set $\mathcal C_k(T)$ of
   random experiment $k$, and the dummies are discarded.
4. Raise $T$ by one and repeat step 3 while the estimate of the FDP stays within the target.
5. Fuse the $K$ candidate sets into the selection through the relative occurrences of the variables.

```{figure} figures/trex_scheme.png
:width: 100%
:align: center

Figure 1: The T-Rex selector. Each of the $K$ random experiments appends its own dummy matrix to the
design, runs a forward selection method until $T$ dummies have entered and returns its candidate set.
The calibration fuses the candidate sets, estimates the FDP and raises $T$ until the estimate exceeds
the target level $\alpha$.
```

The enlarged design is notation. The selector keeps $\boldsymbol X$ and the dummies apart, and the solvers
address the columns of both through one index space, so the design is never copied. A dummy that enters a
random experiment is a flagged null variable, which makes the dummies a negative control group.

```{figure} figures/enlarged_design.png
:width: 100%
:align: center

Figure 2: The enlarged design of random experiment $k$, with the $p$ original variables, active and null,
and the $L$ dummy columns of $\boldsymbol D_k$.
```

The relative occurrence of variable $j$ is the share of the $K$ candidate sets that include it, and the
selection at voting level $v \in [0.5, 1)$ holds the variables whose relative occurrence exceeds that
level,

$$
\Phi_T(j) = \frac{1}{K} \sum_{k=1}^{K} \mathbf{1}\{j \in \mathcal{C}_k(T)\},
\qquad
\widehat{\mathcal{A}}(v, T) = \{j : \Phi_T(j) > v\}.
$$

A selected variable has therefore entered more than half of the random experiments. The number of
selected null variables is not observable, so the selector estimates it. Active variables tend to enter
early, null variables and dummies later and interspersed with each other. The selector deflates the
occurrence increments of the later steps by the ratio of the dummies to the candidates included at that
step, which gives the deflated relative occurrences $\Phi'_T(j)$, and estimates the FDP of a selection
as

$$
\widehat{\operatorname{FDP}}(v, T) = \frac{\sum_{j \in \widehat{\mathcal{A}}(v, T)} \bigl(1 - \Phi'_T(j)\bigr)}
{\max\{|\widehat{\mathcal{A}}(v, T)|, 1\}}.
$$

Each term $1 - \Phi'_T(j)$ estimates the probability that the selected variable $j$ is a false discovery.
The T-Rex paper {cite}`machkour2025trex` gives the deflation in full, the theory of the selector and
simulations over a wide range of settings.

## The calibration

The calibration sets the number of dummies $L$, the stopping time $T$ and the voting level $v$ from the data and
the target alone. The L-loop starts with $L = p$ dummies and adds $p$ at a time until the FDP estimate at the
reference voting level $\tilde v = 0.75$, or the highest grid level below it, no longer exceeds the target, or
until $L$ reaches the cap of `max_dummy_multiplier` times $p$. The T-loop then raises $T$ one dummy at a time until
the estimate at the highest voting level exceeds the target, or until $\lceil n / 2 \rceil$ under `use_max_T_stop`.
`T_stop` is the stopping time at which it ended.

The voting grid runs from 0.5 in steps of $1/K$ up to its last level below 1, 0.95 for $K = 20$, as in
the T-Rex paper. A relative occurrence is a multiple of $1/K$, so that last level selects the variables
that all $K$ experiments include. The number of random experiments $K$ is not calibrated. A larger $K$
makes the vote finer at a proportional cost, and the T-Rex paper reports excellent results from $K = 20$
on, the default, and no notable gain beyond $K = 100$.

The selection is the cell $(v, T)$ with the most selected variables among the stopping times before
`T_stop` (only $T = 1$ when `T_stop` is 1) whose FDP estimate does not exceed the target. Among equal
counts the highest voting level wins, then the latest stopping time. Its voting level is `v_thresh` and
its stopping time `T_star`, which in most runs lies one step before `T_stop` and sometimes earlier. When
no cell meets the target, the selection is empty, `v_thresh` is 1, above every level of the grid, and
`T_star` is 0.

After the selection the selector reports how much the FDP estimate of the selected cell depends on the
random experiments. A jackknife leaves each of the $K$ experiments out once and forms the estimate
again from the others, while the selection of the run stays as it is. `mean_FDP_hat` is the mean of the
$K$ resulting pseudo-values, cut to the range from 0 to 1, and `sd_FDP_hat` is the standard error of
the estimate with respect to the experiments, the standard deviation of the pseudo-values divided by
$\sqrt{K}$. The two numbers describe the influence of the dummies on the estimate for the selection of
the run, and they carry no confidence level. They are 0 for an empty selection and NaN before
`select()`. The selection rule does not use them, and the mean can lie above the target.

`tloop_stagnation_stop` ends the T-loop early when the selection at the highest feasible voting level
has not grown for `tloop_max_stagnant_steps` steps in a row {cite}`scheidt2026greedy`. It defaults to
`None`, which resolves to off for the equiangular path solvers (T-LARS, T-LASSO, the elastic nets and
the Tikhonov net TIKNET) and to on for the greedy solvers.

The two tables map the symbols onto the settings of `TRexControl` and onto the attributes of the selector.

| Symbol     | Meaning                                         | Setting                                             | Default         |
| ---------- | ----------------------------------------------- | --------------------------------------------------- | --------------- |
| $\alpha$   | target FDR                                      | `tFDR`                                              | 0.1             |
| $K$        | number of random experiments                    | `K`                                                 | 20              |
| $L$        | dummies per experiment, grown in steps of $p$   | `max_dummy_multiplier`, the cap of $L / p$          | 10              |
| $T$        | stopping time, bounded by $\lceil n / 2 \rceil$ | `use_max_T_stop`                                    | `True`          |
| $\tilde v$ | reference voting level of the L-loop            | `opt_thresh`                                        | 0.75            |
|            | stagnation stop of the T-loop                   | `tloop_stagnation_stop`, `tloop_max_stagnant_steps` | by solver, 5    |
|            | dummy distribution                              | `dummy_distribution`                                | standard normal |
|            | forward selection method                        | `solver_type`                                       | `TLARS`         |

| Symbol                                    | Meaning                                               | Attribute                                         |
| ----------------------------------------- | ----------------------------------------------------- | ------------------------------------------------- |
| $\widehat{\mathcal{A}}(v^*, T^*)$         | the selection                                         | `selected_indices`                                |
| $v^*$                                     | voting level of the selection                         | `v_thresh`                                        |
| $T^*$                                     | stopping time of the selection                        | `T_star`                                          |
|                                           | stopping time at which the T-loop stopped             | `T_stop`                                          |
| $L$                                       | calibrated number of dummies                          | `num_dummies`, and `dummy_multiplier_L` $= L / p$ |
| $\Phi_T(j)$                               | relative occurrences per stopping time                | `Phi_mat`                                         |
| $\Phi'_T(j)$                              | deflated occurrences, at most 1, possibly negative    | `Phi_prime`                                       |
| $\widehat{\operatorname{FDP}}(v, T)$      | FDP estimate per stopping time and voting level       | `FDP_hat_mat`, `voting_grid`                      |
|                                           | mean of that estimate at the selection (jackknife)    | `mean_FDP_hat`                                    |
|                                           | its standard error over the random experiments        | `sd_FDP_hat`                                      |
| $\lvert\widehat{\mathcal{A}}(v, T)\rvert$ | selected variables per stopping time and voting level | `R_mat`                                           |
|                                           | centering and scaling constants                       | `X_means`, `X_scales`, `y_mean`                   |

## Data setup and running the model

The data are drawn with a fixed seed, $n = 100$ observations, $p = 150$ variables, five of them active.
The design is created in Fortran order, the layout the core reads without a copy (see the section on the
design below). Indices are 0-based.

```{code-cell} python
import numpy as np
import trexselector as tsn
from trexselector import metrics

rng = np.random.default_rng(123)
n, p = 100, 150
beta = np.zeros(p)
beta[:5] = 1.0
true_support = np.flatnonzero(beta).tolist()
X = np.asfortranarray(rng.standard_normal((n, p)))
y = X @ beta + rng.standard_normal(n)
```

```{code-cell} python
:mystnb:
:  figure:
:    caption: |
:      Figure 3: Absolute correlations of the first 60 variables. They are independent, so only the diagonal
:      stands out, and green ticks mark the active variables.
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

teal = LinearSegmentedColormap.from_list("teal", ["#FFFFFF", "#BFDDDA", "#6BB2AD", "#336C68", "#1E3F3C"])
corr = np.abs(np.corrcoef(X[:, :60], rowvar=False))   # absolute correlations of the columns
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

```{code-cell} python
sel = tsn.TRexSelector(X, y, tsn.TRexControl(seed=42, verbose=False))
sel.select()
sel.selected_indices
```

### Seeding the selector

`seed`, a field of the control, initializes the dummy draws. With a fixed seed a run is reproducible on
one platform. The dummies are drawn with the random engines and distributions of the C++ standard library. The
engines give the same numbers on every platform, but the distributions, the normal one included, differ between
standard library implementations, so a seeded run on macOS, Linux and Windows draws different dummies and can
select differently in the borderline cases.

A seed of 0 or more makes a run deterministic. A Monte Carlo study gives every trial a seed of its own,
which keeps the study reproducible, or sets `seed=-1` (the default). With -1 every trial draws its
dummies from the hardware entropy source, and the study is not reproducible bit by bit.

### The result fields

```{code-cell} python
print("T_stop:  ", sel.T_stop)
print("T_star:  ", sel.T_star)
print("L/p:     ", sel.dummy_multiplier_L)
print("v_thresh:", sel.v_thresh)
print(f"mean_FDP_hat: {sel.mean_FDP_hat:.6g}, sd_FDP_hat: {sel.sd_FDP_hat:.6g}")
print("voting grid:", np.round(sel.voting_grid, 2))
```

The rows of `FDP_hat_mat` and `Phi_mat` belong to the stopping times 1 to `T_stop`, and the rows of
`R_mat` to the stopping times 1 to `T_stop - 1`, because the cells at `T_stop` are not part of the
selection (one row each when `T_stop` is 1). The rows are 0-based, so the row of stopping time $t$ is
$t - 1$. `get_result()` returns all of these fields in one `TRexResult`, which is the object that
`select()` returned. It is assembled at every call, so the returned object is kept when it is read more
than once. The result can be pickled, and a pickle loads in the version of the package that wrote it.

```{code-cell} python
fdp_hat = sel.FDP_hat_mat      # stopping times x voting levels
R_mat = sel.R_mat              # selected variables per cell
print("FDP_hat_mat:", fdp_hat.shape)
print("R_mat:      ", R_mat.shape)
print("FDP_hat, row of T_stop:", np.round(fdp_hat[sel.T_stop - 1], 3))
if sel.T_star > 0:             # T_star is 0 when no cell is feasible
    print("FDP_hat, row of T_star:", np.round(fdp_hat[sel.T_star - 1], 3))
    print("R_mat,   row of T_star:", R_mat[sel.T_star - 1].astype(int))
```

```{code-cell} python
:mystnb:
:  figure:
:    caption: |
:      Figure 4: Relative occurrences at `T_star`, the stopping time of the selection, for the variables that
:      entered at least one candidate set. The selection holds the variables above the dashed voting level, and
:      the true support stands out.
import matplotlib.pyplot as plt

phi = sel.Phi_mat[sel.T_star - 1]          # the row of the selection
variable = np.arange(p)
drawn = phi > 0                            # the variables that entered at least once
true = drawn & np.isin(variable, true_support)
other = drawn & ~np.isin(variable, true_support)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.vlines(variable[true], 0, phi[true], colors="#1A9850", linewidth=2, zorder=2)
ax.plot(variable[true], phi[true], "o", color="#1A9850", markersize=6, label="true support", zorder=3)
ax.vlines(variable[other], 0, phi[other], colors="#D95F02", linewidth=1.2, zorder=2)
ax.plot(variable[other], phi[other], "o", color="#D95F02", markersize=4, label="other", zorder=3)
ax.axhline(sel.v_thresh, linestyle="--", color="0.15", linewidth=1.2, label="voting level", zorder=1)
ax.set_xlim(-2, p + 1)
ax.set_ylim(0, 1.08)
ax.set_xlabel("Variable")
ax.set_ylabel("Relative occurrence")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, frameon=False)
plt.show()
```

## Dummies

### Dummy generation

The dummies are standard normal by default, and their law matters little for a large number of
observations $n$. For any distribution with finite mean and variance, the sample correlations between
the dummies and the residual of a correlation-based forward selection approach the same normal limit as
$n$ grows, and the supplement of the T-Rex paper finds no visible difference between normal, uniform,
Student t and Gumbel dummies {cite}`machkour2025trex`. This holds for draws without reference to the
design, while knockoffs have to mimic its covariance. `DummyDistribution` offers the uniform,
Rademacher, Student t, Laplace, Gumbel, triangle, uniform sphere, Mammen {cite}`mammen1993bootstrap`,
constrained sparse Rademacher and logistic distributions through its named constructors,
`DummyDistribution.normal()`, `DummyDistribution.student_t(df)` and so on.

```{code-cell} python
control = tsn.TRexControl(dummy_distribution=tsn.DummyDistribution.student_t(3.0), K=10, seed=42,
                          verbose=False)
t_sel = tsn.TRexSelector(X, y, control)
t_sel.select()
t_sel.selected_indices
```

### The L-loop strategies

`lloop_strategy` of `TRexControl` says how the L-loop produces its dummies, with the `LLoopStrategy` enum.

| Strategy             | Dummies                                                         | Storage      |
| -------------------- | --------------------------------------------------------------- | ------------ |
| `STANDARD` (default) | fresh matrices at every L step                                  | $K$ matrices |
| `HCONCAT`            | the same $K$ matrices grow by $p$ columns per L step            | $K$ matrices |
| `SEEDED`             | the draws of `STANDARD`, re-derived from the seed at every step | none         |
| `PERMUTATION`        | one base dummy matrix, its rows permuted per experiment         | one matrix   |
| `PERMUTATION_SEEDED` | the base matrix and its permutations, re-derived from the seed  | none         |
| `SKIPL`              | no L-loop, the cap `max_dummy_multiplier` is used directly      | $K$ matrices |

`SKIPL` skips the calibration of $L$ and runs with the cap at once. Under a large fixed $L$ without the stagnation
stop its FDP estimate is anti-conservative, because the T-loop runs deep and the same few null variables keep
entering across the random experiments. In the Examples demo 04 (signal-to-noise ratio 5, $T$ about 145) `SKIPL`
with $L = 20\,p$ under T-LARS reached an FDR of 0.130 to 0.133 at a target of 0.1 in R, Python and C++, and 0.021
to 0.026 when the stagnation stop was on. The selector therefore warns from a cap of 10 on, the default, whenever a
path solver runs without the stop, and the calibrated strategies are the safe choice.

The seeded strategies store nothing and suit designs where the $K \cdot L$ dummy columns do not fit in
memory. `SEEDED` selects exactly as `STANDARD` for the same seed, and `PERMUTATION_SEEDED` exactly as
`PERMUTATION`. Fresh and grown dummies give nearly the same FDR. In a paired study of 500 trials in nine
cells ($n = 300$, $p = 1{,}000$, ten active variables, $K = 20$, T-LARS) the FDR agreed within Monte
Carlo error in eight cells and differed by 0.008 in the ninth, and the grown form `HCONCAT` was ahead in
TPR by 0.5 percentage points on average, because it calibrates a larger $L$ and runs longer T-loops.

```{code-cell} python
for strategy in (tsn.LLoopStrategy.HCONCAT, tsn.LLoopStrategy.STANDARD, tsn.LLoopStrategy.SEEDED):
    control = tsn.TRexControl(lloop_strategy=strategy, K=10, seed=42, verbose=False)
    s_sel = tsn.TRexSelector(X, y, control)
    s_sel.select()
    print(f"{strategy.name:<10} L/p = {s_sel.dummy_multiplier_L}  T_stop = {s_sel.T_stop}  "
          f"selected: {' '.join(str(j) for j in s_sel.selected_indices)}")
```

## Preparing the design

### Scaling modes

The selector standardizes the design before the random experiments. `scaling_mode = ScalingMode.L2`
(default) centers `X` and `y` and divides each column of `X` by its L2 norm, `ScalingMode.ZSCORE`
divides by the sample standard deviation instead, and the dummies follow the same convention.
`ScalingMode.NONE` takes `X` and `y` as supplied, for a design that was preprocessed by the caller or
for a dictionary whose columns must not be centered (steering vectors, Fourier atoms).
`normalize_design()` reproduces the selector's own preprocessing and returns a `NormalizedDesign` with the
normalized copies `X` and `y` and their parameters `params`. `precentered = True` states that the caller
centered `X` and `y`, and a pre-normalized design under `ScalingMode.NONE` then selects exactly as the raw
design under `ScalingMode.L2`.

```{code-cell} python
d = tsn.normalize_design(X, y, scaling_mode=tsn.ScalingMode.L2)
print(np.round(d.X.mean(axis=0)[:3], 12))
print(np.linalg.norm(d.X, axis=0)[:3])
print(np.round(d.params.X_scales[:3], 4))
control = tsn.TRexControl(scaling_mode=tsn.ScalingMode.NONE, precentered=True, seed=42, verbose=False)
n_sel = tsn.TRexSelector(d.X, d.y, control)
n_sel.select()
np.array_equal(n_sel.selected_indices, sel.selected_indices)
```

The selector rejects non-finite entries and constant columns with a `ValueError` that gives the index.
Under `ScalingMode.NONE` constant columns pass, and only all-zero ones are rejected.

### The design is used in place

The selector centers and scales `X` in place at construction and writes the original values back
when `select()` returns, so no copy of the design is made. Between construction and `select()` the
array holds the working design. `restore()` gives it back early when a constructed selector will not
run. The binding hands a Fortran-ordered `float64` array to the core as it is, which is why the
design of this page was created with `np.asfortranarray()`. An array of another layout or type is
refused with a `TypeError` that names this conversion, so the selector never works on a hidden copy.
The page on [working without data copies](12-no-copies.md) has the full contract.

```{code-cell} python
X_before = X.copy()
r_sel = tsn.TRexSelector(X, y, tsn.TRexControl(seed=42, verbose=False))
print(np.abs(X - X_before).max())      # the working design
r_sel.restore()
print(np.abs(X - X_before).max())      # restored up to rounding
```

## The FDR in a small simulation

A Monte Carlo study over five target levels, in which every trial draws its own data and its own dummies. The
metrics of the package evaluate a selection when the true support is known. `fdp()` and `tpp()` of the module
`trexselector.metrics` compute the FDP and the TPP from index sets, and `fdp_dense()` and `tpp_dense()` from
coefficient vectors. `summary()` returns them with the precision, the F1 score and the three counts in one
`MetricsSummary`, and the study calls it once per trial.

```{code-cell} python
tFDR_vec = [0.01, 0.05, 0.1, 0.2, 0.3]
MC = 25
fdp = np.empty((MC, len(tFDR_vec)))
tpp = np.empty_like(fdp)
for t, target in enumerate(tFDR_vec):
    for mc in range(MC):
        seed = 1000 * (t + 1) + mc + 1
        rng_mc = np.random.default_rng(seed)
        X_mc = np.asfortranarray(rng_mc.standard_normal((n, p)))
        y_mc = X_mc @ beta + rng_mc.standard_normal(n)
        control = tsn.TRexControl(tFDR=target, K=10, seed=seed, verbose=False)
        s = tsn.TRexSelector(X_mc, y_mc, control)
        s.select()
        m = metrics.summary(s.selected_indices, true_support)
        fdp[mc, t] = m.fdp
        tpp[mc, t] = m.tpp
for target, f, tp in zip(tFDR_vec, fdp.mean(axis=0), tpp.mean(axis=0)):
    print(f"tFDR {target:.2f}   FDR {f:.3f}   TPR {tp:.3f}")
```

```{code-cell} python
:mystnb:
:  figure:
:    caption: |
:      Figure 5: The FDP (left) and the TPP (right) against the target FDR, each averaged over 25 trials. The
:      averaged FDP stays below the target at every level.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.5))
ax1.plot(tFDR_vec, fdp.mean(axis=0), "o-", label=f"mean over {MC} trials")
ax1.plot([0, 0.32], [0, 0.32], "--", color="C1", label="FDR equal to the target")
ax1.set_xlim(0, 0.32)
ax1.set_xticks(tFDR_vec)
ax1.set_ylim(0, 0.5)
ax1.set_xlabel("Target FDR")
ax1.set_ylabel("FDR")
ax2.plot(tFDR_vec, tpp.mean(axis=0), "o-")
ax2.set_xlim(0, 0.32)
ax2.set_xticks(tFDR_vec)
ax2.set_ylim(0, 1.05)
ax2.set_xlabel("Target FDR")
ax2.set_ylabel("TPR")
fig.legend(*ax1.get_legend_handles_labels(), loc="outside center right")
plt.show()
```

At the target 0.01 the selection stays empty in all 25 trials, so the TPR is 0 there. With five active
variables the FDP estimate of a non-empty selection did not fall that low in any trial. The simulations of
the T-Rex paper {cite}`machkour2025trex` show the same over a far wider range of settings.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of the T-Rex selector, from single runs over
fixed and variable supports, the dummy strategies and distributions to memory-mapped designs and
scalability, with their results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_core),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_core)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_core).
