---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# The T-solvers

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## Terminating forward selection

A T-solver is a forward selection algorithm on the enlarged design $[\boldsymbol X, \boldsymbol D]$
of predictors and dummies that stops as soon as `T_stop` dummies are active. The T-Rex selectors run
one inside every random experiment, and every T-solver is available as a class of its own, for a
single terminated path, for a study of the solvers, or as a building block. The terminated form of
each algorithm follows the T-Rex paper {cite}`machkour2025trex`, and that of the greedy family follows
the terminating pursuits {cite}`scheidt2026greedy`. The classes live in the three submodules of
`trexselector.tsolvers.ad`.

| Family | Submodule    | Classes                                          | Algorithm                                                                                                                 |
| ------ | ------------ | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| LARS   | `lars_based` | `TSolverLARS`, `TSolverLASSO`, `TSolverStepwise` | least angle regression and its lasso and stepwise modifications {cite}`efron2004lars,tibshirani1996lasso`                 |
| LARS   | `lars_based` | `TSolverStagewise`                               | forward stagewise {cite}`hastie2007stagewise,tibshirani2015stagewise`                                                     |
| LARS   | `lars_based` | `TSolverENET`, `TSolverENETAug`                  | the elastic net {cite}`zou2005elasticnet`, Gram based and row augmented                                                   |
| LARS   | `lars_based` | `TSolverIENET`, `TSolverIENETAug`                | the informed elastic net {cite}`machkour2023ien`, pathwise and row augmented                                              |
| LARS   | `lars_based` | `TSolverTIKNET`                                  | the Tikhonov net, pathwise                                                                                                |
| OMP    | `omp_based`  | `TSolverOMP`, `TSolverOOLS`                      | orthogonal matching pursuit and orthogonal least squares {cite}`pati1993omp,chen1989ols,blumensath2007ompols`             |
| OMP    | `omp_based`  | `TSolverGP`, `TSolverACGP`                       | gradient and approximate conjugate gradient pursuit {cite}`blumensath2008gp`                                              |
| OMP    | `omp_based`  | `TSolverMP`, `TSolverNCGMP`                      | matching pursuit {cite}`mallat1993mp` and non-negative constrained generalized matching pursuit {cite}`locatello2017mpfw` |
| AFS    | `afs_based`  | `TSolverAFS`                                     | adaptive forward stepwise {cite}`zhang2026afs`                                                                            |

The solvers of the LARS family walk a regularization path, the greedy solvers of the OMP and the AFS
families select one variable per step. The matching and gradient pursuits can select an active variable
again, so they can take more steps than there are active variables. The informed solvers take a
`groups` array, the Tikhonov solver a penalty matrix `tikhonov_K`.

`TSolverENETAug` gives the path of `TSolverENET` and `TSolverIENETAug` that of `TSolverIENET` under the
same options, with the same coefficients and statistics. This holds in exact arithmetic and numerically
on data without ties, and not for the pure T-LARS inner path of `tenet_aug_use_lars`.

## One terminated path

The data are drawn with a fixed seed. `X` and `D` are Fortran-ordered float64 arrays, which the
solvers share without a copy. A C-ordered array, the default layout of NumPy, is refused with a
`TypeError`, and `np.asfortranarray()` converts it once.

```{code-cell} python
import numpy as np

rng = np.random.default_rng(31)
n = 100
p = 50
L = 50
true_support = [1, 8, 16, 32]
beta = np.zeros(p)
beta[true_support] = [2.0, -2.0, 1.5, -1.5]
X = np.asfortranarray(rng.standard_normal((n, p)))
D = np.asfortranarray(rng.standard_normal((n, L)))
y = X @ beta + rng.standard_normal(n)
```

A solver is constructed on `X`, `D`, `y` and a `TSolverOptions` object, and `execute_step()` runs the
path until `T_stop` dummies are active. The path can be continued by calling `execute_step()` again
with a larger `T_stop`.

```{code-cell} python
from trexselector.tsolvers.ad import TSolverOptions
from trexselector.tsolvers.ad.lars_based import TSolverLARS

solver = TSolverLARS(X, D, y)
solver.execute_step(T_stop=3)
print("steps:            ", solver.get_num_steps())
print("active predictors:", solver.get_active_predictor_indices())
print("active dummies:   ", solver.get_active_dummy_indices())
```

Indices are 0-based and the dummies continue after the predictors, so the active set of the enlarged
design runs from 0 to $p + L - 1$.

```{code-cell} python
print("actives:          ", solver.get_actives())
print("dummy start index:", solver.get_dummy_start_index())
print("first actions:    ", solver.get_actions()[:4])
```

`get_actions()` records the path as signed codes per step in the convention of the R package lars,
`+(j + 1)` for the addition and `-(j + 1)` for the removal of the 0-based variable `j`. `get_beta()`
is the coefficient vector of the last step and `get_beta_path()` the whole path, one column per step
with the all-zero start, on the original coefficient scale. `get_rss()`, `get_r2()`, `get_cp()` and
`get_dof()` give the residual sum of squares, $R^2$, Mallows' $C_p$ and the degrees of freedom from the
all-zero start on, and the LARS family adds `get_lambda()`, the knot of the path at the start of each step.

```{code-cell} python
print("beta path:", solver.get_beta_path().shape)
print("beta on the support:", np.round(solver.get_beta()[true_support], 3))
lam = solver.get_lambda()                     # one value per step
k = len(lam)                                 # the other diagnostics start at the all-zero step
path_diag = np.column_stack([lam, solver.get_rss()[-k:], solver.get_r2()[-k:],
                             solver.get_cp()[-k:], solver.get_dof()[-k:]])
print("lambda, rss, r2, cp, dof per step:")
with np.printoptions(suppress=True):
    print(np.round(path_diag[:5], 3))
solver.restore(X, D, y)    # give X and D back before the next solver claims them
```

## The path as a picture

The coefficient paths of a terminated run show what the solver does. A predictor enters at a step and
its coefficient grows from there, and a dummy that enters marks one of the `T_stop` crossings that end
the path. One solver runs to `T_stop = 1`, keeps a snapshot of its path, and continues to `T_stop = 3`,
so the second panel extends the first.

```{code-cell} python
:mystnb:
:  figure:
:    caption: |
:      Figure 1: T-LARS paths terminated at T_stop = 1 and continued to T_stop = 3.
import matplotlib.pyplot as plt


def snapshot(solver):
    """The dense path and the variable that enters at each step (0-based)."""
    path = solver.get_beta_path().copy()                    # (p + L) x (steps + 1)
    entering = [abs(codes[0]) - 1 for codes in solver.get_actions()]
    return path, entering


def draw_path(ax, path, entering, title):
    steps = np.arange(path.shape[1])
    for j in np.flatnonzero(np.any(path != 0, axis=1)):
        if j >= p:
            ax.plot(steps, path[j], color="C1", linestyle="--", linewidth=1.2)
        elif j in true_support:
            ax.plot(steps, path[j], color="C0", linewidth=1.8)
        else:
            ax.plot(steps, path[j], color="0.45", linewidth=1.0)
    for step, j in enumerate(entering, start=1):
        if j >= p:
            ax.axvline(step, color="C1", linestyle=":", linewidth=0.9)
    top = ax.secondary_xaxis("top")                       # the variable that enters at each step
    top.set_xticks(range(1, len(entering) + 1))
    top.set_xticklabels([f"D{j - p}" if j >= p else str(j) for j in entering], fontsize=7)
    top.tick_params(length=0)
    top.spines["top"].set_visible(False)
    ax.set_title(title)
    ax.set_xlabel("Step")


s = TSolverLARS(X, D, y)
s.execute_step(T_stop=1)
first = snapshot(s)
s.execute_step(T_stop=3)
second = snapshot(s)
s.restore(X, D, y)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
draw_path(ax1, *first, "T_stop = 1")
draw_path(ax2, *second, "T_stop = 3, continued")
ax1.set_ylabel("Coefficient")
handles = [plt.Line2D([], [], color="C0", linewidth=1.8, label="true predictor"),
           plt.Line2D([], [], color="0.45", linewidth=1.0, label="other predictor"),
           plt.Line2D([], [], color="C1", linestyle="--", label="dummy"),
           plt.Line2D([], [], color="C1", linestyle=":", linewidth=0.9, label="dummy enters")]
fig.legend(handles=handles, loc="outside center right")
plt.show()
```

The true predictors enter first and keep growing, further predictors follow with small coefficients,
and the dummies end the path. The second panel repeats the first up to its last step and goes on from
there, because the continuation resumes the stored path. The label over each step names the
variable that enters.

## The options

`TSolverOptions` holds every input except the data, the same object for every solver. A solver reads
the fields it needs and ignores the rest. It is constructed with keywords, or its attributes are set
one by one.

| Field                                            | Meaning                                                                                                                                 |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------- |
| `normalize`, `intercept`, `scaling_mode`         | center and scale the columns of `X` and `D` in place (`TSolverScalingMode.L2` or `ZSCORE`) and center `y`                               |
| `precentered`                                    | the caller centered the data, so the active set is capped at $n - 1$ and the intercept counts in the degrees of freedom                 |
| `tol`                                            | the numerical tolerance of the comparisons (machine epsilon by default)                                                                 |
| `tie_seed`                                       | the seed of the tie-break engine (0 by default, so exact ties resolve reproducibly)                                                     |
| `n_threads`                                      | the thread budget of the solver's own passes (1 serial, at least 1, and a pass splits only above about a million entries of the design) |
| `exch_tie_alpha`, `exch_tie_floor`               | the exchangeable-tie band of the greedy solvers                                                                                         |
| `lambda2`                                        | the quadratic penalty of the elastic nets and the Tikhonov net (0.1 by default)                                                         |
| `rho_afs`, `ncgmp_variant`, `tenet_aug_use_lars` | solver-specific switches                                                                                                                |
| `tikhonov_validated`                             | TIKNET skips its check of the penalty matrix, for a caller that has already checked it (false by default)                               |
| `verbose`                                        | print the header of the run and its messages                                                                                            |

```{code-cell} python
from trexselector.tsolvers.ad.lars_based import TSolverENET

en = TSolverENET(X, D, y, TSolverOptions(lambda2=0.5))
en.execute_step(T_stop=3)
print("active predictors:", en.get_active_predictor_indices())
en.restore(X, D, y)
```

## Writers and readers

With `normalize = True` or `intercept = True` (the defaults) a solver is a writer. It centers and
scales the columns of `X` and `D` in place, holds the statistics, and writes the original values
back when `restore()` is called or when the object is garbage collected. A second writer on a
claimed array is an error, because a second in-place transformation would move the data by rounding.
`y` is never written.

`TSolverENETAug` and `TSolverIENETAug` are the exception, because they standardize copies of their own
and never write `X` or `D`.

```{code-cell} python
from trexselector.tsolvers.ad.lars_based import TSolverLASSO

X_before = X.copy(order="F")
w = TSolverLASSO(X, D, y)
print(f"the scaled columns:      {np.abs(X - X_before).max():.2e}")
w.restore(X, D, y)
print(f"restored up to rounding: {np.abs(X - X_before).max():.2e}")
```

A pipeline that runs several solvers on one design scales the data once in front with a scaler and
constructs readers, solvers with `normalize = False` and `intercept = False` that never write.

```{code-cell} python
from trexselector.ml_methods import LpNormScaler, NormType

sx = LpNormScaler(NormType.L2, center=True)
sx.fit_transform_inplace(X)
sd = LpNormScaler(NormType.L2, center=True)
sd.fit_transform_inplace(D)
y_c = y - y.mean()
reader_opts = TSolverOptions(normalize=False, intercept=False, precentered=True)
```

With the data pre-scaled, every family runs on the same design.

```{code-cell} python
from trexselector.tsolvers.ad import lars_based, omp_based, afs_based

constructors = {
    "TLARS": lars_based.TSolverLARS, "TLASSO": lars_based.TSolverLASSO,
    "TSTEPWISE": lars_based.TSolverStepwise, "TSTAGEWISE": lars_based.TSolverStagewise,
    "TENET": lars_based.TSolverENET, "TENETAug": lars_based.TSolverENETAug,
    "TOMP": omp_based.TSolverOMP, "TOOLS": omp_based.TSolverOOLS,
    "TGP": omp_based.TSolverGP, "TACGP": omp_based.TSolverACGP,
    "TMP": omp_based.TSolverMP, "TNCGMP": omp_based.TSolverNCGMP,
    "TAFS": afs_based.TSolverAFS,
}
print(f"{'solver':<11}{'steps':>6}  predictors")
for name, make in constructors.items():
    s = make(X, D, y_c, reader_opts)
    s.execute_step(T_stop=3)
    print(f"{name:<11}{s.get_num_steps():>6}  {s.get_active_predictor_indices()}")
```

The informed solvers and the Tikhonov solver take their structure as an extra argument.

```{code-cell} python
from trexselector.tsolvers.ad.lars_based import TSolverIENET, TSolverIENETAug, TSolverTIKNET

groups = np.repeat(np.arange(5, dtype=np.int32), 10)
structured_opts = TSolverOptions(normalize=False, intercept=False, precentered=True, lambda2=0.5)
ien = TSolverIENET(X, D, y_c, groups, structured_opts)
ien.execute_step(T_stop=3)
print("TIENET:", ien.get_num_steps(), "steps, predictors", ien.get_active_predictor_indices())
ien_aug = TSolverIENETAug(X, D, y_c, groups, structured_opts)
ien_aug.execute_step(T_stop=3)
print("TIENETAug:", ien_aug.get_num_steps(), "steps, predictors", ien_aug.get_active_predictor_indices())
tik = TSolverTIKNET(X, D, y_c, np.eye(p), structured_opts)
tik.execute_step(T_stop=3)
print("TIKNET:", tik.get_num_steps(), "steps, predictors", tik.get_active_predictor_indices())
```

## Saving and loading

`save()` writes the state of a solver to a file, and `load()` restores that state into a solver
constructed on the same data. Loaded into a reader, as here, it continues the path where it was saved.

```{code-cell} python
import os
import shutil
import tempfile

work_dir = tempfile.mkdtemp()
f = os.path.join(work_dir, "tlars_state.bin")
a = TSolverLARS(X, D, y_c, reader_opts)
a.execute_step(T_stop=2)
a.save(f)
b = TSolverLARS(X, D, y_c, reader_opts)
b.load(f)
print("steps after load:", b.get_num_steps())
b.execute_step(T_stop=4)
fresh = TSolverLARS(X, D, y_c, reader_opts)
fresh.execute_step(T_stop=4)
print("same actives:", b.get_actives() == fresh.get_actives())
shutil.rmtree(work_dir)
```

## Memory

`get_memory_bytes()` reports the heap bytes a solver holds (its copy of `y`, the residual, the
correlations, the Cholesky factor, the coefficient path). `X` and `D` are borrowed and not counted.

```{code-cell} python
a.get_memory_bytes()
```

```{code-cell} python
:tags: [remove-cell]
sx.inverse_transform_inplace(X)
sd.inverse_transform_inplace(D)
```

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of the T-solvers and five comparisons of their
performance, with the results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/tsolvers),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/tsolvers) and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/tsolvers).