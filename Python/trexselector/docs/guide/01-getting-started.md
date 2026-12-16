---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Getting started with the trexselector package

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## What the package does

The Terminating-Random Experiments (T-Rex) selector is a variable selection method that aims to control
the false discovery rate (FDR) at a target level set by the user, while keeping the selection power high, as
measured by the true positive rate (TPR) {cite}`machkour2025trex`. It applies to low- and high-dimensional
designs but is tailored for the latter.

Its inputs are a design matrix $\boldsymbol{X}$ with $n$ observations of $p$ variables, a response
vector $\boldsymbol{y}$ of length $n$ and the target FDR. The selector runs $K$ random experiments in
which the real variables compete with computer-generated dummy variables. The dummies are random columns
with finite mean and variance that act as flagged null variables.

In every experiment the dummies are appended to the design, and a forward selection solver walks its
path until $T$ dummies have entered the active set. The share of experiments that select a variable is
its relative occurrence, which measures the evidence for that variable.

A dummy enters as easily as a null variable, so the included dummies give an estimate of the false
discoveries. A calibration over the number of dummies, the stopping time and the voting level then
selects as many variables as the FDR target allows. The scheme is not tied to the linear model and is
scalable to millions of variables, given the hardware resources or the disk space for memory mapping.
The library currently supports only the linear model with a response vector and a design matrix.

## The tools of the package

The Python package is the Python interface to the TRexSelector C++ library. The same library drives
the R package and the C++ software development kit, so the three surfaces select the same variables
on the same data. Since version 1.0.0 the package replaces the pure-Python implementation of the 0.6.x
versions under the same package name [[version 0.6.18](https://pypi.org/project/trexselector/0.6.18/)].

The package has six groups of tools.

- **T-Rex selectors:** the currently supported classes.
  - `TRexSelector`, the core selector, for independent or modestly dependent variables
    {cite}`machkour2025trex`
  - `TRexDASelector` for strongly dependent variables, such as autoregressive, equi-correlated or clustered
    ones {cite}`machkour2025datrex`
  - `TRexGVSSelector` for groups of correlated variables that should enter together
    {cite}`machkour2022gvs,machkour2023ien`
  - `TRexScreeningSelector` for very large $p$, as a fast first pass before the full selector
    {cite}`machkour2023screen`
  - `TRexBiobankScreeningSelector` for many phenotypes against one genotype matrix
    {cite}`machkour2023screen`
  - `TRexSPCASelector` for sparse principal component analysis (PCA) {cite}`machkour2024spca`
  - `TRexTikhonovSelector` for a structured penalty, such as smoothness, a graph Laplacian or groups
- **T-solvers:** the terminating forward selection solvers that the selectors run inside their random
  experiments, also available on their own.
  - the least angle regression (LARS) family
  - the orthogonal matching pursuit (OMP) family
  - adaptive forward stepwise (AFS)
- **Machine learning (ML) methods:**
  - scalers
  - ridge and elastic-net regression with cross-validation
  - singular value decomposition (SVD) and PCA
  - hierarchical clustering
- **Memory-mapped matrices:** disk-backed designs {cite}`scheidt2023bigtrex` are accepted wherever a design
  in memory is accepted. The algorithms do not depend on how the data are stored, so designs larger than the
  random-access memory (RAM) of the machine are processed out of core.
- **Metrics:** false discovery proportion, true positive proportion, precision, recall, the F1 score and a
  summary of all of them.
- **Utilities:** the normalizer of the design, the dummy distributions and the threading functions.

## Installation

The released package is on the Python Package Index (PyPI)
[[package page](https://pypi.org/project/trexselector/)]. Install it into the active environment:

```bash
pip install trexselector
```

Binary wheels exist for Linux (x86_64), macOS (arm64) and Windows (x86_64) for Python 3.10 to 3.15.
The README of the package describes the build from source.

By default every function of the package runs on one thread. However, to increase the processing speed,
the package optionally supports multi-threading with OpenMP, and every wheel carries the OpenMP runtime
of its platform. The [parallelism page](13-parallelism.md) shows how to set more threads.

The Python package builds on NumPy {cite}`harris2020numpy` for its arrays, on SciPy
{cite}`virtanen2020scipy` for sparse penalty matrices and on pybind11 {cite}`jakob2017pybind11` for the
bindings. pip installs NumPy and SciPy together with the package, and pybind11 is needed only for a
build from source.

The package and the C++ library it is built from carry versions of their own. `trexselector.__version__`
names the version of the package and `trexselector.utils.library_version()` that of the library, and a bug
report names both.

```{code-cell} python
import trexselector as tsn
from trexselector.utils import library_version

print(tsn.__version__)
print(library_version())
```

## Coming from 1.0.3

The names of the package changed in this release, so that C++, R and Python share one set of names.
The file [MIGRATION.md](https://github.com/trexselector/TRexSelector/blob/main/MIGRATION.md) of the
repository lists every old and new name. Every old name stays for one release. Its use raises a
`FutureWarning` that names the new name, and then it does what the new name does. The nested controls and
the second control argument of the derived selectors left at once, and their use raises an error that names
what to use. The selectors take their data and one control, which holds the target `tFDR`, the `seed` and the
output `verbose`. The calls of 1.0.3, with these as arguments, run for one release with a `FutureWarning` for
each of them.

## A first run of the T-Rex selector

A small Gaussian data set with $n = 50$ observations, $p = 100$ variables and three active variables,
drawn with a fixed seed. Indices are 0-based.

```{code-cell} python
import numpy as np
import trexselector as tsn

rng = np.random.default_rng(123)
n, p, num_act = 50, 100, 3
beta = np.zeros(p)
beta[:num_act] = 5.0
X = np.asfortranarray(rng.standard_normal((n, p)))   # Fortran order, read without a copy
y = X @ beta + rng.standard_normal(n)
true_support = np.flatnonzero(beta).tolist()
true_support
```

The selectors are classes. Construct one, run it with `select()` and read the results from its
attributes. The control object holds the target FDR level `tFDR`, the `seed` and the output `verbose` with
the other settings. A fixed `seed` makes the dummy draws reproducible. The default `seed = -1` draws them from
the hardware entropy source, so every run draws new dummies. The first run keeps the default target of 0.1.
The section [Seeding the selector](03-trex-selector.md#seeding-the-selector) on page 3 covers the seeds of a
Monte Carlo study.

```{code-cell} python
sel = tsn.TRexSelector(X, y, tsn.TRexControl(seed=1234, verbose=False))
sel.select()
sel.selected_indices
```

The two metrics of variable selection compare the selection with the true support. The false
discovery proportion (FDP) is the share of false positives among the selected variables and the true
positive proportion (TPP) is the share of the true support that was found. Their expectations are
the FDR and the TPR. The summary returns all counts and rates of a selection in one call.

```{code-cell} python
from trexselector import metrics

print("FDP:", metrics.fdp(sel.selected_indices, true_support))
print("TPP:", metrics.tpp(sel.selected_indices, true_support))
metrics.summary(sel.selected_indices, true_support)
```

## The result fields

Every selector exposes the calibration it arrived at.

```{code-cell} python
print("selected:", sel.num_selected)         # number of selected variables
print("T_stop:  ", sel.T_stop)               # stopping time of the T-loop
print("T_star:  ", sel.T_star)               # stopping time of the selection
print("L/p:     ", sel.dummy_multiplier_L)   # dummy multiplier (L/p, for L dummies)
print("v_thresh:", sel.v_thresh)             # voting level of the selection
print("K:       ", sel.K)                    # number of random experiments
```

`FDP_hat_mat` holds the FDP estimate per stopping time (rows) and voting level (columns), `Phi_mat` the
relative occurrence of every variable over the $K$ experiments after each stopping time, and
`voting_grid` the voting levels. The [T-Rex selector page](03-trex-selector.md#the-result-fields)
walks through them.

```{code-cell} python
print(sel.FDP_hat_mat.shape)
print(sel.voting_grid[:6])
print(np.round(sel.FDP_hat_mat[sel.T_stop - 1], 3))
```

## Choosing a solver

To support different selection principles, the package allows the user to choose among several
terminating forward selection solvers, which operate inside the random experiments and are set by
`TRexControl.solver_type`. The default is the terminating least angle regression (T-LARS), the solver of
the T-Rex paper {cite}`machkour2025trex`. Next to it stands the LARS family of equiangular path solvers,
such as T-LASSO with the lasso modification or T-ENET, the elastic net variant. The greedy solvers form
the family of the terminating orthogonal matching pursuit (T-OMP) {cite}`scheidt2026greedy`. The
terminating adaptive forward stepwise solver (T-AFS) connects both, because its shrinkage parameter moves
it between forward stepwise selection and the LARS-lasso path. The [T-solvers page](09-tsolvers.md)
describes all families and the control options of every solver, and every solver also runs on its own. The
run below uses T-LASSO with 10 random experiments instead of the default 20.

```{code-cell} python
control = tsn.TRexControl(solver_type=tsn.TSolverType.TLASSO, K=10, seed=1234, verbose=False)
sel2 = tsn.TRexSelector(X, y, control)
sel2.select()
sel2.selected_indices
```
