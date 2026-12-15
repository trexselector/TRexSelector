---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Working without data copies

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## The rule

The backend works on the caller's data wherever possible. A NumPy array is bound by its memory
address, a memory-mapped file by its mapping, and the preprocessing a method needs is applied in
place and undone afterwards. A design of several gigabytes is therefore held once, by NumPy or by
the file, and not a second time by the backend. This page states the contract that makes it safe.
The bindings hand the memory of a NumPy array {cite}`harris2020numpy` to the C++ core through
pybind11 {cite}`jakob2017pybind11`, as an Eigen map {cite}`guennebaud2010eigen` of the same buffer,
and a memory-mapped file through Boost.Interprocess {cite}`gaztanaga2008interprocess`.

## Pass double matrices

The backend binds double storage in column-major order, the layout Eigen reads without a copy. A
selector takes its design as it is and never converts it. An integer array, a single-precision array
or a C-ordered array, the default layout of NumPy, is refused with a `TypeError` that names the
conversion, and a Fortran-ordered array of doubles passes through untouched. The selector's `X`
attribute is the array of the caller. Convert a design once with
`np.asfortranarray(X, dtype=np.float64)`, or create it as `np.float64` in Fortran order.

```{code-cell} python
import numpy as np
import trexselector as tsn

rng = np.random.default_rng(1)
Xi = rng.integers(0, 3, size=(60, 20))
print(Xi.dtype)
try:
    tsn.TRexSelector(Xi, rng.standard_normal(60), tsn.TRexControl(seed=2, verbose=False))
except TypeError as error:
    print(error)                               # the integers are refused, never copied
Xf = np.asfortranarray(Xi, dtype=np.float64)   # one explicit conversion, zero-copy from here on
sel_f = tsn.TRexSelector(Xf, rng.standard_normal(60), tsn.TRexControl(seed=2, verbose=False))
print(np.shares_memory(sel_f.X, Xf))
sel_f.restore()
```

## Selectors: in place at construction, back at the end

A selector centers and scales `X` in place when it is constructed and writes the original values
back when `select()` returns. The values come back up to rounding, because centering, scaling and
their inverse are floating-point operations. In between, `X` holds the working design. `restore()`
writes back early for a selector that will not run, and a selector that is garbage collected without
running writes back in its finalizer. A `select()` that ends with an error writes back at once and
retires the selector. A selector runs once. After `select()` the design is back at its original
scale, so a second `select()` on the same object raises `RuntimeError`, and a new selector is
constructed for a new run.

```{code-cell} python
n, p = 80, 40
X = np.asfortranarray(rng.standard_normal((n, p)))
y = X[:, 0] * 2 + rng.standard_normal(n)
X_before = X.copy()
control = tsn.TRexControl()
control.K = 10
control.seed = 2
control.verbose = False
sel = tsn.TRexSelector(X, y, control)
print(np.round(np.sqrt((X ** 2).sum(axis=0))[:3], 6))   # the working design: unit columns
sel.select()
print(np.max(np.abs(X - X_before)))                      # restored up to rounding
```

## T-solvers: writers and readers

A T-solver with `normalize = True` or `intercept = True` in its `TSolverOptions` is a writer. It transforms
`X` and `D` in place, keeps the statistics, and holds a claim on both matrices until `restore()` or garbage
collection writes them back. A second writer on a claimed matrix is refused, because a second
transformation would move the data by rounding. The claim covers the memory of the matrix, so a writer
on a view that shares memory with it, such as an overlapping slice, is refused as well, and so are a PCA
that centers it and the in-place transforms of a scaler. The `restore()` of a T-solver takes the three
arrays it was constructed on.

```{code-cell} python
from trexselector.tsolvers.ad import TSolverOptions
from trexselector.tsolvers.ad.lars_based import TSolverLARS, TSolverLASSO

D = np.asfortranarray(rng.standard_normal((n, p)))
w1 = TSolverLARS(X, D, y)
try:
    TSolverLASSO(X, D, y)
except RuntimeError as e:
    print("error:", str(e)[:90], "...")
w1.restore(X, D, y)
```

A solver with `normalize = False` and `intercept = False` is a reader. It runs on the data as it
finds them and never writes, so any number of readers can share one design. A pipeline scales the
design once with a scaler and constructs readers.

```{code-cell} python
from trexselector.ml_methods import LpNormScaler, NormType

sx = LpNormScaler(norm_type=NormType.L2, center=True)
sx.fit_transform_inplace(X)
sd = LpNormScaler(norm_type=NormType.L2, center=True)
sd.fit_transform_inplace(D)
y_c = y - y.mean()
opts = TSolverOptions(normalize=False, intercept=False, precentered=True)
r1 = TSolverLARS(X, D, y_c, opts)
r2 = TSolverLASSO(X, D, y_c, opts)
r1.execute_step(T_stop=2)
r2.execute_step(T_stop=2)
sx.inverse_transform_inplace(X)
sd.inverse_transform_inplace(D)
print(np.max(np.abs(X - X_before)))
```

`y` is never written. The solver centers an internal copy of the response.

## Loading a saved solver

`load()` restores a solver into one constructed on the same data in the same state. Load into a
reader on pre-scaled data, or into a writer constructed with the same options on the same raw data,
which then keeps the duty to write back.

## Mapped files are never read into memory

A memory-mapped matrix is bound through the same interface as a NumPy array. The backend touches the
pages it needs and the file keeps the data, so the working set of a run is the backend's own
buffers, never a copy of the design. The accessor `to_numpy()` of the handle is a view of the
mapping as well, and element access reads from the file, so no accessor copies the design either.

A file opened in `READ_ONLY` mode cannot be written and its view is an array that is not writable, so
it serves exactly the code that only reads. That is a selector under `ScalingMode.NONE`, which takes
the design as supplied, a T-solver that is a reader, and the fits of the regressions. A selector
under `ScalingMode.L2` or `ScalingMode.ZSCORE`, a writer among the T-solvers, the in-place scalers
and `TRexSPCASelector` write into the design, so they refuse such a view with an error and need
`READ_WRITE` mode.

## The low-memory engines

The ridge and elastic-net classes have a `low_memory` engine, made for $p \gg n$, that never
allocates a copy of `X`. The ridge engine forms $n \times n$ kernels instead, which are smaller than `X`
only when $n < p$.

| Class          | `low_memory = False`                                                                                                                                  | `low_memory = True`                                                                                        |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `RidgeCV`      | each fold gathers and standardizes its training rows and takes a thin singular value decomposition (SVD), about three to four copies of `X` in flight | the dual (kernel) form, $n \times n$ kernels accumulated from column blocks read in place, memory $O(n^2)$ |
| `ElasticNet`   | coordinate descent on a centered and standardized working copy, one $n \times p$ matrix                                                               | coordinate descent on `X` itself, no allocation of the size of `X`                                         |
| `ElasticNetCV` | one working copy per fit                                                                                                                              | every fold on `X` itself with a training mask                                                              |

The two engines compute the same estimator on the same grid and agree to rounding. The selectors
that tune $\lambda_2$ by cross-validation (T-Rex+GVS, T-Rex+SPCA and T-Rex+Tikhonov) use these engines,
and the elastic-net tuner of T-Rex+SPCA keeps its peak memory under 0.3 times the size of `X`.

```{code-cell} python
from trexselector.ml_methods import RidgeCV

cv_a = RidgeCV()
cv_a.fit(X, y, n_folds=5, n_lambda=30)
cv_b = RidgeCV(low_memory=True)
cv_b.fit(X, y, n_folds=5, n_lambda=30)
print(np.allclose(cv_a.get_cv_mse(), cv_b.get_cv_mse()))
```

## Measuring the footprint

`get_memory_bytes()` reports what a T-solver holds on the heap. `X` and `D` are borrowed and not
counted.

```{code-cell} python
r1.get_memory_bytes()
```
