---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Parallelism: who owns the cores

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## Two layers of work

A T-Rex run has two layers that could use several cores. The outer layer is the $K$ random
experiments, which are independent of each other and share the design. The inner layer is the work
inside one T-solver: the passes over the design that refresh the correlations, the search for the
next knot of the path, the standardization. The rule of the package is that one layer owns the cores
at a time. Either the experiments run in parallel and every solver runs serially, or the experiments
run in sequence and a solver may split its passes. Nested teams of threads are never formed.

The default is serial. A selector runs its experiments one after the other, every solver runs on one
thread, and a T-solver used on its own runs serially. Parallel work is opt-in through two attributes
of `TRexControl`: `max_outer_threads` for the experiments and `max_inner_threads` for the
solvers' passes.

## The default thread budget of the package

The package is single-threaded by default on every machine. Every parallel region of the backend
runs on an explicit budget, and the methods without a control of their own (the scalers, the
clustering, the ridge and elastic-net regressions, `normalize_design()`, the dummy and data generators) take the
package's default budget of 1. Inside a selector the same kernels take `max_inner_threads`.

`get_num_threads()` reads the default budget, `set_num_threads()` sets it for the process and returns
the previous value, and the `n_threads` argument or the `set_num_threads()` method of those classes
overrides it per object. `get_max_threads()` reports the threads OpenMP can run on this machine, an
upper bound for a budget. In a build without OpenMP every setting is a no-op and the machine count
is one. The code below first sets the default budget to two, the limit under which the pages of this
guide are built, so the first value it prints is 2.

```{code-cell} python
from trexselector.utils import get_max_threads, get_num_threads, set_num_threads

# At most two threads, the limit under which the pages of this guide are built
set_num_threads(min(2, get_max_threads()))
print(get_num_threads())
print(get_max_threads())
```

The selectors and the solvers do not read the default budget. Their budget comes from the control.

## The solvers' passes

`TRexControl.max_inner_threads = m` gives every solver inside the random experiments a
budget of `m` threads for its passes over the design (the correlation refreshes, the step-length
search, the standardization). A pass is split only when it touches at least a million entries of the
design, because the cost of forming a team of threads exceeds the gain below that, so small problems
run serially whatever the budget says. The seeded generators (the dummies, the synthetic designs)
count their work in the same unit with the measured cost of a random draw (about 80 entries) and of
seeding an engine (up to 32,000), so they split from a few thousand entries.

The budget is live when the experiments run in sequence. Inside parallel experiments the solvers
always run serially, because one layer owns the cores at a time. A T-solver used on its own takes
the same budget through `TSolverOptions(n_threads=m)`, and `set_num_threads()` changes it on a live
solver.

## Parallel random experiments

`TRexControl.parallel_rnd_experiments = True` with `max_outer_threads = m` runs the random
experiments on `m` threads (at most $K$). Inside the parallel experiments every solver runs
serially, so the number of threads in use is `max_outer_threads` and nothing more. Both options are
whole numbers of at least 1, and a value below 1 is an error. The lean L-loop strategies (`SEEDED`, `PERMUTATION`,
`PERMUTATION_SEEDED`) run their experiments in sequence in every case and give the cores to the
solvers.

```{code-cell} python
import numpy as np
import trexselector as tsn

rng = np.random.default_rng(12)
n, p = 100, 150
beta = np.r_[np.ones(5), np.zeros(p - 5)]
X = np.asfortranarray(rng.standard_normal((n, p)))
y = X @ beta + rng.standard_normal(n)
```

```{code-cell} python
serial = tsn.TRexSelector(X, y, tsn.TRexControl(K=10, seed=42, verbose=False))
serial.select()
outer_control = tsn.TRexControl(K=10, parallel_rnd_experiments=True, max_outer_threads=2, seed=42, verbose=False)
parallel = tsn.TRexSelector(X, y, outer_control)
parallel.select()
inner_control = tsn.TRexControl(K=10, max_inner_threads=2, seed=42, verbose=False)
budget = tsn.TRexSelector(X, y, inner_control)
budget.select()
print(list(serial.selected_indices))
print(list(serial.selected_indices) == list(parallel.selected_indices))
print(list(serial.selected_indices) == list(budget.selected_indices))
```

On data of this size only the dummy generator crosses the threshold, so the equal selection of `budget`
shows the split generator. The passes of the solvers split on larger designs.

## Determinism

A seeded selector derives one seed per random experiment from `seed` and the experiment index, so
the dummies of experiment $k$ do not depend on which thread draws them or on how many threads there
are. The selection of a seeded run is therefore the same with experiments in sequence and in
parallel, and the same for any thread count of the inner passes. Every reduction inside the solvers
is summed in a fixed order for the same reason.

## Combining with your own parallel loops

A Monte Carlo study usually parallelizes over trials. Then the trials own the cores, and the package
should run serially inside every worker, which is the default. Two details matter.

- With the `fork` start method of `multiprocessing` the workers are forks of the process and inherit
  its default budget. Keep it at one in the process, or set it to one in the workers with
  `set_num_threads(1)`, so that the forks do not oversubscribe the machine.
- With the `spawn` start method, `concurrent.futures.ProcessPoolExecutor` on macOS and Windows, or
  joblib's loky backend, the workers are new interpreters with the default budget of a fresh
  process, one thread. Import the package in the workers and keep the defaults.

Every trial constructs its own data and its own selector, and draws its own dummies with a seed of its
own, so the trials are independent and the study is reproducible.

```python
from concurrent.futures import ProcessPoolExecutor

from trexselector import metrics
from trexselector.utils import set_num_threads


def trial(mc):
    set_num_threads(1)
    rng = np.random.default_rng(mc + 1)
    X = np.asfortranarray(rng.standard_normal((n, p)))
    y = X @ beta + rng.standard_normal(n)
    control = tsn.TRexControl()   # serial inside the worker, the default
    control.K = 10
    # one seed per trial: its own dummies, and the same result in every run
    control.seed = mc + 1
    control.verbose = False
    sel = tsn.TRexSelector(X, y, control)
    sel.select()
    return metrics.fdp(sel.selected_indices, np.flatnonzero(beta).tolist())


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        fdps = list(pool.map(trial, range(20)))
    print(f"mean FDP over 20 trials: {np.mean(fdps):.3f}")
```

Under `spawn` a script needs the guard `if __name__ == "__main__":`, because every worker imports it.

With the `fork` start method, on Linux and macOS, the same trials run in a pool of forks. Every fork
sets its budget to one inside `trial()`.

```python
import multiprocessing

if __name__ == "__main__":
    with multiprocessing.get_context("fork").Pool(2) as pool:
        fdps = pool.map(trial, range(20))
    print(f"mean FDP over 20 trials: {np.mean(fdps):.3f}")
```

Threads of one Python process can also call the package at once, because `select()` releases the
global interpreter lock (GIL).
The calls then share the buffer of the library's warnings, so a warning of one call can be raised by
another of them. The results are not affected, unless a filter turns warnings into errors. Processes, as
above, keep the warnings of each call apart.

## Builds without OpenMP

Every wheel on PyPI bundles the OpenMP runtime of its platform, so threads need no extra install. A
build from source takes OpenMP from the toolchain, and the CMake switch `TREX_WITH_OPENMP=OFF` forces the
single-threaded build where OpenMP exists. Without OpenMP the selections stay the same, and only the
experiments and the passes run in sequence.
