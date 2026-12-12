# trexselector — Python Package

[![PyPI version](https://img.shields.io/pypi/v/trexselector.svg)](https://pypi.org/project/trexselector/)

**Fast variable selection in high-dimensional settings, aiming to control the false discovery rate (FDR).**

The T-Rex selector runs terminating random experiments with dummy variables and fuses their selected active sets into
the final set of selected variables. It aims to control the false discovery rate (FDR), the expected fraction of
false positives among the selected variables, at a user-defined target level while selecting as many variables as
possible, and so reaches a high true positive rate (TPR). It is fast and memory-efficient enough for designs with
millions of variables, as they arise in genomics or financial engineering. Since version 1.0.0 the Python package
provides bindings to the TRexSelector C++ library through pybind11, which replaces the pure-Python implementation of
the 0.6.x releases under the same package name. It is distributed on PyPI and imported as `trexselector`.

The method family is published in a series of papers. The two main journal articles are

> J. Machkour, M. Muma, and D. P. Palomar, "The terminating-random experiments selector: Fast high-dimensional variable selection with false discovery rate control," *Signal Processing*, vol. 231, article 109894, 2025. (<https://doi.org/10.1016/j.sigpro.2025.109894>)
>
> J. Machkour, M. Muma, and D. P. Palomar, "High-dimensional false discovery rate control for dependent variables," *Signal Processing*, vol. 234, article 109990, 2025. (<https://doi.org/10.1016/j.sigpro.2025.109990>)

The References section of the repository (see Links) lists the others, and the docstring of every class names the
papers it builds on.

## Installation

The released package is on the Python Package Index (PyPI). Install it into the active environment:

```bash
pip install trexselector
```

* PyPI provides binary wheels for Linux (x86_64), macOS (arm64) and Windows (x86_64) for Python 3.10 to 3.15, so no
  compiler is needed there. NumPy ≥ 1.26 and SciPy ≥ 1.11 are installed alongside.
* Every wheel bundles the OpenMP runtime of its platform, so the package can run on several threads with no
  further install. By default it runs on one thread. `trexselector.utils.get_max_threads()` reports the threads
  available, which is also the check after an installation.
* A build from source compiles the C++ backend. This needs a C++20 compiler, CMake ≥ 3.24 and the C++ dependencies
  Eigen3, Boost ≥ 1.80 and cereal, as the
  [C++ core README](https://github.com/trexselector/TRexSelector/blob/main/cpp/README.md) lists per platform. OpenMP
  is optional in that build and comes from the toolchain. On macOS the build picks Homebrew's LLVM when it is
  installed (`brew install llvm libomp`), since Apple clang has no OpenMP. Without OpenMP the package runs on one
  thread and `get_max_threads()` returns 1, and the CMake switch `TREX_WITH_OPENMP=OFF` forces that build.

The [GitHub repository](https://github.com/trexselector/TRexSelector) holds the package in its `Python/trexselector/`
subdirectory. The `main` branch carries the released sources, the version that is on PyPI, and the development
happens on the `dev_beyond` branch. A source install from the repository, from its `main` branch:

```bash
pip install git+https://github.com/trexselector/TRexSelector.git#subdirectory=Python/trexselector
```

The single-threaded build from a local clone, at the repository root:

```bash
pip install -C cmake.define.TREX_WITH_OPENMP=OFF Python/trexselector
```

The development install is an editable install without build isolation, so pybind11, scikit-build-core and CMake
must be available in the active environment:

```bash
pip install --no-build-isolation -e Python/trexselector

# Run the test suite against the installed package
pytest Python/trexselector/tests -q
```

## Quick Start

```python
import numpy as np
import trexselector

rng = np.random.default_rng(123)
n, p, num_act = 75, 150, 3        # observations, variables, true actives
beta = np.zeros(p)
beta[:num_act] = 1.0              # coefficient vector with sparse support
true_actives = np.nonzero(beta)[0].tolist()  # 0-based indices

X = np.asfortranarray(rng.standard_normal((n, p)))   # Fortran order, read without a copy
y = X @ beta + rng.standard_normal(n)

sel = trexselector.TRexSelector(X, y, trexselector.TRexControl(tFDR=0.05, verbose=False))
sel.select()

print(f"True active variables: {true_actives}")
print(f"Selected variables:    {sel.selected_indices}")
```

```text
True active variables: [0, 1, 2]
Selected variables:    [0, 1, 2]
```

For the preset target FDR of 5%, the T-Rex selector has selected all true active variables and no false positive in
this example. The target FDR (`tFDR`) has to be chosen according to the requirements of the application.

Every selector of the next section follows the same pattern of construction, `select()` and inspection.

## What the package provides

### Selectors

Seven selectors cover the T-Rex method family, all at the package root. Each takes one control object and returns a
result object from `select()`. The control of a selector that builds on the T-Rex selector derives from
`TRexControl`, so it also carries the T-solver choice, the dummy settings and the thread budgets on the same level
as its own settings.

| Selector                       | Task                                                                    | Control                       |
| ------------------------------ | ----------------------------------------------------------------------- | ----------------------------- |
| `TRexSelector`                 | variable selection that aims to control the FDR, the T-Rex selector     | `TRexControl`                 |
| `TRexDASelector`               | dependency-aware (DA) selection of dependent variables, T-Rex+DA        | `TRexDAControl`               |
| `TRexGVSSelector`              | group variable selection (GVS), T-Rex+GVS                               | `TRexGVSControl`              |
| `TRexScreeningSelector`        | fast screening of many variables with an FDR estimate, T-Rex+Screening  | `TRexScreeningControl`        |
| `TRexBiobankScreeningSelector` | phenotype screening of genomic biobank designs                          | `TRexBiobankScreeningControl` |
| `TRexSPCASelector`             | sparse principal component analysis (SPCA) that aims to control the FDR | `TRexSPCAControl`             |
| `TRexTikhonovSelector`         | selection with a general Tikhonov penalty matrix                        | `TRexTikhonovControl`         |

The selector runs K random experiments on a design of p variables, each experiment with its own dummy matrix, and
its L-loop calibrates the number of dummies as a multiple L of p. The control object sets the strategy of that loop,
`lloop_strategy`, with the `LLoopStrategy` enum.

| Strategy             | Dummies                                                         | Storage    |
| -------------------- | --------------------------------------------------------------- | ---------- |
| `STANDARD` (default) | fresh matrices at every L step, the law of the T-Rex paper      | K matrices |
| `HCONCAT`            | the same K matrices grow by p columns per L step                | K matrices |
| `SEEDED`             | the draws of `STANDARD`, re-derived from the seed at every step | none       |
| `PERMUTATION`        | one base dummy matrix, its rows permuted per experiment         | one matrix |
| `PERMUTATION_SEEDED` | the base matrix and its permutations, re-derived from the seed  | none       |
| `SKIPL`              | no L-loop, the cap `max_dummy_multiplier` is used directly      | K matrices |

The seeded strategies store nothing and suit designs whose dummy matrices do not fit in memory, and they select
exactly as their stored counterparts for the same seed. The dummies are standard Normal by default, and
`DummyDistribution` offers the other laws.

### T-solvers

Each random experiment runs a terminating solver, a T-solver, which stops once a given number of dummies has entered
its path. Sixteen T-solvers are available as classes of their own under `trexselector.tsolvers.ad`, in three families
that are its submodules. `TSolverOptions` holds their options, and `TRexControl.solver_type` picks the one a
selector uses, with the `TSolverType` enum.

* `lars_based`, least angle regression (LARS) based: `TSolverLARS`, `TSolverLASSO`, `TSolverStepwise`,
  `TSolverStagewise`, `TSolverENET`, `TSolverENETAug`, `TSolverIENET`, `TSolverIENETAug` and `TSolverTIKNET`.
* `omp_based`, matching pursuit based: `TSolverOMP`, `TSolverGP`, `TSolverACGP`, `TSolverMP`, `TSolverOOLS` and
  `TSolverNCGMP`.
* `afs_based`, adaptive forward stepwise: `TSolverAFS`.

### ML methods

The machine learning (ML) building blocks the selectors share are available on their own under
`trexselector.ml_methods`: the scalers `ZScoreScaler` and `LpNormScaler`, the decompositions `SVD` and `PCA`,
the regressions `Ridge` and `ElasticNet` with their cross-validated variants `RidgeCV` and `ElasticNetCV`, and
agglomerative clustering through `agglomerative_cluster()` and `cut_tree()` of `trexselector.ml_methods.clustering`.

### Utilities

* Memory-mapped designs: `MemoryMappedMatrix.from_array()` of `trexselector.utils` writes an array to a memory-mapped
  file and returns the handle, `create()` allocates a file of zeros and the constructor opens a file that exists. The
  selectors and T-solvers read the file without a copy. `info()` reports the facts of a handle, `close()` releases
  the mapping and `unlink()` removes the file as well.
* Metrics in `trexselector.metrics`: `fdp()`, `tpp()`, `precision()`, `recall()` and `f1()` on index sets,
  `fdp_dense()` and `tpp_dense()` on coefficient vectors, the counts `true_positives()`, `false_positives()` and
  `false_negatives()`, and `summary()`, which returns all of them for one selection.
* Design helpers at the package root: `normalize_design()`, `gamma_to_K()`, `build_group_centering_K()`,
  `default_lambda2_grid()`, `tikhonov_lambda2_power_rule()` and `gvs_lambda2_power_rule()`.

### Threads

The package runs serially by default, and parallel work is opt-in. `TRexControl(parallel_rnd_experiments=True,
max_outer_threads=m)` runs the random experiments of a selector on `m` threads, `max_inner_threads=m` and
`TSolverOptions(n_threads=m)` give the T-solvers a budget of `m` threads for their passes over the design, and
`trexselector.utils.set_num_threads(m)` sets the default budget of the scalers, the clustering and the ML methods for
the process, which `get_num_threads()` reads. `get_max_threads()` reports the threads OpenMP can run on the machine
and returns 1 without OpenMP (see Installation). Every thread option is a whole number of at least 1, and other values
raise `ValueError`. A seeded run selects the same variables whatever the thread settings.

## Coming from 1.0.3

The names of the package changed in this release, so that C++, R and Python share one set of names.
[MIGRATION.md](https://github.com/trexselector/TRexSelector/blob/main/MIGRATION.md) lists every old and new name.
Every old name stays for one release. Its use raises a `FutureWarning` that names the new name, and then it does
what the new name does. The nested controls changed at once, and their old use raises an error that names what
to use. The selectors take their data and one control, which holds the target `tFDR`, the `seed` and the output
`verbose`. The calls of 1.0.3, with these as arguments, run for one release with a `FutureWarning` for each of
them.

## Documentation

The docstring of every class and function is the reference, reachable with `help(trexselector.TRexSelector)` and the
other names, and the stub files of the package give the signatures to an editor. The
[Examples repository](https://github.com/trexselector/TRexSelector_Examples) carries worked demos in Python, R and
C++, and the R package's thirteen vignettes describe the methods in prose with the same parameters.

## Links

* Project website: <https://trexselector.com>
* Repository of the C++ core and the R and Python packages: <https://github.com/trexselector/TRexSelector>
* Examples in R, Python and C++: <https://github.com/trexselector/TRexSelector_Examples>
* Publications of the method family: <https://github.com/trexselector/TRexSelector/blob/main/PUBLICATIONS.md>
* Bug reports: <https://github.com/trexselector/TRexSelector/issues>
* Team T-Rex, the authors and their contact: <https://github.com/trexselector/TRexSelector/blob/main/AUTHORS.md>

## Citing

[CITATION.cff](https://github.com/trexselector/TRexSelector/blob/main/CITATION.cff) at the repository root carries
the citation metadata of the project.
[PUBLICATIONS.md](https://github.com/trexselector/TRexSelector/blob/main/PUBLICATIONS.md) lists every paper of the
method family, journal articles, conference papers, theses and preprints.

## Bibliography

The three papers at the theoretical core of the framework so far:

<!-- Rendered from references.bib:
     python3 tools/references/render_references.py --format md machkour2025trex machkour2025datrex
         koka2026vdtrex -->
* J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231, Art. no. 109894, 2025, [doi: 10.1016/j.sigpro.2025.109894](https://doi.org/10.1016/j.sigpro.2025.109894).
* J. Machkour, M. Muma, and D. P. Palomar, "High-dimensional false discovery rate control for dependent variables," Signal Process., vol. 234, Art. no. 109990, 2025, [doi: 10.1016/j.sigpro.2025.109990](https://doi.org/10.1016/j.sigpro.2025.109990).
* T. Koka, J. Machkour, D. P. Palomar, and M. Muma, "Virtual dummies: Enabling scalable FDR-controlled variable selection via sequential sampling of null features," [arXiv:2604.07464](https://arxiv.org/abs/2604.07464), 2026 (Submitted to J. Mach. Learn. Res.).

The package builds on the following software, Eigen for the linear algebra of the C++ core, pybind11 for
the bindings and NumPy for the arrays, with cereal for the serialization, Boost.Interprocess for the memory
mapping and OpenMP for the threads inside the core:

<!-- Rendered from references.bib:
     python3 tools/references/render_references.py --format md guennebaud2010eigen jakob2017pybind11
         harris2020numpy -->
* G. Guennebaud, B. Jacob et al., Eigen v3, <https://libeigen.gitlab.io/>, 2010.
* W. Jakob, J. Rhinelander, and D. Moldovan, pybind11: Seamless operability between C++11 and Python, <https://github.com/pybind/pybind11>, 2017.
* C. R. Harris, K. J. Millman, S. J. van der Walt et al., "Array programming with NumPy," Nature, vol. 585, pp. 357–362, 2020, [doi: 10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).

## License

GPL ≥ 3, see [LICENSE](https://github.com/trexselector/TRexSelector/blob/main/Python/trexselector/LICENSE) or the
[GNU General Public License v3](https://www.gnu.org/licenses/gpl-3.0.html).

```text
This program is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
```
