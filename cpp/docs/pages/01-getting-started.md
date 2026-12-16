# Getting started with the TRexSelector library {#getting_started}

[TOC]

## What the library does

The Terminating-Random Experiments (T-Rex) selector is a variable selection method that aims to control
the false discovery rate (FDR) at a target level set by the user, while keeping the selection power high, as
measured by the true positive rate (TPR) \cite machkour2025trex. It applies to low- and high-dimensional
designs but is tailored for the latter.

Its inputs are a design matrix \f$\boldsymbol{X}\f$ with \f$n\f$ observations of \f$p\f$ variables, a
response vector \f$\boldsymbol{y}\f$ of length \f$n\f$ and the target FDR. The selector runs \f$K\f$
random experiments in which the real variables compete with computer-generated dummy variables. The
dummies are random columns with finite mean and variance that act as flagged null variables.

In every experiment the dummies are appended to the design, and a forward selection solver walks its
path until \f$T\f$ dummies have entered the active set. The share of experiments that select a variable
is its relative occurrence, which measures the evidence for that variable.

A dummy enters as easily as a null variable, so the included dummies give an estimate of the false
discoveries. A calibration over the number of dummies, the stopping time and the voting level then
selects as many variables as the FDR target allows. The scheme is not tied to the linear model and is
scalable to millions of variables, given the hardware resources or the disk space for memory mapping.
The library currently supports only the linear model with a response vector and a design matrix.

## The tools of the library

The C++ library is the core of the TRexSelector project. The R package and the Python package are
bindings to it, so the three surfaces select the same variables on the same data. The library is
written in C++20 on top of Eigen and installs as static libraries with CMake package files.

The library has six groups of tools.

- **T-Rex selectors:** the currently supported classes.
  - `TRexSelector`, the core selector, for independent or modestly dependent variables
    \cite machkour2025trex
  - `TRexDASelector` for strongly dependent variables, such as autoregressive, equi-correlated or clustered
    ones \cite machkour2025datrex
  - `TRexGVSSelector` for groups of correlated variables that should enter together \cite machkour2022gvs,
    \cite machkour2023ien
  - `TRexScreeningSelector` for very large \f$p\f$, as a fast first pass before the full selector
    \cite machkour2023screen
  - `TRexBiobankScreeningSelector` for many phenotypes against one genotype matrix \cite machkour2023screen
  - `TRexSPCASelector` for sparse principal component analysis (PCA) \cite machkour2024spca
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
- **Memory-mapped matrices:** disk-backed designs \cite scheidt2023bigtrex are accepted wherever a design in
  memory is accepted. The algorithms do not depend on how the data are stored, so designs larger than the
  random-access memory (RAM) of the machine are processed out of core.
- **Metrics:** false discovery proportion, true positive proportion, precision, recall, the F1 score and a
  summary of all of them.
- **Utilities:** the normalizer of the design, the dummy distributions and the threading functions.

## Installation

The library is built from source with CMake and needs a C++20 compiler. The C++ library builds on Eigen
\cite guennebaud2010eigen for its linear algebra, optionally with a BLAS/LAPACK backend (Accelerate or
OpenBLAS), on Boost \cite boost2026libraries with Boost.Interprocess \cite gaztanaga2008interprocess for the
memory mapping and on cereal \cite grant2017cereal for the serialization.

By default every function of the library runs on one thread. However, to increase the processing speed,
the library optionally supports multi-threading with OpenMP \cite openmp2021spec. Without it, or with
the CMake option `TREX_WITH_OPENMP=OFF`, the library builds single-threaded. The
\ref parallelism "parallelism page" shows how to set more threads.

The README of the library lists the dependencies per platform and the CMake presets. In the folder `cpp/`
of a clone of the [GitHub repository](https://github.com/trexselector/TRexSelector), the local install puts
the headers, the static libraries and the CMake package files under `cpp/install/`:

```bash
cmake --workflow --preset local-install
cmake --install build/release-portable
```

A downstream project finds the library with `find_package()` and links one target, which brings
Eigen, cereal and the other dependencies with it:

```cmake
find_package(TRexSelector REQUIRED)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE TRexSelector::trex_selector_methods)
```

A project outside the install prefix passes it at configure time,
`cmake -S . -B build -DCMAKE_PREFIX_PATH=<clone>/cpp/install`.

The example programs of this guide are built exactly like that against the local install and run
when the documentation is built. Their output is shown under the code. Each page shows the parts of one
program of `cpp/docs/examples/`. The headers and helpers stand at file scope, and the code blocks after them
run in their order inside `int main()`.

The library carries a version of its own. The macros `TREX_LIBRARY_VERSION_MAJOR`,
`TREX_LIBRARY_VERSION_MINOR` and `TREX_LIBRARY_VERSION_PATCH` of the header `utils/version.hpp` name it
for the compiler and `trex::utils::library_version()` at run time, and a bug report names it. The headers of
the selector and the metrics, and the names used on this page:

\snippet{trimleft} getting_started.cpp includes

\snippet{trimleft} getting_started.cpp version
\output{getting_started.version.txt}

## Coming from 1.0.3

The names of the library changed in this release, so that C++, R and Python share one set of names.
The file [MIGRATION.md](https://github.com/trexselector/TRexSelector/blob/main/MIGRATION.md) of the
repository lists every old and new name, and `tools/migration/migrate_cpp_names.py` rewrites the old
names in user code. Types, enumeration types and enumerators keep their old names for one release
with a deprecation warning, while functions and struct fields change at once. Every selector takes its
data and one control, which holds the target `tFDR`, the `seed` and the output `verbose`, and the
constructors and the power rules of 1.0.3 keep working for one release with a deprecation warning.

## A first run of the T-Rex selector

A small helper prints index vectors:

\snippet{trimleft} getting_started.cpp helpers

A Gaussian data set with \f$n = 50\f$ observations, \f$p = 100\f$ variables and three active
variables, drawn with a fixed seed. Indices are 0-based.

\snippet{trimleft} getting_started.cpp data
\output{getting_started.data.txt}

The selector is a class. It takes `Eigen::Map` views of the design and the response, so the data stay
where they are and the design is used in place. Construct it, run it with `select()` and read the results
from its getters. The control object holds the target FDR level `tFDR`, the `seed` and the output
`verbose` with the other settings. A fixed `seed` makes the dummy draws reproducible. The default
`seed = -1` draws them from the hardware entropy source, so every run draws new dummies. The first run
keeps the default target of 0.1. The section \ref trex_selector_seeds "Seeding the selector" on page 3
covers the seeds of a Monte Carlo study.

\snippet{trimleft} getting_started.cpp first-run
\output{getting_started.first-run.txt}

The two metrics of variable selection compare the selection with the true support. The false
discovery proportion (FDP) is the share of false positives among the selected variables and the true
positive proportion (TPP) is the share of the true support that was found. Their expectations are
the FDR and the TPR. The summary returns all counts and rates of a selection in one call.

\snippet{trimleft} getting_started.cpp metrics
\output{getting_started.metrics.txt}

## The result fields

Every selector exposes the calibration it arrived at.

\snippet{trimleft} getting_started.cpp result-fields
\output{getting_started.result-fields.txt}

`get_FDP_hat_mat()` returns the FDP estimate per stopping time (rows) and voting level (columns),
`get_Phi_mat()` the relative occurrence of every variable over the \f$K\f$ experiments after each stopping
time, and `get_voting_grid()` the voting levels. The
\ref trex_selector_result_fields "T-Rex selector page" walks through them.

\snippet{trimleft} getting_started.cpp matrices
\output{getting_started.matrices.txt}

## Choosing a solver {#getting_started_solver}

To support different selection principles, the library allows the user to choose among several
terminating forward selection solvers, which operate inside the random experiments and are set by
`TRexControl::solver_type`. The default is the terminating least angle regression (T-LARS), the solver of
the T-Rex paper \cite machkour2025trex. Next to it stands the LARS family of equiangular path solvers,
such as T-LASSO with the lasso modification or T-ENET, the elastic net variant. The greedy solvers form
the family of the terminating orthogonal matching pursuit (T-OMP) \cite scheidt2026greedy. The
terminating adaptive forward stepwise solver (T-AFS) connects both, because its shrinkage parameter moves
it between forward stepwise selection and the LARS-lasso path. The \ref tsolvers "T-solvers page"
describes all families and the control options of every solver, and every solver also runs on its own.
The run below uses T-LASSO with 10 random experiments instead of the default 20.

\snippet{trimleft} getting_started.cpp solver
\output{getting_started.solver.txt}
