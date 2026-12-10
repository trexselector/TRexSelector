<!-- README.md is generated from README.Rmd. Please edit that file -->

# TRexSelector — R Package

[![CRAN](https://www.r-pkg.org/badges/version/TRexSelector)](https://CRAN.R-project.org/package=TRexSelector)

**Fast variable selection in high-dimensional settings, aiming to
control the false discovery rate (FDR).**

The T-Rex selector runs terminating random experiments with dummy
variables and fuses their selected active sets into the final set of
selected variables. It aims to control the false discovery rate (FDR),
the expected fraction of false positives among the selected variables,
at a user-defined target level while selecting as many variables as
possible, and so reaches a high true positive rate (TPR). It is fast and
memory-efficient enough for designs with millions of variables, as they
arise in genomics or financial engineering. Since version 2.0.0 the R
package provides bindings to the TRexSelector C++ library, which
replaces the pure-R implementation of the 1.x releases under the same
package name.

The method family is published in a series of papers. The two main
journal articles are

> J. Machkour, M. Muma, and D. P. Palomar, “The terminating-random
> experiments selector: Fast high-dimensional variable selection with
> false discovery rate control,” *Signal Processing*, vol. 231, article
> 109894, 2025. (<https://doi.org/10.1016/j.sigpro.2025.109894>)
>
> J. Machkour, M. Muma, and D. P. Palomar, “High-dimensional false
> discovery rate control for dependent variables,” *Signal Processing*,
> vol. 234, article 109990, 2025.
> (<https://doi.org/10.1016/j.sigpro.2025.109990>)

The References section of the repository (see Links) lists the others,
and the help page of every class names the papers it builds on.

## Installation

The released package is on the Comprehensive R Archive Network (CRAN).
Install it from an R session:

``` r
install.packages("TRexSelector")
```

- CRAN provides binaries for Windows and macOS, so no compiler is needed
  there.
- On Linux, and for every install from source, the package compiles its
  C++ backend. This needs R ≥ 4.3 and a C++20 compiler (GCC ≥ 10, Clang
  ≥ 12, Apple Clang ≥ 14, or Rtools on Windows).
- OpenMP is optional and enables the threads described below. Where it
  is missing, the package runs on one thread and
  `trex_get_max_threads()` returns 1, which is also the check after an
  installation. The CRAN binary for Windows is built with OpenMP. On
  Linux, `install.packages()` compiles from source with the OpenMP flags
  of R, so the build has OpenMP. CRAN’s R for macOS has no OpenMP, so
  the macOS binary runs on one thread, while a build from source has
  OpenMP when Homebrew’s libomp is installed (the next block), because
  `configure` compiles with its `omp.h` and links the OpenMP runtime
  that R ships.
- Setting `TREX_OPENMP=no` forces the single-threaded build on every
  platform, for example `TREX_OPENMP=no R CMD INSTALL R/TRexSelector`.

For a threaded build on macOS, install libomp with Homebrew and then the
package from source:

``` sh
brew install libomp
```

``` r
install.packages("TRexSelector", type = "source")
```

The [GitHub repository](https://github.com/trexselector/TRexSelector)
holds the package in its `R/TRexSelector/` subdirectory. The `main`
branch carries the released sources, the version that is on CRAN, and
the development happens on the `dev_beyond` branch. An install from the
repository needs the R-side prerequisites (once, from an R session):

``` r
install.packages(c("Rcpp", "RcppEigen", "BH", "Rcereal", "R6"))
```

Then install the package from GitHub or from a local clone:

``` r
# Option 1: Install directly from GitHub (the main branch)
install.packages("remotes")
remotes::install_github("trexselector/TRexSelector", subdir = "R/TRexSelector")

# Option 2: Install from a local clone of the repository
# (from the shell, at the repository root)
# R CMD INSTALL R/TRexSelector
```

The help pages open with:

``` r
library(TRexSelector)
help(package = "TRexSelector")
?TRexSelector
?trex_control
?metric_fdp
?metric_tpp
# etc.
```

To cite the package in publications use:

``` r
citation("TRexSelector")
```

## Quick Start

This section illustrates the basic usage of the package on a small
high-dimensional example.

First, generate a Gaussian data set with sparse support:

``` r
library(TRexSelector)

# Setup
n <- 75 # number of observations
p <- 150 # number of variables
num_act <- 3 # number of true active variables
beta <- c(rep(1, times = num_act), rep(0, times = p - num_act)) # coefficient vector
true_actives <- which(beta > 0) # indices of true active variables

# Generate Gaussian data
set.seed(123)
X <- matrix(stats::rnorm(n * p), nrow = n, ncol = p)
y <- X %*% beta + stats::rnorm(n)
```

Second, run the T-Rex selector for a target FDR of 5%. A function
constructs each selector, here `trex_selector()`, and returns an R6
object, which runs with `$select()` and is read through active fields
such as `$selected_indices` (1-based indices):

``` r
# Seed
set.seed(1234)

# Variable selection via T-Rex
sel <- trex_selector(X, y, trex_control(tFDR = 0.05, verbose = FALSE))
sel$select()

paste0("True active variables: ", paste(as.character(true_actives), collapse = ", "))
#> [1] "True active variables: 1, 2, 3"
paste0("Selected variables:    ", paste(as.character(sel$selected_indices), collapse = ", "))
#> [1] "Selected variables:    1, 2, 3"
```

For the preset target FDR of 5%, the T-Rex selector has selected all
true active variables and no false positive in this example. The target
FDR has to be chosen according to the requirements of the application.

Every selector of the next section follows the same pattern of
construction, `$select()` and inspection.

## What the package provides

### Selectors

Seven selectors cover the T-Rex method family. Each takes a control
list, which carries the T-solver choice, the dummy settings and the
thread budgets.

| Selector | Task | Control |
|----|----|----|
| `TRexSelector` | variable selection that aims to control the FDR, the T-Rex selector | `trex_control()` |
| `TRexDASelector` | dependency-aware (DA) selection of dependent variables, T-Rex+DA | `trex_da_control()` |
| `TRexGVSSelector` | group variable selection (GVS), T-Rex+GVS | `trex_gvs_control()` |
| `TRexScreeningSelector` | fast screening of many variables with an FDR estimate, T-Rex+Screening | `trex_screening_control()` |
| `TRexBiobankScreeningSelector` | phenotype screening of genomic biobank designs | `trex_biobank_screening_control()` |
| `TRexSPCASelector` | sparse principal component analysis (SPCA) that aims to control the FDR | `trex_spca_control()` |
| `TRexTikhonovSelector` | selection with a general Tikhonov penalty matrix | `trex_tikhonov_control()` |

The selector runs K random experiments on a design of p variables, each
experiment with its own dummy matrix, and its L-loop calibrates the
number of dummies as a multiple L of p. The control list sets the
strategy of that loop, `trex_control(lloop_strategy = )`.

| Strategy | Dummies | Storage |
|----|----|----|
| `"STANDARD"` (default) | fresh matrices at every L step, the law of the T-Rex paper | K matrices |
| `"HCONCAT"` | the same K matrices grow by p columns per L step | K matrices |
| `"SEEDED"` | the draws of `"STANDARD"`, re-derived from the seed at every step | none |
| `"PERMUTATION"` | one base dummy matrix, its rows permuted per experiment | one matrix |
| `"PERMUTATION_SEEDED"` | the base matrix and its permutations, re-derived from the seed | none |
| `"SKIPL"` | no L-loop, the cap `max_dummy_multiplier` is used directly | K matrices |

The seeded strategies store nothing and suit designs whose dummy
matrices do not fit in memory, and they select exactly as their stored
counterparts for the same seed. The dummies are standard Normal by
default, and `trex_dummy_distribution()` offers the other laws. The
vignette of the T-Rex selector, `vignette("v03-trex-selector")`,
describes every strategy and the seeds.

### T-solvers

Each random experiment runs a terminating solver, a T-solver, which
stops once a given number of dummies has entered its path. Sixteen
T-solvers are available in three families, `tsolver_options()` holds
their options, and `trex_control(solver_type = )` picks the one a
selector uses.

- Least angle regression (LARS) based: `tsolver_lars()`,
  `tsolver_lasso()`, `tsolver_stepwise()`, `tsolver_stagewise()`,
  `tsolver_enet()`, `tsolver_enet_aug()`, `tsolver_ienet()`,
  `tsolver_ienet_aug()` and `tsolver_tiknet()`.
- Matching pursuit based: `tsolver_omp()`, `tsolver_gp()`,
  `tsolver_acgp()`, `tsolver_mp()`, `tsolver_ools()` and
  `tsolver_ncgmp()`.
- Adaptive forward stepwise: `tsolver_afs()`.

Each function returns an object of an R6 class with the prefix
`TSolver`, such as `TSolverLARS` for `tsolver_lars()`.

### ML methods

The machine learning (ML) building blocks the selectors share are
available on their own: the scalers `ml_zscore_scaler()` and
`ml_lp_norm_scaler()`, the decompositions `ml_svd()` and `ml_pca()`, the
regressions `ml_ridge()` and `ml_elastic_net()` with their
cross-validated variants `ml_ridge_cv()` and `ml_elastic_net_cv()`, and
agglomerative clustering through `ml_agglomerative_cluster()` and
`ml_cut_tree()`. Each function returns an object of the R6 class of the
same name with the prefix `ML`, such as `MLZScoreScaler`.

### Utilities

- Memory-mapped designs: `mem_matrix_from()` writes a matrix to a
  memory-mapped file and `mem_matrix()` wraps such a file, which the
  selectors and T-solvers read without a copy. `mem_create()` gives a
  new file of zeros, `mem_info()` returns the facts of the file, and
  `mem_close()` and `mem_unlink()` release it.
- Metrics: `metric_fdp()`, `metric_tpp()`, `metric_precision()`,
  `metric_recall()` and `metric_f1()` on index sets,
  `metric_fdp_dense()` and `metric_tpp_dense()` on coefficient vectors,
  and `metric_summary()` for all counts and rates of a selection in one
  call.
- Design helpers: `trex_normalize_design()`,
  `trex_dummy_distribution()`, `trex_gamma_to_K()`,
  `trex_build_group_centering_K()`, `trex_default_lambda2_grid()`,
  `trex_tikhonov_lambda2_power_rule()` and
  `trex_gvs_lambda2_power_rule()`.

### Threads

The package runs serially by default, and parallel work is opt-in.
`trex_control(parallel_rnd_experiments = TRUE, max_outer_threads = m)`
runs the random experiments of a selector on `m` threads,
`trex_control(max_inner_threads = m)` and
`tsolver_options(n_threads = m)` give the T-solvers a budget of `m`
threads for their passes over the design, and `trex_set_num_threads(m)`
sets the default budget of the scalers, the clustering and the ML
methods for the session, which `trex_get_num_threads()` reads.
`trex_get_max_threads()` reports the threads OpenMP can run on the
machine and returns 1 without OpenMP (see Installation). A seeded run
selects the same variables whatever the thread settings. The parallelism
vignette, `vignette("v13-parallelism")`, explains which layer owns the
cores.

## Coming from 2.0.3

The names of the package changed in this release, so that C++, R and
Python share one set of names. The file
[MIGRATION.md](https://github.com/trexselector/TRexSelector/blob/main/MIGRATION.md)
of the repository lists every old and new name. Every old name stays for
one release. Its use raises a warning of class `deprecatedWarning` that
names the new name, and then it does what the new name does. The base
control of the derived selectors changed at once, and a call that passes
one stops with an error that names what to use. A function builds each
selector, such as `trex_selector()`, and takes the data and one control,
which holds the target `tFDR`, the `seed` and the output `verbose`.
`$new()` of the classes and the calls of 2.0.3 with these arguments run
for one release with a warning.

## Documentation

The package has an overview vignette, `vignette("TRexSelector")`, and
thirteen pages, listed by `browseVignettes("TRexSelector")` and opened
as `vignette("v03-trex-selector")`. An install from GitHub builds them
with `build_vignettes = TRUE`, and their sources are in the [vignettes
directory](https://github.com/trexselector/TRexSelector/tree/main/R/TRexSelector/vignettes)
of the repository.

1.  Getting started with the TRexSelector package
2.  Dimensionality and FDR control
3.  The T-Rex selector
4.  T-Rex+DA: dependent variables
5.  T-Rex+GVS: grouped variable selection
6.  T-Rex+Screening and the biobank screening
7.  T-Rex+SPCA: sparse principal components
8.  T-Rex+Tikhonov: a general penalty matrix
9.  The T-solvers
10. The ML methods
11. Memory mapping: disk-backed designs
12. Working without data copies
13. Parallelism: who owns the cores

The help page of every selector, T-solver and ML class ends with the
papers it builds on, and `citation("TRexSelector")` lists the package
entry and the T-Rex method papers.

## Links

- Project website: <https://trexselector.com>
- Repository of the C++ core and the R and Python packages:
  <https://github.com/trexselector/TRexSelector>
- Examples in R, Python and C++:
  <https://github.com/trexselector/TRexSelector_Examples>
- Publications of the method family:
  <https://github.com/trexselector/TRexSelector/blob/main/PUBLICATIONS.md>
- Bug reports: <https://github.com/trexselector/TRexSelector/issues>
- Team T-Rex, the authors and their contact:
  <https://github.com/trexselector/TRexSelector/blob/main/AUTHORS.md>

## Citing

`citation("TRexSelector")` gives the package entry and the method
papers, and
[CITATION.cff](https://github.com/trexselector/TRexSelector/blob/main/CITATION.cff)
at the repository root carries the citation metadata of the project.
[PUBLICATIONS.md](https://github.com/trexselector/TRexSelector/blob/main/PUBLICATIONS.md)
lists every paper of the method family, journal articles, conference
papers, theses and preprints.

## Bibliography

The three papers at the theoretical core of the framework so far:

<!-- Rendered from references.bib:
     python3 tools/references/render_references.py --format md machkour2025trex machkour2025datrex
         koka2026vdtrex -->

- J. Machkour, M. Muma, and D. P. Palomar, “The Terminating-Random
  Experiments selector: Fast high-dimensional variable selection with
  false discovery rate control,” Signal Process., vol. 231, Art. no.
  109894, 2025, [doi:
  10.1016/j.sigpro.2025.109894](https://doi.org/10.1016/j.sigpro.2025.109894).
- J. Machkour, M. Muma, and D. P. Palomar, “High-dimensional false
  discovery rate control for dependent variables,” Signal Process.,
  vol. 234, Art. no. 109990, 2025, [doi:
  10.1016/j.sigpro.2025.109990](https://doi.org/10.1016/j.sigpro.2025.109990).
- T. Koka, J. Machkour, D. P. Palomar, and M. Muma, “Virtual dummies:
  Enabling scalable FDR-controlled variable selection via sequential
  sampling of null features,”
  [arXiv:2604.07464](https://arxiv.org/abs/2604.07464), 2026 (Submitted
  to J. Mach. Learn. Res.).

The package builds on the following software, Eigen for the linear
algebra of the C++ core, Rcpp and RcppEigen for the bindings, the Boost
headers of BH for the memory mapping, the cereal headers of Rcereal for
the serialization and R6 for the classes, with OpenMP for the threads
where the toolchain provides it:

<!-- Rendered from references.bib:
     python3 tools/references/render_references.py --format md guennebaud2010eigen eddelbuettel2011rcpp
         bates2013rcppeigen eddelbuettel2025bh wu2024rcereal chang2025r6 -->

- G. Guennebaud, B. Jacob et al., Eigen v3,
  <https://libeigen.gitlab.io/>, 2010.
- D. Eddelbuettel and R. François, “Rcpp: Seamless R and C++
  integration,” J. Stat. Softw., vol. 40, no. 8, pp. 1–18, 2011, [doi:
  10.18637/jss.v040.i08](https://doi.org/10.18637/jss.v040.i08).
- D. Bates and D. Eddelbuettel, “Fast and elegant numerical linear
  algebra using the RcppEigen package,” J. Stat. Softw., vol. 52, no. 5,
  pp. 1–24, 2013, [doi:
  10.18637/jss.v052.i05](https://doi.org/10.18637/jss.v052.i05).
- D. Eddelbuettel, J. W. Emerson, and M. J. Kane, BH: Boost C++ header
  files, <https://CRAN.R-project.org/package=BH>, 2025, [doi:
  10.32614/CRAN.package.BH](https://doi.org/10.32614/CRAN.package.BH).
- W. Wu, Rcereal: Cereal headers for R and C++ serialization,
  <https://CRAN.R-project.org/package=Rcereal>, 2024, [doi:
  10.32614/CRAN.package.Rcereal](https://doi.org/10.32614/CRAN.package.Rcereal).
- W. Chang, R6: Encapsulated classes with reference semantics,
  <https://CRAN.R-project.org/package=R6>, 2025, [doi:
  10.32614/CRAN.package.R6](https://doi.org/10.32614/CRAN.package.R6).

## License

GPL ≥ 3, see the [GNU General Public License
v3](https://www.gnu.org/licenses/gpl-3.0.html).

```text
This program is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
```
