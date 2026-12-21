# TRexSelector 2.1.0

## Summary of the update

A feature release after 2.0.3, which is on CRAN since 2026-11-20 with OK on every flavor of the check page.

* The coordinate-descent solver family is removed, as 2.0.2 announced. The homotopy solvers of the same
  problems replace it, and the selections of the other solvers do not change.

* The package takes the names of the C++ library and the Python package, so that the three share one set of
  names. A function builds each selector, such as `trex_selector()`, and takes the data and one control. The
  old names, `$new()` of the classes and the calls of 2.0.3 that pass `tFDR`, `seed` and `verbose` as
  arguments keep working for one release with a warning of class `deprecatedWarning`. A base control beside
  the control of a derived selector stops with an error that names the new way.

* Some results change. The voting grid ends at `1 - 1/K`, as in the T-Rex paper, the default grid of the
  lambda2 rule of `trex_gvs_selector()` has 100 points instead of 1,000, and `trex_spca_selector()` derives
  the seed of each component in another way.

* The package no longer calls `strip --strip-debug`. The mail of the CRAN Team of 2026-12-21 ("CRAN packages
  calling strip --strip-debug") named the rule of `src/Makevars.in` that removed the debug symbols of the
  shared object on Linux. The rule is gone, and the shared object keeps its symbols on every platform.

NEWS.md lists every change, the corrections under "Fixed". The package has no reverse dependencies on CRAN.

## Test environments

* macOS 27.3 (Apple silicon), R 4.6.1, Apple clang 21.0: `R CMD check --as-cran`, also with the
  CPU-to-elapsed thresholds CRAN applies (`_R_CHECK_*_TIMING_CPU_TO_ELAPSED_THRESHOLD_` at 2.5).
* R-devel (2026-11-08 r90859, GCC 16.2) in a rocker/r-devel container (Debian, x86_64):
  `R CMD check --as-cran`.
* clang 18 with libc++ 18 in an Ubuntu 24.04 container (arm64), R 4.3.3, with the flags of the
  fedora-clang flavor (`-O3 -Wall -pedantic -frtti -Wp,-D_FORTIFY_SOURCE=3`), Rcpp built the same way and
  an R process that also holds the GNU C++ library, the configuration of the ERROR of 2.0.2. An error raised
  inside the random experiments keeps its message, and the testthat suite and the examples pass under
  `OMP_THREAD_LIMIT=2` without a request for more threads.
* The same container with clang and the GNU C++ library, and with the sequential build without OpenMP:
  the testthat suite and the examples pass.
* Ubuntu 24.04 (arm64), R 4.3.3, GCC 13.3: install, the testthat suite and `R CMD check`.
* clang 14 with libc++ 14 (Ubuntu 24.04 container), the closest available match to CRAN's macOS
  builders for R-release on x86_64 and for R-oldrel: the 33 compilation units of the package compile
  without a warning.
* The MinGW-w64 cross compiler (GCC 13, x86_64) with the flags of R on Windows: the 33 compilation units
  compile without a warning from the package's own sources.
* win-builder, R-release (R 4.6.2) and R-devel (2026-12-18 r91115), both with GCC 14.3 on Windows Server
  2022: `R CMD check --as-cran`, the vignettes built there as well.
* The 20 containers that the R-hub project provides for CRAN's Linux flavors and additional checks
  (x86_64, R-devel 2026-11-18 r90935, R 4.6.2 Patched in `ubuntu-next`, R 4.6.2 in `ubuntu-release` and
  `lto`), each with the check settings of its image and `OMP_THREAD_LIMIT=2`:
  * `ubuntu-clang`, `ubuntu-gcc16`, `ubuntu-next` and `ubuntu-release` (the counterparts of debian-clang,
    debian-gcc, r-patched-linux and r-release-linux), `clang23` (clang 23 with libc++ and the flags of
    the fedora-clang flavor), `debian-clang`, `gcc16`, `atlas`, `blis`, `mkl`, `nold`, `lto`, `donttest`
    and `nosuggests`: no ERROR and no WARNING, and the testthat suite passes.
  * `clang-asan`, `clang-ubsan` and `gcc-asan`: Status OK, and no sanitizer report in any output.
  * `valgrind`: Status OK. The examples run without a record, and the tests without an invalid access,
    a use of an uninitialised value or a definite leak. The one record, 384 bytes "possibly lost" below
    `pthread_create` in libgomp, is the thread-local storage of the OpenMP worker thread. A ten-line
    OpenMP program without code of the package shows it in this image as well.
  * `rchk`: no report for a source file of the package. The reported lines are in Rcpp's headers.
  * `vnu`: the HTML of the help pages validates (errors 0, warnings 0).
* The package's GitHub Actions jobs: install, the testthat suite and `R CMD check` with the vignettes
  built and re-built on Ubuntu, macOS and Windows (R release), the sequential build without OpenMP on
  Ubuntu, and Windows with the daily R-devel snapshot.

## R CMD check results

0 errors | 0 warnings | 0 notes on macOS. win-builder reports the incoming-feasibility NOTE alone on
R-release and on R-devel. Its URL check got a 404 for MIGRATION.md on the main branch of the GitHub
repository, because the file is new in this release and the branch receives it before the submission. On
R-release `www.gnu.org` did not answer in time, and the check on R-devel reached it. In a separate test the
server refused new connections from one address for several minutes after a few quick ones, and the link
itself is valid.

Two NOTEs in the R-devel container, both from the container itself:

* checking compilation flags used ... NOTE: non-portable flags `-Wdate-time`,
  `-Werror=format-security` and `-Wformat`. They come from the Makeconf of Debian's R-devel build,
  not from the package's configure or Makevars.
* checking HTML version of manual ... NOTE: math rendering skipped, as V8 is unavailable there.

The R-hub containers report one NOTE at most, from the container itself: the math rendering NOTE above
in `ubuntu-clang`, `ubuntu-gcc16`, `ubuntu-next`, `ubuntu-release` and `lto`, and in `debian-clang` the
non-portable flag `-Wp,-D_FORTIFY_SOURCE=3` that the image sets and the package does not.

Two NOTEs on Ubuntu:

* checking installed package size ... NOTE: installed size is 194.7 MB, sub-directories of 1 MB or more:
  libs 191.6 MB, R 2.1 MB. The shared object keeps its debug symbols now, as the CRAN policy asks, and R
  compiles with `-g`. The debug information of the Eigen template instantiations of the solvers accounts
  for the size, and the stripped shared object of 2.0.3 had 5.6 MB. R-devel reports the size as INFO,
  209.0 MB with the vignettes in the R-devel container, of which libs holds 203.0 MB.
* checking DESCRIPTION meta-information ... NOTE: 'LinkingTo' for 'BH' is unused as it has no
  'include' directory. An artifact of Ubuntu's r-cran-bh binary, which ships no headers. The CRAN BH
  package has them, and the sources include the Boost headers through it.

Compilation emits warnings from RcppEigen's Eigen headers and from the Boost headers of BH, and none
from the package's own sources, also under `-Wall -pedantic` with clang 18: `-Wunused-but-set-variable`
under clang (SparseLU, "variable 'count' set but not used" and similar) and `-Wignored-attributes`
under GCC ("ignoring attributes on template argument"). They originate in the upstream headers.

## System requirements and OpenMP

A C++20 compiler (GCC 10, Clang 12, Apple Clang 14 or newer, Rtools on Windows) and R 4.3 or newer.
OpenMP is optional: `configure` uses R's `SHLIB_OPENMP_CXXFLAGS` where R provides them (Linux,
Windows). On macOS without them it looks for an `omp.h` (Homebrew libomp or the mac.r-project.org
OpenMP package) and links R's bundled libomp, and without one it compiles sequentially. Under R-devel
every compile line of the install log carries `-fopenmp`. The tests, the examples and the vignettes ask
for two threads at most.

## Downstream dependencies

There are no reverse dependencies on CRAN.
