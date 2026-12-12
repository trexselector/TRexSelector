# OpenMP on your platform

The TRexSelector library and its R and Python packages support native parallel processing with
 OpenMP (Open Multi-Processing) for:
 the random experiments of a selector, the passes of the T-solvers over the design, and
 the scalers, the clustering and the machine learning (ML) methods.
A build without OpenMP runs the same work sequentially and selects the same variables.
This page gives an overview of how each package gets OpenMP on each platform and how to check it.

## The check

| Package | Call                                                         | Without OpenMP |
| ------- | ------------------------------------------------------------ | -------------- |
| R       | `trex_get_max_threads()`                                     | returns 1      |
| Python  | `trexselector.utils.get_max_threads()`                       | returns 1      |
| C++     | `find_package(TRexSelector)` sets `TRexSelector_WITH_OPENMP` | OFF            |

## R

- **Windows.** The binary on the Comprehensive R Archive Network (CRAN) is built with Rtools and
   carries OpenMP.
- **Linux.** A source install compiles with the OpenMP flags of R. The configure script of the
   package reads them from R's Makeconf, since R 4.6 no longer serves `SHLIB_OPENMP_CXXFLAGS`
   through `R CMD config`.
- **macOS.** CRAN builds R for macOS without OpenMP flags, so the CRAN binary of the package runs on
  one thread. A build from source uses an `omp.h` header, from Homebrew's libomp or from the OpenMP
  package of mac.r-project.org (installed under `/usr/local/include`), together with the OpenMP runtime
  that R itself ships in `$R_HOME/lib`.

  ```sh
  brew install libomp
  ```

  ```r
  install.packages("TRexSelector", type = "source")
  trex_get_max_threads()
  ```

  Without the header the package compiles single-threaded and `trex_get_max_threads()` returns 1.

  An R that was itself built with OpenMP flags, for example from source with a compiler that supports
  OpenMP, writes them into its Makeconf. The configure script of the package reads them there first,
  so the package uses them on macOS as well. An R built with Apple clang leaves the flags empty, as
  CRAN's R does.

  CRAN's page on OpenMP for R on macOS describes a further route. It switches OpenMP on for every
  source build of a CRAN R through `~/.R/Makevars` (`CPPFLAGS += -Xclang -fopenmp` and
  `LDFLAGS += -lomp`), with a libomp runtime that matches the Xcode version, and calls it experimental.
  TRexSelector does not need it, because its configure script finds the header and the runtime of R
  without these lines. The combination of both is untested.
- `TREX_OPENMP=no` in the environment of the installation forces the single-threaded build on every
  platform.

The sources behind these rules are the OpenMP sections of
[R Installation and Administration](https://cran.r-project.org/doc/manuals/r-release/R-admin.html)
 and [Writing R Extensions](https://cran.r-project.org/doc/manuals/r-release/R-exts.html), and
  CRAN's page on [OpenMP for R on macOS](https://mac.r-project.org/openmp/).

### The CRAN rule

CRAN checks packages on at most two cores. The tests and the vignettes of the R package cap the
 thread count with `trex_set_num_threads(min(2L, trex_get_max_threads()))` for their duration and
 restore it at the end, the idiom for any package that calls TRexSelector from its own tests.

## Python

Every wheel on the Python Package Index (PyPI) bundles the OpenMP runtime of its platform, so the
 package can run on several threads with no further install. By default it runs on one thread, and
 the parallelism page of the user guide shows how to set more. A build from source takes OpenMP from
 the toolchain.
On macOS install Homebrew's LLVM and libomp (`brew install llvm libomp`), which the build picks up,
 because Apple clang has no OpenMP.
The switch below forces the single-threaded build.

```sh
pip install -C cmake.define.TREX_WITH_OPENMP=OFF Python/trexselector
```

The import of `trexselector` sets the environment variable `KMP_DUPLICATE_LIB_OK` to `TRUE` when it
 is unset, with `os.environ.setdefault()` in `trexselector/__init__.py`. The wheel bundles an OpenMP
 runtime, and NumPy, SciPy or PyTorch can bring a second one into the process. The LLVM runtime stops
 a process that holds two copies unless this variable allows them. A value that is set before the
 import stays as it is, so `KMP_DUPLICATE_LIB_OK=FALSE` keeps the check of the runtime.

## C++

CMake finds OpenMP through its FindOpenMP module and reports "OpenMP not found: building
single-threaded" otherwise. On macOS `brew install llvm libomp` provides both, and the build prefers
Homebrew's LLVM. `-DTREX_WITH_OPENMP=OFF` forces the single-threaded build. The
[C++ README](cpp/README.md) lists the dependencies per platform and describes the thread budgets.
