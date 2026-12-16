# The trexselector Python package

<span class="trex-subtitle">Fast variable selection in high-dimensional settings, aiming to control the
false discovery rate (FDR).</span>

This guide introduces the Python package of the Terminating-Random Experiments (T-Rex) selector and
its extensions, a family of algorithms that aim to select as many variables as possible while keeping
the FDR below a target that you set. The Python package and its twin, the
[R package](https://CRAN.R-project.org/package=TRexSelector), are both built on the
[TRexSelector C++ library](https://github.com/trexselector/TRexSelector). The pages walk you through
the package with code examples and explanations of the underlying algorithms. The
[API reference](api/index.md) covers all details. The
[vignettes](https://CRAN.R-project.org/package=TRexSelector/vignettes/TRexSelector.html) of the
R package and the user guide for C++ present the same content.

The method family grows within a series of papers, of which the following three form the theoretical core
so far:

> J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast high-dimensional
> variable selection with false discovery rate control," Signal Process., vol. 231, Art. no. 109894, 2025,
> [doi: 10.1016/j.sigpro.2025.109894](https://doi.org/10.1016/j.sigpro.2025.109894).
>
> J. Machkour, M. Muma, and D. P. Palomar, "High-dimensional false discovery rate control for dependent
> variables," Signal Process., vol. 234, Art. no. 109990, 2025,
> [doi: 10.1016/j.sigpro.2025.109990](https://doi.org/10.1016/j.sigpro.2025.109990).
>
> T. Koka, J. Machkour, D. P. Palomar, and M. Muma, "Virtual dummies: Enabling scalable FDR-controlled variable
> selection via sequential sampling of null features," [arXiv:2604.07464](https://arxiv.org/abs/2604.07464),
> 2026 (Submitted to J. Mach. Learn. Res.).

## User guide

```{toctree}
:maxdepth: 1
:numbered: 1
:caption: User guide

Getting started <guide/01-getting-started>
Dimensionality and FDR <guide/02-dimensionality>
The T-Rex selector <guide/03-trex-selector>
T-Rex+DA <guide/04-trex-da>
T-Rex+GVS <guide/05-trex-gvs>
T-Rex+Screening <guide/06-screening>
T-Rex+SPCA <guide/07-trex-spca>
T-Rex+Tikhonov <guide/08-trex-tikhonov>
The T-solvers <guide/09-tsolvers>
The ML methods <guide/10-ml-methods>
Memory mapping <guide/11-memory-mapping>
Without data copies <guide/12-no-copies>
Parallelism <guide/13-parallelism>
```

## Reference

```{toctree}
:hidden:
:caption: Reference

api/index
references
T-Rex publications <https://github.com/trexselector/TRexSelector/blob/main/PUBLICATIONS.md>
```

- The [API reference](api/index.md), every class and function of the package with its docstring.
- The [bibliography](references.md), the literature that the pages cite.
- [OpenMP on your platform](https://github.com/trexselector/TRexSelector/blob/main/OPENMP.md), how each package
  gets its threads on Windows, Linux and macOS.
- [T-Rex publications](https://github.com/trexselector/TRexSelector/blob/main/PUBLICATIONS.md), every paper of
  the method family.
- The [CITATION.cff](https://github.com/trexselector/TRexSelector/blob/main/CITATION.cff) of the repository gives
  the package entry and the method papers.
- The guide is built with Sphinx {cite}`brandl2026sphinx` and MyST-NB {cite}`executablebooks2026mystnb`, and its
  figures are drawn with matplotlib {cite}`hunter2007matplotlib`.

## Links

- Project website: <https://trexselector.com>
- Repository of the C++ core and the R and Python packages: <https://github.com/trexselector/TRexSelector>
- Examples in R, Python and C++: <https://github.com/trexselector/TRexSelector_Examples>
- Bug reports: <https://github.com/trexselector/TRexSelector/issues>
- Team T-Rex, the authors and their contact: <https://github.com/trexselector/TRexSelector/blob/main/AUTHORS.md>
