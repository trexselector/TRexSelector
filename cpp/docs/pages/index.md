# The TRexSelector C++ library

<span class="trex-subtitle">Fast variable selection in high-dimensional settings, aiming to control the
false discovery rate (FDR).</span>

This guide introduces the C++ library of the Terminating-Random Experiments (T-Rex) selector and its
extensions, a family of algorithms that aim to select as many variables as possible while keeping the
FDR below a target that you set. The library is the core that the
[R package](https://CRAN.R-project.org/package=TRexSelector) and its twin, the
[Python package](https://pypi.org/project/trexselector/), are both built on. The pages walk you
through the library with example programs and explanations of the underlying algorithms. The
<a href="annotated.html">API reference</a> covers all details. The
[vignettes](https://CRAN.R-project.org/package=TRexSelector/vignettes/TRexSelector.html) of the
R package and the user guide for Python present the same content.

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

<!-- HTML headings: Markdown headings would become sections and show up in the navigation tree
     as if they were pages. -->
<h2>User guide</h2>

1. \subpage getting_started "Getting started"
2. \subpage dimensionality "Dimensionality and FDR"
3. \subpage trex_selector "The T-Rex selector"
4. \subpage trex_da "T-Rex+DA"
5. \subpage trex_gvs "T-Rex+GVS"
6. \subpage screening "T-Rex+Screening"
7. \subpage trex_spca "T-Rex+SPCA"
8. \subpage trex_tikhonov "T-Rex+Tikhonov"
9. \subpage tsolvers "The T-solvers"
10. \subpage ml_methods "The ML methods"
11. \subpage memory_mapping "Memory mapping"
12. \subpage no_copies "Without data copies"
13. \subpage parallelism "Parallelism"

<h2>Reference</h2>

- <a href="annotated.html">Classes</a>, the selectors, solvers, ML methods and utilities with their members.
- <a href="namespaces.html">Namespaces</a>, the library's namespace tree.
- <a href="files.html">Files</a>, the headers by directory.
- <a href="https://github.com/trexselector/TRexSelector/blob/main/OPENMP.md">OpenMP on your platform</a>, how each
  package gets its threads on Windows, Linux and macOS.
- <a href="https://github.com/trexselector/TRexSelector/blob/main/PUBLICATIONS.md">T-Rex publications</a>,
  every paper of the method family.
- The <a href="https://github.com/trexselector/TRexSelector/blob/main/CITATION.cff">CITATION.cff</a> of the
  repository gives the library entry and the method papers.
- The guide is built with Doxygen \cite vanheesch2026doxygen, and its figures are drawn with matplotlib
  \cite hunter2007matplotlib.

<h2>Links</h2>

- Project website: <https://trexselector.com>
- Repository of the C++ core and the R and Python packages: <https://github.com/trexselector/TRexSelector>
- Examples in R, Python and C++: <https://github.com/trexselector/TRexSelector_Examples>
- Bug reports: <https://github.com/trexselector/TRexSelector/issues>
- Team T-Rex, the authors and their contact: <https://github.com/trexselector/TRexSelector/blob/main/AUTHORS.md>
