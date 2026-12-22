# TRexSelector changelog

## TRexSelector C++ 1.1.0 / R 2.1.0 / Python 1.1.0

The feature release after C++ 1.0.3, R 2.0.3 and Python 1.0.3. The coordinate-descent
solver family is excluded from the three packages, as their deprecation texts announced. A naming pass
gives the three packages one set of names, C++ first. C++ users have to rename, and MIGRATION.md lists
every name that changed, with a script that rewrites the old names in user code. Some results change as well,
and the block below lists what changes for code of the earlier versions. The version files name C++ 1.1.0, R
2.1.0 and Python 1.1.0 since 2026-12-15.

### Breaking changes since C++ 1.0.3 / R 2.0.3 / Python 1.0.3

- The coordinate-descent solver family is gone from the three packages: `TCDLASSO`, `TCDENET`, `TCDIENET` and
  `TCDTIKNET` with their base class and their solver names, and the options that only the family read, such as
  the `cd_` options, `kappa_dummy`, `fold_dummies`, `group_penalty` and `fold_dummy_coupling`. A call that names
  one of them is an error. `TLASSO`, `TENET`, `TIENET` and `TIKNET` solve the same problems, and the selections
  of the other solvers do not change.
- Names. The three packages share one set of names, C++ first, and MIGRATION.md lists every old and new name.
  In C++ the types, the enumeration types and the enumerators keep their old names for one release with a
  deprecation warning, and so do the old include paths, while functions and struct fields change at once.
  `tools/migration/migrate_cpp_names.py` rewrites the old names in user code. In R and Python every old name
  stays for one release and warns, with a `deprecatedWarning` in R and a `FutureWarning` in Python.
- One control per selector. A selector takes its data and one control, which derives from the base control and
  holds every setting on one level, the target `tFDR`, the `seed` and `verbose` included. The constructors and
  power rules of C++ 1.0.3 and the calls of R 2.0.3 and Python 1.0.3 with these settings as arguments run for
  one release with a deprecation warning. A base control beside the derived one is an error that names the new
  way: `control` of the derived R classes, `screen_control` of the biobank selector and the nested controls of
  Python.
- The voting grid ends at `1 - 1/K` for an even `K`, as in the T-Rex paper, and no longer at `1 - eps`. So
  `voting_grid`, `FDP_hat_mat` and `R_mat` have one column less, and a selection of the variables that all `K`
  random experiments include reports `v_thresh = 0.95` for `K = 20`. The selections of T-Rex do not change,
  while the T-loop of T-Rex+DA can stop earlier.
- Defaults that change results. `cv_n_lambda` of T-Rex+GVS is 100 instead of 1,000, so the default rule of
  lambda2 chooses on a coarser grid. T-Rex+SPCA runs component m with the seed plus m, counted from 0, where
  1.0.3 and 2.0.3 derived a hash of the seed, so a seeded run draws other dummies. `eps` of the dense metrics
  of R and Python is machine epsilon, as in C++, instead of 1e-15.
- The elastic-net quartet gives the results of its twins. T-ENET-Aug honors `normalize` and `intercept` at every
  lambda2, T-IENET-Aug returns its coefficients on the original scale with the intercept and bounds its active
  set by n - 1 + M, and RSS, R-squared, Cp and the residuals count the n data rows. `get_lambda()` of T-ENET
  gives one value per step, and its current lambda1 is `get_alpha()`.
- Files. A T-solver file of this release names the class of its solver, and a load of a file of another class
  stops. C++ 1.0.3, R 2.0.3 and Python 1.0.3 cannot read such a file, while their own files load in this
  release.
- Checks. `tol` must be positive and finite in the three packages, where a selector of 1.0.3 and 2.0.3 replaced
  `tol <= 0` and NaN by machine epsilon. R refuses an abbreviated option string, a control list with a field it
  does not know and a count with a fraction.
- R follows C++ and Python in its counts and records. `$get_beta()` of a T-solver returns the p + L
  coefficients, `$get_rss()`, `$get_r2()`, `$get_cp()` and `$get_dof()` start with the all-zero start,
  `$get_actives()`, `$get_inactives()` and `$get_active_dummy_indices()` count in the merged index space, and
  `grid_index` of `lambda2_cv_diagnostics` counts from 1. The records of the lambda2 rules and of the biobank
  screening carry the names of C++ and Python, and an old element name warns for one release. The warnings of
  the library are R warnings, so `options(warn = 2)` turns them into errors.

### 2026-12-22

#### The citation file names the release day of C++ 1.1.0 and Python 1.1.0

- `date-released` of CITATION.cff names 2026-12-22, the day of the GitHub release `v1.1.0`. It named
  2026-11-22, the release day of 1.0.3. The header of this section loses "(in preparation)" and "not
  published yet", because TRexSelector 2.1.0 is on CRAN since 2026-12-21.
- The dry run went through before it. The workflow Python Wheels ran on main (25aca198) with the target
  `testpypi` and uploaded the 18 wheels and the source archive of trexselector 1.1.0 to TestPyPI. In the first
  run the Windows job stopped after 1 h 24 min with "The hosted runner lost communication with the server",
  after three wheels had passed, and the re-run of the job went green.
- The source archive on TestPyPI is the file that the local check of 2026-12-21 built and checked, with 1,433,946
  bytes and the same sha256. The wheel for CPython 3.12 on macOS arm64 was fetched from TestPyPI into a fresh
  environment on a machine outside the runner, with the sha256 that TestPyPI lists, and the 1,466 Python tests
  passed against it.
- The release dates in the header of this section follow at the close, as for 1.0.3.

### 2026-12-21

#### Fix: The R package no longer strips the debug symbols of its shared object on Linux

- A mail of the CRAN Team of 2026-12-21 named the call of `strip --strip-debug` as a violation of the CRAN
  policy, which says "Packages should not attempt to disable compiler diagnostics, nor to remove other
  diagnostic information such as symbols in shared objects.", and asked for a correction.
- The rule `strippedLib` of `src/Makevars.in` stood in every version since 2.0.0. It ran
  `/usr/bin/strip --strip-debug` on the shared object after linking on Linux and did nothing elsewhere.
  `tools/bundle_for_cran.sh` writes that file and no longer writes the rule, so `Makevars.in` ends with its
  `OBJECTS` list, as `Makevars.win` does.
- The rule was there for the installed size. R compiles with `-g`, and on Linux the debug information of the
  Eigen template instantiations is linked into the shared object. At 2.0.0 the package took 292 MB on Ubuntu
  without the rule, against 5.6 MB for the stripped shared object. Without the rule the package now takes
  194.7 MB on Ubuntu 24.04 (arm64, R 4.3.3, `libs` 191.6 MB) and 209.0 MB under R-devel (x86_64, with the
  vignettes, `libs` 203.0 MB). R 4.3.3 reports the size as a NOTE and R-devel as INFO.
- `configure.ac` loses the variable `OPENMP_NOPRAGMA_FLAGS`, which held `-Wno-unknown-pragmas` under
  `TREX_OPENMP=no`. No template read the variable, so no build ever got the flag, and `configure` is
  regenerated without it. The package names no flag that silences a compiler diagnostic.
- No source file, no result and no test changes. NEWS.md lists the correction under "Fixed", and
  cran-comments.md names it in its summary.

### 2026-12-18

#### New feature: The selectors report a mean and a standard error of the FDP estimate over the K random experiments

- Fabian asked for a mean and a spread of the internal FDP estimate from the outcomes of the K random
  experiments, as part of the algorithm and without a change of the estimator. A T-Rex selector forms its
  estimate once, from the votes of all K experiments, and holds no estimate per experiment. `select()` now
  ends with a jackknife: every experiment is left out once, the estimate of the selected cell (`v_thresh`,
  `T_star`) is formed again from the others with the selection of the run held, and the K results give
  pseudo-values. `mean_FDP_hat` is their mean, cut to [0, 1], and `sd_FDP_hat` is their standard deviation
  over the square root of K, the standard error of the estimate with respect to the experiments. The two
  numbers are fields of the result and of the selector on the three surfaces, with `get_mean_FDP_hat()` and
  `get_sd_FDP_hat()` in C++.
- Decided by Fabian: the step runs in every `select()` and has no option, `sd_FDP_hat` is the standard error
  of the estimate, and "not computed" is NaN, before `select()` and where no jackknife applies. These are the
  first NaN among the result numbers. An empty selection reports 0 for both. The mean is no part of the
  selection rule and can lie above the target.
- The selectors. T-Rex and T-Rex+Tikhonov compute the numbers in the base class, and T-Rex+GVS hands over the
  outcomes of its own K-loop. T-Rex+DA computes them at its selected cell for every method (AR1, EQUI, BT, NN
  and the prior groups, with `rho_thresh` for the last three) and forms its deflation factors again in every
  leave-one-out step with `da_correct()`, while the deflated occurrences of the full run hold the selection.
  T-Rex+SPCA reports one pair per component, in two vectors of length M beside `active_sets`, from the
  T-Rex+GVS run of each component. T-Rex+Screening reports NaN, because its estimate, one over the number of
  selected variables, cannot move once the selection is held, and the result of the biobank screening holds
  no such field.
- VD and SD (C++ alone, not bound). `TRexVD` and `TRexSD` end every run with the same step on their own
  estimator functions, in each execution path (fixed T, post hoc, early stop). Their results gain `T_star`,
  the stopping time of the selected cell, which they did not store, and `mean_FDP_hat` and `sd_FDP_hat`. Both
  classes got a virtual destructor and a protected virtual step for the tests.
- The code. The new header `trex_fdp_jackknife.hpp` holds the jackknife over the experiments for an estimate
  that is passed as a callable. The estimator functions use the vote vector only to form the set above 0.5
  and the selection, so the callable calls them with the votes of the full run and the history without one
  experiment, and no formula is repeated. The three selector families use the header, so it lies in the new
  shared folder `trex_selector_methods/trex_utils/` beside `ad/`, `vd/` and `sd/`, as the placement rule of
  the library asks, with the namespace `trex::trex_selector_methods::utils::fdp_jackknife`. The experiment
  runner had the outcomes of the experiments, `ExperimentSummary::selected`, and dropped them after the sum.
  It now keeps those of its last call until the selector takes them. Two hooks of the selector,
  `take_experiment_records()` and `run_FDP_hat_jackknife()`, carry the step. `da_correct()` takes an optional
  rho level, so the step deflates the level of the selection alone.
- The existing results stay bit for bit. Two comparison tools (notes/research/fdp_hat_jackknife/ab) write
  every result, the getters and the fields of the derived results as hexadecimal floats. The first runs 349
  selections of the seven selectors of the main family, with their solvers, the six L-loop strategies, one to
  four threads and memory-mapped dummies. The second runs 2,190 selections of `TRexVD` and `TRexSD` in every
  calibration mode. The library of a4c623c8 and the changed library give the same 9,035,774 and 11,672,386
  bytes.
- The trial before the code (notes/research/fdp_hat_jackknife/ANALYSIS.md, the experiments run outside the
  library with the bound T-LARS solver, 115 datasets, 200 batches of 20 experiments each). The jackknife
  standard error is 0.97 to 0.98 of the real spread of the estimate over the dummies. A nominal 95 % band
  covers 84 % to 92 % for a selection held in advance and less for the selection of the run, so the texts
  claim no confidence level. Values written down per experiment without the leave-one-out step have the mean
  FDP_hat and a spread three to eight times too small, because the estimate holds a ratio of two means.
- The trial for T-Rex+DA (da_modes.md there), with the comparison sets of the five methods rebuilt and
  confirmed against the library bit for bit. With the deflation factors formed again the standard error is
  0.92 to 0.94 of the real spread at SNR 2 and 0.79 to 0.88 at SNR 0.5 for AR1, NN, BT and the prior groups.
  With the factors held it is 0.49 to 0.73. EQUI selects nothing on an equicorrelated design, and on a
  design built to give cells it selects one variable with a standard error of 0 in most runs.
- One agent check of the change, in two passes, found no wrong result, crash or data race. Its findings are
  cured here. The step of T-Rex+DA deflated all rho levels in every leave-one-out run and took 29 % to 37 %
  of a selection with BT, and it now deflates the selected level alone. An empty selection skips the step
  in the three families. The outcomes of an earlier call are released before the next one runs. Tests that
  rested on one dummy draw were rewritten. The NaN of the two numbers comes from
  `fp_classify::quiet_nan()`, which keeps its bits in a unit that a consumer compiles with fast-math, where
  a NaN literal in a header arrived as 0.
- Tests. C++: the helper on hand-computed examples, and for every stopping time, voting level and rho level
  of a run the estimator on the kept outcomes equal to the stored estimate bit for bit (two solvers on the six
  L-loop strategies, and the five methods of T-Rex+DA). The two numbers are compared with a recomputation
  from scratch, and further tests cover a run without a cell, NaN before `select()` in every selector, the
  thread counts, T-Rex+SPCA and the execution paths of VD and SD. No assertion rests on one draw, since the
  data and the dummies differ between the standard libraries: a run that can go either way is checked in
  both branches, and the one demand that needs a draw (a positive estimate under EQUI) sums over ten
  designs. The changed test programs pass in the Ubuntu container as on macOS. R and Python carry the same
  checks through their fields, the pickle of Python included. The suites on macOS: C++ 954 tests, R 5,626
  expectations, Python 1,466 tests.
- Measured share of the step in the time of `select()`: 0.07 % to 0.23 % for the plain selector on four sizes
  up to p = 20,000 and K = 100, and 0.04 % to 0.21 % for T-Rex+DA with AR1, BT and NN at p = 2,000 and 6,000.
  EQUI compares every variable with all others, and the 21 evaluations of its step took 3 % to 7 % of a
  selection at these sizes.
- Texts: the headers, the R help and the Python docstrings, guide pages 3, 4 and 7 on the three surfaces,
  NEWS and the release text. The stubs, the Rd pages, RcppExports and the vendored copy are regenerated.
- Round bi on the working tree of the commit (2026-12-18, 18:14 to 19:11, build_2026-12-18bi, logs in
  notes/tools/platform/logs_round_bi_worktree_9d541eb0_2026-12-18), green on all eight steps: C++ 954 of 954 on
  macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,626 on macOS and 5,609
  on Ubuntu without a failure or a warning, pytest 1,466 on macOS, Ubuntu and the five manylinux wheels of
  trexselector 1.1.0, R CMD check Status OK on macOS for TRexSelector_2.1.0.tar.gz, R-devel --as-cran with its
  two NOTEs of the container, Doxygen and Sphinx without a warning, the objects of the R package under clang 14
  with libc++ and under MinGW-w64, and the stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three
  builds. The 364 files of the tarball that git knows agree with the working tree, apart from DESCRIPTION.

#### The root README points to the migration guide

- Fabian chose the wording. The section "Repository Layout" of README.md lists MIGRATION.md after the three
  components and says what it holds: every name that changed in C++ 1.1.0, R 2.1.0 and Python 1.1.0, and what
  stays for one release.
- The READMEs of the C++ library, of the Python package and of the R package pointed to MIGRATION.md already.
  A reader who starts at the repository page now finds it there as well. Text only.

#### Investigation: R selects as C++ and Python do near the null, and the gaps came from the fixed datasets

- The reduced reruns of the Examples (25 trials per cell, on a4c623c8) showed R selecting more often than C++
  and Python: T-Rex under the global null (a selection in 27 of 33 cells against 4 and 0), T-Rex+Screening at
  SNR 0.01 and 0.1 (an FDR 0.10 to 0.13 higher) and T-LARS at SNR 5 (an FDR of 0.038 to 0.065 against 0.014 to
  0.028). Fabian: "As long as we keep the threshold I am happy, but yes, we should investigate it." Nothing in
  the library changes. The record is notes/research/r_near_null/ANALYSIS.md.
- The same data and the same seed give the same result on the three surfaces. R wrote its datasets to files,
  and R, Python and C++ read them. The result files are byte-identical: 100 of 100 runs of T-Rex under the null
  (L, `T_stop`, `T_star`, `v_thresh` and the selected indices), 100 of 100 runs of T-Rex+Screening with the
  ordinary and the bootstrap rule (the selected indices and `estimated_FDR` in 17 digits) and 25 of 25 runs of
  the T-LARS cell at SNR 5.
- The gaps came from the datasets. Each language draws its data with its own generator, and the demos of a
  language share their 25 datasets, so the cells that agreed were one observation. The R dataset of seed 25
  holds two null columns with correlations of 0.283 and 0.269 to the response, the most extreme of 2,000 R
  datasets, and the R seeds 6024 to 6048 of the SNR 5 cell give a mean FDP of 0.057 on every surface.
- On fresh seeds the languages agree. T-Rex+Screening on 3,000 datasets per cell and language shows R nowhere
  above C++ and Python. T-LARS at SNR 5 on 600 datasets per language gives a mean FDP of 0.024 (R), 0.027
  (Python) and 0.025 (C++). Over 2,000 seeds each, the best null correlation of the R and of the NumPy
  generator follows its null distribution.
- The L-loop adds dummies while the FDP estimate at T = 1 exceeds the target, so the calibrated L follows the
  target on every surface. It showed in R alone because only the R datasets held null columns that stayed
  ahead of the dummies.
- The controls that reach the core are the same on the three surfaces for these calls, by a run-time dump of 19
  configurations. One field differs, `lambda2` of two C++ demos, and their solvers do not read it.
- A note for later comparisons of the surfaces. The solver coefficients of the R package differ from those of
  C++ and Python in the last digits, by at most 5.4e-13 relative in three probed runs, while C++ and Python
  agree in every printed digit. The standardization and Phi' are bit-identical, the difference starts in the
  T-LARS coefficients, and none of the 200 compared selections changes. The different Eigen versions may cause
  it. The R package compiles against Eigen 3.4.0 of RcppEigen 0.3.4.0.2, and the local builds of the C++
  library and of the Python package against Eigen 5.0.1. The dot products of the two versions differ by one to
  two units in the last place in 816 of 1,000 columns of one dataset, while the optimization level and the BLAS
  change nothing. That the Eigen version is the whole cause is not proven. An R build against Eigen 5.0.1
  would show it.

### 2026-12-17

#### Fix: An empty screening selection reports the estimate 0, and the biobank screening never accepts it

- The estimated FDR of T-Rex+Screening is `min(1, R) / max(1, R)` with R selected variables: one over their
  number, and 0 for an empty selection, which makes no false discovery. 416cf1c9 (2026-11-12, released with R
  2.0.2 and C++/Python 1.0.x) had set it to 1, after the estimator `1/(R ∨ 1)` of the screening paper (SSP
  2023), so an empty selection, whose FDP is 0 for certain, reported the largest possible estimate (Fabian's
  word, 2026-12-17: not acceptable, the fix comes before the uploads). Theorem 1 of the paper still holds,
  because at R = 0 both sides are 0. The bootstrap estimate follows the same form on its own selection.
- The biobank screening implements step 2.3 of Algorithm 1 of the paper: when the screening variant that the
  decision takes selected nothing, the T-Rex selector runs. The code had no step 2.3, and the estimate 1 of
  416cf1c9 stood in for it below an upper bound of 1. A probe with a response orthogonal to the design
  (notes/research/screen_empty_estimate/) showed the gap: with the window 0 to 1 the selector accepted the empty
  screening set as "Screen-TRex (bootstrap-CI)" and returned it without the fallback. With the default window of
  0.05 to 0.15 the decisions are the same as before, and the two screening estimates of an empty selection move
  from 1 to 0. An empty variant never wins over an accepted non-empty one, because its 0 drops out of the
  comparison of the two estimates, as the 1 did.
- The C++ header, the R help, the Python docstrings and stubs, page 6 of the guides on the three surfaces and
  NEWS.md (under "Fixed") say so. Tests on the three surfaces: an empty selection reports 0, and the biobank
  screening falls back on an empty result in the windows 0 to 0.15, 0 to 1 and 0.05 to 0.15. The C++ test of
  the getters relied on the estimate 1 for its data without signal and checks the formula now.
- Round bh on the working tree of the commit (2026-12-17, 17:15 to 18:29, build_2026-12-17c, logs in
  notes/tools/platform/logs_round_bh_worktree_887b323e_2026-12-17), green on all eight steps: C++ 921 of 921 on
  macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,075 on macOS and 5,060
  on Ubuntu without a failure or a warning, pytest 1,446 on macOS, Ubuntu and the five manylinux wheels of
  trexselector 1.1.0, R CMD check Status OK on macOS for TRexSelector_2.1.0.tar.gz, R-devel --as-cran with its
  two NOTEs of the container, Doxygen and Sphinx without a warning, the objects of the R package under clang 14
  with libc++ and under MinGW-w64, and the stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three
  builds. After the round, one sentence of page 6 took the wording of Fabian (2026-12-17), and by his word a
  targeted check of what reads that page replaced a second round: R CMD check --as-cran with the vignettes
  rebuilt (Status OK, build_2026-12-17e, the tarball for R-hub, win-builder and CRAN), the Sphinx build and the
  Doxygen build, both without a warning.

#### Fix: The tests of a replaced memory-mapped file pass on the Windows of CRAN

- The test of `mem_create()` with `overwrite = TRUE` read the file through a read-only `mem_matrix()` that it
  left to the garbage collector, so on Windows Server 2022 the mapping still held the file when `overwrite`
  removed it. The test closes its reader now and checks the overwrite alone, on every system.
- The test of `mem_matrix_from()` on a file that an open mapping holds expected the replacement on every
  system. It accepts a refusal on Windows alone now. The file then keeps its bytes, and the error names the
  cause. On macOS and Linux a refusal fails the test, and its text shows the cause. The Python test of
  `from_array()` does the same, and the C++ case, which ran only outside Windows (`#ifndef _WIN32`), checks both
  outcomes as well, so no system skips it (Fabian's word, 2026-12-17: no problem is left unresolved).
- On Windows the error of `create()`, `from_matrix()` and `unlink()` adds the likely cause: "Windows can refuse to
  replace or remove a file that an open matrix maps: close that matrix first (mem_close() in R,
  MemoryMappedMatrix.close() in Python)." `unlink()` gave the bare system text before, when a second matrix
  mapped its file. The C++ header, the R help of `mem_create()`, `mem_matrix_from()`, `as_mem_matrix()` and
  `mem_unlink()`, the Python docstrings of `create()`, `from_array()` and `unlink()` say the same, and page 11
  of the guides gains the sentence on the three surfaces.
- A new test on the three surfaces removes a file through `unlink()` while a second matrix maps it. The other
  matrix keeps its bytes, and only Windows may refuse, with the file kept and the cause named.
- Many R tests leave a handle open and remove its file in `on.exit(unlink(f))`. On Windows that removal fails
  without a word, and a handle has no finalizer at the end of the session, so the files stayed in the temp
  folder. A last test file (test-zz-files-left.R) releases the handles of the earlier tests by two garbage
  collections, removes the files that are left and checks that none stays.
- The three points above came from an audit of the test suites by an agent
  (notes/research/release_check/windows_audit/tests_audit.md), all three fixed by Fabian's word (2026-12-17). The
  audit found no other test that fails on Windows Server 2022.
- Round bg on the working tree of the commit (2026-12-17, 12:11 to 13:36, build_2026-12-17b, logs in
  notes/tools/platform/logs_round_bg_worktree_ad0efcef_2026-12-17), green on all eight steps: C++ 921 of 921 on
  macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,054 on macOS and 5,039
  on Ubuntu without a failure or a warning, pytest 1,443 on macOS, Ubuntu and the five manylinux wheels of
  trexselector 1.1.0, R CMD check Status OK on macOS for TRexSelector_2.1.0.tar.gz, R-devel --as-cran with its
  two NOTEs of the container, Doxygen and Sphinx without a warning, the objects of the R package under clang 14
  with libc++ and under MinGW-w64, and the stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three
  builds. Round bf on the tree before the three points of the audit was green as well (10:28 to 11:49).

#### Fix: The workflow steps fail when they did not do their work

- The step "Run testthat suite" of the R Package workflow passed its R code as a multi-line `Rscript -e`. On the
  Windows runners (windows-latest, its R-devel job and windows-2022) it ended after one second without a test
  and without an error. So the step showed green while the R tests ran on Windows only inside `R CMD check`,
  where the tests that need the repository skip. The step had worked so since the first commit of the
  workflow. The job windows-2022 of 2c3c90c5 showed it: the step passed in one second, and `R CMD check`
  failed the two tests that win-builder failed. The step writes its code into a file outside the package now,
  which `R CMD build` leaves out, runs it with `Rscript` and fails unless the line with the totals counts at
  least one passed test.
- An audit of the four workflows by an agent (notes/research/release_check/windows_audit/workflows_audit.md)
  found six more places where a step could pass without doing its work, all six fixed by Fabian's word
  (2026-12-17):
  - The vendor check (`bundle_for_cran.sh --check`) took a failure of `rsync` for "in sync", so a renamed source
    folder under cpp/src would pass. `rsync` runs on its own now, and a failure stops the check with exit 2.
  - The C++ jobs and the R jobs on Linux and Windows built without OpenMP, without a sign, when OpenMP was not
    found, and the thread tests skipped themselves. The C++ configure requires OpenMP now
    (`CMAKE_REQUIRE_FIND_PACKAGE_OpenMP`), and the R jobs look for `-fopenmp` in their compile lines. macOS
    stays out of the R check, because CRAN's macOS R has no OpenMP flags.
  - `ctest` passed when it found no test. It fails then now (`--no-tests=error`).
  - The check of the C++ build without OpenMP passed when its `compile_commands.json` was missing. It requires
    the file now.
  - A change of `tools/migration/` started neither the R nor the Python workflow, although both test suites
    read those files. Both path lists name the folder now.
  - The Python workflow checks that every Python version of `CIBW_BUILD` has its wheel. cibuildwheel 4.3.5
    builds them today (1.0.3 has 19 files on PyPI), and the check keeps a dropped version from going unseen.
- Local probes with the bash options of the runners (`-e -o pipefail`): the test step passed with the tests
  and failed without them, the vendor check failed with exit 2 on a missing source folder and passed on the
  tree, and the three workflows parse.
- The commit changes the workflows, the vendor script and this file alone. The vendor script is not part of the
  R tarball (`.Rbuildignore`), so no platform round precedes the commit.

#### The R workflow also runs on Windows Server 2022, the Windows of CRAN

- win-builder checked the test copy of 17ba6635 under R-devel on Windows Server 2022 (build 20348) and reports
  two failed tests of test-mem_matrix.R. Windows refused to remove a file that a memory mapping still holds,
  "could not replace ...: access denied". The same tests passed on windows-latest, which runs Windows Server
  2025, so the workflow did not see the failure.
- The R Package workflow gains a job on windows-2022, the Windows Server of the checks of CRAN and win-builder.
  Its first run, on the code of 17ba6635, is to show the two failures (Fabian's word, 2026-12-17). The next
  commit cures them.
- The commit changes the workflow and this file alone, so no platform round precedes it.

### 2026-12-16

#### Fix: Page 1 writes out the FDR again, and an R source file ends with a newline

- The first sentence of page 1 writes out "the false discovery rate (FDR)" again on the three surfaces, as it
  writes out the true positive rate (TPR), so the page reads on its own (Fabian's word, 2026-12-16). The audit
  had shortened it, because the landing pages write it out.
- R/TRexSelector/src/rcpp_trex_biobank_screening.cpp ends with a newline. `R CMD build` added it to the
  tarball, so the repository and the tarball now agree.
- Round be on the working tree of the commit (2026-12-16, 20:36 to 21:38, build_2026-12-16b, logs in
  notes/tools/platform/logs_round_be_worktree_f4424a5f_2026-12-16), green on all eight steps: C++ 920 of 920 on
  macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,048 on macOS and 5,033
  on Ubuntu without a failure or a warning, pytest 1,441 on macOS, Ubuntu and the five manylinux wheels of
  trexselector 1.1.0, R CMD check Status OK on macOS for TRexSelector_2.1.0.tar.gz, R-devel --as-cran with its
  two NOTEs of the container, Doxygen and Sphinx without a warning, the objects of the R package under clang 14
  with libc++ and under MinGW-w64, and the stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three
  builds.

#### Fix: The guides run as shown on the three surfaces, and the texts of the library follow the code

- Five agents audited the three guides for correctness, readability, functionality, parity and style, with 122
  findings, all of them fixed by Fabian's word (records in notes/research/guide_audit_2026-12-16). Every code
  block of a page is self-contained or builds on the blocks above it: the R pages load the package in a visible
  chunk, and the C++ snippets compile without the build macro of the guide, with their helpers shown.
- Fixed in the texts: the ridge formula and its citation of Python page 10, the claim of Python page 13 that a
  wheel threads out of the box, the `NULL` that R page 6 printed for two sizes, second expansions of
  abbreviations, "mapped" alone, claims the code or the data do not support, and the UK Biobank marker of
  Figure 1 of page 2, which now sits at the count of its text.
- From the walk of the day: page 13 in shorter paragraphs with the `parLapply()` and fork examples, the version
  block at the end of "Installation" on page 1, inline code, code boxes and tables that read in both themes, a
  theme button on the R and C++ guides, the C++ header with its version again (`build_docs.sh` reads
  version.hpp and empties the output folder first), and the R search index with every heading.
- The texts of the library: "Mallows' Cp" in C++, in the Python binding and its stubs, and the header of the
  elastic-net CV no longer says that glmnet does without the strong rule. A call of 2.0.3 that passes a control
  of today in the place of a value stops with the order of 2.0.3 and the function to use, with a test.
- Round bd on the working tree of the commit (2026-12-16, 12:09 to 13:06, build_2026-12-16a, logs in
  notes/tools/platform/logs_round_bd_worktree_c73da1bc_2026-12-16), green on all eight steps: C++ 920 of 920 on
  macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,048 on macOS and 5,033
  on Ubuntu without a failure or a warning, pytest 1,441 on macOS, Ubuntu and the five manylinux wheels of
  trexselector 1.1.0, R CMD check Status OK on macOS for TRexSelector_2.1.0.tar.gz, R-devel --as-cran with its
  two NOTEs of the container, Doxygen and Sphinx without a warning, the objects of the R package under clang 14
  with libc++ and under MinGW-w64, and the stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three
  builds.

### 2026-12-15

#### The release files carry R 2.1.0, C++ 1.1.0 and Python 1.1.0

- DESCRIPTION, configure.ac and the regenerated configure (autoconf 2.73) name 2.1.0, and inst/CITATION is
  regenerated. `cpp/src/utils/version.hpp` with its vendored copy, pyproject.toml and CITATION.cff name 1.1.0.
  The release date of CITATION.cff follows on the day of the GitHub release.
- The section gains the block "Breaking changes since C++ 1.0.3 / R 2.0.3 / Python 1.0.3", as section 5 of the
  release plan asks of a release that changes the interface, and its first paragraph names the new versions.
  His word of 2026-12-15: the block and cran-comments.md drafted by the session, read by him before the round.
- cran-comments.md describes 2.1.0. The lines on win-builder and R-hub follow after their runs. README.md, knit
  again from README.Rmd, is unchanged.
- The source archive of the Python package is trexselector-1.1.0.tar.gz with 337 files, all of them tracked,
  and `twine check --strict` passed.
- Round bc on the working tree of the two commits (2026-12-15, 20:49 to 22:06, build_2026-12-15i, logs in
  notes/tools/platform/logs_round_bc_worktree_c67fb2ce_2026-12-15), green on all eight steps: C++ 920 of 920
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,045 on macOS and
  5,030 on Ubuntu without a failure, pytest 1,441 on macOS, Ubuntu and the five manylinux wheels of
  trexselector 1.1.0, R CMD check Status OK on macOS for TRexSelector_2.1.0.tar.gz, R-devel --as-cran with its
  two NOTEs of the container, Doxygen and Sphinx without a warning, the objects of the R package under clang 14
  with libc++ and under MinGW-w64, and the stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its
  three builds.
- Round bb before it (2026-12-15, 19:49 to 20:45, build_2026-12-15h, logs in
  notes/tools/platform/logs_round_bb_worktree_c67fb2ce_2026-12-15) ran on the release files alone and was green
  on all eight steps as well.

#### Fix: The R test of a session end runs on Windows as well

- The R jobs on Windows, R release and R-devel, ended with exit code 1 after the push of c67fb2ce. The log of
  R release shows two failures, both of the test that dc8c3ee6 added for C11: the second R process, which
  builds a selector and a writer on memory-mapped files, ended with status 5 instead of 0. The test relied on
  Unix twice. It wrote the path of `tempfile()` into the code of the child, and the backslashes of a Windows
  path are escapes in R code. It set `R_LIBS` and `OMP_NUM_THREADS` through `system2(env = )`, which writes
  them as shell syntax in front of the command, while Windows puts them on the command line of Rscript. The
  code takes forward slashes now, and the child inherits the two variables from the test.
- The log does not tell which of the two gave the status 5, because the test discarded the output of the
  child. It keeps that output now and shows it in the text of a failure, so a next failure names its cause.
  A child that fails on purpose gives one failure with its output and no warning.
- The test of `mem_matrix_from()` that replaces a mapped file passed on Windows and stays as it is. His word of
  2026-12-15: "As proposed", the raw logs from him. The two test files pass on macOS with 214 and 212
  expectations, and the next run of the workflow confirms the cure on Windows.
- Round bc on the working tree of the two commits (2026-12-15, 20:49 to 22:06, build_2026-12-15i, logs in
  notes/tools/platform/logs_round_bc_worktree_c67fb2ce_2026-12-15), green on all eight steps: C++ 920 of 920
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,045 on macOS and
  5,030 on Ubuntu without a failure, pytest 1,441 on macOS, Ubuntu and the five manylinux wheels of
  trexselector 1.1.0, R CMD check Status OK on macOS for TRexSelector_2.1.0.tar.gz, R-devel --as-cran with its
  two NOTEs of the container, Doxygen and Sphinx without a warning, the objects of the R package under clang 14
  with libc++ and under MinGW-w64, and the stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its
  three builds.

#### Fix: The texts of the release say what the code does

- E1: README.md said that the results are identical across languages. The selections are, the real numbers can
  differ in the last bits. E4: README.md and the R DESCRIPTION promised classification, the library selects
  for linear regression. B2: the migration script rewrote the old metric namespaces inside string literals,
  against MIGRATION.md. Literals and include lines are masked for that rule now, and MIGRATION.md says that a
  member of the user's own class of an old name is rewritten too. D5, C5, D3: guide page 12 of the three
  surfaces names the wider claims, and guide page 13 of Python names the warnings of calls from several
  threads.
- Round ba on the working tree of the five commits (2026-12-15, 18:36 to 19:27, build_2026-12-15g, logs in
  notes/tools/platform/logs_round_ba_worktree_b62681f1_2026-12-15), green on all eight steps: C++ 920 of 920
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,045 on macOS and
  5,030 on Ubuntu without a failure, pytest 1,441 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds. Round az before it (17:40)
  was red from one cause: a text of `data_transformer.cpp` was wrapped after the last vendoring, so the
  vendor check failed and the CRAN check stopped without a tarball. A fresh vendoring with green reruns of
  the vendor check, the CRAN check and R-devel came first, then round ba on his word.

#### Fix: Each target of the C++ SDK links the BLAS it uses, and an optional find_package stays optional

- B7: `trex_utils` and `trex_ml_methods` defined `EIGEN_USE_BLAS` while only `trex_tsolvers` linked the BLAS, so
  a consumer of the ML methods alone failed to link (`_dgemm_`). `trex_utils` links BLAS and LAPACK under the
  same switch now. B8: the package config passed REQUIRED to its dependencies, so an optional
  `find_package(TRexSelector)` stopped the configure. It passes none now, and the fallback to OpenBLAS on macOS
  can run, which `find_dependency()` had cut off. The install smoke builds a consumer of the ML methods alone
  and configures an optional consumer with Eigen disabled.
- Round ba on the working tree of the five commits (2026-12-15, 18:36 to 19:27, build_2026-12-15g, logs in
  notes/tools/platform/logs_round_ba_worktree_b62681f1_2026-12-15), green on all eight steps: C++ 920 of 920
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,045 on macOS and
  5,030 on Ubuntu without a failure, pytest 1,441 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds. Round az before it (17:40)
  was red from one cause: a text of `data_transformer.cpp` was wrapped after the last vendoring, so the
  vendor check failed and the CRAN check stopped without a tarball. A fresh vendoring with green reruns of
  the vendor check, the CRAN check and R-devel came first, then round ba on his word.

#### Fix: R gives a file back when the session ends, returns every coefficient and keeps the 2.0.3 screen control

- The R part of the cure of the release check. C11: the external pointers of the glue took the default of Rcpp,
  which runs no finalizer at the end of the session, so a selector or a writer that held a memory-mapped file
  and never ran left it standardized. The selectors, the T-solvers and the PCA register their finalizers for
  the end of the session now (`writer_xptr()`), while the handle of a file keeps the default. C8: under
  `options(warn = 2)` a construction warning left X standardized until the next garbage collection. The built
  object is released at once now.
- E2 (his choice (a)): `$get_beta()` of a T-solver returns the p + L coefficients, as C++ and Python. C6:
  `trex_screen_control()` keeps its order and argument names of 2.0.3. C2: a logical index of a memory-mapped
  matrix stops, while a lone NA goes on to the bounds. C10: T-Rex+Tikhonov and its power rule take a symmetric
  or a dense K of the package Matrix. The T-solver creators pass their errors through `.r_positions()`, which
  also raises the positions of D. C1: the help of X says that an R matrix is standardized in place.
- The help and NEWS follow the changes of the library, the R view of every fix of the check. E3, E6: two quoted
  texts and the sentence on an empty selection in NEWS say what the code does. Tests for each point, a second R
  process for C11.
- Round ba on the working tree of the five commits (2026-12-15, 18:36 to 19:27, build_2026-12-15g, logs in
  notes/tools/platform/logs_round_ba_worktree_b62681f1_2026-12-15), green on all eight steps: C++ 920 of 920
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,045 on macOS and
  5,030 on Ubuntu without a failure, pytest 1,441 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds. Round az before it (17:40)
  was red from one cause: a text of `data_transformer.cpp` was wrapped after the last vendoring, so the
  vendor check failed and the CRAN check stopped without a tarball. A fresh vendoring with green reruns of
  the vendor check, the CRAN check and R-devel came first, then round ba on his word.

#### Fix: The Python package frees no buffer that a view uses and takes read-only data where the library does

- The Python part of the cure of the release check. D11: setting `NormalizedDesign.X` to another shape freed
  the buffer of the views taken before, a selector on them included. X and y are read-only properties now. D7,
  D6: the power rules take a design that is not writable under ScalingMode.NONE (the overload of the
  selectors), and every selector and power rule takes a read-only y, which they copy. D9: the keyword
  constructor of a control wrapped an object on its stack, which a traceback kept after a refused keyword. It
  builds a Python-owned object now. D10: a biobank response matrix of one column went to the vector overload.
  The keyword picks the overload now.
- D8: `restore()` of a T-solver moved the views of the wrapper before the solver took the arrays. It moves none
  now. D12: `reconnect()` pinned every array it ever got. It holds the arrays it binds and lets go of the ones
  before. D2: a subclass of a bound class ended the process under pickle protocol 0 and 1. Every bound class
  takes the route of protocol 2 for every protocol, so such a subclass raises TypeError as under protocol 2.
  D4: an element write takes a negative index as a read does.
- D13: the library warnings name the line of the caller, the wheel holds no binding sources, and the C++
  version line of notes/tools/pypi/check_sdist.sh reads version.hpp. E5: the helpers of the package root are
  imported under private names. D1: the SPCA docstring no longer claims a copy of X.
- `from_array()` replaces a file, as `from_matrix()` does. The docstrings follow the library (the group ids,
  the open of a file, the threads of the CV classes, the load and restore of a T-solver), the stubs are
  regenerated, and D3 has its sentence in `TRexSelector.select()` (his choice: the routing per thread waits
  for the time after the release). Tests for each point.
- Round ba on the working tree of the five commits (2026-12-15, 18:36 to 19:27, build_2026-12-15g, logs in
  notes/tools/platform/logs_round_ba_worktree_b62681f1_2026-12-15), green on all eight steps: C++ 920 of 920
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,045 on macOS and
  5,030 on Ubuntu without a failure, pytest 1,441 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds. Round az before it (17:40)
  was red from one cause: a text of `data_transformer.cpp` was wrapped after the last vendoring, so the
  vendor check failed and the CRAN check stopped without a tarball. A fresh vendoring with green reruns of
  the vendor check, the CRAN check and R-devel came first, then round ba on his word.

#### Fix: The library gives the data back on any failure, checks what it reads, and gives equal bits on any thread count

- The C++ part of the cure of the thorough check of the release candidate (notes/research/release_check/:
  BRIEF.md, the reports A/ to E/ of five agents on b62681f1, FINDINGS.md with my verification, STATE.md). His
  word of 2026-12-15: all 17 majors and all 30 minors now, five commits under one round. On B9, C9 and D3 his
  choice of the three designs.
- A1: a selector constructor that throws after the normalization, for the memory-mapped dummies without disk
  space or temporary directory, left the X of the caller standardized (in R the matrix of the user). The guard
  of the claim gives X back now. A6, A7: `build_group_centering_K()` indexed its column lists by an unchecked
  id, so a negative id from Python wrote before the buffer. It checks its ids now, and the check of
  `prior_groups` refuses an id beyond p - 1 before a vector of that size is built. T-Rex+GVS takes the same
  check.
- B1: the deprecated `PCA::read_only()` kept the data pointer of a converted `Eigen::Ref`, a dangling pointer
  for a row-major matrix. It fits while X lives, and `fit()` returns the result. B3: a refit of a CV class
  that threw left the indices of the earlier fit on the new grid. Each fit resets first, and ElasticNetCV
  refuses a training fold below two rows. B4: a READ_WRITE open cut or grew an existing file to the given
  size. It refuses a file that holds data of another size, and `from_matrix()` replaces a file, so a mapping
  that is open keeps its bytes. B5, B6: the TIKNET load, the generic sparse load and the scaler load check the
  lengths and indices of a file before they commit it, and a refused scaler load changes nothing.
- B9 (his choice, one Eigen thread): the four CV classes and their fold fits run their products at one Eigen
  thread, because Eigen splits the depth of a product by the team size. Measured before: a budget of 8 gave
  no speed-up (RidgeCV 130.7 s, ElasticNetCV 5.7 s at n = 1,000, p = 4,000). X1: the cluster dummies of
  T-Rex+GVS and T-Rex+Tikhonov and their Cholesky factors run at one Eigen thread, because a cluster of about
  200 columns changed in the last bits with the thread count in a build without a BLAS (the wheels), against
  guide page 13.
- C3, C4, C12: `normalize_design()` read the mean of an empty y (a crash), it refuses an empty design now, and
  so do the T-solvers. A writer refuses an entry of X or D that is not finite before it writes, which turned
  the whole column into NaN. C5, D5: a claim is the address range of a matrix, so overlapping views meet, and
  the registry lives in utils (the old header forwards). A PCA claims the X it centers, and the in-place
  transforms of the scalers refuse a claimed matrix.
- C9 (his choice): a file of a T-solver starts with a marker and the name of its class, and `load()` refuses
  a file of another class. A file of 1.0.3 starts with its step and loads as before.
- A2: a step after `restore()` throws until `reconnect()`. A3: the selectors that cluster the columns refuse
  p < 2 at construction. A4: the checkpoints of the warm starts ask for no fixed 5 GiB. A5: the memory-mapped
  manager removes its directory when a file fails. D13: `get_beta()` refuses a negative step other than -1,
  and `get_intercept()` names itself in its refusals.
- Tests for each point. The ones of X1 and B9 run in builds without a BLAS (CI, the local release-noblas) and
  fail without the fix. The vendored copy of the R package, with the registry under utils/.
- Round ba on the working tree of the five commits (2026-12-15, 18:36 to 19:27, build_2026-12-15g, logs in
  notes/tools/platform/logs_round_ba_worktree_b62681f1_2026-12-15), green on all eight steps: C++ 920 of 920
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,045 on macOS and
  5,030 on Ubuntu without a failure, pytest 1,441 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds. Round az before it (17:40)
  was red from one cause: a text of `data_transformer.cpp` was wrapped after the last vendoring, so the
  vendor check failed and the CRAN check stopped without a tarball. A fresh vendoring with green reruns of
  the vendor check, the CRAN check and R-devel came first, then round ba on his word.

#### Fix: R refuses a logical where a number belongs, and verbose lines print their real numbers in every locale

- Points K1 to K5 of notes/research/harmony_audit/OPEN_POINTS.md, from the light agent check of the push of
  28b12551 and fae7a1d2 (notes/research/step_minors_check/: check.md of the agent, FINDINGS.md with my
  verification). His word of 2026-12-15: all five before the release candidate, `number()` for K1, K3 with a
  sweep of the R surface over the whole class in R, and a logical response counts as 0 and 1.
- K1: twelve `std::to_string` calls on doubles in the verbose lines of T-Rex+DA (the grid ranges of
  PRIOR_GROUPS and BT, AR1, EQUI) and T-Rex+Screening ("DA: rho", the skip lines of EQUI and BLOCK-EQUI)
  formatted by LC_NUMERIC, so Python under de_DE printed "corr_coef = 0,400000". clang-query over the
  compile database lists every such call in cpp/src, the agent had found ten. They use `number()` now, the
  shortest text that reads back ("0.4"). In Python the repr of TSolverOptions uses `number()`, the repr of
  MetricsSummary as well for its four rates, and the streams of both and of MemoryMappedMatrixInfo use the
  classic locale.
- K3, the sweep (step_k/sweep_glue_numbers.R, probe_flags.R, probe_flags_exports.R): the glue read `TRUE` as
  1 at 78 numeric fields of the eight control functions, at the fits of the elastic net, the elastic-net CV
  and the ridge CV, at the two scalers and at seven T-solver methods. `.no_flags_at_numbers()` refuses a
  logical at every argument whose default is a number, at the head of the control functions (after their
  run fields, whose texts stay) and of these methods, and `.no_flags()` takes the arguments without a
  default. A lone NA still reaches the check of the glue. Left as they are, with R's own meaning: a logical
  coefficient vector of the dense metrics, and `m[i, j] <- TRUE` of a memory-mapped matrix. Python keeps
  bool as an int, which the language defines and C++ does as well. The two scalers name their owner in
  `fit()` and `fit_transform()` now, as `fit_transform_inplace()` did.
- A logical response: the R selectors, the Python selectors and the Python T-solvers took it as 0 and 1,
  the R T-solvers and the R biobank screening refused it. Both take it now ("y must be a numeric or logical
  vector").
- K2: since fae7a1d2 R refused `ml_svd(min_dim_thresh = 1e12)`, which 2.0.3, C++ and Python take.
  `.whole_number()` takes a limit, and the two sizes of the SVD are whole numbers up to 2^53, the bound of
  the glue.
- K4: seven pickled classes say so in their docstrings now (TRexTikhonovResult, TRexBiobankScreeningResult,
  TRexBiobankScreeningStatistics, Lambda2CVDiagnostics, Lambda2PickInfo, Lambda2Probe, DummyClusters). The
  entry of fae7a1d2 below says it of all results and stays as it was written.
- K5: two comments of the warm-start manager name `allocate()`.
- Tests: two C++ tests read the coefficient of a verbose DA and screening line back and compare it with the
  result (with the old formatting "0.407389" against 0.40738946926820035), also run in the Ubuntu container.
  R: every argument with a number as default of every control function, the fits, the scalers, the T-solver
  methods, the logical response and the bound of the SVD. Python: the repr of the options. R NEWS widens the
  bullet of fae7a1d2.
- Round ay on the working tree (2026-12-15, 12:09 to 13:04, build_2026-12-15c, logs in
  notes/tools/platform/logs_round_ay_worktree_fae7a1d2_2026-12-15), green on all eight steps: C++ 905 of 905
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 5,011 on macOS and
  4,996 on Ubuntu without a failure, pytest 1,427 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds.

#### Fix: The minor points of the harmony list close with their checks, lines and help

- The other twelve minor points of OPEN_POINTS.md (step_minors/PROPOSAL.md). His word of 2026-12-14: J1 keep
  the tags and document them, G9 hide the `Py...` names after the release, G11 no change, H3 bound K and fix
  the cast. G1 and I4 move after the release by his earlier words. G10 needs no change: the 13 validation
  programs build without a warning now (13 compiles after a touch, 0 warnings).
- H3: the cap of the outer threads cast K to int, so a K of 2^31 or more was refused with a text on
  `max_outer_threads`. The cap compares in `std::size_t`, and K above 2147483647 is refused: "TRexSelector:
  K must be <= 2147483647. Got: 2147483648", for every selector (construction test).
- I3: R refuses a logical with TRUE or FALSE at K and at the indices of the metric functions, which the
  glue read as 1, and a lone NA still reaches the check of the glue ("Got: NA"). `$execute_step(-0.5)` is
  refused as no whole number, while a negative whole number keeps its deprecated meaning. `min_dim_thresh`
  of SVD must be >= 0 on the three surfaces, and R takes both sizes of `ml_svd()` as whole numbers, so NA no
  longer reaches a cast in the glue. The pickling of the results stands in their docstrings and in the
  Python guide.
- H3, found by round au (red on Ubuntu arm64, the new K test "Subprocess killed"): the base selector built its
  warm-start manager in the initializer list with `resize(K)` of three vectors, before the checks in its body,
  so a refused K of 2^31 allocated many GiB first (the "std::bad_alloc" of K = 2^53 in the audit). macOS took
  it, the Linux container killed the test. His word: stop the round, cure, restart. The manager starts with 0
  slots, and `allocate()` sizes them once K has passed the checks of the base and the derived selector. The
  test now runs in 7 ms with 8.6 MB at most.
- G8: an empty list in the place of a control says "Got: an empty list.".
- G3: the run of the biobank screening on one phenotype prints the lines of its result, as the run over a
  response matrix does. G4: the memory line of the clustering gives MiB with two decimals, where a small
  matrix showed "0 MB". G5: `print_info()` writes through TREX_INFO and no longer through `std::cout`.
- J1: the help of `solver_type_to_string()` on the three surfaces names the tags that differ from their
  enumerators (TENETAug, TIENETAug, TNCGMP_LineSearch, TNCGMP_FullyCorrective). The tags stay.
- On the way: the first form of the R check refused a bare NA as "a logical value" (10 R tests), cured by
  `.no_flags()`, which lets a missing value pass to the check of the glue.
- Tests on C++ (the K bound for five selectors), R (one test of the checks) and Python (SVD). R NEWS has one
  bullet under "Changed".
- Round ax on the working tree of the two commits (2026-12-15, 09:53 to 10:48, build_2026-12-15b, logs in
  notes/tools/platform/logs_round_ax_worktree_21591a91_2026-12-15), green on all eight steps: C++ 903 of 903
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,844 on macOS and
  4,829 on Ubuntu without a failure, pytest 1,426 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds. Round av was cut by a
  restart of the session and round aw by an update of the machine (Homebrew llvm 23.1.7_1, Python 3.14.11),
  neither by a failure of the tree.

#### Fix: The texts and the saved files of the library ignore the global locale

- Point G16 of notes/research/harmony_audit/OPEN_POINTS.md, the first of the minor points (his word of
  2026-12-14: the minor points as the last work of the day).
- A probe under a global C++ locale with digit grouping (step_minors/probe_g16_locale.out): a text read
  "TLARS: get_beta(): step must be in [0, 2]. Got: 9,999", and `save()` of a T-solver wrote its random state
  with 1,732 separators. The file did not load under the classic locale, and the refusal blamed another
  standard library. TREX_INFO and `number()` used the classic locale already, while `concat_msg()` and 17
  other string streams of the library did not.
- Every string stream of the library that builds a text or a file content uses the classic locale now, the
  stream that reads the random state back included (18 streams in 9 files). `std::to_string` of a whole
  number groups no digits, and the real numbers of the texts go through `number()` since step 6.
- Texts of the point: R NEWS says that the header block of a verbose T-solver keeps its separator. The entry
  of 71ed2167 below names the trait by its old name `is_control_of_a_derived_selector_v`, which is
  `is_derived_control_v` today. The old entry stays as it was written.
- Test: `TSolverSerializationTest.TextsAndFilesIgnoreTheGlobalLocale` saves a solver under a grouping locale
  and loads it under the classic one, and checks the text "Got: 9999".
- Round ax on the working tree of the two commits (2026-12-15, 09:53 to 10:48, build_2026-12-15b, logs in
  notes/tools/platform/logs_round_ax_worktree_21591a91_2026-12-15), green on all eight steps: C++ 903 of 903
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,844 on macOS and
  4,829 on Ubuntu without a failure, pytest 1,426 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds. Round av was cut by a
  restart of the session and round aw by an update of the machine (Homebrew llvm 23.1.7_1, Python 3.14.11),
  neither by a failure of the tree.

### 2026-12-14

#### Fix: A VD run keeps to its ceiling of realized dummies, and SD says what its default step does

- Points A7 and F1 of notes/research/harmony_audit/OPEN_POINTS.md (notes/research/harmony_audit/step_a7_f1/).
  His note while F1 was probed: VD and SD are another mechanism than AD, so a difference to AD is no defect by
  itself, and the contract of VD and SD decides. His word: "The ceiling holds" for A7, "Keep it, say it" for
  F1.
- A7: `VDOptions::T_stop` is documented as the ceiling of the realized dummies. `beta_dummy_` is sized to it
  and never grows, while the other buffers of the realized dummies do. A stand-alone `run(T)` beyond the
  ceiling wrote past it (probe of step 1, Debug build: from T_stop + 2 on Eigen's range check fired). TRexVD
  builds its solvers with the ceiling it runs to, and VD is bound to neither R nor Python. The VD base checks
  the target (`check_run_target_()`), which the four solvers call before they start: "VD_LARS: run(): T must
  be <= T_stop of the options. Got: T = 3, T_stop = 2". A run at the ceiling takes no further step and returns
  the current coefficients, so a second `run()` there cannot realize another dummy.
  The probe of step 1, built against the cured library, ends T = 3 and T = 6 with that text, and T = 1
  and 2 run as before (step_a7_f1/a7_after.out).
- F1: `execute_step()` of the six SD solvers took no step with its default T = 0 (probe_f1.out), where AD
  computes the full path. SD documents T_stop as the number of included dummies and draws its dummies on
  demand, so 0 stops before the first step. The help of `execute_step()` in the SD base says so and what
  `early_stop = false` does. No change of the behavior.
- Tests: `TRexVDTest.ARunNeverPassesTheCeilingOfRealizedDummies` (four solvers, the text, a run at the
  ceiling) and `SDSelection.TheDefaultOfExecuteStepTakesNoStep` (six solvers).
- Round at on the working tree (2026-12-14, 20:39 to 22:19, build_2026-12-14g, logs in
  notes/tools/platform/logs_round_at_worktree_1661e9b0_2026-12-14), green on all eight steps: C++ 902 of 902
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,837 on macOS and
  4,822 on Ubuntu without a failure, pytest 1,425 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds. The first manylinux wheel
  took 51 minutes in its build where the others took 3, with its tests green, a slow machine and no defect.

#### Fix: A cut checks the numbers of a linkage matrix and counts merges and ids from 1 in R

- Point I2 of OPEN_POINTS.md (push check of step 4). His word of 2026-12-14: check the size column.
- `linkage_to_merge_steps()` cast the ids and sizes without a check: 1.5 was cut to 1, NaN became 0 and
  1e300 saturated (undefined behavior). An id and a size must be whole numbers within 2^53 now ("cut_tree:
  merge 0 refers to cluster id 1.5, which is no whole number.").
- A wrong `n_objects` passed: `cut_tree(Z, n + 1, k)` returned n + 1 labels, in 2.0.3 as well (probed). A
  prefix of a tree is a supported input, pinned in the guard tests, so the row count cannot tell. Each merge
  has to record the sum of the sizes of its two clusters, which catches a wrong `n_objects` as soon as a
  merge uses a merged cluster ("... so the linkage matrix and n_objects = 7 do not fit together."). The
  merges that the library builds compute their sizes from a union-find, and T-Rex+GVS, which cuts its own
  tree, passes the check (C++ suite).
- Find on the way (probed in R and in 2.0.3): the texts of the cut named merges, rows and ids counted from
  0 without saying so, also in R ("merge 1 refers to cluster id -1 ... (valid: 0 .. 6)" for row 2 with id
  0). His word: one closing note. Every such text ends with "Merges and ids count from 0.", and
  `.one_based_cut()` of R shifts the merges, the ids and the valid range by one and drops the note. Sizes
  and `n_objects` stay. The two R cut functions raise through `.r_positions()`.
- The help of both cuts on the three surfaces says that ids and sizes are whole numbers and that each size
  is the sum of the two it merges. Tests on C++, R and Python. R NEWS lists it under "Fixed".
- Round as on the working tree of the three commits (2026-12-14, 19:08 to 20:00, build_2026-12-14f, logs in
  notes/tools/platform/logs_round_as_worktree_eb4e3de8_2026-12-14), green on all eight steps: C++ 900 of 900
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,837 on macOS and
  4,822 on Ubuntu without a failure, pytest 1,425 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds.

#### Fix: A ridge or elastic-net fit refuses a design without columns instead of crashing

- Point I1 of OPEN_POINTS.md (push check of step 4). His word of 2026-12-14: the three classes.
- `RidgeCV.fit`, `ElasticNet.fit` and `ElasticNetCV.fit` with a 40 x 0 design ended Python and R with
  SIGSEGV (exit 139), and the released 2.0.3 aborted the R session as well ("An irrecoverable exception
  occurred"). The automatic lambda grid took `maxCoeff()` of an empty vector (ridge_cv_svd.hpp,
  enet_cv_ccd.hpp).
- `RidgeCV::fit()` and `ElasticNetCV::fit()` refuse it at the start, and `ElasticNet::validate_inputs()`
  for every fit of the class, fit_grid included: "RidgeCV: fit(): the number of columns of X must be >= 1.
  Got: 0", in the form of the row check of ElasticNet. `Ridge::solve()` keeps its answer, an empty vector.
  The Doxygen of the three fits lists the refusal.
- Tests: one C++ test with the exact texts, one in R and one in Python. R NEWS lists it under "Fixed".
- Round as on the working tree of the three commits (2026-12-14, 19:08 to 20:00, build_2026-12-14f, logs in
  notes/tools/platform/logs_round_as_worktree_eb4e3de8_2026-12-14), green on all eight steps: C++ 900 of 900
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,837 on macOS and
  4,822 on Ubuntu without a failure, pytest 1,425 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds.

#### Fix: A memory-mapped matrix keeps its overload, and the R glue quotes an option as it was written

- Points J8 and J9 of notes/research/harmony_audit/OPEN_POINTS.md, the two minor findings of the push check
  of 6d (notes/research/step6d_check/). His word of 2026-12-14: one commit of their own at the start of the
  next step, J8 by the caster rule.
- J8: since eb4e3de8 the argument type of a design took any object in the pass of pybind11 with
  conversions. `agglomerative_cluster(mm, LinkageMethod.SINGLE, verbose=0)` on a MemoryMappedMatrix reached
  the array overload, which is registered first, and was refused with the text of an array (probed twice).
  The caster leaves an object of a class that pybind11 binds to the overloads of its class in both passes,
  as before E5, and a list keeps the one text. A Python test compares the call with its default flags.
- J9: the glue upper-cased an option string of a hand-changed control list before it quoted it, so "zscor"
  was answered with `Got: "ZSCOR"`. 15 sites keep the string as written, compare an upper-case copy and
  quote the written one. An R test pinned the upper case and follows, and a new one writes "foo".
- Round as on the working tree of the three commits (2026-12-14, 19:08 to 20:00, build_2026-12-14f, logs in
  notes/tools/platform/logs_round_as_worktree_eb4e3de8_2026-12-14), green on all eight steps: C++ 900 of 900
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,837 on macOS and
  4,822 on Ubuntu without a failure, pytest 1,425 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds.

#### Fix: A Python T-solver refuses an array as the selectors do and names the argument

- Point E5 of notes/research/harmony_audit/OPEN_POINTS.md (his word of 2026-12-12: with step 6) and finding
  4 of the push check of step 4. Step 6d, third of three commits. His word of 2026-12-14 on the text: it
  names the argument.
- A C-ordered or a float32 array at the constructor of a T-solver and at `PCA.fit()` got the text of
  pybind11 ("incompatible constructor arguments" with the list of signatures), and so did a list at an ML
  argument. The selectors and the ML methods gave one text, which said "X" for every argument.
- The one text names the argument: "D must be a float64 array in Fortran order, because it is read without
  a copy. Got: an array of dtype float64 in C order. Convert it once with D = np.asfortranarray(D,
  dtype=np.float64)." `DesignArgument` (before `ConstDesign`) holds the object as it was passed, and the
  binding names the argument where it reads it. Its caster takes another object than an array only in the
  pass of pybind11 with conversions, so an overload that takes a MemoryMappedMatrix comes first.
- Finds of the probe, his word of 2026-12-14 for each: `reconnect()` and `restore()` gave the text of
  pybind11 for a C-ordered array, and a reader could not rebind to arrays that are not writable, although
  its constructor takes them and its help said so. A second overload refuses another array by name and
  binds a reader to such arrays. A solver that holds X and D preprocessed refuses them with "X is not
  writable". y of a T-solver (float32, a list, read-only) got the text of pybind11. The C++ constructor
  copies y into a buffer of its own and never writes it (tsolver_base.cpp), so the binding takes y read-only
  and pybind11 converts it, as the selectors and R do. The first option for y said "read without a copy",
  which is wrong for y. He was told and asked again before the cure.
- Tests: test_design_arguments.py covers the four families of solver constructors as writer and reader, X
  and D by name, a list, `PCA.fit()`, a list at every ML argument, y of five types, and `reconnect()` and
  `restore()` for a reader and a writer. pytest 1,422 without a warning, also under -W error (1,390
  before). Four stubs follow. Probe: step6/d/probe_6d_py.out.
- Round aq on the working tree (2026-12-14, 15:51 to 16:29) was green on seven of eight steps. The wheels of
  manylinux failed one test: the new overloads of `reconnect()` and `restore()` checked X and D inside one
  argument list, whose order C++ leaves open, so GCC checked D first and clang X first. With both arrays
  refused the text named D under GCC. Two statements check X before D now, as `solver_design_refs()` does.
  Checked before the next round with the macOS wheel (pytest 1,422) and a GCC wheel of manylinux for
  CPython 3.12 (pytest 1,422). His word: a new full round.
- Round ar on the working tree of the three commits (2026-12-14, 16:40 to 17:30, build_2026-12-14e, logs in
  notes/tools/platform/logs_round_ar_worktree_450c583d_2026-12-14), green on all eight steps: C++ 898 of 898
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,826 on macOS and
  4,811 on Ubuntu without a failure, pytest 1,422 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds.

#### Fix: The texts that the Python package writes itself follow the form of the library

- Step 6d, second of three commits. His word of 2026-12-14 on the table REVIEW_6d_py.md: accepted. Of the
  45 texts of the Python bindings and the Python code 19 change, and 26 stay (old names, texts that pass a
  text of the library on, texts in the form already).
- The texts of a memory-mapped matrix start with "MemoryMappedMatrix: " and name the index and the size:
  "the row index 3 is out of bounds of the 3 x 4 matrix.", "a slice must have the step 1. Got: step = 2",
  "the index must be a pair (row, column). Got: a tuple of length 3", "value is 2 x 3, the block is 2 x 2".
  "2D array" became "two-dimensional array" with "Got: ndim = 3". A method keeps its name behind the class
  ("MemoryMappedMatrix: close(): 1 view of to_numpy() is still alive.").
- `TSolverOptions(foo=1)` is refused as the controls refuse an unknown keyword. The two texts for a missing
  `tikhonov_control` became one helper that names the selector or the power rule. The print line of a
  selector that can no longer run reads as two sentences, in R and Python alike.
- Find of the run under -W error, not from 6d: test_old_names.py compared two files with
  `open(...).read()` and left them open (a ResourceWarning). His word: cure it here, with `read_bytes()`.
- Tests: the Python tests of the changed texts follow, and test_utils.py pins the index texts.
- Round ar on the working tree of the three commits (2026-12-14, 16:40 to 17:30, build_2026-12-14e, logs in
  notes/tools/platform/logs_round_ar_worktree_450c583d_2026-12-14), green on all eight steps: C++ 898 of 898
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,826 on macOS and
  4,811 on Ubuntu without a failure, pytest 1,422 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds.

#### Fix: A text that the R package writes itself names its owner, its bound and the value

- Step 6d of the harmony fixes, first of three commits (notes/research/harmony_audit/step6/d/). His word of
  2026-12-14 on the proposal (PROPOSAL_6d.md): the head of a text of R's own is the form of the library,
  the 78 texts on old names and old call forms stay, the R selector of T-Rex+SPCA loses its copy of the
  bounds of M and tFDR, three commits under one round. The table of 60 patterns (REVIEW_6d_R.md) was
  accepted, with his word that a control function built on another one keeps its own name.
- Before, a text of R's own started with the argument (143 of 201), with a function in brackets or with an
  internal glue name, and R printed its call in front: "initialize(...)" for a constructor and "(function
  (value)" for a field. A field that is read-only had four wordings.
- A text reads "<head>: <sentence>" and is raised without a call. The head is the name that the library
  uses for the object (`TRexDASelector`, `PCA`, `MemoryMappedMatrix`, `T-solver`, the tag of a solver), else
  the R function (`trex_control`, `mem_create`). The function or method names itself in its first line
  (`.owns_texts()`), and the shared checks read the outermost name along the chain of calling frames, so a
  control function that is evaluated inside the argument of a selector still names itself.
- The texts of the glue on a control list name the control function that documents the field
  ("trex_da_control: da_method must be one of ... Got: \"FOO\""). 17 guards with internal glue names speak as
  "T-solver: <method>(): ...". The numbers that the glue checks say "whole number >= 0" for "count of 0 or
  more" and carry the head of their caller.
- `trex_spca_selector()` leaves the bounds of M and tFDR to the library ("TRexSPCASelector: M must be <=
  min(n, p). Got: M = 11, n = 30, p = 10"). R keeps the check for a single whole number.
- Cure against 2.0.3 (probed on the installed 2.0.3): the four bound checks of `trex_control()` compared
  before the whole-number check, so `max_dummy_multiplier = NA` ended in "missing value where TRUE/FALSE
  needed". `.at_least()` refuses NA and a vector with the text of the package. R NEWS lists it under "Fixed".
- `PCA$fit()` without data takes the sentence of the library ("PCA: fit() has no data. Use fit(X, M).").
- Tests. 177 R expectations follow the new texts (tests_d.py), and the new file test-text_heads.R pins the
  heads, the call that is NULL, the nested control functions and the class of the library refusal. R suite
  4,826 expectations without a failure or a warning (4,781 before). Probe through the built package:
  step6/d/probe_6d_r.out (97 calls).
- Round ar on the working tree of the three commits (2026-12-14, 16:40 to 17:30, build_2026-12-14e, logs in
  notes/tools/platform/logs_round_ar_worktree_450c583d_2026-12-14), green on all eight steps: C++ 898 of 898
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,826 on macOS and
  4,811 on Ubuntu without a failure, pytest 1,422 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds.

#### Fix: The help of two solver constructors names every parameter

- Doxygen counted eleven warning lines for the two constructors with a preset drop set in tsolver_lars.hpp
  and tsolver_lasso.hpp, which documented `preset_dropped` alone. They name every parameter now, and
  Doxygen runs without a warning again. Seen in round ao of 2026-12-14, beside four new lines of 47eb0558,
  which went into that commit by his word. Comment lines alone.
- Round ap on the working tree of three commits, green on all eight steps (2026-12-14, 13:07 to 14:00). Its
  numbers stand in the entry of the first of the three, below.

#### Fix: The help of the two composite selectors says who warns in a run they build

- Point J7 of the list (push check of 6c, finding 2). His word of 2026-12-14: "I fully agree that the origin
  class warns." He had asked whether a chain of the classes that warn would be better. The chain is the
  most informative form, but it needs a mechanism in the logger, because warnings also come from worker
  threads, and a rule for where it ends, since a solver inside a selector speaks without the selector.
- No code changes. A warning of a T-Rex+GVS run of T-Rex+SPCA starts with "TRexGVSSelector: ", and the runs
  of the biobank screening speak as "TRexScreeningSelector: " or "TRexSelector: ", as the tree holds it
  since a5cbc51c. The checks at construction speak under the name of the composite selector.
- The help of `TRexSPCASelector` and of `TRexBiobankScreeningSelector` says so on the three surfaces: the
  class documentation in C++, the two R pages, and the Python docstrings with their stub.
- Round ap on the working tree of three commits, green on all eight steps (2026-12-14, 13:07 to 14:00). Its
  numbers stand in the entry of the first of the three, below.

#### Fix: A warning of a T-solver counts a dropped column as the getter of R does

- Point J5 of notes/research/harmony_audit/OPEN_POINTS.md (push check of 6b, finding 5). His word of
  2026-12-14: "J5 must be fixed", tested in the round after the four commits of that day.
- The two drop warnings of a T-solver, "variable 12 is collinear with the active set and was dropped." and
  "column 12 has a variance below the tolerance and was dropped.", name a column by its position in the
  library, which counts from 0. R raised the text as it was, while `$get_dropped_indices()` of R counts from
  1, so the warning and the getter disagreed. A probe before the cure showed it: the warnings said "column
  4" and "variable 1", and the getter gave 5 and 2 (notes/research/harmony_audit/step6/j5/probe_j5.out).
  The released versions printed the position of the library as well ("Variable 12 collinear; dropped.").
- The two texts carry the marker "(0-based)", as the errors of the library with a position do: "TLARS:
  variable 12 (0-based) is collinear with the active set and was dropped.". `.one_based_message()` of R,
  through which every warning of the library is raised, rewrites "variable N (0-based)" as it rewrote
  "column N (0-based)", and `$get_warnings()` of R passes the record through it. An R user reads "variable
  13". C++ and Python show the text as it is, where the count from 0 is the one of the surface.
- Seven sites in the library, six solvers and the base, and the help of the record on the three surfaces.
- Tests. Three C++ expectations follow. New in R ("a warning of a solver counts a column from 1, as the
  getters of the solver do") and in Python (`test_a_warning_of_a_solver_names_a_column_as_the_getter_does`):
  a design with a constant column and a duplicate predictor, and the number in each warning against
  `get_dropped_indices()`, in the warning and in the record. R NEWS lists the cure under "Fixed".
- Round ap on the working tree of three commits (2026-12-14, 13:07 to 14:00, build_2026-12-14c, logs in
  notes/tools/platform/logs_round_ap_worktree_9af04d9d_2026-12-14), green on all eight steps: C++ 898 of 898
  on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,781 on macOS and
  4,766 on Ubuntu without a failure, pytest 1,390 on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Doxygen and Sphinx
  without a warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the
  stand-in for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds. A probe through both
  packages of the tree shows the cure (probe_j5.out): R warns "column 5" and "variable 2", the numbers of
  its getter, and Python "column 4 (0-based)" and "variable 1 (0-based)" with its getter at 4 and 1.

#### Fix: The R selectors check the group numbers of the control they are given

- An addition to point J5 of notes/research/harmony_audit/OPEN_POINTS.md, seen while 6c was written and
  narrowed by a probe. `trex_gvs_control()`, `trex_tikhonov_control()`, `trex_spca_control()` and the
  T-solvers refuse a gap in the group numbers in the words of R, counted from 1. Only a control list that is
  changed by hand behind its control function reached the library, to which R hands the numbers minus 1,
  and the text of the library counts from 0 ("... The id 2 is missing." for group 3). His word of
  2026-12-14: the R selectors check them.
- `trex_gvs_selector()`, `trex_tikhonov_selector()` and `trex_spca_selector()` run the check of the control
  functions on the control they get, and so do the two power rules. The first two had a check of the length
  there, and `.check_gvs_groups()` and `.check_tikhonov_groups()` hold both now. A list changed by hand
  stops with "gvs_control$prior_groups must number the groups 1 to M without gaps, with one whole number
  per variable.".
- R alone. Nothing changes in C++ or Python, and nothing for a control that comes from its control function.
- Tests in test-trex_gvs.R, test-trex_tikhonov.R and test-trex_spca.R: a gap and a start at 0 in a list
  changed by hand, through the selector and through the power rule.
- Round ao on the working tree of the four commits of the day, green on all eight steps (2026-12-14, 11:48
  to 12:41). Its numbers stand in the entry of the first commit of the day, below.

#### Fix: A selector does not check the lambda2 of the solver parameters that it does not read

- Point J6 of notes/research/harmony_audit/OPEN_POINTS.md, seen while 6c was written. His word of
  2026-12-14: the three selectors do not check the field, and the cure comes before any commit of the day.
- `validate_trex_control()` checks `solver_params.lambda2 >= 0` for every selector. T-Rex+GVS, T-Rex+SPCA
  and T-Rex+Tikhonov read the `lambda2` of their own control, where a negative value lets a rule choose it,
  and never the one of the solver parameters. They refused a negative value and NaN there all the same,
  with 6c as "TRexGVSSelector: lambda2 must be >= 0. Got: -1", which reads as a refusal of their own
  `lambda2`.
- The three selectors hand the base a control whose `solver_params.lambda2` holds its default, as
  T-Rex+Screening does for `tFDR`: `prepare_base_control()` of T-Rex+GVS, the new
  `prepare_tikhonov_base_control()`, and a copy of the base part in the constructor of T-Rex+SPCA. A value
  in that field builds and changes no result. The base selector, T-Rex+DA, T-Rex+Screening and the biobank
  screening, whose elastic-net solvers read the field, refuse it as before.
- One check leaves, and no text changes. It was reached from C++ and Python alone: the R control functions
  of the three selectors keep the field at its default, so R NEWS has no line.
- The help of `TSolverParams::lambda2` in C++ and Python and of `validate_trex_control()` says who checks the
  field. The Python stub follows.
- Tests. `ConstructionChecks.TheLambda2OfTheSolverParametersIsCheckedWhereItIsRead` and its Python twin
  build the three selectors with -1 and with NaN in the field and compare the run with the one of the
  default: the selection, the stop and the relative occurrences, and the loadings of T-Rex+SPCA. They read
  the refusal of the four other selectors under their names. A probe through the Python package shows both
  states (notes/research/harmony_audit/step6/c/probe_j6.py with its output): the wheel of the tree before
  the cure refused -1 in all seven selectors, and the one with the cure builds the three and refuses in
  the four.
- The agent check of the day (notes/research/step6c_check/) followed the field through every route of the
  three selectors and found no reader: its one reader, `to_solver_options()` of the solver dispatch, is not
  reached by T-Rex+GVS, which builds its solver options itself, T-Rex+Tikhonov overwrites the field in its
  runner configuration on every route, the pilot included, and T-Rex+SPCA builds T-Rex+GVS runs alone.
- Round ao on the working tree of the four commits of the day, green on all eight steps (2026-12-14, 11:48
  to 12:41). Its numbers stand in the entry of the first commit of the day, below.

#### Fix: A check of a selector names the selector that was built, its bound and the value

- Step 6 of notes/plan/harmony_fixes.md, the message texts, the third of four parts (6c): the 165 message
  sites of the selectors, with H2 and the part of E1, E3 and E4 that lies there
  (notes/research/harmony_audit/OPEN_POINTS.md). His word of 2026-12-13: a base check names the selector
  that was built. His word of 2026-12-14 on the texts: accepted, with the short run-once text for every
  selector, a response that is not finite in the form of the data normalizer, and the building blocks under
  their owners in public words. And the checks of X carry the name of the selector as well. Old and new
  text of every edit are in notes/research/harmony_audit/step6/c/REVIEW_6c.md.
- The name of the selector. The checks of the base control, of the two thread options, of the sizes and of
  the response ran in the base class without an owner ("Number of random experiments K must be >= 2. Got:
  1" for every selector). The protected constructor of `TRexSelector` takes the name of the selector that
  is built as its fifth argument and keeps it in `selector_name_`, and the public constructor passes
  "TRexSelector". `validate_trex_control()` and the two thread checks of `TRexControl` take the name as an
  argument with the default "TRexSelector", and the two composite selectors pass their own. T-Rex+GVS now
  answers "TRexGVSSelector: K must be >= 2. Got: 1". A selector that derives from `TRexSelector` outside the
  library has to pass its name.
- The checks of X. A non-finite entry and a constant column are found by the data normalizer inside the
  base constructor and said "TRex data normalizer: ". `validate_X()` and `center_and_l2_normalize_X()` take
  the owner of their texts, with the default "TRex data normalizer" (`kOwner`) for a direct call, and every
  selector passes its name ("TRexDASelector: X(3, 5) is not finite (NaN or Inf; 0-based indices). ...").
  The claim on X, which refuses a second selector on a matrix that a live selector or solver holds, said
  "TRexSelector: the input matrix X is already held ..." for every selector and carries the name as well.
- One text per condition (E1). The rows of X and the entries of y ("y must have one entry per row of X.
  Got: 39 entries and 40 rows."), a response that is not finite, with its first such entry ("y(2) is not
  finite (NaN or Inf; 0-based index).", "Y(7, 1) ..." for the response matrix of the biobank screening), the
  run-once text, the linkage ("hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA." in T-Rex+DA,
  T-Rex+GVS and T-Rex+Tikhonov), `rho_thresh_da` in T-Rex+DA and T-Rex+Screening, the size and the ids of
  `prior_groups` in the words of TIENET, `M` and `tFDR` of T-Rex+SPCA, and a strategy that a selector does
  not run. The two screening selectors and the three selectors with cluster dummies each say one text for
  it, which closes with the name of the strategy ("Got: HCONCAT"), where a number stood. The new
  `lloop_strategy_name()` gives that name.
- The form (E3, E4). Before, 34 of the 165 texts had no owner, 13 ended open and two with a bracket. Now
  every text has an owner and ends with a period or a value. The seven checks of the T-Rex+DA control and
  three of its inner branches start with "TRexDASelector: ". 22 more texts end with `Got:` and the value,
  and the 19 texts that printed a real number through `std::to_string` use
  `trex::utils::text::number()`, so a tolerance of 1e-9 no longer prints as 0.000000.
- The warnings. The four warnings with "[TRexSelector Warning]", "[TRexDASelector Warning]" and
  "[TRexScreeningSelector Warning]" start with the name of the selector, the warning for a design that is
  not centered under ScalingMode::NONE with `precentered` carries it as well. The warning for design columns
  off the unit L2 norm under ScalingMode::NONE started with "ScalingMode::NONE: " and starts with the name
  of the selector, or with "TRex data normalizer: " from a direct call such as `normalize_design()`. The
  warning for dummy columns without a scale started with "Warning: " and starts with "TRex data
  normalizer: ".
- H2. T-Rex+SPCA reads the design at construction in the centered form in every scaling mode, so its text
  for a constant column pointed a user of ScalingMode::NONE to ScalingMode::NONE. `validate_X()` takes the
  public words of such a caller, and the text closes with "remove it from X (T-Rex+SPCA centers X in every
  scaling mode).".
- Not changed: the nine sites of trex_region_error.hpp rethrow a text of another site, and the texts that
  followed the rules stay word for word, among them the two for a rule CV_*_TIK_SVD that cannot inform, the
  two of the temporary directory and the warning for `lambda2 = 0`. No exception changes its class and no
  check moves.
- R. `.one_based_message()` rewrites "Y(i, j)" as it rewrites "X(i, j)", so the biobank screening reads
  "Y[8, 2] is not finite (NaN or Inf)." there. The texts that R and Python write themselves follow in 6d.
- Tests. New: `ConstructionChecks.ABaseCheckNamesTheSelectorThatWasBuilt` reads nine checks of the base
  under the names of the five selectors that share the base constructor, and the warning for a greedy
  solver and the one for a design off the unit scale under two of them each. The tests of the two composite
  selectors pin their names in front of the base checks, and the test of T-Rex+SPCA pins H2 in the three
  scaling modes on the three surfaces. The expectations that read a text follow on the three surfaces. The
  search by phrase named the C++ ones but for four tests, and the suites named 51 expectations in R and 36
  tests in Python.
- The claims that can run were run through the Python package built from the tree
  (notes/research/harmony_audit/step6/c/probe_6c.py with its output): six base checks under five selector
  names, T-Rex+SPCA with H2 under L2 and NONE, nine texts of the derived selectors and the two warnings. On
  macOS before the round: C++ 897 of 897, R 4,758 and Python 1,387, all without a warning. The inventory on
  the tree finds no selector text without an owner and none with an open end.
- One light agent check on the working tree of the four commits of the day, by notes/plan/rules.md for a
  push in which a check moves (notes/research/step6c_check/, 2026-12-14, 10:04 to 10:18): no major finding
  and two minor ones. The claims hold: no exception changes its class and no condition moves in this
  commit (the ordered throws and warnings of the 26 changed sources are those of 6badb30c), the two loops
  for the first non-finite entry of y end inside y, and the name of a selector is set before its first use.
  Finding 1: the claim on X was the one check of the base that had not taken the name, because its text
  goes to the buffer registry as an argument and the site search did not list it. It is cured above, with
  a test on the three surfaces, by his word ("Stop, cure, restart"). Finding 2: a warning of a run that a
  composite selector builds names the inner selector, so a user of T-Rex+SPCA under ScalingMode::NONE reads
  "TRexGVSSelector: under ScalingMode::NONE, ..." once per component, and the biobank screening shows
  "TRexScreeningSelector: " or "TRexSelector: ". These warnings had no owner before, and the boundary warning
  of a T-Rex+GVS run inside T-Rex+SPCA said "TRexGVSSelector: " already. By his word an inner run keeps its
  own name, and the point is J7 of the list. No error is affected, because both composite selectors check
  at construction under their own name.
- Two finds on the way are cured in the two commits behind this one, by his word of 2026-12-14: the base
  check of `solver_params.lambda2` under the name of a selector whose own `lambda2` may be negative (J6),
  and the group numbers of a control list that R hands on after a change by hand (an addition to J5).
- Round an had started at 10:08 on the tree without the cure of finding 1 and was stopped at 10:21 for it,
  by his word. Round ao ran on the working tree of the four commits of the day and is green on all eight
  steps (2026-12-14, 11:48 to 12:41). Its numbers stand in the entry of the first commit of the day, below.

#### Fix: A setter of a T-solver and the inner solver of a loaded twin speak under the tag

- The three cures of the push check of step 6b (notes/research/step6b_check/FINDINGS.md), the points J2, J3
  and J4 of notes/research/harmony_audit/OPEN_POINTS.md. His word of 2026-12-13: with 6c, in a commit of
  their own before it, both under one round.
- J2. `set_tolerance()` and `set_num_threads()` of a built solver answer under its tag ("TLARS: tol must be
  positive and finite. Got: -1"), where they said "T-solver: ". The two checks behind them,
  `valid_tolerance()` and `resolve_thread_budget()`, take the owner of their text. The three constructors
  that run them pass "T-solver" (`kSharedCheckOwner`), because the tag is not known there, and the setters
  pass `message_tag()`. The overrides of the two augmented solvers do the same, so a twin answers
  "TENETAug: n_threads must be >= 1. Got: 0".
- J3. A loaded augmented solver hands its tag to the inner solver right behind the read of that solver,
  before the migration of a file of the released layout and before the inner `reconnect()`. A refusal of
  that `reconnect()` read "TLASSO: reconnect(): X must have ..." and reads "TENETAug: reconnect(): X must
  have ..." now. It is reached by a file whose inner part does not fit its wrapper part. By his word the
  text of a file of the other C++ standard library stays: the wrapper wraps what the inner solver said
  while it was read ("TENETAug: load(): the inner solver: TLASSO: load(): ...").
- J4, the tests. `TSolverENETQuartet.TheInnerSolverSpeaksUnderTheTagOfItsWrapper` saves both twins before
  their first step, loads them, runs them and repeats its assertions on the loaded ones (the error of the
  inner solver, the printed warning, the record), and it asks both setters of the built and of the loaded
  twins. New: `TSolverENETQuartet.TheInnerSolverOfALoadSpeaksUnderTheTagFromItsFirstCheck` splices the
  wrapper part of a twin on 20 predictors with the inner T-LASSO of a twin on 10 and reads the refusal of
  the inner `reconnect()` under the tag of the wrapper, for both twins. The texts of the two setters are
  pinned in test_tsolvers_initialization.cpp, test-tsolvers.R, test_tsolvers.py and test_binding_surface.py.
- No exception changes its class and no check moves. R NEWS says what the setters and the load answer now.
  The three claims ran through the Python package built from the tree
  (notes/research/harmony_audit/step6/c/probe_6c.py with its output).
- The help of `set_num_threads()` said "a negative value throws" in C++ and "Non-negative integer" in R,
  while 0 is refused as well. Both say "at least 1" now, and that the budget stays as it was. The Python
  text was right. His word of 2026-12-14, after I had reported the line as seen and left alone.
- Round ao on the working tree of the four commits of the day (2026-12-14, 11:48 to 12:41, build_2026-12-14b,
  logs in notes/tools/platform/logs_round_ao_worktree_6badb30c_2026-12-14), green on all eight steps: C++
  898 of 898 on macOS (also under ASan and UBSan, no sanitizer report), Ubuntu arm64 and x86-64, R 4,772 on
  macOS and 4,757 on Ubuntu without a failure, pytest 1,389 on macOS, Ubuntu and the five manylinux wheels,
  R CMD check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Sphinx without a
  warning, the objects of the R package under clang 14 with libc++ and under MinGW-w64, and the stand-in
  for CRAN's clang flavors with FAIL 0 and WARN 0 in its three builds.
- After the round, by his word ("Into the first commit after the round"): the round had counted 15 Doxygen
  warning lines, where the rounds of 2026-12-13 counted 11. The four new ones came from this commit, whose
  `@param owner` of the two checks made Doxygen ask for their first parameter as well. Two `@param` lines
  went into tsolver_base.hpp, comment lines alone. After them on macOS: the C++ build without a compiler
  warning with 898 of 898 tests, the vendor check under three locales, the ruler, and a Doxygen run with
  the 11 older lines, which belong to two constructors of other headers and wait for the next round.

### 2026-12-13

#### Fix: A T-solver speaks under its tag, and a twin in the words of its twin

- Step 6 of notes/plan/harmony_fixes.md, the message texts, the second of four parts (6b): the 96 message
  sites of the T-solvers, with E2 and the part of E1, E3 and E4 that lies there
  (notes/research/harmony_audit/OPEN_POINTS.md). His word of 2026-12-13 on four choices: the owner of a text
  is the tag of the solver, the spelling of three tags stays, the twins say the same text under their own
  tag, and a warning prints with the tag and is recorded without it. Old and new text of every edit are in
  notes/research/harmony_audit/step6/b/REVIEW_6b.md.
- The owner is the tag (E3): "TAFS: rho_afs must be in (0, 1]. Got: 1.5" for "TSolverAFS: rho must be in the
  range (0, 1].". 17 texts named the class and three nothing. Five checks that every solver shares keep
  "T-solver: ": the two size checks and the intercept check of the base constructor, which the two augmented
  constructors repeat, and the checks of the tolerance and of the thread count. They run while the base is
  built, where the tag of the derived class is not known. The two last ones answer so from
  `set_tolerance()` and `set_num_threads()` as well, where it is known (point J2 of the list).
- The twins (E2). TENET, TENETAug, TIENET, TIENETAug and TIKNET refuse a negative `lambda2` in one sentence,
  TIENET and TIENETAug share the texts of their group ids, and the size checks of the two augmented
  constructors read as those of the base constructor. An augmented solver runs an inner T-LASSO or T-LARS,
  whose errors and warnings named the inner solver ("TLASSO: get_beta(): step 9999 out of range"). They
  carry the tag of the wrapper now ("TENETAug: get_beta(): step must be in [0, 9]. Got: 9999"). Two refusals
  inside a load of an augmented solver still name the inner solver, as before (point J3).
- The mechanism behind it, protected in `TSolverBase` and so no part of a public surface: `message_tag()`
  gives the own tag or the one that a wrapper handed over with `hand_over_message_tag()`. Both augmented
  solvers hand their tag to the inner solver after they build it and again after a load, because a saved
  state holds no tag. The inner solver is a reader on a system that the wrapper built, so its constructor
  has nothing to say before the hand-over.
- The warnings. A warning prints as "TLARS: variable 12 is collinear with the active set and was dropped."
  where it printed "[TLARS] [WARNING] Variable 12 collinear; dropped.", and `get_warnings()` returns the
  sentence alone, as before. A path that ends early says so in one sentence that closes with "so the path
  ends here.", where seven solvers said "aborting", two "exiting" and one "terminating". The status lines of
  the regular end under `verbose` had three wordings and have one, and they keep their "[Info]" head.
- The text of a file that does not open stands in the R glue and in the Python binding as well, because
  their load runs in place. Both follow the C++ sentence ("TLASSO: load(): cannot open '<file>' for
  reading.").
- Not changed, by his word: `solver_type_to_string()` returns "TENETAug", "TIENETAug" and
  "TNCGMP_LineSearch" / "TNCGMP_FullyCorrective", where the enumerators read TENET_AUG, TIENET_AUG and
  LINE_SEARCH. The spelling is the new point J1 of the list.
- Tests. New: `TSolverENETQuartet.TheInnerSolverSpeaksUnderTheTagOfItsWrapper` runs the quartet on a design
  with a duplicate predictor, for both inner solvers, and pins the tag of an error and of a printed warning
  and the record without a tag. The expectations that read a text follow on the three surfaces. The suites
  found one C++, three R and four Python expectations beyond the search by phrase, most of them regular
  expressions for the old head "[TLARS] [WARNING]". A warning filter of Python separates its fields by
  colons, so the one filter of the Python tests writes the colon behind the tag as a dot.
- The claims that can run were run through the Python package built from the tree
  (notes/research/harmony_audit/step6/b/probe_6b.py with its output): the four solvers of the quartet under
  both inner solvers, and ten refused calls. On macOS before the round: C++ 895 of 895, R 4,743 and Python
  1,387, all without a warning.
- One agent check on the working tree, by notes/plan/rules.md for a push with a new mechanism
  (notes/research/step6b_check/, 2026-12-13): no major finding and five minor ones. Every `throw` keeps its
  class, no message site was missed, and the hand-over holds after a load on clean states. The check found
  that the first wording of this entry, of R NEWS and of the commit message said "every" text and "seven
  checks", which is corrected above. Its minor findings are the points J2 to J5 of the list. By his word the
  cures of J2, J3 and J4 follow with 6c in a commit of their own, and no test pins the hand-over after a
  load until then.
- Round am on the working tree (2026-12-13, build_2026-12-13d, logs in
  notes/tools/platform/logs_round_am_worktree_8d71b519_2026-12-13) had seven of its eight steps green: C++
  895 of 895 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,743 on macOS and 4,728 on
  Ubuntu with WARN 0, pytest 1,387 without a warning on macOS, Ubuntu and the five manylinux wheels, R CMD
  check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Sphinx without a warning.
  The eighth, the stand-in for CRAN's clang flavors, was red in one check of the tool: it asks whether an
  error of a solver arrives in R with its text and searched for the old sentence of T-AFS, while the
  message arrived whole in the new words. The check reads the new sentence now, and the whole step ran
  again on the export of the same tree: green in its six parts, with WARN 0 in the three builds. By his
  word the round counts with this rerun.

#### Fix: An error of the ML methods, the metrics and the utilities names its owner, its bound and the value

- Step 6 of notes/plan/harmony_fixes.md, the message texts, the first of four parts (6a): the 197 message
  sites of the ML methods, the metrics and the utilities, with E6 and the part of E1, E3, E4 and G7 that lies
  there (notes/research/harmony_audit/OPEN_POINTS.md). The style is his word of 2026-12-09 (Q3), and the cut
  into four commits by area, the form of a number and the sample of the texts are his word of 2026-12-13.
  The rules as forms are in notes/research/harmony_audit/step6/RULES.md, and old and new text of every edit
  in step6/a/REVIEW_6a.md.
- The owner comes first (E3). 45 texts had no prefix: those of `SVD::compute()`, of the data generators, of
  the clustering engines, of `MemoryMappedMatrix` and of the metrics. A policy structure answers by its name
  ("StudentT: "), a factory as "DummyDistribution: student_t(): ", and every engine of the clustering as
  "agglomerative_cluster: ", where four forms stood ("AgglomerativeClustering: ", "agglomerative
  clustering: ", "BlockTiledMatrix: " and none).
- A bound reads `<name> must be <relation>` and ends with `Got:` and the value (E4): "ElasticNet: alpha must
  be in [0, 1]. Got: 1.5" for "ElasticNet: alpha must be in [0,1]", and "n_folds must be >= 2. Got: 1" for
  the bare "n_folds >= 2". A count reads `>= 1` where it said "positive", a real `> 0`.
- One condition has one text (E1): the rows of X against the entries of y ("y must have one entry per row
  of X. Got: 39 entries and 40 rows.", seven wordings before), the degenerate grid anchor of the three
  cross-validation classes, a scaler that is used before its fit (`<name>: <method>() called before
  fit().`), and fewer than two objects in the three clustering engines.
- The five texts of `MemoryMappedMatrix` with "ReadOnly" and "ReadWrite" name the modes READ_ONLY and
  READ_WRITE (E6), and the five texts with a sign beyond ASCII lost it (G7).
- New: `trex::utils::text::number()` in cpp/src/utils/number_text.hpp, the shortest decimal text that reads
  back as the same double, in the classic locale. `std::to_string` prints six decimals, so 1.0000001 read
  "1.000000". It serves the texts alone: its 31 calls stand inside a throw statement, and no result passes
  through it. Six tests pin it, among them a run under a numeric punctuation with a decimal comma.
- A defect of the new function, found by its test before the commit. Round ak (2026-12-13, stopped on his
  word, logs in notes/tools/platform/logs_round_ak_worktree_15bd5e33_2026-12-13_red) was red on both Ubuntu
  blocks in `NumberTextTest.EveryTextReadsBackAsTheSameDouble`: for the largest double the function took the
  text of 15 digits, which reads back as infinity. Such a text lies beyond the largest double, and libstdc++
  answers a failed read of it with the largest double itself, so the comparison of the round trip held.
  libc++ gives infinity, which is why macOS passed. A failed read counts below 1 alone now, where it is an
  underflow to a subnormal number that libc++ reports. The test `TheLargestAndTheSmallestDouble` pins the
  three extreme texts, and the tests ran in the Ubuntu container before the next round, 6 of 6.
- No exception changes its class, and no check moves. The texts with 0-based positions keep their form,
  because `.one_based_message()` of R rewrites them. R repeats two texts of `ml_svd()` itself (the block
  size and the thread count), and both follow.
- Test expectations that read a text: 5 C++ lines, 37 R expectations and 6 Python lines. The suites found
  23 of the R ones and 2 of the Python ones after the search by phrase.
- The claims that can run were run through the Python package built from the tree: 19 refused calls give
  the new texts (notes/research/harmony_audit/step6/a/probe_6a.py). On macOS before the round: C++ 894 of
  894 with the six new tests, R 4,743 and Python 1,387, all without a warning. The R and the Python suite
  ran before the cure of the formatter, which changes no text that they read.
- After 6a the inventory of the message texts (notes/tools/audit/messages/inventory.py) finds in its 197
  sites no text without an owner, none with an open end and none with a sign beyond ASCII, and no C++ text
  says "ReadOnly" or "ReadWrite".
- Round al on the working tree (2026-12-13, build_2026-12-13c, logs in
  notes/tools/platform/logs_round_al_worktree_15bd5e33_2026-12-13) was green on all eight steps: C++ 894 of
  894 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,743 on macOS and 4,728 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,387 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, Sphinx without a warning.

#### Fix: The help texts state the defaults, the rules of a control and what a value means

- Step 5 of notes/plan/harmony_fixes.md, the help texts, second part: the rest of D17, D18, D19, D21 to D23,
  D25 to D27, Q7 and Q11 (b) of notes/research/harmony_audit/OPEN_POINTS.md. 134 text places in 27 files,
  prepared as scripts under notes/research/harmony_audit/step5b/. No behavior changes.
- The rules of a selector stand at its control (D19, his word of 2026-12-13). The Python docstrings said
  what a selector fixes or refuses of the base settings, and the C++ comments and the R help of the six
  controls say it now. T-Rex+DA puts no restriction on a base setting. T-Rex+GVS and T-Rex+SPCA refuse the
  L-loop strategies PERMUTATION and PERMUTATION_SEEDED. T-Rex+Screening pins `max_dummy_multiplier` to 1,
  refuses HCONCAT and SKIPL and does not use `tFDR`, and the biobank screening refuses the same two
  strategies. T-Rex+Tikhonov takes TIKNET alone and refuses the PERMUTATION strategies while
  `cluster_dummies` is on.
- Defaults (D18). 14 C++ comments and 8 Python docstrings state the default of their field: `lambda2`,
  `rho_afs`, `ncgmp_variant`, `tol` and `exch_tie_floor` of the solver parameters, `corr_coef` of T-Rex+DA
  and T-Rex+Screening, the two FDR bounds of the biobank screening, the pilot fields of T-Rex+Tikhonov,
  `dummy_distribution` and `lambda2` of T-Rex+GVS.
- Short texts (D17). `solver_type` of the base control names the three solvers that the plain selector
  refuses, in C++ and Python. The C++ comment of `pilot_statistic` explains its three counts. The Python
  texts of `NCGMPVariant.LINE_SEARCH` and `exch_tie_alpha` follow the C++ comments. R and Python say that a
  saved solver state holds no thread budget and that `load()` leaves the budget as it is, because their
  load runs in place.
- The R control help names a selector by its function (D21), in 12 places and in one form of the `@return`
  line. `trex_control()` returns a list for `trex_selector()`, because a derived selector refuses a base
  list.
- The clustering (D22). R and Python say what each metric computes: EUCLIDEAN is the squared distance of
  two rows, CORRELATION one minus the absolute correlation of centered rows, and the two LSH metrics fit
  data with dense blocks and break the clusters of chain-like data. The Python enumeration speaks of rows.
  The R help names the four columns of the linkage matrix and counts its clusters from 1.
- Missing help (D23), 50 places. R: the 23 `@return Value.` of the two scalers and of `MLRidgeCV`. Python:
  the members of the two scalers, `NormType`, four getters of `PCA`, `SVDResult`, `PCAResult`, `AccessMode`
  and the seven linkage methods.
- The metrics take every index once (D25), on the three surfaces. A repeated index of the selection counts
  once as a true positive and each time as a false positive.
- The lambda of `RidgeCV` and `ElasticNetCV` is on the scale of their grid (D26), on the three surfaces.
  T-Rex+GVS multiplies the pick of its rule by p / 2, and by n - 1 as well under ZSCORE.
- The in-place methods of the R scalers say that every name of the matrix changes (D27). The C++ `select()`
  of the biobank screening no longer claims the form of R and Python (Q7). The two forms of `prior_groups`
  name each other, a list of label vectors in T-Rex+DA and one vector of group numbers in T-Rex+GVS and
  T-Rex+Tikhonov (Q11 (b)).
- The statements are read from the code and not run: the checks of the six selector constructors, the
  initializers of the fields, `get_distance()` of the clustering, the archive of a solver, the conversion of
  T-Rex+GVS (`lambda_cv * p / 2 * scale_adjust`) and the two loops of the metrics. The man pages (22) and
  the stubs (7) are regenerated. On macOS before the round: Python 1,387 and R 4,743, all without a warning.
  The C++ change is in comments alone.
- Round aj on the working tree (2026-12-13, build_2026-12-13a, logs in
  notes/tools/platform/logs_round_aj_worktree_e2e8dc91_2026-12-13) was green on all eight steps: C++ 888 of
  888 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,743 on macOS and 4,728 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,387 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, Sphinx without a warning.

#### Fix: The vendor check gives one answer in every locale

- `R/TRexSelector/tools/bundle_for_cran.sh` built the OBJECTS list of `src/Makevars.in` and
  `src/Makevars.win` with a `sort` in the locale of the calling shell. Under C and C.UTF-8 `tsolver_enet.o`
  stands before `tsolver_enet_aug.o`, and under en_US.UTF-8 and de_DE.UTF-8 behind it, as do the two objects
  of T-IENET. So `--check` called the committed lists stale in a terminal with such a locale, and a rewrite
  there would have reordered them. The sort runs in the C locale now, as the one of the binding sources did
  already.
- Found on 2026-12-13, when the platform round was started from a terminal with another locale and its
  vendor check failed with the vendored sources in sync. The check of the CI and the one of the Ubuntu
  container of the round were green throughout. No list changes, because the committed order is the one of
  the C locale.
- Checked on the tree: `--check` passes under C, C.UTF-8, en_US.UTF-8 and de_DE.UTF-8, and a rewrite under
  de_DE.UTF-8 leaves both lists as they are.
- Round aj on the working tree (2026-12-13, logs in
  notes/tools/platform/logs_round_aj_worktree_e2e8dc91_2026-12-13) was green on all eight steps. It started
  from that terminal, and its two vendor checks on macOS passed, where the start before the fix had shown
  the first one red.

### 2026-12-12

#### Fix: The help texts say what the code does, on C++, R and Python

- Step 5 of notes/plan/harmony_fixes.md, the help texts, first part: D1 to D16, D20, D24 and G6 of
  notes/research/harmony_audit/OPEN_POINTS.md, with the two Python texts of D17 that stand beside them. By
  his word of 2026-12-12 the step has two commits, and the wide bundles follow (the rest of D17, D18, D19,
  D21 to D23, D25 to D27, Q7, Q11 (b)). No behavior changes. One text of the R glue changes: an unknown
  screening method that reaches the glue is named "Unknown screening_method", where it said
  "ScreenTRexMethod".
- Wrong against the code (D1 to D12). The R help of the biobank control called `max_dummy_multiplier` "Not
  used", while the fallback T-Rex selector uses it, and it lacked the note that `use_bootstrap_ci` has no
  effect. `TENET_AUG` is no solver of T-Rex+GVS alone. Of the cross-validation rules of T-Rex+Tikhonov only
  CV_*_IEN_CCD is well-posed for every p and n. `exch_tie_floor` lies in [0, 1) and is clamped. The estimate
  of `corr_coef` for AR1 is the magnitude of the mean lag-1 Yule-Walker autocorrelation, and R names the
  estimator of the 1.x versions. `fit()` of the two R scalers takes a file opened "READ_ONLY". The grid of
  the ridge cross-validation ascends. Ward runs on CORRELATION_LSH_APPROX, the one exception. The biobank
  screening runs once per phenotype and derives the bootstrap variant from the same coefficients, and three
  more texts of its header are corrected. The result of T-Rex+Tikhonov carries four records. Twelve stale
  statements are corrected (D11), and the comments name the enumerators by their names of today (D12).
- Uneven between the surfaces. T-Rex+GVS, T-Rex+SPCA and T-Rex+Tikhonov read `lambda2` and
  `tenet_aug_use_lars` of their own control, which the nested fields say now (D13). The warning of
  `lambda2 = 0` stands in the R and Python help as well (D14), and so does the refusal of the median and the
  centroid linkage (D15). `tsolver_options(lambda2)` of R names the five solvers that read it (D16). The GVS
  texts state the range of `corr_max` (D20), and the Python texts of `lambda2_method` and `cv_seed` say what
  C++ says (D17). The screening texts drop "(L = p)", because L is the multiplier of the dummies everywhere
  else (D24).
- The guides (G6, his word). The cell of the solver option `verbose` on page 9 of the three guides reads
  "print the header of the run". A verbose T-solver prints one header block at construction and nothing
  during `execute_step()`.
- By his word not in step 5: the five messages of `MemoryMappedMatrix` with "ReadOnly" and "ReadWrite" go
  with the message texts of step 6 (E6), and the internal names of the R glue are a step of their own after
  the release (I4).
- The claims that can run were run on the tree: `fit()` of both R scalers on a file opened "READ_ONLY", the
  ascending grid of `ml_ridge_cv()`, the refusal of "MEDIAN", "CENTROID" and "WARD" by the GVS selector, the
  range check of `corr_max`, the header block of a verbose T-solver, and `dummy_clusters` of the Python
  result. The man pages and the stubs are regenerated.
  C++ 888, Python 1,387, R 4,743, all without a warning.
- Round ai on the working tree (2026-12-12, build_2026-12-12h, logs in
  notes/tools/platform/logs_round_ai_worktree_b0daaee3_2026-12-12) was green on all eight steps: C++ 888 of
  888 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,743 on macOS and 4,728 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,387 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, Sphinx without a warning.

#### Fix: A memory-mapped matrix reads by a NumPy integer again, no pickle protocol ends the process

- The fix of the push check of step 4. One agent checked the four commits of step 4 and the tree of 4c-3
  (read only, record in notes/research/step4_check/). 16 of its 21 points held as stated, and it found three
  major and six minor points. The three major ones were run again on the tree and on the released packages.
  His word of 2026-12-12 on each finding is in notes/research/step4_check/FINDINGS.md.
- Finding 3, the index of a memory-mapped matrix. The read by slices of step 4c-3 took a Python `int` alone,
  so `m[np.int64(1), 2]` and `m[np.argmax(v), 0]` raised TypeError, where 1.0.3 read every integer type.
  `is_mmap_index()` and `mmap_index_value()` of utils_bindings.hpp take what `__index__` gives, for the
  element and for an integer beside a slice. An integer beyond the range of an index raises IndexError,
  where it raised RuntimeError.
- Finding 2, the pickle protocols. pybind11 builds a bound object by the route of protocol 2 and higher. For
  the protocols 0 and 1 Python calls the base type of the extension, which ended the process with an uncaught
  exception, for every bound class and in the released wheels as well. The new module `_pickling.py`
  registers a reduction for every bound class in `copyreg`, where `pickle` and `copy` look first, and the
  reduction takes the route of protocol 2. The 14 result classes and the enumerations pickle under every
  protocol, and a class without pickling raises TypeError under every protocol. The classes and their stubs
  stay as they are.
- Finding 1, the controls of a power rule. Since step 4b the two power rules run without the GIL, and they
  read `knee_tolerance` of the rule control behind the last probe, so a second thread that wrote the control
  during the run changed the pick. The bindings copy both controls while they hold the GIL, release it behind
  the copies and move the copy of the selector control into the library, so the number of copies stays.
- Finding 6, the record of step 4c-1. R refuses a string of digits and a logical at a count and at an index
  since `.whole_number()` took the place of `as.integer()`. The refusal stays (his word), and R NEWS and the
  entry of step 4c-1 name it now.
- Finding 4, the record of step 4c-3. Its first sentence said that no binding converts a design.
  `normalize_design()` returns copies and takes any memory order, as the copying scaler methods do. The
  entry names the selectors and the ML methods now, and the function beside the scaler methods.
- On the list, not in this commit (notes/research/harmony_audit/OPEN_POINTS.md): a design without columns
  ends three ML fits (finding 5), an id of a linkage matrix that is no whole number meets an unchecked cast
  (finding 7), the help of the in-place scaler methods of R does not name a second name of the matrix
  (finding 8, with the help texts) and four small points of finding 9. All but the last are older than the
  range.
- Tests. Python: the reads by NumPy integers and by an object with `__index__`, the integer beyond the
  range, every pickle protocol for a result, an enumeration and a control in a process of its own, and a
  power rule whose controls a second thread writes during the run.
  C++ 888, Python 1,387, R 4,743, all without a warning.
- Round ah on the working tree (2026-12-12, build_2026-12-12g, logs in
  notes/tools/platform/logs_round_ah_worktree_e044ba8c_2026-12-12) was green on all eight steps: C++ 888 of
  888 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,743 on macOS and 4,728 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,387 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, Sphinx without a warning.

#### Fix: Python takes a design as it is and refuses an array it would have to copy

- Step 4c-3 of notes/plan/harmony_fixes.md, the Python surface: Q1, C23 and C30 of
  notes/research/harmony_audit/OPEN_POINTS.md, with the positions of the R scalers and one sentence of the
  C++ guide. His word of 2026-12-09 on Q1 and of 2026-12-12 on the rest is in
  notes/research/harmony_audit/STEP4_STATE.md.
- The selectors and the ML methods take a design as it is (Q1). pybind11 copies a C-ordered or a
  non-float64 array for an `Eigen::Ref<const Eigen::MatrixXd>` argument on every call, and the selector
  wrappers of the package called `np.asfortranarray()`. The new argument type `ConstDesign` of
  design_views.hpp takes a float64 array
  in Fortran order as it is and raises TypeError for another array, with one text that names
  `np.asfortranarray(X, dtype=np.float64)` (`design_refusal()`). The eleven matrix arguments of the ML
  methods use it: `fit()` of the two scalers, of RidgeCV, ElasticNet and ElasticNetCV, `fit_grid()` and
  `predict()` of ElasticNet, `SVD.compute()`, `PCA.transform()`, `Ridge.solve()` and
  `agglomerative_cluster()`. The seven selectors and the two power rules call `_core._require_design()` in
  place of the conversion, so `selector.X` is the array of the caller. The printed type of the arguments in
  docstrings and stubs is the one that pybind11 gives an `Eigen::Ref` that is not converted. The copying
  methods of the scalers (`transform()`, `fit_transform()`, `inverse_transform()`) and `normalize_design()`
  return copies and keep any memory order. The T-solvers and `PCA.fit()` refused such an array before and
  keep the text of pybind11 until the message texts of step 6 (E5 of OPEN_POINTS.md).
- Two consequences in user code. `X.copy()` of NumPy gives a C-ordered array, so a copy that serves as a
  design is `X.copy(order="F")`. A design that was passed in C order stayed untouched, because the selector
  worked on a converted copy. On the array itself the selector standardizes in place and writes back up to
  rounding, as the guide says. The test of the Tikhonov power rule compared the design before and after the
  call exactly and had passed through that copy alone, so it reads 1e-12 now, as the other restore tests.
- The import (C23). `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` in place of the assignment, so a
  value of the user stays. OPENMP.md names the line and its reason.
- The small points (C30). `cut_tree()` and `cut_tree_by_height()` return an integer array (`numpy.intp`),
  one label per object, where they returned a list. `get_dropped_indices()` of the scalers stays a list, as
  on the T-solvers and as `selected_indices` of a result. The fields of `SVDResult` and `PCAResult` are
  read-only, as those of the other result classes. `MemoryMappedMatrix.__getitem__` reads by negative
  indices and by slices of step 1: two ints give an element, and an index with a slice gives a copy of the
  block as a two-dimensional array, the shape that a block assignment takes. `mmap_index_range()` serves the
  read and the write. `ml_methods.clustering.hierarchical` exports `DistanceMetric`.
- R. `$get_dropped_indices()` of `ml_zscore_scaler()` and `ml_lp_norm_scaler()` returns an integer vector, as
  the T-solvers do (his word of 2026-12-12, after C9 of step 4b).
- The guides. The README of the Python package and the pages 1, 5, 6, 7 and 8 of the Python guide build
  their designs with `np.asfortranarray()`. Page 3 and page 12 said that a selector converts an array of
  another layout or type. They say that it refuses such an array now, and the cell of page 12 shows the
  refusal. The C++ guide page 10 names `agglomerative_cluster()`, `cut_tree()` and `cut_tree_by_height()` in
  one sentence (his word).
- Tests. Python: the new file tests/test_design_arguments.py runs the nine selector entries and the eleven
  ML arguments against four arrays that need a copy (C order, float32, int64, a strided view) and pins the
  one text, the shared design of a selector, the refusal of a list and the copying scaler methods. More
  tests cover the import in a subprocess with the variable unset and set, the labels as arrays, the
  read-only fields, the reads by negative indices and slices, and the export of the metric. The fixtures
  and the designs of the tests are in Fortran order, in nine files. R: the integer positions.
  C++ 888, Python 1,385, R 4,743, all without a warning.
- Round ag on the working tree (2026-12-12, build_2026-12-12f, logs in
  notes/tools/platform/logs_round_ag_worktree_f9d101ae_2026-12-12) was green on all eight steps: C++ 888 of
  888 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,743 on macOS and 4,728 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,385 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, Sphinx without a warning.

#### Fix: The ML methods and the utilities agree in C++, R and Python, the library tells its version

- Step 4c-2 of notes/plan/harmony_fixes.md, the ML methods and the utilities: C18 to C22, C25 to C29, H1, H4
  and Q12 of notes/research/harmony_audit/OPEN_POINTS.md. His word of 2026-12-12 on each of them is in
  notes/research/harmony_audit/STEP4_STATE.md.
- The scalers (H1, C19, C21). `get_centers()`, `get_scales()` and `get_dropped_indices()` of the C++ scalers
  throw std::logic_error before `fit()` ("ZScoreScaler: get_centers() called before fit().",
  `require_fitted()` in data_transformer.hpp), where they returned empty vectors. The bindings call them, so
  R and Python follow. The in-place methods of the R scalers write into their argument alone:
  `.require_inplace_matrix()` stops for an input that is no matrix in double storage, where R scaled a
  coerced copy and left the object of the caller unscaled. `fit_transform_inplace()` returns the scaler
  invisibly and the other two return `NULL` invisibly, as C++ and Python do. The three rules for a constant
  column (the scalers, the PCA, the ridge cross-validation) are written into the class help on the three
  surfaces. Their unification stays on the open list.
- The model selection classes (C26, C27). RidgeCV, ElasticNet and ElasticNetCV have one constructor,
  `explicit Class(bool low_memory = false, int n_threads = ...)`, so `RidgeCV(n_threads=4)` runs in Python as
  `ml_ridge_cv(n_threads = 4)` did in R. Their `fit()` (both overloads and `fit_grid()` of ElasticNet)
  returns `*this`, as the bindings and the scalers do.
- The clustering (C18, C20, C28, C29). `agglomerative_cluster()` checks its data in the coordinates of the
  caller (`detail::check_objects()`): a row is an object, so one row is refused by the count of the rows,
  and the first entry that is not finite in the order of the rows is named as `data(i, j)`. The engines
  cluster columns and named the transposed position, counted from 0 in R as well. R raises the position by
  one (`.r_positions()` around both glue calls). C++ gains `cut_tree()` and `cut_tree_by_height()` for a
  linkage matrix beside `agglomerative_cluster()`, the bindings call them, and the cut by height is bound
  as `ml_cut_tree_by_height()` in R and `cut_tree_by_height()` in Python. R refuses
  `use_memory_mapping = FALSE` for a memory-mapped input with the text of Python, and the default counts as
  `TRUE` there. The template entry `AgglomerativeClustering::cluster()` and the constructors of
  BlockTiledMatrixPolicy and ProjectedGeometricUpdatePolicy are quiet by default (`verbose = false`), as
  `agglomerative_cluster()` and the bindings are. Every caller of the library passes `verbose` itself.
- The warnings in R (H4). The warning for dummy columns without a scale says that its column counts from 0
  ("the first is column 1 (0-based)."). The R glue passes each warning of the library through
  `.one_based_message()`, as an error is, so R names the column from 1.
- The temporary directory (Q12, C22). One store and one checked setter: `trex::utils::detail::set_temp_dir()`
  checks the directory and writes the store. `TempDirManager::set_custom_temp_dir()` calls it and keeps no
  store of its own, and `base_dir()` reads the one store. `trex::utils::set_global_temp_dir()` of 1.0.3 is
  `[[deprecated]]` for one release, calls it too and so checks its directory now (one row in MIGRATION.md).
  R and Python get the getter, `trex_get_temp_dir()` and `utils.get_temp_dir()`. `trex_set_temp_dir("")`
  stops, because the library reads the empty string as the default of the system, which is not the default
  of the R package.
- The version of the library (C25). The number stands in the new header cpp/src/utils/version.hpp alone, as
  three macros. cpp/CMakeLists.txt reads them for the version of the project, the header is vendored into
  the R package and compiled into the wheel, and `trex::utils::library_version()`, `trex_library_version()`
  and `utils.library_version()` return "1.0.3" until the release is prepared.
- Tests. C++: the getters before `fit()`, the one store behind both setters, the version against the CMake
  project, the constructors and the chaining, the cuts of a linkage matrix, the coordinates of the two
  refusals for a matrix in memory and a memory-mapped one, the quiet template entry. R and Python: the same
  points on their surfaces, the in-place methods of R with their returns and refusals, the getter of the
  directory, and a run with two rows and Rademacher dummies whose warning counts from 1 in R and says
  "(0-based)" in Python. 18 R expectations that kept the return value of an in-place method read the
  argument now. The claims on 2.0.3 are run
  (notes/research/harmony_audit/probes/step4c2_claims_2_0_3.R). `trex_set_temp_dir()` and the warning text
  are new in 2.1.0, so the refusal of the empty string and the count from 1 change no released behavior.
  C++ 888, Python 1,353, R 4,743, all without a warning.
- Round af on the working tree (2026-12-12, build_2026-12-12e, logs in
  notes/tools/platform/logs_round_af_worktree_d7c3054b_2026-12-12) was green on all eight steps: C++ 888 of
  888 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,743 on macOS and 4,728 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,353 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, Sphinx without a warning.

#### Fix: R refuses a fractional count, takes an option in any case and lets the library speak

- Step 4c-1 of notes/plan/harmony_fixes.md, the options and the arguments: C14 to C17 of
  notes/research/harmony_audit/OPEN_POINTS.md with H5 and Q2. His word of 2026-12-12 on C15 and C16 and on
  the cut of step 4c into three commits is in notes/research/harmony_audit/STEP4_STATE.md.
- A count with a fraction (C15). R cut it off through `as.integer()` at 39 places and in the glue, where
  Python refuses a float. `.whole_number()` in R/utils.R takes their place, and `checked_count()`,
  `checked_seed()`, `checked_whole()` and `checked_indices()` of rcpp_checked_numbers.h refuse a fraction.
  `.whole_number()` asks for a number, so a string of digits and a logical stop as well, which `as.integer()`
  had read: `cv_n_folds = "5"` and `cv_n_folds = TRUE` ran as 5 and 1 in 2.0.3.
  The nine metric functions and the five Kahan setters hand their numbers to the glue as they are. The
  index arguments of `[` of a memory-mapped matrix keep the rule of R.
- Option strings (C14). One helper, `trex_r::option_upper()` in the new rcpp_option_strings.h, reads the 12
  option strings of the selector glue and those of `tsolver_options()`, so a list field that was set by hand
  takes any case, as the functions do. `trex_gvs_control()` compares the solver of the IEN track in upper
  case: "tenet" failed there while "TENET" ran. That "TENET" stands for "TIENET" on that track is the rule of
  C++ (trex_gvs.cpp), so R remaps nothing. `trex_normalize_design()` uses `.match_enum()` in place of
  `match.arg()`, which took a prefix and no other case.
- The library speaks (C16, H5). Every value that R checked in front of a check of the library reaches the
  library, shown by probes on the glue: the sizes of y, the range of M, `lambda >= 0`, `n_threads >= 1`,
  `n_clusters`, the Euclidean linkages. R keeps the checks of type. `.match_linkage()` takes each of the
  seven linkages of the library, and the selector refuses the ones it cannot use where it reads the linkage.
  The pilot options and `n_blocks` are checked by the library when the run reads them. The range of
  `lambda2_ridge_loadings` moved from `trex_spca_control()` into the C++ constructor of TRexSPCASelector, so
  the three surfaces refuse a negative value in both modes. R holds the settings of `ml_svd()` until
  `compute()`, so it raises the two refusals of the C++ constructor itself, with the text and the class of
  the library (`.library_error()`), as the three getters of `ml_pca()` before `fit()` do now. `.flag()`
  serves the constructors and the setters of `low_memory` alike.
- The dummy distribution (C17). `trex_dummy_distribution()` stops on a parameter that its type does not
  read. The table of the parameters follows the factories of C++.
- The defaults (Q2). The literal defaults of R stay. The new glue function
  `trex_control_default_differences()` parses a control list as its selector does and names every field
  that differs from a default constructed C++ control. The eight control functions give no difference.
- Tests. R: the refusal of a fraction in 24 calls of every function family, the option strings in the
  functions and in a list set by hand, the text and the class of the library for 13 ML calls, the linkage,
  `n_blocks`, the pilot options and `lambda2_ridge_loadings` at the selector, the dummy distribution, the
  defaults of the eight controls. 20 expectations of seven files read a text of the library now. C++ and
  Python: the range of `lambda2_ridge_loadings` in both modes. The claims on 2.0.3 are run
  (notes/research/harmony_audit/probes/step4c1_claims_2_0_3.R). The refusal of WARD by the control was new in
  2.1.0, so its move to the selector changes no released behavior.
  C++ 881, Python 1,344, R 4,653, all without a warning.
- Round ae on the working tree (2026-12-12, build_2026-12-12d, logs in
  notes/tools/platform/logs_round_ae_worktree_31e6f9ab_2026-12-12) was green on all eight steps: C++ 881 of
  881 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,653 on macOS and 4,638 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,344 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, Sphinx without a warning.

#### Fix: The selectors and their results agree in C++, R and Python, a Python result prints and pickles

- Step 4b of notes/plan/harmony_fixes.md, the selectors and their results: the points C6 to C11 of
  notes/research/harmony_audit/OPEN_POINTS.md with Q9 and Q10. His word of 2026-12-12 on the six open choices
  and on the state query is in notes/research/harmony_audit/STEP4_STATE.md. C12 (`estimated_FDR` of the
  biobank result) and C13 (accessors on one surface) are settled without a change by his word.
- `selected_indices` in a result (Q9). `TRexResult` and its four derived results hold the indices of the
  selected variables beside the 0/1 vector `selected_var`, counted from 0 in C++ and Python and from 1 in R.
  The free function `selected_indices_of()` in trex.hpp builds the list, `store_results()` and `get_result()`
  of the base fill it, and every place that writes the selection of a result writes the list with it.
- The seed of a component of T-Rex+SPCA (Q10). Component m (0-based) runs its T-Rex+GVS selection with
  `seed + m`, wrapped to a non-negative int, through `component_seed()`, as `phenotype_seed()` of the biobank
  screening does. Before, a hash that no binding gave derived it, so a component could not be repeated alone
  in R and Python. A seeded run draws other dummies than in 2.0.3 and 1.0.3.
- "Not set" and "not used" (C11). `lambda2_used` of T-Rex+GVS is -1 before a run, as for T-Rex+Tikhonov. It
  was 0, which a user can supply. `corr_coef_used` of T-Rex+DA is 0 before a run and for BT, NN and prior
  groups, as for TREX of T-Rex+Screening. It was the value of the control, -2 by default.
- `can_select()` (C10, his word on the form). The seven selectors tell whether `select()` can still run:
  false after a run, also a failed one, after `restore()` gave X back and after `run_pilot_only()`. C++
  reads its two flags, and R and Python bind it. The R print read `T_stop == 0` and said "Not run yet" for a
  selector that can no longer run. It reads `can_select()` now and says so.
- The shapes and types of R (C8, C9). `avg_beta` and `dummy_betas` of T-Rex+Screening are plain vectors, as
  in C++ and Python, where 2.0.3 gave one-column matrices. The 14 count elements of the records are integers
  (the pilot record and its pick, `counts` of a power rule and `T_stop` of its probes, `phenotype_index`),
  where 2.0.3 gave doubles. `dummy_tag` is at most 2^30 and fits.
- Python releases the GIL (C6) on `select()` of T-Rex+SPCA and on the two power rules, as on the six other
  selectors. Their bodies touch no Python object, and the bridge of the warnings takes the GIL itself.
- Python prints and pickles (C7). The seven selectors print their class, the size of the data, the target
  and after a run the selection and the stopping times, in the lines of the R print with indices from 0. The
  14 result and record classes print their class and one line per field, in the order of the C++ structure
  (_printing.py, installed before the old names, so an old field name is no field). The same 14 classes
  pickle: the state is the tuple of the fields, built from the member pointers that the binding lists
  (pickle_support.hpp, `pickle_of()`), with copies, so a result comes back from a worker process.
- Tests. C++: the index list on every path that sets a selection, the two "not set" values with the four DA
  methods, the seed of a component and its first component. R: the record with `selected_indices`, the three
  states of the print with `can_select()` for the seven selectors, the two vectors, the integer counts, the
  values of C11, the seed of T-Rex+SPCA. Seven expectations that pinned a double count pin an integer. Python:
  the same, the round trip of each of the 14 classes through pickle and copy field by field, their print,
  and the GIL by a second thread that runs only if the call gives the GIL up. That test fails on the wheel of
  610d0f23 for T-Rex+SPCA and the GVS rule, and for the Tikhonov rule once its control is built in front of
  the call. The claims on 2.0.3 are run (notes/research/harmony_audit/probes/step4b_claims_2_0_3.R). The
  print of a selector and `get_result()` are new in 2.1.0, so C10 and Q9 change no released behavior of R.
  C++ 880, Python 1,340, R 4,522, all without a warning.
- Round ad on the working tree (2026-12-12, build_2026-12-12c, logs in
  notes/tools/platform/logs_round_ad_worktree_610d0f23_2026-12-12) was green on all eight steps: C++ 880 of
  880 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,522 on macOS and 4,507 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,340 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, Sphinx without a warning. Its guide step drew Figure 2 of the T-Rex+SPCA page of
  the C++ guide again (trex_spca_loadings.png), because a seeded run draws other dummies now. No build and
  no test reads the figure. The R count of test-trex_spca.R depends on the active sets, so it moved by
  another number on libstdc++ (115 for 118 on Ubuntu) than on libc++.

#### Fix: The T-solvers have one surface in C++, R and Python, Python keeps a timeout inside write()

- Step 4a of notes/plan/harmony_fixes.md, the T-solver bindings: the points C1 to C5 of
  notes/research/harmony_audit/OPEN_POINTS.md, with G2 and G12 to G15 of the double check of 95830fb8. His
  word of 2026-12-11 on every open choice is in notes/research/harmony_audit/STEP4_STATE.md.
- `execute_step()` (C1). The default of `T_stop` is 0 on the three surfaces, the full path. R had -1 and its
  glue turned every negative value into the largest count, which runs the same path: no solver treats a
  count that is never reached differently from 0 (read in the sixteen solvers and in `prune_tied_dummies()`).
  For one release a negative value still computes the full path in R, with a deprecation warning. A missing
  value is no count and is refused by the glue, where 2.0.3 computed the full path. The Python docstring
  offered "0 or -1", while -1 was a TypeError, in 1.0.3 as well, and it names 0 alone now. The C++ text of the
  parameter says what 0 does.
- The Tikhonov matrix of the Python T-solver (C2). `TSolverTIKNET` takes a scipy.sparse matrix or a dense
  array, as `TRexTikhonovControl.tikhonov_K` does, and `get_tikhonov_K()` returns a `scipy.sparse.csc_matrix`.
  Up to 1.0.3 the solver took a dense array alone, so it refused what `gamma_to_K()` and
  `build_group_centering_K()` return, and the getter returned a dense array. The return type changes.
- The group numbers of the R solvers (C3). `tsolver_ienet()` and `tsolver_ienet_aug()` check `groups` with
  the function of the selectors, in the terms of R. In 2.0.3 groups counted from 0 stopped with "groups must
  be 0-based non-negative ids", a missing group 2 with "id 1 is missing", and a fraction was cut off.
- The getters (C4). R and Python bind `get_num_removals()` and `get_cycling_ratio()` for T-IENET and
  T-TIKNET, which remove variables as T-LASSO does. They bind `get_kahan_refresh_interval()` and
  `set_kahan_refresh_interval()` for T-LASSO, T-Stagewise, T-IENET and T-TIKNET, the solvers whose steps
  read the interval beside T-LARS (`update_correlations()` of TSolverLARS, which T-LASSO and T-Stagewise
  call, and the refreshes of T-IENET and T-TIKNET). `get_lambda2()` is new on TSolverENET and TSolverENETAug
  on the three surfaces. A new Python method has no old name (`NEW_METHODS` of _aliases.py). The R help of
  the cycling ratio said "removals / total steps" and says "removals / additions" now, as C++ does.
- The texts of `save()` and `load()` in R (C5, G2). The glue wrote the archive itself. It calls `save()` of
  the solver now, which opens the file, writes the archive and prints its line under `verbose`. So R gives
  the text of the library, "TLASSO: save(): Cannot open '<file>'", and a verbose solver prints
  "[Info] [TLASSO] saved to '<file>'", where 2.0.3 gave "tsolver_save: Cannot open file for saving." and no
  line. `load()` names the solver and the file in the same form. Both errors are std::runtime_error. The
  refusal of a writer by `load()` starts with "TLASSO: load() of '<file>': " in R and in Python and is a
  std::logic_error in R as well, where the glue raised a plain error.
- The exception of a signal handler in Python (G12 to G15, library_warnings.hpp and tsolver_bindings.hpp).
  - G12: a handler that runs inside `write()` and raises an `Exception`, the TimeoutError of a timeout by
    SIGALRM for example, lost it, because the receiver took it for a failing write. The receiver reads the
    traceback now, and a frame of a handler that the signal module has installed (a function, a bound method,
    a partial, an object with `__call__`) means that the exception is kept. A failing write of the same class
    still drops its line. A handler without Python code leaves no frame and is not recognized.
  - G15: a KeyboardInterrupt that comes behind a kept exception of another class takes its place, and the
    earlier one is its `__context__` with its traceback. Any other later exception is dropped as before.
  - G13: the whole body of `load()` runs inside the bridge, so an exception kept at the line of the copy
    that `load()` checks first ends this call, also when the call refuses.
  - G14: `reconnect()` hands the new views to its wrapper inside the bridge, so an exception kept at its line
    leaves the solver and the wrapper on the same arrays, and a later `load()` keeps the solver there.
- Three readings of my own, told to him with the commit message. A missing `T_stop` is refused in R, by the
  rule of step 2 for a count. The refusal of a writer got the solver and the file in Python as well, so the
  two surfaces give one text. T-ENET-Aug and T-IENET-Aug run an inner solver in whose steps the interval
  acts too, and they have no setter on any surface, C++ included, so the pair is not bound for them.
- Tests. C++: the two elastic nets report their lambda2. R: the default and the path of `T_stop = 0`, the
  refusal of a missing value, the deprecation of a negative one with its path, the group numbers of both
  informed elastic nets, the counters against the negative actions of the path, the Kahan pair on five
  solvers and its absence on three, lambda2, the texts and classes of `save()` and `load()`, and the line of
  a verbose `save()`. Python: the same for the surface, the five forms of K and the output of a builder,
  and for the signals a timeout inside `write()` by four kinds of handler, the interrupt behind a kept
  timeout with its context, a refused `load()` and `reconnect()` with an interrupt at their line. The new
  Python tests fail on the wheel of 6d454e31, all of them. The claims on the released packages are run on R
  2.0.3 and on Python 1.0.1 of the conda environment, and read at the tag v1.0.3
  (notes/research/harmony_audit/probes/step4a_claims_2_0_3.R and step4a_claims_py_released.py). C++ 876,
  Python 1,292, R 4,426, all without a warning.
- Round ac on the working tree (2026-12-12, build_2026-12-12b, logs in
  notes/tools/platform/logs_round_ac_worktree_6d454e31_2026-12-12) was green on all eight steps: C++ 876 of
  876 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,426 on macOS and 4,417 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,292 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, Sphinx without a warning.

#### Fix: A reworded R error keeps its C++ class, the R metric functions check their indices

- The push check of 71ed2167..db6039b9 (the steps 2, 3a, 3b and 3c) by one agent, read only
  (notes/research/step3_check/: BRIEF.md and check.md with its probes). 25 of its 31 points are as stated: the
  constructor hook of step 3b is defined behavior and stores what the code before stored, every selector
  selects as before, every new refusal has its record, and the 61 class changes of step 3c are the reviewed
  ones. It found one major flaw and eight minor points. His word on each (2026-12-11, by dialog) is below.
- The major flaw, a sentence of R NEWS and of this file. They said that the condition of an error of the
  C++ library carries the C++ class. An error whose positions R rewrites, a non-finite entry or a constant
  column of X for example, was raised again as a plain error, in 2.0.3 as well, so a handler for
  "std::invalid_argument" passed it by. His word: keep the class. `.r_positions()` raises the reworded text
  with the classes of the error it caught and without a call. Confirmed by a run of my own on the tree and
  on 2.0.3 (notes/research/step3_check/verify/).
- The metric functions of R (finding 7, older than the range and in 2.0.3). The nine functions that take
  index vectors handed them to the glue as `std::vector<std::size_t>`, and Rcpp converted each number with
  a cast from double, which C++ leaves undefined for a negative value and for NA, the conversion that step 2
  closed for the counts and the seeds. On an Apple silicon Mac such an index was read as 0:
  `metric_true_positives(c(NA, -5), 0)` returned 1. The glue takes the vectors as numbers now and converts
  them through `checked_indices()` of rcpp_checked_numbers.h, one statement per argument, so the order of
  two refusals does not depend on the compiler. His word: in this commit, not with step 4.
- Three texts of the range. The entry of step 3b said "The order of two errors stays": it holds for a field
  of the base control, and a design error comes behind a wrong derived option now (finding 1, corrected
  there). R NEWS named four counts for a claim on 2.0.3 that holds for `K` and `hc_grid_length`, the two
  others are stopped by the control function first, and `mem_create()` is new and has no 2.0.3 (finding 6).
  Two comments of the binding sources named the class of before step 3c (finding 4).
- Listed in notes/research/harmony_audit/OPEN_POINTS.md, group H: the getters of the two scalers before
  fit(), which his rule of step 3a covers (with step 4), the text of T-Rex+SPCA for a constant column under
  NONE, the text for a K of 2^31 or more, and the column of the dummy warning that R shows from 0.
- Tests. R: a reworded error has the classes of the library, its text in the positions of R and no call,
  and a handler for the class takes it, for the base selector, T-Rex+GVS and the biobank screening. Each of
  the nine metric functions refuses a missing and a negative index in either argument with the argument
  and the position in the text, stops at the first of two wrong arguments, and takes 0 and an empty vector
  as before.
- Round ab on the working tree (2026-12-12, build_2026-12-12a, logs in
  notes/tools/platform/logs_round_ab_worktree_db6039b9_2026-12-12) was green on all eight steps: C++ 875 of
  875 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,335 on macOS and 4,326 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,266 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, Sphinx without a warning.

### 2026-12-11

#### Fix: One exception class per kind of failure

- Step 3c of notes/plan/harmony_fixes.md (Q8). His table of 2026-12-09: std::invalid_argument for an
  argument, std::out_of_range for an index, std::logic_error for a wrong state and an internal branch,
  std::runtime_error for data and files, and R errors from C++ show no internal call. The review of the 422
  throw sites of cpp/src is notes/research/harmony_audit/step3c/REVIEW.md, with the tools under
  notes/tools/audit/exceptions/ (the inventory, the list of the changes and their rewrite).
- 61 sites change their class. Wrong state, to std::logic_error (21): a getter or a transform of PCA and
  of the two internal CV classes before fit(), a selector that has run or gave X back, a solver without a
  path or without its matrices, the dummy generator and the runner before their setup. A call that the mode
  or the form of the object forbids, to std::logic_error (8): a writable view of a memory-mapped matrix
  opened ReadOnly, a closed matrix, X held by another live selector, the entry of the other form of the
  biobank screening, `run_pilot_only()` without the pilot rule. Internal branch, to std::logic_error (16):
  the `default:` of a switch that construction has ruled out, and the solver refusals of the dispatch, which
  no selector reaches since step 3b. Index, to std::out_of_range (6): the step of `get_beta()`, a preset
  dropped column, a support index of `ols_refit()`, the map index of the memory-mapped dummies. Data, to
  std::runtime_error (3): "structurally uninformative on this design" of T-Rex+GVS and T-Rex+Tikhonov and
  the nearest-neighbor cycle of the clustering. A matrix of the call that does not fit the solver or its
  archive, to std::invalid_argument (7): `load()` and `reconnect()` with X or D of other sizes or buffers.
- His word of 2026-12-11 on four readings: the matrices of `load()` and `reconnect()` are arguments, the
  eight calls against the mode or the form are a wrong state, the checks of the input data at entry (a
  non-finite X or y, a constant column, a K that is not PSD) keep std::invalid_argument, and R gets a test
  and the compile flag. Files and failures inside a fit stay std::runtime_error, and std::overflow_error of
  the size check stays. The nine sites of VD and SD wait for step 7.
- After the change: 279 std::invalid_argument, 65 std::logic_error, 57 std::runtime_error, 12
  std::out_of_range. The carrier of an error out of a parallel region keeps all four classes.
- What a user sees. Python: ValueError for an argument, IndexError for an index, RuntimeError for a state,
  the data and a file. Visible are `reconnect()` and `load()` with other matrices (RuntimeError to
  ValueError), the step of `get_beta()` (ValueError to IndexError), and `run_pilot_only()` without the pilot
  rule and the uninformative rule (ValueError to RuntimeError). The in-place `load()` of the Python binding
  into a writer on other data throws std::logic_error. R: the class of the condition names the C++ class.
- R and the call. An error from C++ carried no call already, in the tree and in 2.0.3 (run): Rcpp 1.1.2
  asks `sys.calls()` in the global environment, which answers NULL. The audit had read the opposite from
  the header. `-DRCPP_DEFAULT_INCLUDE_CALL=false` in Makevars.in and Makevars.win, from the template of
  bundle_for_cran.sh, makes it hold whatever a later Rcpp does.
- Texts. The `@throws` lines of the headers, three docstrings of Python and the stubs follow. Page 12 of
  the C++ guide and three `catch` clauses of its examples name std::logic_error. The Python and R guides
  name RuntimeError and no class.
- Tests. test_exception_classes.cpp (5 tests), test_exception_types.py (5) and test-exception_classes.R pin
  one class per kind, with a comparison of the exact class in C++, and the R file pins the missing call for
  a throw of the library, a stop() of the glue, a function outside the bridge of the warnings and a
  reworded text. 63 statements of 14 C++ test files and 5 of two Python test files (9 test cases) named the
  old class and name the new one. No R test named a class. The claims of R NEWS are run on the released 2.0.3
  (notes/research/harmony_audit/probes/step3c_claims_2_0_3.R). C++ 875, Python 1,266, R 4,272, all
  without a warning.
- Round aa on the working tree (2026-12-11, build_2026-12-11n, logs in
  notes/tools/platform/logs_round_aa_worktree_fbd3dd14_2026-12-11) was green on all eight steps: C++ 875 of
  875 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,272 on macOS and 4,263 on Ubuntu,
  with WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,266 without a warning on
  macOS, Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container, which the new compile flag leaves as they were, Sphinx without a warning.

#### Fix: The selectors check at construction, T-Rex+SPCA and the biobank screening run once

- Step 3b of notes/plan/harmony_fixes.md, the moment of a check in the selectors (B7 to B11, B14, Q6). His
  word of 2026-12-09 on Q6 (a second run is not allowed) and of 2026-12-11 on B14 (`hc_grid_length` between 1
  and p). Three readings went to him before the work and stand as they were: the base checks come first, the
  two composite selectors read X at construction, and the FDR bounds of the biobank screening get a rule.
- The derived selectors (B11). T-Rex+DA, T-Rex+GVS, T-Rex+Screening and T-Rex+Tikhonov checked their own
  options behind the base constructor, which had standardized X in place, so a refusal gave X back equal up
  to rounding only. The base constructor takes the checks of the derived selector now and runs them behind
  its own checks and before X is claimed and standardized. A field of the base control still stops in
  front of an option of the derived selector. A design that the base refuses (a non-finite entry, a constant
  column, a buffer that another selector holds) stops behind a wrong derived option now, because the design
  is read when X is claimed. X holds its bits after every refusal. A build and a destruction move 386 of the
  2,000 entries of the test data, which is what the bit by bit comparison of the tests rules out.
- A solver of another selector (B10). TIENET, TIENET_AUG and TIKNET need the groups of T-Rex+GVS and the
  penalty matrix of T-Rex+Tikhonov. The base selector, T-Rex+DA, T-Rex+Screening and the biobank screening
  refuse them at construction with one text, "TRexSelector: solver_type = TIENET needs a group assignment. Use
  TRexGVSSelector with gvs_type = IEN.". In C++ the dispatch refused them inside the first random experiment.
  The R glue and the Python package drop their own checks and texts. The reason the R glue gave for its
  check, an exception that cannot leave an OpenMP region, no longer held.
- T-Rex+GVS as T-Rex+Tikhonov (B8). `lambda2` must be finite: NaN counted as "not supplied" and started the
  cross-validation, and infinity ran as a fixed value. The folds and the grid sizes of a cross-validation
  that will run are checked at construction, where the tuner refused them inside select() with a text such
  as "ElasticNetCV: fit(): n_folds >= 2". Two templates in trex.hpp hold the checks for both selectors.
- The grid of T-Rex+DA (B14). `hc_grid_length` is between 1 and p for BT, NN and prior groups, and 0 keeps
  its meaning of min(20, p). The library had no upper bound, and a grid of 21 thresholds for p = 20 holds 20
  distinct ones. AR1 and EQUI do not read the grid, so its length is not checked for them.
- T-Rex+SPCA (B7, B9). The constructor checks the base part and the GVS part of the control and the design,
  where the T-Rex+GVS run of the first component refused them inside select(), after X was centered and the
  PCA had run. A thread count below 1 has the text of the family and no longer the text of a scaler. The
  design is read with the first pass of the normalizer, which is a function of its own now (`validate_X()`),
  and is not changed. R builds the C++ selector at construction and holds it, as the five other classes do,
  so a read-only memory-mapped file is refused there. `trex_spca_control()` leaves the range of `K` to the
  library.
- The biobank screening (B7). The constructor checks the sizes and the responses, the base part and the
  screening part of the control and the design. Before, `K`, the thread options and the data stopped the
  first phenotype, and the target `tFDR` reached a check only when a phenotype needed the fallback run. The
  two FDR bounds, which no code checked, must satisfy 0 <= lower_bound_FDR <= upper_bound_FDR <= 1. The
  construction costs one more read pass over X.
- One run (Q6). T-Rex+SPCA and the biobank screening refuse a second run with std::logic_error and "this
  selector has run already and can no longer run. Construct a new one.", on the three surfaces. A call of
  the entry of the other form of the biobank screening does not count as the run. The call of 1.0.3 of the
  Python T-Rex+SPCA, `select(M, tFDR)`, builds a new selector as before and stays for its one release.
- Texts. The headers, the R help, the docstrings and the stubs follow. Page 4 of the three guides states the
  bound of the grid length. Page 12 still names std::runtime_error for the second run of a selector of the
  family, which step 3c settles with the exception classes.
- Tests. A new file on each surface: test_trex_construction_checks.cpp (10 tests), its Python twin (27) and
  its R twin. Three C++ tests that used a solver of another selector or bounds in the wrong order as their
  trigger got another one (T-AFS with a step of 0, the window of 0.0001 to 0.0002). The claims of R NEWS are
  run on the released 2.0.3 (notes/research/harmony_audit/probes/step3b_claims_2_0_3.R). There a grid of
  10^6 thresholds ran within 20 s for p = 20 and K = 4, so the texts make no claim on its run time. C++ 870,
  Python 1,261, R 4,256, all without a warning.
- Round z on the working tree (2026-12-11, build_2026-12-11m, logs in
  notes/tools/platform/logs_round_z_worktree_d59fbf1e_2026-12-11) was green on all eight steps: C++ 870 of 870
  on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,256 on macOS and 4,247 on Ubuntu, with
  WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,261 without a warning on macOS,
  Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two NOTEs
  of the container, Sphinx without a warning.

#### Fix: The ML classes and the solvers check before they act, a NaN is refused where a range is checked

- Step 3a of notes/plan/harmony_fixes.md, the contracts of the ML classes and of plain values. His word of
  2026-12-11 on the three rules: every getter of a fitted quantity throws before fit(), the tolerance is
  positive and finite, and every setter of a T-solver refuses an invalid argument and changes nothing.
- SVD (B1). `SVD(block_size = 0)` did not end on the Gram path and on the randomized path, and a negative
  block ended in std::bad_alloc. The constructor refuses a block below 1. R refused it already.
- PCA (B2). `fit(X, M)` with M below 1 centered and normalized X and dropped an earlier fit before it threw.
  The check of M stands with the other shape checks now, before anything is touched.
- The clustering (B3). The memory-mapped distance matrix checks the free space of its volume before it makes
  its sparse file, as the memory-mapped matrix and the dummy files do. A full disk ended in SIGBUS before.
- Getters before fit() (B4). In RidgeCV, ElasticNetCV and ElasticNet every getter of a fitted quantity stops
  with std::logic_error and a text that names it, such as "RidgeCV: get_index_min() called before fit().".
  Before, the index getters answered 0 (1 in R), the vector getters an empty vector, and ElasticNet checked
  nothing. ElasticNet has a fitted state for it. The two internal CV classes of the lambda2 rules keep their
  form, because only the selectors read them, behind a fit.
- NaN (B5). 33 range checks in 17 files had the form `x < a || x > b`, which a NaN passes. They have the
  negated form of their siblings now: `opt_thresh`, `lambda2` and `rho_afs` of the selector, `corr_max` of
  T-Rex+GVS, the penalties of the elastic-net solvers and `rho` of T-AFS, `lambda`, the ratios, `alpha` and
  `gamma` of the ML classes, the anchor of RidgeCV, and the parameters of the data generators.
- The tolerance (B6). `tol` must be positive and finite. The selector, the solvers and `set_tolerance()`
  refuse another value. Before, the selector replaced `tol <= 0` and NaN by machine epsilon without a word
  while its solvers ran with the raw value, and the setter took any number. R NEWS under "Changed".
- Setters (B12). `set_kahan_refresh_interval(0)` throws and keeps the interval, where it warned and kept it.
  The warning for an interval above 100 stays, and so does the documented clamp of the tie floor.
- The dummy warning (B13). Dummy columns of near-zero scale are reported in one warning per call, with their
  number and the first of them, whatever `verbose` says. It was the one warning that showed under `verbose`
  alone, once per column.
- The R glue of the memory-mapped matrix (B15) refuses a negative size with a text of the package.
- Tests. C++: the block size, PCA with M below 1, the free-space check, every getter of the three classes
  with its text, the tolerance and the Kahan interval, a NaN at the selector, the solvers and the ML classes,
  and the one dummy warning. Python and R: the same refusals with their texts. The claims of R NEWS are run on
  the released 2.0.3 (notes/research/harmony_audit/probes/step3a_claims_2_0_3.R). C++ 860, Python 1,234,
  R 4,178, all without a warning.
- Round y on the working tree (2026-12-11, build_2026-12-11l, logs in
  notes/tools/platform/logs_round_y_worktree_2bc54c2c_2026-12-11) was green on all eight steps: C++ 860 of 860
  on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,178 on macOS and 4,169 on Ubuntu, with
  WARN 0 on Ubuntu and in the three builds of the CRAN stand-in, pytest 1,234 without a warning on macOS,
  Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two NOTEs
  of the container, Sphinx without a warning.

#### Fix: The R glue checks its counts, a result holds zeros before select(), the Python SPCA result is a copy

- Step 2 of notes/plan/harmony_fixes.md, the memory safety of the bindings. Step 1 had run the six points that
  the audit had read from the code alone (notes/research/harmony_audit/probes/STEP1_RESULTS.md): five hold, and
  the one on the in-place scalers of Python is refuted, because pybind11 refuses a view that is not contiguous
  before the binding runs.
- The R glue (A3 to A5). A number of R is a double, and the glue turned it into an unsigned integer of C++
  without a check, which C++ leaves undefined for a negative value, for NA and for a value beyond the range.
  Run on an Apple silicon Mac, in the released 2.0.3 as in the tree: `K = -1` was read as 0 ("K must be >= 2.
  Got: 0"), `hc_grid_length = -1` became 2^64 - 1 and ended the R session with a segmentation fault,
  `set_tie_seed(-1)` and `tsolver_options(tie_seed = NA)` returned without a word, and
  `set_kahan_refresh_interval(-1)` stored the largest count, so the refresh never ran. The sweep of the glue
  found the same conversion for the seed of `fit()` of `ml_ridge_cv()` and `ml_elastic_net_cv()`.
- The cure is the header rcpp_checked_numbers.h, which checks before the conversion. A count (`K`,
  `max_dummy_multiplier`, `tloop_max_stagnant_steps`, `hc_grid_length`, the Kahan interval) is 0 or more, a
  seed is a whole number from 0 to 4294967295, and the tie seed of the options is not NA, while a negative one
  keeps its meaning. The text names the argument and the value. The range of a count stays with the library, so
  `K = 1` stops with the text of C++. The seeds of the two cross-validations reach the glue as numbers, so a
  seed above the integers of R is taken. The setter of the Kahan interval runs in the bridge of the warnings in
  R and in Python, so its two warnings can be caught.
- The result before select() (A6). `v_thresh`, `T_stop`, `num_dummies` and `dummy_multiplier_L` of TRexResult
  had no initializer, so T-Rex+DA, T-Rex+GVS and T-Rex+Screening reported what the memory held. They are 0
  now, as the header said and as the base selector and T-Rex+Tikhonov reported.
- The result of T-Rex+SPCA in Python (A1). `get_result()` handed out a reference into the selector with
  writable fields, in 1.0.3 as well. A setter on the result, `result.V = ...`, changed what the selector
  reported, and after a second select() an array of the first result pointed at memory that the selector had
  freed. The result is a copy that Python owns now, with read-only fields, as the results of the six other
  selectors. An assignment to a field of a TRexSPCAResult raises AttributeError.
- Seen on the way and not changed, in notes/research/harmony_audit/OPEN_POINTS.md: the library has no upper
  bound for `hc_grid_length` (10^6 does not end within 20 s, 2^64 - 1 ends in std::bad_alloc in Python), and
  `mem_matrix(rows = -1)` is refused by the overflow check of the library with its internal text.
- Tests. C++: every selector is built in memory that holds a pattern and reports zeros before select().
  Python: the SPCA result is a read-only copy that stays valid over a second select(), the numbers of a result
  are 0 before select(), and the Kahan setter warns with UserWarning. R: every refusal with its text, the
  Kahan warning as a warning of R, and a seed above the integers of R. The probes of before and after are
  notes/research/harmony_audit/probes/step2_r_casts.R, its run on 2.0.3 and the probes of step 1. C++ 852,
  Python 1,221, R 4,143, all without a warning.
- Round w on the working tree (2026-12-11, build_2026-12-11j, logs in
  notes/tools/platform/logs_round_w_worktree_71ed2167_2026-12-11) was green on all eight steps: C++ 852 of 852
  on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,143 on macOS and 4,134 on Ubuntu with
  WARN 0, also in the three builds of the CRAN stand-in, pytest 1,221 without a warning on macOS, Ubuntu and
  the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two NOTEs of the
  container, Sphinx without a warning.

#### Fix: Python keeps an interrupt at a progress line, the released C++ forms refuse a derived control

- The double check of 95830fb8 by two agents, one on the refusal and one on the output
  (notes/research/step0b_check/: BRIEF.md, refusal.md, output.md, and FINDINGS.md with the verified list and his
  word on each point), found one major flaw and 17 minor points. The path of the output and the refusal held
  where the commit said so, and no probe of the earlier checks of the selector shape broke.
- The major flaw, in Python. The receiver of the progress lines dropped every error of `sys.stdout.write()`.
  With a `sys.stdout` that is a Python object, as in a notebook, the handler of a signal runs inside that
  `write()`, so a KeyboardInterrupt during a verbose run was dropped with the line and the call returned
  normally. 1.0.3 raised it when the call returned. Now `write_to_python()` handles a waiting signal before the
  write, keeps what its handler raises, also the exception of a timeout by SIGALRM, and
  `with_library_warnings()` raises it when the call ends, where it wins over an error of the run. The lines
  keep coming. An exception that is no `Exception` and rises inside `write()` itself is kept the same way, and
  a failing write still drops its line.
- The wrap. The two clustering forms and `save()`, `load()` and `reconnect()` of the T-solvers in Python, and
  the two clustering forms and the four file functions of the T-solvers in R, run inside
  `with_library_warnings()` now, so every entry point that prints ends its call there.
- The lines. No single progress line has an empty line behind it: the line break left "GVS: Selection
  complete.", the two allocation lines of the clustering, the solver line "saved to" and two lines of
  T-STAGEWISE. The header block of a verbose solver keeps its separator. The estimates `alpha_hat` and
  `alpha_hat_C` of the biobank block print four fixed digits again, which 1.0.3 showed through the format that
  the "Est. FDR" line left on the stream, and so do the two estimates of the fallback line. Four lines of
  T-Rex+Screening with a dependency-aware method are ASCII (`kappa`, `|rho|`, `<=`, `p^2`), because Python lost
  such a line on a stream that cannot encode it. `TREX_INFO` and `TREX_WARN` format in the classic locale, so
  a global locale of a C++ program no longer changes the numbers of a line ("1.234.567").
- The refusal. The four released C++ forms that take a control refuse a derived control when the program
  compiles, as the forms with the control do. Before, they took it with their deprecation warning alone and
  dropped its fields. The guard texts name the cast to the base control. The trait is `is_derived_control_v`
  now, and the texts say "derived control", because T-Rex+SPCA and the biobank screening derive from no
  selector and only their controls derive. Python lets a subclass of a control that a user wrote pass as its
  class of the package, as 1.0.3 did, where 95830fb8 refused it with a selector that does not exist. The R
  refusal of a list ends with what the function got.
- Texts. The R help of `verbose` in `trex_biobank_screening_control()` and `trex_spca_control()` says where the
  lines go. logger.hpp, R NEWS and the entry below say that a line from inside a parallel region waits in R
  and with a receiver, the one of the calling thread included, and logger.hpp says that a program with a
  receiver of its own calls `flush_info()`.
- Not changed: `$new()` of 2.0.3 in R stays outside the control check, which is older than 95830fb8 and leaves
  with the deprecated parts, and so do the points outside the documented use. They are group G of
  notes/research/harmony_audit/OPEN_POINTS.md with the points seen outside the scope of the check.
- Tests. C++: eight CTest cases `RefusedControl.Case1` to `Case8` build a refused call each and expect the text
  of its guard (new in cpp/tests/CMakeLists.txt, because no test failed when a guard was removed), the classic
  locale, the empty-line rule and ASCII for the selectors that derive and for every screening method, and the
  four digits. Python: an interrupt inside a write and while the library runs, a timeout by SIGALRM, a failing
  write, the subclass, the refusal by keyword and in the order of 1.0.3, and the rules of the lines. R: the
  whole refusal text by position and by name, the rules of the lines and the four digits. C++ 851, Python
  1,215, R 4,122, all without a warning.
- Round u on the working tree (2026-12-11, build_2026-12-11h, logs in
  notes/tools/platform/logs_round_u_worktree_95830fb8_2026-12-11) failed in the pytest step of macOS alone. The
  two tests of the interrupt saw no KeyboardInterrupt there, because the round runs as a background job, which
  starts Python with SIGINT ignored, so Python installs no handler for it. The two tests install the handler
  of Python themselves now. Round v on that tree (build_2026-12-11i, logs in
  notes/tools/platform/logs_round_v_worktree_95830fb8_2026-12-11) was green on all eight steps: C++ 851 of 851
  on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,122 on macOS and 4,113 on Ubuntu with
  WARN 0, also in the three builds of the CRAN stand-in, pytest 1,215 without a warning on macOS, Ubuntu and
  the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two NOTEs of the
  container, Sphinx without a warning.

#### Step 0b: the progress output goes one way, and Python shows it in its order

- His word of 2026-12-10 on the proposal and its details (notes/research/harmony_audit/OPEN_POINTS.md, State):
  the extra line breaks of the two progress functions leave, the biobank screening writes `alpha_hat` and no
  longer leaves its format on the stream, and the plan of the output path. It settles C24 of the harmony audit.
- Before, the library printed with `std::cout` in the Python build. In a notebook the lines went to the terminal
  of the server, in a pipe they came after the later lines of Python, and pytest could not capture them. A verbose
  run printed an empty line behind every progress line.
- The path. `TREX_INFO` formats each line in a stream of its own, so a manipulator such as `std::fixed` stays in
  the line, and hands it to `emit_info()` in logger.hpp. On the calling thread the line goes out at once: through
  `Rcpp::Rcout` in R, through the receiver of the binding in Python, which writes to `sys.stdout` and flushes, and
  through `std::cout` with a flush and under a lock in C++. A line from inside a parallel region waits in the
  `InfoChannel` when R or a receiver writes, the one of the calling thread included, and the calling thread
  writes it before its next line or at the end of the call (`flush_info()` in the two bridges
  `with_library_warnings`), because R must not be called from a worker thread and the receiver of Python needs
  the GIL. Plain C++ writes such a line at once, whole.
- The lines. The progress functions of the selector and of the biobank screening lose their extra line break.
  The empty line behind the end of a phase (L-loop, T-loop, the last line) stays as a separator of the blocks, as
  the two of the biobank output do. The biobank screening writes `alpha_hat (ordinary)` and `alpha_hat_C
  (bootstrap)`. The help of `verbose` says where the lines go on the three surfaces.
- Tests. C++: a line keeps its format to itself, the lines of 200 iterations of a parallel region wait for the
  calling thread and arrive whole on it, `flush_info()` writes the waiting lines, without a receiver every line is
  written whole, and a verbose run has an empty line only behind the end of a phase. Python: the lines reach
  `sys.stdout` between two prints, a power rule prints one line per grid point (pinned in C++ and R before, now in
  Python as well), and the clustering line under `verbose` reaches `sys.stdout`. R: the order of the lines with
  `cat()`, the empty lines, and `alpha_hat` in ASCII. C++ 840, Python 1,203, R 4,095, all without a warning.
- Round t on the working tree with this step and the refusal of the derived controls (2026-12-11,
  build_2026-12-11g, logs in notes/tools/platform/logs_round_t_worktree_005bad29_2026-12-11) was green on all eight
  steps: C++ 840 of 840 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,095 on macOS and 4,086
  on Ubuntu with WARN 0, also in the three builds of the CRAN stand-in, pytest 1,203 without a warning on macOS,
  Ubuntu and the five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two NOTEs of
  the container, Sphinx without a warning.

### 2026-12-10

#### A derived control belongs to its own selector, on the three surfaces

- His word on the gap that the re-check showed (2026-12-10): "Fix r and C++ and Python". R refused a derived
  control list at the base selector with "has the field 'gvs_type', which the package does not know",
  while C++ and Python ran the base selector with it and dropped the fields of the method in silence, so
  `TRexSelector(X, y, gvs_control)` ran the plain T-Rex. The gap does not come from the shims of the released
  forms. It comes from the one control per class of 2026-11-30, since which a control derives from the control it
  builds on. In 1.0.3 the controls were nested, so no released call meets the refusal.
- One rule now: a selector and a power rule take the control of their class, and a derived control, the
  control of a method that builds on it, is refused with a text that names its selector. This holds for
  TRexControl and its four derived controls, for TRexSPCAControl at TRexGVSSelector and
  `gvs_lambda2_power_rule()`, and for TRexBiobankScreeningControl at TRexScreeningSelector.
- C++ refuses such a call when the program compiles: a constructor template for a control that derives from the
  class of the selector wins over the conversion to the base and fails a `static_assert` with the text, the same
  for the GVS rule. The trait `is_control_of_a_derived_selector_v` decides. The library itself passed the
  control of T-Rex+Tikhonov to the base constructor, which casts to `const TRexControl&` now. A probe compile of
  each of the four guards gives its text (notes/research/selector_shape/recheck2/guards/guards.out), and the
  C++ test pins the trait and the run with the base part.
- Python checks the exact class of the control: "TRexSelector() takes a TRexControl. A TRexGVSControl belongs
  to TRexGVSSelector." R knows the control function of a list by the field of the most special one and says
  "Got: a list of trex_gvs_control(), which belongs to trex_gvs_selector()." R NEWS under "Changed".
- Tests: C++ 834 and the new shape test, Python 1,200, R 4,089 with WARN 0.

#### Fix: tik_control marks a call of 1.0.3 in Python as in R, a control of another kind gets a clear text

- The re-check of ddc64e7b (notes/research/selector_shape/recheck.md) confirmed the five major fixes, 34 of 39
  findings and every point that held before. It found one gap between the surfaces and a few small points, and
  his word on the proposals: "I agree with the proposals".
- The gap. `tikhonov_lambda2_power_rule(X, y, tik_control=c)` of Python drew a seed and printed nine lines, where R
  keeps the seed 0 of 2.0.3 and runs quiet. Python follows R: the old keyword `tik_control` of the rule marks a
  call of 1.0.3, warns once and keeps the seed 0 for a control at its default seed and the quiet run. The rule
  leaves the rename row of `tik_control` in MIGRATION.md.
- The help example of `trex_gvs_selector()` warned about a boundary pick of `CV_1SE_CCD` in 7 of 10 runs. It comes
  from the data, Gauss_data with independent columns, and not from the grid of 100 points (8 of 10 seeds warned
  with 100 and with 1000 points). The example fixes `lambda2 = 1` and says that without it the cross-validation
  chooses it, and it runs without a warning in 10 of 10 runs.
- `Lambda2PowerRuleControl` lists its fields in the docstring of its keyword constructor, because its fields are
  bound before it. The test of the list runs over the eight controls.
- Texts. A rule control in the place of the control of a power rule gets the text of the package in Python. R knows the
  kind of a control list of a method by a field of its control function, so a list of another kind stops with "must be a
  list from trex_gvs_control() or NULL. Got: a list without the field gvs_type." instead of "argument is of length
  zero". The base control has no such field, so a list built by hand with a few of its fields reaches the checks of the
  library, as a test of test-trex_core.R pins. The texts of T-Rex+SPCA name `M`, such as `trex_spca_control(M = 2, tFDR
  = 0.05)`. A value in the place of the base control that is no control names the order of the released call. R NEWS,
  MIGRATION.md and the two Python rule docstrings say that the seed 0 holds for a control at its default seed and that
  the call runs quiet unless it passes `verbose`.
- Left as it is (his word): clang names the released overload by its template arguments, `TRexSelector<double,
  0>`, in its warning, whose text names the new call.
- Tests. Python 1,199 (ten new), R 4,085 (in test-trex_selector.R).
- Round r failed in the R parts alone, at one test and one NOTE. The check of the kind of a control list asked
  the base control for a field too, so a list built by hand with a few fields, which test-trex_core.R pins,
  stopped before the checks of the library. And the new line of the GVS example had 108 characters, where R CMD
  check takes 100 in an example ("Rd line widths"). Both are fixed. Round s on the working tree (build_2026-12-10f,
  logs in notes/tools/platform/logs_round_s_worktree_ddc64e7b_2026-12-10) was green on all eight steps: C++ 834 of
  834 on macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, R 4,085 on macOS and 4,076 on Ubuntu with
  WARN 0, also in the three builds of the CRAN stand-in, pytest 1,199 without a warning on macOS, Ubuntu and the
  five manylinux wheels, R CMD check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container,
  Sphinx without a warning.

#### Fix: The released forms keep what the control sets, the base control has its place, {} takes the control

- The double check of 2fb442c1 by four agents (notes/research/selector_shape/, one list in FINDINGS.md) found five
  major flaws in the shims of the released forms, each one reproduced by a probe of my own. His word on the two
  questions of the list: yes to both (D1, D2).
- M1. A released form with a control of today overwrote the fields that the control sets. R ran
  `TRexSelector$new(X, y, trex_control = trex_control(tFDR = 0.2))` at 0.1, Python ran a power rule with a control
  of seed 42 and the old argument `grid` at the seed 0, and C++ wrote the default seed -1 of
  `TRexSelector(X, y, 0.1, ctrl)` over `ctrl.seed`. One rule on the three surfaces now: a released form writes the
  arguments that the call gives (C++ `std::optional` for `seed` and `verbose`, R `NULL` as the default of the
  shims). The power rules keep the seed 0 and the quiet run of 1.0.3 and 2.0.3 only where the control has its
  default, so a seed that the control sets stays.
- M2. The place of the base control was missing in the order of the released forms: Python 1.0.3 had
  `trex_control` in front of `seed` in DA, GVS, Tikhonov, the screening and both power rules, and R 2.0.3 had
  `control` there in both power rules and in `$new()` of the derived selectors. A call by position failed with a
  text of pybind11 or Rcpp. The place is back. `None` or `NULL` there passes, also by name (D1), and a control
  stops with the text that the base control is gone. The count in the Python error is right again, and the call
  shapes of R, the help of `...` and MIGRATION.md name the place. `tik_control` of the Tikhonov rule belongs to
  the shape of 2.0.3, so such a call keeps the seed 0 and warns once. By name an argument of 2.0.3 beside a call
  of today warns on its own in R as in Python.
- M3. `trex_selector(X, y, 0.05)` ran at 0.1 without a word, because the glue read the number as an empty list.
  The seven R selector functions and the two power rules refuse what is no control list, with a text that names
  `trex_control(tFDR = 0.05)`.
- M4. The class pages of R showed `$new(X, y, <control> = NULL)` of the internal generator. These calls run now,
  T-Rex+SPCA without `M` as well, and the pages say that `$new()` is deprecated and name the function.
- M5. `TRexSelector(X, y, {})` took the released overload with `tFDR = 0`, because `{}` converts to `double`
  better than to the control, with a warning that named the call the user meant to write. The released
  overloads of the four selectors with `tFDR` take it as a template parameter of an arithmetic type, which `{}`
  cannot deduce.
- The minor points of the list in the same commit (D2): every control function checks `tFDR`, `seed` and `verbose`
  first, and `seed` is a whole number in the range of the integers of R. The texts: "got an int", the value and the
  bound in the refusal of `M` of T-Rex+SPCA, "Got: 1, 2" for a vector `knee_tolerance`, `trex_tikhonov_selector(X, y,
  NULL)` says that the control is required, a control of another class gets the text of the package and not the one of
  pybind11 with the whole matrix, `M` counts only for T-Rex+SPCA, a rule control by position and by keyword is refused.
  The Python keyword constructors refuse a field under its name and its old name, and their docstring lists the fields.
  `select()` of T-Rex+SPCA shows its two arguments of 1.0.3. Three docstrings gained the paragraph on 1.0.3, the biobank
  binding text says "of the control", the sections "Coming from 1.0.3" of the C++ and the Python guide and README name
  the calls that run with a warning, R has the section "Coming from 2.0.3" in vignette 1 and the README (his word and
  text), the two C++ texts of `cv_seed` say "the field `seed` of this control", and the help of `...` of
  `trex_biobank_screening_control()` names `target_FDR_trex`. R warns once for a positional `$new()` of 2.0.3.
- Tests. C++ (834): `{}` takes the control form, a released form keeps the seed and the output of its control
  (with the proof that the relative occurrences depend on the seed), the biobank form with a response matrix,
  the power rule shims on an Eigen::Map and their quiet default. R: the refusal of a number, `$new()` with a
  control of today, the rules of 2.0.3 by position, by name and mixed, `tik_control`, the screening ignores its
  target (the test the HISTORY entry below named). Python (1,189): the place of the base control, the Tikhonov
  shims, a mixed rule call, a control of another class, the keyword constructor. The Python test of the calls of
  1.0.3 by position used the order of dev_beyond and pinned the flaw M2, and it takes the order of 1.0.3 now.
- Left to their steps: B7 (the late check of the biobank target, step 3), E1 (the R texts of `tFDR` and `M` of
  T-Rex+SPCA, step 6), Q6 (the run-once guard must cover `select(M, tFDR)` of the SPCA shim, step 3), and nine
  released calls in the helper headers of the opt-in validation programs, which go before the shims leave.
- Rounds p and q on the working tree (2026-12-10, build_2026-12-10c and build_2026-12-10d, logs in
  notes/tools/platform/logs_round_p_worktree_2fb442c1_2026-12-10 and logs_round_q_worktree_2fb442c1_2026-12-10)
  were green on all eight steps, round q after the section of R. C++ 834 of 834 on macOS (also under ASan and
  UBSan), Ubuntu arm64 and x86-64. R 4,080 on macOS and 4,071 on Ubuntu with WARN 0, also in the three builds of
  the CRAN stand-in. pytest 1,189 without a warning on macOS, Ubuntu and the five manylinux wheels. R CMD check
  Status OK on macOS, R-devel --as-cran with its two NOTEs of the container, Sphinx without a warning.

#### The selectors take their data and one control, which holds tFDR, seed and verbose

- His decision on Q11c of step 0 of the harmony fixes, option 2 with the points (a) to (d) of 2026-12-09
  (notes/research/harmony_audit/STEP0_ANSWERS.md), and his word on the seven questions of the design note
  notes/plan/selector_shape.md on 2026-12-10.
- The shape. Every selector of the AD family takes its data and one control, and `select()` runs it, such as
  `TRexDASelector(X, y, da_control)` and `TRexSPCASelector(X, spca_control)`. R has the shape in its functions,
  `trex_da_selector(X, y, da_control = NULL)`, and Python in its classes with `None`.
- The fields. `TRexControl` holds `tFDR` as its first field and `seed` and `verbose` as its last ones (Q1), and
  the six derived controls inherit them with the defaults of the constructors before: `tFDR = 0.1`, `seed = -1`,
  and `verbose = true` except in the biobank screening and T-Rex+SPCA. `TRexSPCAControl` holds `M` with the
  default 2 (Q2, "TRex+SPCA with default M = 1 is nonsense, if we set a default set it to 2"), and its `tFDR`
  defaults to 0.1, where both were required. The biobank screening reads `tFDR` as the target of the fallback,
  so `target_FDR_trex` of 1.0.3 returns as an old name of `tFDR` that warns for one release in Python and R, and
  the C++ script rewrites it. T-Rex+Screening ignores `tFDR`, and the table of the special rules on guide page 6
  lists it. R takes the three as arguments of the seven control functions, `tFDR` first, so a positional call
  of 2.0.3 stops with the error of `tFDR`. `trex_tikhonov_control()` checks them first, because its check of
  `tikhonov_K` named the wrong argument for such a call. The old name `trex_biobank_control()` keeps its
  argument order of 2.0.3. The Python controls take their fields as keywords and copy (Q3), and the fields stay
  writable.
- The power rules take `(X, y, control, rule_control)`. `Lambda2PowerRuleControl`, in R
  `trex_lambda2_power_rule_control()`, holds `grid` and `knee_tolerance`, and `Lambda2PowerRuleConfig` stays one
  release as a deprecated alias (Q5). The two controls stay apart (Q7). A negative seed draws one seed that
  every probe shares, and `Lambda2PowerRuleResult::seed` reports it, so the refusal of a negative seed left. R
  and Python take the seed -1 of the control by default, where 1.0.3 and 2.0.3 used 0. Under `verbose` a rule
  prints one line per grid point, and its probes run quiet (Q6).
- The released forms (point d). The forms of C++ 1.0.3 compile as `[[deprecated]]` overloads, which copy the
  control, write the arguments into the copy and delegate, and the biobank form of 1.0.3 compiles again. In R
  `$new()` of the seven class names takes the arguments of 2.0.3, and the power rules of 2.0.3 run with one
  warning and their seed 0. In Python `run_arguments` of _deprecation.py warns per argument of 1.0.3 and writes
  it into a copy of the control, and `select(M, tFDR)` of T-Rex+SPCA runs for one release (Q4). The base control
  `trex_control` stays an error. The forms that only dev_beyond had left without a shim.
- The call sites. The tools in notes/tools/audit/selector_shape/ rewrote 248 C++ test calls, 321 R test calls
  and 222 Python test calls, and 116 calls of the guides, the examples and the READMEs (36 C++, 39 R, 41
  Python). 18 C++ calls of the biobank form of dev_beyond went by a pattern and 9 by hand. New tests:
  test_trex_selector_shape.cpp pins the defaults per class, every released form against the new one, the old
  name of the rule control, the output of the rules and the target that T-Rex+Screening ignores. R and Python
  pin the same in test-trex_selector.R and test_selector_shape.py.
- The texts. The help on the three surfaces, the prose of the guide pages 1, 3, 6, 7 and 8, the README knit
  from README.Rmd, the R NEWS and MIGRATION.md, whose C++ part takes the shapes from names_cpp.json and whose
  Python part takes them from tests/migration_data.py.
- Two findings outside the step, for his word. T-Rex+SPCA gives `X` back within 4.4e-16 and not bit-exact,
  while the C++ tests pin 1e-12. The output of C++ under `verbose` reaches Python through `std::cout` without a
  flush, so it can appear late.
- Round n on the working tree (2026-12-10, build_2026-12-10a, logs in
  notes/tools/platform/logs_round_n_worktree_e6c73be2_2026-12-10) was green on all eight steps. C++ 830 of 830 on
  macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64. R 4,045 on macOS and 4,036 on Ubuntu with WARN 0,
  also in the three builds of the CRAN stand-in. pytest 1,184 without a warning on macOS, Ubuntu and the five
  manylinux wheels. R CMD check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container.
  Sphinx gave six warnings, where round m gave none. The paragraph on the calls of 1.0.3 stood behind the
  parameters in four docstrings of the package root, so numpydoc read it as parameters. It stands before them
  now, and Sphinx gives no warning.
- His wording on guide page 1, "The control object holds ...", on the three surfaces. Round o on that tree
  (build_2026-12-10b, logs in notes/tools/platform/logs_round_o_worktree_e6c73be2_2026-12-10) was green on all
  eight steps with the counts of round n and no Sphinx warning.

### 2026-12-09

#### Fix: The R T-solver getters count in the merged index space, the GVS lambda2 grid has 100 points

- His word on step 0 of the harmony fixes (notes/plan/harmony_fixes.md, the answers in
  notes/research/harmony_audit/STEP0_ANSWERS.md): "For the T-solvers we can unify the functions now for all three
  languages" (Q4), and `cv_n_lambda = 100` for GVS and Tikhonov, "yes do it" (Q11a).
- The getters (Q4, harmony audit solvers#1). R's `get_actives()` and `get_inactives()` left the dummies out, and
  `get_active_dummy_indices()` counted inside the block of the dummies, while C++ and Python count in the merged
  index space and the R guide page 9 said so already. An index of R is the index of C++ plus 1 now, for the four
  getters. A dummy index is a row of `get_beta_path()`, and `get_actives()` and `get_inactives()` return integer
  vectors, as the other index methods do. The four getters carry one help text on the three surfaces, and the C++
  text of `get_actives()` and `get_inactives()` said "at each step" for the current step. Tests in R: the merged
  space, the partition of [1, p + d], the actives as the active predictors and dummies, and the two tied dummies
  at pp + 1 and pp + 2.
- The grid (Q11a, harmony audit help_controls U2). `cv_n_lambda` of `TRexGVSControl` is 100 instead of 1000,
  the value of `TRexTikhonovControl` and of `cv.glmnet()`, which the 1.x versions called. The default rule
  CV_1SE_CCD reads it, so a default run can choose another lambda2. The example of the guide pages 5 set 100 to
  build fast, so it runs on the default now and its output stays.
- T-Rex+SPCA keeps 1000 (his word, option 2). Round k with 100 for both gave 23 warnings in the Python SPCA tests
  on Ubuntu and in the manylinux wheels: a component regresses its PCA score, a response without noise, so the CV
  error falls toward the floor of the grid, and on 100 points the 1SE pick of the second component landed on the
  last point in 16 of 100 fold seeds, on 1000 points in none (probe notes/research/harmony_audit/probes/, logs in
  notes/tools/platform/logs_round_k_worktree_a1b82f24_2026-12-09). `TRexSPCAControl()` sets 1000, and the help
  says why on the three surfaces. Tests: the defaults of both controls in C++, R and Python.
- Round m on the working tree (2026-12-09, build_2026-12-09i, logs in
  notes/tools/platform/logs_round_m_worktree_a1b82f24_2026-12-09) was green on all eight steps. C++ 824 of 824 on
  macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64. R 4,004 on macOS and 3,995 on Ubuntu with WARN 0,
  also in the three builds of the CRAN stand-in. pytest 1,162 without a warning on macOS, Ubuntu and the five
  manylinux wheels. R CMD check Status OK on macOS, R-devel --as-cran with its two NOTEs of the container. Round l
  between them flagged the help page of `trex_spca_control()`, which the containers had copied before roxygen
  wrote the default 1000. The stubs of the 16 T-solvers and of the two controls carry the new texts.

#### Fix: Catchable library warnings, checked loads, one solver of T-Rex+GVS, guide pages 1, 3, 5, 7, 8, 11

- His word after the quartet commit: the points 5 to 15 of the plan are resolved before he pushes. His decisions
  (notes/plan/before_push.md): 5 b, 6 yes, 7 yes, 8 yes, the rest as proposed, then 1 to 3 of point 5 as
  recommended, 10 a, page 1 yes and a "Fixed" entry for the printing from worker threads. 13 is the points 5 to 8,
  and 14 (the removal of the BT selection mode) and 15 (the Examples repository) stay after this push.
- Warnings (6): `ScopedWarningCollector` and `WarningBuffer` in logger.hpp collect the TREX_WARN messages while a
  binding holds a scope, the outermost scope takes them, and an identical text is counted. 46 R and 21 Python entry
  points run through `with_library_warnings()`, which raises R `warning()` or a Python `UserWarning` on the main
  thread, also under `options(warn = 2)` and `simplefilter("error")`, where the error of the call wins and the
  design comes back. Without a scope C++ prints as before, and the R build collects a warning of a parallel region
  in any case. The lambda2 = 0 warnings of R and Python and their `ScopedWarningsOff` left. Tests: four logger
  tests in C++, the warn = 2 test in R and the error filter test in Python, seven R and five Python tests read
  warnings instead of stderr.
- Loads (8): a probe showed a damaged length of 2^28 in a T-LARS file allocating 2 GiB and one of 2^40 ending
  the process with SIGKILL. `CheckedInputArchive` (utils_cereal_checked_archive.hpp) reads the portable binary
  format and refuses every length tag and matrix that the bytes left cannot hold, and `load_checked()` gives every
  other error of a load the solver and the file. Seven load sites use it: the static loads of the solvers and of
  the two wrappers, the scalers, and the in-place loads of R and Python. The direct cereal route into a built
  solver stays documented as not atomic. Tests: eleven in C++, one in R, three in Python.
- The solver of T-Rex+GVS (5): `solver_type` names it on both tracks, its default TENET stands for TIENET under
  IEN, as the default of `lambda2_method` does, and an explicit TENET_AUG under IEN is refused. T-Rex+SPCA checks
  `solver_type` (TENET_AUG by default) in its constructor. `en_solver_type` left, `ENSolverType` is a deprecated
  alias of `TSolverType`, and `to_solver_type()` left. R resolves `solver_type = NULL` by track, and the old
  `en_solver` of R and Python maps to `solver_type`. names_cpp.json gains the kind `removed_functions`,
  make_migration.py a note column for enumeration types and the table of free functions without a successor, and
  migrate_cpp_names.py reports such a call. The GVS and SPCA validation programs compile with the new knob (their
  IEN paths still give TLASSO, as before this commit).
- The temporary directory (7): `TempDirManager::set_custom_temp_dir()` and its R and Python setters refuse a folder
  that does not exist, `create()` names the folder and the reason of the system, and the memory-mapped distance
  matrix of the clustering names its file. Tests in C++, R and Python.
- The tie band (9): the help of `set_exchangeable_tie()` on three surfaces names the elastic nets and their
  augmented twins among the solvers that ignore it.
- Guides (10, 11): page 8 takes AR(1) columns with rho = 0.5, the coefficients 0.4 and the grid {0, 0.3, 1, 3,
  10, 30}. The pilot rule picks 1, 3 and 3 and the power rule 3, 3 and 1 in C++, R and Python, and the C++ figure
  is drawn again. Page 11 counts K * L dummy columns, pages 1 and 3 label the multiplier L/p, and pages 5 and 7
  name `solver_type`. The examples of the pages 1, 3, 5, 7, 8 and 11 ran on three surfaces against the tree.
- Round f (2026-12-08) failed in three steps with one cause: utils_cereal_checked_archive.hpp was missing from the
  install FILE_SET (cpp/src/utils/CMakeLists.txt and serialization/CMakeLists.txt), so the install smoke on both
  Ubuntu containers and the C++ guide on macOS did not find it in the installed tree. The header is in both lists
  now, and every header under cpp/src is in a list.
- Round g (2026-12-09, build_2026-12-09d) was green and showed two effects of the warnings, his word "as
  recommended" for both. The GVS power rule warned at its own grid point 0 ("lambda2 = 0 is the degenerate
  no-ridge case ... use lambda2 < 0"): its probe keeps the warning of the constructor off there, as T-Rex+SPCA does
  for its inner selector, with a test in C++ (it fails without the change), R and Python. The suites reported the
  warnings their tests cause (R WARN 25, pytest 33): the tests catch them with their text now. A CV boundary pick
  comes exactly when the diagnostics record one (`select_with_pick_check()` in helper.R), and the GP and ACGP end
  of the full path at the least-squares fit is pinned in one test and filtered by its text in the common tests.
- Round h on the working tree (2026-12-09, build_2026-12-09e, logs in
  notes/tools/platform/logs_round_h_worktree_00291757_2026-12-09) was green on all eight steps. C++ 824 of 824 on
  macOS (also under ASan and UBSan), Ubuntu arm64 and x86-64, with the install smoke on both. R 3,999 on macOS
  and 3,990 on Ubuntu with WARN 0, also in the three builds of the CRAN stand-in. pytest 1,161 without a warning
  on macOS, Ubuntu and the five manylinux wheels. R CMD check Status OK on macOS, R-devel --as-cran with its two
  NOTEs of the container.

### 2026-12-08

#### Fix: The elastic-net quartet gives the same results, the LARS step at the bound, precentered under NONE

- His goal: T-ENET and T-ENET-Aug, T-IENET and T-IENET-Aug give the same results, on their own and inside every
  selector. A difference between twins is a defect, and a T-solver stops by its dummies alone (his word).
- The standard of the quartet (plan notes/plan/enet_quartet.md, steps 0 to 3): `get_lambda()` gives one value per
  step in all four, T-ENET's current lambda1 sits apart in `get_alpha()`, and the two wrappers gain `get_lambda()`
  and T-ENET-Aug `get_alpha()`. Both wrappers standardize copies of their own under every flag and run an inner
  reader, so T-ENET-Aug honors `normalize` and `intercept` at every lambda2 and T-IENET-Aug returns the original
  scale with the intercept. RSS, R2, Cp and `get_residuals()` count the n data rows, T-ENET's Cp takes the base
  rule, and T-IENET-Aug bounds the active set by n - 1 + M as T-IENET. The wrapper files start with the markers
  -1 and -2, old files migrate, and a file of the other wrapper is refused.
- Loading: a load into a built wrapper at lambda2 = 0 with `normalize` or `intercept` continues the saved path
  (96 of 384 probe configurations went another way), a refused load leaves the solver unchanged, `reconnect()`
  refuses another n, T-OMP clears its cached products on load, Python's load keeps the thread budget, and a
  file whose generator text another C++ standard library wrote is refused with the solver named.
- T-LARS, T-LASSO (also inside both wrappers) and T-Stagewise take the full least-squares step once the active
  set reaches its bound, as R `lars` (`gamhat <- Cmax/A`) and tlars (tlars_cpp.cpp:701) do, and every step is
  capped at `Cmax/A`, also in T-IENET. No result changed in 225 base-selector runs and 294 probe runs.
- T-Rex+GVS passes `solver_params.tol` to its solvers as the base selector does (machine epsilon before, the
  relative occurrences changed in 8 of 294 probe runs, no selection), and gives T-IENET-Aug the centered dummies
  and the options of T-IENET (under NONE on raw data the twins selected differently in 8 of 12 probe runs).
- `TRexControl::precentered` (R `trex_control(precentered = )`, Python `TRexControl.precentered`): under NONE
  the caller centered X and y, the solvers count the intercept, and a pre-normalized design selects exactly as
  the raw design under L2. One warning per selector if a column or y is not centered. T-Rex+SPCA passes true to
  its T-Rex+GVS runs, because it centers X itself. NONE stays (his word).
- Tests: `test_tsolvers_enet_quartet.cpp` (33,621 cells, archives under cpp/tests/data/enet_quartet),
  `test_trex_enet_quartet_selectors.cpp` (memory-mapped against in memory, the twins in every selector, 20
  pinned selections of 2dcd4745, the guard step, the paths of NONE with precentered), every solver type and
  TIKNET under NONE with precentered equal to L2, the warning, the precentered contract of TIKNET, and the
  field on every control and selector in R and Python.
- Guide pages 3 (NONE and precentered, with the examples) and 9 (the twins, the two wrappers never write) on
  three surfaces, and the 2.1.0 NEWS of R (6 Changed, 9 Fixed, 2 New), by his word.
- The memory test of the ML methods (`test_ml_methods_memory.cpp`) failed under ASan since it exists. ASan's
  allocator counts its own bookkeeping in `malloc_zone_statistics` (wide SVD 1.24 x X against 0.33 x X), so five
  budgets failed, and the `asan-ubsan` preset compiled without optimization, so RidgeCV ran for more than 25
  minutes (11 minutes in a Debug build without a sanitizer). Under a sanitizer the test reads
  `__sanitizer_get_current_allocated_bytes()`, the bytes of the program alone, and measures the recorded growth.
  The preset compiles at `-O1`, as the AddressSanitizer documentation recommends: RidgeCV 44 s, the full C++ suite
  under ASan and UBSan 811 of 811 in 768 s (2,137 s before), without a report. No regular check ran the full
  suite under a sanitizer before (no CI job, no step of the platform round), and the local round has that step
  now.
- Platform round on the working tree (check folder build_2026-12-08a), green on every step: macOS with 811 C++
  tests, 3,945 R tests, 1,152 Python tests and the 13 guide examples, the manylinux wheels of CPython 3.10 to 3.14,
  the three CI jobs on Ubuntu arm64, the objects under clang 14 with libc++ and MinGW-w64, the C++ tests on Ubuntu
  x86-64 and the stand-in for CRAN's clang flavors. `cran_check` failed first on stale objects of an in-tree
  build in R/TRexSelector/src (R's make tracks no header changes, a new field of TRexControl), and after they
  went to the trash it gave Status OK (build_2026-12-08b), R-devel `--as-cran` the two NOTEs of the container.
  The selector baseline of 2026-12-07 is unchanged in all 40 configurations, and the guide examples of pages 3
  to 7 and 9 give the outputs of 2dcd4745 on three surfaces, the wall time aside.

### 2026-12-07

#### Fix: The screening grid, the lambda2 = 0 warning in C++, a temp-dir setter, guide pages 4 to 13

- The confidence grid of T-Rex+Screening takes the levels k * `ci_grid_step` below 1 as products. The running
  sum drifted (0.97600000000000076 for 0.976) and gave a step of 0.1 a stray eleventh level just below 1. The
  test `Bootstrap_ConfidenceLevelIsAMultipleOfTheStep` pins the levels by exact equality and fails on the
  old sum.
- C++ T-Rex+GVS and T-Rex+SPCA warn on `lambda2 = 0`, the T-LASSO without the ridge part, as R and Python
  did alone. T-Rex+SPCA warns once, and its T-Rex+GVS runs keep quiet through the new
  `trex::utils::logging::ScopedWarningsOff`. The bindings keep their catchable warnings and switch the C++
  line off for their constructor call, so the message appears once on every surface.
- `trexselector.utils.set_temp_dir()` and the R function `trex_set_temp_dir()` move the temporary files, the
  memory-mapped dummy matrices and the clustering files, as `TempDirManager::set_custom_temp_dir()` does in
  C++. The C++ guide named `set_global_temp_dir()` for the dummy files, which moves the clustering files
  alone.
- The guide walk (his proposals and his word on every point): page 4 gives one paragraph per dependency
  method, page 5 a table of the two penalties with their solvers and the two formalisms of the lambda2 rules
  (the elastic net of glmnet by CCD with `alpha = 0`, ridge regression by SVD), page 6 a shorter text with
  the dependent variables as on page 4, pages 9 to 13 the open review findings and questions, among them
  the false sentence on the strong rules of `ElasticNetCV` (its fits run without them). The section "The
  CRAN rule" left page 13, and page 9 links the T-solver demos at the folder with the README.
- The claim on FDR control is milder outside the guides as well: headers, docstrings, R help, READMEs,
  DESCRIPTION, CITATION.cff and the package metadata say "aims to control the FDR", and T-Rex+Screening
  "with an FDR estimate". Paper titles and the page 2 sentences on other methods stay.
- Platform round on the working tree (check folder build_2026-12-07a), green on every step: macOS with 754 C++
  tests, 3,733 R tests, 1,106 Python tests and `cran_check` OK, R-devel `--as-cran` with the two NOTEs of
  the container, the manylinux wheels of CPython 3.10 to 3.14, the three CI jobs on Ubuntu arm64, the
  objects under clang 14 with libc++ and MinGW-w64, the C++ tests on Ubuntu x86-64, and the stand-in for
  CRAN's clang flavors and the build without OpenMP.

### 2026-12-06

#### Investigation: the paired probe of the SD and VD grid, 2,878 of 2,880 pairs with the same selection

- Fabian started the probe that d731cd9c had prepared on 2026-12-06 at 23:41
  (notes/research/voting_grid_sentinel/probe_sd_vd): the selector sources of f09fdc2d against the tree at
  0753d014, 20 replicates, VD and SD with LARS, OMP and AFS, K = 20, 10, 24 and 50, three designs, the targets
  0.1 and 0.2, 2,880 pairs in 2.4 minutes.
- K = 20 and K = 10: 1,440 of 1,440 pairs with the same selection and `T_stop`. `v_thresh` reads the last
  level in the 1,196 pairs whose old run ended at the closing level, and is the same in all others.
- K = 24 and K = 50: 1,438 of 1,440 pairs with the same selection, all with the same `T_stop`. In 129 of them
  the same selection carries another regular `v_thresh`, because two levels of the old grid admitted the same
  counts.
- The two other pairs are both K = 24, LARS, the block design and the target 0.1 (VD trial 17, SD trial 9).
  The new run selects one variable more at the level 20/24, a null variable in both. The old levels 7 and 8
  both admitted the counts from 20 on, so no level stood for the variables of at least 21 experiments, and the
  old level 11 admitted 23, so the variables of all 24 experiments were reached through the closing level
  alone. The new grid has one level per count.
- Mean FDP 0.1300 and 0.1301 (VD), 0.1349 and 0.1349 (SD), mean TPP unchanged.

#### The SD sparsity calibration stops at its first feasible level

- Fabian on the cost of the calibration, which the probe of the voting grid had shown: "I am always interested
  into optimizing the algorithm." `calibrate()` tests the sparsity levels 1, 3, 7, 15, 25, 50 and 75 in
  ascending order on one random stream, 2,000,000 Monte Carlo draws of 2k indices per level, and recommends
  the first feasible one. The levels after it only fill the diagnostics table, and they hold 96 to 99 % of the
  draws when k = 1 or 3 is recommended. A profile on seven problems from p = 100 to p = 30,000
  (notes/research/sd_calibration_cost): 3.8 to 9.7 s for the full grid, 0.03 to 0.17 s with the grid cut after
  the recommended level, and the same recommendation in all seven.
- His choice among four options: the exact one, without a change of the method. `calibration::Options` has
  `stop_at_first_feasible` (default false, every level as before). `TRexSD::run()` and the constructor of the
  general SD solvers switch it on, since they read k, `rho_d` and `feasible`, and the table of
  `get_auto_calibration()` then ends at the recommended level. A run of `TRexSD` with `rho_d = 0` at
  n = p = 100 takes 0.05 s where it took 4.9 s, with the same selection and stopping time. Without a feasible
  level nothing is saved: on the block design of the grid probe (ten blocks with correlation 0.8) the
  calibration finds none, computes every level and keeps its 5 s.
- Three tests (`test_sd_tsolvers.cpp`): the stopped calibration gives the recommendation and the rows of the
  full grid for eight budgets and two tolerances, a case that stops at a later level (data from the raw output
  of the generator, a bounded search over the seeds of the draws, where about every second seed qualifies),
  and the selector and a solver with `rho_d = 0` against a direct call.
- Found by the first version of the test: two calls of `calibrate()` on the same data draw the same indices
  and still differ in the last bits. The pilot residual depends on the addresses of its temporaries on the
  BLAS build (relative differences up to 1e-14, twelve calls gave two values of the reach). The tests compare
  the counts exactly and the values within a relative 1e-10.
- Not part of the change, for a session on the mathematics: the number of draws does not follow L (the
  quantile rests on 10,000 exceedances at p = 100 and on one at p = 1,000,000), an exact tail for k = 1, and an
  own index draw (`std::uniform_int_distribution` costs 5 to 14 ns per draw depending on n, and its stream
  differs between the standard libraries). Seen on the way: on the data of the profile the calibration
  recommends k = 1 at n = 300 with p = 10,000 and with p = 30,000, while `trex_sd.md` reports k = 7 at that
  scale on the data of its study and names the reach criterion as insufficient (its open problem 1).

#### Fix: the SD and VD families take the voting grid of the T-Rex paper, on the 1/K lattice

- Fabian asked for a second look at his removal of the level 1 - eps (f09fdc2d). The audit found no harm. For
  relative occurrences on the 1/K lattice the removed level selected the same set as the level below it, the
  variables of all K experiments (checked in exact double arithmetic for K = 2 to 2,000), so plain T-Rex,
  T-Rex+GVS and the pilot of T-Rex+Tikhonov keep every selection and stopping time. T-Rex+DA reads its stop at
  1 - 1/K, as Algorithm 1 of its paper does, and the 560 paired runs of the study were read again: the same
  selections, and another `T_star` in 79 of the 480 T-Rex+DA runs. Two comments of `trex.hpp`
  (`get_voting_grid()`, `create_voting_grid()`) still named 1 - eps and now name the grid of the paper.
- His proposal: the same grid for the SD and VD families. The check of it found a defect of their own grid.
  `make_V_()` built a level as the sum `0.5 + i / K` (two roundings), which lies one unit in the last place
  below the tie for 88 of the 100 even K up to 200 (K = 24 at the levels 8 and 11, K = 50 at 9 and 21, K = 100
  at 18, 41, 42 and 43, while K = 20, 10 and 8 are clean). There a variable of exactly K/2 + i experiments
  passed the strict `Phi > v`. For K = 6, 24, 38, 54, 94, 96, 154 and 166 this is the top level 1 - 1/K, so
  the removal of the closing level alone would have let the early stop read the variables of K - 1
  experiments.
- His decisions: each level is the one division `(K + 2i) / (2K)`, as in `create_voting_grid()`, and the grid
  ends at its last level below 1. Without a feasible cell `v_thresh` is exactly 1, as in the AD family (it was
  the closing level 1 - 1e-12). `run()` refuses K below 2 with `std::invalid_argument`, as the AD selector
  does, since an empty grid would be read out of bounds (K = 1 ran before). The header of `trex_vd.hpp` lists
  the three points as deviations from the virtual-dummies reference.
- For K = 20, 10 and 8 the levels are the doubles they were, and the closing level was a second column of the
  set of all K experiments. Selections and stopping times stay, and `v_thresh` reads 0.95 where it read
  1 - 1e-12. For a K with such a tie a selection can change.
- Tests, three per family (`test_trex_vd.cpp`, `test_sd_tsolvers.cpp`): the grid for K = 20, 5, 2 and 24 with
  exact equality and the ties, `v_thresh = 1` without a feasible cell on the three execution paths (target 0),
  and K = 1 and 0 refused. All six failed on the old sources. With the closing level alone removed the grid
  test failed for K = 24 at the levels 7, 8, 10 and 11.
- A paired probe for Fabian to start (notes/research/voting_grid_sentinel/probe_sd_vd): the selector sources
  of f09fdc2d and of the tree in one program, VD and SD with LARS, OMP and AFS, K = 20, 10, 24 and 50, three
  designs, the targets 0.1 and 0.2. Its smoke run of two replicates gave 288 of 288 pairs with the same
  selection and `T_stop`.
- A first smoke run looked as if SD were slow. Fabian doubted that the grid could be the cause, and the
  measurement confirmed him. `TRexSD::run()` with `rho_d = 0` calibrates the dummy sparsity with 2,000,000
  Monte Carlo draws per level, 4.8 s per call at n = 100 whatever K and the solver are (unchanged since
  c150a218). With the sparsity handed over a run takes 3 ms against 10 ms of VD, so the probe calibrates once
  per data set.

#### The voting grid of the T-Rex paper, without the level 1 - eps

- Fabian's remark in the guide walk: a voting level of 1, as the occurrence figure of page 3 drew it, is the
  wrong way to show the selection. `create_voting_grid()` closed the grid with the level 1 - eps for every K,
  so a selection of the variables of all K experiments reported `v_thresh = 1 - eps`. The paper (Algorithm 2)
  ends the grid at 1 - 1/K. The 1.x versions hold 1 - eps for an even K only, through the rounding of
  `seq(0.5, 1 - eps, by = 1/K)`, which adds 1e-10 to its count and clamps the last point (K = 20 and 10 end
  with 1 - eps, K = 5 at 0.9). A first reading of the 1.x call took 1 - eps for a mere bound, and the new R
  test caught that.
- His decision after a measurement: the grid of the paper. `create_voting_grid()` stops at the last point
  below 1, the header, the R help of `voting_grid`, the Python docstrings and the stub say so, and a test on
  each surface pins the grid for K = 20, 5 (and 2 in C++) and `v_thresh` on the grid or exactly 1 for the
  empty selection.
- The measurement (notes/research/voting_grid_sentinel), the same data and seeds against HEAD and the working
  tree: plain T-Rex 80 of 80 runs with the same selection and `T_stop`. T-Rex+DA (BT, NN, AR1, EQUI, prior
  groups, BT with TOMP on AR(1), block and independent designs) 480 of 480 with the same selection, `T_stop`
  lower in 81 runs and higher in one. The penalized occurrences rarely reach 1, so the estimate at 1 - eps
  stayed at 0 and the T-loop ran to its bound in 48 of these runs.
- The VD and SD families build their own grid with 1 - eps and are not part of the change.

#### Guide walk: pages 2 to 8 reworked

- Page 2, "Dimensionality and FDR control" (was "Data dimensionality and FDR control"), distilled from section 2
  of Fabian's JSS manuscript: the data volume, the regimes with the map of the manuscript
  (`tools/figures/dimensionality_map.py`), other FDR methods (debiased lasso, e-BH, model-X knockoffs with the
  knockoff+ threshold, the knockpy documentation), the UK Biobank sizes of 2018, 2023 and 2024. Seven new
  entries of `references.bib`, checked against Crossref.
- Page 3, "The T-Rex selector", reworked from section 3 of the manuscript: the five steps with the scheme of
  the manuscript as Figure 1, a new Figure 2 (`tools/figures/enlarged_design.py`), the relative occurrence
  and the FDP estimate, the calibration with two tables of symbols, settings and fields, "Dummy generation",
  the L-loop strategies with the corrected study of fresh and grown dummies (0.5 points of TPR, FDR equal in
  eight of nine cells), and Figure 3 at `T_star` in green, orange and a dark dashed voting level. The figures
  `T-Rex_framework.png` and `predictor_matrix_with_dummies.png` are gone.
- Page 4, T-Rex+DA, point fixes: no "guarantee" in the opening, "the fifteenth of the default 20 thresholds",
  "the four methods and the prior groups", the study of the band named with the method AR1, the penalty of the
  last step as "fixed" against "recomputed", one sentence for the control, and a new section "T-Rex+DA in a small
  simulation" (25 trials of T-Rex, BT and AR1) in place of a seed search. A search over 400 data seeds
  (notes/research/guide_review/page04_seeds) had shown the single run of the page to be a rare draw.
- The stepwise and stagewise solvers never apply the exchangeable-tie band. "The path solvers ignore the option"
  names them now on the page and in the help of the three surfaces, and "the same FDR" of fresh and grown
  dummies reads "nearly the same FDR" in trex.hpp, the R help, the Python docstrings and cpp/README.md (0.5
  points of TPR).
- Pages 5 to 7: the grid position of the tuner explained, the IEN grids named, "Both tracks recover the two active
  groups on these data", the bootstrap sample of the screening, FDP and TPP of the screening run, the titles
  "T-Rex+Screening and the biobank screening" and "T-Rex+SPCA: sparse principal components", the thresholded
  example of T-Rex+SPCA with its non-zero loadings, and short-distance repetitions removed (Fabian's rule).
- R: `grid_index` of `lambda2_cv_diagnostics` counts from 1 and is `NA` without a tuner, as every other R
  position. The C++ warning on a boundary pick names the first or last grid point without a position.
- Fabian's idea: a correlation heatmap of the data on pages 3, 4, 5 and 7, so the reader sees the independence,
  the AR(1) band, the groups and the two factors before the selectors run.
- Page 7 cites the sparse PCA of Zou, Hastie and Tibshirani (2006) and `spca()` of the CRAN package elasticnet,
  whose ridge of 1e-6 T-Rex+SPCA keeps. Two new entries of `references.bib`. The section "Memory-mapped data"
  left the page, because page 11 covers it.
- Page 8, T-Rex+Tikhonov: the Tikhonov-net solver (TIKNET) written out, "aims to control" the FDR, the power
  rule as a function beside the field of the rules, the penalty matrix named `K_chain` in the example code, a
  new Figure 1 with the true coefficients and the chain Laplacian, and a sentence that both rules pick
  $\lambda_2 = 0$ on these data.
- Fabian's proposal: the headings "Choosing lambda2" of pages 5 and 8 carry the Greek symbol, as TeX on R and
  Python and as "λ₂" on C++, because Doxygen hands a formula in a heading to its navigation tree as raw TeX.
  C++ page 2 writes its regimes as "n ≥ p", "p > n" and "p ≫ n". The search box of the R vignettes shows the
  math of a heading in Unicode and still finds "lambda2" (`build_vignette_search_index.R`).
- A check of the 66 review findings of pages 5 to 8 against the sources found them resolved, apart from GVS on
  pages 7 and 8, which stays as it is (page 5 writes it out first). Page 6 writes out the FDP once, R links the
  memory-mapping page as Python and C++ do, and Python prints the confidence level in the short form of C++.

### 2026-12-05

#### One reference style on the three surfaces, and the landing pages and the first page of the guides reworked

- The guide walk that Fabian started on 2026-12-05. He reads the three guides in the browser from the landing
  pages on and proposes texts, and every change lands on the R, the Python and the C++ page alike.
- One reference style, IEEE with titles in sentence case (his choice). `tools/references/render_references.py`
  renders every entry with typographic quotes, an en dash in page ranges, the venue in italics and links for
  the DOI, arXiv and URL. The help pages, docstrings, header comments, READMEs, `inst/CITATION` and
  `PUBLICATIONS.md` take it from there as before. The R vignettes take it through the new pandoc filter
  `vignettes/ieee_refs.lua`, written by `tools/references/make_vignette_filter.py` and run after the citation
  step of pandoc (`citeproc: false` and both steps in `pandoc_args`). The Python guide takes it through a
  pybtex style in `docs/conf.py`, the C++ guide through `cpp/docs/tools/ieee_citelist.py` (was
  `add_doi_links.py`), which also numbers the citations in the order of their first use. The four renderings
  agree entry by entry.
- `tools/references/update_blocks.py` rewrites the rendered blocks of the sources after a change of the
  bibliography or of the renderer, 311 entries in 61 files. The vendored R sources, the man pages, the stubs
  and the knit R README follow through their own tools.
- `references.bib`. The book titles of the proceedings carry inner braces, "Terminating-Random Experiments"
  and "Writing R Extensions" keep their capitals, and the SciPy 1.0 paper is new, its fields taken from
  Crossref.
- The claim on the false discovery rate is milder. The landing pages and the first page say that the methods
  "aim to control" the FDR. The remaining places are listed by `notes/tools/audit/fdr_claims` and follow in
  the walk.
- The landing pages. The subtitle reads "Fast variable selection in high-dimensional settings, aiming to
  control the false discovery rate (FDR)". The first paragraph is shorter, the R page links the reference
  manual as PDF, the build sentence is the last bullet of "Reference", and Python and C++ gained a bullet on
  `CITATION.cff`.
- One look on the three guides. The text is 16 px (17.6 px in wide windows) in a left-aligned column of
  50 em, measured equal at two window widths.
- The first page, "Getting started". "What the package does" describes the method in four paragraphs, with the
  relative occurrence of a variable and the dummies as flagged null variables. A new section "The tools of the
  package" lists the six groups word for word the same on the three pages, the seven selector classes with
  their papers in place of the table of selectors. The installation explains the CRAN binaries and the build
  on Linux, the route from GitHub, the dependencies (Python names SciPy now) and OpenMP, which is optional and
  runs one thread by default. The first run selects exactly the three active variables on each page, as
  Python and C++ draw their data with the design of the R data set `Gauss_data` (coefficient 5). The same six
  result fields with the same comments, and the metrics summary, are shown on all three. "Choosing a solver"
  explains the families, with T-AFS between forward stepwise and the LARS-lasso path.
- `OPENMP.md` and the Python README no longer say that the wheels run on several threads out of the box. The
  default is one thread. `OPENMP.md` describes two more routes to OpenMP on macOS, an R that was built with
  OpenMP flags and the `~/.R/Makevars` route of mac.r-project.org.
- Open for Fabian. Python prints `v_thresh` as 0.9999999999999998 on the first page, which is question 1 of
  page 3. The synthetic data generators of C++ have no R or Python binding.
- No code of the library changed. The example program of the first C++ page draws its data with the new
  coefficient and prints the summary.
- Tests. C++ 741, R 3,722 and Python 1,103, unchanged. The platform round on the working tree passed all eight
  steps, and R CMD check --as-cran reports OK.

### 2026-12-04

#### R counts the path statistics from the all-zero start and gives the T-Rex+DA result of C++

- Two differences between R and the other two surfaces that the guide review found. Fabian decided both on
  2026-12-04: R follows C++ in the result of T-Rex+DA, and R returns the k + 1 values of the path statistics.
- The path statistics. `$get_rss()`, `$get_r2()`, `$get_cp()` and `$get_dof()` of the R T-solvers cut the first
  value, the one of the all-zero start, in every tagged version (v1.0.0 to v1.0.3), while `$get_beta_path()`
  of the same object kept its all-zero column. C++ and Python return every value. The R package lars counts
  as C++ does: a run of five steps gives five values of lambda and six of RSS, R2, Cp and df. R returns
  `get_num_steps() + 1` values now. This changes what R 2.0.3 returns, so NEWS.md lists it under "Changed".
- The help says the same on the three surfaces: the all-zero start first, then one value per step. The
  Doxygen briefs and the docstrings said "at each step" and gave no count.
- A probe over the sixteen solver classes, T-NCGMP in both variants, at two stopping times: the five getters
  and the columns of the coefficient path have `get_num_steps() + 1` entries in every case. The count is a
  test on each surface now, C++ over the fifteen classes of the typed solver test, Python over sixteen
  factories and R over its seventeen factory entries.
- The R vignette of the T-solvers takes the last k values of the four statistics beside the k values of
  lambda, as the C++ and the Python page do.
- The result of T-Rex+DA. `$get_result()` of R filled `FDP_hat_mat` and `Phi_mat` from the fields of the
  selector for every method. C++ and Python leave the two empty for BT, NN and prior groups, because the
  values of every correlation threshold are in the three arrays. R follows. The fields of the selector keep
  the two matrices at the reference threshold on each surface. `$get_result()` is new in R 2.1.0, so NEWS.md
  extends its entry under "New".
- A probe of the five methods gives the same shapes in R and Python. An R test pins them, as
  `test_trex_da.cpp` and `test_trex_da.py` did already.
- The comments of the R solver tests counted 21 factory entries. There are seventeen since the
  coordinate-descent family left.
- Found on the way, not changed and noted for Fabian. `get_lambda()` of `TSolverENET` returns k + 1 values
  for k steps, where the other path solvers return k and the help says one value per step. The first RSS of
  `TSolverENETAug` is not the centered sum of squares of the response (2,630.4 against 2,604.3 in the probe).
- Tests. C++ 741, R 3,722 and Python 1,103.

#### Fix: get_cp(sigma_hat_sq) compiles on a TSolverENET object

- `TSolverENET` overrides `get_cp()`, and the override hid the overload `get_cp(double sigma_hat_sq)` of
  `TSolverBase`. A call of the overload on an object of the class did not compile. C++ 1.0.3 has the same
  defect under the old name `getCp(double)`. Python and R were not affected, because their bindings call the
  method of the base class.
- The class names the overloads of the base class with a using-declaration. A test calls the overload on an
  object of the class and compares it with the call through the base class.
- Found by the new test of the count of the path statistics, which calls the five getters on every solver
  class.
- Tests. C++ 741, one more than before.

#### The guide pages 3 to 13 say the same on the three surfaces

- The fourth point that Fabian asked for on 2026-12-04, by his choice: the three surfaces are compared page by
  page, every plain discrepancy is fixed, and the content questions are collected for him.
- The comparison of the eleven pages gave about 190 findings (`notes/research/guide_review/pages_*.md`). The
  C++ and the Python guide mirrored each other closely. Nearly every finding was a place where the R vignette
  was shorter: a paragraph on the control, a table of the rules of a selector, the sentence on
  `get_result()`, a printed value.
- About 130 findings are applied, the kinds missing text, contradiction, code, order and style with a fix
  that the other surfaces determine. 36 guide files changed, most of all the eleven R vignettes.
- Four R vignettes (pages 5, 8, 10 and 12) wrote the penalty as `\lambda2` in formulas since the commit
  8782fdb5, where the rename of the argument had hit the math. They write the subscript again.
- Contradictions that are corrected, among others: the R page of T-Rex+DA named `trex_control()` for the tie
  band of a `trex_da_control()`, the R page of the screening described `avg_beta` as one column per
  experiment, the R page of T-Rex+SPCA named an argument `control` in the signature, the C++ page of
  T-Rex+GVS called `TIENET` the default of the IEN track, and two pages counted four solver namespaces where
  there are three.
- Examples that changed. The R example of the informed elastic net fixed `lambda2 = 1` and selected seven of
  the ten active variables against its own closing sentence. It leaves the penalty to the rule, as C++ and
  Python do, and selects the ten. The C++ example of the biobank screening calls `select()`, and the C++
  example on memory mapping calls `normalize_design()`, as the other two guides do. The Monte Carlo snippet of
  the page on parallelism has the same settings on the three surfaces.
- Not changed and collected for Fabian: 40 questions on the substance, one line each in
  `notes/research/guide_review/QUESTIONS_FOR_FABIAN.md`, and the findings whose fix is a choice, such as the
  data seeds of page 4 that differ per surface.
- Verified by a run before the platform round: the thirteen C++ examples, the cells of the thirteen Python
  pages and the code of the eleven R vignettes with the old names as errors.
- Tests. C++ 740, R 3,588 and Python 1,087, as before.

#### After the pass: one text for an error, one help text per solver, four small finds

- Fabian asked on 2026-12-04 for four points before the push of the day. This entry holds three of them, and
  the review of the guide pages has its own entry.
- The error texts. 176 error and warning texts of `cpp/src` started with a C++ name, 94 of them in the form
  `Class::method`, about 50 with the name of an internal building block, and 29 with a prefix put together at
  run time. By his choice they are reworded at the source, so a text reads the same on the three surfaces. A
  text starts with the public class or function name and a colon. A public method follows as `method()`, an
  internal method is left out, and an internal name gives way to public words: "lambda2 rule CV_*_IEN_CCD"
  for `ienet_cv_ccd` and `ien_gaussian`, "lambda2 rule CV_*_TIK_SVD" for `tikhonov_cv_svd`, "T-Rex selector
  (dummy generator)" for `DummyGenerator`, and the like. "PCA::get_means() called before fit()." reads
  "PCA: get_means() called before fit()." now. The enumerators of the scaling mode in the texts of the data
  normalizer stay, because R translates them. The tool is `notes/tools/audit/messages/reword_messages.py`.
- The help texts of the solvers. The class texts of the sixteen T-solvers had 94 to 1,624 characters in C++,
  103 to 384 in R and 43 to 98 in Python. By his choice each solver has one user text of three to six
  sentences on the three surfaces: what it computes, its penalty and options, and what a user has to know.
  C++ keeps its algorithm notes below the text. The R help had named T-NCGMP a "gradient" pursuit. The texts
  are written by `notes/tools/audit/api_parity/write_solver_help.py`.
- The SPCA selector before `select()`. Python raised an error and R gave `NULL`, where C++ and every other
  selector give the defaults of the result. Python and R give the empty result now, and the properties and
  fields read it.
- The private member `dummy_multiplier_LL_` of the T-Rex selector carried a doubled letter and is
  `dummy_multiplier_L_`.
- The Monte Carlo snippet of the page on parallelism ran its trials with seed -1, so its printed mean FDP
  changed with every build of the guide (0.018 to 0.029 in five runs). Each trial has a seed of its own on the
  three surfaces now.
- `R/TRexSelector/tools/zero_copy_reference.R` wrote the names of before the pass and no longer ran. It has
  the names of today, treats an old name as an error, and its record and its comparison agree.
- The help of the biobank selector of R named the removed argument `target_FDR_trex`.
- Tests. C++ 740 as before, R 3,588, 16 more, Python 1,087, 1 more.

#### The naming pass is closed: the three surfaces together

- This is step 5d-3 of the naming pass, the last one. The report is
  `notes/renaming_2.1.0/double_check/together.md`, and the closing is Section 12 of
  `notes/renaming_2.1.0/NAMING_2.1.0.md`.
- The eight controls agree in every field and every default on the three surfaces, from 15 fields of the
  solver options to 43 of the Tikhonov control. The default objects of R were read by a run, and the defaults
  that a derived C++ control sets in its constructor from the headers. C++ and Python keep the seven solver
  parameters in `solver_params`, and R takes them as arguments of the control, which stays.
- The name list against fresh dumps of the closing tree: 1,586 rows for C++, 2,353 for Python and 808 for R,
  none open. The old names: 80 names, 21 headers and the four deprecated members of the PCA warn once each in
  the C++ compile probe, the Python probe passes 897 uses, and the R probe passes every use.
- The report found the state fields of the selector objects, which the entry below closed.
- The strings of `method_used` of the biobank result stay, by Fabian's word of 2026-12-04: "Screen-TRex
  (ordinary)", "Screen-TRex (bootstrap-CI)" and "T-Rex (fallback)", the same on the three surfaces.
- What differs between the surfaces and stays has Fabian's word line by line: the names that are C++ only,
  `to_numpy()` and `lambda_` of Python, the constructor functions and the group word of the classes of R,
  `restore()` without arguments, `r_index` and the public fields of the T-solver objects of R,
  `reconnect(X, D)` of Python and R, and `counts()` and `selection()` as methods or as elements.
- The two lists that the naming plan had collected since 2026-11-17 are checked off, every line settled.
- The pass in numbers: one list of 991 rows with 718 names that change, C++ in nine sub-steps, Python in
  seven, R in eight, and the double check in six. 45 commits carry "Naming pass" in their headline. The old
  names stay for one release, and `MIGRATION.md` lists each one.

#### The state of the selector objects follows one rule on the three surfaces

- Found by the parity report of step 5d-3 (`notes/renaming_2.1.0/double_check/together.md`). The name list
  reads the state of a selector through `get_<name>()` in C++, a property in Python and an active field in R.
  The T-Rex and the Tikhonov selector followed the rule on the three surfaces (21 and 25 names). For T-Rex+DA,
  T-Rex+GVS and T-Rex+Screening R had the method fields on the object, 19 names, and C++ and Python had them
  in the result alone. The SPCA selector of C++ had no getter for its five fields.
- Fabian's word of 2026-12-04: "that makes sense, when we say we want to harmonize all three libraries". The
  rule holds without an exception now. Nothing is deprecated, and no computation changed.
- C++ gains 24 getters that read one field of the stored result each. `TRexDASelector`: `get_da_method_used()`,
  `get_corr_coef_used()`, `get_rho_grid()`, `get_rho_thresh()`, `get_FDP_hat_array_bt()`,
  `get_Phi_array_bt()`, `get_R_array_bt()`. `TRexGVSSelector`: `get_gvs_type()`, `get_lambda2_used()`,
  `get_num_groups()`, `get_hc_linkage_used()`, `get_assigned_groups()`, `get_group_labels()`.
  `TRexScreeningSelector`: `get_estimated_FDR()`, `get_bootstrap_used()`, `get_confidence_level()`,
  `get_corr_coef_used()`, `get_avg_beta()`, `get_dummy_betas()`. `TRexSPCASelector`: `get_Z()`, `get_V()`,
  `get_active_sets()`, `get_adjusted_explained_variance()`, `get_cumulative_explained_variance()`.
- Python gains the 19 properties of the same names on `TRexDASelector`, `TRexGVSSelector` and
  `TRexScreeningSelector`. Its SPCA selector had its five already. R did not change.
- Before `select()` a new getter gives the default of the result, as the getters of the T-Rex selector do.
- The pages on the four selectors of the C++ guide and on three of the Python guide say so in one sentence.
- The three package checks of the naming pass hold the rule from now on: a field of the result of a selector
  without its getter, property or active field is a find. On the dumps of before this change they reported
  24 names for C++ and 19 for Python, and none on the dumps of today.
- Tests. C++ 740, 4 more, Python 1,086, 5 more, R 3,572 as before.

#### The texts: the word control in the guides, one spelling, the pin of libomp

- This is step 5d-2 of the naming pass, the texts, as Fabian approved it on 2026-12-04
  (`notes/renaming_2.1.0/STEP5D_DESIGN.md`).
- The locals of the three guides take the word of the name list, 241 places in 25 files. `ctrl` is `control`,
  a local with a prefix keeps the prefix, such as `pilot_control` and `bt_control`, and two take the word of the
  API, `tikhonov_control` and `biobank_screening_control`. The helper `control()` of the Python page on
  parallelism is `make_control()`, because a local has its old name now. The pages print what they printed.
- Every text writes "neighbor", 89 places in 28 source files. The help pages and the Python stub were written
  again from them. Two error texts of the clustering are among the places, "nearest-neighbor search undefined"
  and "no active nearest neighbor". HISTORY.md and the sections of the released versions in NEWS.md keep their
  spelling, because they are closed records.
- Four R scripts under `cpp/tests/validation` have the names of today: the two scripts of the SPCA
  comparison, the comparison of the elastic-net solvers and its helper `ts_demo_utils.R`. The helper called
  four metric functions that the package no longer has. The report of step 5c had named three scripts.
- The four scripts were NOT run, because they read files that the C++ validation programs write. Each of
  their calls of the package was tried once on small random data with the old names as errors. The try showed
  that `trex_gvs_control()` refuses `solver_type = "TLARS"` for the type `"EN"`. The old scripts passed that
  solver in a base control that the selector did not read, so the argument left the calls.
  `diag_bt_dendro_compare.R` calls `trex()` of the 1.x versions on purpose and did not change.
- `cpp/docs/examples/CMakeLists.txt` pins libomp to the stable Homebrew link, as `cpp/CMakeLists.txt` does,
  by Fabian's word. CMake found the library through the compiler under a path with the version of LLVM, and a
  Homebrew upgrade removes that path, which stopped a round on 2026-12-04. Checked on a fresh cache and on the
  old one.
- Tests. C++ 736, R 3,572 and Python 1,081, as before.

#### The getters of the R PCA stop before fit()

- Found in step 5d-1: `$get_scores()`, `$get_loadings()` and `$get_explained_variance()` of `ml_pca()` returned
  `NULL` before `$fit()`, where C++ and Python throw. Fabian's word of 2026-12-04: "yes, support parity".
- The three getters stop with the text of the library, such as "PCA::get_scores() called before fit().", and
  `$transform()` stops with its text in place of the one of `stopifnot()`. `$get_means()` and `$get_norms()`
  stopped already, because they read the C++ object.
- An object of the deprecated call `ml_pca(X, M)` keeps `NULL` before `$fit()` for its one release, because
  that shape behaves as before.
- Tests. R 3,572, 3 more. C++ 736 and Python 1,081 did not change.

#### Fix: the text of screen_phenotype() names the construction of the selector

- Found in step 5d-1. `screen_phenotype()` of the C++ biobank selector stops for a selector that was
  constructed on a response matrix. Its text said "called without Y matrix", the opposite. It says "called on
  a selector with a response matrix Y. Use screen_phenotypes() instead." now. The check itself was right.
- Only C++ reaches the text. `select()` of R and of Python chooses the method by the response.
- The help of the two methods names the construction that each one refuses. The test of the two calls reads
  both texts.

#### The PCA takes its data in fit() on the three surfaces

- This is step 5d-1 of the naming pass, the library and its bindings, as Fabian approved it on 2026-12-04
  (`notes/renaming_2.1.0/STEP5D_DESIGN.md` and `STEP5D1_DESIGN.md`). The name list gives the PCA the settings
  in the constructor and the data in `fit()`. Python had this shape, and C++ and R take it now.
- C++. `PCA(center, normalize, n_threads)` takes the settings, and `fit(X, M)` preprocesses `X` in place and
  returns the `PCAResult`. `restore()` takes no argument, because the object knows the matrix of its fit, and
  the argument of `transform()` is `X_new`. A second `fit()` gives the matrix of the first one back and fits
  the new data, by Fabian's word. Every getter throws before `fit()`. `fit_read_only(X, M)` fits a matrix that
  is never written and requires `center` and `normalize` off. It replaces the factory `PCA::read_only()`.
- The old shape stays for one release as `[[deprecated]]`: the constructor with `X` and `M`, `fit()` without
  arguments, `restore(X)` and `PCA::read_only()`. One test in `test_utils_deprecated_names.cpp` holds it.
- The values did not change. The reference test of the ML methods was recorded with the class of d367af0b
  and read by the new class on its three shapes, and every byte agreed. T-Rex+SPCA calls the new shape.
- Python binds the class of the library in place of its wrapper `PyPCA`. `fit(X, M)` takes a read-only array,
  such as a memory-mapped array opened for reading, and fits it without a write when both settings are off.
  `restore()` before `fit()` does nothing, where it raised an error before.
- R. `ml_pca(center, normalize, n_threads)` takes the settings, and `$fit(X, M)` returns the result, a list of
  the class `PCAResult`, by Fabian's word. A memory-mapped file opened in `"READ_ONLY"` mode is fitted without
  a write when both settings are off. The object holds a memory-mapped matrix from its `$fit()` on, and a
  second `$fit()` gives the hold of the first matrix back, so `mem_close()` of that matrix runs.
- The old call `ml_pca(X, M)` stays for one release, warns and behaves as before. The glue does not call the
  deprecated functions of C++, because their compiler warning would stand in the install log of the package.
  The fit of the old shape runs at construction, and `$fit()` without arguments hands it out once. The new
  table `.OLD_CALL_SHAPES` of `R/deprecated.R` holds the call, and the migration data are exported from it.
- `TRexBiobankScreeningSelector` of C++ gains `select()`, the method that R and Python have, by Fabian's
  word. It returns one result per phenotype, and `screen_phenotype()` and `screen_phenotypes()` stay.
- The C++ constructors of `ElasticNet`, `ElasticNetCV` and `RidgeCV` take `n_threads` behind `low_memory`, as
  R and Python do. Without the argument the budget is the default budget of the library, as before.
- The pages on the ML methods of the three guides show the new shape, and the R vignette on memory mapping
  fits its matrix in `$fit()`. `MIGRATION.md` lists the calls with a new shape in its C++ part and its R part.
- Tests. C++ 736, 1 more, R 3,569, 75 more, Python 1,081, 4 more.

#### Investigation: the metrics follow the convention 0/0 = 0

- Fabian asked on 2026-12-04 whether the FDP and TPP measures follow the convention 0/0 = 0. They do, on the
  three surfaces. R and Python hand their arguments to the functions of `trex::metrics`, and these return 0 for
  an empty selection (`fdp()`, `precision()`, `fdp_dense()`), for an empty true support (`tpp()`, `recall()`,
  `tpp_dense()`) and for two zeros (`f1_score()`). A run of the same cases in C++, R and Python gave the same
  values. `FDP_hat` of the selectors is 0 for a voting threshold that selects nothing.
- One estimate is 1 for an empty selection by its formula: `estimated_FDR` of T-Rex+Screening is
  1 / max(1, R). Its numerator is 1, so it is no case of 0/0, and it did not change.
- The tests did not hold every case. C++ lacked the TPP under an empty true support, R the dense TPP without
  an active variable, and Python four cases. The Python test of the precision of an empty selection read the
  type of the value alone, and its comment allowed 1. One test with the same cases holds the convention on
  each surface now.
- The help of `precision()` and `recall()` in C++ gives the formula with max(., 1), as `fdp()` and `tpp()` do.
- Tests. C++ 735, 1 more, R 3,494, 17 more, Python 1,077, 1 more.

#### The double check of R

- This is step 5c of the naming pass, the double check of the R package against the name list, as Fabian
  approved it on 2026-12-03 (`notes/renaming_2.1.0/STEP5_DESIGN.md`). A library with the package of the tree
  was dumped with its internal classes and the arguments of their methods. `check_package.py` read the list
  files of R and the migration data against the dump, and 761 rows agreed. Each of the 61 exports of 2.0.3 is
  exported today, and no argument, method or field of 2.0.3 is left without a transition. A run probe used
  every old name of the migration data once on real objects, 191 uses, and each warned with "X is deprecated.
  Use Y." and gave the result of the new name. The report is `notes/renaming_2.1.0/double_check/r.md`.
- Four arguments take the name of the three surfaces, by Fabian's words of 2026-12-04, and the old names warn
  for one release. `$fit()`, `$fit_transform()` and `$fit_transform_inplace()` of the two scalers take
  `thresh`, which was `threshold`. Their `$inverse_transform_inplace()` takes `X_scaled`, which was `X`.
  `trex_set_num_threads()` takes `n_threads`, which was `n`. R completes `X` to `X_scaled` and `n` to
  `n_threads` before a function runs, so the old name is read from the call as it was written.
- `ml_lp_norm_scaler(norm_type = )` takes `"L1"` and `"L2"` in any case, the enumerators of C++ and Python, and
  `$get_norm_type()` returns the string. The numbers 1 and 2 warn for one release.
- `trex_da_control(da_method = )` takes `"PRIOR_GROUPS"`, as C++ and Python do. The library refuses the method
  without `prior_groups`, and a selector sets it itself when they are supplied, so no run changes. The parity
  check of 2026-11-17 had found the difference.
- `mem_release_residency()` is new in R, the function that Python got in step 5b. The vignette on memory
  mapping and the C++ guide page show a design written block by block, as the Python page does.
- `mem_info()` returns a list of the class `MemoryMappedMatrixInfo` and `$compute()` of `ml_svd()` a list of
  the class `SVDResult`, the names of the name list. Both print as the other records do. No read changes.
- roxygen ran with the message "Block must have a @name" in every round, from a comment block of the glue
  without a function. The block left. The glue arguments `tik_control_list` and `screen_control_list` are
  `tikhonov_control_list` and `screening_control_list`, and `threshold` of the scaler glue is `thresh`. The
  help of `trex_control(ncgmp_variant = )` names the enumerators `LINE_SEARCH` and `FULLY_CORRECTIVE`.
- `MIGRATION.md` lists the four arguments and the two numbers. `make_migration.py` names the methods of a
  class as `$fit()` of its classes.
- Settled for the steps that follow, by Fabian's word. `restore()` without arguments, `r_index` of three
  getters and the fields `X`, `D`, `y` and `ptr` of the T-solver objects are R's own and stay.
  `bt_selection_mode` keeps its two spellings, because the argument is deprecated. The shape of the PCA waits
  for step 5d. Three R scripts under `cpp/tests/validation` still use names of before the pass. They read
  files that the C++ validation programs write, so they are not part of this step.
- Tests. R 3,477, 66 more: the old argument names of the scalers and of the thread budget with an equal
  result, the norm as a string and its numbers with a warning, `"PRIOR_GROUPS"` with and without its groups,
  `mem_release_residency()` on a file filled block by block, and the classes of the two records. C++ 734 and
  Python 1,076 do not change.

#### Fix: get_norm_type() of the R Lp-norm scaler returns 1 and 2

- Found in step 5c, the double check of R. `$get_norm_type()` of the scaler of `ml_lp_norm_scaler()` returned
  0 for the L1 norm and 1 for the L2 norm, the positions of the two enumerators in C++, while its help says "1
  for L1, 2 for L2" and the argument `norm_type` takes 1 and 2. The glue returns 1 and 2 now. The versions
  2.0.0 to 2.0.3 have the defect. The scaling was not affected, and Python and C++ return their enumerator.
- No test read the getter. One reads it now for both norms and for the default.
- Tests. R 3,411, 3 more. C++ 734 and Python 1,076 do not change.

#### The double check of Python

- This is step 5b of the naming pass, the double check of the Python package against the name list, as Fabian
  approved it on 2026-12-03 (`notes/renaming_2.1.0/STEP5_DESIGN.md`). A wheel of the tree was dumped with and
  without its old names. `check_package.py` read the nine list files of Python and the migration data against
  the dumps, and 2,262 rows agreed. Each of the 157 public names of the modules of 1.0.3 is a name today or an
  old name that warns, and no member, enumerator or constructor keyword of 1.0.3 is left without a transition.
  A run probe used every old name of the migration data once, 888 uses, and each warned with "X is deprecated.
  Use Y." and gave the result of the new name. The report is `notes/renaming_2.1.0/double_check/python.md`.
- Three arguments take the name of the three surfaces, by Fabian's word of 2026-12-04, and their old keywords
  warn for one release. `fit()`, `fit_transform()` and `fit_transform_inplace()` of `ZScoreScaler` and
  `LpNormScaler` take `thresh`, which was `threshold`. `inverse_transform()` and `inverse_transform_inplace()`
  of `LpNormScaler` take `X_scaled`, as `ZScoreScaler` does, which was `X_normed`. `Ridge.solve()` takes
  `lambda_`, which was `lambda_val`, because `lambda` is a keyword of Python. `MIGRATION.md` lists the three.
- `MemoryMappedMatrix.release_residency()` is new in Python. It writes the changed pages to the file and lets
  the system drop the pages of the mapping from memory, while the matrix and its views stay valid. C++ had the
  method, and the library calls it for its own dummy matrices. A user who fills a large file block by block had
  no way to release the written pages but to close the matrix. R follows in step 5c.
- An old keyword of a static method leaves the method static. `Ridge.solve()` is the first of this kind.
- Four guide pages named a local variable like an old name of the package. They read `gvs_control`,
  `biobank_screening_control`, `spca_control` and `R_mat` now. The page on memory mapping shows a design
  written block by block with `release_residency()`.
- `tools/migration/make_migration.py` names the classes that an old keyword belongs to. It called every class
  with such a method a T-solver.
- Settled for the steps that follow, by Fabian's word. The Python `PCA` keeps its shape, with the data at
  `fit(X, M)` as the name list says, and C++ and R take that shape in step 5d with their old constructor for
  one release. `get_folded_sums()`, `get_group_sums()` and the four accessors of the memory-mapped matrix that
  return a pointer or an Eigen::Map stay C++ only. The name list has the rows of the types that the pass
  added, `MetricsSummary`, `MemoryMappedMatrixInfo` and `NormalizedDesign`.
- Tests. Python 1,076, 2 more: the old keywords of the scalers and of the ridge solver with an equal result,
  and `release_residency()` on a file filled block by block, with a live view, on a file opened for reading
  and on a closed matrix. C++ 734 and R 3,408 do not change.

#### The parameters of C++ follow the word rules

- The double check of Python compared its parameter names with those of C++, and four parameter names of C++
  differed from the name list or from R and Python. Step 5a had scanned the names of types, members and
  functions and no parameters of methods. `check_package.py` scans them now, and a fresh dump shows no other
  parameter that breaks a word rule.
- `fit()`, `fit_transform()` and `fit_transform_inplace()` of the scalers take `thresh`, the word of the list
  for a threshold. The parameter was `threshold`.
- `inverse_transform()` and `inverse_transform_inplace()` of the scalers take `X_scaled`, the name that Fabian
  chose for the three surfaces on 2026-12-04. The parameter was `X_transformed`.
- `LpNormScaler` takes `norm_type`, as R and Python do. The parameter was `norm`.
- `gvs_lambda2_power_rule()` takes `gvs_control` and `tikhonov_lambda2_power_rule()` takes `tikhonov_control`.
  The parameter was `ctrl` in both.
- No call changes, because C++ passes these arguments by position. Python follows in step 5b and R in step 5c.
- Tests. C++ 734, R 3,408 and Python 1,074 do not change.

### 2026-12-03

#### C++ has what R and Python had

- The double check of C++ found nine methods and functions that R or Python have and C++ lacked, although the
  name list says the pass closes such a gap. By Fabian's word they come to C++, and the bindings call the
  library instead of building them (`notes/renaming_2.1.0/double_check/QC_DESIGN.md`).
- The scalers `ZScoreScaler` and `LpNormScaler` have `transform()`, `fit_transform()` and `inverse_transform()`,
  which return a copy beside the in-place forms. `ElasticNet` has `fit_grid()`, the name of R and Python for the
  grid overload of `fit()`. `PCA` keeps the scores `Z` of `fit()` and gives them through `get_scores()`, in Python
  too. `MemoryMappedMatrix` has `write_block()`, which refuses a wrong shape, a block outside the matrix, a file
  opened ReadOnly and a closed matrix.
- `agglomerative_cluster()` is a function of the library. It takes rows as objects and copies the data once into
  the contiguous layout of the engine, as R did, so the heights of R, Python and C++ are equal bitwise. Python
  used a lazy transpose, and a probe on 39 cases found the same merges with heights that differed in the last
  bits. A second form reads a memory-mapped matrix without a copy, and Python takes such a matrix now as R does.
- `normalize_design()` is a function of the library. It returns a `NormalizedDesign` with the normalized copies
  `X` and `y` and their `params`, a `NormalizationParams` with `scaling_mode`, `X_means`, `X_scales` and `y_mean`,
  on the three surfaces. Python returned a dict and R a flat list without `scaling_mode`. The reads of the
  earlier form warn for one release and give the value at the new place, `d["X_means"]` in Python and
  `d$X_means` in R. Different numbers of rows in `X` and `y` are refused now.
- `TRexTikhonovResult` holds `dummy_clusters`, the record of `get_dummy_clusters()`, on the three surfaces.
- The guides of the three surfaces show `normalize_design()`, and `MIGRATION.md` lists the old reads.
- Tests. C++ 734, 8 more, R 3,408, 19 more, Python 1,074, 10 more.

#### The double check of C++

- This is step 5a of the naming pass, the double check of the C++ package against the name list, as Fabian
  approved it on 2026-12-03 (`notes/renaming_2.1.0/STEP5_DESIGN.md`). A fresh dump of the headers passed the
  seven checks of the C++ sub-steps without a fault. The new check `check_package.py` read the twelve files of
  the list and the migration data against it, and 1,492 rows agreed. A compile probe showed that each of the 80
  old type names, enumerations and enumerators warns once, and that each of the 21 old header paths prints its
  message. The report is `notes/renaming_2.1.0/double_check/cpp.md`.
- `TSolverTIKNET` takes the Tikhonov matrix as `tikhonov_K`, the name of R, of Python and of the list. The
  parameter was `tikhonov_matrix`. A call by position does not change.
- Comments of the library and the tests named eleven old names: `TSolver_Base`, `SolverOptions`,
  `TLASSO_Solver.hpp`, `beta_mat` for `avg_beta`, `lambda2_cv` for `lambda2_cv_diagnostics`, `permuteInto()`,
  `memoryBytes()`, `getNorms()`, `getExplainedVariance()`, `getBetaPathSparse` and `max_clusters` for
  `num_groups`. They name the new ones now. The comment of `ncgmp_variant` names its two enumerators.
- The guide example of T-Rex+GVS names its control `gvs_control`.
- Found for the next commit, by Fabian's word: C++ gains the methods and functions that R or Python have and
  C++ lacked (the copying `transform()` of the scalers and its two siblings, `get_scores()` of `PCA`,
  `fit_grid()` of `ElasticNet`, `write_block()` of `MemoryMappedMatrix`, `normalize_design()` and
  `agglomerative_cluster()`), and `TRexTikhonovResult` gains `dummy_clusters`.
- Tests. C++ 726, R 3,389 and Python 1,064 do not change.

#### The migration guide has its R part

- This is step 8 of the naming pass in R, the last one, as Fabian approved it on 2026-12-03
  (`notes/renaming_2.1.0/R8_DESIGN.md`). `MIGRATION.md` has a part for R next to those of C++ and Python: what
  to expect, then the functions, the classes and their functions, the class names of the T-solvers, the methods,
  the fields, the arguments, the values, the objects, the elements of the records and the names without an
  alias.
- Every old name of R stands in a table of `R/deprecated.R` now (decision R-b of 2026-12-01). The constructor
  keywords of step 6b, which the seven `initialize()` calls held, moved into the table
  `.CONSTRUCTOR_ARGUMENTS`, which `.constructor_arguments()` reads, so `.old_names()` returns eleven tables.
- `tools/migration/names_r.json` is the R data of the guide. `tools/migration/export_names_r.R` writes it with the
  builder `R/TRexSelector/tests/testthat/helper-migration.R`, a small JSON writer in base R, because R has no
  JSON package among its dependencies. The test `test-migration.R` compares the file with the package where the
  repository is around, as the Python test does. R CMD check has no repository, so it skips this comparison and
  still checks that the data holds every old name of the tables.
- The reference index of pkgdown holds every help page in one of its five sections. The URL of the
  documentation site stays out of DESCRIPTION until the site is live, because R CMD check reports a URL that
  does not answer (Fabian).
- The last sweep: `notes/tools/audit/old_names_r/scan_old_names.R` reads the tables and reports a use of an old
  name with R's parser, by rule. It found none in the code, the help examples, the tests, the vignettes and
  README.Rmd. The 43 finds it lists are test data, lists of the tests, the `grid` of the pilot record and the
  tests that use an old name on purpose, recorded in `known_ok.txt` next to it.
- Tests. R 3,389, 14 more: the migration data agrees with the package and holds every old name of the tables,
  and the tables are eleven. C++ 726 and Python 1,064 do not change.

#### The R selectors give their results, print, and the biobank statistics come to R and Python

- This is step 7c of the naming pass in R, the results, the last part of R7. Fabian approved its design on
  2026-12-03 (`notes/renaming_2.1.0/R7C_DESIGN.md`): the compact print, a result with the fields of the C++
  result alone, the empty state before `select()`, and `get_statistics()` as a method in R and Python.
- `$get_result()` of the six selectors with `select()` returns the result as a plain list of the class of the
  C++ library (`TRexResult`, `TRexDAResult`, `TRexGVSResult`, `TRexScreeningResult`, `TRexTikhonovResult`,
  `TRexSPCAResult`) with the fields of that result in their order. It is built in R from the fields, holds no
  pointer and survives `saveRDS()` and the return from a parallel worker, which RA4 of design A asked for.
- The selector objects print one header line with the class, the method, n, p and the target, then the
  selection and the stopping times, or a line that asks for `$select()`. The records and the results print
  their class and one line per element through one method of the shared class `trex_record` (U17), an array
  by its size.
- C++ had `TRexBiobankScreeningSelector::get_statistics(results)`, which R and Python lacked. R has
  `$get_statistics(results)`, whose glue hands the records to C++, and Python binds
  `TRexBiobankScreeningStatistics` and `get_statistics(results)`. Both take one record or a list of them. The
  three screening guides name the method.
- Tests. R 3,375, 147 more, in the new file test-results.R: the result of every selector with the class, the
  names and the values of its fields, the empty state, the round trip through `saveRDS()`, the print of the
  selectors and of the records, and the statistics against the counts of the records. Python 1,064, one more for
  `get_statistics()`. C++ 726 does not change.

#### The R selectors and their records have the names of C++ and Python

- This is step 7b of the naming pass in R, the state of the selectors, as Fabian approved it on 2026-12-03
  (`notes/renaming_2.1.0/R7_DESIGN.md`, Section 4a). 22 active fields take the names of C++ and Python:
  `dummy_multiplier_L`, `FDP_hat_mat`, `Phi_mat`, `Phi_prime`, `R_mat`, `max_dummy_multiplier`,
  `use_max_T_stop`, `tloop_stagnation_stop`, `X_means` and `X_scales` of every selector, `corr_coef_used` and the
  three arrays with `_bt` of T-Rex+DA, `assigned_groups`, `num_groups` and `hc_linkage_used` of T-Rex+GVS,
  `avg_beta`, `bootstrap_used` and `corr_coef_used` of T-Rex+Screening, `adjusted_explained_variance` and
  `cumulative_explained_variance` of T-Rex+SPCA. The old names stay for one release and warn (`.OLD_FIELDS`).
- Every selector has the field `T_star`, the stopping time of the selection, which R lacked. The glue reads it
  from `get_T_star()` of C++.
- The records have an S3 class each, the names of C++ and Python and their shape, built in the glue:
  `Lambda2CVDiagnostics`, `Lambda2PilotResult`, `Lambda2PowerRuleResult` with `Lambda2Probe` and
  `Lambda2PickInfo`, `DummyClusters` and `TRexBiobankScreeningResult`. The pick of the pilot and of the power
  rules is a record of its own (`pick`), and the power rule result holds the values of the methods `counts()`
  and `selection()` of C++ and Python as elements. Every record also has the class `trex_record`, whose `$` and
  `[[` methods give an old element name its value at the new place with a warning, for one release
  (`.OLD_ELEMENTS`). `grid` of a power rule result gives the `lambda2` of its probes. `names()` shows the new
  names alone.
- The help of the fields and of the records names the new elements, each class page lists the old field names
  as deprecated, and the help of the biobank screening names the target `tFDR`, which still named
  `target_FDR_trex`.
- Tests. R 3,228, 135 more: every old field warns and gives its new field, `T_star` is the stopping time of the
  selection, the records have their classes, names and shape, and every old element name warns through `$` and
  `[[`. The tests and the vignettes read the new names, and the tests of the power rules read the selection,
  the probes and the pick in their new places. C++ 726 and Python 1,063 do not change.

#### The R selectors have their functions

- This is step 7a of the naming pass in R, the construction of the selectors. Fabian approved the design of R7,
  `notes/renaming_2.1.0/R7_DESIGN.md`, on 2026-12-03 and cut it in three: the construction, the state and the
  results. Seven functions construct the selectors, `trex_selector()`, `trex_da_selector()`,
  `trex_gvs_selector()`, `trex_screening_selector()`, `trex_biobank_screening_selector()`,
  `trex_spca_selector()` and `trex_tikhonov_selector()`, as design A of 2026-11-14 has it. They take the
  arguments in the order of C++ and Python, `(X, y, tFDR, <method>_control, seed, verbose)`, and a control of
  `NULL` takes the default control.
- The R6 generators are internal (`.TRexSelector` and the others) and keep the class names, so `class(sel)`
  does not change. The exported class names are shims for one release. `TRexSelector$new()` and the others
  warn and keep the old order of the arguments and the old keywords of step 6b. A class of a user that inherits
  from a selector class keeps working with the warning.
- `trex_gamma_to_k()` and `trex_build_group_centering_k()` have the names `trex_gamma_to_K()` and
  `trex_build_group_centering_K()`, with the K of the papers, and the old names warn. Their help pages change
  their file names in case alone, so they moved with `git mv`, because a file system without case would merge
  the two names.
- The tests, the vignettes, README.Rmd and the examples construct the selectors with the functions. The
  getting-started vignette names the functions in its list of the selectors and in its table of the variants.
- Tests. R 3,093, 85 more: every selector has its function and the class name warns at `$new()` with the same
  run, the functions take the arguments of C++ and Python in their order, a control of `NULL` takes the default
  control, a class of a user inherits from a selector class, and the two old names of K warn. The tests of step
  6b that call `$new()` with old keywords expect the warning of the class as well. C++ 726 and Python 1,063 do
  not change.

#### Every R selector takes one control

- This is step 6b of the naming pass in R, the shape of the controls, the second half of the R6 design that
  Fabian approved on 2026-12-02 (`notes/renaming_2.1.0/R6_DESIGN.md`). The control functions of the methods
  take the arguments of `trex_control()` behind their own, so each selector takes one control, as the control
  classes of C++ and Python do. `trex_spca_control()` takes the arguments of `trex_gvs_control()` as well, and
  `trex_biobank_screening_control()` those of `trex_screening_control()`.
- The solver defaults follow the C++ constructors: `"TENET"` for `trex_gvs_control()` and
  `trex_spca_control()`, `"TIKNET"` for `trex_tikhonov_control()`. `lambda2` of the GVS, SPCA and Tikhonov
  controls and `tenet_aug_use_lars` of the GVS and SPCA controls keep the meaning of their method, because the
  C++ selectors read their own fields there. The glue parses the base fields of each list into the base part of
  the library control and skips these two names for those controls. `with_base_control()` and the run structs
  `GVSRunControl` and `TikhonovRunControl` leave the glue.
- The cut. `control` of the DA, GVS, screening, Tikhonov and biobank constructors and of the two power rules,
  `screen_control` of the biobank constructor and `target_FDR_trex` of `trex_biobank_screening_control()` are
  gone. Each stops with an error that names the new way, and so does an old call by position that puts a
  control behind the last argument. The target of the biobank fallback is `tFDR` of the constructor (default:
  0.1), as in C++ and Python.
- The keywords are named by the type of their control: `trex_control` of `TRexSelector$new()`,
  `spca_control`, `screening_control`, `tikhonov_control` (also of the Tikhonov power rule) and
  `biobank_screening_control`. The old names stay for one release and warn. `trex_control = trex_control()`
  would be a recursive default argument in R, so the default of `TRexSelector$new()` is `NULL`, which takes
  `trex_control()`.
- The solver checks of the GVS and Tikhonov selectors read `solver_type` of the method control, and the help
  of both selectors, of `trex_gvs_control()` and of the GVS power rule names the solver of the one control.
- The tests and the vignettes pass one control. A sweep merged an inline `trex_control()` into the method
  control, and the cases with a shared control variable were rewritten by hand. The tests of the base control
  of the GVS and Tikhonov selectors became tests of `solver_type` of their control. The vignettes of T-Rex+GVS,
  T-Rex+Screening and T-Rex+Tikhonov describe the one control.
- Tests. R 3,008, 37 more: the base settings on every method control, the old keywords with their warning
  and an equal run, and the errors of the cut controls, of an old call by position, of an old name beside its
  new one and of an unknown argument. C++ 726 and Python 1,063 do not change.

### 2026-12-02

#### The R controls have the names of C++ and Python

- This is step 6a of the naming pass in R, the renames of the controls. Fabian approved its design,
  `notes/renaming_2.1.0/R6_DESIGN.md`, on 2026-12-02 and cut R6 in two, the renames first and then the flat
  shape with the cut of `control`. `trex_screen_control()` and `trex_biobank_control()` are
  `trex_screening_control()` and `trex_biobank_screening_control()`, and sixteen arguments of the control
  functions have the names of C++ and Python, such as `solver_type` and `opt_thresh` of `trex_control()`. Each
  old name stays for one release and warns.
- The enumerated arguments of the controls take the enumerators of C++ and Python in any case through
  `.match_enum()`, and the lists hold them in upper case. The dummy types `"StudentT"`, `"UniformSphere"` and
  `"ConstrainedSparseRademacher"` and the SPCA mode `"ActiveSet"` differ by more than case and warn as old
  values. The control function refuses an unknown string now, where the glue refused it before, and `"WARD"`
  keeps its reason through `.match_linkage()`.
- `ncgmp_variant` of `trex_control()` stays 0 or 1, because C++ `TSolverParams` and Python hold an int there,
  while the T-solver options hold the enum `NCGMPVariant`. Fabian decided on 2026-12-02 that R keeps the number,
  and the split inside C++ is noted for the double check.
- The glue refuses a field that it does not know, with an error that names the field and the control function
  (Fabian's decision). Before, a list built by hand with an old name kept the default of the field without a
  word.
- R completes an old argument name that is the start of its new name, such as `solver` of `solver_type`, by
  partial matching, so the wrapper of step 1, which read the names through `match.call()`, gave no warning for
  it. The wrapper reads the names as they were written now, and an error behind it shows the call as written.
- Tests. R 2,971, 48 more: the two renamed control functions, the sixteen old arguments, the old values and
  the strings in any case, and the refusal of an unknown field by every selector. The tests that pinned a
  message of the glue or a value in lower case follow the new messages and the enumerators. C++ 726 and
  Python 1,063 do not change.

#### The Python T-solvers have `holds_preprocessed()`

- C++ has `holds_preprocessed()`, and R gained it in step 5 of its naming pass. Python lacked it, and each of
  the sixteen T-solvers of Python has it now, with the help text of R. It is `True` for a writer before
  `restore()` and `False` for a reader and after `restore()`. Fabian decided on 2026-12-02 that Python gains it
  in a commit of its own after the R step. The stubs of the three solver families carry the method.
- Tests. One Python test checks that a writer holds its matrices until `restore()` and that a reader holds
  nothing. Python 1,063, one more. C++ 726 and R 2,923 do not change.

#### The R T-solvers have their functions and the names of C++ and Python

- This is step 5 of the naming pass in R, designed in `notes/renaming_2.1.0/R5_DESIGN.md` and approved by
  Fabian on 2026-12-02. Each of the sixteen T-solvers has a function with the prefix `tsolver_`, such as
  `tsolver_lars(X, D, y, options)`, with the arguments of its constructor. The classes have the names of the
  C++ library and the Python package, such as `TSolverLARS`, with `TSolverOOLS` for `TOOLS_Solver`, and the
  base class `TSolver_Base` is `TSolverBase`.
- The old class names stay for one release. `TLARS_Solver$new()` warns and names its function, and an object
  carries its old class names after the new ones, `c("TSolverLARS", "TLARS_Solver", "TSolverBase",
  "TSolver_Base", "R6")`, so `inherits()` and an S3 method of an old name keep working, as `isinstance()`
  does in Python (Fabian's decision). The table `.OLD_CLASS_NAMES` of `deprecated.R` holds the pairs.
- `get_cp(sigma_hat_sq = NULL)` takes the noise variance as in C++ and Python, and `get_cp_with_sigma()`
  stays for one release with a warning. `get_tikhonov_k()` of the TIKNET solver is `get_tikhonov_K()`, and the
  old name warns.
- The solvers gain `holds_preprocessed()` and `reconnect(X, D)` of C++ (Fabian's decision). `reconnect()`
  refuses a writer that holds its matrices preprocessed for other ones, binds a reader to other matrices of
  the same sizes, and moves the hold of a memory-mapped matrix at once, so the old file can be closed without
  a garbage collection.
- `tsolver_options()` takes `scaling_mode` and `ncgmp_variant` in any case through `.match_enum()`, and
  `ncgmp_variant` is `"LINE_SEARCH"` or `"FULLY_CORRECTIVE"`. The lower-case strings of the versions before
  are the same enumerators and keep working without a warning, because the rule "in any case" wins over the
  warning of the design (Fabian, 2026-12-02). An abbreviation, which `match.arg()` took, is an error now.
- The help pages, the page of the package, `README.Rmd`, the vignettes and the tests use the new names, and
  `NEWS.md` lists the changes. `get_folded_sums()` and `get_group_sums()` leave the name list, because they
  left with the coordinate-descent family, and `get_rng()` and `serialize()` stay in C++ alone.
- Tests. R 2,923, 169 more: every class has its function with the arguments of its constructor, the old class
  name warns at `$new()`, and an object carries both names. `inherits()`, an S3 method, `$clone()` and a
  class of a user keep the old names, and the old methods warn and give what the new ones give. Further tests
  cover the strings of `tsolver_options()` in any case, `get_cp()` with a variance, `holds_preprocessed()`,
  a writer that `reconnect()` refuses for other matrices, and a reader that moves its hold from one file to
  another at once. C++ 726 and Python 1,062 do not change.

#### Fix: an object of R keeps the count of its memory-mapped matrix

- Step 3 of the naming pass in R made `mem_close()` and `mem_unlink()` refuse while an object holds a
  memory-mapped matrix. The holder counts through a token in its protection slot, and the finalizer of the
  token gives the count back. `hold_mmap()` returned the token unprotected, so a garbage collection before the
  slot took it, while the second token or the list of the slot was allocated, scheduled its finalizer. The
  next `gc()` then gave the count back while the object still held the matrix, and `mem_close()` released the
  memory under it. A probe under `gctorture()` lost the count of a T-solver in 3 of 20 rounds, and
  `mem_close()` went through while the solver held the matrix.
- `hold_mmap()` and `hold_if_mmap()` return an `Rcpp::RObject` now, which protects the token until the slot
  takes it. This covers every holder, the selectors, the T-solvers and `MLPCA`. The defect came with step 3
  and was never released. Found on 2026-12-02 while the glue of `reconnect()` for the T-solver step was
  prepared, and Fabian decided to fix it in a commit of its own before that step.
- Tests. A new R test builds a T-solver on two files and a selector on one 30 times under `gctorture()` and
  counts the holders after a `gc()`. Without the fix it lost 12 counts of the T-solver and 4 of the selector.
  It takes about four seconds. R 2,754, two more. C++ 726 and Python 1,062 do not change.

#### Fix: the help of the R ML functions names the old way as deprecated

- Step 4a gave each ML class of R a function, and the class name stays for one release as the old way to build
  an object. The help page of each of the eight functions was meant to say, for example, that `MLRidge$new()`
  is deprecated and warns. The sweep of step 4a, which moved `MLRidge$new(` to `ml_ridge(`, changed this
  sentence as well, so each page called its own function deprecated ("`ml_ridge()` is deprecated and warns").
- The examples of the class pages `MLRidgeCV` and `MLElasticNetCV` still called the old methods `cv_min()` and
  `selection_at_grid_edge()`, which warn. `R CMD check` runs the examples and does not fail on a warning, so
  the round of step 4a did not show it.
- The eight sentences name the old way now, and the examples call `get_cv_min()` and
  `is_selection_at_grid_edge()`. Neither text was ever released. Found on 2026-12-02 while the T-solver step
  of the naming pass was prepared, whose sweep works in the same way, and Fabian decided to fix it in a commit
  of its own before that step.
- Tests. A new R test reads the installed help. No example may use an old name of the tables in
  `deprecated.R`, and the page of the function of each old class name must say that the old way is
  deprecated. It failed on the pages of step 4a with the three examples and the eight pages, and it covers the
  pages of the later steps through the tables. R 2,752, two more. C++ 726 and Python 1,062 do not change.

#### Fix: `reconnect()` and the R `load()` of a T-solver refuse to write into other matrices

- `reconnect(X, D)` of a C++ T-solver rebound its views without a check. A writer that holds X and D
  preprocessed then wrote back into the new matrices at `restore()` or destruction and changed them, while the
  old ones stayed preprocessed. A probe against the library moved the new X by up to 13.5 and left the old X
  off by up to 3.67. `reconnect()` refuses a writer for other matrices now, with an error that names
  `restore()`. A rebind to the same matrices stays allowed, and a reader reconnects as before. Python binds
  `reconnect()` and takes the guard through its binding, and its wrapper rebinds its own views only after a
  successful reconnect.
- The R `$load()` loads a saved state into the solver, and a writer keeps the duty to write back, which the
  class page documents for a writer built with the same options on the same data. A writer on other data or
  with other options was accepted as well and later wrote its own matrices back with the saved statistics. A
  probe on the released 2.0.3 moved X by up to 15.0 and D by up to 1.74. `$load()` now loads a copy first and
  refuses such a writer before anything changes, through the new C++ method
  `TSolverBase::is_preprocessed_like()` (Fabian's name, 2026-12-02). The help of `$load()`, which called the
  loaded solver a reader in every case, states the contract of the class page now.
- A first version of this fix rewrote the R `$load()` after the Python one, which builds a fresh reader. It
  broke the documented resume: a writer on the same data then continued on raw data, and the resumed path had
  17 columns where the uninterrupted one has 11. It was found before the commit by reading the class page and
  probing inside its contract, the round was stopped, and Fabian chose the guards of this entry.
- Both defects were in every release from 1.0.0 to 1.0.3 (C++ and Python) and 2.0.0 to 2.0.3 (R). They were
  found on 2026-12-02 while the T-solver step of the naming pass was prepared, and Fabian decided to fix them in
  one commit before that step.
- Tests. C++ 726, four more: a writer refused for other matrices, a writer that rebinds
  to its own, `is_preprocessed_like()`, a reader and a restored writer. R 2,750, ten more: the
  documented resume gives the path of an uninterrupted run, and a writer on other data or with other options
  is refused and changes nothing. Python 1,062, two more. The tests of the refusals were seen to fail
  without the fix, the tests of what stays allowed pass either way.

#### Fix: the moves of the C++ class `PCA` carry its thread budget

- The move constructor and the move assignment of `trex::ml_methods::pca::PCA` did not carry the thread
  budget `n_threads_`, and the field had no default value. A moved-to object therefore ran `fit()` and
  `transform()` with an indeterminate budget, which is undefined behavior, and a move assignment kept the old
  budget of the target.
- Both moves carry the budget now, and the field has the default 1. The defect was in every release from
  1.0.0 to 1.0.3. R and Python never move a `PCA`, so only C++ code that moves one was affected. The test of
  the move did not fit after it, so it did not show.
- Found on 2026-12-02 while the thread pair of `PCA` was added, and Fabian decided to fix it in a commit of
  its own after that step.
- Tests. One C++ test moves and move-assigns a `PCA`, reads the budget through `get_num_threads()` and fits
  the moved object. Built against the header without the fix, it read a budget of 1,864,031,352 after the
  move and the old budget 1 after the move assignment. C++ 722, one more. R 2,740 and Python 1,060 do not
  change.

#### The R ML classes have the methods of C++ and Python

- This is step 4b of the naming pass in R. The ML classes of R gain 28 methods that C++ and Python have:
  `get_num_threads()` and `set_num_threads()` in seven classes, `is_low_memory()` and `set_low_memory()` in
  `MLRidgeCV`, `MLElasticNet` and `MLElasticNetCV`, `is_grid_truncated()` and `is_selection_at_grid_edge()`
  in `MLElasticNetCV`, and `transform()`, `fit_transform()` and `inverse_transform()` in the two scalers.
- The three transforms return a scaled copy and leave their input unchanged, as in Python. The copy is made
  in the R code, and the glue that scales in place scales it, so the glue stays without a copy. A
  memory-mapped matrix is read into memory for that copy.
- The C++ class `PCA` gains `get_num_threads()` and `set_num_threads()`, as `SVD` has them, and R binds them.
  Its budget was fixed in the constructor before. Fabian decided this on 2026-12-02. The Python class keeps
  its own pair in its wrapper.
- `fit_masked()`, `fit_owned()` and `predict_rows()` of `ElasticNet` and `get_name()` of the scalers stay in
  C++ alone. They are building blocks of the C++ library, and `fit_owned()` cannot be bound without a copy.
  Fabian decided this on 2026-12-02.
- Tests. C++ 721, one more. R 2,740, 88 more than before. Python 1,060 does not change.

#### The R ML methods have their functions

- This is step 4a of the naming pass in R. A function of the prefix `ml_` constructs each ML method:
  `ml_zscore_scaler()`, `ml_lp_norm_scaler()`, `ml_svd()`, `ml_pca()`, `ml_ridge()`, `ml_ridge_cv()`,
  `ml_elastic_net()` and `ml_elastic_net_cv()`. Each function has the arguments of the constructor of its
  class. The R6 generators are internal, and the objects keep their classes, such as `MLZScoreScaler`.
  `MLZScoreScaler$new()` and the seven others stay for one release and warn.
- Sixteen methods of `MLRidgeCV`, `MLElasticNet` and `MLElasticNetCV` have the names of C++ and Python, such
  as `get_cv_min()` for `cv_min()`. The old names stand in the source of the classes after the new ones, each
  with a line of help, warn and call the new method. Fabian decided this on 2026-12-02, because roxygen
  reports a method that the package adds when it is built as undocumented. `.OLD_METHODS` keeps the old
  names for `MIGRATION.md`, and a test holds the table and the classes together.
- `ml_agglomerative_cluster()` takes the linkage and the metric as strings in any case, such as `"WARD"` and
  `"EUCLIDEAN"`. The integer codes of the versions before warn and are read as their strings. A call without
  `method` warns and uses `"WARD"`, because C++ and Python require the argument (Fabian, 2026-12-02). The
  arguments `use_mmap` of the clustering and `num_orig_objs` and `num_clusters` of `ml_cut_tree()` have the
  names `use_memory_mapping`, `n_objects` and `n_clusters`, and the old names warn.
- `ml_linkage_method` and `ml_distance_metric` stay for one release (Fabian, 2026-12-02). They are lists of
  the class `trex_old_constants`, whose entries are the strings now. The use of an entry and printing warn.
  An active binding was probed first, but it warns whenever any code reads the object, also a tool that
  lists the objects of a package.
- The class shim of the first step called `super$initialize()` without a check, so `MLRidge$new()` stopped
  after its warning, because `MLRidge` has no `initialize`. A probe found this before any class used the
  shim. The shim calls the constructor only when the class has one, and it refuses arguments otherwise, as
  R6 does. A test holds this, also for a class of a user on top of the old name.
- The tests, the vignettes, the examples and the README use the functions and the strings.
- Tests. R 2,652, 139 more than before. C++ 720 and Python 1,060 do not change.

#### The access mode of R takes the enumerator strings

- The name list says that enumerators are SCREAMING_CASE and that R takes them as strings in any case. For
  the access mode of the memory-mapped matrix these are `READ_ONLY` and `READ_WRITE`. R took `"readonly"` and
  `"readwrite"`, and the third step of the naming pass in R had kept them. Fabian decided on 2026-12-02 that R
  takes the enumerators.
- `mem_matrix(mode = )` takes `"READ_ONLY"` and `"READ_WRITE"` in any case, so `"read_only"` works as well.
  `mem_info()` and `print()` show the enumerator. The old strings `"readonly"` and `"readwrite"` stay for one
  release and warn, in any case as well. So `mode = "readOnly"`, which mapped the file for writing in the
  versions 2.0.0 to 2.0.3, opens it read-only now. A string that names no mode is an error, also an
  abbreviation.
- `.match_enum()` is the shared matcher for the strings of R. It takes the string, the enumerators and the
  old strings of the option. `.OLD_VALUES` in `R/deprecated.R` is a sixth table and holds the old strings.
  The next steps use both for the strings of the clustering, of the T-solver options, of the controls and of
  the SPCA mode.
- The help pages, the vignettes, the tests and the comments of the glue name the new strings.
- Tests. R 2,513, 33 more than before. C++ 720 and Python 1,060 do not change.

#### Fix: a read-only memory-mapped matrix of R returns a single element

- `x[i, j]` with one row and one column stopped with "Cannot write element: matrix is in ReadOnly mode" on a
  memory-mapped matrix that was opened in `"readonly"` mode. A row, a column and a block were read, and a
  matrix in `"readwrite"` mode returned the element.
- The glue read one element through the accessor that hands out a reference for writing, which refuses a
  read-only matrix. It reads through the const accessor now, as a block does.
- The defect was in the R glue alone, in the versions 2.0.0 to 2.0.3. Python reads an element through the
  const accessor, and the C++ class has both. It was found on 2026-12-02 by a test of the step before, and
  Fabian decided to fix it in a commit of its own after that step.
- Tests. One test reads every element, a row, a column and a block of a read-only matrix and holds that the
  matrix stays read-only.

#### The R memory-mapped matrix has its helpers

- This is the third step of the naming pass in R. `mem_matrix()`, `mem_matrix_from()` and the class
  `mmap_matrix` stay, and R gains the six functions that C++ and Python have. These are `mem_create()`,
  `mem_info()`, `mem_close()`, `mem_unlink()`, `is_mem_matrix()` and `as_mem_matrix()`.
- One argument is renamed. `mem_matrix_from(mat, filename)` is `mem_matrix_from(data, filename)`, as
  `from_array` of Python and `from_matrix` of C++. The old name `mat` stays for one release and warns. It is
  the first entry of the table of old arguments. The design note of the step said that it renames nothing,
  which was a mistake of the note. It was found before the commit, and Fabian decided on 2026-12-02 to take
  the rename into this step.
- A function that takes old argument names is wrapped, and an error inside it showed the code of the
  function in place of its name. The shims call the function under its name now, so an error reads
  `mem_matrix_from(...)` as before. The same holds for a new function that is reached through an old name.
- `mem_close()` and `mem_unlink()` are refused while an object still holds the matrix, as Fabian decided on
  2026-12-01. A holder is an object that keeps a view of the mapped memory after its constructor returned.
  These are six selectors, the sixteen T-solvers for their design and their dummies, the biobank selector
  for a response in a file, and `MLPCA`. `TRexSPCASelector` and the other ML methods hold nothing after
  they returned.
- The count lives in the glue, as the view count of the Python binding does. Every creator that pins a
  handle adds a token to the protection slot of its object, and R gives the count back when it finalizes
  the token.
- R frees an object when its garbage collector runs and not at `rm()`. So both functions run one
  collection when holders are counted, and decide then. Fabian decided this on 2026-12-01. One collection
  finalizes a removed object and the token it protects, which was probed before the code.
- A closed handle answers `dim()`, `print()` and `mem_info()`. Every access to its data is an error of the
  library, in `[`, `[<-`, `as.matrix()` and in every constructor. A test holds this for the seven selectors,
  a T-solver, `MLPCA`, a scaler and a ridge fit, so no path reaches released memory.
- `filename` of `as_mem_matrix()` is required for a matrix, as `from_array` of Python (Fabian, 2026-12-01).
- The vignette on memory mapping has the section "From a matrix to a closed file" of the C++ and Python
  guides.
- Tests. R 2,461, 130 more than before. C++ 720 and Python 1,060 do not change.

#### Fix: `mem_matrix()` of R refuses an unknown mode

- `mem_matrix(filename, rows, cols, mode)` mapped the file for writing on every `mode` string but
  `"readonly"`, without a message. After a typo such as `mode = "read"` or `mode = "readOnly"` the handle
  looked read-only from R, because `[<-` refused it and `print()` showed the mistyped string. The library
  had write access all the same.
- Seen on the released 2.0.3 on 2026-12-01. `MLZScoreScaler$transform_inplace()` scaled the file of a handle
  opened with `mode = "read"` and with `mode = "readOnly"`, while it refuses a handle opened with
  `mode = "readonly"`.
- The function reads the mode with `match.arg()` on the two documented strings now, so a string that names
  neither is an error. A call with `"readwrite"` or `"readonly"` behaves as before.
- The defect was in the R function alone, in the versions 2.0.0 to 2.0.3. C++ and Python take the mode as an
  enumeration and never had it. The parity check of 2026-11-17 found it, and Fabian decided on 2026-12-01 to
  fix it in a commit of its own before the step of the memory-mapped matrix.
- Tests. One test holds the two modes, six wrong strings, a vector, a number and that the file keeps its data.

### 2026-12-01

#### The R metrics have the prefix `metric_`

- This is the second step of the naming pass in R. The six metrics of the R package have the names
  `metric_fdp()`, `metric_tpp()`, `metric_precision()`, `metric_recall()`, `metric_fdp_dense()` and
  `metric_tpp_dense()`. The old names with the prefix `trex_` stay for one release. Each one warns and calls
  its new name.
- R gains the six functions that C++ and Python have. `metric_true_positives()`, `metric_false_positives()`
  and `metric_false_negatives()` return the counts, `metric_f1()` and `metric_f1_score()` the F1 score, and
  `metric_summary()` all counts and rates of a selection in one call.
- `metric_summary()` returns a named numeric vector with the seven names of the C++ struct, so `replicate()`
  gives the matrix of a simulation study at once. Fabian decided the type on 2026-12-01.
- No function keeps a rule of its own in R. Each one hands its arguments to the library, so an empty
  selection and an empty true support have the value of the library. The defect of `trex_fdp()` came from a
  rule of that kind.
- `options(TRexSelector.old_names = "error")` makes a call under an old name stop instead of warn. The setup
  file of the tests sets it, so a test that keeps an old name fails. Python has this through pytest, which
  turns the warning into an error. A user finds the old names of a script with the option. Fabian decided
  this on 2026-12-01.
- The help of an old name is the page of the new function, which carries a section "Old name". The metrics
  form a group of their own in the package help and in the reference index of the site.
- The glue of the metrics has its own file, `src/rcpp_metrics.cpp`, and their tests have the file
  `test-metrics.R`.
- Tests. R 2,317, 136 more than before. C++ 720 and Python 1,060 do not change.

#### Fix: `trex_fdp()` of R counts the selections of a null model

- `trex_fdp()` returned 0 whenever the true support was empty, also for a non-empty selection. Under an empty
  true support, the null model, every selected variable is a false positive, so the false discovery proportion
  (FDP) of a non-empty selection is 1. The function returns 1 there now. An empty selection keeps the FDP 0.
- The defect was in the R function alone, in the versions 2.0.0 to 2.0.3. It returned before it called the
  library. The C++ function `trex::metrics::fdp`, the Python function `metrics.fdp`, `trex_fdp_dense()` of R
  and the function `FDP()` of the 1.x versions all return 1 in that case.
- The effect was an average FDP of 0 over the runs of a null model, whatever a selector selected. No other
  result changes. `trex_tpp()`, `trex_precision()` and `trex_recall()` agree with the library on empty sets.
- The defect was found on 2026-12-01 in the preparation of the metrics step of the naming pass, and Fabian
  decided to fix it in a commit of its own before that step.
- Tests. A test of the R package asserted the wrong 0 and asserts 1 now. Two more tests hold the null model
  and the rule that the FDP is the share of false positives among the selected, for empty sets too.

#### R can keep an old name for one release

- This is the first step of the naming pass in R. Fabian approved the design of the R step on 2026-12-01. An
  exported function constructs every object, with the R6 classes behind it. Every old name stays for one
  release and warns. Every selector takes one control, as in C++ and Python. The work has eight sub-steps.
- `R/deprecated.R` holds the machinery. A function under an old name has the arguments of the new function,
  warns and calls it. An old active field of an R6 class warns and reads or writes the new field. An old class
  name builds an object of the same class, warns at `$new()` and stays usable as the base of a class of a user.
  An old argument name warns, and an argument that is gone stops with an error that names what to use.
- Five tables hold the old names, and `.install_old_names()` puts them in place when the package is built. The
  tables are empty in this step, so no name of the package changes yet.
- The helpers fix their arguments when they are called. R evaluates an argument only when it is used, so a shim
  that the installer builds in a loop would otherwise read the last entry of its table. A test with two
  entries per table holds this.
- The shim of an active field and the constructor of a class shim are built from a quoted expression with
  the names written in. R6 gives an active function the environment of its object, and the code check of R
  reads `super` in a plain function of the package as a free variable, which `R CMD check` reports as a NOTE.
- Tests. R 2,170, 52 more than before. C++ 720 and Python 1,060 do not change.

#### The two Python validation programs of the T-solvers run again

- The Python programs of the two T-solver validations under `cpp/tests/validation/tsolvers/ad` and their
  helper did not run, on the tree or on the released 1.0.1. They imported `trexselector.tsolvers.lars_based`,
  a module path of the time before the first release, and passed the options to the constructors one by one.
  They import `trexselector.tsolvers.ad.lars_based` now, pass a `TSolverOptions` as their C++ twins do, and
  carry the names of this release. Fabian decided on 2026-12-01 to make this a task of its own.
- The second validation looked for its reference files two folder levels up. They lie three levels up since
  the folder level `ad` came in. The Python program, the R generator of the reference files and four lines of
  two READMEs name the right folder now. The R generator was not run, because it would overwrite the frozen
  reference files. Its path expression was evaluated alone and reaches the folder with its 212 files.
- Both programs were run on the package of this tree, with every warning of an old name as an error. The
  first validation finds the three elastic-net paths equivalent under both scalings, with a largest distance
  of 1.4e-12, as its C++ twin does. The two programs draw their own data, so their other numbers differ.
- The second validation ends with the verdict PASS on the 10 datasets, and its 50 rows agree with the C++
  twin in every verdict. 44 rows pass. 6 rows of TLARS and TLASSO are marked FAIL in both programs, because
  the action sequences differ from the reference in the last steps before the rank limit, while the
  coefficients agree to 1e-10 or better. The gate does not read these marks, and this step does not change
  what the validation compares.
- No build, test or check reads the changed files. The tests do not change: Python 1,060, R 2,118, C++ 720.

#### MIGRATION.md has its Python part

- This is the seventh and last step of the naming pass in Python. `MIGRATION.md` lists the names of Python
  that changed, in ten tables: 38 classes and enumeration types, the enumerators, the functions, the methods
  of the T-solvers, the accessors of the machine learning classes, the methods of the selectors, the fields
  and properties, the keywords, the 13 names without an alias and the 8 calls with a new shape. The old
  shapes of these calls are the signatures of the released 1.0 versions.
- The table is generated from `tools/migration/names_python.json`, which `tools/migration/export_names_python.py`
  exports from the alias tables of the package. A test of the package compares the file with the package, so
  the table and the package cannot disagree. Python has no script, because every old name runs and its
  warning names the new one.
- The keyword decorators of the package record their keywords, and `keyword_records()` reads them for the
  export and its test.
- The README of the package and the getting-started page of the guide have the section "Coming from 1.0.3",
  as the C++ texts have.
- A call of the released versions that passes every argument is refused with the clear error. The DA, GVS,
  Tikhonov and screening selectors and the two power rules refuse a base control in the place of the seed
  since the fifth step, but the old call with all its arguments has one argument more than the callable
  takes today, and Python reported the count before the check ran. The check is a decorator now,
  `refuse_earlier_order()`, which runs first. It was found while the eight calls of the table were tried.
- Two docstrings of the bindings and two comments of the tests still named old methods of the selectors and
  name the new ones now. The stub of the selector module is regenerated.
- The two Python validation scripts under `cpp/tests/validation/tsolvers/ad` and their helper are not part
  of this step. They do not run, on this tree or on the released 1.0.1, because they import a module path
  and use a constructor shape of the time before the first release. Their rewrite is a task of its own.
- Tests. Python 1,060, three more than before. C++ 720 and R 2,118 do not change.

#### Python has one public selector class per name, and the SPCA selector takes `M` and `tFDR` at construction

- This is the last part of the sixth step. `trexselector.trex_selector_methods.ad` exports the seven selector
  classes of the package root, the same objects, and the two power rules `tikhonov_lambda2_power_rule()` and
  `gvs_lambda2_power_rule()` of the root as well. The compiled selector classes of the extension are private
  under `_core`. The classes stay in the root module, as Fabian decided on 2026-12-01.
- The 32 camelCase methods of the compiled selector classes take the names of C++, for example `get_K()`,
  `get_tFDR()` and `screen_phenotype()`. The four old result getters leave, because `get_result()` stands
  beside them since the first part of the step.
- The selector classes of the root carry the 32 old names for one release, and each warns. The 20 getters
  of the base selector and the four of the Tikhonov selector name the property of the same value, for
  example `getTFDR()` names `tFDR`. `getDAResult()`, `getGVSResult()`, `getScreenResult()` and `getResult()`
  name `get_result()`, `screenPhenotype()` and `screenPhenotypes()` name `select()`, and `runPilotOnly()`
  names `run_pilot_only()`. So code that used a compiled class of `trex_selector_methods.ad` runs on the
  class of the root.
- `TRexSPCASelector(X, M, tFDR, spca_control=None, seed=-1, verbose=False)` is the constructor of C++, and
  `select()` takes no arguments and returns the `TRexSPCAResult`. The selector validates `M`, `tFDR` and the
  control at construction, where it did so in `select()` before, and it takes the control as it is at
  construction. The call shape of the versions before, `TRexSPCASelector(X, spca_ctrl, seed).select(M, tFDR)`,
  raises a `TypeError` that names the new call, as Fabian decided on 2026-12-01. The keywords `spca_ctrl`
  and `ctrl` are plain renames and keep an alias that warns.
- The guide page of T-Rex+SPCA uses the new call and reads the fields from the result, as the C++ page
  does. The API reference lists the selectors once.
- The stub files carry no trailing blanks any more. The stub generator writes four blanks on the empty
  lines of a docstring, and the two stub steps strip them now.
- Tests. Python 1,057, eight more than before. C++ 720 and R 2,118 do not change.

#### The dense metrics count zero up to machine epsilon in R and Python (fix of a default)

- `eps` of the dense metrics defaults to machine epsilon in R and Python, as in C++ and in the 1.x versions
  of the R package. It was 1e-15 on both surfaces since the first commit of this history. The functions are
  `trex_fdp_dense()` and `trex_tpp_dense()` in R, and `fdp_dense()` and `tpp_dense()` of
  `trexselector.metrics` in Python. Fabian decided the value on 2026-12-01.
- A result changes only when a coefficient has an absolute value between 2.2e-16 and 1e-15. A call that
  passes `eps` is not affected.
- The glue function of R has no default of its own any more, so the default stands in the R function alone.
  `RcppExports.R` is regenerated for that, which also brings 17 comment lines of the glue sources up to the
  names of the C++ step.
- Tests. Python 1,049, one more than before. R 2,118, seven more than before. C++ 720 does not change.

#### The Python memory-mapped matrix has its helpers

- This is the third part of the sixth step. `MemoryMappedMatrix` has the five helpers of the name list.
  `from_array(data, filename)` writes an array into a file and returns the handle, opened in
  `AccessMode.READ_WRITE`. A float64 array in column-major layout is read without a copy, and any other
  real array is written through the mapping without a temporary of its size. `create(filename, rows, cols,
  overwrite=False)` allocates a new file of zeros and refuses a file that exists unless `overwrite` is
  `True`.
- `info()` returns a `MemoryMappedMatrixInfo` with `filename`, `rows`, `cols`, `bytes`, `mode` and
  `is_open`. `close()` writes the pages back and releases the mapping, and the object stays as a closed
  handle whose data accesses raise `RuntimeError`. `unlink()` releases the mapping and removes the file.
- `close()` and `unlink()` raise `BufferError` while a view of `to_numpy()` is alive, also one that a
  selector or a T-solver holds, because the view reads the mapping. Fabian decided this on 2026-12-01. In
  C++ a map that was handed out before becomes invalid instead, and the caller has to know.
- The class has the accessors `filename()`, `is_open()` and `mode()` of C++.
- `numpy_to_memmap()` and `convert_to_memory_mapped()` of `trexselector.utils` stay for one release and
  warn. They forward to `from_array()` with their own argument order, and `convert_to_memory_mapped()`
  still returns nothing.
- An import of an old name warned twice once two tables of old names sat on one package, because the first
  look of the import system was not recognized through the second table. The first look is now found
  through the whole chain. No committed state showed the double warning.
- The memory-mapping page of the guide has the section on the helpers of the C++ page, and the page of
  T-Rex+SPCA writes its file with `from_array()`.
- Tests. Python 1,048, 25 more than before. C++ 720 and R 2,111 do not change.

#### The Python metrics have the module `trexselector.metrics`

- This is the second part of the sixth step. The metrics of a selection leave `trexselector.utils` and have
  a module of their own, `trexselector.metrics`, with the names of the C++ namespace `trex::metrics`.
  `fdp()`, `tpp()`, `precision()` and `recall()` take index sets, `fdp_dense()` and `tpp_dense()` take
  coefficient vectors, and `true_positives()`, `false_positives()` and `false_negatives()` return the counts.
- `f1()` and `summary()` are new in Python. `f1()` is the F1 score of a selection, and `summary()` returns
  the three counts, FDP, TPP, precision and F1 in one `MetricsSummary`. `f1_score()` stays the F1 score of
  two given values, as in C++.
- The ten old names of `trexselector.utils` stay for one release and warn. The new name lives in another
  module, so the warning names both with their module, as in "trexselector.utils.compute_fdp is deprecated.
  Use trexselector.metrics.fdp."
- The guide pages call the metrics with their module, `metrics.fdp()`, as the C++ pages write
  `metrics::fdp()`. The Monte Carlo study on the page of the T-Rex selector uses `metrics.summary()`, as the
  C++ page does, and the API reference has a page for the module.
- Six test files lose the blank line at their end.
- Tests. Python 1,023, 39 more than before. C++ 720 and R 2,111 do not change.

#### The Python results carry `T_star`, and every selector with `select()` has `get_result()`

- The sixth step of the naming pass in Python has four parts, which Fabian decided on 2026-11-30, and
  this is the first. `TRexResult` has the field `T_star`, the stopping time T* of the selection, which is
  0 when no cell is feasible. The root selectors have the property `T_star`.
- Every selector with `select()` has `get_result()`. `TRexSelector` returns a `TRexResult` that is
  assembled at every call. `TRexDASelector`, `TRexGVSSelector` and `TRexScreeningSelector` return the
  result of their kind, and `TRexSPCASelector` returns its `TRexSPCAResult` after a run. The biobank
  selector has none, as in C++.
- `TRexTikhonovResult` is new: the `TRexResult` with `lambda2_used`, `lambda2_cv_diagnostics` and
  `lambda2_pilot`. `TRexTikhonovSelector.select()` returns it, where it returned a `TRexResult` before,
  and so does `get_result()`.
- The root selectors have the three state properties `max_dummy_multiplier`, `use_max_T_stop` and
  `tloop_stagnation_stop`, which report the base settings of the run.
- The compiled selector classes get `get_result()` and `get_T_star()` beside their old getters, which
  change with the last part of the step.
- The guide page of the T-Rex selector explains `T_star` and prints the rows of `T_stop` and `T_star`, as
  the C++ page does. The page of T-Rex+Tikhonov names the result.
- Tests. Python 984, five more than before. C++ 720 and R 2,111 do not change.

### 2026-11-30

#### The Python selectors take one control, and the old control composition is gone

- The fifth step of the naming pass in Python. Every selector of the package takes one control, as in C++
  since 2026-11-30. `TRexDAControl`, `TRexGVSControl`, `TRexScreeningControl` and `TRexTikhonovControl`
  derive from `TRexControl`, `TRexSPCAControl` from `TRexGVSControl`, and `TRexBiobankScreeningControl`
  from `TRexScreeningControl`. Every setting is a field on one level (`control.K`), and
  `isinstance(control, TRexControl)` holds. A fresh control names the solver of its selector.
- The constructors are `TRexDASelector(X, y, tFDR, da_control, seed, verbose)`, in the same shape
  `TRexGVSSelector` with `gvs_control` and `TRexTikhonovSelector` with `tikhonov_control`,
  `TRexScreeningSelector(X, y, screening_control, seed, verbose)` and
  `TRexBiobankScreeningSelector(X, Y, tFDR, biobank_screening_control, seed, verbose)`, whose `tFDR` is
  the target of the fallback selector. `tikhonov_lambda2_power_rule()` and `gvs_lambda2_power_rule()` take
  one control. `TRexSPCASelector` keeps its constructor until the root classes become the only public
  ones, and its control is flat already.
- The old control composition is gone at once, without an alias, which Fabian decided on 2026-11-30
  ("be radical and change it now for the next release"). It is the one exception to the rule that an old
  name stays for one release. The nested fields `trex_ctrl` of four controls, `trex_screen_ctrl`,
  `gvs_ctrl` and `target_FDR_trex` raise `AttributeError`. The argument `trex_control` of the four
  selectors and of the two power rules raises `TypeError`, and so does a call in the old argument order,
  with a base control in the place of `seed` or a biobank control in the place of `tFDR`. Each error names
  what to use, for example "TRexGVSControl.trex_ctrl is gone. Use the fields of the control itself, such
  as K."
- A plain rename keeps its warning for one release: the keywords `screen_control`, `tik_control` and
  `bio_ctrl`, which are `screening_control`, `tikhonov_control` and `biobank_screening_control` now, and
  the field `en_solver` of the SPCA control, which is `en_solver_type` of the GVS control it derives from.
- Five keywords of functions and methods take the names of the list, with the old ones as warning
  aliases: `use_memory_mapping` (before `use_mmap`) of `agglomerative_cluster()`, `n_objects` and
  `n_clusters` (before `num_orig_objs` and `num_clusters`) of `cut_tree()`, `n_threads` (before
  `num_threads`) of `utils.set_num_threads()`, and `filename` (before `filepath`) of `save()` and
  `load()` of the 16 T-solvers.
- A base setting that follows a rule of a selector stays a field of its control. The page of each
  selector in the guide lists these fields in a table, as the C++ pages do.
- `trexselector._deprecation` has `removed_property()`, `removed_keywords()`, `refuse_old_call()` and
  `alias_keywords_of()`, and `trexselector._aliases` has the tables `REMOVED_PROPERTIES` and `KEYWORDS`.
  The binding sources lost their six helper structs.
- Found on the way: the table of the selectors in the README of the package was not aligned since the
  class names changed. It is aligned again.
- Tests. Python 979, 16 more than before. C++ 720 and R 2,111 do not change.

#### Every C++ selector takes one control

- A selector takes one control again, which Fabian decided on 2026-11-30 for a clear interface. The
  constructors with two or three controls side by side of 2026-11-28 were never released. The control of
  a method derives from the control it builds on, so every setting is a field on one level:
  `TRexDAControl`, `TRexGVSControl`, `TRexScreeningControl` and `TRexTikhonovControl` derive from
  `TRexControl`, `TRexSPCAControl` from `TRexGVSControl`, and `TRexBiobankScreeningControl` from
  `TRexScreeningControl`.
- The constructors are `TRexDASelector(X, y, tFDR, da_control, seed, verbose)`, in the same shape
  `TRexGVSSelector` and `TRexTikhonovSelector`, `TRexScreeningSelector(X, y, screening_control, seed,
  verbose)`, `TRexSPCASelector(X, M, tFDR, spca_control, seed, verbose)` and
  `TRexBiobankScreeningSelector(X, Y, tFDR, biobank_screening_control, seed, verbose)`. A constructor call
  of 1.0.3 keeps its arguments for the first five. `tikhonov_lambda2_power_rule()` and
  `gvs_lambda2_power_rule()` take one control as well.
- A fresh control names the solver of its selector: `TENET` in `TRexGVSControl`, `TIKNET` in
  `TRexTikhonovControl`, and `en_solver_type = TENET_AUG` in `TRexSPCAControl`. The static functions
  `default_trex_control()` of the seven selectors and `default_gvs_control()` of T-Rex+SPCA leave again.
  They existed since 2026-11-28 on the development branch alone.
- Nothing changes in a run. T-Rex+Tikhonov refuses a solver other than `TIKNET`, T-Rex+GVS derives
  `solver_type` from `en_solver_type` under `EN`, the screening pins the cap of the dummy multiplier, and
  T-Rex+SPCA refuses the informed elastic net. A base setting that follows such a rule stays a field of
  the control, which Fabian decided on the same day, and the guide page of each selector lists these
  fields in a table.
- A message that named a field with the prefix of its control names the field alone: `solver_type`, `K`,
  `max_dummy_multiplier`, `gvs_type` and `lambda2_method`.
- A user of 1.0.3 writes `ctrl.K` where the code read `ctrl.trex_ctrl.K`. `MIGRATION.md` has a table of
  the six nested controls, and `tools/migration/migrate_cpp_names.py` removes a nested control from an
  access path and lists the place to check. On the 13 guide examples as they were before the naming pass
  the script rewrites 335 names, 10 of the 13 then compile, and 14 errors are left, each at a place that
  the script reports. With the controls side by side 41 errors were left.
- The R and the Python surface do not change. Their binding sources hand the fields of the method and
  the base control to the library as one control.
- Tests. C++ 720, four more than before: for T-Rex+DA, T-Rex+GVS, T-Rex+Screening and T-Rex+Tikhonov a
  test that the base settings on the control reach the run. R 2,111 and Python 963.

#### The Python fields and properties take their final names

- The fourth step of the naming pass in Python. 44 fields of the controls, results and records carry the
  names of C++. 13 of them are fields of the six controls: `lambda2` (before `lambda_2`), `da_method`
  (before `method`), `corr_coef`, `rho_thresh_da`, `screening_method`, `use_bootstrap_ci`, `en_solver_type`
  of the GVS control, `spca_mode`, `opt_thresh` and `pilot_dummy_multiplier`. 31 are fields of ten results
  and records: `FDP_hat_mat`, `Phi_mat`, `R_mat`, `Phi_prime` and `dummy_multiplier_L` of `TRexResult`,
  `da_method_used` and `corr_coef_used` of the DA result, `assigned_groups`, `num_groups`,
  `hc_linkage_used` and `lambda2_cv_diagnostics` of the GVS result, `avg_beta` and `bootstrap_used` of the
  screening result, `fallback_used` of the biobank result, `adjusted_explained_variance` and
  `cumulative_explained_variance` of the SPCA result.
- Nine properties of the selectors of the package root follow. `TRexSelector` and the selectors derived
  from it have `FDP_hat_mat`, `Phi_mat`, `R_mat`, `Phi_prime`, `dummy_multiplier_L` (before `L`),
  `X_means` and `X_scales` (before `x_l2_norms`), and `TRexSPCASelector` has the two variances.
  `getLambda2CVDiagnostics()` of `TRexGVSSelector` is the property `lambda2_cv_diagnostics`, as on
  `TRexTikhonovSelector`.
- `gamma_to_k()` and `build_group_centering_k()` are `gamma_to_K()` and `build_group_centering_K()`.
- Every old name stays for one release and warns. An old field reads and writes the new field, so
  `control.lambda_2 = 1.0` sets `lambda2`, and the old names of `TRexResult` also work on the results
  derived from it. `trexselector._deprecation` has the helper `alias_getter()` for an old getter method
  whose value is a property now.
- The two warnings about `lambda2 = 0` name the field by its new name. The docstrings write `lambda2` for
  the field and in the running text, as the C++ headers do.
- The stub of the selector module, seven guide pages and the README of the package name the new fields.
- Not in this step: `en_solver` of the SPCA control and the nested controls, which leave in the next step,
  and the camelCase methods of the compiled selector classes, which change when the root classes become
  the only public selector classes.
- Tests. Python 963, of which 68 are new. Every old field is a deprecated property beside the new one,
  every old field of the six controls reads and writes the new field, and on the results of runs of the
  seven selectors every old field gives what the new one gives. C++ 716 and R 2,111, both unchanged.
- The local round runs the code cells of the 13 guide pages with the deprecation warning as an error,
  because Sphinx only prints the warning of an old name into the page.

### 2026-11-29

#### The Python methods of the T-solvers and the ML classes take their final names

- The third step of the naming pass in Python. The methods of the 16 T-solvers are snake_case, as in C++
  and R: `execute_step()` (before `executeStep()`), `get_beta()`, `get_beta_path()`, `get_num_actives()`,
  `get_tikhonov_K()`, `set_tolerance()`, `is_connected()` and `solver_type_to_string()`, 38 names in all.
  A T-solver has between 28 and 32 of them.
- `getCp()` and `getCpWithSigma(sigma_hat_sq)` are one method now, `get_cp()`, with and without the noise
  variance. Both old names stay and give what they gave.
- The accessors of the machine learning (ML) classes start with `get_`, and a question starts with `is_`:
  `get_lambdas()` (before `lambdas()`), `get_coef()`, `get_cv_mse()`, `get_index_min()`,
  `get_num_threads()` (before `num_threads()`), `get_num_nonconverged()` (before `n_nonconverged()`),
  `is_low_memory()`, `is_interpolating()`, `is_grid_truncated()` and `is_selection_at_grid_edge()`, on
  `RidgeCV`, `ElasticNet`, `ElasticNetCV` and `SVD`. `PCA.get_mean()` is `get_means()`. 18 names in all.
- Every old method stays for one release and warns. The 21 classes share two tables in
  `trexselector._aliases`, and an old name is put in place where the class has the new one.
- The stubs, the docstrings and five guide pages name the new methods, the pages of the T-solvers, the ML
  methods, the memory-mapped matrices, the copies and the parallelism.
- Tests. Python 895. Three new tests check on a T-LARS and a T-ENET solver, on a fitted elastic net and
  on a fitted ridge model that every old method gives what the new one gives, 27 and 29 getters on the
  two solvers. C++ 716 and R 2,111, both unchanged.

### 2026-11-28

#### The Python classes and enumerators take their final names

- The second step of the naming pass in Python. 38 classes and enumerations carry the names that C++
  carries: the controls and results of the selectors (`TRexControl` before `TRexControlParameter`,
  `TRexResult` before `SelectionResult`, `TRexScreeningControl`, `TRexBiobankScreeningResult`), the 16
  T-solvers (`TSolverLARS` before `TLARS_Solver`), `TSolverOptions`, `TSolverParams`, `TSolverType`,
  `ScreeningMethod`, `GVSLambda2Method`, `TikhonovLambda2Method`, `TikhonovPenaltyStructure`, `SVD` and
  `Ridge`.
- The scaling mode of the T-solvers is `TSolverScalingMode` in `trexselector.tsolvers.ad`. The scaling
  mode of the selectors keeps the name `ScalingMode`, and the two are different enumerations.
- 28 enumerators are written in capitals with underscores, in six enumerations: `AccessMode.READ_ONLY`,
  `LinkageMethod.WARD`, `DistanceMetric.CORRELATION_LSH_APPROX`, `SPCAMode.ACTIVE_SET`,
  `NCGMPVariant.LINE_SEARCH` and `DummyDistribution.Type.STUDENT_T`, which the class `DummyDistribution`
  exports as `DummyDistribution.STUDENT_T`. The enumerators of `BTSelectionMode` keep their case, as in
  C++, because that type is deprecated as a whole.
- Every old name stays for one release and warns. An old class name is read from its module and gives the
  new class, so `isinstance` holds, and an old enumerator gives the new one. The tables in
  `trexselector._aliases` hold 111 old names in 15 modules and 39 old enumerators, because the 11 of the
  distribution type stand on the type and on the class that exports them.
- An import of an old name warns once. The import system asks a package twice for a name, and the first
  look stays silent.
- A test that uses an old name by mistake fails now. The pytest configuration turns the deprecation
  warning of the package into an error, and the tests of the old names record the warning themselves.
- The stubs carry the new names alone. The guide pages, the README of the package and the docstrings name
  the new classes and enumerators.
- The names of methods, properties and fields follow in the next steps.
- Tests. Python 892, of which 155 walk every old name of the tables. C++ 716 and R 2,111, both unchanged.

#### Python can keep an old name for one release

- The first step of the naming pass in Python. The C++ step is complete, and Python follows in seven
  steps. Python keeps every old name for one release, which Fabian decided on 2026-11-28: an old name
  warns with a `FutureWarning` that names the new name and then does what the new name does. The warning
  names no release.
- This step adds the machinery and renames nothing yet. `trexselector._deprecation` has five helpers
  beside `warn_deprecated()`: `alias_module_names()` for an old class, enumeration or function of a
  module, `alias_method()` for an old method, also a static one, `alias_property()` for an old property
  or field, `alias_enumerator()` for an old enumerator, and `alias_keywords()` for an old keyword of a
  function or of a constructor.
- The helpers work on the classes of the compiled extension as well, which the tests check on the
  module `_core.utils`, on `ZScoreScaler`, on the T-Rex control and on `AccessMode`. An old module name
  gives the same object as the new one, so `isinstance` holds. An old enumerator is no member of its
  enumeration and gives the new enumerator.
- `trexselector._aliases` holds the tables of the old names, which the next steps fill, and `install()`
  puts them in place when the package is imported. `missing_targets()` lists an old name whose new name
  does not exist, and a test keeps that list empty.
- With the environment variable `TREXSELECTOR_NO_OLD_NAMES=1` the old names are left out. The stub
  generator runs with it, so the stubs describe the new names alone and a type checker points at every
  old name.
- Tests. Python 737, eleven of them new. C++ 716 and R 2,111, both unchanged.

#### The C++ names have a migration table and a script

- The eighth and last step of the naming pass in C++. `MIGRATION.md` at the repository root lists every
  C++ name that changed, in tables per kind: 43 types, 5 enumeration types, 32 enumerators, 48 free
  functions, 131 public member functions with the 11 factories of the dummy distribution, 17 accessors of
  the machine learning classes, 13 member functions of the research families, the 32 virtual functions
  with a final forwarder, 55 struct fields, the 8 fields that left their struct, the 8 constructors and
  functions with a new argument list and 21 header paths. Fabian decided the place on 2026-11-28.
- The table is generated by `tools/migration/make_migration.py` from `tools/migration/names_cpp.json`,
  and `--check` tells whether it is up to date. The data was exported from the name list of the naming
  pass and checked against the tree: every alias, enumerator and forwarder of the data exists in the
  headers. Fabian decided on the same day that the generator and its data are tracked.
- `tools/migration/migrate_cpp_names.py` rewrites the old names in user code. It reads the same data
  file, so it cannot disagree with the table. It reports only, and `--apply` rewrites the files in
  place. A name is rewritten where it cannot be mistaken: a type wherever it stands, an enumerator behind
  its enumeration, a free function that is called, a member function that is called on an object, a
  field in member position and an include path. A name that is also something else is reported with
  file and line: a type that is a common word, a field such as `method` or `mode` whose new name
  depends on its struct, and a field that left its struct. Every call of a constructor that takes its
  controls side by side is listed with its new argument list.
- The script was tried on the 13 guide examples as they were before the naming pass. They have 217
  compile errors against the library of today. The script rewrites 322 names in them, 8 of the 13 then
  compile, and 41 errors are left in the other five. Each of these errors is at a place that the script
  reports: 23 uses of a field that left or depends on its struct, and 18 calls that need a base control.
  On the 73 test files of that tree it rewrites 2,872 names, and no rewritten file has a syntax error.
- That trial corrected the script twice. A type name on the line after a comment that ends with a
  period was taken for a member, so comments are separate from code now. A type name that is also a
  file name, as in `ridge_cv_svd.hpp`, was rewritten inside the file name.
- The read-through of the guide, the READMEs and the examples with the same data found three console
  labels of the examples that still printed an old field name (`beta_mat`, `used_bootstrap`,
  `max_clusters`). They print the new names. The T-Rex+SPCA page names the parameters of the
  constructor.
- The C++ README and the getting-started page of the guide have a section "Coming from 1.0.3" that
  points to the table and the script.
- Tests. C++ 716, R 2,111 and Python 726, all unchanged, because the step changes no library code.

#### The memory-mapped matrix of C++ has its helpers

- The fourth and last part of the seventh step of the naming pass in C++. `MemoryMappedMatrix` has the
  five helpers of the name list and two accessors, `filename()` and `is_open()`.
- `from_matrix(data, filename)` writes a matrix into a backing file in one call and returns the handle,
  opened in `READ_WRITE` mode. It replaces an existing file, as the converters of R and Python did. A
  column-major matrix or `Eigen::Map` is read without a copy, and a matrix without entries is refused
  with `std::invalid_argument`.
- `create(filename, rows, cols, overwrite = false)` allocates a new file of zeros. It refuses an
  existing file with `std::runtime_error` unless `overwrite` is true, which Fabian decided on
  2026-11-28. The constructor keeps opening an existing file as it is.
- `info()` returns a `MemoryMappedMatrixInfo` with `filename`, `rows`, `cols`, `bytes`, `mode` and
  `is_open`. The claim of a running selector on the buffer is not part of it, because the claim registry
  lives in the T-solver layer above the utilities. Fabian decided the fields on the same day.
- `close()` writes the pages back to the file and releases the mapping before the destructor would. The
  object stays as a closed handle: its facts and `info()` answer, and `get_map()`, `get_reader_map()`,
  `data()` and the element access throw `std::runtime_error`. A second call does nothing.
- `unlink()` releases the mapping and removes the file. It returns true when it removed a file and false
  when the file was already gone, without an error. Fabian decided the behavior of both on 2026-11-28.
- The class stays without a copy and without a move. The two static functions return the object in
  place, which C++17 guarantees.
- The converters in the binding sources of R (`mem_matrix_from()`) and Python
  (`convert_to_memory_mapped()`) call `from_matrix()` instead of their own copy loops. One error case
  reads differently on both surfaces: a matrix without entries is refused with a clear message, in
  Python as `ValueError`, where the mapping failed before with "Boost map failed" (`RuntimeError`) and
  left an empty file behind.
- The memory-mapping page of the guide has the section "From a matrix to a closed file" with an example
  of the five helpers.
- The names that R and Python users write do not change. They take the helpers in their steps.
- Tests. C++ 716, five of them new. R 2,111 and Python 726.

#### The C++ metrics have `f1()` and `summary()`

- The third part of the seventh step of the naming pass in C++. `trex::metrics` has
  `f1(selected_indices, true_support)`, the F1 score of a selection, which takes the index sets like the
  other metrics. It is the harmonic mean of `precision()` and `recall()`, and 0 when no selected
  variable is active.
- `summary(selected_indices, true_support)` returns all counts and rates of a selection in one
  `MetricsSummary`, for the loop of a simulation study. Its fields carry the names of their functions:
  `true_positives`, `false_positives`, `false_negatives`, `fdp`, `tpp`, `precision` and `f1`. Fabian
  decided the name and the fields on 2026-11-28. Every field has the value of its function, with the
  same conventions for an empty selection and an empty support. `recall` has no field, because it
  equals `tpp`.
- `f1_score(precision, recall)` stays as it is and is not deprecated, which Fabian decided on the same
  day. It is the function for two given values, and `f1()` calls it.
- The Monte Carlo example of the T-Rex page of the guide evaluates each trial with `summary()`. Its
  numbers do not change.
- Corrected in the guide. The getting-started page still listed the metrics among the utilities under
  `src/utils/`. They have their own folder `src/metrics/` since the fourth step.
- The R and the Python surface do not change. They take `f1` and `summary` in their steps.
- Tests. C++ 711, two of them new. R 2,111 and Python 726.

#### The C++ results carry `T_star`, and every selector with `select()` has `get_result()`

- The second part of the seventh step of the naming pass in C++. `TRexResult` has the field `T_star`
  beside `T_stop`, and the selectors have the getter `get_T_star()`. It is the stopping time `T*` of the
  cell `(v*, T*)` that the calibration picks (Algorithm 1 of the T-Rex paper, steps 4 and 5), as
  `v_thresh` is its voting level. The selected variables are those whose relative occurrence at `T_star`
  dummies exceeds `v_thresh`, which is row `T_star - 1` of `Phi_mat`.
- The rule itself does not change. The cell is the one with the largest number of selected variables
  among the stopping times 1 to `T_stop - 1` (the stopping time 1 for `T_stop = 1`) and the voting levels
  whose FDP estimate does not exceed `tFDR`. Among equal counts the highest voting level wins, as the
  paper recommends, and then the latest stopping time. `T_star` therefore lies between 1 and
  `max(T_stop - 1, 1)`.
- When no cell meets the target, the selection is empty, `v_thresh` is 1 and `T_star` is 0, which Fabian
  decided on 2026-11-28. The paper defines no stopping time for that case. A cell without selected
  variables has the estimate 0 and is feasible, so an empty selection usually has a regular cell.
- T-Rex+GVS and T-Rex+Tikhonov take the field from the rule above. T-Rex+DA with BT, NN or prior groups
  picks a cell of voting level, correlation threshold and stopping time, and `T_star` is the stopping
  time of that cell beside `rho_thresh`. T-Rex+Screening runs at one stopping time, so `T_star` is 1.
- `TRexSelector::get_result()` returns the `TRexResult` of the run, the object that `select()` returned.
  It is assembled from the state of the selector at every call and returned by value, so no second copy
  of `Phi_mat` stays in the selector. Fabian decided this on 2026-11-28. The function is not virtual, and
  a derived selector hides it with its own result type, as the selectors of T-Rex+DA, T-Rex+GVS and
  T-Rex+Screening did before.
- `TRexTikhonovResult` is new. It is a `TRexResult` with the three records of the penalty weight,
  `lambda2_used`, `lambda2_cv_diagnostics` and `lambda2_pilot`, and `TRexTikhonovSelector::get_result()`
  returns it by value. The getters `get_lambda2_used()`, `get_lambda2_cv_diagnostics()` and
  `get_lambda2_pilot()` stay. After `run_pilot_only()` the result holds the records and no selection.
- The biobank selector has no `select()` and gets no `get_result()`, which Fabian decided on the same
  day. It keeps `screen_phenotype()`, `screen_phenotypes()` and `get_statistics()`.
- Fixed in the guide. The example of the T-Rex page printed a row of `R_mat` with the row index of
  `T_stop`, although `R_mat` has one row less. With `T_stop = 2` the matrix has one row, so the line read
  beyond it and showed `7 7 6 6 6 6 6 6 6 6 0` where the row is `7 7 7 6 6 6 6 6 6 6 6`. The example now
  prints the rows of `T_star`, the stopping time of the selection, and the shape of `R_mat`. The guides of
  R and Python print the whole matrix and were not affected.
- The research families VD and SD have result structs of their own, which keep `T_stop` alone.
- The R and the Python surface do not change. They take `T_star` and `get_result()` in their steps.
- Tests. C++ 709. Three tests are new (the winning cell with its two tie rules and the case without a
  feasible cell, `get_result()` against the result of `select()`, and the cell of T-Rex+DA for BT, NN and
  AR1), and the tests of T-Rex+GVS, T-Rex+Screening and T-Rex+Tikhonov check the field in their runs. R
  2,111 and Python 726.

#### The C++ constructors take their controls side by side

- The seventh step of the naming pass in C++ has four parts, and this is the first. A selector that builds
  on the T-Rex selector no longer nests the base control in its own control. Its constructor takes the
  two controls as arguments of their own, the control of the method first:
  `TRexDASelector(X, y, tFDR, da_control, trex_control, seed, verbose)`,
  `TRexGVSSelector(X, y, tFDR, gvs_control, trex_control, seed, verbose)`,
  `TRexScreeningSelector(X, y, screening_control, trex_control, seed, verbose)` and
  `TRexTikhonovSelector(X, y, tFDR, tikhonov_control, trex_control, seed, verbose)`.
- The fields `trex_ctrl` of `TRexDAControl`, `TRexGVSControl`, `TRexScreeningControl` and
  `TRexTikhonovControl` leave their structs at once, without a transition, which Fabian decided on
  2026-11-28. C++ has no alias for a data member, and the compiler names every old use.
- `TRexSPCASelector(X, M, tFDR, spca_control, gvs_control, trex_control, seed, verbose)` takes three
  controls. `gvs_ctrl` and `en_solver_type` leave `TRexSPCAControl`, because the elastic net solver of the
  runs is `en_solver_type` of the GVS control.
- `TRexBiobankScreeningSelector(X, Y, tFDR, biobank_screening_control, screening_control, trex_control,
  seed, verbose)` takes the target FDR of the fallback selector as the argument `tFDR`, as every other
  selector does. `target_FDR_trex` and `trex_screen_ctrl` leave `TRexBiobankScreeningControl`, which keeps
  the two bounds of the acceptance window.
- Every selector has the static function `default_trex_control()`, the base control it runs with when none
  is passed, which Fabian decided on the same day. It is the default of `TRexControl` for the T-Rex
  selector, T-Rex+DA and the two screening selectors, and it names the solver `TENET` for T-Rex+GVS and
  T-Rex+SPCA and `TIKNET` for T-Rex+Tikhonov, as the nested controls did before. A fresh `TRexControl`
  still names `TLARS`, so a base control for T-Rex+Tikhonov starts from
  `TRexTikhonovSelector::default_trex_control()` or sets the solver.
- `TRexSPCASelector::default_gvs_control()` is the default of the GVS control of T-Rex+SPCA. It names
  `en_solver_type = TENET_AUG`, the form of the paper, which was the default of the field that left. A
  fresh `TRexGVSControl` names `TENET`, the default of T-Rex+GVS, so a GVS control for T-Rex+SPCA that does
  not start from `default_gvs_control()` runs the Gram form of the same elastic net.
- `tikhonov_lambda2_power_rule()` and `gvs_lambda2_power_rule()` take the base control behind the control
  of the method, in their four overloads.
- The constructor parameters carry the argument names of the list: `da_control`, `gvs_control`,
  `screening_control`, `biobank_screening_control`, `spca_control`, `tikhonov_control` and `trex_control`.
- A call that passes a seed by position has to pass a base control in front of it now. The compiler
  refuses the old call, because an integer does not convert to a control.
- The R and the Python surface do not change. Their control classes keep the nested shape (`trex_ctrl`,
  `gvs_ctrl`, `en_solver`, `trex_screen_ctrl`, `target_FDR_trex`) through small structs of the binding
  sources, which derive from the control of the library and hand the parts to the constructor side by
  side. Their steps decide the shape for R and Python.
- The five guide pages of these selectors and their examples show the controls side by side, and the
  table of the selectors in the C++ README is aligned again.
- Tests. C++ 706, one more than before, because the defaults of T-Rex+SPCA have a test of their own. R
  2,111 and Python 726.

#### The struct fields of C++ take their final names

- The sixth step of the naming pass in C++. 56 public fields take their names, 43 of them rows of the name
  list, with one word per concept. In the controls: `lambda2` (before `lambda_2`), `corr_coef`
  (`cor_coef`), `rho_thresh_da` (`rho_thr_DA`), `da_method` (`method`), `screening_method`
  (`trex_method`), `en_solver_type` (`en_solver`), `spca_mode` (`mode`), `opt_thresh` (`opt_threshold`),
  `pilot_dummy_multiplier` (`pilot_L_multiplier`) and `use_bootstrap_ci`. In the results:
  `dummy_multiplier_L` (`dummy_factor_L`), `assigned_groups` (`groups_vec`), `num_groups`
  (`max_clusters`), `hc_linkage_used`, `lambda2_cv_diagnostics` (`lambda2_cv`), `da_method_used`
  (`method`), `corr_coef_used` (`cor_coef`, `estimated_correlation`), `FDP_hat_array_bt`, `avg_beta`
  (`beta_mat`), `bootstrap_used`, `adjusted_explained_variance` and, in the biobank screening,
  `selected_indices_ordinary`, `fallback_used` and `num_trex_used`. In the records:
  `num_profile_at_edge`, `max_num_selected`, `num_ties`, `X_scales` and `scaling_mode`.
- A field changes without an alias, because C++ has none for a data member. The compiler names every old
  use.
- One row of the list was wrong and is corrected. The field `selected` of `Lambda2Probe`, one grid point of
  the lambda2 pilot, is the vector of the selected indices and no count, so it is `selected_indices` and
  not `num_selected`. Fabian decided it on 2026-11-28.
- The fields of helper structs that hold the same quantities follow (`GVSSetupResult`, `DummyClusters`,
  `DASetupResult`), and so do 19 private data members with a word that the list replaces (`trex_control_`
  for `trex_ctrl_`, `tikhonov_control_`, `screening_control_`, `use_memory_mapping_`, `D_filename_`,
  `Phi_bt_last_`). An object of a memory-mapped type keeps its name (`X_mmap_`). Fabian decided this
  scope on 2026-11-28.
- The parameters of the functions in the headers take the argument names of the list, which Fabian decided
  on the same day: `n_threads` in `set_num_threads()`, `filename` (before `filepath`, with the getters
  `X_filename()` and `D_filename()`), `n_clusters`, `n_objects`, `use_memory_mapping`, `corr_coef` and
  `rho_thresh`. The constructor parameters change when the controls stand side by side.
- The fields that leave a control (`trex_ctrl`, `gvs_ctrl`, `trex_screen_ctrl`, `target_FDR_trex`) stay
  until the constructors take the controls side by side.
- Messages that name a field carry the new name, as the messages with a class name did, which Fabian
  decided on 2026-11-28 ("TRexTikhonovSelector: lambda2 must be finite", "rho_thresh_da must be in
  [0, 1]"). R and Python users read these messages while they still write `lambda_2` and `rho_thr_DA`
  until their steps. 17 lines of the R tests and 10 lines of the Python tests held the old word in such a
  message and changed with it. Eight of them are negative checks (the warning must not name the
  coefficient), which would have passed for the wrong reason with the old word.
- Many of these words are also something else (`method`, `mode`, `selected`), so no tool can rename them by
  name. For them the compiler led the work: every translation unit was compiled for syntax alone, and
  exactly the 237 uses that the compiler reported as missing members were renamed. The pass covers the
  library, the tests, the R and the Python binding sources, the examples of the guide and the 13
  validation programs, 137 units in all.
- That pass found a leftover of the step of the free functions. Two validation programs still called the
  metrics through the alias `rates`, which that step had removed from their shared headers. The
  validation programs are not part of the build, so no round had compiled them. They compile again.
- The R and the Python surface do not change. The names that R and Python users write are the old ones
  until their steps.
- Tests. C++ 705, R 2,111 and Python 726.

#### The member functions of C++ take their final names

- The fifth step of the naming pass in C++. The 351 member functions that were lowerCamelCase are snake_case
  now, with the names that R has and that Python takes in its step: `execute_step()` (before
  `executeStep()`), `get_beta()`, `get_selected_indices()`, `get_map()`, `run_pilot_only()`,
  `screen_phenotypes()`. 131 of them are public, 186 are private or protected, and 34 belong to the
  research families VD and SD alone.
- A state getter is `get_` plus the field name of the list: `get_FDP_hat_mat()`, `get_Phi_prime()`,
  `get_T_stop()`, `get_tFDR()`, `get_X_scales()` (before `getXL2Norms()`), `get_max_dummy_multiplier()`
  (`getMaxNumDummies()`), `get_use_max_T_stop()` (`getMaxTStop()`), `get_tloop_stagnation_stop()`
  (`getStagnationCheck()`) and `get_v_thresh()` (`getVotingThreshold()`). The T-solvers have
  `get_beta_path()` (`getBetaPathSparse()`) and `get_memory_bytes()` (`memoryBytes()`).
- The result of a selector is read by one name, `get_result()`. It was `getDAResult()`, `getGVSResult()`,
  `getScreenResult()` and `getResult()`. The biobank screening has `get_statistics()` (before
  `getBiobankScreenTRexResult()`).
- The private and protected names follow the rules of the name list too, which Fabian decided on
  2026-11-28. A symbol of the papers keeps its case (`compute_FDP_hat()`, `select_from_Phi_T()`,
  `update_R()`, `build_X_aug()`), the two loops are `run_tloop()` and `run_lloop()` as in
  `tloop_stagnation_stop`, a tag is lower case (`setup_da_bt()`), the tag of a solver is its name
  (`compute_step_size_ienet()`, `update_R_tiknet()`), and the words of the list are used
  (`validate_trex_parameters()`, `estimate_ar1_corr()`, `run_screening_experiments()`).
- 17 accessors of the ML classes take `get_` or `is_`, as the list says: `get_lambdas()`, `get_coef()`,
  `get_cv_mse()`, `get_cv_min()`, `get_index_1se()`, `is_low_memory()`, `is_interpolating()` (before
  `interpolates()`), `get_num_nonconverged()` (`n_nonconverged()`) and `get_num_threads()`
  (`num_threads()`).
- The factories of the dummy distribution are lower case: `DummyDistribution::normal()`, `student_t()`,
  `constrained_sparse_rademacher()`.
- The 48 member functions of the research families VD and SD follow in this step. 14 of them share their
  name with a member of the other classes, and a class with two styles inside was not wanted. Their types
  and enumerations wait until the families are bound. Fabian decided it on 2026-11-28.
- Every renamed virtual function keeps its old name for one release as a deprecated `final` function that
  forwards to the new one, 32 in all: the 10 public ones of `TSolverBase` that the design named, and 22
  protected ones of `TRexSelector`, the T-solvers and the scalers (`evaluateStep()`, `onSelectBegin()`,
  `updateR()`, `computeScaleStat()`). A user class that overrides an old name therefore fails to compile
  ("overrides a final function") instead of being ignored without a word. Fabian decided on 2026-11-28 to
  guard the protected ones as well. Every other member function changes without an alias, and the compiler
  names each old call.
- Messages that name a member function carry the new name ("PCA::get_loadings() called before fit().").
  No test of R or Python held such a text.
- The R and the Python surface do not change. Their bindings call the new C++ names, and the names that R
  and Python users write are the old ones until their steps.
- Tests. A new test runs a solver through the ten old public virtual names and compares it with a run
  through the new names. C++ 705, R 2,111 and Python 726.

#### The free functions of C++ take their final names, and the metrics get their own folder

- The fourth step of the naming pass in C++. The 41 free functions that the headers declared in
  lowerCamelCase are snake_case now, as the methods of the three packages will be: `center_y()` (before
  `centerY()`), `dispatch_solver()` (`dispatchSolver()`), `bytes_of()` (`bytesOf()`), `is_claimed()`
  (`isClaimed()`), `require_free_space()` (`requireFreeSpace()`). A symbol of the papers keeps its case
  (`center_and_l2_normalize_X()`, `denormalize_X()`, `validate_tikhonov_K()`), and a tag goes lower case
  (`clusters_from_hac()`).
- Two of them carry the word of the name list for correlation, `run_corr_hac()` (`runCorrelationHAC()`) and
  `is_corr_coef()` (`isCorrelationCoefficient()`). Fabian decided it on 2026-11-28.
- The functions that no user can call follow in the step of their kind, which Fabian decided on the same
  day, so the library keeps one style. Here these are ten helpers of source files and of a `detail`
  namespace (`claim_buffer_or_throw()`, `first_non_finite()`, `prepare_screening_base_control()`).
- A function changes without an alias, as the design of the step says. The compiler names every old call.
  `writes_design()` of the data normalizer is renamed, and the member `TSolverOptions::writesDesign()`
  follows with the member functions.
- The metrics move from `utils/eval_metrics/` to the new folder `metrics/` and into the namespace
  `trex::metrics`, which replaces `trex::utils::eval::rates`, `counts` and `composites`. One header,
  `metrics/metrics.hpp`, holds them. They take the names of the list: `fdp()`, `tpp()`, `precision()`,
  `recall()`, `true_positives()`, `false_positives()` and `false_negatives()`. The two overloads on
  coefficient vectors have names of their own, `fdp_dense()` and `tpp_dense()`. `f1_score()` keeps its
  name in this step. Fabian decided the scope and the single header on 2026-11-28.
- The console reports stay where they are, in `utils/eval_metrics/utils_eval_cdiagnostics.hpp` and in
  `trex::utils::eval::cdiagnostics`.
- The biobank screening has a folder of its own, `trex_selector_methods/ad/trex_biobank_screening/`, which
  is the name of its namespace. It lay in the folder of the Screen T-Rex.
- The four old include paths stay for one release as forwarding headers with a compile-time note, the
  three of the metrics and the one of the biobank screening. The test of the old names includes them.
- One message names a renamed function ("cluster_dummies::run_corr_hac: unsupported linkage method.").
- The vendoring script of the R package, the list of vendored folders of the ruler and the install smoke
  test know the folder `metrics`. The consumer of the smoke test includes `metrics/metrics.hpp` from the
  installed tree.
- The R and the Python surface do not change. Their bindings call the new C++ names, and the names that R
  and Python users write are the old ones until their steps.
- Tests. `false_negatives()`, `precision()`, `recall()`, `fdp_dense()` and `tpp_dense()` had no C++ test and
  have one now. C++ 704, R 2,111 and Python 726.

### 2026-11-27

#### The enumerations of C++ take their final names

- The third step of the naming pass in C++. Six enumeration types take their names: `TSolverType` (before
  `SolverTypeForTRex`), `GVSLambda2Method` (`LambdaSelectionMethod`), `TikhonovLambda2Method`
  (`TikLambda2Method`), `TikhonovPenaltyStructure` (`TikPenaltyStructure`), `ScreeningMethod`
  (`ScreenTRexMethod`) and `TSolverScalingMode` for the scaling enumeration of the T-solvers, which had the
  name `ScalingMode` of the selectors' own enumeration.
- Every enumerator is SCREAMING_CASE now. 32 enumerators of seven enumerations changed: `LinkageMethod`
  (`WARD`, `SINGLE`), `DistanceMetric` (`EUCLIDEAN`), `SPCAMode` (`ACTIVE_SET`, `THRESHOLDED`), `NCGMPVariant`
  (`LINE_SEARCH`, `FULLY_CORRECTIVE`), `AccessMode` (`READ_ONLY`, `READ_WRITE`), the type of the dummy
  distribution (`NORMAL`, `STUDENT_T`) and `ExperimentStrategy`. The deprecated `BTSelectionMode` keeps its
  two.
- Every old enumerator stays for one release as a second name with the same value and
  `[[deprecated("Use <new name>")]]`, and every old type name stays as a deprecated alias. The test of the
  old names holds the 7 type names and the 32 enumerators at compile time.
- The private enumeration of `RegionError`, which records the class of an exception that leaves a parallel
  region, takes the names of the standard exception classes (`OVERFLOW_ERROR` for `std::overflow_error`).
  The plain forms `OVERFLOW` and `UNDERFLOW` are macros of `math.h` on macOS and Windows. Fabian agreed to
  the names on 2026-11-27.
- Two messages of the clustering name `DistanceMetric::EUCLIDEAN`.
- The deprecated names did their work in this step. `R CMD check` warned about two lines of the R binding
  that still used the old name of the scaling enumeration, and they were renamed.
- The R and the Python surface do not change. The names and the strings that R and Python users write are
  the old ones until their steps.
- Tests. C++ 700, R 2,111 and Python 726.

#### The files of the T-solvers follow their classes

- The second step of the naming pass in C++. The 16 solver headers, their 16 source files and the header of
  the solver options carried the old class names in their file names. Each takes the name of its class in
  snake_case, which is also the name of the R function: `tlars_solver.hpp` is `tsolver_lars.hpp`,
  `tools_solver.hpp` is `tsolver_ools.hpp`, and `solver_options.hpp` is `tsolver_options.hpp`. Fabian
  decided it on 2026-11-27 after an example of the include lines.
- Every old include path stays for one release as a forwarding header. It includes the new file and prints
  a compile-time note that names it. The library, the tests and the bindings include the new paths alone,
  and a test includes the 17 old paths.
- The family headers `lars_based.hpp`, `omp_based.hpp` and `afs_based.hpp` and every other header keep
  their names.
- The object lists of the R package follow through the vendoring script.
- Tests. C++ 700, R 2,111 and Python 726.

#### The naming pass starts: the C++ types take their final names

- The names of the three packages are settled for the feature release. Fabian decided them on 2026-11-27,
  question by question, and one list holds the 511 public names of today with the name each one takes. 260
  of them change. The aim is one name on C++, Python and R, so the paper on the software prints a single
  interface. The pass runs C++ first, then Python, then R, and each package is finished and checked before
  the next one starts.
- This entry is the first step in C++, the types. 42 classes and structs take their names. The selectors,
  controls and results follow the triad `TRex<Method>Selector`, `TRex<Method>Control` and
  `TRex<Method>Result` (`TRexDAControl` for `TRexDAControlParameter`, `TRexScreeningSelector` for
  `ScreenTRexSelector`, `TRexResult` for `SelectionResult`). The T-solvers are `TSolver<Name>`
  (`TSolverLARS` for `TLARS_Solver`, `TSolverOOLS` for `TOOLS_Solver`), with `TSolverBase`, `TSolverOptions`
  and `TSolverParams` (before `SolverHyperparameters`). The ML classes are `SVD`, `Ridge`, `RidgeCV`,
  `ElasticNet` and `ElasticNetCV`, and the class of the dummy distribution is `DummyDistribution`.
- Every old type name stays for one release as an alias with `[[deprecated("Use <new name>")]]`, so C++ user
  code keeps compiling and the compiler names the replacement. A new test holds the 42 aliases at compile
  time.
- The result types `TRexResult`, `TRexDAResult`, `TRexGVSResult` and `TRexBiobankScreeningStatistics` stand
  at the namespace level. They were nested in their selector classes, where the old nested names remain as
  aliases.
- Messages that name a class carry the new name (`TSolverAFS: rho must be in the range (0, 1].`). R and
  Python users read these messages too, and one test in R and one in Python that hold this text changed.
- Five T-solver classes are registered for serialization under their full class name, which is the key
  inside a saved solver file. The key strings stay as they were, so a file saved with an earlier version
  loads.
- The R and the Python surface do not change in this step. Their binding sources call the new C++ names,
  and their tests pass with the test files as they were, apart from the two messages.
- Tests. C++ 700 (one new), R 2,111 and Python 726.

#### The selection mode of BT, NN and the prior groups is deprecated

- Fabian, 2026-11-27: "since we must be sure here, I want that you make a comprehensive investigation".
  The question was whether `FeasibleOnly` and `RFaithful` of `BTSelectionMode` are two rules, which one
  the papers state, and what the difference does to a selection.
- The reading. Eq. (11), Algorithm 1 and Theorem 4 of the paper of the dependency-aware T-Rex selector
  (Signal Processing 234, 2025) take the largest selection among the cells of the calibration grid whose
  FDP estimate holds the target. That is `FeasibleOnly`. `select_var_fun_DA_BT` of the 1.x versions of the
  R package takes the largest count over these cells and then scans the whole array for it, so a cell
  above the target can win. That is `RFaithful`. The core function `select_var_fun` of the 1.x versions
  does the same, and the C++ core selector has the feasible rule without an option.
- The study. Both rules were applied to the arrays of one run, in 37,000 runs of the library (27
  settings, 500 replicates) and in 6,400 runs of the `trex()` function of the 1.x versions (11 settings,
  200 replicates). The selections differ in 2.6 % of the core runs, 12 % with BT, 35 % with NN and 11 %
  with the prior groups, and the two arms agree. For the core the mean FDP and TPP of the two rules differ
  by at most 0.003 and 0.004. With BT on the block design of the paper the whole-grid rule has the higher
  FDR and the lower TPR by 0.02 to 0.06, and both rules stay below the target, so the conclusion of the
  paper stands. With NN at low correlation the whole-grid rule exceeds the target (FDR 0.37 against 0.02
  at the target 0.2, TPR 0.25 against 0.58). In no setting was it better beyond the noise.
- The decision of Fabian. The option is deprecated, and `FeasibleOnly` becomes the only rule. `RFaithful`
  still runs. C++ marks the enumeration, the enumerator and the field `bt_selection_mode` with
  `@deprecated`. `TRexDASelector` raises the deprecation warning of the package in R and a `FutureWarning`
  in Python when the mode reaches it.
- The texts. The help of the three surfaces said that the default mode mitigates the FDR excess of BT, NN
  and the prior groups at a very high correlation within the groups, and it placed the cost of
  `RFaithful` at a high correlation. The study supports neither. In blocks of five variables with a
  correlation of 0.9 and 0.95 and no independent predictors both rules exceed the target alike (BT 0.340
  against 0.343, and 0.444 against 0.441). The paragraph now says that the selector can exceed the target
  there, where it had named TLARS alone, and that a greedy solver lowers the excess slightly and does not
  remove it (TOMP with BT 0.322 and 0.397, an indication from three settings).
- Tests. R and Python pin that the default and an explicit `FeasibleOnly` stay silent, and that
  `RFaithful` warns with the text of the package and still runs.

### 2026-11-26

#### The coordinate-descent solver family is excluded from the packages

- Fabian, 2026-11-26: "We don't remove the TCD family, we exclude them from the project and transfer the
  code and ideas about it" to a research topic of its own. "The aim is to cleanly take them out of the
  established software C++ library and the Python and R packages." The family is deprecated since C++
  1.0.1, R 2.0.2 and Python 1.0.1. Its sources, tests and studies lie in a research folder outside the
  repository, and the tag `v1.0.3` is the last state that builds and runs it.
- C++. The four classes under `tsolvers/ad/linear_model/cd_based` and the umbrella header `cd_based.hpp`
  left, with the enumerators TCDLASSO, TCDENET, TCDIENET and TCDTIKNET of `SolverTypeForTRex` and
  `ENSolverType::TCDENET`. The options that only the family read left with them: the six `cd_*` fields,
  `kappa_dummy`, `fold_dummies` and `group_penalty` with the enumeration `GroupPenaltyVariant` in
  `SolverOptions`, the six `cd_*` fields of `SolverHyperparameters`, and `fold_dummy_coupling` of
  `TRexTikhonovControlParameter`.
- R. The classes `TCDLASSO_Solver`, `TCDENET_Solver`, `TCDIENET_Solver`, `TCDTIKNET_Solver` and
  `TCDSolver_Base` left, with the four solver names of `trex_control(solver = )`,
  `trex_gvs_control(en_solver = "TCDENET")`, the six `cd_*` arguments of `trex_control()` and
  `tsolver_options()`, `kappa_dummy`, `fold_dummies` and `group_penalty` of `tsolver_options()`, and
  `fold_dummy_coupling` of `trex_tikhonov_control()`.
- Python. The subpackage `trexselector.tsolvers.ad.cd_based` with its four classes left, with the
  enumerators, `GroupPenaltyVariant` and the same fields of `SolverOptions`, `SolverHyperparameters` and
  `TRexTikhonovControlParameter`.
- No stub, alias or message of the family stays. A call that names a member of the family or one of its
  options meets the ordinary error for an unknown name on the three surfaces.
- The four enumerators sat in the middle of `SolverTypeForTRex`. The integer values of TOMP, TGP, TACGP,
  TMP, TNCGMP, TOOLS and TAFS are 9 to 15 now, where they were 13 to 19. No archive of the library stores
  the enumeration, and R names the solvers by strings.
- What went with the family in the selectors. The Tikhonov selector carried code that only TCDTIKNET
  reached: the route of the dispatch through the group vector (`tikhonov_group_centering` and
  `tikhonov_groups` of the runner and solver configuration), the flag of the decoupled dummy block
  (`tikhonov_fold_dummies`) and the two refusals of its constructor that named the family. The dispatch
  now constructs TIKNET with its penalty matrix and every other solver from the options alone. Its
  branch for the group vector of TIENET and TIENETAug left with `tikhonov_groups`. No caller reached
  that branch, because the dispatch refuses the two solvers and the T-Rex+GVS selector constructs its
  solvers itself.
- The deprecation mechanism stays for later use and has no caller now: `.warn_deprecated()` in R, and
  `trexselector._deprecation.warn_deprecated()` with `deprecation.hpp` in Python. Its text no longer
  names a release or the homotopy solvers. It reads "<old> is deprecated. Use <new>.", and each surface
  tests it on its own. The R test binds the internal function with `TRexSelector:::`, because the
  workflow runs the tests against the attached package, which shows exported names alone.
- Tests. The tests of the family left with it. Four equivalence tests of the Tikhonov selector compared
  it with the T-Rex+GVS selector running TCDIENET. They run the reference with TIENET now and hold. The
  memory-mapped run of the T-Rex+GVS selector is compared on TIENET as well.
- The trigger of an error inside the random experiments. The convergence error of the family was the
  one error that a test could raise from inside the experiments. The C++ tests take the refusal of
  TIENET by the dispatch of the plain selector in its place. R and Python refuse that solver at
  construction, so their tests take an option that the solver checks and the selector does not: TAFS
  with `rho_afs = 0`. The loop of the T-Rex+GVS selector has no such trigger left at the selector level,
  and the unit tests of `RegionError` cover its mechanism.
- Documentation. The READMEs of the three packages count sixteen T-solvers in three families. The help
  of the controls, of the solver options and of the selectors no longer names the family, and the map
  of the class references lost its four entries. The news file of the R package lists what left and
  what replaces it. The C++ help of `tikhonov_K` no longer advises a unit diagonal "so the real columns
  carry the same ridge as the dummies". The advice belonged to the decoupled dummy block, and with the
  folded coupling a dummy carries the ridge of its variable for every diagonal.
- Selections with the remaining solvers do not change.
- Verified: the platform round on the working tree, every step with exit 0. macOS: 699 C++ tests, 2,105 R
  tests, 725 Python tests, `R CMD check --as-cran` with Status OK, Sphinx and Doxygen without a warning.
  The five manylinux wheels each pass the 725 Python tests. Ubuntu arm64: 699 C++ tests, 2,096 R tests,
  725 Python tests. Ubuntu x86-64: 699 C++ tests. Under clang with libc++ the R package passes its 2,105
  tests, and an error raised inside the random experiments arrives in R with its text. Before the
  exclusion the counts on macOS were 763, 2,229 and 829.

## TRexSelector C++ 1.0.3 / R 2.0.3 / Python 1.0.3

The patch release after C++ 1.0.1, R 2.0.2 and Python 1.0.1. An error raised inside the random
experiments lost its class and its text on one check platform of CRAN, and it keeps both now. The release
changes neither results nor the interface. Versions: C++ SDK 1.0.3, R TRexSelector 2.0.3, Python
trexselector 1.0.3. The C++ SDK and the Python package have no version 1.0.2, so the three packages agree
in their minor and patch numbers. Released: TRexSelector 2.0.3 on CRAN on 2026-11-20, the GitHub release
v1.0.3 and trexselector 1.0.3 on PyPI on 2026-11-22.

### 2026-11-22

#### The C++ SDK and the Python package take the version 1.0.3

- The finding. R TRexSelector 2.0.3 is on CRAN since 2026-11-20. The C++ SDK and the Python package carried
  1.0.2 in the tree since 2026-11-19, and that version was never published. The patch numbers of the
  packages differ since R 2.0.1, which was a release of the R package alone.
- The version of the C++ SDK and of the Python package is 1.0.3 in `cpp/CMakeLists.txt`,
  `Python/trexselector/pyproject.toml` and `CITATION.cff`. No version 1.0.2 exists. R 2.0.3 pairs with C++
  1.0.3 and Python 1.0.3, so the minor and the patch number of the three packages agree.
- The R package does not change. No file of it names the version of the C++ SDK.
- Fabian, 2026-11-22: "My goal is that x.0.3 is clean on Cpp and Python as well."
- Verified: the platform round on the working tree, every step with exit 0. macOS: 763 C++ tests, 2,229 R
  tests, 829 Python tests, `R CMD check --as-cran` with Status OK, Sphinx and Doxygen without a warning.
  The five manylinux wheels are trexselector 1.0.3, and each passes the 829 Python tests. Ubuntu arm64: 763
  C++ tests, 2,220 R tests, 829 Python tests. Ubuntu x86-64: 763 C++ tests. The source archive of the
  Python package is `trexselector-1.0.3.tar.gz` with 305 files, all of them tracked.

#### The README of the repository names the citation file first

- The section "Citing" of the root README.md opens with a sentence that sends the reader to CITATION.cff
  for citing the software and the literature it is built upon. The file names the software and twelve
  references. The wording is Fabian's.
- The root README.md is the front page of the repository and takes part in no build. The C++ SDK, the R
  package and the Python package carry README files of their own, and they do not change.

#### The citation file names the release day of C++ 1.0.3 and Python 1.0.3

- `date-released` of CITATION.cff names 2026-11-22, the day of the GitHub release `v1.0.3`. It named
  2026-11-19, the release day of 1.0.1. The header of this section loses "(in preparation)".
- The dry run went through before it. The workflow Python Wheels ran on main with the target `testpypi`
  and uploaded trexselector 1.0.3 to TestPyPI. The wheel for CPython 3.12 on macOS arm64 was fetched from
  there into a fresh environment on a machine outside the runner, and the 829 Python tests passed against
  it.
- The release dates in the header of this section follow at the close, as for 1.0.1.

#### The release of C++ 1.0.3 and Python 1.0.3

- The GitHub release `v1.0.3` was published on main. Its run of the workflow Python Wheels built the
  wheels and the source archive from the tag and uploaded trexselector 1.0.3 to PyPI after the approval
  of the deployment. The record on PyPI shows 19 files, 18 wheels and the source archive. The header of
  this section names the release dates.
- The wheel for CPython 3.12 on macOS arm64 was fetched from PyPI into a fresh environment, and the 829
  Python tests passed against it.
- The tag started no workflow beside the run of the release. That is the proof for tags which the entry
  of 2026-11-19 on the push trigger `branches: ['**']` left to this release.

### 2026-11-19

#### The push of a tag starts no workflow

- The finding at the release `v1.0.1`. Publishing the release created the tag, and GitHub counts a new tag
  as a push. The push triggers of the four workflows named path filters alone, and GitHub does not
  evaluate path filters for the push of a tag. So C++ Tests, R Package, the line ruler and a second Python
  Wheels run started on the tag, beside the run of the release that publishes.
- The push trigger of each workflow names `branches: ['**']` now. A workflow that names branches and no
  tags does not run for a tag, and with both filters a push must be one of a branch and match the paths.
  Pushes of branches, pull requests, manual runs and the release trigger of Python Wheels are unchanged.
- Verified: the four files parse, and GitHub's page on the workflow syntax states the rules used. The
  proof for pushes of branches is the run of this commit on `dev_beyond`, where every workflow starts
  because its own file changed. The proof for tags comes with the next release.

#### An error from inside the random experiments keeps its class and its text

- The finding. CRAN's check flavor r-devel-linux-x86_64-fedora-clang reported an ERROR for R 2.0.2 on the
  day after its publication, one failed test of 2,229: `test-trex_gvs.R:769`, "an unconverged coordinate
  descent is an error and the design comes back". `select()` threw, but R received "c++ exception (unknown
  reason)" where the message of the solver was expected. The other flavors that had run 2.0.2 were OK.
- The cause. That machine builds the package with clang and libc++, and its R process also holds GNU's C++
  library through system libraries. A plain throw and catch works across the two runtimes. An exception
  carried by `std::exception_ptr` does not. Thrown again by `std::rethrow_exception`, it matches
  `catch (...)` alone, so the glue of Rcpp sees neither its class nor its text. The library carried the
  first error of the parallel loop of the random experiments out of the OpenMP region this way, at three
  places: the loop of the GVS selector and two paths of the experiment runner.
- The age of the defect. The three places are unchanged since 2.0.0. The defect showed with 2.0.2, because
  an unconverged coordinate descent became an error there (555b300) and its test was the first to raise an
  error inside the loop (c3e1ff5). The tests of 2.0.1 expected errors of `select()` only where they are
  raised before the loop.
- The fix. `RegionError` (`trex_utils/trex_region_error.hpp`) records the kind and the text of the first
  error inside the region and throws a fresh exception of the same standard class after it. Ten standard
  classes keep their identity, and an exception of another class arrives as `std::runtime_error` with its
  text. The three places use it, and `std::exception_ptr`, `std::current_exception` and
  `std::rethrow_exception` are gone from the library. Results and interfaces do not change.
- New C++ test `test_trex_region_error` with eight cases: every standard class keeps kind and text across
  an OpenMP region, the first error wins, and another class becomes `std::runtime_error`.
- The R tests ask for two threads at most. One test ran a solver step with four threads and constructed a
  solver with three, which CRAN's machines cut to two with a warning of the OpenMP runtime. Both use two.
- A stand-in for that machine. An Ubuntu container builds the package with clang 18 and libc++ and with
  the flags of CRAN's Fedora machines, with Rcpp built the same way, and its R process holds GNU's library
  as well. Before the fix it reproduced CRAN's message for the failing call, and R aborted in the next
  test. With the fix the call carries its message, and the 2,229 R tests and the examples of the 69 help
  pages pass under a thread limit of two. The same tool builds the package with clang and GNU's library
  (2,220 tests) and without OpenMP (2,229 tests), fails on a warning of the package's own sources and on a
  thread request above two, and scans the sources for `std::exception_ptr`. It is a step of the platform
  round from this day on. Tool and evidence: notes/cran_machines/.
- Fabian, 2026-11-19: "So we may first go to 2.0.3". The patch carries C++ 1.0.2 and Python 1.0.2 as
  well, one release of the three from one tree.

## TRexSelector C++ 1.0.1 / R 2.0.2 / Python 1.0.1

The fix release after R 2.0.1. It collects the work since the sources of R 2.0.1
went to CRAN, and it changes results in several places. The dependency-aware selector takes its
penalty from the last step for all methods, its AR1 window follows the magnitude of the
coefficient, and it runs the greedy solvers with the exchangeable-tie band by default. The Tikhonov
selector runs on the homotopy solver TIKNET alone. The biobank
screening gives every phenotype its own seed, and the screening selector reports an FDR estimate of 1
for an empty selection. A coordinate-descent solve that has not converged is an error. Beside the
corrections the screening selector gains a nearest-neighbor variant, a read-only memory-mapped design
serves where nothing is written into it, the coordinate-descent solver family is deprecated ahead of
its removal in the next minor releases, and the R package compiles in less time. Versions: C++ SDK
1.0.1, R TRexSelector 2.0.2, Python trexselector 1.0.1. Released: TRexSelector 2.0.2 on CRAN on
2026-11-18, the GitHub release v1.0.1 and trexselector 1.0.1 on PyPI on 2026-11-19.

### 2026-11-19

#### The citation file names the release day of C++ 1.0.1 and Python 1.0.1

- `date-released` of CITATION.cff names 2026-11-19, the day of the GitHub release `v1.0.1`. It named
  2026-11-17, the day planned on 2026-11-15. Fabian, 2026-11-18: "Day of the GitHub release".
- The dry run went through before it. The workflow Python Wheels ran with the target `testpypi` and
  uploaded trexselector 1.0.1 to TestPyPI. The wheel for CPython 3.12 on macOS arm64 was fetched from
  there into a fresh environment on a machine outside the runner, and the 829 Python tests passed against
  it. Evidence: notes/handover_2026-11-18/pypi_release/.
- The release dates in the header of this section follow at the close, as for 1.0.0.

#### The release of C++ 1.0.1 and Python 1.0.1

- The GitHub release `v1.0.1` was published on main. Its run of the workflow Python Wheels built the
  wheels and the source archive from the tag and uploaded trexselector 1.0.1 to PyPI after the approval
  of the deployment. The record on PyPI shows 19 files, 18 wheels and the source archive. The header of
  this section names the release dates.
- The wheel for CPython 3.12 on macOS arm64 was fetched from PyPI into a fresh environment, and the 829
  Python tests passed against it.
- Publishing the release creates the tag, and GitHub counts that as a push. Path filters are not
  evaluated for the push of a tag, so every workflow ran on the tag beside the run of the release.
- The second Python Wheels run, the one of the tag push, failed once on Windows. The wheel of CPython
  3.12 was compiled, and the removal of the temporary build folder of scikit-build-core ended with
  `PermissionError: [WinError 32]`, the folder being used by another process. The runner then terminated
  one orphan process, `vctip`, a helper of the Microsoft compiler. The log names no test and no compiler
  line. The re-run of the job passed, and the release run never showed the error. A build folder
  outside the temporary one is the open cure. Evidence: notes/handover_2026-11-18/pypi_release/.

### 2026-11-18

#### The clangd flags of one machine leave the repository and the source archive

A check of the source archive of the Python package before the upload to PyPI listed its files and
searched them for absolute paths. Evidence: notes/handover_2026-11-18/pypi_release/.

- The finding. `Python/trexselector/.clangd` and `R/TRexSelector/.clangd` were tracked. They give clangd
  the include paths of one developer machine, among them three lines with its home folder, which the
  rule on personal content keeps out of every commit. Both files are in the repository since its first
  commit. The Python one went into the source archive, because the archive holds every tracked file of
  the package folder. The R one never reached CRAN, because `.Rbuildignore` names it.
- The two files are no longer tracked and stand in `.gitignore`, beside the settings of the editor that
  were ignored before. A checkout keeps its own copies. `.clangd` at the root and `cpp/.clangd` stay,
  because they hold no path.
- `sdist.exclude` of pyproject.toml names `.clangd`, so an archive built in a checkout that has the
  file leaves it out as well. The archive of 1.0.1 has 305 files where it had 306. The wheels never
  held the file.
- Fabian, 2026-11-18: "Fix before the release". The history of the repository and the archive of Python
  1.0.0 keep the lines.

### 2026-11-17

#### The Python selectors warn before they refuse a deprecated solver type

Fabian, 2026-11-17: "Let Python also warn and then refuse." An audit of the deprecations before the push
compared the notices of R and Python per selector and per solver name of the coordinate-descent family.
Evidence: notes/handover_2026-11-17/deprecation_audit/ (AUDIT.md and the two parity matrices).

- The two surfaces differed in eight cells. For `TCDIENET` and `TCDTIKNET` the plain, the
  dependency-aware, the screening and the biobank selector of R raise the deprecation warning and then
  the error. Those of Python raised the error alone, because the root wrappers check the solver type
  before the compiled class is constructed, and the warning is raised there.
- `_validate_core_solver_type()` raises the `FutureWarning` of the family before the `ValueError` for
  the two types. The warning names the homotopy solver of the same problem and points at the line of
  the caller, as it does for a type that a selector runs. A refused type that is not deprecated
  (`TIENET`, `TIENET_AUG`, `TIKNET`) raises the error alone, as in R. The two matrices are equal now.
- R and C++ do not change, so the tarball of R 2.0.2 stays as it was checked. The documentation needs
  no change either. It says on the three surfaces that a selector that receives a name of the family
  raises the warning, which now holds for Python as well.
- Tests: eight cases for the warning before the refusal with the design untouched, and eight for the
  refusal without a warning. The first eight fail on the build without the change. Verified on a
  fresh wheel on macOS and on the manylinux wheels of CPython 3.10 to 3.14, 824 tests each.

#### `getLambda()` on four more Python solver classes, found by a double check of the interfaces

Fabian, 2026-11-17: "Please also make another double check of the namespaces and user APIs across the
three packages." The public names of the three surfaces were dumped by a run (the exports of R, the
public names of Python, C++ from the Doxygen XML of the headers) and compared with each other and with the
inventory of 2026-11-14. Tools and report: notes/handover_2026-11-17/api_parity/PARITY.md.

- What agrees: seven selectors, eight controls with the same parameters (116 fields in C++ and Python,
  the R parameters after three known renames), 216 compared defaults, 19 enumerations with the same
  members, and 20 solver classes with the same names and constructor arguments.
- The gap: `TLASSO_Solver`, `TENET_Solver`, `TSTEPWISE_Solver` and `TSTAGEWISE_Solver` return their
  lambda path in R (`get_lambda()`) and in C++ (`getLambda()`, inherited from `TLARS_Solver`), and the
  Python classes had no such method. Python had it on `TLARS_Solver`, `TIENET_Solver` and
  `TIKNET_Solver`. The four bindings gain `getLambda()`. The text of the T-ENET method carries the note
  of the C++ documentation: an initial entry and then one value per step.
- Test: the five classes of the family return one finite, non-negative value per step, and T-ENET one
  more. The relation held on 200 random data sets per class. One stub follows.
- Two further findings concern R and are in the plan: `trex_da_control()` refuses the method name
  "PRIOR_GROUPS", which Python and C++ take beside prior groups, and `mem_matrix()` takes every string
  but "readonly" as "readwrite".

### 2026-11-16

#### The documentation of the band states where its evidence ends

Fabian, 2026-11-15: "can we adaptively estimate the tie-breaking level rather setting it fixed, or have
we already done that?" A sensitivity study of the level came first. Evidence:
notes/handover_2026-11-15/tie_band_sim/ANALYSIS.md (the third run and the reference at 0.95).

- The level and the floor of the band, T-OMP on the designs of the study of 2026-11-15 and on new ones
  at a correlation of 0.95 (36,000 selector runs, 500 per cell, target 0.2). Up to 0.9 the fixed level
  of 0.25 is confirmed. It is the smallest tested level that holds the target with a margin at 0.9 (FDR
  0.135 to 0.144, against 0.180 to 0.208 at a level of 0.1), the response to the level is smooth, and
  the floor does not matter between 0.5 and 0.7.
- At a correlation of 0.95 the target no longer holds. T-OMP with the band has an FDR of 0.297 at a
  support gap of 100 and of 0.244 in the random support, against 0.414 and 0.467 without the band. The
  path solver T-LARS on the same data sets has 0.234 and 0.152, where it had 0.07 to 0.09 at 0.9. So
  the limit belongs to the selector with the method AR1 first, and the level of the band adds 0.06 to
  0.09 to it. A level of 0.5 brings T-OMP to about the values of T-LARS.
- The class documentation of the dependency-aware selector on the three surfaces, guide page 04 and
  NEWS.md say that the study shows the control up to a correlation of 0.9, and they name the FDR at
  0.95 for T-LARS and for T-OMP with the band. No code changes.

#### The platform round before the release: three tests that held on macOS alone

The round ran the tree on macOS and in containers: Ubuntu 24.04 on arm64 with the three CI jobs,
`R CMD check --as-cran` under R-devel on x86-64, the manylinux wheels of CPython 3.10 to 3.14, the
objects of the R package under clang 14 with libc++ 14 and under MinGW-w64, and the C++ tests on Ubuntu
x86-64. The commits since 2026-11-10 had run on macOS only. Three tests failed on Linux, each for a
cause that macOS hides. Tool and evidence: notes/handover_2026-11-16/ (platform/, seed_test/FINDINGS.md).

- A test that hoped for a second outcome among twelve dummy draws. The R test of the per-phenotype
  seed of the biobank screening ran twelve copies of one noise response and expected that the
  screening result differs for at least one of the twelve seeds. On its data the screening gives the
  same selection for 92 % to 93 % of the seeds (500 seeds, macOS and Ubuntu), so twelve seeds agree
  with a probability of 0.36 to 0.43. On macOS one of the twelve differs, and with the dummies of
  libstdc++ none does, on Ubuntu and under R-devel. The Python and the C++ test made the same
  assumption and passed by their draws.
- The three tests now run single phenotypes until a seed changes the result, at most 1,000 of them,
  and then run that many copies of the response. Every copy has to reproduce its single run, which a
  shared dummy draw cannot do for the last one. The C++ test builds its data from the raw output of
  `std::mt19937`, which is the same on every platform, where it drew them with
  `std::normal_distribution`. Over 500 seeds the six compared fields take 11 values on the data of
  the Python test and 14 on those of the C++ test, with largest shares of 0.33 and 0.25.
- The same pattern in the screening test of the four strategies in R and Python: it expected other
  relative occurrences from `PERMUTATION` than from `STANDARD` at one seed, and the two are equal for
  84 of 500 seeds on the R data and for 61 of 500 on the Python data. The tests take the first seed at
  which the two differ, at most 200.
- Bit identity asked across a restore. The R test of a memory-mapped D compared the coefficients of a
  run on a file that an earlier solver had preprocessed and restored with the run in memory, bit by
  bit. `restore()` is exact up to rounding: about 75 of the 480 entries of the file differed from the
  original by up to 3.3e-16, on arm64 and on x86-64, and the coefficients then differ in their last
  bits. The test held on arm64 by the bits of its data and failed under R-devel on x86-64. The run
  takes a fresh file of D, for which the identity holds on both.
- An unspecified order of evaluation in the Python solver bindings. The constructors that take X and D
  as they are checked the two arrays inside one argument list. Clang and GCC on arm64 checked X first
  and GCC on x86-64 checked D first, so for two arrays that are not writable the message named X on
  macOS and D in the manylinux wheels, where the test of the message failed. `solver_design_refs()`
  checks X and then D in two statements, and the four constructors use it.
- Clean in the round: the 37 objects of the R package compile under clang 14 with libc++ 14 and under
  MinGW-w64 without a warning in the package's sources, the merged binding unit has 3,166 COFF
  sections of the 32,767 the format allows, and every compile line under R-devel carries `-fopenmp`.

### 2026-11-15

#### The exchangeable-tie band is on by default under T-Rex+DA and acts in every greedy solver

Fabian, 2026-11-12: "is the tie-breaking mechanism still needed once the DA variants are changed?"
Evidence: notes/handover_2026-11-15/tie_band_sim/ (two runs, 132,000 selector runs, ANALYSIS.md).

- The band is still needed. On the designs of the Examples demo that motivated it (AR(1) columns,
  n = 300, p = 1,000, 10 actives, SNR 2, target 0.2, K = 20, method AR1, 1,000 runs per cell) each of
  the seven greedy solvers exceeded the target at a correlation of 0.9 without the band, with an FDR
  of 0.21 to 0.27 in all three supports and by more than two standard errors in every cell. With a
  band of 0.25 the FDR was 0.13 to 0.17, at a TPR lower by 0.07 to 0.13. The numbers of TOMP and TAFS
  equal those of July 2026, so the penalty of the last step did not touch the cause: the false
  discoveries sit beside the active variables. Below 0.9 the target held without the band (0.07 to
  0.10 at 0.8), and the band cost 0.03 to 0.05 in TPR at 0.8, at most 0.01 at 0.7 and nothing at
  0.5. T-LARS stayed at or below 0.09 in every cell.
- Fabian: "let us set the band on by default, so that we stay below the target FDR", in the fix
  release. `exch_tie_alpha` of SolverHyperparameters defaults to -1, "the selector decides".
  TRexDASelector resolves it to DA_EXCH_TIE_ALPHA = 0.25 in its constructor. Every other selector
  runs without the band, 0 switches it off and a positive value sets it. The stand-alone option of
  SolverOptions keeps 0. In R the default of `trex_control(exch_tie_alpha = )` is -1.
- Fabian: "all the solvers need the band". TGP, TACGP, TMP and TNCGMP had none, although the guides
  named "the orthogonal matching pursuit family". They call `applyExchangeableTieBreak()` in their
  step now. In the run they behave as TOMP does, with an FDR of 0.22 to 0.27 without the band at 0.9
  and of 0.14 to 0.15 with it.
- A guard in `applyExchangeableTieBreak()`: a top candidate that is already active is not replaced.
  TGP, TACGP, TMP and the line-search TNCGMP re-select active variables, and the band decides which
  member of a cluster enters, not whether a variable is refined. TOMP, TOOLS and TAFS never see an
  active candidate, and on the new build they reproduce the rows of the first run.
- Documentation: the help of the option on the three surfaces names the seven solvers and the
  default. The class documentation of the dependency-aware selector gains the section on greedy
  solvers with the evidence. Guide page 04 states the default with the numbers, and its example runs
  on the default control. The header of the solver dispatch said "trex+DA" and says T-Rex+DA.
- Tests on the three surfaces: with a wide band each of the seven solvers (both variants of TNCGMP)
  draws its first pick from the cluster and has one first pick without the band. The default run of
  the dependency-aware selector equals the run with 0.25 and differs from the run with 0. The default
  run of the plain selector equals the run with 0. In C++ a probe on TMP shows that an active
  candidate keeps its pick.

#### The release files carry R 2.0.2

- DESCRIPTION and configure.ac carry version 2.0.2. `configure` is regenerated with Autoconf 2.73 and
  `inst/CITATION` with `tools/references/make_inst_citation.py`, and only their version lines change.
  The C++ SDK and the Python package carried 1.0.1 already.
- `date-released` of CITATION.cff names 2026-11-17, the day planned for the release (Fabian,
  2026-11-15). The header of this section loses "(in preparation)". The release dates follow at the
  close, as for R 2.0.1.
- cran-comments.md follows after the platform checks, because it reports them.
- The feature release is planned for the end of November as 2.1.0 (Fabian, 2026-11-15): the removal of
  the coordinate-descent family and the naming pass change the interface, and the deprecation texts of
  this release name that version.

#### NEWS.md of 2.0.2 read as a whole: one wrong entry and the missing corrections

- One entry was wrong against the published sources. It said that the default solver name of 2.0.1 gave
  TIKNET in the Tikhonov selector and that the selections do not change. 2.0.1 ran TCDTIKNET by default
  (a4491de changed that), so the results of every run without a named solver change. The entry says so
  now, with the numbers of a4491de.
- The corrections of 2026-11-10 to 2026-11-12 had no line, because their commits describe them in
  HISTORY alone. Added in the user's view: the seed per phenotype of the biobank screening (8d2189f),
  the FDR estimate of 1 at an empty selection and the checked bootstrap parameters (416cf1c), the error
  on an unconverged coordinate-descent solve and the design given back after an error (555b300), the
  AR1 window for a negative coefficient (a077253), the warning for a coefficient outside [-1, 1] and
  the three new parameters of `trex_screen_control()` (79c4101), the read-only memory-mapped design
  with `D` and `Y` as memory-mapped files (9ab85fd), the FDR level of a biobank result (3f36bb6), the
  help example of the dependency-aware selector (45c2dd3) and the shorter compile (c66f5e1).
- Two blank lines that split the lists of "Changed" and "Fixed" are gone.

#### Three bibliography entries completed and their reference lines rendered anew

The fields were read from the pages of the papers on 2026-11-12 and waited for the staged work of that
week (old item 19c of the plan). The ORCID iDs of the authors, the other half of that plan step, move to
the 2.1.0 release (Fabian, 2026-11-15).

- `tibshirani2015stagewise` gains `number = {78}` and `zhang2026afs` `number = {35}`, the numbers of the
  articles in their volumes of the Journal of Machine Learning Research. `locatello2017mpfw` gains
  `pages = {860--868}`, and its series reads "Proc. Mach. Learn. Res." in place of "JMLR: W&CP", the
  name the series carried before.
- The reference lines of the three solvers that cite the entries are rendered anew with
  `tools/references/render_references.py`: TSTAGEWISE, TNCGMP and TAFS in the C++ headers, in the R help
  (`R/tsolvers.R`, three Rd pages) and in the Python docstrings with three stubs. The three guide pages
  09 read the bibliography and follow without a change.
- The copy of the bibliography for the R vignettes and the vendored sources of the R package are
  synchronized. NEWS.md of the R package names the change.

#### The memory tests measure the live heap and no longer fail under load

MLMemory.RidgeCVLowMemory failed once (0.5007 against a budget of 0.5 times the design) in a parallel test
run beside two builds. Fabian: "failing tests are not accepted. We try it again, otherwise we must refine
the test. No commit before we have not found a solution." Evidence with all series:
notes/handover_2026-11-15/memory_test/.

- The cause. The tests read the peak resident set of the process over one call. On macOS that is no
  constant of the call: a cross-validation runs its fits one after another, and how the allocator
  reuses the freed blocks of one fit for the next differs between runs and with the load. The
  low-memory ridge CV gave 0.20 to 0.54 for identical input. Reproduced in 2 of 20 repetitions of
  `ctest -j 12` and in 3 and 6 of 60 runs with twelve copies at once, never idle. One BLAS thread gives
  the same spread. Under the same load RidgeCV reached 3.95 of 4.0 and ElasticNetCVLowMemory 0.287 of
  0.3. On Ubuntu 24.04 with Eigen 3.4 the value is stable (RidgeCV 4.57 to 4.61).
- The first attempt, wider budgets for the three cross-validation tests, held in every stressed run and
  was dropped: the macOS value has no ceiling, and one fold block that is not reused looks like a copy
  of the design.
- The cure. The tests measure the bytes that are live on the heap, from `malloc_zone_statistics` on
  macOS and `mallinfo2` on glibc 2.33 or later, sampled by a second thread without a pause while the
  call runs. The peak depends on what the call allocates. The sampler can miss a short peak and never
  reports more than the peak, so load lowers the value at most. On every other platform the file holds
  one skipped test, as before on Windows. The tests no longer need a process of their own.
- Measured peaks, macOS with Eigen 5.0 and Ubuntu with Eigen 3.4: ridge CV 2.84 and 4.41, elastic net
  1.09 and 1.09, elastic net CV 1.34 and 1.09, SVD 0.33 and 0.22, ridge 0.27 and 0.08, PCA 0.34 and
  0.22, scaler 0.006 and 0.004, low-memory ridge CV 0.18 and 0.19, low-memory elastic net 0.093 and
  0.091, low-memory elastic net CV 0.094 and 0.091. Idle, 15 runs per test: one value per test, except
  the elastic net CV on macOS, whose peak is very short (1.29 to 1.34).
- The budgets stay as they were. Only ridge CV changes, 4.0 to 3.3 under Eigen 5 and 5.0 to 4.9 under
  Eigen 3.4, half a design above the peaks, because the old ones would let a copy of the design pass
  under the new measure. A copy held over the call raises every test by exactly 1.0 and fails all ten.
- After: twelve copies at once, 456 runs on macOS and 456 on Ubuntu, no failed run and no value above
  the idle value. 20 repetitions of `ctest -j 12` without a failure. C++ 751 of 751.

#### The screening: what two simulations showed, in the documentation

Fabian, 2026-11-15, after the two Monte Carlo runs of the day (notes/handover_2026-11-15/da_nn_sim/ and
global_null_sim/, 1,000 replicates each, with an ANALYSIS.md per study): `TREX_DA_NN` stays in the fix
release (decision D5), the notes go into the documentation, and the bootstrap finding is documented ("the
screening was never published in combination with DA awareness, having some results can be insightful
for more and future work").

- `TREX_DA_NN` against `TREX_DA_AR1` and the plain screening, 34 settings, 375,000 runs. At the default
  threshold 0.02 the paired difference is -0.002 to +0.004 in FDR and 0 to +0.022 in TPR, and 95 % of
  the runs end with the same result. Both keep the expected number of false discoveries below the
  bound of the screening paper, p0 / (p + 1), in 22 of 27 dependent settings and fail in the same five
  (blocks at a correlation of 0.8, 30 actives of 300). The plain screening keeps it in 1 of the 27.
  With larger thresholds the variant buys power with false discoveries. The rule "no penalty for an
  empty group" is right on independent columns and removes the protection only when the threshold
  reaches the correlation of the data. The help of `rho_thr_DA` and of the variant says so.
- The bootstrap rule with a dependency-aware variant ended with an empty selection in 90 % to 100 % of
  the runs, for AR1 as for NN, where the plain screening is empty in 48 % to 73 %. The filter lowers the
  ordinary count that the confidence level has to reach. The help of `use_bootstrap_CI` says so. The
  rule is not changed.
- The equi-correlated regime, recorded: an FDR of 0.80 for the plain screening, AR1 and NN, and
  `TREX_DA_EQUI` selects nothing.
- The global null, 22 settings, 154,000 runs. The T-Rex selector is empty in 98.9 % of the runs, and
  the share of non-empty selections is below the target in all 66 cells (means 0.0001, 0.006 and 0.027
  at the targets 0.05, 0.1 and 0.2). The screening selects something in 24 % to 50 % of the runs with
  0.27 to 0.71 variables on average, which keeps the bound of the proof of Theorem 1. The statement
  "FDR <= 1 / R" holds in the mean and not run by run: with two or more selected variables (13 % of the
  null runs of the plain screening) the estimate is 0.5 or less and the FDP is 1. The window of the
  biobank screening covers the case (3 of 22,000 null runs fall into it). The class text gains the
  section "A response without signal" on the three surfaces, and the help of `estimated_FDR` points
  to it.
- Guide page 06 on the three surfaces carries the three notes in the sections on the bootstrap, on the
  dependent variables and in a new section. Its sentence "The L-loop strategy is forced to STANDARD
  here" was wrong since eea219a and is replaced.
- NEWS of the R package announces `trex_method = "TREX_DA_NN"`, which had no entry.
- Texts only. C++ 751 of 751, R 2,218, Python 798.

#### The guides and the READMEs use the short forms

T-Rex+GVS, T-Rex+Screening, T-Rex+SPCA and T-Rex+Tikhonov replace "T-Rex GVS", "Screen-T-Rex", "T-Rex
SPCA" and "T-Rex Tikhonov" in 95 lines of 28 files: the titles, tables and running text of the guide
pages 01, 02 and 05 to 08 on the three surfaces, the landing pages, the READMEs of R, Python and C++,
the two navigation files and three C++ guide examples. The search index of the R vignettes is rebuilt
(the heading "T-Rex+Screening" has the anchor `t-rexscreening`), and the README of the R package is
knit again. The heading "The elastic net policy" of page 05 stays with the parked page review.

#### The old method names leave the comments, the help texts and the progress messages

Fabian, 2026-11-14: the short forms are T-Rex+DA, T-Rex+GVS and T-Rex+Screening, and the names
"DA-TRex / GVS-TRex / Screen-TRex" change with the step of the core selector.

- 79 lines of the screening sources, the experiment runner, the R glue of the screening and the Python
  bindings. "Screen-TRex" is T-Rex+Screening, "Biobank Screen-TRex" is the biobank screening, and the
  progress messages of the two screening selectors follow. The strings of `method_used` ("Screen-TRex
  (ordinary)", "Screen-TRex (bootstrap-CI)") stay: they are results and belong to the naming pass.
- "the R reference" is "the 1.x versions" in trex_screening.cpp, trex_sd.hpp and the two augmented
  elastic-net solvers. The tests and HISTORY keep the old words.
- The help of `TENETAug_Solver` (R) and the header of the C++ solver named a function `trex_GVS()` of
  the old package. The 1.x versions have no such function. Both name the T-Rex+GVS selector of the 1.x
  versions and give the call, `trex(method = "trex+GVS")` (Fabian: the name is T-Rex+GVS, the lower-case
  string is the value of the argument).
- Comments, help texts and progress messages only. RcppExports.R, the help page, the vendored copy and
  the stub follow.

#### The core selector: the help on the three surfaces, the dummy distributions, the positions of R

Step 3 of the documentation comparison for `TRexSelector`, its control and its result, the last of the
selectors. Findings, probes and the four investigations: notes/handover_2026-11-15/doc_step3/
(CORE_findings.md, 29 findings). Fabian, 2026-11-15: "Let us fix the problems with core according to
CORE_findings.md".

- The result fields. `R_mat` is the number of selected variables per stopping time and voting level and
  has one row less than `FDP_hat_mat` and `Phi_mat`. C++ called it a "selection frequency matrix (T_stop
  × v_len)" and Python "empirical tail probabilities (p x T_stop)". The Python texts of `T_stop`
  ("maximum number of LARS steps run"), `fdp_hat_mat` ("p x |voting_grid|"), `phi_mat`, `phi_prime`
  ("smoothed selection probability") and `voting_grid` ("vote totals") are replaced by the content of
  the C++ texts.
- `T_stop` against the selection. Fabian: "T_stop is the stopping time, alias the number of included
  dummies. The T-solvers have run until T_stop dummies each", and "We must explicitly write down the
  divergence of T_stop vs the final choice, otherwise that confuses a user". The paper's Algorithm 2
  raises T while the estimate at the top voting level is at or below the target and then takes the
  largest selection over T' in {1, ..., T - 1}. The 1.x versions and the library do the same, with the
  tie rule "highest voting level, then latest stopping time". In a probe of 1,080 runs the selection
  sat one step before `T_stop` in most runs, for the path solvers and for the greedy solvers under the
  stagnation stop alike, and up to nine steps before it. The help of `T_stop` and of `select()` on the
  three surfaces and guide page 03 say so. A field for the stopping time of the selection is left to
  the naming pass of 2.1.0. Not changed: after an exit at T_max or by the stagnation stop the last step
  is feasible and dropped all the same, as in the 1.x versions (the paper keeps T_max). It held a
  larger selection in 1 of the 1,080 runs. Fabian: "we keep it, but we should set a comment about 1.x
  version mirror". The comment stands at the dropped row in trex.cpp, and the text of `drop_last_row`
  no longer calls the row "the step that violated the stopping criterion" in every case.
- `x_l2_norms` (Fabian: proposal A). The vector holds the divisor the normalizer applied and needs to
  restore X: the L2 norms under L2, the sample standard deviations under ZSCORE, ones under NONE. The
  values stay, the three help texts say what they are, and the name goes to the naming pass.
- The control. `opt_threshold` is the reference voting level of the L-loop ("Optimization threshold"
  before). `tloop_max_stagnant_steps` counts T steps in a row without a growing selection. A value of
  0 acted as 1 and is refused now (Fabian: "yes a"): the C++ constructor throws, `trex_control()` of R
  stops, and Python raises the ValueError of the core. `use_memory_mapping` concerns the dummy
  matrices. The solver lists of the stagnation default
  are complete in C++ and Python (TIENET, TIENET_AUG, TIKNET and the coordinate-descent family were
  missing). HCONCAT: "same FDR in simulations, not the same selection" where the enum said "same
  result" (3 of 20 data sets differed in a probe). The text of `lloop_strategy` no longer calls fresh
  dummies "essential for unbiased FDR calibration".
- Seeds. A seed of 0 or more makes a run deterministic and reproducible, a negative seed draws from
  the hardware entropy source, and a Monte Carlo study gives every trial a seed of its own or uses -1.
  The note of `trex_control()` in R said that a fixed seed "can inflate the empirical FDR". A probe of
  8 batches of 250 trials gave 0.0865, 0.0848 and 0.0841 for one fixed seed, a seed per trial and -1,
  with the same spread between the batches, so the claim is gone.
- Guide page 03, three surfaces. The stagnation stop is described through the selection (it said "the
  FDP estimate has not improved"). Under NONE only an all-zero column is refused (it said "constant
  columns are rejected in every mode"). The paragraph on the result fields explains `T_stop`, and the
  figure text no longer calls the null variables at `T_stop` the false positives of the selection.
- The dummy distributions. `ConstrainedSparseRademacher` has the default s = 0.1 in C++ and Python,
  which only the R glue had (Fabian: "Default of 0.1 is ok for all three"). R gains `p1` and `p2` of
  `"Mammen"`. The R glue takes both defaults from the core. The R help names every default, says that
  `a` is also the lower bound of the triangle and `b` its mode. The SD family is not reachable from R
  or Python: both hold the `ad` level only, and the sparse Rademacher distribution appears there as a
  dummy distribution of the augmented dummies.
- The positions of R (Fabian: "Yes, R counts from 1, we must fix that"). The errors of the data
  normalizer said "column 4 (0-based)" for the fifth column. `.r_positions()` in R/utils.R raises the
  row and column numbers by one, drops "0-based" and spells the scaling mode as the argument. It wraps
  the constructors of the seven selectors, the run of the SPCA and the biobank selector, the two
  power rules and `trex_normalize_design()`. Every other error passes as it is.
- The Python root selector gains a text on each of its 16 attributes, and `selected_indices` is
  annotated as the list it returns. The text of the core class no longer says that y is used without
  a copy. The comments of the wrapper class say what the getters return.
- "the R reference" is "the 1.x versions" in trex.hpp and trex.cpp. The class text lists the derived
  selectors with their short forms and no longer counts the SPCA selector among them.
- Tests. C++: the default of the sparse Rademacher constructor. R: the Mammen probabilities reach the
  dummy draw, the default s, the positions of a constant column, of an all-zero column under NONE and
  of an entry that is not finite, and an error without a position. The scaling test expects the
  positions of R. Python: the default s. The three surfaces test that a stagnation window of 0 steps
  is refused and that 1 runs.
- C++ 751 of 751, R 2,218, Python 798. `R CMD check --as-cran` Status OK, Sphinx 0 warnings, Doxygen 0
  warning lines.

### 2026-11-14

#### The Tikhonov selector accepts TIKNET alone, on the three surfaces

Fabian, 2026-11-14: the deprecated TCDTIKNET is refused now, in C++, R and Python ("I would prefer for
stability that we accept only Tiknet"). Up to here the selector took it with a deprecation warning, and
its removal was announced for the next minor release.

- C++. The constructor of `TRexTikhonovSelector` refuses every `solver_type` other than TIKNET. For
  TCDTIKNET the message adds that the deprecated solver is no longer accepted by the selector.
  `fold_dummy_coupling = false`, the decoupled dummy block that only TCDTIKNET had, is refused as well
  ("is no longer available"). The field stays until the removal of the family. The solver class
  `TCDTIKNET_Solver`, the enumerator and the dispatch stay as they are, deprecated: no selector reaches
  them any more, and the paths for it in the selector (the group-centering hooks, the flag of the
  decoupled block) are dead until the family is removed.
- R. `.check_tikhonov_solver()` accepts "TIKNET" alone and words the refusal of "TCDTIKNET". The plain
  selector said that "TCDTIKNET" needs a penalty matrix and pointed to `TRexTikhonovSelector`. It says
  now that no selector accepts it. Python: the binding no longer raises the deprecation warning for the
  name (the error of C++ comes instead), and the root check of the plain selector words it as R does.
- The documentation of the three surfaces says that TIKNET is the one solver and that `false` for the
  dummy coupling is an error. The sentences on the hooks of TCDIENET under GROUP_CENTERING are gone,
  because that route needed TCDTIKNET. NEWS of R has the change under "Changed" and the exception in
  "Deprecated".
- Tests, C++. The folded-coupling anchors against the GVS selector (group-mean K, singletons, the demo
  control with L capped at p over 80 cases, the six seeds of the L-growth) run TIKNET against
  GVS-TCDIENET and hold. GROUP_CENTERING is compared with SPARSE_GENERAL on the built matrix, and the
  all-singleton case checks that lambda_2 has no effect. The two tests of the lambda_2 guard run the
  default solver.
- The anchor "K = I equals the TCDENET base run" needed the decoupled dummy block and has no
  counterpart: with the FOLDED coupling a dummy shares the penalty of its variable, so K = I is the
  elastic net in the penalty and not in the run. A probe over 40 seeds (notes/handover_2026-11-14/
  tcdtiknet_refused/) shows it: at lambda_2 = 5 the run differs from the base selector with TENET,
  TENET_AUG and TCDENET in every seed, at lambda_2 = 0.5 in none, and at lambda_2 = 0 it equals them and
  TLASSO in all 40. The new anchor is the last one: at lambda_2 = 0 with i.i.d. dummies the selector
  selects what the plain selector selects with TLASSO.
- The test that a `select()` ending with an error gives X back and retires the selector used an
  unconverged TCDTIKNET solve. It runs the same problem through the GVS selector with TCDIENET and one
  group per variable now (C++ in the restore tests, R and Python in the GVS tests).
- Removed without a replacement in R and Python: the two equivalences of the coordinate-descent solver
  (K = I against TCDENET, group-mean K against GVS-TCDIENET). C++ holds the anchors.
- C++ 751 of 751, R 2,198, Python 797.

#### The GVS selectors of R and Python refuse a solver that does not fit, as C++ does

Finding 1 of TIKHONOV_findings.md, second half (Fabian, 2026-11-14: "we fix now"). His three decisions
of the same day: the base control follows the Tikhonov pattern, TLARS is refused, and on the IEN track
the solver has to be named, with no change in C++.

- C++, unchanged. The GVS control nests the base control, whose solver is TENET. On the EN track the
  constructor derives the solver from `en_solver`: the nested value has to be TENET or that solver, a
  conflicting elastic-net solver and every solver outside the family (TLARS, TOMP) throw. On the IEN
  track the nested solver has to be TIENET, TIENET_AUG or TCDIENET, so `gvs_type = IEN` with an
  untouched control throws.
- Before, in R and Python. The base control came as a second argument with the solver TLARS. The
  bindings set the solver themselves: on EN from `en_solver`, on IEN an IEN solver was kept and
  everything else became TIENET. TLARS passed without a word, another solver gave a warning. So the
  bindings changed the control they were given, and `gvs_type = "IEN"` alone ran TIENET.
- Now. R takes `control = NULL` and Python `trex_control = None` by default, and the base control
  nested in the C++ GVS control applies. A control that is passed replaces it as it is. The glue of
  both surfaces (`merge_gvs_control()`) no longer touches the solver, and the C++ constructor derives
  or refuses it. `TRexGVSSelector` and the GVS power rule follow this rule on both surfaces.
- R words the refusal itself, because the C++ messages name `solver_type` and `trex_ctrl`:
  `control$solver must be "TENET" for gvs_type = "EN"` with the solver it got and the way out, and
  `gvs_type = "IEN" needs a base control that names its solver`. Python raises the ValueError of C++.
- For code written for R 2.0.1 and Python 1.0.0: a base control without a solver is an error for the
  GVS selector, and the IEN track needs a base control with TIENET or TIENET_AUG. NEWS says so. The
  selections do not change, because every run that worked before ran the same solver.
- Tests. R: five solvers outside the track on EN and four on IEN are refused for the selector and the
  rule and leave the design untouched, what fits runs without a warning, `control = NULL` gives the
  run of `trex_control(solver = "TENET")`. Python: the same refusals on the two entry points, the
  nested control applies and is not changed, and IEN runs with the solver named on the nested control.
  R tests 2,199, Python 798.
- Vignette "T-Rex GVS" and guide page 05 of Python name the solver in their base controls and no longer
  call TIENET the default of the IEN track. The C++ page needed no change.

#### The Python record of the power rule flags the upper end of the grid, as C++ does

Found while the R help of the power rule was written from the C++ record. A text of the Python
binding, no behaviour.

- `Lambda2PowerRuleResult.at_lower_end` read "The pick is the first grid value (widen the grid before
  trusting it)" and `at_upper_end` "The pick is the last grid value". The hint stood at the wrong
  flag. C++ had one comment for both flags, and since 771a6a7 it has one per member: the pick on the
  last grid value is the boundary solution that asks for a wider grid, and the first grid value is
  usually 0, the answer "no penalty". The two Python texts are the C++ texts now. 6f9cdce had missed
  them.
- The record of the pilot rule (`Lambda2PilotResult`) had the two texts right.
- The stub is regenerated. Python tests 786, Sphinx 0 warnings.

#### The C++ guide page of the Tikhonov selector follows the class

Guide page 08 of C++ ("T-Rex Tikhonov: a general penalty matrix"), texts only. 771a6a7 had corrected the
documentation of the class and had left the page.

- The cross-validation rules no longer "return lambda_2 on the solver scale". The page gains the
  paragraph on the scale: a supplied `lambda_2` is used as it is, a grid is stated for columns of unit
  norm and runs at the grid times n - 1 under `ScalingMode::ZSCORE`, and every rule reports its pick on
  the scale of a supplied value.
- The page names what the class has: `runPilotOnly()`, `getDummyClusters()`,
  `buildGroupCenteringK()`, `gvs_lambda2_power_rule()` and `default_lambda2_grid()` as the default
  grid of `Lambda2PowerRuleConfig`. A selector runs once.
- The section "The solver" said "It is the default of the control". It says now that TIKNET is the
  solver of the nested base control and that the constructor refuses every other solver, so a base
  control that is assigned to `trex_ctrl` has to name it.
- The compiled example and its outputs are unchanged. Doxygen gives the one warning it gave before, a
  missing example output of page 11, which this change does not touch. The three guide pages 08 now
  agree.

#### The texts of the R Tikhonov class mirror the C++ class

Step 3 of the rework of the R class of the Tikhonov selector, the last one of the class. Texts only.
It is the R side of 6f9cdce.

- The class. The help opens with the sentence of C++, "FDR-controlled variable selection with the
  penalty (lambda_2 / 2) * beta^T K beta, whose positive semi-definite matrix K carries the structure
  among the variables", under the title with the short form T-Rex+Tikhonov. It gains the sections of
  the C++ class: the penalty and its special cases, the solver, the dummies, the L-loop strategies, the
  rules for lambda_2 with the scale, and that a selector runs once. Before, it had one paragraph.
- Wrong texts. The class "drove the Tikhonov-net solvers (TIKNET by default, or the deprecated
  TCDTIKNET)". `lambda_2` and `lambda2_used` were "solver scale". `lambda2_used` was "user-supplied or
  CV-resolved", the default is the pick of the pilot rule. `prior_groups` was "for the dummy
  clustering" and "ignored when cluster_dummies = FALSE", the groups also define the penalty under
  GROUP_CENTERING and the count GROUP_MAJORITY. `corr_max` was the "maximum cross-cluster correlation",
  which holds for single linkage only. `seed` was "Random seed (default: -1)".
- Gaps. `hc_linkage` names why Ward is rejected. `pilot_statistic` says what the three counts are. The
  record `lambda2_pilot` and the result of the power rule are lists of their fields with what each
  holds, among them `curve_soft`, `calibrated`, `group_majority`, `groups_qualifying` and
  `probe_seconds`, which the help had named without a word or not at all.
- The vignette "T-Rex Tikhonov" gains the paragraph on the scale of lambda_2 and of the grids and no
  longer says that the cross-validation rules return lambda_2 "on the solver scale". Its title and the
  titles of the other pages wait for the page review.

#### The R Tikhonov class has what the C++ class has

Step 2 of the rework of the R class of the Tikhonov selector (notes: TIKHONOV_findings.md, findings 3,
5, 6 and 7). It is the R side of 5d06c2c.

- `run_pilot_only()` runs the lambda_2 pilot without the selection and returns its record. It follows
  the rule of C++: it needs the pilot rule, and a selector runs once.
- The field `dummy_clusters` reports the clusters the dummies were drawn for, as a list with the names
  of the fields of the R GVS selector (`groups` numbered from 1, `max_clusters`, `hc_method_used`).
- The pilot record gains `dummy_tag`, which C++ and Python had. The record has 21 fields now, one more
  than `Rcpp::List::create()` takes, so the glue fills the list element by element.
- `trex_gvs_lambda2_power_rule()` is the power rule on the GVS selector. The R class of the GVS
  selector held its solver handling and its length check of `groups` inline. Both moved into internal
  functions that the class and the rule share (`.gvs_base_control()`, `.check_gvs_groups_length()`),
  and the join of the two controls in the glue moved into `merge_gvs_control()`. The class behaves as
  before.
- `trex_tikhonov_lambda2_power_rule()` takes a memory-mapped design, which it had refused. The probes
  work on the file through its Eigen::Map, as a selector does: `"readwrite"` mode, or `"readonly"`
  under `scaling_mode = "NONE"`. The GVS rule takes one as well.
- `trex_default_lambda2_grid()` returns the grid that C++ holds once. `pilot_grid` of
  `trex_tikhonov_control()` and `grid` of the two rules default to the call of this function. R had the
  nine numbers at two places.
- `trex_build_group_centering_k()` builds the centering matrix of a group assignment, which C++ and
  Python had.
- `prior_groups` is checked in the words of R, with the check of `groups` in `trex_gvs_control()`
  (`.check_group_numbers()`). Labels that start at 0 had given "prior_groups must be 0-based
  non-negative integers" and a gap "Cluster ID 5 is missing". A wrong length is reported with the name
  of the argument by the selector and by the power rule.
- No result changes. The vignettes "T-Rex Tikhonov" and "T-Rex GVS" and the README name the new
  functions.
- On the way: the R glue compiles as one unit (`rcpp_bindings_unit.cpp`), so an incremental install
  into a scratch library does not see a changed glue file. The test run of step 1 in the scratch
  library had used the old glue for that reason. The clean build of `R CMD check` had the new one and
  passed with the same 2,102 tests.

#### The R Tikhonov class takes TIKNET only, as C++ does

Step 1 of the rework of the R class of the Tikhonov selector (notes: TIKHONOV_findings.md, finding 1).
It is the R side of what e6705c3 did for Python.

- Before. `TRexTikhonovSelector$new()` and `trex_tikhonov_lambda2_power_rule()` took
  `control = trex_control()`, whose solver is `"TLARS"`. The R class let `"TLARS"` pass, warned for every
  other solver outside the family and set it to `"TLARS"`, and the glue (`merge_tikhonov_control()`)
  turned everything outside TIKNET and TCDTIKNET into TIKNET. So R changed the control it was given, and
  C++ refuses such a solver at construction.
- Now. `control` defaults to `NULL`. Without a base control the one nested in the C++ Tikhonov control
  applies, whose solver is TIKNET. A control that is passed replaces the nested one as it is, and a
  solver other than `"TIKNET"` (or the deprecated `"TCDTIKNET"`) is an error. `"TLARS"` is among them,
  as in C++ and Python. The glue no longer touches the solver.
- The error is raised in R, in the words of R: "control$solver must be "TIKNET" for the Tikhonov
  selector. Got: "TLARS". trex_control() names "TLARS" by default, so pass trex_control(solver =
  "TIKNET", ...), or leave control out to run the default control." The C++ message names `solver_type`,
  a field R does not have.
- A change of the published interface of 2.0.1: a call that passes `trex_control(K = 10)` is an error
  until the solver is named. NEWS says so under "Changed". The selections do not change, because every
  run that worked before ran TIKNET.
- Tests. Five solvers outside the family and the default of `trex_control()` are refused and leave the
  design untouched, `control = NULL` gives the run of `trex_control(solver = "TIKNET")` for the selector
  and for the power rule. The other tests of the selector name the solver. R tests 2,102.
- Vignette "T-Rex Tikhonov". Its calls name the solver, and the section "The solver" no longer says that
  `"TLARS"` maps to `"TIKNET"`.

#### The texts of the Python Tikhonov class mirror the C++ class

Step 5 of the rework of the Python class of the Tikhonov selector, the last one. Texts only.

- The class. The core class and the root class open with the sentence of C++, "T-Rex selector with a
  general Tikhonov penalty (T-Rex+Tikhonov): FDR-controlled variable selection with the penalty
  (lambda_2 / 2) * beta^T K beta, whose positive semi-definite matrix K carries the structure among the
  variables". The core class gains the notes of the C++ class (the penalty and its special cases, the
  solver, the dummies, the L-loop strategies, the rules for lambda_2, the scale, a selector runs once),
  and the root class shows them through the decorator. Before, the core class had a summary and the
  references only.
- Wrong texts. `PilotStatistic.CALIBRATED` was the "soft curve" and `curve_soft` a "calibrated (soft)
  count": the soft curve is the mean number of variables ahead of the t-th dummy, and the calibrated
  count is the T-Rex selection rule on the pilot data. `GROUP_MAJORITY` was a count of groups, it counts
  the members of the groups that reach the fraction. `corr_max` bounded the correlation between
  clusters, which holds for single linkage only. `lambda_2` and `lambda2_used` were "on the solver
  scale", they refer to the scale of the standardized columns. The root class named "the pilot power
  rules".
- Gaps. `hc_linkage` names its values and why Ward is refused. `prior_groups` names its three uses (the
  clusters of the dummies, the penalty under GROUP_CENTERING, the count GROUP_MAJORITY). The pilot
  fields say how they are capped. The fields of the pilot record say what they hold.
- Guide page 08 of Python. Its section "The solver" still said that TLARS "maps to" TIKNET, which
  e6705c3 had ended, an omission of that commit. It now says that the nested base control applies and
  that a passed control has to name TIKNET. The page gains the paragraph on the scale of lambda_2 and of
  the grids, and names `run_pilot_only()` and `dummy_clusters`. Its title and the titles of the other
  pages wait for the page review.
- The reference page shows the notes for the root and the core class. Python tests 786, Sphinx 0
  warnings.

#### The Python Tikhonov class has what the C++ class has

Step 4 of the rework of the Python class of the Tikhonov selector (notes: TIKHONOV_findings.md, findings
3 and 5).

- `run_pilot_only()` of the root class (`runPilotOnly()` of the core class) runs the lambda_2 pilot
  without the selection and returns its record. It follows the rule of C++: it needs the pilot rule, and
  a selector runs once.
- `dummy_clusters` of the root class (`getDummyClusters()` of the core class) reports the clusters the
  dummies were drawn for, as the record `DummyClusters` with the field names of the GVS result.
- `gvs_lambda2_power_rule()` is the power rule on the GVS selector, which C++ has beside the one for
  the Tikhonov selector. The join of the two controls of the Python GVS class moved into one function,
  `merge_gvs_control()`, which the class and the rule share. The class behaves as before.
- `default_lambda2_grid()` returns the grid that C++ holds once. The two root functions of the power
  rule take `grid = None` and read it from there, where the Tikhonov one had the numbers a second time.
- The three new names are exported at the package root and in `trex_selector_methods.ad`.
- Tests. Python pins that the pilot alone gives the pilot of a selection, that it needs the pilot rule
  and spends the selector, the record of the clusters before a run, for supplied groups, for found
  clusters and without cluster dummies, and the GVS rule (the grid, the pick, the same seed, a negative
  seed, the control of the caller unchanged). Python tests 786.

#### The Python Tikhonov class takes TIKNET only, as C++ does

Step 3 of the rework of the Python class of the Tikhonov selector. It corrects 74fef7c, which had kept
one mapping.

- Fabian on 74fef7c: "TLARS can only be a solver if the K matrix is zero. I would prefer for stability
  that we accept only Tiknet. How is it in Cpp?" In C++ the selector accepts TIKNET, the default of the
  base control nested in its control, and the deprecated TCDTIKNET, and refuses every other solver,
  TLARS included.
- 74fef7c had let TLARS stand for "no solver chosen" and give TIKNET, because Python takes the base
  control as a second argument and a fresh `TRexControlParameter()` names TLARS. That mapping is gone:
  the binding changes nothing in a control, and the C++ constructor decides. TLARS raises `ValueError`
  as every solver outside the family does.
- The base control of a run. Without `trex_control` the base control nested in the Tikhonov control
  applies (`tik_control.trex_ctrl`), whose solver is TIKNET, as in C++. Up to now a fresh default
  control replaced it, and settings on the nested control had no effect. A `trex_control` that is passed
  replaces the nested one as it is, and so has to name the solver TIKNET. The root class, the core
  class (`trex_control = None` by default, where it was a default control) and
  `tikhonov_lambda2_power_rule()` follow this rule.
- What changes for code written for 1.0.0. A call that passes a base control built from
  `TRexControlParameter()` without a solver raises `ValueError` and needs
  `solver_type = SolverTypeForTRex.TIKNET`. Guide page 08 did so and sets the solver now.
- Tests. Python pins that TLARS and four other solvers are refused on the three entry points, that the
  nested control applies without `trex_control` and is not changed, and that a passed control replaces
  it. Python tests 782.
- The R class follows with its rework.

#### The penalty matrix of the Python Tikhonov class is sparse

Step 2 of the rework of the Python class of the Tikhonov selector (notes: TIKHONOV_findings.md, finding
4, TIKHONOV_python_rework.md).

- The difference. C++ holds the penalty matrix K sparse. R takes a base matrix or a sparse matrix of the
  Matrix package and returns a sparse one from `trex_gamma_to_k()`. Python took and returned dense
  arrays only: `tikhonov_K`, `gamma_to_k()` and `build_group_centering_k()` converted on the way in and
  on the way out, a scipy sparse matrix raised TypeError, and a read of `tikhonov_K` built a dense copy.
  A dense K for p = 20,000 has 3.2 GB.
- The decision (Fabian: "From an efficiency perspective the scipy inclusion would make sense ... Since
  we use in R also Matrix, that should be fair."). scipy becomes a dependency of the package
  (`scipy>=1.11`), and the matrix is sparse on the Python surface. `tikhonov_K` takes a scipy.sparse
  matrix of any format or a dense array, which is converted, and is read back as a
  `scipy.sparse.csc_matrix`. `gamma_to_k()` takes a sparse or a dense operator and returns a
  `csc_matrix`, and `build_group_centering_k()` returns one.
- What changes for code written for 1.0.0. An assignment of a dense array works as before. A read of
  `tikhonov_K` and the results of the two builders are sparse matrices now, where they were arrays:
  `.toarray()` gives the array.
- The wheels. scipy has binary wheels for every target the package is built for: Python 3.10 to 3.15 on
  Linux x86_64, macOS arm64 and Windows x86_64 (checked with pip download, scipy 1.15.3 for 3.10 and
  1.18.1 for 3.12 to 3.15). The test environments of the wheel build install it with the package.
- Texts. The README names SciPy beside NumPy, guide page 08 says that `gamma_to_k()` returns a sparse
  matrix and prints its type, and the docstrings state the types.
- Tests. Python pins the four input formats, the type that is read back and returned, that a sparse
  and a dense matrix give the same run, and that the centering matrix of 20,000 variables stays sparse
  (a million entries). Python tests 780.

#### The Python Tikhonov class refuses a solver outside the family

Step 1 of the rework of the Python class of the Tikhonov selector (Fabian: "next on Python. Afterwards
R.", notes: TIKHONOV_findings.md, finding 1).

- The difference. C++ refuses a solver other than TIKNET and TCDTIKNET at construction. The Python root
  class warned and ran TIKNET, and the Python core class ran TIKNET without a word:
  `merge_tikhonov_control()` in the binding replaced every solver outside the family. A binding does
  not remap a control (Fabian's rule of 2026-11-14, and on the SPCA selector: "we refuse non-fitting
  solvers").
- Why one value still maps. C++ has one control with the base control nested in it, whose solver
  defaults to TIKNET. Python takes the base control as a second argument, and its solver defaults to
  TLARS. A user who builds a base control to set K therefore passes TLARS without having chosen it
  (guide page 08 does so). TLARS stands for "no solver chosen" and gives TIKNET, without a warning.
- The change. Every other solver is passed on as it is, and the C++ constructor refuses it
  ("solver_type must be TCDTIKNET or TIKNET"): `ValueError` from the root class, from the core class
  and from `tikhonov_lambda2_power_rule()`. The root class and the root function no longer carry their
  own warning. X is left alone by a refused control.
- Tests. Python pins the refusal for four solvers on the three entry points, and that TLARS gives the
  run of TIKNET without a warning. Python tests 777.
- The R class has the same pattern and follows with its rework. So has the GVS selector in R and
  Python (a non-matching solver is replaced with a warning), which is not part of this step.

#### The documentation of the Tikhonov selector sits at the class and says what the code does

Step 6 of the C++ class of the Tikhonov selector (notes: TIKHONOV_cpp_findings.md, findings 9 to 20, 22
and 23). Texts and tests only, no change of behaviour.

- The structure. The method was described in the file header, and the class said "see the file
  header", so the generated class page showed a summary and the references. The description moved to
  the class: the penalty and its special cases, the solver, the dummies, the L-loop strategies, the
  rules for lambda_2 and its scale, and the architecture. The file header keeps two lines.
- The name. The class opens with "T-Rex selector with a general Tikhonov penalty (T-Rex+Tikhonov):
  FDR-controlled variable selection with the penalty (lambda_2 / 2) * beta^T K beta, whose positive
  semi-definite matrix K carries the structure among the variables" (Fabian: yes).
- Wrong texts. The class summary named the "CCD Tikhonov-Net solver", where the default is TIKNET, the
  homotopy solver. `lambda_2 == 0` was the "pure TCDLASSO lasso path", it is the lasso path of the
  solver in use. The constructor gave `tFDR` "in (0, 1]" (it is [0, 1]), asked for a non-empty K (not
  under GROUP_CENTERING) and said that X is "restored on destruction" (it is restored when `select()`
  returns). `prior_groups` was "ignored when cluster_dummies == false", while the groups also define
  the penalty under GROUP_CENTERING and the count GROUP_MAJORITY. `corr_max` bounded the correlation
  between clusters, which holds for single linkage only (the sentence of the GVS selector). The scale
  of `lambda_2` had three names ("solver scale", "working column scale", "unit-L2 solver scale"), it is
  the scale of the standardized columns. The cross-validation rules were "(recommended)", where the
  default is the pilot rule. `counts` left out GROUP_MAJORITY, and `getLambda2Used()` the pilot rule.
- References to a workspace that is not public ("in the Tikhonov T-Rex workspace", "demo_14 in the
  Tikhonov T-Rex workspace", "the rule the Tikhonov study adopted") read "in simulations" (Fabian: yes).
- One comment per member. In `Lambda2PilotResult` and `Lambda2PowerRuleResult` several members shared
  one comment, so the generated documentation described the first of them only. Every member has its
  own text, and the two values of `TikPenaltyStructure` as well.
- Tests that were missing for the C++ class: the count CALIBRATED, the four strategies with cluster
  dummies including SKIPL and the permutations with i.i.d. dummies, and the conversion of a
  cross-validation pick under ZSCORE (n - 1 times the pick under L2).
- Doxygen over the folder gives no warning for these files, and the class page shows the notes.
- The R and the Python class follow with their rework, where these texts are mirrored.

#### The Tikhonov selector reports the clusters of its dummies

Step 5 of the C++ class of the Tikhonov selector (notes: TIKHONOV_cpp_findings.md, finding 21).

- The gap. The selector draws its dummies per cluster of correlated variables. The clusters were kept
  in a private member "for diagnostics" and could not be read. Their number stood in the progress
  lines only. The GVS result reports its groups, their number and their origin.
- `getDummyClusters()` returns a `DummyClusters` record with the field names of the GVS result:
  `groups_vec` (the cluster of each variable, 0-based), `max_clusters` and `hc_method_used` ("prior"
  for supplied groups, else the linkage of the clustering). The record is empty before a run and with
  `cluster_dummies = false`.
- `linkageName()` in trex_cluster_hac.hpp holds the names of the linkages once. The GVS selector takes
  them from there, its results do not change.
- R and Python get the record with the rework of their two classes.
- Tests. C++ pins the record for supplied groups, for found clusters (a partition into non-empty
  clusters, and with single linkage no two variables of different clusters correlate above `corr_max`),
  before a run and without cluster dummies.

#### A lambda_2 grid means the same shrinkage under every scaling mode

Step 4 of the C++ class of the Tikhonov selector (notes: TIKHONOV_cpp_findings.md, finding 8).

- The fact. `scaling_mode` of the base control has L2 (default, columns of unit norm), ZSCORE (columns
  of unit variance, squared norm n - 1) and NONE. The fit term is n - 1 times larger under ZSCORE, so
  the same lambda_2 shrinks n - 1 times less there. The cross-validation rules multiply their pick by
  n - 1 for this reason. The grid of the pilot rule and the grid of the power rule were used as they
  were. Probe (n = 100): the pilot counts 13 13 11 10 at the grid values 0, 1, 3, 10 under L2 came two
  decades later under ZSCORE (13 up to 100, then 11 and 10 at 300 and 1000), and with the grid times
  n - 1 the two profiles were equal. Under ZSCORE the default grid therefore reached a shrinkage of
  3000 / (n - 1) only.
- The decision (Fabian asked for a proposal and agreed, also to the scope). A grid is stated for columns
  of unit norm. The pilot rule and the two power rules (`tikhonov_lambda2_power_rule()`,
  `gvs_lambda2_power_rule()`) run at the grid times `lambda2_scale_factor()`, which is n - 1 under
  ZSCORE and 1 otherwise. Both rules are converted, because the pilot rule is the cheap version of the
  power rule and the two would disagree under ZSCORE otherwise. The pick is reported on the working
  scale, as the cross-validation rules report theirs, so it can be supplied as `lambda_2` and reproduces
  the run. A single supplied `lambda_2` is used as it is, as before.
- The records. `Lambda2PilotResult::grid` and the probes of the power rule hold the values the runs
  were made at, and both results gain `grid_scale`, the factor. R and Python carry the field.
- What changes for a user. Nothing under the default L2 and under NONE. Under ZSCORE a selection that
  resolves lambda_2 by the pilot rule, and a power rule, now see the grid they would see under L2.
- Tests. C++ pins that the pilot counts, the pick and the selection under ZSCORE equal those under L2,
  that the pick supplied as `lambda_2` gives the run, the same for the power rule of the Tikhonov and
  of the GVS selector, and the factor. R and Python pin the same on their surface. C++ tests 747 of
  747, R tests 2,084, Python tests 773.

#### The power rule refuses a negative seed and has the default grid of the pilot rule

Step 3 of the C++ class of the Tikhonov selector (notes: TIKHONOV_cpp_findings.md, findings 6 and 7).

- The seed. `tikhonov_lambda2_power_rule()` and `gvs_lambda2_power_rule()` run one selection per grid
  value with the same seed, so that the probes share their dummies and differ by the penalty alone. A
  negative seed draws fresh dummies for every selector, and C++ accepted it: with seed 5 two calls gave
  the counts 10 12 11 11 twice, with seed -1 they gave 11 10 11 12 and 10 10 14 11. Both functions
  refuse a negative seed with std::invalid_argument (`require_shared_seed()`). R and the Python root
  function had refused it already, the Python core function now does through C++.
- The default grid. `Lambda2PowerRuleConfig::grid` was empty, so a default config failed with "the
  lambda_2 grid is empty", while the pilot rule had 0, 1, 3, 10, 30, 100, 300, 1000, 3000 and R and
  Python had written the same numbers into their bindings. `default_lambda2_grid()` in
  tik_lambda2_pick.hpp holds the grid once, and `pilot_grid`, the config of the power rule and the
  default of the Python core binding take it from there. The defaults in the signatures of the R
  function and of the Python root function hold the same numbers until the two classes are reworked,
  and a test on each surface pins that they agree.
- Tests. C++ pins the refusal for both rules, that the default config runs and that the three defaults
  are one grid. Python pins the refusal of the core function and its default grid, R and Python that
  the power rule and the pilot rule agree.

#### The Tikhonov selector checks its control at construction, and its penalty matrix once

Step 2 of the C++ class of the Tikhonov selector (notes: TIKHONOV_cpp_findings.md, findings 2 to 5).

- `lambda_2`. NaN ended in `select()` with std::logic_error "the pilot rule is resolved by
  runLambda2Pilot(), not here", an internal message, and +infinity was accepted and selected nothing.
  The constructor refuses a value that is not finite.
- Late checks. A K that is not finite, not symmetric or not positive semi-definite was refused in
  `select()` by the solver ("TIKNET_Solver: ..."), an unsupported linkage by the clustering helper
  ("cluster_dummies::runCorrelationHAC: ..."), and wrong sizes of the cross-validation by the tuners
  ("ienet_cv_ccd::fit: ..."). The constructor checks them under the name of the selector: the content
  of K, the linkage when the selector clusters the variables itself, and `cv_n_folds` in [2, n] and the
  grid sizes when a cross-validation rule will run.
- The check of K ran in every solver. Each TIKNET solver validated the matrix (finiteness, symmetry, a
  sparse LDLT factorization), and a default selection builds at least 110 solvers (9 grid values times
  10 pilot experiments, and 20 experiments per step of the L-loop). Measured per solver: 1.2 ms for a
  centering matrix at p = 1,000, 97 ms for a dense K at p = 1,000, 661 ms at p = 2,000, so about 73
  seconds per selection there. The copy of the matrix that each solver also makes costs 0.9 ms at
  p = 2,000 and stays. `SolverOptions` gains `tikhonov_validated` (default false): the solver skips its
  check when the caller has checked the matrix. The selector checks K once in its constructor and sets
  the option for its solvers through `ExperimentRunnerConfig` and `SolverConfig`. The centering matrix
  that the selector builds itself is valid by construction and is not checked. R (`tsolver_options()`)
  and Python (`SolverOptions`) carry the option as well, so the solver options stay the same on the
  three surfaces.
- A supplied K under GROUP_CENTERING. The header said that it "must equal" the centering matrix, and
  nothing compared it. With K = I supplied the solver ran on the groups while a cross-validation rule
  tuned on K = I (lambda_2 0.39 against 1.37 with the matrix left out). The constructor compares the
  supplied matrix with the centering matrix of the groups and refuses another one (Fabian asked for a
  proposal, this is it). The right matrix and no matrix give the same run.
- Texts. The C++ header states the checks at `tikhonov_K`, `lambda_2`, `cv_n_folds`, `hc_linkage` and in
  the list of exceptions of the constructor. The R help and the Python docstrings of the control follow
  for the sentences that changed. Their rework comes with the two classes.
- Tests. C++ pins every refusal at construction with the name of the selector, that unused settings are
  left alone (a linkage with supplied groups, the sizes with a fixed lambda_2), the comparison under
  GROUP_CENTERING and the solver option. R and Python pin the refusals and the option on their
  surface. C++ tests 742 of 742, R tests 2,069, Python tests 770. The pilot probe at lambda_2 = 0 with
  10 experiments and a dense K at p = 600 takes 32 ms where it took 265 ms (23 ms with the identity).

#### A selector runs once: a second select() is an error

- The defect. `select()` gives X back when it ends (`denormalizeAndReleaseX()`). The guard at the start of
  `select()` read a flag that only `restore()` and a failed `select()` set, so a second `select()` on the
  same object ran on the design at its original scale, against dummies of unit norm, and returned a wrong
  selection without an error. Probe: `TRexSelector` selects the 10 true variables of 60 in the first run
  and all 60 in the second, in C++, R and Python. The installed R 2.0.0 does the same, so the published
  R 2.0.1, Python 1.0.0 and C++ 1.0.0 have it. Found while reading the Tikhonov selector, whose
  `runPilotOnly()` has the same hole: `runPilotOnly()` followed by `select()` selected 16 variables at
  lambda_2 = 3000 where a fresh `select()` selects 12 at lambda_2 = 1.
- The fix. `beginRun()` replaces `ensureNotReleased()`. It refuses a selector that gave X back or that
  has run, and marks the selector as run. The three places where a run begins call it: `select()` of the
  base class, `select()` of the screening selector, and `runPilotOnly()` of the Tikhonov selector. A
  second call throws std::runtime_error ("this selector has run already"), under every scaling mode. The
  results of the run stay readable, X is left alone, and a new selector on the same matrix repeats the
  run. The error after `restore()` keeps its text.
- `runPilotOnly()` and `select()` exclude each other in both orders, as the header had said without
  enforcing it. A control without the pilot rule is refused before the run begins, so that selector can
  still select.
- A target FDR that is NaN was accepted by the base class (the check `tFDR < 0 || tFDR > 1` lets NaN
  pass) and selected nothing. The check has the negated form now, as in the SPCA selector.
- Texts. The header, the R help and the Python docstrings of `select()` state the rule, for the base
  class and with one sentence for the derived selectors. Guide page 12 says it on the three surfaces.
- Fabian asked for a proposal (2026-11-14, "What do you propose?"). The alternative, a second `select()`
  that standardizes again and reruns, was not taken: the class holds state of the first run (warm
  starts, the dummy store, memory-mapped files, the results), it was not built for reruns, and the error
  matches the rule that already holds after `restore()`.

#### The SPCA selector checks its bounds at construction, and its help agrees on the three surfaces

- The bounds in C++. The constructor of `TRexSPCA` checked `M > min(n, p)` only. `M = 0` failed in
  `select()` with the message of the SVD and `M = -1` with `std::bad_alloc`. The target FDR was checked by
  the inner selector at the first component, after the PCA. The constructor now refuses `M < 1`, a target
  outside [0, 1] (NaN included) and the four rules of the informed elastic net for `lambda2_method`,
  which the inner selector had refused late and under its own name.
- The range of `tFDR`. R and the Python root class took (0, 1), while C++ and every other selector take
  [0, 1]. They take [0, 1] now. The Python root class no longer checks `M` and `tFDR` itself, the core
  does. R checks the bounds of the core in `$new()`, because its C++ object is built in `select()`, so
  an `M` above `min(n, p)` is refused at construction as well.
- `verbose` of the Python root class. It had no such argument and always ran quiet. It gains
  `verbose = False`, the default of C++ and R. The default stays false on the three surfaces (Fabian).
- Wrong texts. `cumulative_ev` was a "percentage" in R and Python, and it is a fraction of the total
  variance of the centered X. Guide page 07 of R and Python called `adjusted_ev` a share, and it is a
  variance. C++ numbered the two modes "methods 5, 7" and "methods 6, 8". The paper has no numbers, it
  names the T-Rex PCA and the T-Rex Thresholded PCA, and 7 and 8 were variants with the informed
  elastic net, which the constructor refuses. C++ said that `gvs_type` is "forced to EN", where it is
  refused. A supplied `lambda_2` was "in LARS units" on the three surfaces, and it refers to the scale
  of the standardized columns, as corrected for the GVS selector. The Python root class said that X is
  "stored by reference", which holds for a Fortran-ordered float64 array only. The C++ class text
  computed the PCA per component, and it is computed once. The C++ guide page said that
  `lambda_2 = 0` gives a warning, which only the R class and the Python root class give.
- Gaps closed on the three surfaces. A component without a selected variable has a zero column in `V`
  and `Z` and the explained variance 0. In Thresholded mode the non-zero loadings can be other variables
  than `active_sets`, for which the FDR control holds (C++ said so, R and Python did not).
  `adjusted_ev` carries its definition, and `cumulative_ev` the note that it is not the PEV of the
  paper. The class documentation of C++ and Python names the L-loop strategies. Python says that the
  nested `gvs_ctrl.en_solver` and `gvs_ctrl.trex_ctrl.solver_type` are replaced by `en_solver` of the
  control. TENET_AUG is named as the form of the paper and TCDENET as deprecated.
- `cumulative_ev` against the PEV of the paper (Fabian's question). The numerator is the same, the
  adjusted explained variance. The paper divides by the signal EV plus the mixed EV, which needs the
  true support and exceeds 100 % when a method puts variance on null loadings. The library divides by
  the total variance of the centered X, which exists for any data and keeps the value between 0 and 1.
- The name. The class opens with "T-Rex sparse PCA selector (T-Rex+SPCA): sparse principal components
  whose non-zero loadings are selected with FDR control. Each ordinary principal component is the
  response of a T-Rex+GVS run with the elastic net." The short form is Fabian's. The titles of the guide
  pages keep "T-Rex SPCA" until the page review.
- The control of R. `trex_spca_control()` reaches nine parameters, while C++ and Python reach the whole
  GVS control and the base control. Fabian: the missing reach must be repaired, and for 2.0.2 the help
  says that every other parameter of the inner runs stays at its default. The repair belongs to the
  naming pass.
- Tests. C++ pins the refusals at construction (`M`, `tFDR`, the rules, the permutation strategies),
  that the four strategies run, that the nested solver fields have no effect, that `cumulative_ev` is
  the running sum of `adjusted_ev` over the total variance, that Thresholded mode keeps as many
  loadings as variables were selected, and the rule for a component without a selection. R and Python
  pin the same statements on their surface, Python also `verbose` and the copy of an array that is not
  Fortran-ordered. C++ tests 733 of 733, R tests 2,041, Python tests 760.

#### The biobank screening has one parametrization on the three surfaces, and its help is corrected

- The default of `verbose`. R printed by default (`verbose = TRUE`), C++ and Python do not. R takes the
  default of C++, FALSE.
- The target FDR. C++ and Python hold it in the control as `target_FDR_trex`. R took it only as `tFDR`
  in the constructor, and `trex_biobank_control()` had the two bounds. The control of R gains
  `target_FDR_trex` (default 0.1), placed after the bounds so that calls by position keep their
  meaning. `tFDR` of the R constructor now defaults to NULL and, when it is supplied, replaces the
  target of the control, so code written for 2.0.1 keeps running. Whether `tFDR` leaves is a matter of
  the naming pass.
- The screening runs once per phenotype. The C++ class note said that it runs twice, once per variant.
  Both FDR estimates come from one set of K experiments, and the bootstrap variant is derived from the
  coefficients of that run.
- The decision rule is written down on the three surfaces. A variant is accepted when its estimate lies
  in [lower_bound_FDR, upper_bound_FDR]. Of two accepted variants the one with the larger estimate is
  taken, and the bootstrap variant on a tie. With no accepted variant the T-Rex selector runs at
  `target_FDR_trex`. C++ had one line on it, R and Python none.
- `use_bootstrap_CI` of the nested screening control has no effect in the biobank screening, because
  the selector computes both variants for every phenotype. The three surfaces say so.
- Texts. Python called the two bounds the bounds "on the FDR search range", they bound the accepted
  range of the estimate. The three values of `method_used` are named in C++ and R as well. The class
  opens with "Biobank screening with the T-Rex selector: per phenotype the fast screening
  (T-Rex+Screening), and the T-Rex selector as fallback when no FDR estimate of the screening lies in
  the accepted range". The R vignette on the screening sets the target through the control.
- The R help example of `TRexBiobankScreeningSelector` printed `NULL`. `Gauss_data$y` is a matrix with
  one column, which the selector takes as a list of phenotypes, so `res$selected_indices` did not
  exist. The example passes `drop(y)` and prints the selection, and it sets the target through the
  control.
- Tests. C++, R and Python pin the decision rule over six acceptance windows, with the expected method
  computed from the two reported estimates, and that `use_bootstrap_CI` changes nothing. R pins the
  defaults, the target from the control, the override by `tFDR` and a control list of 2.0.1 without
  the target. C++ tests 725 of 725, R tests 2,007, Python tests 738.

#### The screening takes the same strategies on the three surfaces, and its help is corrected

- Rule of Fabian, 2026-11-14: "we aim for standards, so parametrizations between Cpp, Python, and R are
  not allowed to vary, except it is not possible in the respective language. Cpp serves as the reference
  for the texts." A binding passes the control on and lets the core decide.
- The strategies of the screening. The core takes STANDARD (default), SEEDED, PERMUTATION and
  PERMUTATION_SEEDED and refuses HCONCAT and SKIPL, because the screening is one pass at L = p and has
  no L-loop to grow (confirmed by Fabian the same day: "HCONCAT and SKIPL make no sense there.
  PERMUTATION for Screening is valid. default is Standard"). R overwrote the strategy of the control
  with STANDARD in `TRexScreeningSelector` and in `TRexBiobankScreeningSelector`, so SEEDED and the two
  permutations could not be chosen in R, and a chosen one was replaced without a word. The Python root
  class ran HCONCAT as STANDARD without a word and SKIPL with a warning, and wrote STANDARD into the
  control object of the caller. Both now pass the control on. R runs the four strategies, and R and
  Python refuse HCONCAT and SKIPL with the message of the core.
- The variants of the screening are filters. The C++ texts of `ScreenTRexMethod` called them
  "Dependency-Aware T-Rex (...)". Fabian: "Screen TRex does not call Dependency-Aware T-Rex it uses
  dependency aware politics or filters." The texts now say "Screening with the dependency-aware filter
  for ...", and R and Python carry the C++ texts.
- The fields of the result have one text. In R `estimated_correlation` was the "Covariance max value",
  `beta_mat` the "Complete variables parameter space", `dummy_betas` the "Dummy variables parameter
  space", `confidence_level` "Bounds the bootstrap estimates" and `used_bootstrap` "Employs
  bootstrapping". Python gave `beta_mat` the shape p x T_stop, it has one value per variable. Python
  said that the bootstrap serves the FDR estimation. It makes the selection, and the estimate stays one
  over the number of selected variables.
- The values of the base class after a screening run are documented: T_stop 1, L 1, p dummies, the
  voting threshold 0.5, no target FDR (0), a 1 x 1 matrix with the number of selected variables, and a
  1 x 1 matrix with 0 for the FDP estimates. The screening estimates no FDP per voting level, and
  `screen_trex()` of the 1.x versions of the R package returns none either, so the 0 stays.
- The AR(1) window carries the sentence that was corrected for the dependency-aware selector. The class
  opens with "T-Rex screening selector (T-Rex+Screening): fast FDR-controlled variable screening in one
  pass of the random experiments, until one dummy is included (T = 1), with as many dummies as
  variables (L = p)". The class documentation of R and Python names the strategies, as the C++ one did.
- Tests. R and Python pin that the strategy of the control reaches the selector (the permutation runs
  differ from the default run, each strategy equals its seeded twin), that HCONCAT and SKIPL are
  refused, and that Python leaves the control of the caller as it is. R pins the same for the biobank
  screening. C++, R and Python pin the fixed values of the base class and the fields of the result.
  C++ tests 724 of 724, R tests 1,986, Python tests 731.

#### The help of the GVS selector agrees on the three surfaces and with the code

- The help texts of the selector, of its control and of its result were read side by side in C++, R
  and Python and checked against the code, as for the dependency-aware selector before.
- R: the error texts for `groups` spoke the language of the core. Labels that start at 0 gave
  "prior_groups must be 0-based non-negative integers", a gap gave "Cluster ID 1 is missing" for the
  group number 2 of R, and a wrong length named `prior_groups`. `trex_gvs_control()` now checks the
  numbering itself ("groups must number the groups 1 to M without gaps"), and the selector checks the
  length with the name of the R argument.
- `corr_max` was called the largest correlation between variables of different clusters. That holds
  for Single linkage only. On an autoregressive design with `corr_max = 0.5`, Complete, Average and
  WPGMA left correlations up to 0.82 between clusters. The texts now say what the cut at
  1 - corr_max means for Single and for Complete linkage.
- A supplied `lambda_2` was described as "in LARS units" in R and Python. It is used as it is, on the
  scale of the standardized columns, so the same shrinkage needs the value times n - 1 under ZSCORE.
  The three surfaces say so. The C++ test `ScalingModeParity_IEN_FixedLambda2` has pinned this fact
  since it was written.
- `gvs_type` was an "augmentation policy" in R, a "selection policy" in C++ and a "method variant" in
  Python, while all augmentation lives in the solvers. Fabian, 2026-11-14: it is the "penalty of the
  grouped selection: EN (elastic net) or IEN (informed elastic net)".
- The result fields. `lambda2_used` named a "GCV" that the selector does not have, the rules are k-fold
  cross-validations. `max_clusters` counts supplied groups as well. `hc_method_used` is "prior" for
  supplied groups and otherwise the linkage in lower case, which the texts now state. Python called
  the group names "unique group label integers".
- R: `hc_linkage` takes the linkage in lower case, "single", "complete", "average" or "wpgma", in
  `trex_da_control()`, `trex_gvs_control()` and `trex_tikhonov_control()`, as `hc_method_used` returns
  it (Fabian, 2026-11-14: "make them also lower case. For ver 2.0.2"). The controls store the lower-case
  name, and the capitalized names of 2.0.1 are still accepted, so code written for 2.0.1 keeps running.
  One function of the R bindings reads the name for the three selectors. Python and C++ take the
  enumerators of `LinkageMethod` and do not change.
- The control. `tenet_aug_use_lars` also acts on the IEN track with TIENET_AUG, which R and Python did
  not say. `cv_n_lambda` serves the rules CV_*_SVD, CV_*_CCD and CV_*_TIK_SVD, and Python had limited
  it to the "EN-shaped rules". The numbering of the groups without gaps, the users of `hc_linkage`
  and the meaning of a negative `seed` are stated on every surface. Python's `GVSType.EN` no longer
  says that it "uses the TENET solver", because `en_solver` chooses it.
- The class documentation of the three surfaces says which L-loop strategies the selector takes:
  STANDARD, HCONCAT, SKIPL and SEEDED, with SEEDED equal to STANDARD, while PERMUTATION and
  PERMUTATION_SEEDED are refused. Only the C++ file header had said so.
- Names and repairs. The short form is T-Rex+GVS, and the class opens with "T-Rex selector for grouped
  variable selection (T-Rex+GVS): FDR-controlled variable selection for groups of highly correlated
  variables". "The R reference" and its relatives are "the 1.x versions of the R package". The C++
  header lost two sentences on rules that no longer exist, a "Both" after three solver variants and
  three typing errors. Guide page 05 states the numbering of the groups.
- Tests. C++, R and Python pin the values of `hc_method_used`, the number and the names of supplied
  groups and the supplied `lambda_2`. R and Python pin the refusal of the permutation strategies. R
  pins the new error texts and that both spellings of a linkage give the same run for the three
  selectors, also for a control list built by hand. C++ tests 723 of 723, R tests 1,956, Python tests
  727.

#### The Python reference builds without the warning on the penalty formula

- The Sphinx build reported "Undefined substitution referenced" for the penalty formula of the
  dependency-aware selector, `|Phi_T(j) - Phi_T(j')|`, once for the core class and once for the
  selector of the package root. reStructuredText reads a text between two bars as a substitution. The
  hook of `docs/conf.py` protected a single name between bars (`|cor|`, `|A|`) and no expression.
- The hook now protects any text between two bars that has no blank right inside them. The bars of a
  type union such as `A | None` have blanks and stay as they are. The build ends with 0 warnings, and
  the formula shows its bars on both classes.

#### The disk-space tests no longer depend on other processes in the temp folder

- `DiskSpace.TempDirManagerChecksBeforeCreating` failed once in a parallel run of the C++ tests. It
  counted the entries of the temp folder that start with `trex_disk_space_test_` before and after a
  refused create, and two other cases of the file wrote files with that prefix into the same folder.
  ctest runs every case as its own process, so the count could change in between.
  `DiskSpace.MemmapManagerChecksWorstCaseBeforeCreating` counted the `trex_memmap_` folders the same
  way, which every test with a memory-mapped dummy store creates.
- Fabian, 2026-11-14: "I don't accept failing tests, either we can fix it, or we rethink the test."
- Every test of the file that writes now works in a folder of its own with a random name, created and
  removed by a small guard class. For the two manager tests the folder is the base directory of
  `TempDirManager` for the time of the test. The checks are stricter than before: the folder must be
  empty after a refused create. One new test pins that the guard hands the base directory back.
- Evidence. With the old executable the first test failed 5 times in 300 raced runs and the second 137
  times in 300. With the new one both fail 0 times in 300, four executables at once fail 0 times in 600,
  and nothing is left in the temp folder. The full suite passes five times in a row, C++ tests 722 of
  722. No other test of the C++, R or Python trees lists the shared temp folder. No library code
  changes.

#### The reference element of the grid rounds a half up, and the documentation says so

- The reference threshold of BT, NN and the prior groups is element round(0.75 * L) of a grid of length
  L. The library rounds a half up (`std::round`). The 1.x versions of the R package compute
  `round(0.75 * rho_grid_len)` in R, which rounds a half to the even number. The two differ for
  L = 6, 14, 22, 30 and so on, where the 1.x versions take one element lower. The default length 20 is
  not affected.
- Decision of Fabian, 2026-11-14: the library keeps its rule, because the differences are minor, and
  states it. The class documentation of the three surfaces carries one sentence, and a comment stands at
  the three places in the code. No code changes.

#### The selectors of the Python package root carry their documentation

- `trexselector.TRexDASelector`, the class of the guides, showed one line under `help()`. The notes on
  the penalty and the reference list sat on the core class in `trexselector.trex_selector_methods.ad`,
  the binding of the C++ class with its getter methods. All seven selectors were built this way, and
  most of their texts opened with "Python wrapper for the C++ ...".
- Each selector of the package root now opens with what it is, lists the parameters of its constructor
  and ends with the notes and the reference list of its core class. A decorator takes these sections
  from the binding docstring at import, so the rendered reference lists keep one source. `select()` of
  the dependency-aware, the grouped and the screening selector names the result class it returns. The
  parameters of the SPCA selector moved from its constructor to the class text.
- The reference page of the selectors documents the seven classes of the package root first, then the
  controls, results and enums with the core classes. It had said that the classes of the core module
  are "re-exported at the package root", which does not hold for the selectors.
- Left for the comparison of each method: the attributes of the selectors (`T_stop`, `L`, `v_thresh`
  and the others) have no texts yet, and the opening lines are those of the core classes.
- Tests. A new Python test file pins for the seven selectors that the text lists every constructor
  parameter and ends with the sections of the core class. Python tests 720.

#### The FDR limitation of BT, NN and the prior groups stands in the help of the three surfaces

- The file header of the dependency-aware selector in C++ carried a paragraph that R and Python lacked.
  At a very high correlation within the groups (about 0.9 and above) and with no independent predictors,
  the equiangular solver TLARS can exceed the target FDR with BT, NN and the prior groups, because the
  true signal and its collinear shadows become statistically exchangeable. The default rule
  FeasibleOnly and a greedy solver mitigate it.
- The paragraph is now part of the class documentation in C++, a section of the R help of
  `TRexDASelector` and a note of the Python class, and the C++ file header points to the class. It names
  the 1.x versions of the R package where it said "the R reference", so the files of the
  dependency-aware selector no longer use that name. No code changes.

#### The help of the dependency-aware selector agrees on the three surfaces and with the code

- The help texts of the selector, of its control and of its result were read side by side in C++, R and
  Python and checked against the code. One defect in the R binding, one late error and the texts below
  came out of it.
- R: the field `da_method_used` returned "UNKNOWN" for a run with prior groups, because the getter had
  no case for the method. It returns "PRIOR_GROUPS", as the result of C++ and Python does.
- C++ and Python: the method PRIOR_GROUPS without `prior_groups` passed the constructor and failed in
  `select()`. The constructor rejects it. The selector sets the method itself when groups are supplied,
  and the texts of the method say so.
- The reference threshold. BT, NN and the prior groups evaluate every step on the whole grid of
  correlation thresholds. The L-loop and the T-loop read the FDP estimate at one of them, the element at
  three quarters of the grid (element 15 of the default 20), and the selection searches all thresholds.
  The matrix of FDP estimates, the matrix of relative occurrences and Phi' of the selector therefore
  belong to the reference threshold, while the selection counts, the voting threshold and the selection
  belong to `rho_thresh`. No surface said so. The class documentation of the three surfaces and guide
  page 04 state it.
- The result fields have one text on the three surfaces. `rho_thresh` is -2 for AR1 and EQUI and when no
  cell meets the target. `rho_grid` says where its values come from. `cor_coef` says that the methods
  without a coefficient return the value of the control. The R text of `cor_coef` still spoke of a
  "dependency-aware dummy generation" and the R text of `da_method_used` of an "integer code". The
  Python texts called the three arrays "BT method only", and they are filled for BT, NN and the prior
  groups. The C++ header gave `R_array_BT` one row more than it has.
- The control. `hc_grid_length` is the number of thresholds on the grid of BT, NN and the prior groups
  (Python had called it the grid of the hierarchical clustering). `hc_linkage` names its users, BT and
  the prior groups. `bt_selection_mode` acts for BT, NN and the prior groups (Python had named BT).
  `cor_coef` says in R and Python how the coefficient is estimated, and `seed` what a negative value
  does.
- The AR1 window. The texts said that the window holds the lags whose correlation reaches
  `rho_thr_DA`. The half-width is ceil(log(rho_thr_DA) / log(|cor_coef|)), so the last lag of the
  window lies at or below the threshold (0.7 and 0.02 give 11 lags, and 0.7^11 = 0.0198). The help
  texts and guide page 04 give the formula.
- Names. The short form is T-Rex+DA in the help of the three surfaces, where "TRexDA", "DA-TRex" and
  "Dependency Awareness" stood. "The R reference" is now "the 1.x versions of the R package". The C++
  header no longer points to a note outside the repository, and its class details no longer say that
  `select()` is overridden. It is inherited, and the selector acts through the hooks of the base class.
- Tests. C++, R and Python each pin the reference threshold (the matrices of the selector against the
  arrays of the result), the method name of a run with prior groups, and -2 with an empty grid for AR1
  and EQUI. C++ and Python pin the rejection of PRIOR_GROUPS without groups. C++ tests 721 of 721, R
  tests 1,916, Python tests 705.

### 2026-11-13

#### Guide page 05 describes the informed elastic net as its paper does

- The page said that the informed elastic net encodes the groups in the penalty "so that the members of
  a group share a coefficient". That describes a centering penalty. The informed elastic net penalizes
  the squared sum of the coefficients of a group, divided by the group size. The page now says what the
  paper shows: it keeps the grouping effect of the elastic net at a lower computation time, and it is
  the elastic net when every variable is its own group.

#### The guides no longer show the coordinate-descent family

- The coordinate-descent solver family is deprecated and leaves with the next minor releases. The guide
  pages of the three surfaces no longer present it. Pages 05, 08 and 09 lose the examples that ran its
  solvers and the passages that described them: the coordinate-descent choices of the grouped selector,
  the second solver of the Tikhonov selector with its sweep budget, the decoupled dummy block, and the
  row and the options of the family on the T-solver page. Pages 01 and 03 lose the mention of the family,
  and page 01 no longer counts the solvers.
- Page 08 runs the default solver TIKNET throughout, and the T-solver page shows the Tikhonov net with
  TIKNET_Solver.
- The help of the classes, of the solver names and of the options keeps the deprecation notice, and so
  do the READMEs. No code changes.

#### The stand-alone solvers take `lambda2 = 0.1` and `rho_afs = 0.3` by default

- The solver options had `lambda2 = 0` and `rho_afs = 1` as defaults, while a selector hands 0.1 and 0.3
  to the solvers of its random experiments. The two parameters now have one default, 0.1 and 0.3, in
  `SolverOptions` of C++ and Python and in `tsolver_options()` of R.
- What changes for a stand-alone solver that is built without these options. An elastic-net solver
  (TENET, TENETAug, TIENET, TIENETAug, TIKNET and the deprecated coordinate-descent ones) runs with a
  penalty of 0.1 and no longer equals its lasso, and TAFS runs with a shrinkage step of 0.3 and no
  longer as forward stepwise. `lambda2 = 0` and `rho_afs = 1` give the earlier behaviour. The selectors
  set both values themselves and do not change.
- The help texts of the two options on the three surfaces state the default, and the table of guide
  page 09 does.
- Tests. Four C++ tests of "lambda2 = 0 reduces to the lasso" relied on the old default and now set it.
  One Python test pinned the old default. A new test on each surface pins the shared defaults of the two
  parameters and the two tolerances. C++ tests 720 of 720, R tests 1,895, Python tests 699.

#### The two tolerances of the solvers differ on purpose

- A solver has the tolerance `tol` of its internal comparisons, machine epsilon by default. A selector has
  its own `tol`, 1e-6 by default. It is the threshold of the selector's own comparisons, and the selector
  sets it on the solvers of its random experiments. The two serve different purposes, were looked at
  before and stay as they are.
- The documentation of both fields in C++, the help of `trex_control()` and `tsolver_options()` in R and
  the Python texts say which default applies where. No code changes.

#### The R vignettes say why they copy the design with `X + 0`

- The vignettes 03, 09 and 12 keep the design of a run in `X_before <- X + 0`. A plain assignment
  shares the buffer with `X` and would show the working design. A comment beside each of the three
  lines says so.

#### The documentation of the Tikhonov selector says which penalty is which

- The penalty of the informed elastic net is the group-mean matrix, K = sum_m 1_m 1_m^T / p_m. The header
  and the R help of the control said so. Guide page 08 on the three surfaces called the block-diagonal
  centering matrix I - J / p_m "the penalty of the informed elastic net". The page now says that a
  group-mean matrix reproduces that penalty and that a centering matrix asks the members of a group to
  share a coefficient.
- `GROUP_CENTERING` needs `prior_groups`, and the constructor refuses it without them. Page 08, the R
  help and the Python text of the structure said that the groups come "from `prior_groups` or from the
  clustering".
- Page 08 wrote the penalty as lambda_2 ||Gamma beta||^2. The solvers use (lambda_2 / 2) beta^T K beta,
  and the elastic net (lambda_2 / 2) ||beta||^2. Both formulas carry the factor now, so a `lambda_2` of
  the page means what the code does.
- "K = I is the elastic net" and "K = I collapses to the plain elastic net" stood on page 08, in the R
  help and in the header. K = I gives the ridge penalty of the elastic net. The run of the selector
  equals the elastic-net selector only with the decoupled dummy block, which the deprecated TCDTIKNET
  alone has. The three texts name the penalty, and the example of page 08 that ran TCDTIKNET with the
  decoupled dummy block leaves the page on the three surfaces. The page shows the default solver TIKNET.
- The R help called `tikhonov_K` "ignored under GROUP_CENTERING". It is optional there. Left out, the
  selector builds the centering matrix from `prior_groups`, and a supplied matrix is used as it is by
  TIKNET and by the cross-validation tuners.
- Two Python texts of the control and of the pilot result. `L_0` is the number of dummies of the pilot,
  `pilot_L_multiplier` times p, and was called a multiplier. `corr_max` is the maximum correlation
  between variables of different clusters and was called a within-cluster correlation.
- No code changes.

#### The documentation says what each dependency-aware method is made for

- Each method of the dependency-aware selector stands for the dependency model of its paper. The binary
  tree follows the hierarchical graphical model of the T-Rex+DA paper. It is made for disjoint groups of
  highly correlated variables and was studied with one active variable per group. The autoregressive
  method is made for variables whose correlation decays with their distance in the column order, as in a
  first-order autoregressive process, and does not assume one active variable per group. The
  nearest-neighbour method is made for overlapping groups of highly correlated variables, as they are
  characteristic for stock returns. The equi-correlated method is made for variables that all share one
  correlation.
- Guide page 04 says so in a paragraph of "The dependency methods" on the three surfaces, and so do the
  help of `da_method` in R and the texts of `DAMethod` in C++ and Python.

#### The texts of the dummy-multiplier cap and of the stopping-time bound say what they hold

- The Python text of `use_max_T_stop` said "always run solvers to T_stop regardless of early stopping",
  which is not what the option does. With the option on, the default, the T-loop ends at ceiling(n / 2)
  at the latest, and without it the loop can run up to the number of dummies. The Python text of
  `getMaxNumDummies` promised "the maximum number of dummy variables per L level", and the method
  returns the cap of the dummy multiplier.
- The R fields `max_num_dummies` and `max_T_stop` carry names that mislead. The first holds that cap, a
  multiplier, and the second holds whether the bound is on, a logical. Their help says so now, and so
  does the help of `stagnation_check`. The names change with the naming pass of the next minor releases,
  and the Python selector classes gain the three fields then.
- The R help of `max_dummy_multiplier` and `use_max_T_stop`, the C++ documentation of the two getters
  and of the field, and guide page 03 on the three surfaces name the bound. No code changes.

#### The guides say that the design comes back up to rounding

- A selector and a writing T-solver center and scale the design in place and undo it afterwards. The
  undo is not bit-exact, because centering, scaling and their inverse are floating-point operations. The
  difference is of the order of 1e-16 (2.22e-16 in the T-solver example of the C++ guide), so a
  comparison for identity fails while a comparison with a tolerance holds.
- The guide pages print that difference and called it "the original values are back" (pages 03 and 12),
  "the file holds the original values again" (page 11) and "the original values" (page 09). The comments
  and labels now read "restored up to rounding", in the R vignettes, the Python guide pages and the two
  C++ examples. Page 12, the page about the work in place, says it in its text as well. Exact bits would
  need a copy of the design, which no binding makes.

#### The PERMUTATION strategy permutes the dummies

- The strategy tables of the C++, R and Python READMEs and of guide page 03 on the three surfaces
  described `PERMUTATION` as "permuted columns of the design" and its storage as K matrices. The
  strategy draws one base dummy matrix and permutes its rows per experiment, and it stores that one
  matrix. `PERMUTATION_SEEDED` re-derives the base matrix and its permutations from the seed and stores
  nothing. The six tables say so. The code and its header were right.

#### The R controls gain `bt_selection_mode` and `group_labels`

- A comparison of the eight controls on the three surfaces, by parameter and default. Every field of the
  C++ control structs is a Python attribute and the other way round, and R and Python agree on every
  default. R lacked two parameters. `trex_da_control()` gains `bt_selection_mode` ("FeasibleOnly", the
  default, or "RFaithful"), the policy for the cells of the calibration grid that may win the selection
  of BT, NN and prior groups. `trex_gvs_control()` gains `group_labels`, the names of the groups of
  `groups`, which the selector returns in its field `group_labels`.
- The sparse principal component selector of R keeps its one control with the parameters of the wrapper.
  It does not take the controls of the grouped selector and of the T-Rex selector.
- Tests in R: the default, both values, an unknown value at the control and at the parser, a run with
  each policy, the names of the groups returned by the selector and a wrong number of names.

#### The documentation of the dependency-aware selector drops the "dependency-aware dummies"

- There are no dependency-aware dummies. Every method of the dependency-aware selector draws ordinary
  independent dummies, and the dependency enters through the penalty on the relative occurrences. The
  phrase stood in the title of guide page 04 on the three surfaces, in its first heading ("Why dependent
  variables need their own dummies"), in the selector tables of the C++, R and Python READMEs and in the
  description of `trex_da_control()` ("dependency-aware dummy generation"). The page is now "T-Rex+DA:
  dependent variables", the heading "Why dependent variables need a correction", the table row
  "dependency-aware (DA) selection of dependent variables", and the control builds "the dependency-aware
  correction".
- The R help of `hc_linkage` offered "Ward", the R parser accepted it and the constructor rejected it.
  Ward's update is valid for squared Euclidean distances only, and the correlation distance 1 - |cor| is
  not Euclidean. The help no longer offers it and says why, the R parser rejects it with the list of the
  supported linkages, as the parser of the grouped selector does, and the C++ header and the Python
  docstring of `hc_linkage` say the same.
- The R help of the fields `FDP_hat_array_BT`, `Phi_array_BT` and `R_array_BT` was wrong ("Variables x
  Thresholds x K", "variables selected", "mapping original to clustered features"). The arrays hold the
  FDP estimates (stopping times x voting levels x correlation thresholds), the dependency-aware relative
  occurrences (stopping times x variables x correlation thresholds) and the numbers of selected variables
  (the stopping times that can be selected x voting levels x correlation thresholds).
- The Python bindings expanded DA as "Data Augmentation" in six places and called BT a "Block-Toeplitz
  structure". DA is dependency-aware and BT is the binary tree. The texts of the five values of
  `DAMethod`, of four values of `ScreenTRexMethod` and of `method` say what the methods do.
- The search index of the R vignettes is rebuilt. It had missed two headings of earlier commits, "The
  penalty of the last step" and "A read-only file".
- Tests: the R test of the invalid parameters expects the new message for an unknown linkage and for
  Ward, and a Python test expects the rejection of Ward. No result changes.

#### The R help example of `TRexDASelector` runs on dependent variables

- The example ran the selector with the method BT on `Gauss_data`, a design with independent variables,
  and selected nothing, for every one of ten seeds. That is the expected behaviour and no defect. The
  selector penalizes the relative occurrences for a dependency that is not there, and on independent
  variables that costs power without a reason. An example that selects nothing shows the class at its
  worst, so it moves to the design the class is made for.
- The example now draws the design of the vignette "T-Rex+DA", an AR(1) process across the columns with
  coefficient 0.7 (n = 100, p = 100, five active variables). With the method BT it selects four of the
  five active variables for each of ten seeds, with no false variable in eight of them and one in two.
- Only the help changes. `R CMD check --as-cran` runs the example and ends with Status OK.

#### The dependency-aware selector takes its penalty from the last step, for all five methods

- The dependency-aware T-Rex selector works with deflated relative occurrences,
  Phi^DA_t(j) = Psi(j) Phi_t(j) with Psi(j) = 1 / (2 - min |Phi(j) - Phi(j')|) over the variables j'
  that j is compared with. There are two ways to build the history over the steps t = 1, ..., T of
  the T-loop. The penalty per step deflates step t with Psi_t, computed from Phi_t. The penalty of
  the last step deflates every step with Psi_T, computed from Phi_T. BT, NN and PRIOR_GROUPS have
  always used the last step, and AR1 and EQUI used the penalty per step. Since this entry all five
  methods use the penalty of the last step.
- This is a deliberate deviation from the papers (Signal Processing 234, 109990, and the AR1 and
  nearest-neighbour papers). Read literally, they recompute the penalty at every step, and the R
  reference implementation does so for AR1 and EQUI. A comment in the code called the last step of
  the BT-style methods an "R-parity deviation from the paper" and left the per-step penalty open as
  the correct form. It is not, for the reason and with the evidence below.
- The reason. The FDP estimator sums over the increments Phi^DA_t(j) - Phi^DA_(t-1)(j) and is a
  count of expected false discoveries only while no increment is negative. Then every share is in
  [0, 1] and Phi' <= Phi^DA_T <= 1 holds by construction. One factor per variable keeps the
  non-negative increments of Phi_t non-negative. A factor per step does not, because
  Phi^DA_t - Phi^DA_(t-1) = Psi_t (Phi_t - Phi_(t-1)) + Phi_(t-1) (Psi_t - Psi_(t-1)), and the second
  term is negative whenever the neighbours of a variable catch up with it. Three things then happen.
  A step whose summed increment is not positive is dropped. A negative increment meets a negative
  scale factor, Phi' rises above 1, the cap sets it to 1 and the variable counts as a certain true
  discovery. A share exceeds 1. In all three cases the FDP estimate is too small.
- This is the third time the same root shows. The first answer was a clamp of Phi' to [0, 1]
  against negative FDP estimates (documented on 2026-07-05), which came from Phi' > 1 in trex_da.
  On 2026-10-24 the lower clamp was removed, because it made the estimate anti-conservative in long
  T-loops, and the upper cap stayed as a guard for trex_da. The cap never repaired the estimator. It
  hid a per-step history as an estimate that is too small. With the penalty of the last step the cap
  binds in at most 0.009 % of the evaluations, and those come from ordinary occurrences that are not
  monotone near saturation. With the penalty per step it binds in 0.9 % to 26.5 % of them.
- The evidence. A lab build applied either penalty to every method. An exploration ran 150 cells of
  300 runs on seven designs, and a confirmation ran the 69 decisive cells with 1,000 runs on new
  seeds (T-LARS, K = 20, block designs with correlation 0.7 and 0.9, AR(1) chains with 0.3 to 0.7,
  independent designs, targets 0.1 to 0.4, also SKIPL with 10 p dummies).
  - FDR. The penalty of the last step is at or below the target in all 28 cells of the confirmation.
    The penalty per step exceeds a target of 0.1 with NN, 0.152 on the independent design and 0.127
    on the block design, where the last step gives 0.000 and 0.026. No cell has the last step above
    the target and the per-step penalty below it.
  - Power. The penalty per step selects more in eight cells (NN, BT on the independent design,
    PRIOR_GROUPS). Where its history was repaired to a monotone one, the gain disappeared, so it is
    made by capped evaluations. BT on the independent design is the clearest case: 0.03 more TPR at
    an FDR of 0.027 against 0.007, and the numbers of the last step after the repair. Outside these
    cells the penalty per step has at most 0.003 more TPR, and on AR(1) chains the last step has
    0.01 to 0.02 more.
  - AR1, the method that changes its results: the FDR stays within 0.006 on designs with dependence
    and far below the target, the TPR rises by 0.013 to 0.020 on AR(1) chains, and the FDR on the
    independent design falls from 0.044 to 0.008.
- Two statements of equality that were written down before the confirmation run did not hold, and
  the record keeps them. The methods do not all have the same power under both penalties (BT on the
  independent design), and the monotone repair of the per-step penalty does not give the numbers of
  the last step on AR(1) chains, where it stays 0.01 to 0.02 below them in TPR. Neither speaks for
  the penalty per step.
- The change. `TRexDASelector::daCorrect` computes one penalty vector from the occurrences of the
  last step for AR1 and EQUI and divides every column of the history by it. The loop over the steps
  is gone, which also makes it cheaper. The library gives bit-identical results to the last-step
  mode of the lab build on 104 selections (13 design and method pairs, 8 seeds, compared on the
  selection, Phi', the Phi matrix, the FDP matrix and T_stop). Against the commit before, 4 of 40
  AR1 selections differ, and EQUI, BT, NN and PRIOR_GROUPS are bit-identical.
- Documentation, on the three surfaces. The class documentation of `TRexDASelector` in C++, R and
  Python states the construction, the deviation from the papers, the reason and the evidence. The
  guide page 04 has a section "The penalty of the last step" in the three guides. The R news file
  lists the change under 2.0.2.
- Tests. C++: `TRexDATest.Deflation_PenaltyOfTheLastStepForEveryMethod` checks the deflated history
  of AR1, EQUI and the BT-style methods value by value against the formula, with a history in which
  a penalty per step gives a negative increment. R and Python: on a tall AR(1) design the calibrated
  occurrences of AR1 never exceed the deflated occurrences of the last step, over six seeds. The
  penalty per step fails this in 9 of 20 seeds.
- For whoever touches this again. Do not move a method to a penalty per step, and do not add or
  remove a clamp on Phi', without repeating the comparison. The analysis, the lab build, its patch,
  the cell scripts and all results are in the developers' notes under
  notes/handover_2026-11-13/da_per_step (ANALYSIS.md, lab/).
- Limits. T-LARS only, p up to 500, and no proof beyond what the papers claim. A solver that drops
  variables has negative increments of its own, which was not examined.

#### The selector tests of the coordinate-descent family run with a sweep budget of 200,000

- Since a coordinate-descent solve that has not converged is an error (an entry below), a selector run
  of the family can end with that error, depending on the draw of the dummies. Over 200 seeds at the
  default budget of 2,000 sweeps, TCDLASSO did so for 6 seeds on the Python test design (n = 50,
  p = 20), its legacy localization for 3 and TCDIENET in the grouped selector for 1. On a design like
  the C++ core test (n = 150, p = 200) TCDLASSO did so for 8 seeds. TCDENET and the R test designs
  never did. At a budget of 200,000 no seed ends with the error on any of these designs.
- Four Python tests ran such a selector without a seed and failed in about one suite run of twelve.
  They now run with a fixed seed.
- The seeded tests passed on the development machine. The dummies come from the distributions of the
  C++ standard library and differ per platform, so a seed that passes on one platform proves nothing
  for another. Every test that runs a selector of the family to completion now sets `cd_max_sweeps`
  to 200,000, in seven C++ test files, two R test files and three Python test files. The test of the
  error itself keeps the default budget, and the tests that run a solver class directly are unchanged.
- No test result changes and no test runs longer. C++ tests 718 of 718, R tests 1,874, Python tests
  697 in five runs in a row.

#### The coordinate-descent solver family is deprecated

- The coordinate-descent solvers TCDLASSO, TCDENET, TCDIENET and TCDTIKNET will be removed in the next
  round of releases, R 2.1.0 and the next minor releases of Python and C++. They brought no gain over
  the homotopy solvers of the same problems. In a benchmark TCDLASSO and TCDENET were 1.1 to 1.5 times
  slower with equal selections, TCDIENET was 2.8 to 30 times slower and ended three of six runs with
  the convergence error, and TCDTIKNET was 1.8 to 2.3 times slower with one error in six runs. The
  replacements are TLASSO, TENET, TIENET and TIKNET.
- R raises a deprecation warning of the class `deprecatedWarning`, as `.Deprecated()` raises it, where
  one of the four solver classes is constructed and where a solver name of the family reaches a
  selector, through `trex_control(solver = )` or `trex_gvs_control(en_solver = "TCDENET")`. Python
  raises a `FutureWarning` on the same events, in the root selectors, in the selector classes of
  `trex_selector_methods.ad`, in the Tikhonov power rule and in the classes of `tsolvers.ad.cd_based`,
  and attributes it to the line of the caller. The warning comes once per construction, before
  anything is standardized or claimed, and never from inside the random experiments. It names the
  replacement. C++ compiles as before and marks the family with `@deprecated`.
- The options that only the family reads get a note in the help and no warning. These are the six
  `cd_*` knobs, `kappa_dummy`, `fold_dummies`, `group_penalty` and `fold_dummy_coupling` of the
  Tikhonov control. They go with the family.
- The help of the classes, of the solver names and of these options says so on the three surfaces, and
  so do the READMEs and the guide pages 05, 08 and 09. The guide examples that run the family stay
  until the removal and show the warning in R and Python. Two wrong statements leave on the way. The
  R help of `tsolver_options()` called the family's options "not bound to R yet", and the Python help
  of `SolverTypeForTRex.TCDTIKNET` said that the Tikhonov selector was not bound in Python.
- The notice goes out with R 2.0.2, Python 1.0.1 and C++ 1.0.1. The R news file starts its section
  2.0.2 with it.
- Tests: new tests of the warnings in R and Python. They expect one warning per construction with the
  replacement in its text, none from `select()` and none for the homotopy solvers and the defaults.
  In Python a warning turned into an error leaves the design untouched. The existing tests of the
  family run with the warning muffled. C++ tests 718 of 718, R tests 1,874, Python tests 697.

#### A coordinate-descent solve that has not converged is an error

- The coordinate-descent solvers stop a solve at their sweep budget (`cd_max_sweeps`, 2,000) and
  accepted the iterate they had, with one warning. Where that iterate was far from a solution, the
  path and the selection built on it were wrong. That happens with the folded dummy coupling of
  TCDTIKNET and TCDIENET once lambda_2 times K is large, because a variable and its dummy copies share
  one penalty term and the sweeps needed grow in proportion to lambda_2.
- A solve that stops at the budget with a KKT violation above 0.001 lambda_1 now throws. The message
  names the budget, the violation and the way out: a larger `cd_max_sweeps`, or the homotopy solver of
  the same problem. The experiment loops carry the exception out of their parallel region, so R gets
  an error and Python a `RuntimeError`. The warning of the first hit stays.
- A `select()` that ends with an error gives the design back at once and retires the selector. Before,
  the design stayed standardized until the selector was destroyed or garbage collected. The same holds
  for the centering of the sparse principal component selector.
- What the check does in practice: it catches the large lambda_2 case, and it never fired in 120
  ordinary runs of the plain selector with TCDLASSO and TCDENET, whose selections all equalled the
  homotopy's. It also fires on designs driven into saturation, where the accepted iterate was usually
  right: 4 of 80 demo-style runs of TCDTIKNET with up to 10 p dummies end with the error at the default
  budget and none at a budget of 200,000.
- The help of `cd_max_sweeps` and of the two solvers states the rule in C++, R and Python, the grouped
  selector's help calls TCDIENET not finally developed, and the guide pages 05, 08 and 12 follow.
- Tests: the solver test of `precentered` runs TCDLASSO with a budget of 200,000 and stops the two
  ridge-type coordinate-descent solvers after a third of the dummies, because deep in saturation they
  do not converge within a practical budget. The Tikhonov equivalence test with up to 10 p dummies
  runs with a budget of 200,000. New tests: a solver test for the error and for the larger budget that
  reproduces the homotopy, and a selector test on each surface for the error, the design given back
  and the retired selector. C++ tests 718 of 718, R tests 1,842, Python tests 679.

### 2026-11-12

#### The Tikhonov selector runs on the homotopy solver TIKNET by default

- `TRexTikhonovSelector` ran on the coordinate-descent solver TCDTIKNET by default. Once lambda_2 times
  K is large, that solver stops at its sweep budget of 2,000 and accepts the unconverged iterate. On the
  chain Laplacian of the guide (n = 120, p = 60, target level 0.1) a fixed lambda_2 of 1,000 gave an FDP
  of 0.17 and a lambda_2 of 3,000 an FDP of 0.70. The default pilot rule scans a grid up to 3,000, took
  the count of the unconverged probes for the knee and picked 3,000, so the default run selected 33
  variables with an FDP of 0.70 after 142 s. The warnings of the solver were the only sign.
- The default is now TIKNET, the pathwise homotopy solver of the method paper, in C++, R and Python. It
  selects the planted block at every lambda_2 in a fraction of a second and prints no warning, and its
  pilot counts equal those of TCDTIKNET wherever that solver converges. TCDTIKNET stays selectable. The
  help says that it is not finally developed and that it can stop at its sweep budget before it has
  converged, which it reports with a warning.
- Results move for every run of the Tikhonov selector that names no solver. `fold_dummy_coupling = FALSE`,
  a validation switch, exists with TCDTIKNET only, so it now needs that solver named.
- The help of the three surfaces and the guide pages 08 name the default and the state of TCDTIKNET. The
  elastic-net anchor of the guide names TCDTIKNET, and the solver example shows it as the alternative.
  Two sentences of the guide are corrected on the way: the folded dummy coupling exists with both
  solvers, only the decoupled dummy block is limited to TCDTIKNET, and in C++ the solver of a fresh base
  control is not mapped to the default. The R help example of the selector set
  `fold_dummy_coupling = FALSE` without a solver, and it now runs on the defaults.
- A new test on each surface runs the default control on a chain Laplacian and expects the planted block
  and a lambda_2 below the top of the pilot grid. With the old default the same data give 13, 10 and 23
  null variables and a lambda_2 of 3,000. The tests that compare with the coordinate-descent selectors
  name TCDTIKNET, and the folded anchor also checks that TIKNET selects the same set as the grouped
  selector. C++ tests 716 of 716, R tests 1,838, Python tests 678.

#### A read-only memory-mapped design serves where nothing is written into it

- `MemoryMappedMatrix::getMap()` refuses a file opened read-only, and every binding of a selector and
  of a T-solver took its `Eigen::Map` through it. A read-only file therefore served no selector and no
  T-solver, although a selector under `ScalingMode::NONE` and a T-solver with `normalize` and
  `intercept` off never write into the design. In Python `to_numpy()` raised for such a file, so its
  data could not be viewed at all.
- The library now states what writes, in one place per family. `data_normalizer::writesDesign()` is true
  for the scaling modes L2 and ZSCORE, and `SolverOptions::writesDesign()` is true with `normalize` or
  `intercept` on. `MemoryMappedMatrix` gains `getReaderMap()` for code that only reads, `getMapFor(writes)`
  that picks the map from that statement, and `mode()`. `getMap()` keeps its refusal, and its message
  now says why and names the way out.
- R takes the map of every selector and of all 20 T-solvers through `getMapFor()`, so an `mmap_matrix`
  in `"readonly"` mode is accepted exactly where nothing is written. `TRexSPCASelector` centers the
  design in every run and refuses it with a message of its own.
- `X` and `D` reach a T-solver as an `Eigen::Map`, a view without a copy, in the three languages. The
  view refers to a matrix in memory or to a memory-mapped file. In R the dummy matrix `D` could only
  be a matrix in memory, while `X` could be either. `D` may now be a memory-mapped file as well, as
  in Python and C++. One creator per solver takes either kind for both arguments, and the 20 creators
  for a memory-mapped `X` are gone.
- The same gap is closed for the response matrix `Y` of the biobank screening, which R took as a
  matrix in memory only. `Y` may now be a memory-mapped file in R as well. The selector only reads
  `Y`, one column at a time, so a file opened read-only serves under every scaling mode, and Python
  accepts a `Y` that is not writable.
- Python keeps its idiom, the `to_numpy()` view. The view of a read-only file is an array that is not
  writable, and every selector and T-solver has a second constructor that takes a Fortran-contiguous
  float64 array as it is, without a copy. It accepts an array that is not writable where nothing is
  written and raises `ValueError` with the rule everywhere else, where such an array met a `TypeError`
  without an explanation before. The rule reads the write flag, so it holds for every such array, for
  `X` and for `D` of a T-solver.
- An audit ran before the bindings changed, because a write into a memory-mapped file opened
  read-only ends the process instead of raising an error. It runs every case in a child process on a
  design in write-protected memory. 203 cases complete without a write: all solver types of the
  selector on a small and a wide design, the dependency-aware methods, the grouped selector with
  every solver and every rule for lambda_2, the Tikhonov selector with every rule, both solvers and
  both dummy mechanisms, the screening variants with the bootstrap, twelve phenotypes of the biobank
  screening with its fallback, the response matrix of the biobank screening, and each of the 20
  T-solvers as a reader. The three controls that must write are killed.
- The help of the design argument, of the scaling mode, of `mem_matrix()` and of the solver contract
  states the rule in C++, R and Python. The guide pages 11 of the three surfaces gain a section with a
  run on a read-only file, and the pages 07 and 12 state the rule.
- The help of the memory-mapped matrix and the guide pages 11 warn that one file serves one writer at
  a time. Several selectors or T-solvers that standardize one file in place at the same time, through
  a second handle or in several processes, change each other's data and return wrong selections. The
  library itself never does this, and the claim on a buffer refuses a second writer on one matrix or
  handle in one process. To use one design in several processes at once, the design is pre-normalized,
  opened read-only and selected from under `NONE`.
- The Python T-solvers refuse an array they cannot share, for example a C-ordered array, the default
  layout of NumPy, with a `TypeError`. Their docstring and guide page 09 said such an array is copied
  first. Both now state the refusal and name `numpy.asfortranarray()`, and a test pins it.
- The tests use real files opened read-only on the three surfaces. A run on the file equals the run in
  memory, every selector and every solver class completes, the writers are refused, and the file is
  unchanged afterwards. A writer on a memory-mapped `D` standardizes the file in place, claims it and
  restores it. C++ tests 715 of 715, R tests 1,833, Python tests 677.

#### The result of the biobank screening says what its FDR level is

- `estimated_FDR` of a biobank result holds the estimate of the accepted screening variant, or, for a
  fallback result, the target level at which the T-Rex selector controls the FDR. The documentation
  called it an estimate in both cases. An estimate is one over the number of selected variables, so it
  can equal the target, for example 0.1 with ten selected variables, and the number alone does not tell
  the cases apart. The help now says that `used_fallback_trex` does, and that the two screening
  estimates and the two screening index lists are stored for every phenotype, a fallback result
  included. The header said these lists are empty when another method gave the final selection, which
  the code never did.
- The Python text of `method_used` named values that the code does not return. It now names the three
  it returns, "Screen-TRex (ordinary)", "Screen-TRex (bootstrap-CI)" and "T-Rex (fallback)".
- The change is documentation in C++, R and Python and one passage in the guide pages 06 of the three
  surfaces. The code does not change. The tests pin the contract: a fallback result reports the target
  level, carries the flag and keeps both screening estimates. C++ tests 711 of 711, R tests 1,733,
  Python tests 665.

#### The biobank screening gives every phenotype its own seed

- `BiobankScreenTRex` passed its seed to the screening of every phenotype, so all phenotypes competed
  against the same dummies. Phenotype i (0-based) now runs its screening and its fallback selector with
  seed + i, so the phenotypes draw independent dummies, as the R reference does by continuing its random
  stream. The dummy generator mixes the seed, so neighboring seeds give unrelated streams. A negative
  seed is passed on as before, and every selector then draws its own entropy.
- Phenotype 0 and the single-phenotype mode keep the seed, so their results do not change. The results
  of the later phenotypes of a seeded run change. A single-phenotype run with seed + i reproduces
  phenotype i of a run.
- The help of `seed` says this in C++, R and Python, and the guide pages 06 of the three surfaces carry
  one sentence on it.
- The tests screen twelve copies of one noise response, because the screening of such a response selects
  something in about half of the dummy draws. Every copy equals the single run with its seed, and the
  copies do not all agree. Both tests fail when all phenotypes share one seed. C++ tests 711 of 711,
  R tests 1,729, Python tests 664.

#### The screening selector checks its bootstrap parameters and reports 1 for an empty selection

- `ScreenTRexSelector` checks `R_boot` and `ci_grid_step` at construction. `R_boot` is at least 2,
  because the standard error of the bootstrap divides by the number of resamples minus one, and
  `ci_grid_step` lies in (0, 1], because a step of 0 never advanced the grid over the confidence level
  and the search did not end. The check runs whether or not `use_bootstrap_CI` is set, because the
  biobank screening applies the bootstrap to every phenotype. The R glue rejects a negative `R_boot`
  before the conversion to an unsigned count.
- The estimated FDR of an empty selection is 1, as the estimator 1 / max(1, R) of the screening paper
  (Machkour, Muma and Palomar, SSP 2023) and the documentation of the field state it. The code returned
  0 there, like the R reference. An estimate of 0 lay inside every acceptance window that starts at 0,
  so the biobank screening accepted an empty result where the paper falls back to the T-Rex selector.
  With the default window of 0.05 to 0.15 the decision is the same before and after, and only the two
  reported screening estimates of an empty result move from 0 to 1.
- The help of `R_boot`, `ci_grid_step` and `estimated_FDR` says this in C++, R and Python. The guide
  pages 06 of the three surfaces give the estimator and describe the bootstrap variant as what it is, a
  confidence interval of the mean of the non-zero dummy coefficients with a selection by the averaged
  coefficients, where they spoke of resampled experiments and an upper confidence bound.
- The tests use a response that is orthogonal to the design and to the intercept, which leaves every
  variable behind the first dummy, so the selection is empty for certain. They fail on the code before
  the change. C++ tests 709 of 709, R tests 1,655, Python tests 663.

#### The screening selector gains a nearest-neighbor variant

- `TREX_DA_NN` is a new variant of the screening selector. The group of a variable holds the neighbors
  inside the AR(1) window whose sample correlation with the variable reaches `rho_thr_DA`, and the
  relative occurrence is divided by 2 minus the smallest distance to the relative occurrences of that
  group, as in the other dependency-aware variants. A variable without such a neighbor keeps its relative
  occurrence. This rule for an empty group is a choice of the library, because the screening has no
  calibration over the threshold and the penalty of one half of the dependency-aware papers would leave
  nothing above the voting level on uncorrelated data. The window comes from the shared `ar1HalfWidth()`,
  the coefficient from the AR(1) estimate or from `cor_coef`, and the threshold lies in [0, 1). The cost
  is of order n p kappa.
- The variant is bound in R (`trex_method = "TREX_DA_NN"`) and in Python
  (`ScreenTRexMethod.TREX_DA_NN`), with the help of `trex_method` and `rho_thr_DA` on the three surfaces.
  The guide pages 06 of the three surfaces describe the four dependency-aware variants of the screening
  as what they are, a penalty on the relative occurrences with independent dummies, where they spoke of
  dependent dummies, and they name the new variant and the parameters `cor_coef`, `rho_thr_DA` and
  `n_blocks`.
- The C++ code agrees with an independent Python prototype in all 1,200 runs of a probe (independent,
  AR(1), equi-correlated and block designs, three thresholds, 100 runs each). In that probe the variant
  behaves like the AR(1) window on the AR(1) design and gains a little power on blocks of five correlated
  variables, it equals plain screening where no neighbor is correlated, and it does not reach the
  equi-correlated design, whose dependence is not local. The tests pin a zero threshold (equal to
  `TREX_DA_AR1`) and centered orthonormal columns (equal to plain screening, with a selection that is not
  empty), and the rule for `cor_coef` covers the variant. C++ tests 706 of 706, R tests 1,643, Python
  tests 649.

#### The dependency-aware selector and the screening selector share one AR(1) window

- The half-width of the AR(1) window, ceil(log(`rho_thr_DA`) / log(|`cor_coef`|)), is one function now.
  `ar1HalfWidth()` lives in the new header trex_utils/trex_da_window.hpp, and `TRexDASelector` (AR1)
  and `ScreenTRexSelector` (TREX_DA_AR1) both call it. It uses the magnitude of the coefficient, returns
  1 for a zero coefficient and the full window for a zero threshold or a coefficient of magnitude 1,
  never exceeds p, and rejects a threshold outside [0, 1) and inputs that are not numbers. The screening
  selector had a copy of its own, which converted the half-width to an integer without a check.
  `rho_thr_DA = 0` therefore converted infinity, which is undefined behaviour, and a negative threshold
  gave NaN.
- A supplied `cor_coef` outside [-1, 1] gives a warning and is replaced by the estimate, in both
  selectors and for every dependency-aware method. Only the value -2 requested the estimate before,
  and a value such as -1.5 was taken as a coefficient and led to the full window. The value -2 still
  requests the estimate without a warning. `isCorrelationCoefficient()` in the same header holds the rule.
- The screening selector checks its dependency-aware parameters at construction. `rho_thr_DA` lies in
  [0, 1] and in [0, 1) for TREX_DA_AR1, and `n_blocks` lies between 1 and p for TREX_DA_BLOCK_EQUI,
  where 0 divided by zero. `TRexDASelector` rejects a threshold that is not a number as well.
- `trex_screen_control()` of the R package gains `cor_coef`, `rho_thr_DA` and `n_blocks`. C++ and Python
  could set them before and R could not. The defaults are the C++ defaults, so existing calls keep their
  results.
- The help of `cor_coef`, `rho_thr_DA` and `n_blocks` describes the methods in C++, R and Python. The
  Python text of `cor_coef` claimed an estimate for values of -1 and below and now says that setting
  the parameter to -2 estimates it from the data. The guide pages 04 of the three surfaces describe the
  AR1 and EQUI methods as a penalty on the relative occurrences with independent dummies, where they
  spoke of dependent dummies, and name `rho_thr_DA` for both methods and the rule for `cor_coef`.
- The equi-correlated variants are unchanged. A probe of the screening variants on independent, AR(1)
  and equi-correlated designs gives the same output before and after the shared window (nine cells of
  100 runs). The new tests of the checks fail on the code before the change. C++ tests 705 of 705,
  R tests 1,624, Python tests 645, and the install smoke test finds the new header.

#### The help page of the R package lists the authors of DESCRIPTION again

- man/TRexSelector-package.Rd was last generated on 2026-11-05 and kept an author block that
  DESCRIPTION had left since. It still showed an e-mail address of the former contributor, which
  DESCRIPTION no longer carries. roxygen could not repair the page, because it reads `Authors@R` as one
  line. The first `#` comment then hides the rest of the field, the evaluation fails and the page comes
  out without an author block. The four comment lines leave `Authors@R`, and AUTHORS.md keeps the
  grouping of the members. The regenerated page matches DESCRIPTION, and `Config/roxygen2/version`
  records 8.1.1, the version that wrote it. The other Rd pages and NAMESPACE come out byte-identical,
  and the tracked tree holds the address nowhere else.

#### The AR1 window of the dependency-aware selector follows the magnitude of the coefficient

- `TRexDASelector` builds the window of its AR1 method with the half-width
  ceil(log(`rho_thr_DA`) / log(|`cor_coef`|)), as Definition 1 of the paper on autoregressive
  dependency models (Machkour, Muma and Palomar, EUSIPCO 2024) states it. Two inputs left that
  definition. A supplied negative `cor_coef` gave the full window of all p variables, because only a
  positive coefficient entered the formula. `rho_thr_DA = 1` gave a half-width of 0, a window without a
  neighbor, which switched the correction off without a message. The window now follows the magnitude
  of the coefficient, and the AR1 method rejects `rho_thr_DA = 1` with an error, because its range is
  [0, 1) while EQUI keeps [0, 1]. A half-width beyond the design counts as the full window. The
  estimated coefficient was a magnitude before, so runs with the defaults do not change, and `cor_coef`
  in the result stays the coefficient as supplied.
- The help of `cor_coef` and `rho_thr_DA` describes both methods in C++, R and Python (the header,
  `trex_da_control()` with its Rd page, the binding docstrings with the regenerated stub).
- The C++ test pins the half-width for the coefficients 0.5 and -0.5, for a zero and a unit
  coefficient, for a zero threshold and for a window wider than the design. The R and Python tests
  compare the runs with -0.5 and 0.5 and check the rejected threshold. The new tests fail on the code
  before the fix. C++ tests 699 of 699, R tests 1,568, Python tests 633.

### 2026-11-11

#### The solver types register with cereal in their sources

- CRAN's check of 2.0.1 on r-release-macos-x86_64 ended with FAIL and without an error. The log stops
  inside the re-building of the vignettes at 30:03 of wall clock, after an install of 26 minutes, so the
  time limit of the builder ended the check and the compile time was the lever. Eight solver headers
  ended with `CEREAL_REGISTER_TYPE`, two of them with `CEREAL_REGISTER_POLYMORPHIC_RELATION` as well.
  Every source that included a solver header therefore compiled the save and load code of these solvers
  again, in up to 36 of the 48 objects of the R package. Under clang 14 with libc++ 14, the compiler
  generation of that builder, 77 % of the function code in the objects was such repeated code.
- The ten macro lines moved to the end of the eight solver sources (TLASSO, TENETAug, TIENET, TIENETAug,
  TIKNET, TCDENET, TCDIENET and TCDTIKNET). The bindings cover the binary and the portable binary
  archive as before. These are the archives that work with a solver, because the matrices are stored as
  binary blocks and a text archive never compiled. Each header keeps `CEREAL_FORCE_DYNAMIC_INIT` and
  each source carries `CEREAL_REGISTER_DYNAMIC_INIT`. This pair of cereal links the registering object
  out of the static library into every program that includes the header, so a program that reloads a
  solver through a `TSolver_Base` pointer and uses nothing else of its class works as before.
- Measured under clang 14, four files at a time, the sources of the R package take 896 CPU seconds
  before and 351 after, and the largest compiler process needs 1.3 GiB where it needed 1.9 GiB. The C++
  library with its tests builds in 290 CPU seconds where it took 405 (Clang 23, Release), the Python
  extension in about 160 where it took 208, and the manylinux wheel in about 14 CPU minutes where it
  took 17:30. No interface or result changes. The C++ tests pass on macOS and on Linux with GCC 13.3
  (698 of 698), the Python tests on macOS and in the manylinux_2_28 wheel (631 of 631) and the R tests
  (1,562). A consumer of the installed static libraries saves and reloads the augmented solver and a
  solver behind a base pointer with both archives.

#### The Rcpp bindings of the R package compile as one unit

- `bundle_for_cran.sh` writes src/rcpp_bindings_unit.cpp. The generated file includes the twelve binding
  sources at the top of src/, the eleven `rcpp_*.cpp` files and RcppExports.cpp last, and its object
  takes their place in OBJECTS, so the package compiles 37 objects where it compiled 48. The binding
  sources read the same Rcpp, Eigen and selector headers, which the compiler now reads once.
  `--check` compares the unit with the binding sources that exist, so a new binding file without a rerun
  of the script fails the vendor check. `Rcpp::compileAttributes()` writes the same RcppExports files
  with the unit in place. The comment on the debug symbols in the generated Makevars no longer counts
  the translation units. The IntelliSense target of cpp/CMakeLists.txt leaves the unit out.
- Measured on macOS with Apple clang 17, one file at a time as CRAN compiles, the install takes 5:01
  before, 3:32 with the registration in the sources and 2:55 with the unit on top. Under clang 14 the
  unit adds little to the 351 CPU seconds (344 with both). The unit is the largest single compile there
  with 58 seconds and 1.9 GiB. Compiled for Windows with a MinGW-w64 cross compiler it has 3,158
  sections of the 32,767 a COFF object can hold, so `-Wa,-mbig-obj` is not needed. `R CMD check --as-cran`
  of the tarball ends with Status OK on macOS (R 4.6), with an install of 174 seconds. Under R-devel
  with GCC 16.2 in the container it ends with the two NOTEs of the container itself, and the install
  takes 493 seconds where the 2.0.1 tarball took 13 minutes.
- A change in one binding source recompiles the whole unit. An incremental `R CMD INSTALL` inside the
  tree does not notice such a change, because make knows the unit and not the files it includes.
  tools/install.sh removes the objects first and stays the way to reinstall.

### 2026-11-10

#### The R package carries the setup of its pkgdown site

- `_pkgdown.yml` prepares the R part of the documentation site at
  <https://trexselector.github.io/TRexSelector/r/> with the site URL in place of the repository URL,
  Bootstrap 5 with the light switch, the teal #336C68 of the other guides, the footer "Copyright © 2026
  Team T-Rex" and KaTeX for the formulas. MathJax stays out for now, because pkgdown >= 2.1.2 assigns
  `window.MathJax` after the MathJax script and loses the autoloaded commands such as `\boldsymbol`,
  reported as r-lib/pkgdown#3037, and a comment next to the setting says so. pkgdown/extra.js adds the
  page position and the previous/next links of the vignettes to the guide pages. pkgdown/extra.css
  styles them, keeps the white background of the figures in dark mode, where pkgdown inverts them, and
  sets the teal links of the dark theme. .Rbuildignore excludes pkgdown/, so CRAN, `vignette()` and
  RStudio keep the designed vignettes. DESCRIPTION gains the site URL once the site is live.

#### The Python guide encrypts its kernel connection and keeps the property texts

- Since ipykernel 7.4 every notebook of the Sphinx build logs "Kernel is running over TCP without
  encryption". docs/conf.py lets the nbclient kernel manager provision CurveZMQ keys
  (`transport_encryption` "auto"), because MyST-NB has no option for it. "auto" keeps plain TCP for a
  kernelspec without Curve support, and the hook applies only when pyzmq has Curve. requirements.txt pins
  jupyter-client 8.10.0, the version that provides the setting. The docstring hook of the API pages gains
  two fixes. napoleon read a leading "Label: text" of 57 properties as a type and a description, so these
  properties keep their docstring as written, and the pybind11 overload lists such as
  `1. f(self: T, ...) -> R` show as code without self, which also removes the warning about `**kwargs`.

#### A CRAN check script replaces the build chain, and two debugging leftovers leave

- R/TRexSelector/tools/cran_check.sh runs the checks before a CRAN upload in one go. It runs the vendor
  check, `R CMD build` and `R CMD check --as-cran` with the remote part of the incoming check off and
  CRAN's timing thresholds at 2.5, prints the size and the SHA-256 checksum of the tarball, writes into a
  dated folder under the gitignored notes/cran_upload/ and ends with a done line. It replaces
  build_chain.sh, which built and checked without the vendor check and the thresholds, and which nothing
  referenced. Python/trexselector/run_lldb.sh, an lldb wrapper around a test script that no longer
  exists, and R/TRexSelector/tools/debug.R, a devtools loader that the VS Code launch configurations do
  not use, are archived outside the repository.

## TRexSelector R 2.0.1

Patch release of the R package after the public release (CRAN 2026-11-06, GitHub and PyPI
2026-11-07), uploaded to CRAN on 2026-11-10: the C++20 ranges calls that Apple clang 14 rejects are
gone, the R package's configure finds R's OpenMP flags on R 4.6 and R-devel again, the sources compile
without warnings of their own, and the READMEs describe the packages and install from CRAN and PyPI
first. No interface or result changes. The sources of this release carry the C++ SDK and the Python
package as 1.0.1, and neither was published from them. Their 1.0.1 is the release above.

### 2026-11-09

#### The CRAN comments name the win-builder runs of the submitted sources

- cran-comments.md names the win-builder runs of 2026-11-09 on the submitted sources, R-release 4.6.2
  and R-devel r90850, in place of the runs of the day before. Both were Status 1 NOTE, the
  incoming-feasibility NOTE alone, with the day count, the maintainer line of the test copy that routes
  the result mails, and a connection timeout of win-builder towards the GNU site on the README's license
  link, which is reachable and was not flagged on the two days before. The results paragraph says so in
  two sentences, so the reviewer reads the timeout as what it is, and the link stays.

#### The CRAN comments count four days

- cran-comments.md reads "Days since last update: 4", the count of the upload on 2026-11-10. The number
  stays in the text because it is what the reviewer sees in the incoming check, and the sentence
  explains it.

#### The release files of 2.0.1 catch up with the tree

- NEWS.md names what the vignettes gained after its entry was written: the figures of four pages, the
  ggplot2 plots of five, the links to the demos of the Examples repository on the method pages, and
  the package title without the ampersand. cran-comments.md says the same in its summary and names the
  overview vignette, the dimensionality page, the figures, the search box, the title and Team T-Rex.
  Its test environments say that the Actions jobs build and re-build the vignettes and that
  win-builder (R-release 4.6.2 and R-devel, 2026-11-08) built them as well, and the incoming NOTE it
  explains reads "Days since last update: 3", the count of an upload on 2026-11-09. CITATION.cff names
  2026-11-09 as the release day. The tarball built from this tree (366 entries, the fourteen vignettes
  inside) passes `R CMD check --as-cran` locally with Status OK and 1,562 tests.

#### AUTHORS.md separates the former contributor from the members

- The Members table lists the current team alone. A new section "Former contributors" after it names
  Simon Tien with his contribution, contents of the R releases prior to 1.0.0, without an address, the
  form other projects use for their emeritus lists, and the roles paragraph of the R package says the
  same. DESCRIPTION keeps his contributor role but drops the student address, which no longer works; a
  contributor's address is optional for CRAN.

#### The linters follow the 120 ruler

- `.lintr` at the repository root raises lintr's line length to 120, the ruler of the repository,
  and object names to 40 characters, excludes the generated `RcppExports.R`, and turns off four
  linters that contradict the style of the package: object names (parameters such as `tFDR` and
  `R_boot` follow the notation of the papers and the C++ core), indentation (continuation lines are
  indented by a fixed step, not aligned to the opening parenthesis), explicit `return()` at the end
  of a function, and commented code (a header comment lists the control functions). The editor's R
  diagnostics for the package's R folder drop from 462 to none, after the one real finding, a missing
  space in `verbose_ = NULL` of the SPCA selector, was fixed. The tests keep their compound lines
  with semicolons and their one-line function bodies, so the semicolon and brace linters are
  switched off for the tests folder, and their findings drop from 114 to none. lintr walks up the directories from
  the linted file, so the file covers the R package and the R scripts under `tools/`, and it lies
  outside the package, so it never enters the tarball.
- `.markdownlint.yaml` at the root sets the line length to 120 outside tables and code blocks, keeps
  tables column-aligned (MD060, style "aligned") and `<span>` as the only HTML element, and turns the
  undefined-reference rule off, the configuration the editor settings carried so far. Configuration
  files take precedence over the editor setting, which the extension has deprecated. The file also
  forbids trailing whitespace (MD009 with no break spaces) and allows `<br>` next to `<span>`, because
  the editor now trims trailing whitespace on save in Markdown as well, so a hard line break is
  written as `<br>`, never as two trailing spaces. No tracked Markdown page used the two-space form,
  only the license text of the R package, which stays verbatim. The thirteen lines with trailing
  whitespace in the sources, seven in the screening test, three in the memory-mapped matrix source
  and three in two Rcpp wrappers, are clean, and the vendored copy follows.

#### OPENMP.md reads in shorter sentences

- The opening paragraph lists the parallel regions after a colon and continues with one sentence per
  line. The CRAN rule sits in the R section as a subsection, since it concerns the R package alone,
  and the table of the check has aligned columns, which clears the editor's table warnings.

#### The vendored copy of the DA header is in sync again

- The CI job "vendored sources in sync" failed on the bibliography commit: the reference block of
  `trex_da.hpp` gained the pages of the index-tracking paper under `cpp/src`, while the vendored copy
  under `R/TRexSelector/src` kept the old line. `bundle_for_cran.sh` synced the copy, and its
  `--check` passes again. A change under `cpp/src`, even in a comment, needs the bundle script run
  before the commit.

#### PUBLICATIONS.md opens with one sentence

- The page opens with "Every paper of the Terminating-Random Experiments (T-Rex) framework and its
  extensions, newest first." and nothing else before the first part. The sentences on the
  generating script, the two parts and the user guides are gone, since the headings say what the
  parts hold, and an HTML comment at the top of the page, invisible when rendered, names the script
  and says that edits go into the bibliography or the script. The template of
  `tools/bib_to_publications.py` carries the sentence and the comment, so a run reproduces the page.

#### The bibliography gains two papers and the pages of three more

- `references.bib` gains two papers of the method family, both with fields from the local PDF and
  the Crossref record: Vilella, Machkour, Muma and Palomar, "Learning false discovery rate control
  via model-based neural networks," ICASSP 2026, pp. 841-845, and Gargano, Machkour, Nardelli,
  Scilingo and Muma, "Reproducible physiological features in affective computing: A preliminary
  analysis on arousal modeling," MetroXRAINE 2025, pp. 605-610. PUBLICATIONS.md lists them, nineteen
  entries now. They stay out of `inst/CITATION` and CITATION.cff, which name the papers behind the
  implemented methods.
- The file also names the pages of the three papers that lacked them: the EUSIPCO 2026 papers on
  dummy-controlled Gaussian graph learning (pp. 1242-1246) and on FDR-controlled compressed
  beamforming (pp. 2716-2720), read from the footers of the local proceedings PDFs, and the ICASSP
  2025 paper on FDR-controlled index tracking (pp. 1-5) per the Crossref record. Everything rendered
  from the bibliography follows: PUBLICATIONS.md, `inst/CITATION`, the reference block of the
  dependency-aware selector in the C++ header, the roxygen block with its Rd page and the pybind11
  docstring with its stub, and the index-tracking reference of CITATION.cff. The vignette copy of the
  bibliography is the master file again; it had lacked the Huffman 2018 entry of the root README.
  The EUSIPCO 2026 papers have no DOI yet, since the proceedings are not on IEEE Xplore so far.

#### Bare URLs of the README bibliographies stand in angle brackets

- The software entries of the README bibliographies named their home pages as bare URLs, which GitHub
  links by itself while other Markdown renderers do not. `render_references.py --format md` now puts
  a bare URL into angle brackets, so the Eigen, Boost, cereal, OpenMP, pybind11 and CRAN package
  entries of the four READMEs read `<https://...>` and link everywhere. The blocks of the root, R,
  Python and C++ READMEs were re-rendered, and the R package's README.md was knit from README.Rmd
  again.
- The root README wraps its long citation lines, says "for the same data and parameters" about the
  results across languages and splits the Citing paragraph into one sentence per line. Its
  Bibliography opens with "The papers behind the opening story:" and lists exactly those three, the
  T-Rex paper, Huffman 2018 and Harvey, Liu and Zhu 2016; the dependency-aware paper and the
  virtual-dummies preprint left the list, since the story does not cite them and the package READMEs
  and PUBLICATIONS.md carry them. The folder links point at the folders without a trailing slash, the
  form the Markdown link validator of VS Code accepts for every folder (with the slash it reported
  two of them as missing); GitHub resolves both forms alike.
- The R, Python and C++ READMEs open their Bibliography with "The three papers at the theoretical
  core of the framework so far:", in the words of the landing pages, and their Citing sections gained
  the pointer to PUBLICATIONS.md that the root README keeps there. The software lists of the four
  READMEs open with a sentence of the form "The C++ core builds on the following software:".
- The pipe tables of the C++, Python and R READMEs have aligned columns, and the lists of the three
  READMEs use the asterisk throughout, as the root README does. That clears the editor's markdownlint
  warnings for the two files that showed them (table column style, list marker style), about fifty
  each. This file lost its two warnings as well: two member names with trailing underscores in the
  T-MP block of 2026-07 stand in backticks, so they no longer read as emphasis markers, and the second
  of two identical "R <-> Python binding parity" headings of 2026-07-08 names its subject, the
  elastic-net model selection.
- AUTHORS.md opens with "The software centered around the Terminating-Random Experiments (T-Rex)
  selector, the TRexSelector C++ library and its R and Python packages, is developed by Team T-Rex.",
  followed by where the team works and the copyright sentence. The e-mail routing bullet of the Contact
  section is gone, since the Members table carries the addresses, and the table has aligned columns.

### 2026-11-08

#### The repository is cited as software

- GitHub's "Cite this repository" box offered the Signal Processing article of 2025, because
  `CITATION.cff` carried it as `preferred-citation`, and GitHub shows that block instead of the
  software whenever one exists. The block is gone, so the box now cites the software itself, "Team
  T-Rex. (2026). TRexSelector: T-Rex Selector: High-Dimensional Variable Selection and FDR Control
  (Version 1.0.1) [Computer software]", and the article leads the list of references with the other
  method papers. The file also names the release date and the project website. The version stays the
  one of the C++ library and the Python package, whose release tag is `v<version>`, while the R package
  keeps its own version in DESCRIPTION and `citation("TRexSelector")` answers with the package entry.
- The long title reads "High-Dimensional Variable Selection and FDR Control" everywhere now, without
  the ampersand: in CITATION.cff, in the Title field of DESCRIPTION, and in the package entry of
  `inst/CITATION`, which `tools/references/make_inst_citation.py` writes.
- Regenerating `inst/CITATION` from the bibliography also brought the DOIs that `references.bib` gained
  for six conference papers into the R entries, and the same six references of CITATION.cff carry
  them now. Every method paper with a DOI names it in both files.

#### The CRAN links take the canonical form

- win-builder's incoming check of the 2.0.1 tarball (R-release, Status 1 NOTE) listed the link to the
  reference manual PDF in the vignettes' left pane and overview as a CRAN URL not in canonical form.
  The two links now read `https://CRAN.R-project.org/package=TRexSelector/TRexSelector.pdf`, which CRAN
  redirects to the PDF, and the Python and C++ landing pages link the R overview vignette through
  `package=TRexSelector/vignettes/` the same way. The other parts of that NOTE are the two days since
  2.0.0, the temporary maintainer of the uploaded copy, and 404s for AUTHORS.md, OPENMP.md and
  PUBLICATIONS.md, which exist on GitHub only after the push. Tests and the fourteen vignettes passed
  on win-builder, and the install log shows the OpenMP flag on every compile line under GCC 14.3.

#### The four READMEs end with Citing and Bibliography

- The root README folds its References and Acknowledgements sections into one "Bibliography" below
  "Citing", the word the guides use for the literature list: first the papers behind the opening story
  and the variants, then the software the C++ core builds on (Eigen, Boost, cereal, OpenMP), both
  rendered from `references.bib` by `tools/references/render_references.py`, which now keeps a
  corporate author written in braces as written instead of reducing it to initials. The R, Python and
  C++ READMEs get the same pair in place of their Acknowledgements (the C++ README had its Eigen quote
  under Dependencies): Citing with the route of that package, `citation()` or CITATION.cff, and
  Bibliography with the three core papers and the package's own stack, Rcpp, RcppEigen, BH, Rcereal
  and R6 for R, pybind11 and NumPy for Python, Boost, cereal and OpenMP for C++, Eigen on all. The
  Links of the R and Python READMEs point at PUBLICATIONS.md instead of the former References anchor,
  and the R README is knit.

#### The method pages link the demos of the Examples repository

- Pages 3 to 7 and 9 to 11 of the three guides end with an "Examples" section before the bibliography:
  the TRexSelector_Examples repository holds runnable demos and Monte Carlo studies of the page's
  method, with their results and a README per demo, and the section links the demo folders of the
  three surfaces on the main branch of that repository (the selectors under
  `trex_selector_methods/ad/`, the T-solvers under `tsolvers/ad/`, the ML methods and the memory
  mapping). So the guides stay the short walk-through and the comprehensive studies live where they
  run. Pages 2, 8, 12 and 13 have no demo folder yet and keep no section. The search index follows
  (114 headings).

#### A publications page, the software the packages build on, and the documentation toolchain

- `PUBLICATIONS.md` at the repository root lists every paper of the method family, journal articles,
  conference papers, theses and preprints, newest first. `tools/bib_to_publications.py` writes it from
  the "T-Rex framework" section of `references.bib`, so the bibliography stays the single source, and
  `--check` reports a stale page. The section gains the three papers of the library folder it lacked,
  the neighborhood screening paper for Gaussian graphical models (EUSIPCO 2024), the doctoral thesis
  behind the framework (TUprints DOI) and the dummy-controlled graph learning paper (EUSIPCO 2026, no
  DOI yet), fourteen in all, and a second part lists the three papers that carry the framework to
  complex-valued data (the ICASSP 2025 and EUSIPCO 2025 papers with their DOIs, the EUSIPCO 2026 radar
  paper without one yet), which the bibliography keeps in a section of their own. A vignette would
  carry such a page only with a CRAN release, the repository file updates with every paper. The three
  landing pages link it under Reference, as do the R pane and the root README.
- The getting-started pages cite the software the packages build on at the end of their installation
  section: Rcpp, RcppEigen, BH, Rcereal and R6 on the R page, NumPy and pybind11 on the Python page,
  Eigen, Boost with Boost.Interprocess, cereal and OpenMP on the C++ page. The landing pages cite the
  documentation toolchain, knitr, rmarkdown and ggplot2, Sphinx, MyST-NB and matplotlib, Doxygen and
  matplotlib, and the R overview ends with a bibliography like every other page. The R package entries
  come from `citation()` of the installed packages, matplotlib from Crossref, the rest are software
  entries with their home pages. Both copies of `references.bib` carry the sixteen new entries, and
  LinkingTo, Imports and Suggests of the R package are alphabetical.

#### The three surfaces agree on the landing page and on pages 1 and 2

- A comparison tool (`notes/handover_2026-11-07/tools/compare_surfaces.py`) strips a page to its prose,
  normalizes math, citations, links and headings, and diffs the Python and the C++ page against the R
  vignette sentence by sentence. It showed four drifts, now closed: the Python and C++ getting-started
  pages point at the T-Rex selector page for the seed advice, carry the "Page" column of the selector
  table, and say that the T-solvers page describes the families, and the three landing pages open with
  the same three sentences (the package or library and its relation to the others, the code that runs
  at build time with every shown output coming from it, the reference describing every class and
  function) followed by "The pages cite the literature". What remains differs by surface on purpose:
  installation, the shipped data set of R against the drawn one, R6 fields against attributes and
  getters, the registry links, and "Indices are 0-based" on the Python and C++ pages. The paragraph on
  the three result matrices, with its three-line code, joins the Python and C++ getting-started pages
  (a new `matrices` section of the C++ example), and the three landing pages quote the preprint on
  virtual dummies by Koka, Machkour, Palomar and Muma below the two journal articles.

#### The dimensionality pages after the review

- The "Where to go next" section is gone on all three surfaces, since the left pane and the landing
  page hold the map, and no other page had one. The regime map reaches p = 1e8, so the title of the
  highest regime, now broken as "Highest" and "dimensionality", sits inside its region with room to
  spare. The boundary labels run along their lines with the on-screen slope computed after the
  layout (rotating text in data coordinates misleads on logarithmic axes, since the offset is linear),
  "p = 1000 n" below the dashed line and left of the title, and the block of the high regime moved
  up and left, clear of the dashed line. The sentence on false discoveries cites the essays of the
  library for the laboratory (Ioannidis 2005, MacArthur 2012, Uffelmann et al. 2021, Tandy-Connor et
  al. 2018, all read from the local PDFs and verified at Crossref) and Harvey, Liu and Zhu 2016 for the
  investment team. The four essays join the application references of `references.bib`, and the
  vignette copy gains that section with the finance entry. The FDR paragraph says "multiple hypothesis
  testing", cites Benjamini's 2010 review of the rate's origins, Holm 1979 for the family-wise error
  rate (a local PDF, the 1979 volume carries no DOI, so the stable JSTOR link stands in), and the
  low-dimensional section cites Benjamini and Yekutieli 2001 for the dependence conditions of the
  Benjamini–Hochberg procedure, all three entries new in both copies of the bibliography. The high and
  the highest regime are three sentences each: the solvers select without controlling the FDR because
  their stopping rules are tuned for prediction error, the T-Rex selector wraps them and supplies the
  control they lack, and for strongly dependent variables T-Rex+DA restores the exchangeability its
  guarantee rests on; the mechanics of dummies and calibration stay on page 3. The three regime
  sections are "Low dimensionality", "High dimensionality" and "Highest dimensionality", as in the map.
  The R stylesheet justifies the landing page's opening paragraphs and quote, which stand above its
  first section. The page is "Data
  dimensionality and FDR control" (short title "Dimensionality and FDR" in the panes), the title of
  the low regime moved 15 percent of the plot width to the right, the high regime's 10 percent, the
  biobank marker sits on the boundary of the high and the highest regime at p = 8e7 and n = 8e4, the
  scale of the UK Biobank with millions of variants and about a hundred thousand participants, and
  every axis title of the figures on the three surfaces starts with a
  capital letter.

#### The getting-started pages after the review

- On all three surfaces the first paragraph follows Section II of the EUSIPCO 2026 paper in four
  sentences without equations: the inputs and the random experiments in which the real variables compete
  with computer-generated dummies that act as flagged nulls, the forward selection stopped at the T-th
  dummy and the vote, the conservative estimate of the false discoveries and the calibration over
  dummies, stopping time and voting level with its finite-sample guarantee for a broad class of solvers.
  "Linear" is gone from the opening sentence, and the paragraph states the scope instead: the selector
  applies to low- and high-dimensional designs and is tailored to the high-dimensional problem, the
  scheme is not tied to the linear model and scales to millions of variables, while the library
  currently covers the supervised linear model with a response vector and a design matrix. The name is
  written out first, "Terminating-Random Experiments (T-Rex) selector", hyphenated as in the papers,
  on page 1 and the landing pages. The sentence on the predecessor links the last release before the
  rewrite, version 1.0.0 in the CRAN archive on the R page and version 0.6.18 on PyPI on the Python
  page. The selector table says "Independent or modestly dependent variables", since the plain selector
  holds up to an autocorrelation of about 0.7 in an AR(1) design. The
  ruler exempts Doxygen `\image` lines, whose caption stays on the command line, and the checker runs
  the same ruler over the guides, which are untracked until their commit and invisible to the ruler.
  "The package currently has five groups of tools",
  the memory-mapped bullet says that the algorithms are agnostic to the data representation and
  process designs larger than the random-access memory (RAM) out of core, and the utilities bullet names
  the selection metrics, normalizers, dummy distributions and threading functions in words. The table
  section is "T-Rex variants of the library" with "Screen-T-Rex" as the page of the screening rows, and
  the "Map of the pages" and "Links" sections are gone, since the landing page holds both and the left
  pane the map. The R
  page states "R (>= 4.3)", and the registry sentence of the R and Python pages carries a bracketed
  "[package page]" link after "(CRAN)" and "(PyPI)", so the sentence names the registry and the bracket
  leads to the package. The R stylesheet gives the section headings room above them (h1 44 px, h2 32
  px, h3 26 px). The three stylesheets justify the paragraphs and list items of the page content with
  automatic hyphenation (the R navigation script sets `lang="en"` on the page, which html_vignette
  omits, so the hyphenator has a language). The search index is rebuilt (107 headings, all anchors
  verified by the checker).

#### Every page spells out its abbreviations

- Each page of the three guides stands alone, so an abbreviation is written out at its first use on
  that page. A mechanical pass over the sources (headings excepted, names such as T-LARS, R6 or the
  solver classes accepted) found the gaps and the pages close them: "dependency-aware variant T-Rex+DA"
  on page 2, the signal-to-noise ratio (SNR) and the target FDR (tFDR) named before the table of page 3
  (and "signal-to-noise" hyphenated), the false discovery rate and proportion on pages 4, 6, 7 and 8 of
  the R vignettes and page 8 of the other two guides, the singular value decomposition and "sparse
  principal component selector" on page 12. "L2 norm" stays as notation, and "the ML regressions" on
  page 13 stays, since the first paragraph of the ML methods page introduces the term. The checker
  (`notes/handover_2026-11-07/tools/check_vignettes.py`) also verifies links, anchors, images,
  bibliographies and citations of the rendered R pages.

#### DOIs in every bibliography, an OpenMP page, and the regime map with the rule p = 1000 n

- Twenty entries of `references.bib` gain their DOI, each resolved at Crossref and matched by title
  (the six conference papers of the method family, LARS, the lasso and its dual, the elastic net, the
  bridge, ridge, OMP, gradient pursuits, SLINK, Lance and Williams, SimHash, LSH, sparse projections,
  graph kernels). Fu's title reads "Penalized Regressions" as published. Seven entries have no DOI to
  find (JMLR, PMLR, Soviet Math. Dokl., the two French papers, the AFS article, EUSIPCO 2026). The R
  and Python bibliographies printed DOIs already. Doxygen renders its citation list with its own
  BibTeX style, which prints neither DOI nor URL, so `build_docs.sh` runs `tools/add_doi_links.py`
  after Doxygen, which appends the DOI (or the URL) of every entry from `references.bib`.
- Doxygen 1.18.0 as released dies at random with a bus error in `commentscanYYlex`, one run in three
  on this guide. For a command without braces, `commentscan.l` tests `idx > 1` on the `npos` result of
  `find('{')` and reads `yytext[-2]`, two bytes before the scanner buffer. Every Markdown page starts
  with the generated `@page` command at the first byte of a fresh buffer, so the read happens on every
  run and is fatal when malloc places the buffer at the first byte of a region behind reserved address
  space, hence the fault addresses ending in `fffffe`. Upstream fixed it for 1.19.0 (commit 26e9087,
  two weeks after the release, while issue #12326 had been closed as a Homebrew problem).
  `cpp/docs/tools/doxygen-1.18.0-commentscan-npos.patch` holds that one-line fix, the local Doxygen
  is rebuilt with it through a Homebrew tap, and `build_docs.sh` runs Doxygen once instead of retrying.
- `OPENMP.md` at the repository root says how each package gets OpenMP on Windows, Linux and macOS,
  how to check, and where R's rules are written. The Parallelism vignette cites R Installation and
  Administration, Writing R Extensions, CRAN's macOS OpenMP page and that page, so its bibliography
  carries the sources, and the left pane's Reference block and the overview link the page. The
  no-copies pages cite the bindings their contract rests on: Rcpp and RcppEigen on the R page, NumPy
  and pybind11 on the Python page, Eigen and Boost.Interprocess on all three.
- The regime map draws the dashed boundary at p = 1000 n instead of p = 100 n, so the band of high
  dimensionality holds its title clear of the diagonal and the third title stays inside the frame, and
  the three dimensionality pages state the rule accordingly. The left pane of the R vignettes shows its
  entries in the text colour with the current page in teal, as the C++ tree does.

#### The C++ tree reads like the other panes, the regime map breathes, memory mapping credits its roots

- The C++ navigation tree shows the pages with the short titles of the R pane and the Python
  sidebar, hides the section entries under them, and draws the rule before the bibliography, all set
  by the navigation script on the tree that Doxygen builds after the page loads. "Screening" reads
  "Screen-T-Rex" in the page lists of the three guides.
- The regime map names its regimes "Low, High and Highest dimensionality", keeps more room between
  the third title and its keywords, and writes "financial factors" above its marker instead of across
  the boundary. The script draws it into the three figure folders.
- The memory-mapping pages credit Boost.Interprocess, through which the library maps a file, and the
  R page the bigmemory package, on whose `big.matrix` objects the first Big T-Rex was written. A new
  diagram (`tools/figures/memory_agnostic.py`) shows on all three pages that a design in memory and a
  design in a file reach the same implementation through one mapped view. `references.bib` and its
  copy in the vignettes gain the two entries.

#### Framed figures with boxed legends, a search box for the R vignettes, one navigation standard

- The figures of the three guides are fully framed (the matplotlib style turns the top and right
  spines back on, with a 5% margin at the ends of the axes), the legends sit in white boxes, and a
  legend shared by the panels of a figure stands outside them at the right. The TPR panel of the FDR
  study keeps a margin above 1, so its line is no longer cut by the frame.
- The top bar of the R vignettes carries a search box over the titles and headings of the fourteen
  pages. The index lives in `vignette_nav.html` between two marker lines, written by the new
  `tools/build_vignette_search_index.R` from the vignette sources with pandoc's rule for heading
  anchors, so every hit links to its section. Headings only, which keeps the index at a few kilobytes
  per page. NEWS names the box.
- The current page is marked the way the C++ guide does on all three surfaces, teal, bold and a bar
  at the left, without a background. Page entries of the sidebars carry short titles everywhere (the
  Python toctree gets explicit short titles as the R pane has them), and long section entries wrap
  instead of ending in an ellipsis in the C++ tree. The C++ title block gets more room, so the search
  box no longer touches the first tree entry.
- `AUTHORS.md` lists the members with their contact and the roles by package, which differ: for the
  R package Jasin Machkour is the package and IP owner, Fabian Scheidt the main contributor, Simon
  Tien a past contributor; for the Python package Arnau Vilella Pique and Fabian Scheidt are the
  owners, Arnau Vilella Pique proposed the 0.x versions and Fabian Scheidt is the main contributor
  and owner from 1.0.0 on; for the C++ library Fabian Scheidt is the IP owner, package owner and sole
  contributor so far. Daniel P. Palomar and Michael Muma are IP owners of all three.

#### Boxed, sharp and legended figures, and a rule in the sidebars

- The ggplot2 figures of the R pages use theme_bw, so the panels are boxed, and the vignettes render
  their figures at twice the resolution (fig.retina = 2), so the text is sharp on high-resolution
  screens. Every figure of the three guides carries a legend: the two kinds of variables and the
  voting threshold on page 3, the trial mean and the target line in the FDR study, the true support
  and the other entries of the loadings on page 7, the dummy inclusions on page 9 and the CV curve on
  page 10. The sidebars of the Python and the C++ guide draw a rule between the pages of the guide
  and the look-ups, as the left pane of the R vignettes does.

#### The remaining figures follow the pipeline and the guides say Bibliography

- The R pages 3, 7 and 10 draw their figures with ggplot2 like page 9 (the relative occurrences with
  the voting threshold, the FDR and TPR study, the two sparse loading vectors, the ridge CV curve with
  the two choices), so base graphics are gone from the vignettes. The C++ examples of the same pages
  write their figure data into `examples/output/`, and `make_figures.py` draws the four figures with
  the style of the Python guide, so the C++ pages 3, 7 and 10 show what the R and Python pages show.
  The literature list is called "Bibliography" on all three surfaces, in the closing section of the
  thirteen vignettes, in the title of the Python bibliography page and in Doxygen's citation list,
  while "Reference" stays the word for the classes and functions. The READMEs keep their "References"
  headings.

#### The T-solvers page draws the terminated path, the first figure of a pipeline for the three guides

- Page 9 of the three guides shows the coefficient paths of one warm-started T-LARS run: a snapshot
  at T_stop = 1 and the continuation to T_stop = 3 side by side, true predictors in teal, other
  predictors grey, dummies red and dashed, a dotted line at every dummy inclusion and the entering
  variable over each step, after the Part 5 figure of the Examples' T-LARS demo. The R page draws
  with ggplot2 (new in Suggests), the Python page with matplotlib under `docs/guide/matplotlibrc`,
  which gives every figure of the guide one style (brand colour cycle, no top and right spines, a
  light grid, constrained layout, 120 dpi), and the C++ example writes the two snapshots into
  `examples/output/`, from which `cpp/docs/figures/make_figures.py` draws the PNG with the same style.
  `build_docs.sh` runs the script when a Python with matplotlib is found (`TREX_DOCS_PYTHON`, default
  `python3`) and keeps the committed PNG otherwise. The figures of the Python pages 3 and 10 take the
  cycle colours instead of hard-coded red and grey, and the ridge plot gets a legend. The dark block
  of the R stylesheet addresses the code tokens as descendants of the code element, since pandoc wraps
  every line in a span, so the earlier token colours never applied and the dark pages showed pandoc's
  light palette; the dark tokens now use the palette furo uses. The brand in the C++ top bar is white
  again (doxygen-awesome colours links with !important).

#### The three guides share the running bar, centered page numbers and neutral headings

- The R top bar with the brand, the guide's name and "Page n of 13" runs over the Python and C++
  guides too, built by their navigation scripts, with the sidebars and the content starting below it
  (narrow screens keep the themes' own headers). The position "n / 13" of every pager sits in the
  center between the previous and next links on all three surfaces, and the bars' position reads in
  the brand's teal. The R headings drop the teal and use the text colour like the other two guides.
  The left pane of the R vignettes names its blocks "User guide" and "Reference", the latter with the
  reference manual on CRAN, the help pages of the installed package (left out when the page is served
  from CRAN) and the sources on GitHub, and the overview's Reference section lists the same. The C++
  main page writes its three section headings as HTML, so Doxygen's tree no longer lists them as
  pages next to the guide pages. The Python landing page is titled "The trexselector Python package"
  like the R overview and the C++ main page, and the guides' names in the bars read "R package guide",
  "Python package guide" and "C++ library guide".

#### The landing pages cite the dependent-variables paper with its DOI

- The C++ main page gave the article number and DOI of "High-dimensional false discovery rate control
  for dependent variables" as 109982, which resolves to an unrelated paper, and the R overview and the
  Python landing page had taken the line over. All three say 109990 now, as `references.bib`, the
  DESCRIPTION, the CITATION file, the READMEs and the rendered reference blocks do. Every DOI in the
  tree (nineteen, all from `references.bib`) was resolved at Crossref and matches its title, and the
  arXiv identifier of the virtual-dummies paper matches too. The only other DOI-shaped string is the
  example inside a comment of the vendored IEEE citation style.

#### AUTHORS.md names Team T-Rex

- `AUTHORS.md` at the repository root says who Team T-Rex is: the members with their roles as the
  package metadata states them (the R DESCRIPTION, the Python pyproject) and their e-mail addresses,
  the contributor to the R package, and the contact points, the discussions page of the GitHub
  organization, the issue tracker, the organization and the website. The Links of the three landing
  pages and of the READMEs point to it, and the Python landing page gains the two main articles and
  the Links block that the R overview and the C++ main page carry.

#### The three user guides open with an overview and number their pages

- The R vignettes gain an overview, `TRexSelector.Rmd`, which `vignette("TRexSelector")` opens: the
  package in one paragraph, the two main articles, the numbered list of the thirteen pages, the
  reference pointers and the links, as the index pages of the Python and C++ guides have them. The
  navigation header links the overview from the brand of the top bar, lists it above the pages in the
  left pane and as the previous link of page 1, and the overview's own pager leads to page 1. The C++
  pager gets the same previous link to the main page and a next link on the main page. The Python
  guide numbers its toctree, so the sidebar and the previous/next links carry the page numbers 1 to
  13, a script puts the position "n / 13" between the two links as the other two guides show it, the
  heading stays without a number, and the bibliography moves to the Reference group.
  The vignette stylesheet gains a block for a dark system appearance with the palette of the C++
  guide's dark mode, so the R pages follow the reader's setting as the Python and C++ guides do (the
  plots keep their white boxes). `_pkgdown.yml` lists the overview and the current numbering (it
  still had twelve pages in the old order), and the READMEs of the two guides, the Python README and
  the repository README count thirteen pages. The copyright line of the three guides carries the
  year, "Copyright © 2026 Team T-Rex", and the notice at the head of the three LICENSE files follows
  the form of the GPL's own
  appendix, "Copyright (C) 2026 Team T-Rex". NEWS names the overview.

### 2026-11-07

#### A vignette on FDR control and dimensionality opens the R series

- The new vignette `v02-dimensionality.Rmd` follows the getting-started vignette. It states the variable
  selection problem, defines the FDR and the TPR with Benjamini and Hochberg as the source, walks
  through the three regimes (low-dimensional with n at least p, high-dimensional with p above n,
  highest-dimensional with p far above n) and what each allows, shows them in one map of the (p, n)
  plane with the diagonal p = n and the line p = 100 n, and runs the selector in a ten-trial study per
  regime (n = 100, p = 50, 200 and 1,000): the FDR stays below the target in every regime while the TPR
  falls with p. The former vignettes 02 to 12 are 03 to 13, the navigation list, the README's list and
  the map of the first vignette follow, and NEWS names the vignette. The seeded dummy strategy was
  tried for the third regime and taken out again, since it costs four to nine times the standard
  strategy per run at this size on all three surfaces (3.6 to 3.8 s against 0.4 to 0.85 s), a
  performance item for the library.

#### The bibliography gains Benjamini and Hochberg 1995 and a script draws the regime map

- `references.bib` and its copy in the R vignettes gain `benjamini1995fdr`, the 1995 paper that
  introduced the false discovery rate, with the fields from the Crossref record. The map of the three
  regimes that the new dimensionality page shows in all three guides is drawn by
  `tools/figures/dimensionality_map.py` with matplotlib in the package colours, one hue from light to
  dark for the regimes, the boundaries p = n and p = 100 n, and three typical settings as markers.

#### The vignettes end with the copyright line

- The navigation script of the vignettes appends "Copyright © Team T-Rex" under the previous/next links of
  every page, styled like the pager, so the R vignettes close the way the Python and C++ guides do. NEWS
  mentions the line.

#### The READMEs quote the Eigen acknowledgement and the story names both regimes

- The Eigen citation of the Acknowledgements section stands in a block quote in the four READMEs
  (repository, C++, Python, R, the R Markdown knit), as the papers do, so the sentence about the library
  and its dependencies reads on its own. The "Short Story" of the repository README says that the T-Rex
  selector selects variables in low- and high-dimensional settings alike and is tailored to the
  high-dimensional case, where the number of variables exceeds the number of observations.

#### The C++ user guide: thirteen Doxygen pages with compiled examples

- `cpp/docs/` holds the user guide of the C++ library with the content of the R vignettes and the Python
  guide, page for page: getting started, FDR control and dimensionality, the T-Rex selector, T-Rex+DA,
  T-Rex GVS, screening, T-Rex SPCA, T-Rex Tikhonov, the T-solvers, the ML methods, memory mapping,
  working without copies and parallelism. The code on a page comes from an example program under
  `examples/`, which CMake compiles
  against the installed library and runs at build time (`build_docs.sh`), with the output of every
  documented section captured into a text file (`doc_output.hpp`) and shown under the code through the
  `\output` alias, so every output on a page is the output of the code above it. Doxygen 1.18 renders
  the pages as subpages of the main page, the master bibliography through `\cite`, MathJax formulas, the
  two figures, and the API reference of all headers with class diagrams (640 HTML pages, no warning),
  in the doxygen-awesome theme (vendored under `vendor/`, MIT) with the package colours in `custom.css`.
  The version in the header comes from the library's CMake project, the footer template adds
  "Copyright © Team T-Rex" to every page, and a small script (`pages_nav.js`) appends previous/next
  links with the position in the guide to every page, since Doxygen has none for pages. The tree's
  synchronisation toggle is hidden, it was mistaken for a page navigation. The vendored theme is exempt
  from the line ruler as a third-party file. The guide depends on the headers' comments, see the entry
  below on their parameter documentation.

#### The Python user guide: thirteen executed MyST-NB pages under Sphinx

- `Python/trexselector/docs/` holds the user guide of the Python package: the thirteen R vignettes ported
  one to one as MyST notebooks in Markdown form, whose cells Sphinx executes at build time
  (`nb_execution_raise_on_error`, two threads, data generated with seeds, files in temporary folders),
  the API reference in four pages from the docstrings (selectors, T-solvers, ML methods, utilities,
  with `conf.py` hooks that shorten the pybind11 signatures and join the reference lists of the
  docstrings), a site-wide References page from the master bibliography (`sphinxcontrib-bibtex`,
  per-page bibliographies clash on shared keys), and the furo theme in the package colours. The landing
  page links the C++ library, the R package on CRAN and its vignettes, the footer names Team T-Rex. The
  toolchain is pinned in `requirements.txt`, the full build with the execution of all pages takes about
  25 s.

#### The header comments document the current signatures

- Doxygen over `cpp/src` reported 232 warning lines, almost all `@param` entries of the T-solver
  constructors that still described the positional parameters from before the `SolverOptions` struct
  (normalize, intercept, verbose, scaling_mode), plus incomplete parameter lists in the SD family, the
  clustering dispatcher, the elastic-net cross-validation, the data generators and the normalizer, a
  few `#` and `<` sequences Doxygen read as link requests, two `@file` names that did not match their
  files, and two `@enum` lines for enumerators that are not enums. All 45 headers are corrected in
  their comments only (no code line changed), Doxygen reports no warning now, and the vendored copy of
  the R package is re-synced (vendor check OK).

#### The license headers and the citations name Team T-Rex

- The GPL headers of the repository, the C++ library and the Python package named a research group
  with a year as the copyright holder, and the package citations (`inst/CITATION` of the R package and
  `CITATION.cff`) named a "TRexSelector Team". All of them say Team T-Rex now, the name of the group of
  authors across the institutions, without a year that would need updating, and so does the CPack
  vendor of the C++ build. The citation generator `tools/references/make_inst_citation.py` writes the
  new name, and the R package's `LICENSE.md` has no holder line, so it is unchanged.

#### The Python README tables the dummy strategies and takes its badge from shields.io

- The dummy strategies of the L-loop are a table in the Selectors section, as in the C++ README (the six
  strategies with their dummies and storage), after a sentence that introduces K, L and p. The PyPI
  badge comes from shields.io and links to the project page on PyPI, since the badge.fury.io image did
  not render on GitHub and left its alternative text "PyPI version" in the page.

#### The R README tables the dummy strategies and carries the CRAN badge

- The dummy strategies of the L-loop are a table in the Selectors section, as in the C++ README (the six
  strategies with their dummies and storage), after a sentence that introduces K, L and p, and a CRAN
  version badge from r-pkg.org under the title links to the package page on CRAN, as the Python README's
  badge does for PyPI. README.md is knit from README.Rmd.

#### The repository README names every selector and fences the license

- The "Implemented Variants" table of the repository README named `TRexSPCA` for the class every
  surface calls `TRexSPCASelector` and lacked `TRexTikhonovSelector`. Both rows are right now, and
  the GPL paragraph sits in a text fence, as in the three package READMEs.

#### The C++ README describes the library

- The C++ README kept its developer sections (dependencies, building, installing and consuming) and
  gains the opening of the other READMEs, the one-line summary, a lead paragraph and the two main
  journal articles in a block quote, with the repository's references section for the rest. The
  install-and-consume section follows the build section now, so the build flow is contiguous, and a
  new section "What the Library Provides" lists the augmented-dummy selectors with their control
  structs, names the virtual-dummy family with its paper and the sparse-dummy family as future work,
  the twenty T-solvers in four families, the ML methods and the utilities by source directory. The
  dummy strategy and thread sections stay in full, as the reference the bindings rely on, a semicolon
  leaves the thread section, and the GPL paragraph sits in a text fence.

#### The Python README describes the package

- The README of the Python package, the long description on PyPI, opened with the field labels of
  DESCRIPTION as body text, named the current version in prose, attached the OpenMP facts to the source
  build although every wheel bundles the OpenMP runtime of its platform, copied the dummy strategy and
  thread sections of the C++ README verbatim, pointed to "the R vignette page 2" for documentation and
  had no overview of the package. It follows the R README now: the title "trexselector — Python
  Package", the lead paragraph with the two main journal articles in a block quote, installation bullets
  (wheels for three platforms and Python 3.10 to 3.15 with the bundled OpenMP runtime, the source build
  with the toolchain's OpenMP and Homebrew's LLVM on macOS, `main` as the released branch, the
  single-threaded and the development install), the quick start, an overview of the seven selectors
  with their control classes and the dummy strategy, the twenty T-solvers in the four submodules of
  `trexselector.tsolvers.ad`, the ML methods, the utilities and the thread options, a documentation
  section (docstrings, stub files, the Examples repository, the R vignettes), the links (website,
  repository, Examples, references, CITATION.cff, issues) and the GPL paragraph in a text fence.

#### The vignettes share a navigation header

- The `css` option of `html_vignette` replaces rmarkdown's whole default stylesheet, and the package's
  stylesheet held two heading colours, so code blocks, tables and the table of contents of the twelve
  vignettes were unstyled. The stylesheet takes rmarkdown's default as its base and adds the package
  colours, shaded and bordered code blocks as in rendered Markdown, a table of contents that stays on
  the left on wide screens and follows the scroll, and the styles of a shared header. That header,
  `vignette_nav.html`, is included before the body of every page and carries a dark top bar with the
  page position, the list of the twelve pages under the table of contents with the current one marked,
  and previous/next links at the end of the page, all from one page list, so a new vignette is one list
  entry. The format stays `html_vignette`: the `html_document` format of the 1.x vignette embeds
  Bootstrap and weighs 1.2 MB per page, while the twelve pages weigh 995 KB together, 108 KB more than
  before, and build in 15 s.

#### The R README describes the package

- The README of the R package opened with the field labels of DESCRIPTION (`Title`, `Description`,
  `Papers`, `Note`) as body text, carried the quick start as a level-1 heading with the other sections
  below it, and copied the dummy strategy and thread sections of the C++ README verbatim without any
  overview of what the package contains. It is titled like the C++ README now ("TRexSelector — R
  Package") and opens with a lead paragraph and the two main journal articles in a block quote, with
  the repository's references section for the rest. The installation facts are bullets that say where
  OpenMP is available (the Windows binary, the Linux build, a macOS build from source with Homebrew's
  libomp, for which the commands follow, while CRAN's macOS binary runs on one thread), and the
  GitHub passage states that `main` carries the released version and `dev_beyond` the development.
  The quick start is a level-2 section, and a new section lists the seven selectors with their
  control functions and the dummy strategy, the twenty T-solvers in their four families, the ML
  methods, the utilities and the thread options, with pointers to vignettes 2 and 12. The vignette
  list names all twelve, the links carry the project website, the repository, the Examples repository,
  the references section and the issues, the vignette link is absolute (CRAN renders the README outside
  the repository), and the GPL paragraph sits in a text fence. The getting-started vignette carries the
  same branch and OpenMP statements, names the utilities as the fifth group of tools and ends with the
  same links, and a table cell of the T-solvers vignette loses its semicolon. NEWS.md and
  cran-comments.md describe the reorganised README.

#### The submission comments carry the win-builder results of 2.0.1

- `cran-comments.md` lists win-builder on R-release 4.6.2 and on R-devel r90845 among the test
  environments of 2.0.1, both with the incoming-feasibility NOTE alone, which names the one day since
  the last update, and nothing else; the R-devel instance, which returned no result on 2.0.0, answered
  this time.

#### The Python package is 1.0.1

- The 1.0.0 source distribution on PyPI carries the sources before the ranges fix, so a build from it
  fails with Apple clang 14 as the CRAN builders did, while the wheels, built with newer compilers,
  are unaffected. The Python package follows into the patch release 1.0.1: pyproject.toml carries
  the version, and the GitHub release v1.0.1 publishes the wheels and the fixed sdist through the
  existing workflow.

#### The C++ SDK is 1.0.1

- The ranges fix changes the sources every package ships, so the C++ SDK follows the R package into
  a patch release: the CMake project version is 1.0.1, which `find_package(TRexSelector 1.0)` still
  accepts under the SameMajorVersion rule, and CITATION.cff names 1.0.1 as the version of the
  library and the Python package. HISTORY opens the release block above these entries, and the
  1.0.0 block records its release dates.

#### The sources compile without warnings of their own

- CRAN's install logs of 2.0.0 and a local build without OpenMP under `-Wall -Wextra` listed the
  warnings the project's own sources produce: the flag `do_parallel` of the three experiment loops
  is unused when the OpenMP pragma that reads it is compiled out; the Tikhonov selector built its
  group-centering triplets from `Eigen::Index` values, which MSVC narrows to the `int` StorageIndex
  with C4244; three loops of the R bindings compared signed and unsigned sizes; the VD and SD
  selectors take a thread count their sequential build does not use; and VD_Base listed its
  generator before the data views it is declared after. Each site carries the attribute, the cast
  or the order the compiler asked for, with no change in behavior, and the vendored copy of the R
  package follows. The remaining warnings in those logs come from RcppEigen's headers.

#### The configure script reads R's OpenMP flags from Makeconf

- On R 4.6 and R-devel, `R CMD config SHLIB_OPENMP_CXXFLAGS` answers "no information for variable"
  although Makeconf defines it, and the first step of the R package's configure relied on that query,
  so every Linux build on those versions compiled sequentially: CRAN's Fedora builds of 2.0.0 and the
  rocker R-devel container both report "checking for R's OpenMP flags... none", while R 4.3.3 still
  served the value. The configure script reads SHLIB_OPENMP_CXXFLAGS from `${R_HOME}/etc${R_ARCH}/Makeconf`
  and, when it is set, writes the make variable `$(SHLIB_OPENMP_CXXFLAGS)` itself into Makevars, the
  form Writing R Extensions asks for, as Makevars.win already does. Where R has no OpenMP flags, CRAN's
  R on macOS, the steps for Homebrew's omp.h with R's bundled libomp follow unchanged. The configure
  script carries the package version 2.0.1.

#### The R package is 2.0.1

- The ranges fix reaches CRAN as a patch release, since CRAN takes no second upload of a version
  it holds. DESCRIPTION carries 2.0.1, NEWS.md describes the release, inst/CITATION names the
  version, and cran-comments.md states the reason for the update, the test environments, with the
  clang 14 and libc++ 14 container as the closest match to the failing builders, and the check
  results.

#### The solvers compile without the ranges library

- CRAN's daily checks of TRexSelector 2.0.0 reported "Installation failed" on three macOS flavors
  (r-release x86_64, r-oldrel arm64 and x86_64), whose builders run Apple clang 14.0.3 with the
  macOS 11.3 SDK. That compiler accepts `-std=gnu++20` but its standard library has no ranges
  algorithms, so `std::ranges::find` in the column preprocessing and in the inactive-set
  initialization and `std::ranges::sort` of the dropped indices failed with "no member named
  'ranges' in namespace 'std'". The arm64 release builder, on Apple clang 17, passed. The three
  calls are `std::find` and `std::sort` over begin and end now, with identical results, and the
  vendored copy of the R package follows. The tree uses no other C++20 library feature that
  Apple clang 14 lacks.

#### The getting-started vignette installs from CRAN first

- The installation passage of the getting-started vignette still said that CRAN carried the pure-R
  1.x release and sent the reader to GitHub until 2.0.0 was accepted. Like the README since the
  previous commit, it opens with `install.packages("TRexSelector")`, states that CRAN provides the
  Windows and macOS binaries while Linux and every source install compile the C++ backend, and
  presents the GitHub route as the development version, without a current version number.

#### The development versions follow the release

- With TRexSelector 2.0.0 on CRAN and trexselector 1.0.0 on PyPI, the sources carried the released
  version numbers, so an install from the repository called itself the released package. The R
  package is 2.0.0.9000 in DESCRIPTION with a "development version" heading at the top of
  NEWS.md, the R convention after a CRAN release, and the Python package is 1.0.1.dev0 in
  pyproject.toml. Both sort after the released versions and before the next release, whose
  commit sets the final numbers. The C++ SDK version, inst/CITATION and CITATION.cff keep the
  released numbers, since they name what is published.

#### The R README installs from CRAN first

- The installation section of the R package's README opened with the compiler requirement and
  the GitHub route, and closed with a note that CRAN still carried the pure-R 1.x release while
  the 2.0.0 submission was in progress. With 2.0.0 on CRAN the section opens with
  `install.packages("TRexSelector")`, states that CRAN provides the Windows and macOS binaries
  while Linux and every source install compile the C++ backend, and presents the GitHub route as
  the development version. The current version number stays out of the text, so the section
  needs no edit per release. README.md is knit from README.Rmd again, and the root README notes
  that the R package is distributed on CRAN.

## TRexSelector C++ 1.0.0 / R 2.0.0 / Python 1.0.0

Release candidate on `dev_beyond` (2026-09-24); the three packages carry
their own version numbers from here on: the C++ SDK 1.0.0 (CMake project
version, `find_package(TRexSelector 1.0)`), the R package TRexSelector
2.0.0, the Python package trexselector 1.0.0 (the names since 2026-11-04, see
that entry; TRexSelectorNeo before). Released: TRexSelector 2.0.0 on CRAN on 2026-11-06, the GitHub
release v1.0.0 and trexselector 1.0.0 on PyPI on 2026-11-07.

### Breaking changes since 2.0.0 (June 2026)

- L-loop strategies: `ONDEMAND` and `PERMUTATION_ONDEMAND` are `SEEDED` and
  `PERMUTATION_SEEDED` (the seed-derived, nothing-stored strategies); the old strings
  are rejected by `trex_control()` and the Python enum has no alias.
- `SolverTypeForTRex` was renumbered when the CD family and the Tikhonov solvers
  were added; serialized integer codes from before July are not portable.
- CD solver family renamed: `TCCD`, `TCENET`, `TCIENET` are `TCDLASSO`, `TCDENET`,
  `TCDIENET`; the general-Tikhonov mode of `TCIENET` was extracted into
  `TCDTIKNET`, which is the Tikhonov selector's default solver. Checkpoints written
  by the old classes are unreadable by the new ones (formats incompatible).
- The CD family localizes every dummy crossing with certificates by default
  (`cd_certified_localization = TRUE`); the pre-August probe bisection is the
  LEGACY fallback and opt-in.
- `TRexGVSSelector`, `gvs_type = "IEN"`: the default solver is the native pathwise
  `TIENET`; `TIENET_AUG` and `TCDIENET` are the alternatives.
- `TRexTikhonovSelector` defaults: cluster-aware dummies (`cluster_dummies = TRUE`)
  and FOLDED dummy coupling (`fold_dummy_coupling = TRUE`); the `PILOT_MAX` /
  `PILOT_KNEE` lambda_2 rules exist next to the CV tuners (default `CV_1SE_IEN_CCD`).
- The SDK headers install under `<prefix>/include/TRexSelector/` (manual include
  paths change; exported targets do not), see the 2026-09-24 entry.
- The C++ tree has one folder per dummy mechanism: `ad/` (augmented dummies, the
  classical family), `vd/` (virtual dummies), `sd/` (sparse dummies), in both
  `tsolvers/` and `trex_selector_methods/`, and the namespaces follow:
  `trex::tsolvers::ad::linear_model::lars_based::TLARS_Solver`,
  `trex::trex_selector_methods::ad::trex_core::TRexSelector`. Include paths and
  namespaces of every C++ user change; the R and Python surfaces do not. See the
  2026-09-24 entry.
- The selectors reject non-finite entries and constant columns of X (constant
  columns were silently unselectable before), see `ScalingMode::NONE` below.
- Every T-solver is constructed as `(X, D, y, [groups | K,] options)` with one
  options structure; the positional constructors and the per-solver R / Python
  keyword arguments are gone, see below.
- Floating-point classification is bit-based and the Release build no longer uses
  `-ffast-math`: results are IEEE 754 conformant; runs from fast-math builds are
  not bit-reproducible against these.
- The T-Rex selectors mark their centered design `precentered`: on a saturating
  design the solvers stop at n - 1 active variables (the rank of the centered
  design) instead of taking an n-th, numerically collinear step. T-solver
  checkpoints written before 2026-09-27 are unreadable (the base state and T-OLS
  gained fields). See the 2026-09-27 entry.
- T-NCGMP in its line-search variant (the default) stops by the T-MP rules (the
  row bound on the active atoms, 8 x min(max_actives, row bound) steps) instead of running without
  an active-set cap for 20 x (p + L) steps; past saturation its paths are shorter
  and equal T-MP's. The augmented EN wrappers count the intercept in their
  degrees of freedom for lambda2 > 0 (one more than before). See the 2026-09-27
  entry.
- `SolverOptions::tie_seed` defaults to 0 (C++, R `tsolver_options()`, Python
  `SolverOptions`): a solver without an explicit seed breaks exact ties
  reproducibly; a negative seed keeps the former std::random_device behavior. The
  T-Rex selectors are unchanged (seeded selectors derive per-experiment seeds,
  unseeded ones pass -1).
- `TIKOMP`, the Tikhonov-K orthogonal matching pursuit, is removed from the
  C++, R and Python surfaces before the release: the class and its
  `SolverTypeOMPBased` value, `SolverTypeForTRex::TIKOMP`, the R6 class
  `TIKOMP_Solver` and the `"TIKOMP"` solver name, the Python class and enum
  member. The `SolverTypeForTRex` enumerators after it (TGP to TAFS) shift
  down by one, and TIKOMP checkpoints are unreadable. See the 2026-10-26
  entry.
- A T-solver used directly runs its OpenMP regions serially by default
  (`SolverOptions::n_threads = 1`, a whole number of at least 1); before, the
  regions took every core OpenMP offered. `EigenSingleThreadGuard` in
  `tsolver_base.hpp` is `EigenThreadBudgetGuard(n_threads)`. See the
  2026-10-26 entry.
- The selectors run serially by default: the random experiments in sequence
  and every solver on one thread. `TRexControlParameter::max_outer_threads`
  and `max_inner_threads` are honoured as set (defaults 1 and 1, values below
  1 throw) where `autoConfigResources()` used to overwrite them with the core
  count; that method is gone, and so is the `EigenThreadScope` class of the
  experiment runner. In R, `trex_control(use_openmp = )` is
  `parallel_rnd_experiments` (the C++ and Python name), and the two thread
  options now reach the backend. `TRexSDOptions::n_threads` and
  `TRexVDOptions::n_threads` default to 1 instead of "auto" (0 is rejected).
  There is no "every core" value: whoever wants every core reads the count
  and passes it. See the 2026-10-27 entries.
- `LLoopStrategy::SEEDED` is the storage-free twin of `STANDARD` (fresh dummies
  at every L step, bit-identical to STANDARD for the same seed) instead of the
  storage-free twin of HCONCAT in the i.i.d. case. A seeded SEEDED run, and a
  seeded screening run with STANDARD or SEEDED, selects differently from before
  under the same law; unseeded runs are unaffected. See the 2026-10-27 entry.
- T-Stagewise takes fewer steps: a variable its NNLS reduction removes within a
  step is no candidate for that step's move, so the rounding-noise re-entries
  are gone and the path no longer depends on the build. Recorded step counts
  change; coefficients and supports below saturation do not. See the 2026-10-27
  entry.
- R: `MLRidgeCV$fit(num_folds = )` is `n_folds`. C++ `ridge_cv_svd::fit()` and
  Python `RidgeCV.fit()` default to `n_lambda = 100` instead of 1,000 (R's
  default, the glmnet convention). See the 2026-10-27 entry.
- R defaults aligned with C++ and Python: `trex_control()` defaults to
  `lloop_strategy = "STANDARD"` (was HCONCAT), leaves `tloop_stagnation_stop`
  to the C++ solver rule (TIENET and TIENET_AUG no longer stop by default) and
  sets `cd_lambda_rel_tol = 1e-6` (was 1e-5). C++: `TRexGVSSelector` resolves
  the default lambda_2 rule to CV_1SE_IEN_CCD on the IEN track, as the
  bindings did. R selections that relied on these defaults change. See the
  2026-10-27 entry.
- T-Stagewise stops when the support holds T dummies, frozen coefficients
  included; before, only the active dummies counted and the path ran on after a
  removal. Selections and step counts of T-Stagewise runs change. See the
  2026-10-27 entry.
- The FDP estimate keeps negative calibrated occurrences `Phi_prime` (only the
  upper clamp at 1 remains): FDP_hat can only rise, so the L-loop may calibrate
  a larger L, the T-loop may stop earlier and selections can only shrink.
  Results move where a selected variable had Phi' < 0, in long T-loops at
  tFDR 0.3 and above. See the 2026-10-24 entry.
- `TRexSPCASelector` rejects `gvs_type` IEN (`std::invalid_argument`; R
  `trex_spca_control()` stops, Python raises `ValueError`) where the core
  silently ran the elastic net. See the 2026-10-22 entry.
- Two guards throw early with a remedy where a run used to fail late: the
  clustering refuses a RAM buffer beyond the physical memory (`use_mmap`), and
  a memory-mapped file is refused when the disk lacks the space. See the
  2026-10-27 and 2026-10-20 entries.
- The Tikhonov selector's default `lambda2_method` is the pilot knee
  `PILOT_KNEE` (was the CV tuner `CV_1SE_IEN_CCD`), so a Tikhonov selection
  without a user lambda_2 changes. `PILOT_MAX` is removed from
  `TikLambda2Method` (R `trex_tikhonov_control()`, Python
  `TikLambda2Method`), and the power rule's `Lambda2PowerRule` enum with
  `MAX_SELECTION` is gone; the knee with tolerance 0 is the largest
  selection. See the 2026-10-28 entry.

### 2026-11-06

#### The Python README links work on PyPI

- The README of the Python package is the project page on PyPI, where its three relative links to
  the C++ core README, to CITATION.cff and to the package's LICENSE pointed into nothing. They now
  carry the GitHub URLs of those files on the main branch, which work on PyPI and in the
  repository alike.

#### The workflow uploads to TestPyPI on request

- The Python Wheels workflow had no way to rehearse a release: the publish job runs on a GitHub
  release alone, and that upload is final. The manual trigger of the workflow gains a `target`
  input with the choices `none` (the default, a build without upload) and `testpypi`. With
  `testpypi` chosen, a job after the build jobs uploads the same wheels and the sdist to TestPyPI
  through the `testpypi` environment with OIDC trusted publishing, the same mechanism the PyPI job
  uses. No release tag exists in a manual run, so that job skips the tag check and uploads the
  version pyproject.toml carries, which TestPyPI accepts once per version.

#### The publish job checks the release tag against the artifacts

- The publish job of the Python Wheels workflow uploaded whatever the build jobs produced as soon
  as a GitHub release was published, so a release under a mistyped tag or on a commit whose
  pyproject.toml still carried an older version would have reached PyPI. A step before the upload
  derives the version from the release tag, which has the form `v<version>`, and requires every
  wheel and exactly one sdist in `dist/` to carry that version. Any other tag or file fails the
  job and nothing is uploaded.

#### The Python package declares itself stable

- The Development Status classifier of pyproject.toml still said "4 - Beta" from the first
  TRexSelectorNeo wheels, while the package ships as 1.0.0 with the full test suite, the wheels of
  three operating systems and the sdist. The classifier says "5 - Production/Stable", the state
  the version number claims. Nothing else changes.

#### The sdist carries the C++ library

- A source distribution of the Python package could not build, because its CMake reached the
  library through `../../cpp`, which an archive does not contain, so PyPI could have held wheels
  only. The sdist takes `cpp/CMakeLists.txt`, `cpp/cmake`, `cpp/src`, `cpp/LICENSE` and
  `cpp/README.md` from the repository through scikit-build-core's `sdist.force-include` (1.0 is
  the lower bound of the build requirement now) and places them under `cpp/` in the archive; the
  Python CMakeLists.txt uses that copy when present and `../../cpp` otherwise. The Python Wheels
  workflow gains a job that builds the sdist, installs it from source on Ubuntu with the
  header-only dependencies from apt, runs the tests and uploads the archive, and the publish job
  uploads the sdist with the wheels.

#### The Description field cites the journal articles

- The Description field of the R package named no method paper, while 1.0.0 cited the T-Rex
  arXiv preprint, and CRAN's daily check of 1.0.0 now flags that preprint form and asks for a DOI.
  The field names the two Signal Processing articles of 2025, the T-Rex selector and its
  dependency-aware extension, in CRAN's form "Authors (year) <doi:...>", as `inst/CITATION` and
  CITATION.cff already do, and its first sentence no longer says "FDR-controlled" and "controlling
  the FDR" at once.

#### The wheels cover Python 3.14 and 3.15

- The Python Wheels workflow built CPython 3.10 to 3.13 with cibuildwheel 2.21.3 of 2024, while 3.14
  and 3.15 are the current releases and numpy ships wheels for both. The workflow runs cibuildwheel
  4.3.5, builds 3.10 to 3.15, and skips the free-threaded interpreters, which cibuildwheel builds by
  default from 3.14 on and the bindings do not support. cibuildwheel 4 also makes delvewheel the
  default Windows repair, and the explicit repair command with the staged OpenMP runtime overrides
  it as before. The classifiers of pyproject.toml list 3.14 and 3.15.

#### The submission comments carry the R-devel and win-builder results

- `cran-comments.md` of the R package lists the test environments of the 2.0.0 submission: the
  R-devel container (Debian, two NOTEs of the container itself, the hardening flags of its
  Makeconf and the missing V8), win-builder on R-release 4.6.2 (the maintainer NOTE alone), and
  the Windows R-devel job of the workflow. win-builder's R-devel instance returned no result on
  two uploads, which the comments say.

#### The R Package workflow checks the daily R-devel snapshot on Windows

- win-builder's R-devel field stalled twice at "checking CRAN incoming feasibility", with the
  morning's tarball and with the fixed one, while its R-release field passed that step in 28 s, so
  the Windows R-devel half of the CRAN preparation had no result. The R Package workflow gains the
  matrix entry `R windows-latest (R-devel)`: the existing job (install, testthat suite, R CMD check)
  on the daily R-devel snapshot that r-lib's setup-r installs, with the latest Rtools. That is the
  win-builder run without its incoming step, which is platform-independent and passed on
  R-release. Posit's package manager has no R-devel binaries, so that job compiles its dependencies
  from source. R-hub's checks were the alternative and need the package at the root of a GitHub
  repository, which R/TRexSelector is not.

#### The READMEs link the GNU page of the GPL

- win-builder's incoming check of the R package flagged "(possibly) invalid file URI: ../../LICENSE"
  from README.md: the package README linked the repository's LICENSE two directories up, a file the
  tarball does not contain, and the Python README carried the same link, which an sdist cannot
  resolve either. Every README now names the GNU page of GPL-3 next to the local LICENSE where the
  package ships one (root, cpp, Python); the R README and its README.Rmd link the GNU page alone,
  since CRAN packages do not ship the GPL text.

#### The C++ SDK carries its license

- `cmake --install` wrote headers, libraries and the CMake package files and no license text, and
  the CPack packages named the repository's LICENSE as a resource file only, which the TGZ and ZIP
  generators never copy, so the source package held the cpp tree without a license. The cpp tree
  has its own LICENSE (the GPL-3 text, as the Python package has), the SDK install and the binary
  package place it with README.md under `share/doc/TRexSelector`, the CPack resource files point
  at the cpp copies, and the source package leaves the editor and tooling caches out (`.cache`,
  `.clangd`, `.clang-tidy`, `compile_commands.json`).

#### The example of trex_gamma_to_k() runs only with Matrix installed

- Matrix is a suggested package and `trex_gamma_to_k()` stops without it, but its example called
  the function unconditionally, so `R CMD check` fails wherever its example run cannot see Matrix
  (seen under R-devel in a container that hands its libraries to R through `R_LIBS`, which the
  check replaces: two ERRORs, the example and its `--run-donttest` repeat, while tests, vignettes
  and the manual passed). CRAN's machines carry Matrix as a recommended package, and CRAN's policy
  asks for conditional use of suggested packages all the same. The example is wrapped in
  `requireNamespace("Matrix", quietly = TRUE)`, as the vignette and the tests already do.

#### The macOS wheel targets macOS 15

- The macos-15 job of the Python Wheels workflow, the first run after the move from the retired
  macos-14 image, failed in delocate's repair of the cp310 wheel. Homebrew bottles carry the
  runner's macOS as their minimum version, and delocate takes the wheel's floor from
  `MACOSX_DEPLOYMENT_TARGET`, so the image's OpenMP runtime (minimum 15.0) cannot be bundled
  into a wheel for 14.0; the same rule explains the failed repair on the macOS 26 image before.
  The deployment target of the macOS build follows the runner (15.0), the wheel is tagged
  `macosx_15_0_arm64`, and macOS 14 users build from source. A lower floor needs an OpenMP
  runtime built for that version, which Homebrew does not provide.

### 2026-11-05

#### The TIKNET rank-bound tests draw their design from a platform-independent stream

- `TSolverTikTest.TiknetRankBoundDropContinuesPath` failed on every x86_64 CI job (Ubuntu with
  and without OpenMP, Windows) with "rank bound not reached": the path on its design reached 21
  degrees of freedom, one short of the bound 22. The design came from `std::srand` and Eigen's
  `Random`, so it was a different matrix per C library, and the arm64 builds, which contract
  into fused multiply-add, happened to saturate where the x86_64 builds, built for SSE2 without
  FMA, stop one step short. The fixture now fills the design from a `std::mt19937_64` stream
  with 53-bit uniforms assembled by hand, bit-identical everywhere, and the seeds were chosen
  by a scan over 60 seeds on macOS arm64, Linux arm64 and Linux x86_64: seed 45 for the drop
  test and the TIKNET/TIENET match at the bound, seed 12 for the terminal-step test. Both keep
  their path under 40 perturbations of the design at 1e-10 and 1e-8 on FMA and non-FMA
  arithmetic, while 44 of 119 seeds of this saturated 12 x 30 design change their path between
  platforms. The other `srand` sites of the test tree are unchanged.

#### The wheel workflow builds on macos-15 and ubuntu-24.04

- GitHub retired the `macos-14` runner image on 2026-11-02 (actions/runner-images#13518), so the
  macOS wheel job of the Python Wheels workflow failed before its first step with "The
  configuration 'macos-14-arm64-us-default' is not supported". The job runs on `macos-15`, the
  stable arm64 image below macOS 26 (whose image breaks delocate-wheel's repair step); the
  deployment target 14.0 was kept, which the next day's entry corrects. The Linux jobs pin
  `ubuntu-24.04` while `ubuntu-latest` migrates to Ubuntu 26.04 (actions/runner-images#14748,
  until 2026-11-19); the manylinux build runs in its container either way.

#### The C++ CI builds run one compile job per core

- The Build steps of the C++ Tests workflow called `cmake --build --parallel` without a count,
  which hands GNU make an unlimited `-j`: every test unit (about 55 Eigen-heavy compiles)
  started at once on hosted runners with 3 to 4 cores and 7 to 16 GB, and the macOS job of the
  run of 35e3951 was terminated in that phase (exit 143, every compile `Terminated`). The two
  Makefile builds now pass the online processor count (`getconf _NPROCESSORS_ONLN`); the
  Windows build keeps `--parallel`, which MSBuild bounds by the core count itself.

#### An empty coefficient lookup map counts no bucket array in memoryBytes()

- `memoryBytes()` estimates the coefficient lookup map (an `std::unordered_map`) by its bucket
  array and its nodes. A default-constructed map owns no buckets with libc++ and one inside
  the object with libstdc++, but eight on the heap with MSVC's standard library, so the
  Windows wheel reported 64 bytes more than the hand count of the Python test (3,512 instead
  of 3,448 for the TLARS reader at n = 20, P = 20); the R package on Windows builds with
  Rtools' GCC and libstdc++ and was never affected. The estimate counts the bucket array only
  while the map holds entries, so the construction counts agree across standard libraries;
  filled maps are estimated as before.

#### The clustering's verbose test flushes the C runtime on Windows

- `test_verbose_default_is_silent` (Python) reads the backend's allocation line through
  `capfd` after an `fflush` of the C stdio buffer, which it reached with `ctypes.CDLL(None)`,
  the running process on POSIX. Windows has no such handle and raised a `TypeError`, the one
  failure of the Windows wheel job. The test now loads the UCRT (`ucrtbase`) on Windows, the C
  runtime CPython and the MSVC-built extension share, and the process handle elsewhere.

#### The workflows can be started by hand

- The four workflows (C++ Tests, R Package, Python Wheels, Line ruler) carry a `workflow_dispatch`
  trigger next to push and pull request, so a run can be started from the Actions tab for any
  branch, for example after the repository's Actions were switched on later than a push. Jobs
  and path filters are unchanged.

#### The repository addresses point at the GitHub organization trexselector (D15)

- The repository moves from the account G4Lactus to the organization trexselector with its
  history, and every address in the packages follows before the move is published by CRAN or
  PyPI (GitHub forwards the old address, but CRAN's URL check reports a forwarded address as
  "Moved Permanently"): `https://github.com/G4Lactus/TRexSelector` is
  `https://github.com/trexselector/TRexSelector` in DESCRIPTION (URL, BugReports), the R README
  and its `install_github()` line, `_pkgdown.yml`, the getting-started vignette,
  `pyproject.toml` (Homepage, Repository, Bug Tracker), the Python README, CITATION.cff and the
  citation generator. The generated files (the R README.md, `TRexSelector-package.Rd`,
  `inst/CITATION`) are rebuilt from them. No change of code or behaviour.

#### The seeded generators count their draws and engine seedings toward the work threshold

- The work threshold (`kParallelWorkThreshold`, 1e6 entries) was calibrated on plain passes over
  the design, which stream an entry in about 0.2 ns. A random draw costs 15 to 18 ns and the
  seeding of a per-column engine through `std::seed_seq` 5.8 us (a word-seeded engine 0.9 us),
  so `generate_dummies()` and the AR(1) design generator, which counted plain entries, stayed
  serial up to about 15 ms of work (n = 150 with 5,000 columns: 38 ms serial at a budget of 8,
  while 7,000 columns took 7 ms) and the smallest points of a runtime curve generated serially
  where the next ones split. `dummygen::seeded_loop_work(engines, draws, engine_work)` now
  counts such a loop in the threshold's unit with `kDrawWork` = 80, `kSeedSeqEngineWork` =
  32,000 and `kWordSeededEngineWork` = 5,000 entries, so the generators split from about
  0.2 ms of serial work like every other region. The default budget stays 1 and selections are
  unchanged. The thread-budget test pins a seeding-dominated design below the entry threshold
  to a team at a budget of four while the scaler's passes over the same matrix stay serial.
- `calculate_noise_params()` (utils_noisegen.hpp) carries a comment on its variance
  denominator (n - 1 up to n = 100, n above). No change of behaviour.

#### The one-shot kernels take an explicit thread budget: single-threaded by default (WP15 gap)

- The Examples check of 2026-11-05 found the library not single-threaded by default: 28
  OpenMP regions ran without a thread clause and took the runtime's default team (every
  logical core), so a default selection used about 3 cores in Python and 2.5 in R. The data
  normalizer (4 regions), the dummy generator's row permutation (1), the dummy distributions
  (11), the synthetic data generator (1), the DA selector's correlation scan (1), the scalers
  (3) and the hierarchical clustering (7) now carry `num_threads(nt) if (nt > 1)`, with
  `nt = threads_for(budget, work)`: 1 for a budget of 1, below the work threshold
  (`kParallelWorkThreshold`, 1e6 entries, now library-wide in utils_openmp.hpp) or inside a
  caller's team, the budget otherwise. The selectors' kernels take `max_inner_threads`; the
  stand-alone kernels take an explicit `n_threads` (the scalers, the clustering, the data
  normalizer, the generators) or the library's default budget. Selections are unchanged:
  they never depended on the thread count.
- `set_num_threads(m)` is the library's default budget (initially 1) instead of the OpenMP
  runtime's count: `get_num_threads()` reads it, `set_num_threads()` sets it and returns the
  previous value, and refuses values below 1; `get_max_threads()` keeps reporting the
  machine's threads, an upper bound for a budget. The OpenMP runtime's own default team is
  never used by the library.
- The ML regressions (ridge CV, the elastic-net path and CV, the IEN path and CV, the
  Tikhonov CV, the SVD solver, PCA, the ridge solver) run their Eigen products under
  `EigenThreadBudgetGuard` on a budget of their own: `set_num_threads()` / `num_threads()` on
  the classes, an `n_threads` constructor argument for SVD and PCA, a parameter of
  `RidgeSolver::solve()`; the CV classes hand their budget to the fold fits. The guard moved
  from the T-solver base to `utils/openmp/utils_eigen_threads.hpp`. The selectors pass
  `max_inner_threads` to their lambda tuners, SPCA to its scaler, PCA and ridge step.
- R and Python: `trex_get_num_threads()` / `utils.get_num_threads()` are new, the set
  functions return the previous budget, and `n_threads` (`NULL` / `None` = the default
  budget) is an argument of the scalers, `ml_agglomerative_cluster()` /
  `agglomerative_cluster()`, the ML classes, `MLRidge$solve()` / `RidgeSolver.solve()` and
  `trex_normalize_design()` / `normalize_design()`. A team probe
  (`openmp::team_probe`, off by default) records the largest team any budgeted region ran on,
  and the new C++ test pins the default to one thread with the OpenMP runtime's count raised,
  and a budget of four to a larger team. The READMEs and vignette 12 describe the model.

#### NEWS.md and the submission comments of the R package

- `R/TRexSelector/NEWS.md` (new): the 2.0.0 entry for CRAN's news reader, the breaking change from
  the 1.0.0 functional interface to the R6 classes, and the additions. `cran-comments.md` describes
  the update as it is: the rewrite as C++ bindings, the test environments (macOS R 4.6.1, Ubuntu
  24.04 R 4.3.3, the CI jobs), the two Ubuntu NOTEs with their reasons, the Eigen header warnings,
  the OpenMP configure logic and no reverse dependencies; win-builder is marked pending.

### 2026-11-04

#### Eigen's homepage URL follows its move

- `http://eigen.tuxfamily.org` redirects to `https://libeigen.gitlab.io/` (301), which the CRAN
  incoming check reported for the R README and vignette 9 (the one NOTE of the check below). The
  master bibliography carries the new URL and every rendering follows: the Doxygen blocks of the
  SVD, PCA, ridge-CV and Tikhonov-CV headers and their vendored copies, the roxygen blocks and
  man pages, the pybind11 docstrings and stubs (regenerated byte-identical, 629 tests),
  `inst/CITATION`, CITATION.cff and the READMEs. `R CMD check --as-cran` of the tarball with
  CRAN's CPU-to-elapsed thresholds: Status OK.

#### The R and Python packages return to the name TRexSelector (WP19, D13)

- The R package is `TRexSelector` 2.0.0 (was TRexSelectorNeo): it replaces the pure-R 1.x
  releases on CRAN in place, under the same name and maintainer, so DESCRIPTION no longer
  says "alongside which it can be installed". The directory is `R/TRexSelector/`,
  `useDynLib(TRexSelector)`, the types header is `TRexSelector_types.h`, `RcppExports.*`
  carry the `_TRexSelector_` prefix and `R_init_TRexSelector`, `configure` is regenerated
  from `configure.ac`, and `inst/CITATION`, the man pages, the vignettes, the README, the
  tools and the CI workflow follow: `library(TRexSelector)`, `citation("TRexSelector")`.
- The Python package is `trexselector` 1.0.0 (was TRexSelectorNeo / `trex_selector_neo`),
  distributed on PyPI and imported under that one name. 0.6.18 on PyPI is the pure-Python
  predecessor it supersedes, so 1.0.0 continues its numbering. The directory is
  `Python/trexselector/`, the package `src/trexselector/`, and the stubs, the tests, the
  wheels workflow and the README follow.
- The repository metadata carries the new names: CITATION.cff, the root and C++ READMEs,
  the validation scripts, the OrbStack scripts, the line ruler's path list, the VS Code
  tasks and `.gitignore`. Past entries of this file keep the names of their time.
- Verified at this state on macOS: R 1,552 expectations from a scratch install, Python
  629 tests on a fresh wheel with the twelve stubs regenerated byte-identical,
  `configure`, `RcppExports.*` and `inst/CITATION` regenerated identical to the
  substitution, vendor check and line ruler clean. `R CMD check --as-cran` of the tarball
  with CRAN's CPU-to-elapsed thresholds ends with one NOTE that is not from the rename:
  the incoming check reports Eigen's homepage `http://eigen.tuxfamily.org` as moved to
  `https://libeigen.gitlab.io/` (the R README and vignette 9), fixed in the entry above. The
  incoming check accepts 2.0.0 against the pure-R 1.0.0 on CRAN (same maintainer, no "new
  submission" NOTE).

### 2026-11-01

#### SKIPL warns under a large fixed L without the stagnation stop (WP21)

- `TRexSelector` warns when `lloop_strategy` is SKIPL, `max_dummy_multiplier` is 10 or more
  and `tloop_stagnation_stop` is off for a non-greedy solver. No selection moves, and the
  estimate is unchanged.
- The study (200 seeded trials per cell, T-LARS, tFDR 0.1, paired replays): the FDR is 0.136
  at 20 p and 0.103 at 10 p (SNR 5), 0.113 at 20 p (SNR 2), 0.075 at 5 p. The clamps Phi' <= 1
  and FDP_hat in [0, 1] have no share: they never activate, and selections are identical
  without them. At 20 p, Phi' < 0 never occurs either, which is why 415484d did not move that row.
- The cause: the total null inflow is about right (7.0 against 7.0 at 20 p), but it collects
  on a few columns, because X and y are the same in every experiment (4.9 nulls above
  Phi = 0.5, where independent experiments give about 1e-16). After step 20 all gain above 0.5
  is false, while the estimate books 1.9 of the 2.9 realized. This corrects the vignette and the
  reading of 2026-10-27, which blamed the steps without new occurrence. Carrying their inflow
  forward restores control (0.079) but over-reads at low voting levels and under-reads at
  v = 1, so it does not calibrate the estimate.
- Vignette page 2 and the READMEs state the corrected reading. C++, R and Python tests cover
  the warning, R vendored copy re-synced.

### 2026-10-28

#### The Tikhonov selector's lambda_2 rules: k-fold CV, the pilot knee, the full-profile knee (D14)

- The Tikhonov T-Rex offers exactly three ways to set lambda_2 when none is
  given: the k-fold CV tuners (`CV_1SE_IEN_CCD`, `CV_MIN_IEN_CCD`,
  `CV_1SE_TIK_SVD`, `CV_MIN_TIK_SVD`), the pilot knee `PILOT_KNEE` inside the
  selector, and the full-profile knee of `tik_lambda2_power_rule.hpp`, one
  FDR-controlled selection per grid value with common dummies. The knee is
  the smallest lambda_2 whose selection count is within a tolerance of the
  largest; a tolerance of 0 reads the largest selection, ties toward the
  smallest lambda_2.
- `PILOT_KNEE` is the default `lambda2_method` (was `CV_1SE_IEN_CCD`) on the
  three surfaces: in the Tikhonov study it reaches the oracle pin's power
  within 0.02 at an FDR below the full-profile knee's, at 13 to 26 % of its
  cost, while the prediction tuners pick the edges of their own grid on
  structured designs. The pilot defaults (grid 0 to 3,000 in nine steps,
  K 10, T 5, tolerance 1, the majority count) are the study's.
- The argmax variants are gone: `TikLambda2Method::PILOT_MAX` leaves the
  enum (`PILOT_KNEE` takes its integer value), and the power rule's
  `Lambda2PowerRule` enum with `MAX_SELECTION` leaves `tik_lambda2_pick.hpp`;
  `pick_lambda2_index(counts, knee_tolerance)` and
  `Lambda2PowerRuleConfig` carry the tolerance alone. The study found the
  argmax's FDR rising with the SNR (the winner's curse of the largest
  selection) where the knee halves that excess.
- R: `trex_tikhonov_control(lambda2_method = )` defaults to `"PILOT_KNEE"`
  and no longer accepts `"PILOT_MAX"`; `trex_tikhonov_lambda2_power_rule()`
  runs the full-profile knee on the caller's matrix (every probe normalizes
  X in place and hands it back, nothing is copied) and returns the pick,
  every probe's selection and stopping time, the counts and the boundary
  flags. Vignette page 7 shows the three rules. Python:
  `TikLambda2Method.PILOT_MAX` is gone, `tikhonov_lambda2_power_rule()` is
  bound at the root and in `trex_selector_methods.ad` with `Lambda2Probe`
  and `Lambda2PowerRuleResult`; the stubs are regenerated. The C++ header
  gains the `Eigen::Map` overloads the bindings call; the owned-matrix
  overloads copy once and delegate.
- Tests: the pick tests read the argmax as tolerance 0, the pilot tests run
  PILOT_KNEE, R and Python test the full-profile knee against a fixed
  lambda_2 run at the pick; the full suites pass.
- Found on the way: the ruler reflow of 0668de0 had put a `NOLINTNEXTLINE`
  comment between `// [[Rcpp::export]]` and the signature of twelve R
  getters, which `Rcpp::compileAttributes()` reads as the signature; the
  committed RcppExports predated the reflow, so the package still built.
  The suppressions are `NOLINTBEGIN` / `NOLINTEND` blocks around those
  functions now, and the generated files are regenerated.

#### The logistic_model placeholder is gone

- `cpp/src/tsolvers/ad/logistic_model/` held one CMakeLists.txt with no
  sources and no target. The folder and its `add_subdirectory` are removed;
  a logistic T-solver, if it comes, belongs to the virtual-dummy family and
  is not part of this release.

#### OrbStack: the R check runs in a UTF-8 locale the image has

- `tools/orbstack/stage_ubuntu.sh` picks `en_US.UTF-8` when the image has it
  (the apt step generates it) and the image's `C.UTF-8` otherwise. A snapshot
  taken before `locale-gen` fell back to an ASCII session, where `R CMD check`
  ends with a bare ERROR at the DESCRIPTION meta-information step instead of
  the BH NOTE. The Linux run of the dev_beyond batch at 09debc6 is green: C++
  688 tests and the install smoke, R 1,531 tests and the check with two NOTEs
  (installed size, Ubuntu's BH), Python 624 tests, the manylinux cp312 wheel
  with 624 tests.

### 2026-10-27

#### The 120-character ruler holds project wide (D8)

- `tools/check_line_length.py` lists every tracked text line over 120
  characters and exits with status 1 when it finds one; the workflow
  `line-ruler.yml` runs it on every push and pull request, without a path
  filter. Exempt: data and binary files, generated files (the pybind11 stubs,
  the roxygen pages, RcppExports, inst/CITATION, the vendored copy and the
  Makevars of the R package), the clang-tidy check list, Markdown table rows
  and lines that carry a URL or a DOI.
- 394 lines in 52 files were continued on a new line, one mechanical
  rule per kind: pybind11 docstrings split into adjacent literals (the stubs
  stay byte-identical), C++ and R call lines wrapped at commas, the one-line
  Rcpp getters expanded to three lines with `NOLINTNEXTLINE`, Markdown prose
  wrapped at spaces, and a few CMake, YAML, shell and JSON lines by hand. The
  CITATION.cff titles use folded scalars, the reference map holds one key per
  line where an array was long.

#### The READMEs describe the dummy strategies

- The C++, R and Python READMEs gain a "Dummy Strategies" section before their
  Threads section: the six L-loop strategies with their storage, STANDARD as the
  default on every surface, the seeded twins, the measured gain of HCONCAT, the
  SKIPL caveat, the dummy distributions, and where the study lives (vignette
  page 2). The last documentation item of WP18.

#### The control defaults agree on the three surfaces (D11, D12)

- An audit of every control constructor of R against the Python and C++
  structs (identical by construction) found four deviations, all in R or in
  binding logic, and the three surfaces now carry one value each:
  - `trex_control(lloop_strategy = )` defaults to `"STANDARD"` as C++ and
    Python do (was `"HCONCAT"`; the roxygen page and vignette page 2 called
    HCONCAT the default). Decided 2026-10-27 (D11): the fresh-dummy law of the
    T-Rex paper is the default everywhere.
  - `trex_control(tloop_stagnation_stop = NULL)` passes NULL to the C++ core,
    whose solver rule (`isGreedySolver()`) decides on every surface. R used to
    resolve NULL with its own list, which counted TIENET and TIENET_AUG as
    greedy, so an R GVS run on the IEN track stopped its T-loops early where
    Python and C++ ran them to the end (T_stop 7 against 11 in the audit cell).
    The path solvers never stop by default; the greedy ones do.
  - `trex_control(cd_lambda_rel_tol = )` defaults to 1e-6 as C++ and Python do
    (was the former 1e-5).
  - The lambda_2 rule on the IEN track resolves in the C++ GVS constructor
    (D12): the struct default CV_1SE_CCD becomes CV_1SE_IEN_CCD when
    gvs_type = IEN, and the IEN-geometry tuners are refused on the EN track at
    construction. R and the Python wrapper applied that rule in their own code;
    the Python wrapper's copy is gone, R's NULL resolution gives the same value.
    A C++ user who kept the default on the IEN track got the EN-geometry tuner
    (lambda_2 = 29,555 and 2 selected variables in the audit cell against 42).
- The R runtime gap of the Examples is explained on the way: at equal
  parameters the core cell takes the same time in R and Python, and the 17 %
  of the GVS cell is the Eigen version (RcppEigen ships 3.4.0, the C++ tree and
  the wheels use 5.0.1; a wheel built against Eigen 3.4.0 reproduces R's time).
  No library work; the study is archived in the research folder.

#### The root README's reference list is rendered from the master bibliography

- `references.bib` gains an "Application references" section with the two
  papers of the README's opening story (Huffman 2018, Nature Communications,
  a single-author comment article; Harvey, Liu and Zhu 2016, Review of
  Financial Studies), fields verified against their Crossref records.
- `render_references.py` gains `--format md`: one unwrapped Markdown bullet per
  entry with the DOI or the arXiv id as a link. The README's reference list is
  rendered with it (the command stands in an HTML comment above the list) and
  the inline citations of the opening story link the DOIs.

#### R MLRidgeCV aligned with C++ and Python, the clustering's backend line on request, acknowledgements

- `MLRidgeCV$fit()` takes `n_folds` (was `num_folds`; MLElasticNetCV, Python and
  C++ already used that name). The ridge CV grid default is 100 points on every
  surface: C++ `ridge_cv_svd::fit()` and Python `RidgeCV.fit()` come down from
  1,000 to R's 100, the glmnet convention (decided 2026-10-27). The grid stays
  geometric over three decades; the CV curve is smooth in log lambda, so 100
  points locate the minimum and the one-standard-error point within the fold
  noise, while every further point costs a shrinkage pass and a held-out
  prediction per fold. The two queries of the C++ class reach R: `interpolates()` (the smallest
  training fold has p >= n_train, so the lambda -> 0 end of the grid
  interpolates) and `selection_at_grid_edge()` (a pick on the first or last
  grid point). Breaking for callers of `num_folds` (see the release block).
- `ml_agglomerative_cluster()` and `agglomerative_cluster()` gain
  `verbose = FALSE` / `verbose=False`: the backend's allocation line (the size
  of the distance matrix in RAM or in the memory-mapped file) prints on request
  only. The R and Python bindings used to call the dispatcher with its C++
  default of true, so every call wrote to the console and vignette 9 wrapped
  its calls in capture.output(). The C++ default stays true.
- The three READMEs acknowledge cereal, Boost.Interprocess, OpenMP and the
  binding layers (Rcpp and RcppEigen, pybind11) next to Eigen.
- Vignette page 2 carries the SKIPL caveat: under a large fixed L the FDP
  estimate is anti-conservative (an FDR of 0.137 at a target of 0.1 in the
  Examples demo 04).

#### T-Stagewise: the dummies of the support count toward T (D10)

- The early stop at T_stop and the tie budget of the LARS family count a dummy
  while it is active or carries a frozen nonzero coefficient. Before, the count
  followed the active set only: a dummy the NNLS reduction of T-Stagewise
  removed stopped counting although its frozen coefficient kept it selected,
  so the path ran on until T dummies were active again while the removed null
  variables stayed counted. The included nulls at T then exceeded the
  hypergeometric count the FDP estimate assumes (Examples demo_ts_perf_05: a
  mean of 21.35 against 19.60 at T = 20, Kolmogorov distance 0.10 against at
  most 0.014 for the other solver configurations). Now the path stops at the
  first step whose support holds T_stop dummies, the step the T-Rex runner maps
  to t = T_stop, and a frozen dummy that re-enters is not counted twice. The
  lasso-family solvers are unchanged in effect, since a lasso drop zeroes the
  coefficient. T-Stagewise results move (see the release block).
- Test `TStagewiseSelection.FrozenDummiesCountTowardT`: the support of the last
  step holds at least T_stop dummies and the step before fewer, in runs with
  frozen dummies.

#### T-Stagewise: a variable removed within a step is no candidate for that step's move

- The 60 / 56 / 50 steps that T-Stagewise took on bit-identical data in the
  C++, Python and R builds (n = 50, p = L = 1,000, T = 10) were rounding, not
  a tie. A variable the NNLS reduction removes still sits at the active level,
  so its root in the step-size formula is rounding noise over a nonzero
  denominator. A noise root above machine epsilon gave a near-zero step after
  which the variable re-entered as the maximum and was removed again, until the
  noise changed sign. The BLAS and the no-BLAS build of the same machine
  disagreed on 75 of 100 seeds at n = 50 and 100, on 15 at n = 200; T-LARS and
  T-LASSO on none.
- Now the variables removed within a step are excluded from the candidates of
  that step and rejoin with exact correlations after the move, the
  drop-breakpoint rule the lasso-family solvers apply in their recovery step.
  The rule is exact: by the Schur complement the removed variable's correlation
  falls faster than the active level, so it cannot catch up within the step.
- Effect: the two builds agree on every seed; the path equals the old path
  without the pure cycle steps (100 of 100); the coefficients and the supports
  at T are unchanged below saturation (100 of 100 at n = 50, T = 10); the mean
  step count at n = 50 falls from 38.7 to 34.3; runs that the old code
  truncated at the step limit after spending it on cycles now reach T. Genuine
  cycling at saturation remains (the decision of 2026-09-27 stands). Breaking
  for the recorded T-Stagewise step counts only (see the release block).
- Test `TStagewiseSelection.NoRoundingNoiseStepsAfterNNLSRemoval`: every step
  lowers the active level by a relative margin above 1e-12 (the old code
  failed it in most runs, with decreases of exactly zero).

#### The clustering refuses a RAM buffer beyond the physical memory and scans in parallel

- `BlockTiledMatrixPolicy`, the distance matrix of every linkage except single
  under `use_mmap = FALSE`, compares its size with the installed physical memory
  before the zero fill. A buffer the machine cannot hold throws
  `std::runtime_error` with both sizes and the remedy, the memory-mapped
  backend. Before, the fill touched page after page until the kernel killed the
  process (the Examples hac_02 test C). The size comes from the new
  `utils/physical_memory.hpp` (`sysctl` on macOS, `GlobalMemoryStatusEx` on
  Windows, `sysconf` elsewhere), and an unknown size passes. Test
  `AgglomerativeGuardsTest.RamBufferBeyondPhysicalMemoryIsRefused`: the check on
  fixed sizes and a 1,000,000-object construction that throws at once.
- The dispatcher's non-finite scan of the clustering input runs over the
  columns in parallel on the process-wide thread count, like the other one-shot
  kernels. The smallest offending column wins, so the message names the entry a
  serial scan names. The serial scan read a mapped design of 400,000 columns
  once more on a single core (6 to 9 minutes in the Examples).
- TLARS, TIENET, TIKNET, TNCGMP, TAFS and the SD solver base move the updated
  Cholesky factor into place instead of copying it, as TOMP does.
- The TCDTIKNET warnings under `penalty_structure = GROUP_CENTERING` (sweep
  budget, certification fallback) carry the tag `[TCDIENET]` by design: the
  dispatch serves that path with TCDIENET's group-centering hooks. The Tikhonov
  control docs of the three surfaces and vignette page 7 say so.

#### SEEDED is the storage-free twin of STANDARD (WP18)

- `LLoopStrategy::SEEDED` draws fresh dummies at every L step, keyed on
  (experiment k, L step) exactly as `STANDARD` keys its stored matrices, so a
  SEEDED run and a STANDARD run with the same seed draw bit-identical dummies
  and select identically; they differ only in storage. Before, the i.i.d. case
  of SEEDED re-derived its dummies from the prefix-stable tag 0 (the nested
  law of HCONCAT, one draw persisting across the L steps) while its cluster
  case (GVS, Tikhonov) already drew fresh. The nested law stays available as
  HCONCAT, which stores its matrices.
- The decision rests on the paired study of 500 trials in nine cells (Examples
  notes/tools/fresh_vs_nested, recorded in the archive and on vignette page 2):
  fresh and nested dummies give the same FDR, the nested form gains 0.6
  percentage points of TPR on average through a larger calibrated L and longer
  T-loops. No second seeded form and no switch.
- Mechanics: `DummyGenerator::generateSeeded()` / `generateSeededInto()` take the
  L step as their tag, the experiment runner passes `cfg.seed_factor` (the core
  sets it to the L step for SEEDED, as for STANDARD, and leaves 0 for the
  prefix-stable PERMUTATION_SEEDED base), and the screening keys its single
  pass on L step 1 for STANDARD and SEEDED alike, so its pin holds.
- Breaking for reproducibility only (see the release block): a seeded run with
  `lloop_strategy = SEEDED` (and a seeded screening run with STANDARD or
  SEEDED) selects differently from before, from the same law. Unseeded runs
  are unaffected.
- Tests: `LLoopSeeded.SeededMatchesStandard` (three seeds, the support, T_stop,
  L, Phi and FDP-hat), `SeededDrawsAreStandardsDraws` (the generator: the
  SEEDED draw at L step LL equals the stored STANDARD matrix and differs from
  the tag-0 base), `SeededStrategiesAgreeInMemoryAndMapped`, and the same
  identity in the DA and GVS selectors; the Tikhonov and screening pins stay.
  Documentation in the enum, the generator's tag conventions, the R and Python
  control docs.

#### READMEs describe the threading model; the every-core value is gone (WP15 step 5)

- The C++, R and Python READMEs gain a Threads section: the serial defaults, the
  two selector options and the solver budget, the process-wide count of the
  one-shot kernels, determinism, builds without OpenMP.
- The value 0 ("every core") of `max_outer_threads`, `max_inner_threads`,
  `SolverOptions::n_threads` and the SD / VD `n_threads` is removed: every thread
  option is a whole number of at least 1, other values throw, and R and Python
  validate the same way. One keyword that hands the whole machine to a single
  run invites oversubscription next to a caller's own parallel loop or other
  work. A user who wants every core reads the count (`trex_get_max_threads()`,
  `trex_selector_neo.utils.get_max_threads()`, `omp_get_num_procs()`) and
  passes it. The entries of steps 1, 2 and 4 below describe the value as it
  was.
- The work threshold of a million entries per pass is the shipped value, and
  the options carry no caps (decided 2026-10-27). Tests, help pages,
  docstrings, stubs and the two vignettes follow.

#### R and Python: the solvers' thread budget is bound (WP15 step 4)

- R: `tsolver_options(n_threads = 1)` carries the budget of a solver's own passes
  (1 serial, 0 every core), the binding parses it, and the T-solver classes gain
  `$set_num_threads()` and `$get_num_threads()`. Python: `SolverOptions.n_threads`
  with the same meaning, and `setNumThreads()` / `getNumThreads()` on every
  solver; the stubs are regenerated against pybind11 3.1.0. The selector options
  (`parallel_rnd_experiments`, `max_outer_threads`, `max_inner_threads`) were
  bound in step 2.
- Tests: R and Python run T-LARS on a design above the work threshold (400 x
  1,500 predictors and as many dummies) with budgets 1 and 4 and pin the actions
  and the coefficient path bit for bit, resolve 0 to at least one thread, change
  the budget on a live solver and reject a negative one.
- The T-solvers vignette lists the option, the parallelism vignette names it for a
  solver used on its own.

#### Selections are bitwise independent of the thread options: the test (WP15 step 3)

- `test_trex_thread_determinism.cpp` runs every selector (T-Rex with the HCONCAT,
  STANDARD, SEEDED and PERMUTATION_SEEDED strategies, T-Rex+DA, GVS, Screen-T-Rex,
  the biobank screening, SPCA, Tikhonov) on one seeded problem under six thread
  settings: experiments in sequence with a solver budget of 1, 2 and 4, experiments
  in parallel on 2 and 4 threads, and both options at 0. The selected support, the
  stopping time, the voting threshold, the Phi, FDP-hat and R matrices and Phi'
  (the screening's estimate and coefficients, the biobank record, the SPCA supports,
  loadings and scores) equal those of the sequential one-thread run bit for bit.
  The test runs in every build; without OpenMP the settings are inert and the
  identities hold trivially.
- The two ingredients were already in place: experiment k derives its own seed
  and every reduction inside the solvers is summed in a fixed order (the TACGP sum
  since step 1), and the dropped-column lists of the standardization are sorted
  after the per-thread merge in `preprocessMatStatistics()` and in
  `TSolver_Base::preprocess()`, so the plan's "sort after the merge" item needed
  no change.
- Verified in the BLAS build and in a no-BLAS build (where Eigen's own threading
  is live), both with OpenMP.

#### Selectors: the thread options are honoured, serial by default (WP15 step 2)

- One owner of the cores at a time. `parallel_rnd_experiments` (default false)
  runs the K random experiments on `max_outer_threads` threads (default 1, 0 =
  every core, capped at K) and keeps every solver serial inside the team. With
  the experiments in sequence (the default, and always for the lean strategies
  SEEDED, PERMUTATION and PERMUTATION_SEEDED) the solvers get
  `max_inner_threads` as their budget (default 1, 0 = every core), which their
  regions split only above the work threshold of step 1. Nested teams are never
  formed: the K-loop carries an explicit `num_threads` clause, and the solvers'
  regions test `omp_in_parallel()`.
- Gone: `TRexControlParameter::autoConfigResources()`, which overwrote both
  options with the core count (every core for the inner solvers whenever the
  experiments ran in sequence, so a serial selector in an R session took all
  cores above the threshold), the `omp_set_max_active_levels(2)` and the
  per-worker `omp_set_num_threads()` of the K-loops, and the runner's
  `EigenThreadScope`: the solvers pin Eigen's count to their own budget per
  call (step 1), outside a team only. `resolveThreadOptions()` validates and
  resolves the two options at construction.
- The R binding passed `parallel_rnd_experiments` and `use_memory_mapping` to
  the backend but not the two thread counts, so `trex_control(max_outer_threads
  = )` never reached C++. Both are parsed now. `trex_control()` accepts 0 for
  both and rejects negatives. `use_openmp` is renamed `parallel_rnd_experiments`
  (breaking, see the release block). The parallelism vignette describes the
  options; the Python docstrings of the three fields follow.
- SD and VD: `TRexSDOptions::n_threads` and `TRexVDOptions::n_threads` are the
  K-loop threads with the same semantics (1 default, 0 every core, capped at K,
  negatives throw) instead of "0 = auto, every core". `TRexSDOptions` gains
  `n_inner_threads`, the budget of the SD solvers' step-length search, passed
  through `SDTSolver_Base::setNumThreads()`; the O(m) correlation updates and
  the pool refreshes of the SD solvers lost their pragmas (they never paid), the
  step-length search is gated like the ad solvers.
- Tests: `TRexCoreTest.ThreadOptionsResolveAtConstruction` (defaults 1 / 1, 0
  resolves to the core count, the outer count is capped at K, negatives throw at
  resolution and at construction) and `ParallelExperimentsSelectAsSerial` (a
  seeded selector selects the same variables in sequence, with parallel
  experiments and with a solver budget of 2). The thread hygiene tests keep
  their meaning: nothing writes the host's OpenMP or Eigen count any more.
  C++ suite 672 tests.
- R vendored copy re-synced.

### 2026-10-26

#### R: twelve vignettes replace the usage-and-simulations vignette (WP16)

- `vignettes/` holds twelve pages, each a CRAN vignette in `rmarkdown::html_vignette`
  format, seeded, small (every page renders in about one second) and capped at two
  threads by its setup chunk: getting started, the T-Rex selector, T-Rex+DA, T-Rex GVS,
  screening (Screen-T-Rex and the biobank screening), T-Rex SPCA, T-Rex Tikhonov, the
  T-solvers, the ML methods, memory mapping, working without data copies, parallelism.
  The file names carry a `v` and two digits for the order (a name under `inst/doc` must
  start with a letter, or `R CMD build` drops the file), and `_pkgdown.yml` groups them as
  articles.
- The Rd pages of `trex_get_max_threads`, `Gauss_data` and the four `mmap_matrix` S3
  methods carry a `\concept`, so the pkgdown reference groups cover every topic.
- The old `TRexSelector_usage_and_simulations.Rmd` (html_document with a CDN MathJax, a
  prettydoc output outside Suggests, unconditional ggplot2 / patchwork, an unseeded
  selector, the 100-trial simulation at build time) is gone, together with
  `vignettes/debug.R` (a devtools script that shipped in the tarball) and the stale
  `refs.bib`. The pages cite the master `references.bib` of the repository, copied into
  `vignettes/`, with the IEEE style. The plots are base graphics, so ggplot2 and
  patchwork leave Suggests.
- The T-Rex selector page carries the fresh-against-grown dummy comparison of the
  L-loop strategies (the 500-trial study behind decision D3) and the cross-platform note
  on seeded runs. The parallelism page describes the current knobs
  (`trex_control(use_openmp, max_outer_threads, max_inner_threads)`,
  `trex_set_num_threads()`); it is updated when the selector-level thread options land.
- Known cosmetic: pandoc 3.12 prints a deprecation notice for `--mathjax` during the
  build, from rmarkdown, harmless.

#### R CI: a sequential build job; the gate variables of the regions are `[[maybe_unused]]`

- The R workflow gains a fourth matrix entry, Ubuntu with `TREX_OPENMP=no`, the
  sequential build configure falls back to without an `omp.h` (CRAN's macOS R has no
  OpenMP flags). The job asserts that configure reports the sequential build and that no
  compile line carries `-fopenmp`, then runs the testthat suite and R CMD check as the
  other three do. Locally the sequential build passes the suite (1,505 expectations,
  `trex_get_max_threads()` 1). The C++ workflow had this job already.
- In the sequential build the `num_threads(nt) if (nt > 1)` clause is the only reader of
  the gate variable and sits in an ignored pragma, so the 17 sites warned about an
  unused variable. The variable is `[[maybe_unused]]`.
- R vendored copy re-synced.

#### T-solvers: a per-solver thread budget replaces the process-wide OpenMP count (WP15 step 1)

- `SolverOptions::n_threads` (default 1, 0 = every core, negative throws) is the budget
  of the solver's own OpenMP regions. `TSolver_Base::setNumThreads()` (virtual, the
  augmented wrappers forward it to the inner solver together with the budget at
  construction) changes it on a live solver, `getNumThreads()` reads the resolved value.
  The budget is not serialized, so a deserialized solver starts serial and the selector
  dispatch re-applies it to warm-started and loaded solvers.
- Every kept region asks `threadsFor(work)` with the entries of the design the pass
  touches and runs `num_threads(nt) if (nt > 1)`. The answer is 1 below the provisional
  threshold `kParallelWorkThreshold` = 1e6 entries, inside a parallel region of the
  caller (`omp_in_parallel()`, so a solver inside a parallel K-loop never nests a team)
  and with a budget of 1. The threshold comes from the measurement of the inner regions
  in the Examples (notes/tools/wp15_inner_threads): the passes over the design pay from
  n x m ~ 1e6 (x1.5 to x1.9 at two threads, x1.9 to x3.6 at four), below that the
  fork-join (5 to 40 us) costs more than it saves.
- Kept and gated: the correlation passes of the base and the LARS family (initialize,
  refresh inactive, refresh all, the ENET update), the step-length search of TLARS,
  TIENET and TIKNET, the T-OLS norms and downdate, the TACGP dot products with the
  active atoms, the two passes of TCDLASSO, and the standardization and its restore
  (`preprocessMatStatistics` / `restoreMatStatistics` take the thread count as a
  parameter and no longer touch Eigen's global setting).
- Dropped as never paying: the parallel inactive-set scan with per-thread buffers
  (a serial O(m) scan now), the incremental O(m) updates of the step-length search,
  the T-OLS projected-norm scoring loop, the T-GP and TACGP k-loops (direction copy
  and update), and the `if (k > 100)` reductions of TACGP, whose numerator is summed
  in a fixed order so the value does not depend on the thread count.
- `EigenSingleThreadGuard` is `EigenThreadBudgetGuard(n_threads)`: it pins Eigen's
  global count to the budget for the solver call and does nothing inside a caller's
  parallel region, where a write to the global setting would race. Under
  `EIGEN_USE_BLAS` the count is inert either way.
- Behaviour: a T-solver used directly (C++, and through R and Python until the
  bindings expose the budget) runs its regions serially, where before they ran on every
  core OpenMP offered. The selectors are unchanged in this step: the experiment runner
  and the GVS K-loop pass `max_inner_threads` as the budget, so serial random
  experiments keep their inner regions on the cores and parallel experiments keep the
  solvers serial. The selector-level `n_threads` that replaces `max_outer_threads` /
  `max_inner_threads` and `autoConfigResources` follows in step 2.
- Tests: `TSolverInitTest.ThreadBudgetDefaultsToSerial` (default 1, 0 resolves to the
  core count, negative throws, the setter follows) and the typed
  `TSolverPolymorphicTest.PathIsIndependentOfTheThreadBudget` (n 400, p = L = 1,500,
  four steps with budgets 1 and 4, actions and sparse path identical; skipped without
  OpenMP or on one core).
- R vendored copy re-synced.

#### TIKOMP removed: a greedy pursuit cannot give the Tikhonov net's grouping

- The Tikhonov-K OMP was the greedy counterpart of TIKNET and TCDTIKNET under a
  general penalty K. A study on a grouped design (30 equicorrelated groups of 10,
  three active, n = 150, p = 300, the group-centering K of the true groups,
  within-group correlation 0.5 and 0.9, lambda_2 1 and 10, 20 trials; the tool and
  its tables sit in the Examples under notes/tools/tikomp_grouping) shows why it
  cannot work as intended. At the first dummy TIKNET and TCDTIKNET have the active
  groups complete with equal coefficients (the elastic-net grouping), TIKOMP has 7
  to 10 of the 30 true members: its penalized correlation pulls the mates of an
  active variable in at large lambda_2, but the pursuit admits one member per step
  against an orthogonalized residual while the dummies compete at every step. In
  `TRexTikhonovSelector` it reached a TPR of 0.04 to 0.17 at an FDR of 0 (the L-loop
  ran toward its cap) against 0.95 to 1.00 for the other two solvers.
- Removed: `tikomp_solver.hpp` / `.cpp` (archived with the study and pre-removal
  snapshots of the touched files in TRex_Research), the `SolverTypeOMPBased` and
  `SolverTypeForTRex` enumerators, the dispatch case, the Tikhonov selector's gate
  (TCDTIKNET or TIKNET now), the R6 class with its Rcpp creators and getter
  branches, the Python binding and the omp_based re-export, the tests of the solver
  (anchors, augmented cross-check, refit closed form, round trip, validation), the
  selector gate and end-to-end tests, the memory and polymorphic type lists, and the
  references map entry. No demo uses TIKOMP.
- Breaking, see the release block: the R package drops `TIKOMP_Solver` and the
  `"TIKOMP"` value of `trex_control(solver = )`, Python drops
  `tsolvers.ad.omp_based.TIKOMP_Solver` and `SolverTypeForTRex.TIKOMP`.

#### T-solvers: the augmented wrappers forward seed and tolerance to the inner solver; small items

- `TSolver_Base::setTieSeed()` and `setTolerance()` are virtual. `TENETAug_Solver` and
  `TIENETAug_Solver` hid both with forwarding members, so a call through a `TSolver_Base`
  pointer (R's `$set_tie_seed()` and `$set_tolerance()`, which hold the solver as a base
  pointer) seeded the wrapper's unused engine and set the wrapper's unused tolerance. The
  overrides forward to the inner solver. Python holds the concrete type and was not affected.
- The wrappers also built the inner solver's options without `tie_seed`, so the inner
  tie-break engine was always seeded 0 and a seeded selector's per-experiment seed (or -1 for
  an unseeded run) stopped at the wrapper. `tie_seed` is forwarded at construction. A
  selection can only move where the inner path meets an exact dummy tie (identical columns),
  which continuous designs do not produce.
- Tests: `TieSeedDispatch.AugmentedWrappersForwardThroughBasePointer` (two bitwise identical
  dummies and a budget of one; the survivor set through a base pointer or through the options
  equals the one set on the concrete type, and the seed decides it) and the same check in R
  (`test-tsolvers.R`, through `$set_tie_seed()` and `tsolver_options(tie_seed)`). The full
  C++ suite (660 tests) and the R tsolvers testthat files (547 expectations, against a
  scratch install) pass.
- `test_ml_methods_memory.cpp` included `<sys/resource.h>` and called `getrusage` unguarded.
  The Windows CI job builds every test, so the next push would have broken the MSVC job. On
  Windows the file holds one skipped test.
- The dead `.gitignore` line (`TODO before main merge.txt`) is gone. The briefs of the
  `tsolvers/ad.hpp` and `tsolvers/tsolvers.hpp` umbrella headers are one sentence each.
- R vendored copy re-synced.

#### R documentation of the TRexSelector result fields

- The field texts of `T_stop`, `L`, `voting_grid`, `fdp_hat_mat`, `phi_mat`, `r_mat` and `phi_prime` in
  `trex_selector.R` and `TRexSelector.Rd` described the wrong quantities ("probability mass function
  evaluations", "empirical CDF computations", "grid of voters over trials and variables"). They now name the
  relative occurrences after each T step, the number of selected variables and the FDP estimate per T step and
  voting level, the voting levels, the calibrated occurrences (at most 1, possibly negative), the stopping time and
  the dummy multiplier. Documentation only.

### 2026-10-24

#### FDP estimate: `Phi_prime` keeps negative values (lower clamp removed)

- `TRexSelector::computePhiPrime` clamped `Phi_prime` to [0, 1]. The upper clamp
  (Phi' > 1 -> 1) prevents a negative false-discovery mass 1 - Phi' and can only
  raise FDP_hat. The lower clamp (Phi' < 0 -> 0) capped a selected variable's
  false-discovery mass at one, where the T-Rex paper and the R reference let it
  exceed one, and made FDP_hat anti-conservative in long T-loops. In demo 09 of
  the Examples (n 300, p 1,000, 10 unit coefficients, Normal predictors and noise,
  K 20), TLARS at SNR 5 reached an FDR of 0.530 at tFDR 0.5 and 0.415 at tFDR 0.4
  (no stagnation stop, T-loop to T ~ 38), and FDP_hat at fixed T and v -> 1 fell
  below the realized FDP from T = 10 on (0.408 against 0.444 at T = 20). Replaying
  the final selection on the same 200 data sets with the unclipped Phi_prime gives
  0.462 and 0.362. Only the upper clamp remains, together with the [0, 1] clamp of
  `computeFDPHat`, which guards against the negative FDP estimates seen in
  trex_da (they come from Phi' > 1).
- The same change in `TRexSD::Phi_prime_fun_` and `TRexVD::Phi_prime_fun_`.
  trex_da, trex_gvs, trex_screening, trex_tikhonov and trex_spca reuse
  `computePhiPrime` and follow. FDP_hat can only rise, so the L-loop may calibrate
  a larger L, the T-loop may stop earlier and selections can only shrink in size.
  Results move where a selected variable had Phi' < 0, which the replay found at
  tFDR >= 0.3 and not at tFDR 0.1 in the tested cells (TLARS and TOMP, SNR 1
  and 5); the L-loop and T-loop effects need full runs.
- Tests: `TRexCoreTest.PhiPrimeKeepsNegativeValues` builds a Phi history with a
  negative Phi_prime and checks it and FDP_hat against the paper's formula. The
  Phi_prime bound checks of the core, Tikhonov, GVS and VD tests and of the R
  testthat files keep only Phi' <= 1 (`TRexVDTest.PhiPrimeIsCappedAtOne` also
  checks FDP_hat in [0, 1]). The full C++ suite (659 tests), the Python
  selector tests (172) and the R testthat files of the selector, DA, GVS,
  screening and scaling paths pass.
- R vendored copy re-synced (`bundle_for_cran.sh --check` passes).

### 2026-10-22

#### TRex-SPCA accepts the elastic net only; flaky low-memory CV budget

- `TRexSPCASelector` is defined on the elastic net, but the R control
  `trex_spca_control(gvs_type = "IEN")` and the Python docstring offered the
  informed elastic net, and the C++ core silently ran EN instead. An IEN request
  is now an error: the C++ constructor throws `std::invalid_argument` when
  `gvs_ctrl.gvs_type` is not EN (Python raises `ValueError` in `select()`), and
  `trex_spca_control()` stops for any `gvs_type` other than `"EN"`. The IEN
  example of `trex_spca_control()` is gone, the Python docstrings (binding,
  stub, wrapper) say EN only, and the Python test that ran "IEN" as EN now
  checks the error. `cv_dfmax_ratio` stays unexposed in the SPCA controls: it
  only acts on the IEN-geometry tuners, which the EN track rejects.
- `MLMemory.ElasticNetCVLowMemory`: budget 0.3 x X instead of 0.2. One
  low-memory fit needs 0.095 x X in every run, but the six sequential fits of a
  5-fold CV measured 0.12-0.23 x X for identical input (whether the allocator
  reuses the freed paths varies), so about one run in four failed. A copy of X
  would still add 1.0 x X.
- Tests: `test_trex_spca` gains `Exceptions_IENRejected` (16 tests pass),
  `test_ml_methods_memory` passes 12 of 12 repeated runs of the CV case. The R
  test that ran "IEN" as EN now checks that a hand-built IEN control list fails
  in the C++ constructor, next to a check of `trex_spca_control()`. The Python
  SPCA tests (23), the R SPCA testthat file (25 blocks) and the full C++ suite
  (658 tests) pass.
- R vendored copy re-synced (`bundle_for_cran.sh --check` passes).

### 2026-10-21

#### Settable support cap of the IEN-geometry lambda_2 tuners (`cv_dfmax_ratio`)

- The IEN-geometry tuner `ienet_cv_ccd` (`CV_1SE_IEN_CCD` / `CV_MIN_IEN_CCD`)
  stops each lambda_1 path of its reference scan once more than
  floor(`dfmax_ratio` x n_train_min) coefficients are nonzero. `TRexGVSSelector`
  and `TRexTikhonovSelector` called it without the ratio, so the cap was fixed at
  0.8 of the smallest fold's training size. The new control field
  `cv_dfmax_ratio` (default 0.8) sets it: `<= 0` disables the cap, larger values
  allow larger supports at a higher tuner cost, and a non-finite value throws
  `std::invalid_argument` at construction. The selectors now pass the tuner's
  own defaults for `max_iter` (100000) and `tol` (1e-4) explicitly, so the
  default 0.8 gives the same results as before.
- C++: `TRexGVSControlParameter::cv_dfmax_ratio` and
  `TRexTikhonovControlParameter::cv_dfmax_ratio`. Python: the same field on both
  control classes (stubs updated by hand). R: argument `cv_dfmax_ratio` of
  `trex_gvs_control()` and `trex_tikhonov_control()`, which reject a non-finite
  value as well; Rd files updated by hand.
- `lambda2_cv_diagnostics` gains `dfmax_ratio` (the ratio the IEN tuner was
  called with, as passed; 0 when no IEN-geometry tuner ran; `support_cap == -1`
  still marks a disabled cap) and `profile_at_support_cap` (the profiled
  lambda_1 optimum of the chosen lambda_2 sits on the truncation edge, and the
  reference path of that lambda_2 stopped on the support cap rather than on a
  deviance rule or the end of the path). Both are exposed in Python
  (`Lambda2CVDiagnostics`) and in the R `lambda2_cv_diagnostics` list.
- Boundary-pick warning: when the edge is the support cap it says so ("here the
  support cap (more than N nonzero coefficients, cv_dfmax_ratio = r)") and adds
  the remedy "raise the support cap (cv_dfmax_ratio)"; the other wording is
  unchanged.
- Tests: `test_trex_lambda2_guard` (GVS default and explicit 0.8 bit-identical,
  0.95 raises the cap from 43 to 51 at n = 60 with 10 folds, the ratio rides in
  the diagnostics and the GVS result, non-finite values throw; the same
  forwarding for the Tikhonov selector), `test_ml_methods_model_selection` (a
  binding cap is flagged and named in the warning, a disabled cap is not; the
  message contract), Python and R control round trips and diagnostics fields.
  All pass: the full C++ suite (657 tests), the Python GVS/Tikhonov tests (40)
  and the R GVS/Tikhonov testthat files (29 blocks).
- R vendored copy re-synced (`bundle_for_cran.sh --check` passes).

### 2026-10-20

#### Free-space check before memory-mapped files are created

- Memory-mapped files are created sparse, so a full disk only showed at a later
  mapped write and ended the process with SIGBUS (no error, no cleanup). The
  new `utils/disk_space.hpp` compares the bytes a mapping may write with the
  free space of its volume and throws `std::runtime_error` with the required
  and free GiB, the directory and a remedy instead; a volume that cannot be
  queried passes.
- `MemmapManager::initialize()` (the dummy matrices of every T-Rex selector with
  `use_memory_mapping`) checks the worst case before it creates anything: all
  files filled up to the dummy cap, K files (one if shared) of
  n x `max_dummy_multiplier` x p doubles (`requiredBytes()`). The message names
  `max_dummy_multiplier`, K and the temporary directory (TMPDIR; R sets
  `tempdir()` at load; `TempDirManager::setCustomTempDir` in C++).
- `MemoryMappedMatrix` in ReadWrite mode checks the growth of a new or enlarged
  file at its own location before creating it, so user-created designs (R
  `mem_matrix`, Python `MemoryMappedMatrix`) are covered as well.
- `TempDirManager::create` takes the description and the remedy for this
  message, `TempDirManager::baseDir()` returns the directory it creates in; the
  warm-start checkpoints keep their 5 GiB minimum with the new message.
- Test `test_utils_disk_space` (7 cases: helpers, matrix, temp dir and manager
  refuse an unfulfillable size before creating a file or directory, small sizes
  still work). R vendored copy re-synced (`bundle_for_cran.sh --check` passes).
  No result changes.

### 2026-10-08

#### Scientific references in the class documentation; master bibliography; citation files

- `references.bib` at the repository root is the master list of every paper the
  library credits (49 entries: the T-Rex method papers, the origin paper of each
  solver algorithm, the clustering, hashing, cross-validation and ridge
  references, Eigen). `tools/references/render_references.py` renders an entry
  as one plain-text line (initials and surnames, title, venue, volume, pages,
  year, DOI) wrapped for a Doxygen block, a roxygen block or a pybind11
  docstring; `references_map.json` fixes which keys each class cites, the origin
  papers first and the T-Rex paper (the greedy-pursuits paper for the greedy
  solvers) for the terminating form. No citation machinery in the sources: no
  Doxygen `\cite`, no Rdpack, no Sphinx roles.
- C++: every selector (`TRexSelector`, DA, GVS, screening, biobank screening,
  SPCA, Tikhonov), `MemoryMappedMatrix`, all 21 T-solvers, the clustering
  classes (SLINK, NN-chain, generic linkage, the dispatcher, the Lance-Williams
  coefficients, the LSH distance and update policies), the elastic-net, IEN,
  ridge and Tikhonov cross-validation tuners, the EBIC criterion, PCA, the SVD
  solver, the ridge solver and the dummy `Distribution` carry a `References:`
  paragraph in their class block. The hand-written lists of the GVS, TENET,
  TIENET, TIKNET, TMP, TGP, TACGP, SLINK, NN-chain and generic-linkage headers
  and the `@note Reference` lines are replaced by it; TCDLASSO no longer points
  to an internal note that is not in the repository, and two demo pointers are
  gone. Vendored copy in the R package re-synced (`bundle_for_cran.sh --check`
  passes).
- R: `@references` on the seven selectors, `mem_matrix` / `mem_matrix_from`, the
  21 T-solver classes, the six ML classes, the three clustering functions and
  `trex_dummy_distribution`; 40 Rd files regenerated, NAMESPACE unchanged.
  `inst/CITATION` names TRexSelectorNeo, keeps "TRexSelector Team" as the package
  author and lists the eleven T-Rex method papers with text versions rendered
  from the master file (`tools/references/make_inst_citation.py`);
  `citation("TRexSelectorNeo")` prints them.
- Python: the selectors, `DummyDistribution`, `MemoryMappedMatrix`, the T-solver
  classes, the ML classes, the clustering enums and `agglomerative_cluster` end
  their docstring with a numpy-style "References" section. The T-solver and ML
  binding helpers now set a class docstring (the classes had none, only
  `__init__` had one); stubs regenerated with pybind11-stubgen 2.5.5 against a
  pybind11 3.1.0 build (an older pybind11 found by CMake drops the typed enum
  `__eq__` / `__ne__` overloads of the committed stubs; point `pybind11_DIR` at
  3.1.0 when regenerating).
- Repository: `CITATION.cff` at the root for GitHub's "Cite this repository"
  (preferred citation the T-Rex paper, the other method papers and Eigen as
  references); the READMEs acknowledge Eigen and point to the citation files,
  the Python and R READMEs link the journal DOI of the T-Rex paper.

### 2026-09-28

#### OpenMP optional in every build; one OpenMP runtime in the R package on macOS

- C++ and Python: OpenMP is optional, as in R. `find_package(OpenMP)` without
  REQUIRED; when found, `trex_utils` and `trex_tsolvers` link `OpenMP::OpenMP_CXX`
  as before, otherwise CMake reports "OpenMP not found: building single-threaded"
  and the stubs in `utils/openmp/utils_openmp.hpp` take over (pragmas ignored,
  `omp_get_max_threads()` 1). `-DTREX_WITH_OPENMP=OFF` (default ON) forces the
  single-threaded build; Python takes it as `-C cmake.define.TREX_WITH_OPENMP=OFF`.
  A single-threaded build adds `-Wno-unknown-pragmas` (MSVC `/wd4068`), so GCC's
  one warning per inactive pragma is gone. The Homebrew LLVM libomp pin applies
  only to Homebrew's clang and when that libomp exists; MSVC keeps `-openmp:llvm`.
- Installed package config: `find_dependency(OpenMP)` only when the library was
  built with OpenMP; `TRexSelector_WITH_OPENMP` tells consumers which. A
  single-threaded install exports no OpenMP link. The same for BLAS/LAPACK:
  `find_dependency(BLAS/LAPACK)` only for a `TREX_USE_BLAS_LAPACK=ON` build
  (`TRexSelector_WITH_BLAS_LAPACK`); before, every install required them.
- R on macOS: CRAN's R has no OpenMP flags, and configure linked Homebrew's
  libomp by absolute path while `-lomp` resolved to R's bundled runtime, so two
  OpenMP runtimes were mapped. configure now probes (1) R's flags, (2) on macOS
  R's `lib/libomp.dylib` with an omp.h from Homebrew or from the mac.r-project.org
  OpenMP package in /usr/local/include (`-Xpreprocessor -fopenmp`,
  `-L${R_HOME}/lib -lomp`, the runtime data.table and RcppArmadillo load),
  (3) Homebrew's runtime alone, (4) sequential. `TREX_OPENMP=no` forces the
  sequential build and adds `-Wno-unknown-pragmas`; the automatic fallback does
  not, since R CMD check lists that flag as non-portable. configure regenerated
  with autoconf 2.73 (AC_INIT now names version 2.0.0, not 0.2.0); Makevars.win
  unchanged.
- Tests: two OpenMP stub tests failed without OpenMP (status string, the wtime
  stub returns 0 on its first call) and are fixed; `OpenMPTest.SingleThreadedStubs`
  checks the one-thread stubs. CI: `test-no-openmp` (ubuntu-24.04) builds and
  tests with `TREX_WITH_OPENMP=OFF` and fails if any target compiles with -fopenmp,
  then runs the install smoke test with OpenMP disabled for the consumer
  (`TREX_SMOKE_CONSUMER_ARGS`, new in run_install_smoke.sh), so the config of a
  single-threaded install is proven not to ask for OpenMP.
- Verified: C++ 646 of 646 with OpenMP (22 skipped) and without (24 skipped, the
  three OpenMP thread-hygiene tests; no build warnings); R 1,407 with R's runtime
  (12 threads, one libomp mapped) and with TREX_OPENMP=no (1 thread); Python 635
  with and without OpenMP; vendor check OK; install smoke tests OK without
  OpenMP, and without OpenMP, BLAS and LAPACK (consumer with all three disabled).

#### T-solvers: the held heap bytes as `memoryBytes()`, R `$get_memory_bytes()`, Python `getMemoryBytes()`

- Found in the Examples memory demo (demo_ts_perf_03: p = L = 1,000, n up to
  2,000, T = 10): the peak resident set of a child process is no measure there.
  libomp resets the thread count in every forked child on macOS (the
  "single-threaded" children ran on 12 threads), and a spawned R or Python
  interpreter serves the sub-MiB solver allocations from pages it already holds
  (R read about 0 MiB per solver). The library now reports the memory itself, so
  the demo can run in one process per language.
- `TSolver_Base::memoryBytes()` (virtual, const, noexcept) sums the heap bytes of
  the state a solver holds: the y copy, residual, correlations, Cholesky factor,
  sparse path and running coefficients, diagnostics, index sets, the writer's
  means and norms and every reservation (vectors by capacity, Eigen objects by
  size). The classes with own containers add theirs (TLARS, TIENET, TIKNET, TOMP,
  TGP, TACGP, TMP, TOOLS, TIKOMP, TCDLASSO, TCDIENET, TCDTIKNET and the augmented
  wrappers); T-LASSO, T-Stepwise, T-Stagewise, T-ENET, T-NCGMP, T-AFS and T-CDENET
  inherit. Not counted: the borrowed X and D (readers and writers alike), the
  temporaries inside a step and the object itself (sizeof, about 3.3 kB with the
  tie-break engine). The coefficient lookup map is an estimate (bucket array plus
  four words per entry). A call is O(members + steps); nothing runs on the hot
  path, no member is added and checkpoints are unchanged.
- The report counts the up-front reservations as they are: `dummies_at_step_` and
  the lambda sequences (LARS, CD) hold 8 min(max_actives, row bound) + 1 entries
  (T-AFS divides by rho), 70 % of T-LARS at n = 2,000 (256 of 367 kB) and 94 % of
  T-AFS with rho 0.1 (1,279 of 1,361 kB). T-CDLASSO keeps its Gram rows and its
  continuation cache after a step; they are counted too. The augmented EN
  wrappers count their owned augmented copies (8 (n + p + L)(p + L + 1) bytes for
  TENETAug), the diagnostic mirror, the inner solver object and
  `inner_->memoryBytes()`; the inner X and D view the owned copies, so nothing is
  counted twice.
- `solver_utils/memory_bytes.hpp`: `bytesOf()` for vectors (capacity, nested
  heap), dense and sparse Eigen objects, strings and the hash-map estimate; the
  products go through `checked_bytes`.
- Bindings: R `TSolver_Base$get_memory_bytes()` returns a double (a byte count
  overflows R integers at 2 GiB), Python `getMemoryBytes()` exists on every
  solver. RcppExports, the Rd pages and the T-solver stubs are regenerated
  (pybind11 3.1.0, pybind11-stubgen 2.5.5); the vendored copy is re-synced.
- Against the allocator (macOS malloc zones, the 15 Examples demo solvers as
  precentered readers, p = L = 1,000, T = 10): `memoryBytes()` is 88-92 % of the
  bytes in use at n = 50 and 93-98 % at n = 2,000, the rest being the solver
  object and the allocator's block rounding. The peak inside a step is 1.04-1.67x
  the held state at n = 50 and 1.02-1.29x at n = 2,000.
- Tests: C++ 645 of 645. `test_tsolvers_memory` (52): exact hand counts at
  construction for T-LARS, T-OMP, T-OLS, T-AFS (rho 0.5), T-CDLASSO and TENETAug,
  growth bounds after a step, doubling n moves only the two n-vectors, a writer
  holds 16 (p + L) bytes more than a reader, every solver reports a positive and
  growing value, the checkpoint is byte-identical. `test_tsolvers_memory_peak`
  (21): a counting allocator (malloc zones on macOS, `__libc_*` on glibc, skipped
  elsewhere and under sanitizers) bounds peak / held per family; measured up to
  1.45 (LARS), 1.20 (OMP, AFS) and 4.3 (CD, whose certified localization builds
  the restricted Gram for an eigen-solve). Verified on Linux (GCC 13, glibc 2.39)
  as well. R 1407 expectations, Python 635.

### 2026-09-27

#### T-solvers: selection read from the coefficient path, the fixed default tie seed, IEEE Examples

- `cdiagnostics::selected_variables()`: the selection of a fitted solver as the
  T-Rex selector reads it, the variables with |beta_j| > machine epsilon at the
  last recorded step, split into predictors and dummies (active ones in
  active-set order, then the frozen ones). `print_selection()` and
  `print_selection_quality()` use it; they listed the active set, which
  under-reported T-Stagewise (one demo run: 32 active, 44 with a coefficient,
  four true variables near 2.7 among the frozen ones). Frozen variables are
  printed on a line of their own; for the other solvers the output is unchanged.
  The TSTAGEWISE_Solver documentation states the frozen coefficients.
- `SolverOptions::tie_seed` defaults to 0: direct solver runs are reproducible
  also where exact ties occur (T-LASSO at T = 50 changed in 1 of 500 demo runs
  between repetitions with the random_device default). A negative seed keeps the
  nondeterministic seeding; the T-Rex selectors pass their seeds explicitly.
- Cycling at saturation (T-Stagewise through removals and re-entries up to the
  step limit, T-LASSO more mildly) is part of these solvers and is left as is.
- The Examples compile their demos without `-ffast-math`, as the library: the
  header-inline library code they instantiate stays IEEE 754 conformant, and demo
  numbers are bit-comparable with the library builds.
- Solver identities over full paths (Examples cpp/tsolvers/README.md, measured on
  demo_ts_perf_01, 100 runs to T = 100): T-OMP = T-AFS (rho 1) = T-NCGMP (fully
  corrective) bit for bit; T-Stepwise the same steps as T-OMP (coefficients within
  1.1e-12); T-MP = T-NCGMP (line search) in every step (coefficients within
  2.1e-14); T-LASSO = T-LARS bit for bit up to the first T-LASSO drop, T-Stagewise
  within 2.7e-13 up to its first NNLS removal.
- Tests: C++ 572 of 572 (new: `SelectedVariablesReadTheCoefficientPath`,
  `TStagewiseSelection.FrozenCoefficientsAreSelected`,
  `DefaultTieSeedIsReproducible`), R and Python check the default seed.

#### T-solvers: T-NCGMP stopping rules, augmented EN degrees of freedom, install timestamps

- T-NCGMP line search is T-MP step for step (Locatello et al. 2017, Alg. 4 with
  L = 1) but ran without an active-set cap for 20 x (p + L) steps, so at T = 100
  in demo_ts_perf_01 it ended with about 106 selected variables against 54 for
  T-MP. It now stops by T-MP's rules (`effective_n_` distinct atoms,
  8 x min(`max_actives_`, `effective_n_`) steps); the fully corrective variant keeps
  T-OMP's. On the demo setup (100 runs, T up to 100) the line-search actions equal
  T-MP's in every run, the coefficients to 2e-14 (T-NCGMP divides the step by
  `||x_j||^2`, 1 up to rounding on normalized columns).
  `NCGMPVariantsMatchMPAndOMP` pins the full paths of both variants; the
  precentered contract test no longer exempts T-NCGMP from the n - 1 cap.
- TENETAug and TIENETAug reported the degrees of freedom of their inner solver,
  which runs intercept-free on the augmented system for lambda2 > 0, so the
  intercept was missing even with intercept = true. The wrappers add it
  (intercept or precentered), as the pathwise TENET and TIENET count it; the
  TENET / TENETAug and TIENET / TIENETAug parity tests compare the DoF.
- Install timestamps: `file(INSTALL)` gives every installed header the
  modification time of its source. A consumer object compiled after a header
  edit but before the install looked newer than the changed header, was not
  rebuilt, and the changed class layout corrupted its heap (seen in a scratch
  benchmark after the T-OMP / T-OLS members were added). `cmake --install` now
  records the SHA-256 of the header tree before pruning it and stamps new or
  changed files with the install time; unchanged headers keep theirs (verified:
  fresh install 106 files, repeat install 0, one altered header 1; the install
  smoke test passes).
- On a saturating design TCDLASSO can hit its sweep budget in `solveAtLambda`,
  after which its working active set runs ahead of the last recorded step
  (support 16, working set 18, n = 20); the recorded path and its DoF are
  consistent. Noted, not changed.
- R glue: the comment sweep had missed `R/TRexSelectorNeo/src/rcpp_*.cpp` and
  `TRexSelectorNeo_types.h`; 23 plan references, work-package tags and date
  stamps reformulated as the technical statement.

#### T-solvers: T-OLS scoring in one pass per step, the T-OMP refit, and `precentered`

- Found in the Examples performance demo (demo_ts_perf_01: n 100, L = p = 300,
  500 runs): T-OLS took 1.25 ms to T = 1 and 82 ms to T = 100, against 0.17 and
  2.50 ms for T-OMP. The scoring re-orthogonalized every candidate against the
  whole active set at every step (`h_j = X_A^T x_j` and a triangular solve per
  candidate), `O((p + L) n k^2)` per path; 97 % of the T-OLS time.
- T-OLS keeps the squared projected norms `||P_perp x_j||^2` of all candidates and
  downdates them by `(q^T x_j)^2` for each new direction `q = X_A R^{-1} e_k` of the
  active span, fused into the correlation pass: one `O(n (p + L))` pass per step,
  the modified Gram-Schmidt form of OLS (Blumensath & Davies, OMP vs. OLS) without
  an orthogonalized copy of the dictionary. 82 -> 2.9 ms to T = 100, 18.5 ->
  1.2 ms to T = 20, 1.25 -> 0.28 ms to T = 1 (1.3-1.6x T-OMP). The path equals the
  from-scratch score bit for bit up to n - 1 active variables (500 of 500 demo
  runs; pinned by `TOOLSScoring.DowndatedNormsMatchFromScratchProjection`); the
  norms are serialized, so a resumed solver continues bit for bit.
- T-OMP: `updateActiveSet()` no longer copies `R_` as a backup before
  `updateR()`, which never mutates it (T-AFS and TIKOMP already skipped the
  copy), and the refit caches `X_A^T y` in active-set order. 2.50 -> 2.13 ms to
  T = 100 at demo conditions (per core 2.30 -> 1.83 ms); paths bitwise unchanged
  (T-OMP, TOOLS and TIKOMP share the refit).
- `SolverOptions::precentered` (R `tsolver_options(precentered = )`, Python
  `SolverOptions(precentered=)`): the caller centered X, D and y. The solver
  counts the intercept as with `intercept = true` — the active set is capped at
  n - 1, the degrees of freedom and Cp include the intercept — without touching
  the data. Before, a reader on centered data allowed n active variables; at
  saturation the n-th entered as a noise pick through the machine-epsilon
  collinearity check and blew up the refit (100 demo runs at T = 100: T-LARS 98
  runs, coefficients up to 4.4x; T-OMP / T-AFS 76 runs, 7.6x; T-OLS 55 runs,
  coefficients 5e5). The T-Rex dispatch (`buildRunnerConfig`) and the GVS K-loop
  set it in every ScalingMode except NONE; the augmented EN wrappers pass it to
  the inner solver only on the lambda2 = 0 collapse (the augmented rows are not
  centered). The elastic nets with lambda2 > 0 and the line-search T-NCGMP keep
  running without the cap. Contract test for all 18 AD solvers:
  `PrecenteredCountsInterceptLikeIntercept` (same path, DoF and Cp as
  `intercept = true` on exactly centered data).
- With `precentered` left false every other solver path is bitwise unchanged
  (12 solver configurations, 100 demo runs, actions, DoF and coefficients).
- Tests: C++ 569 of 569, R 282 expectations, Python 611.

### 2026-09-26

#### CRAN readiness: the as-cran result, and the Linux installed size

- `R CMD check --as-cran` on macOS (R 4.6): Status 1 NOTE, the "new
  submission" one every first submission gets; tarball 1.7 MB, installed
  11.8 MB, examples (also `--run-donttest`), tests, both manuals and the
  vignette OK; install 323 s, vignette rebuild 158 s.
- The 292 MB installed size seen in the Ubuntu run was debug information,
  not code: R compiles with `-g` on every platform, macOS keeps the DWARF
  in the object files (the shared object is 6.8 MB), ELF platforms link
  the DWARF of the 48 Eigen-templated translation units into the shared
  object. The generated `src/Makevars.in` now strips it after linking on
  Linux (`all: $(SHLIB) strippedLib`, the CRAN-accepted post-link idiom of
  rstan and prophet; no compiler flag is overridden; a no-op elsewhere).
  Measured in the provisioned Ubuntu image: shared object 5.6 MB,
  installed package 7.1 MB. `Makevars.win` is unchanged; the templates in
  `bundle_for_cran.sh` are plain ASCII.
- Still to do before a submission: a precomputed vignette (2.6 min of
  simulations at check time), win-builder for Windows and R-devel, and
  the release from the public main repository.

### 2026-09-25

#### Linux verification of f390bfc (OrbStack): one budget, one locale

- The three Ubuntu jobs on the committed f390bfc: C++ 548 of 549, the R
  suite, `R CMD build`, `R CMD check` (the three known environment NOTEs),
  Python 610, the install smoke, and the cp312 manylinux_2_28 x86_64 wheel
  with its in-container tests — all green, except:
- `MLMemory.RidgeCV` measured 4.50 X on Ubuntu (Eigen 3.4) against the
  4 X budget set on macOS (Eigen 5.0): the Jacobi SVD keeps two internal
  copies of the fold under 3.4 (the scaled copy and the QR preconditioner)
  and one under 5.0. The budget is version-dependent now (4 X / 5 X).
- `R CMD check` reported a WARNING in the syntax check because a bare
  `ubuntu:24.04` image has no `en_US.UTF-8` locale; the stage script
  installs `locales`, generates it and runs the check under it.

#### ML methods: zero-copy harness and the read-only binding boundary (Tier A)

- Ground rule (Fabian): no binding copies X, D or a memory-mapped matrix;
  full copies of the design are avoided wherever they are not needed, and
  functionality is preserved at 100 %. Plan and tiers:
  notes/ZERO_COPY_PLAN.md; inventory: notes/R_PACKAGE_ASSESSMENT.md.
- Harness. `test_ml_methods_reference.cpp` runs every ML core on three
  fixed shapes and compares every output byte for byte against a reference
  recorded outside the repository (`TREX_ML_REF_DIR`; skipped when unset,
  recorded on first use); `tools/zero_copy_reference.{R,py}` do the same
  for the R and Python surfaces (`record` / `compare`). `test_ml_methods_memory.cpp`
  measures the peak-memory growth of each core in units of X on a wide
  500 x 8000 design and pins the current budgets: ridge CV 4.55 X, elastic
  net 1.09 X, elastic net CV 2.17 X, SVD 0.35 X, ridge 0.33 X, PCA 0.35 X,
  scalers 0.03 X (one process per test; ctest does that).
- R binding (Tier A, bit-identical): the eight ML entry points that took
  `const Eigen::MatrixXd&` — and therefore copied X in full on every call
  (RcppEigen converts only to a mutable map) — take the R matrix and build a
  read-only `Eigen::Map<const>` that binds to the cores' `Ref<const>`:
  `ridge_cv_fit`, `enet_fit`, `enet_fit_grid`, `enet_predict`, `enet_cv_fit`,
  `svd_compute`, `pca_transform`, `ridge_solve`. New memory-mapped entry
  points through the const map (read-only files accepted): `enet_fit_mmap`,
  `enet_fit_grid_mmap`, `enet_predict_mmap`, `enet_cv_fit_mmap`,
  `svd_compute_mmap`, `ridge_solve_mmap`, `pca_transform_mmap`, and
  `pca_create_mmap` / `pca_restore_mmap` (readwrite: the file is centered in
  place). The R6 classes route `mmap_matrix` inputs to them instead of
  reading the whole file through `as.matrix()`; `pca_create` pins X in the
  XPtr protection slot. R and Python references identical; new R tests
  compare every mmap path with the in-memory path bit for bit.
- Python (Tier A): `agglomerative_cluster` takes `Ref<const MatrixXd>`
  instead of `const MatrixXd&` (no copy of a Fortran-ordered array).

#### ML cores: copy fusion (Tier B, bit-identical)

- Ridge CV: the gathered training fold is standardized in place instead
  of into a second matrix (the two passes round exactly like the former
  fused expression): peak 4.55 X -> 3.64 X on the wide design; the Jacobi
  SVD's own copies remain.
- Elastic net: the gathered CV fold becomes the fit's working copy
  (`fit_owned` / `preprocess_owned`, centred and standardized in place)
  instead of being copied a second time: elastic-net CV 2.17 X -> 1.37 X.
  A fitted `enet_gaussian` releases its centred working copy after the
  path is solved (`predict` and the accessors read the p x K path only),
  so a fitted object holds p x K, not n x p.
- Ridge: the Cholesky factorization runs in place in the Gram / kernel
  matrix (`LLT<Ref<MatrixXd>>`): one p x p (or n x n) instead of two; the
  rare LDLT fallback rebuilds the matrix from X (a second pass, no copy).
- PCA: `PCA::readOnly(X, M)` fits a const matrix or a read-only
  memory-mapped file without writing (a named factory, so `PCA(X, M)` keeps
  centering and normalizing in place); `restore()` may be called before
  `fit()` (the preprocessing happens at construction; it used to throw),
  is idempotent, and checks that it is given the constructor's matrix; the
  destructor writes X back when `restore()` was never called, and the duty
  travels with a move (the T-solver rule; the Python docstring that
  claimed this is true now). X stays pinned in the R XPtr protection slot
  and by Python's keep_alive.
- Scalers: `fit()` takes a read-only reference, so the statistics can be
  fitted on a read-only memory-mapped file in R and Python (the in-place
  transforms still need a writable mapping).
- Clustering (R): the transpose copy on the in-memory path stays, on
  purpose — the engine clusters columns and the R surface clusters rows,
  and a lazy transpose would make every object a strided row; the comment
  that blamed undefined behaviour on the lazy transpose described an
  NN-chain bug the core fixed in June. The memory-mapped path reads the
  file through the const map (read-only mappings accepted).
- Verified: the 21 C++ reference cases, the R and Python references and
  all three suites are identical / green after every item.

#### ML cores: low-memory engines (Tier C, opt-in; the defaults stay bit-identical)

- Elastic net and its CV (`enet_gaussian(bool low_memory)`,
  `enet_cv_ccd(bool low_memory)`; R `MLElasticNet$new(low_memory = TRUE)`,
  `MLElasticNetCV$new(low_memory = TRUE)`; Python
  `ElasticNet(low_memory=True)`, `ElasticNetCV(low_memory=True)`): the
  coordinate descent runs on the raw X through the caller's view — a
  read-only memory-mapped file included — with the centring carried as a
  scalar residual offset (folded into the residual once per sweep, which
  keeps the training residual mean-zero and the dot products free of the
  cancellation a large column mean would cause) and the standardisation as
  a per-column scale; the CV folds are 0/1 masks and the held-out rows are
  predicted row by row. No allocation of the size of X: 1.09 X -> 0.09 X
  (path) and 1.37 X -> 0.15 X (CV) on the wide design. Same estimator,
  same grid, same deviance rules; the two engines agree to rounding (about
  1e-12 in the coefficients; the tests pin 1e-7), so a CV pick can differ
  only on a flat curve. The default engine is unchanged and bit-identical.
- Ridge CV (`ridge_cv_svd(bool low_memory)`; R `MLRidgeCV$new(low_memory
  = TRUE)`; Python `RidgeCV(low_memory=True)`): the dual (kernel) fold
  engine. The n_tr x n_tr kernel of the standardised training fold and the
  n_test x n_tr cross kernel are accumulated from column blocks of X
  standardised on the fly (read in place), eigen-decomposed, and the ridge
  path is evaluated on the held-out rows as K_te U diag(1/(s^2+lambda)) U^T y
  — no gathered fold, no p-dimensional coefficients, the SVD route's rank
  rule. 3.64 X -> 0.19 X on the wide design; memory O(n^2) instead of
  O(n p), the route for p >> n. Agreement with the SVD route to 1e-7 on
  the CV curve and identical picks in the tests; the kernel carries the
  squared condition number, so on ill-conditioned tall designs the default
  SVD route is the more accurate one.
- SVD dispatch thresholds exposed (`SVDSolver(min_dim_thresh, block_size)`
  in Python, `MLSVD$new(min_dim_thresh, block_size)` in R; defaults
  unchanged): lowering `min_dim_thresh` selects the randomized, block-wise
  path — two passes over X, no copy — for smaller designs; it is the route
  for a large memory-mapped X and is accurate for a decaying spectrum (the
  tests pin 1e-4 on the retained singular values), not for a flat one.
- Ridge `solve` on a memory-mapped X needs no new engine: the Gram or
  kernel matrix is accumulated from the map (Tier A's `ridge_solve_mmap`).
- Peak-memory budgets (`test_ml_methods_memory.cpp`), wide 500 x 8000:
  ridge CV 3.64 X (kernel engine 0.19 X), elastic net 1.09 X (raw engine
  0.09 X), elastic-net CV 1.37 X (raw engine 0.15 X), SVD 0.35 X, ridge
  0.31 X, PCA 0.35 X, scalers 0.03 X.

#### R surface catch-up and small utilities (5.4, 5.5)

- T-solvers (R6 base): `get_residuals()`, `get_beta_path()` (step 0
  included, Python's layout), `get_cp_with_sigma()`, `solver_type_to_string()`,
  `get_dropped_indices()`, `get_active_predictor_indices()`,
  `get_active_dummy_indices()`, `get_num_actives()`, `get_dummy_start_index()`,
  `is_connected()`, `set_tolerance()`, `set_tie_seed()`,
  `set_exchangeable_tie()`, `get_warnings()` (the already-preprocessed
  warning is readable now), `clear_warnings()`. Family getters:
  `TLARS_Solver$get/set_kahan_refresh_interval()`, `TENET_Solver$get_alpha()`,
  `TIKNET_Solver` / `TIKOMP_Solver$get_tikhonov_k()` (a `dgCMatrix`),
  `TCDSolver_Base$get_kkt_violation()`. `reconnect` is not bound in R: an
  R6 solver is bound to its matrices at construction.
- Selectors: active bindings `tFDR`, `K`, `max_num_dummies`, `max_T_stop`,
  `stagnation_check`, `num_selected`, `num_dummies` (new C++ getter
  `TRexSelector::getNumDummies()`, also bound in Python as
  `TRexSelector.num_dummies`); DA `cor_coef`; GVS `hc_method_used`.
- ML: `MLElasticNet$n_nonconverged()`; Python `RidgeCV.interpolates()`,
  `RidgeCV.selection_at_grid_edge()`, `ElasticNetCV.selection_at_grid_edge()`,
  `ElasticNetCV.grid_truncated()`.
- Utils: `trex_get_max_threads()` / `trex_set_num_threads()` (the OpenMP
  thread count of the backend); `mmap_matrix_size` returns a double (an
  int overflowed above 2^31 - 1 elements); `mem_matrix_from()` coerces an
  integer matrix explicitly instead of through a hidden binding copy.

#### Selectors: memory-mapped Biobank and SPCA, restore(), results wrapped once

- Biobank screening and sparse PCA on a memory-mapped X: the R6 classes
  used to read the whole file into RAM through `as.matrix()`. New entry
  points `trex_biobank_screening_{1d,2d}_mmap_create` and
  `trex_spca_select_mmap` map the file directly (readwrite: the inner
  selectors normalize / center it in place and restore it); the R6 classes
  route `mmap_matrix` inputs to them. New R tests compare the mmap and
  in-memory selections exactly.
- `TRexSelector::restore()` (C++, R `$restore()`, Python `restore()`):
  gives X back before `select()` — the constructor normalizes X in place,
  and until now an unselected selector handed it back only from its
  destructor (in R and Python: the garbage collector). Idempotent, a no-op
  after `select()`; a restored selector refuses to run (`select()` throws),
  including the screening selector's own `select()`. Inherited by every R6
  selector class.
- Results wrapped once: the selector's `phi_mat`, `fdp_hat_mat` and `r_mat`
  (T_stop x p) were copied twice per access; the DA `*_array_BT` results
  (rho x T_stop x p) three times (a vector of matrices by value, the wrap,
  `simplify2array`). They are now wrapped once from the const reference,
  the DA arrays built directly as R arrays of the same shape.
  `TRexSPCA::select()` returns a const reference to the stored result, so
  the bindings wrap Z and V once (`auto res = spca.select()` still copies).
- `trex_da_to_base_ptr` (unused from R) pins the owning pointer in its
  protection slot instead of returning an unprotected non-owning view.

#### T-solvers: shared-buffer claim and the in-place writer/reader contract

- Finding (Examples repo, `demo_ts_05_tstagewise` in C++): the checkpoint
  round trip reported "Paths differ" from step 21 on. Not a solver bug: the
  demo constructed the reference solver, the checkpoint solver and the
  resumed solver with `normalize = true, intercept = true` on the SAME
  Eigen maps, so X and D were centered and scaled in place three times. A
  second in-place transformation is not idempotent (it moves the data by
  rounding, RSS difference 9e-13), and the stagewise near-ties downstream
  resolve differently. Pre-scaling once in front and running the solvers
  as readers gives bit-identical paths.
- The contract, now written on `TSolver_Base::restore()` (C++), on every
  Python constructor and on `tsolver_options()` / `TSolver_Base` (R): a
  solver constructed with `normalize = true` or `intercept = true` is a
  WRITER that transforms X and D in place, keeps the statistics, and holds
  a claim on both buffers until `restore()` or destruction, both of which
  write X and D back; a solver constructed with both false is a READER that
  runs as constructed and never touches the buffers; a solver resumed from
  a checkpoint is a reader that expects the buffers in the saved state (so
  the writer that saved it stays alive, or the pipeline pre-scales once in
  front and runs readers); y is never written (the solver centers an
  internal copy).
- The claim is executable: `tsolvers/ad/solver_utils/buffer_registry` (a
  mutex-guarded set of buffer pointers, RAII `BufferClaim`) is shared by the
  T-solvers and the T-Rex selector, which moved its private registry there.
  A second writer on a claimed buffer, T-solver or selector, throws
  `std::runtime_error` (Python `RuntimeError`, R error) with the remedy:
  pre-scale once and construct readers, `restore()` the holder, or let it
  go out of scope. A writer that finds its input already centered and
  unit-norm (every column within 1e-10) records a warning (`getWarnings()`)
  and continues.
- `restore()` is idempotent and a no-op for readers and resumed solvers
  (`holdsPreprocessed()`); the former unconditional inverse scaled and
  shifted the data a second time on a second call. It now also checks that
  the passed X and D are the buffers the solver was constructed on. The
  destructor writes back a writer that was never restored, which also
  covers a derived constructor that throws after the base preprocessed
  (`TENET` with a negative `lambda2` used to leave X normalized). The
  write-back duty travels with a moved solver.
- R binding rewritten zero-copy: the R6 T-solvers used to copy X and D into a
  private holder (`TSolverRcpp`, also for a memory-mapped X, which was read
  into RAM). They now map the R matrix (double storage) or the mmap file
  directly, pin the R objects in the XPtr protection slot, and follow the
  contract: a writer preprocesses the caller's matrix or file in place, the
  new `$restore()` writes it back and releases the claim, the GC finalizer
  writes back a writer that was never restored, `$load()` into a writer
  keeps its write-back duty (the archived statistics are the same). The
  stale copying holder in `TRexSelectorNeo_types.h` (a second definition of
  the same struct, included by `RcppExports.cpp`) is the single definition
  now.
- R `get_actions()` fixed: the C++ solver already records the 1-based
  signed lars codes, and the R6 method shifted them by one more, so
  `r_index = TRUE` returned 2-based codes and `r_index = FALSE` the 1-based
  ones it documented as 0-based. `r_index = TRUE` (default) now returns the
  codes as recorded; `r_index = FALSE` returns the 0-based magnitudes
  (`abs(a) - 1`, sign dropped: a 0-based signed code cannot distinguish the
  addition from the removal of the first variable).
- Tests: `test_tsolvers_buffer_guard.cpp` (registry primitives; second
  writer throws across families; intercept-only and normalize-only claim;
  `restore()` idempotent, readers and resumed solvers never write back;
  destruction writes back, also after a throwing derived constructor; moves
  transfer claim and duty; readers and loaded solvers never claim; the
  already-preprocessed warning; the selector/solver shared registry; the
  pre-scaled shared-buffer checkpoint round trip is bit-identical). The CD
  and Tikhonov checkpoint tests keep the writer alive across the resumed
  run. R: `test-tsolvers-inplace.R` (in-place change visible on the R matrix
  and in the mmap file, second writer errors, readers coexist, `$restore()`
  idempotent and path kept, GC write-back, `$load()` into a writer restores,
  pre-scaled readers bit-identical); `test-tsolvers.R` restores each writer
  and runs the 22-solver checkpoint round trip on pre-scaled readers with
  exact equality. Three Python tests that rebound a writer in a loop now
  release it first.

#### Linux verification (OrbStack): two platform-bound tests, broken Rd pages

- The three Ubuntu CI jobs were reproduced in an `ubuntu:24.04` container
  (GCC 13, Eigen 3.4, R 4.3.3, Python 3.12) on the committed tree, plus the
  install smoke, `R CMD check` and the cibuildwheel manylinux_2_28 x86_64
  wheels with their in-container test run. Everything passed except:
- Two C++ tests calibrated on macOS data: `std::normal_distribution` and
  `std::rand` (behind `Eigen::Random`) are implementation-defined, so the
  same seed draws different data under libc++ / macOS libc and libstdc++ /
  glibc. `EnetCvCcdTest.KeepsGlmnetLambdaRuleAndDetectsGridFloorPin` now
  asserts the wide-versus-pinned ratio with a margin both platforms clear
  (1.2; observed 1.9 on macOS, 1.32 on Linux), and
  `TSolverTikTest.SerializeLoadContinueAcrossDropRecovery_TIKNET` probes a
  small seed range until a design yields a checkpoint mid-recovery instead
  of relying on seed 12. Both pass on both platforms.
- Three R help pages were unparseable: an apostrophe in
  `\code{lambda2 * beta' K beta}` opens an R string literal in Rd (the
  TIKNET, TIKOMP and TCDTIKNET pages; now `t(beta) K beta`), a bare
  `[0.25, 4]` became a broken link and `\ldots` sat inside a `\code{}` on
  the `trex_control` page. CI never saw this because the R job installs
  with `--no-docs` and does not run `R CMD check`; the check step is added
  to the workflow.

#### Python: one subpackage per dummy mechanism, and the Tikhonov selector

- `trex_selector_neo.tsolvers.ad.{lars_based, omp_based, afs_based, cd_based}`
  with `SolverOptions`, `ScalingMode` and `GroupPenaltyVariant` under
  `tsolvers.ad`, and `trex_selector_neo.trex_selector_methods.ad` with every
  selector, mirroring `cpp/src/{tsolvers, trex_selector_methods}/ad`; the
  compiled extension carries the same level (`_core.tsolvers.ad`,
  `_core.trex_selector_methods.ad`). The package root keeps re-exporting the
  AD selectors as the everyday spelling; the `vd` / `sd` families will be
  reachable only through their subpackage. Breaking for
  `from trex_selector_neo.tsolvers.lars_based import ...` and
  `from trex_selector_neo.tsolvers import SolverOptions` (insert `.ad`); R
  needs nothing (flat namespace, group words).
- `TRexTikhonovSelector` is bound: `TRexTikhonovControlParameter` (the p x p
  penalty as a dense `tikhonov_K` array converted to sparse internally, or
  `GROUP_CENTERING`; the lambda_2 rule; the pilot knobs; cluster-aware
  dummies), the enums `TikLambda2Method`, `PilotStatistic`,
  `TikPenaltyStructure`, the records `Lambda2PilotResult` / `Lambda2PickInfo`,
  the builders `gamma_to_k` and `build_group_centering_k`, and the wrapper
  with `lambda2_used`, `lambda2_cv_diagnostics` and `lambda2_pilot`. The base
  control merges as in R (a non-Tikhonov `solver_type` warns and becomes
  TCDTIKNET). Every selector R has is now in Python.

#### GVS K-loop: per-experiment tie-break seed

- The in-memory GVS K-loop now derives a deterministic `tie_seed` per
  experiment from the selector seed, as the base ExperimentRunner does.
  Inert unless the exchangeable-tie band is on (`exch_tie_alpha > 0`); with
  it on, a seeded GVS run is reproducible instead of drawing tie-breaks from
  `random_device`.

### 2026-09-24

#### Voting ties: exact vote counts and a single-division voting grid

- The classical experiment runner accumulated Phi as K additions of 1/K. The
  rounding residue (15 x 0.05 = 0.75 + 1 ulp) decided the strict `Phi > v`
  comparison at the ties the voting lattice makes routine, because the grid
  `0.5, 0.5 + 1/K, ...` lives on the same 1/K lattice by design (R's
  `seq(0.5, 1 - eps, by = 1/K)`). The runner therefore selected a variable
  that sat exactly on a grid point; the GVS K-loop, which divides exact
  counts once, and R's `rowMeans()` did not. One such tie flips the L-loop
  stop, which is how `TRexTikhonovSelector` and `TRexGVSSelector` came to
  stop at different L on the same dummies (the divergence pinned since
  2026-08-25; the dummies and the per-experiment paths were bit-identical).
- Fix: `ExperimentRunner::aggregateResults` accumulates exact counts and
  divides by K once (Phi is the correctly rounded m/K), and
  `createVotingGrid` computes every point as one division (K + 2i)/(2K), so
  a mathematical tie yields the identical double and is excluded, as the
  definition and R do. Affects every selector on the runner (classical, DA,
  screening, SPCA, Tikhonov) only where a variable's vote share equals a
  grid point exactly; such variables are no longer selected at that
  threshold. The equivalence test beyond L = p is enabled (decision 9 in the
  plan is closed: there was no convention difference).

#### Beyond architecture: one folder per dummy mechanism (breaking, C++ only)

- `cpp/src/tsolvers/` and `cpp/src/trex_selector_methods/` each hold three peer
  folders, `ad/` (augmented dummies: the classical T-solvers and every T-Rex
  selector, with `trex_utils`), `vd/` (virtual dummies: `vd/` solvers, `trex_vd`)
  and `sd/` (sparse dummies: `sd/` solvers, `trex_sd`). The families share no
  code, and no class serves more than one mechanism; a fourth mechanism would be a
  fourth sibling. Placement rule: a file lives at the level of its lowest common
  user (`TSolver_Base`, `SolverOptions`, `solver_utils/` and all of `trex_utils/`
  are AD-only today; `VD_Base` and `SDTSolver_Base` are standalone roots).
- Namespaces follow the folders: `trex::tsolvers::ad::{linear_model::…,
  solver_utils::…, TSolver_Base, SolverOptions, ScalingMode, …}`,
  `trex::tsolvers::vd`, `trex::tsolvers::sd` (the SD solvers were declared inside
  the AD subnamespaces before; `sd_calibration` is `sd::calibration`),
  `trex::trex_selector_methods::ad::{trex_core, trex_da, trex_gvs, trex_screening,
  trex_spca, trex_tikhonov, utils::…}`, `…::vd::trex_vd`, `…::sd::trex_sd`.
- Umbrellas: `tsolvers/ad.hpp` (was `lm_tsolvers.hpp`), `tsolvers/vd.hpp`,
  `tsolvers/sd.hpp`; `tsolvers/tsolvers.hpp` still means the classical family.
  Installed header paths move with the tree (`TRexSelector/tsolvers/ad/…`,
  `TRexSelector/trex_selector_methods/ad/…`).
- The AD alias for the solver dispatch is `disp` (was `sd`, which now names the
  sparse-dummy family). Tests and validation programs mirror the layout
  (`test_tsolvers/{ad,sd}/`, `test_trex_selector_methods/{ad,vd}/`,
  `validation/{tsolvers,trex_selector_methods}/ad/`).
- R and Python: the glue includes and namespaces follow; no exported name changes.
  `bundle_for_cran.sh` excludes the `vd` and `sd` folders and umbrellas (four
  patterns, was five).

#### R namespace: one prefix per group (breaking)

- The exported symbols now follow one rule: functions and constant lists carry the
  group prefix (`trex_`, `tsolver_`, `ml_`, `mem_`), R6 classes the group word
  (`TRex*Selector`, `T*_Solver`, `ML*`). Renamed: the ML classes `ZScoreScaler`,
  `LpNormScaler`, `RidgeSolver`, `RidgeCV`, `ElasticNet`, `ElasticNetCV`,
  `SVDSolver`, `PCA` to `MLZScoreScaler`, `MLLpNormScaler`, `MLRidge`, `MLRidgeCV`,
  `MLElasticNet`, `MLElasticNetCV`, `MLSVD`, `MLPCA`; `agglomerative_cluster`,
  `cut_tree`, `LinkageMethod`, `DistanceMetric` to `ml_agglomerative_cluster`,
  `ml_cut_tree`, `ml_linkage_method`, `ml_distance_metric`; the metrics
  `compute_fdp`, `compute_tpp`, `compute_precision`, `compute_recall`,
  `compute_fdp_dense`, `compute_tpp_dense` to `trex_fdp`, `trex_tpp`,
  `trex_precision`, `trex_recall`, `trex_fdp_dense`, `trex_tpp_dense`;
  `gamma_to_k` to `trex_gamma_to_k`; `mmap_matrix` and `convert_to_memory_mapped`
  to `mem_matrix` and `mem_matrix_from` (the S3 class `mmap_matrix` and its methods
  are unchanged). `TSolver_Base`, `TCDSolver_Base` and `get_ptr` are internal now.
- Every help page lists its group ("Other T-solvers: ..."), `?TRexSelectorNeo`
  presents the four groups, and `_pkgdown.yml` indexes the reference by them.

#### The CD family, native TIENET, TIKNET and TIKOMP as R6 and Python solvers

- R: `TCDLASSO_Solver`, `TCDENET_Solver`, `TCDIENET_Solver`, `TCDTIKNET_Solver`
  (sharing the CD getters through `TCDSolver_Base`), `TIENET_Solver`,
  `TIKNET_Solver`, `TIKOMP_Solver`, all on `$new(X, D, y, [groups | tikhonov_K,]
  options)`; a Tikhonov matrix is a `Matrix::dgCMatrix`, another `Matrix` sparse
  class, or a dense matrix.
- Python: the `tsolvers.cd_based` submodule with the four CD solvers;
  `TIENET_Solver` and `TIKNET_Solver` in `lars_based`, `TIKOMP_Solver` in
  `omp_based`; a Tikhonov matrix is a dense array (converted internally, no SciPy
  dependency).

#### C++ install layout (breaking for manual include paths)

- The SDK headers now install under a namespaced root,
  `<prefix>/include/TRexSelector/{ml_methods,trex_selector_methods,tsolvers,utils}`,
  instead of directly under `<prefix>/include/`. Consumers that link the exported
  targets (`find_package(TRexSelector)`, `TRexSelector::trex_selector_methods`, ...)
  need no change; a manual `-I<prefix>/include` becomes `-I<prefix>/include/TRexSelector`.
  The pre-install prune that kept the header tree free of stale files now removes only
  that namespaced root, and only when it carries the `TRexSelector.install-stamp` written
  by a previous install: a foreign directory of the same name is refused, never deleted.
  Previously the prune deleted the generic `include/utils`, `include/ml_methods`, ...
  under the prefix, which in a shared prefix (conda, /usr/local) could belong to
  another package. `cpp/tests/install_smoke/run_install_smoke.sh` installs into a
  scratch prefix and builds a `find_package` consumer against it. Its first run
  found seven headers that the code includes but no install file set carried
  (`lambda2_cv_diagnostics.hpp`, `post_selection_criteria.hpp`,
  `trex_cluster_dummies.hpp`, `trex_cluster_hac.hpp`, three `sd_tsolvers` headers):
  an installed SDK could not compile a consumer since August. Fixed.
- New CMake option `TREX_INSTALL_CPP_SDK` (default ON): headers, static archives and
  the CMake package files. The Python build forces it OFF, so wheels no longer ship
  about 16 MB of C++ SDK into `site-packages/include` and `site-packages/lib`.

#### Hardening

- Agglomerative clustering rejects non-finite input at its entry with a message naming
  the entry (a NaN distance made the nearest-neighbour search index out of range);
  the NN chain also refuses its own sentinel. A zero-norm column keeps its documented
  convention (maximally dissimilar, distance 1).
- `cut_tree` / `cut_tree_by_height` validate a merge matrix before indexing it: row
  count, cluster ids that exist at their step, no self-merge, no id consumed twice,
  finite and (for the height cut) non-decreasing distances. Reachable through the
  public R and Python `cut_tree`.
- Overflow-checked byte counts (`utils/checked_arith.hpp`) for the memory-mapped
  matrix, the tiled distance matrix and the binary Eigen serialization: a wrapping
  `rows * cols * sizeof` throws `std::overflow_error` before any file is touched.
- Eigen's process-global thread count is set once per experiment runner from the
  calling thread and restored on exit, never written inside an OpenMP team. Before,
  the sequential runners left it changed in the host process (an R or Python session)
  and the workers raced on it. Only observable in builds without `EIGEN_USE_BLAS`
  (the R package and the Python wheel); with a BLAS, Eigen's count is inert. The
  thread-hygiene tests watch two globals: the host thread's OpenMP thread count in
  every build (the parallel runners set a per-worker count inside their team, and it
  must not reach the caller), and Eigen's count in no-BLAS builds, where it is live.

#### Scaling mode NONE: the user-managed design

- `ScalingMode::NONE` joins `L2` (default, unchanged) and `ZSCORE`. Under NONE the
  selectors take `X` and `y` exactly as supplied: no centering, no scaling, the
  stored normalization parameters are the identity (means 0, divisors 1, `y_mean` 0)
  and nothing is written back into the caller's buffer. The caller pre-centers and
  pre-scales as the model demands, or supplies an intercept-free dictionary
  (steering vectors, Vandermonde, Fourier atoms) whose columns must not be centered
  and may contain a constant atom. The dummies keep the unit-L2 standard, so a NONE
  design should be unit-L2-commensurate; one warning names how many columns have an
  L2 norm outside [0.25, 4] (z-scored or raw-amplitude data). A design pre-normalized
  with the library's own helper and run under NONE selects exactly what the raw design
  selects under L2 (bitwise, test-enforced in C++, R and Python). The solver-side
  convention and the lambda_2 tuners treat NONE as unit-L2; the correlation HAC of the
  cluster-dummy selectors then measures cosine coherence on the columns as supplied.
- The selectors' preprocessing is callable: `trex_normalize_design(X, y, scaling_mode)`
  in R and `trex_selector_neo.normalize_design(X, y, scaling_mode)` in Python return
  the normalized copies and the parameters. R exposes the mode as
  `trex_control(scaling_mode = "L2" | "ZSCORE" | "NONE")` (it had no scaling switch).
- The normalizer rejects bad input in every mode with the column named (0-based):
  a non-finite entry in `X` or `y`, and a dead column — constant under L2 / ZSCORE,
  all-zero under NONE (`std::invalid_argument`; `ValueError` in Python; an R error).
  Before, a constant column was silently pinned to scale 1 and could never be selected.
  Designs that carry constant columns must drop them now (breaking, deliberate:
  PLAN WP4 4.1 (d)). The matrix is unmodified when the constructor throws.

#### T-solver constructors take one options structure (breaking)

- Every T-solver is constructed as `Solver(X, D, y, options)`, with
  `trex::tsolvers::SolverOptions` (`tsolvers/solver_options.hpp`) carrying every other
  input: the preprocessing flags (`normalize`, `intercept`, `scaling_mode`, `verbose`),
  the tolerance, the tie-break seed and the exchangeable-tie configuration, and the
  family hyperparameters (`lambda2`, `rho_afs`, `ncgmp_variant`, `tenet_aug_use_lars`,
  `kappa_dummy`, `fold_dummies`, `group_penalty`, the `cd_*` knobs). The structural
  inputs that are data, not options, stay explicit: the group vector of the IEN solvers
  (`TIENET`, `TIENETAug`, `TCDIENET`) and the Tikhonov matrix of the sparse-K solvers
  (`TIKNET`, `TIKOMP`, `TCDTIKNET`) follow `y`. Each family reads the fields it needs;
  the defaults are the former solver-level defaults (`lambda2` defaults to 0, the lasso
  path, where it used to be a required argument). The positional constructors with
  their boolean triple and trailing enum are gone; the `NCGMPVariant` and
  `GroupPenaltyVariant` enums moved next to the structure (their old names still
  resolve). The T-Rex layer maps its `SolverHyperparameters` onto the structure in one
  place of the dispatch, which lost its per-family constructor table and its
  post-construction setters; selections are unchanged (the full suite is bitwise the
  same on the anchors).
- R: `tsolver_options()` builds the list every solver's `$new(X, D, y, options = ...)`
  takes (`TIENETAug_Solver$new(X, D, y, groups, options = ...)`); the per-solver
  arguments `normalize`, `intercept`, `verbose`, `lambda2`, `rho`, `variant` and
  `use_lars_inner` are gone (`rho` is `rho_afs`, `variant` is `ncgmp_variant`).
- Python: `trex_selector_neo.tsolvers.SolverOptions` with a keyword constructor
  (`SolverOptions(lambda2=0.5, normalize=False)`), passed as the fourth positional or
  the `options=` keyword; `GroupPenaltyVariant` exported next to it. The former
  keyword arguments of the solver constructors are gone.

#### lambda_2 tuner boundary guard (warning-only)

- The GVS and Tikhonov selectors warn once when a CV tuner returns a
  boundary-dominated lambda_2, and return the pick unchanged. Two modes are
  covered: the returned lambda_2 sits on the first or last point of its grid (the
  grid boundary, not a CV optimum: a flat or still-improving curve, typically low
  SNR), and, for the IEN tuner, the profiled lambda_1 optimum of the chosen
  lambda_2 sits on the truncation edge of the lambda_1 path. Before, both were
  visible only in `n_profile_at_edge`, which is blind to the grid-ceiling mode
  (measured in August on the demo designs: a pick at the ceiling with the counter at
  zero). The warning names the selector, the method, the mode and the remedies
  (1SE over MIN, a fixed lambda_2, a longer lambda_1 path, a finer grid). For the
  EN CCD tuner a last-point pick on a path that glmnet's deviance rules truncated
  is benign and is not flagged.
- The lambda_2 diagnostics record (C++ `lambda2_cv_diagnostics`, R
  `lambda2_cv_diagnostics`, Python `Lambda2CVDiagnostics`) carries the pick:
  `grid_index` / `grid_size`, `at_grid_edge`, `profile_at_edge` and
  `boundary_pick`. Every CV method fills the grid fields now, not only the IEN
  tuner. `ienet_cv_ccd` gained `selection_at_grid_edge()` and a per-lambda_2
  `profile_at_edge(k)`; its `diagnostics()` takes the rule (MIN or 1SE) whose pick
  the caller uses.

### 2026-07-21

#### R package refreshed: vendored core synced, exchangeable tie-break exposed

- The vendored C++ core is byte-identical with `cpp/src` again (tie-break
  additions in `tsolver_base`, the solver dispatcher, TOMP/TAFS, plus the
  cosmetic trex_da drift). `trex_control()` gains `exch_tie_alpha` (default 0)
  and `exch_tie_floor` (default 0.5), parsed into `SolverHyperparameters` by
  the Rcpp layer; man pages regenerated via roxygen. New testthat coverage:
  control defaults and tie-broken TOMP/TAFS selection runs on a correlated
  cluster design. Full testthat suite green.

#### Python package refreshed for the exchangeable tie-break API

- `SolverHyperparameters` now exposes `exch_tie_alpha` / `exch_tie_floor`, and the
  solver wrappers (TOMP/TAFS/TLARS families) gain `setExchangeableTie(alpha, floor=0.5)`;
  type stubs updated accordingly (the PRIOR_GROUPS binding changes shipped with the
  core rewrite). New tests: hyperparameter defaults/assignment, reproducible
  tie-broken paths + alpha = 0 no-op on TOMP/TAFS, data-driven rho grid
  (ascending, rho = 1 anchor) and negative-label rejection on the prior-groups
  DA path. Suite 453/453.

### 2026-07-17

#### TLARS "No valid gamma" warning classified and demoted

- Investigated the frequent `No valid gamma found, using fallback` warnings seen in the
  trex_da demos. Instrumentation on the exact demo DGPs/seeds showed **100 % of observed
  events are the benign path-exhaustion case**: on small designs
  (p + num_dummies <= n - 1, e.g. demo 04's p=25 cells) the T-loop drives the LARS path
  until every real + dummy variable is active, and `computeStepSize()` then runs with an
  empty inactive set — the terminal LS step `Cmax / A_A` is the correct step. A Gaussian
  control reproduced the events at the same rate as the heavy-tailed DGP (173 vs. 166 per
  40 trials), and the events vanish exactly at the exhaustion boundary — not heavy tails,
  not collinearity, not the demo RNG (seeds are `base + mc`, fresh mt19937 per trial).
  Demo 05 (p_total=500) emits none; its earlier attribution was console interleaving.
- `computeStepSize()` now logs the empty-inactive-set case verbose-only
  (`logInfo("Inactive set empty; taking terminal LS step.")`) and keeps a `logWarning`
  (with candidate count) only for the never-observed all-candidates-filtered case.
  Fallback step unchanged. Suite 291/291; R mirror synced. Details in
  `TRex_Research/documentation/CTRexSelector_Open_Tasks.md` §7 (CTLARS should gain the
  same classified logging when synced — it is currently silent in both cases).

#### PRIOR_GROUPS redefined: constrained sub-clustering (deflation-mismatch fix)

- `setupDA_PriorGroups()` no longer uses the user-supplied groups as deflation
  neighbourhoods. The nearest-partner penalty `delta = 2 - min|Phi_j - Phi_k|`
  (Definition 1 of the T-Rex+DA paper) assumes tight neighbourhoods in which
  the closest-Phi member is a genuine shadow; inside a large prior group nearly
  every variable has SOME member with an almost identical Phi, so delta -> 2
  uniformly and the shadow/active ranking is left invariant (the FDR-plateau /
  TPR-cap signature documented in
  `TRex_Research/documentation/Prior_Groups_Deflation_Mismatch_DA_TRex.md`).
- New semantics: the prior groups are hard merge CONSTRAINTS on the dependency
  structure. The finest common refinement of all supplied `prior_groups` levels
  partitions the variables; HAC (`hc_linkage`, correlation distance) runs
  within each constraint group (merges across boundaries are structurally
  impossible); the rho grid (length `hc_grid_length`) is subsampled from the
  pooled within-group dendrogram heights and terminated by the conservative
  rho = 1 singleton anchor (the paper's Psi = 1/2 empty-group penalty). The
  BT-style 3D calibration then operates on tight data-driven neighbourhoods
  INSIDE the known groups — the coarsest grid point recovers at most the whole
  prior group, the finest is provably conservative.
- `rho_grid_labels` removed from `TRexDAControlParameter`, the R
  `trex_da_control()`, and the Python bindings — the grid is now data-driven.
  `prior_groups` labels must be non-negative (validated). Linkage validation
  now covers PRIOR_GROUPS as well as BT.
- New guard tests in `cpp/tests/test_trex_selector_methods/test_trex_da.cpp`:
  boundary containment + rho = 1 anchor, finest-common-refinement semantics,
  full select() smoke run, negative-label rejection.

### 2026-07-15

#### Exchangeable tie-breaking for greedy solvers (DA FDR fix)

- New solver hyperparameters `exch_tie_alpha` (default 0 = off) and
  `exch_tie_floor` (default 0.5) in `SolverHyperparameters`, consumed by
  TOMP/TAFS via `TSolver_Base::applyExchangeableTieBreak()`. When alpha > 0
  and the step's top candidate is a real predictor, inactive real predictors
  with |corr| >= floor to the top candidate whose correlation gap lies within
  `alpha * ||x_j* -/+ x_k|| * ||r|| / sqrt(n)` are treated as statistically
  exchangeable, and ONE member is picked uniformly at random per step (via
  the existing tie-break RNG, so `setTieSeed()` keeps runs reproducible).
  Dummy picks are never randomized — dummy budget and early stopping are
  unchanged.
- Motivation: greedy solvers are winner-take-all — within a T-Rex random
  experiment the in-sample winner of a highly correlated cluster is a
  deterministic function of (X, y) (dummies never perturb the real-variable
  ranking), so occurrence mass concentrates on one cluster member and the
  DA deflation `delta = 2 - min|Phi_j - Phi_k|` degenerates to the identity:
  collinear shadows that beat their active in-sample survive as false
  positives (DA-AR1 FDR ~ intrinsic shadow-win rate, e.g. ~34% per cluster at
  rho = 0.9, SNR = 2, n = 300 — above tFDR = 0.2). Randomizing statistically
  indistinguishable picks restores the within-trial occurrence spread across
  exchangeable cluster members that the DA FDR control relies on (LARS-type
  solvers produce this spread through their path geometry and are unaffected).
- Validated on the demo_trex_da_01 AR(1) cells (rho = 0.9, gap = 100 and
  Random support): alpha = 0.25 restores FDR < tFDR for TOMP/TAFS while
  retaining more power than TLARS; the safe regimes (rho <= 0.7) are
  essentially unchanged. Recommended: `exch_tie_alpha = 0.25` for greedy
  solvers under trex+DA.
- The dispatcher re-applies the parameters on all three solver lifecycle
  paths (fresh, serialized warm start, in-memory warm start), mirroring
  `setTolerance`; the fields are intentionally not serialized.

### 2026-07-08

#### R <-> Python binding parity

- BREAKING (R): `TRexBiobankScreeningSelector$select()` now returns the same
  per-phenotype record shape as the Python binding. A matrix `Y` previously
  returned a list with a `$statistics` data.frame plus parallel top-level
  `$selected_indices` / `$selected_indices_screen_ordinary` /
  `$selected_indices_screen_bootstrap` lists; it now returns a plain list of
  records, one per phenotype, where `res[[i]]` has the identical shape to the
  single-phenotype (vector `Y`) return. No information is lost — every
  `$statistics` column and index list is a field of each record — and the
  summary table is a one-line projection:
  `do.call(rbind, lapply(res, function(r) as.data.frame(r[c("phenotype_index", "estimated_FDR",
  "method_used", "used_fallback_trex")])))`.
  This matches Python, which returns one `BiobankScreenTRexResult` (vector) or a
  list of them (matrix).
- R gains `prior_groups` + `rho_grid_labels` in `trex_da_control()` — the
  prior-groups dependency-aware path (`setupDA_PriorGroups`), which Python
  already exposed; the R glue previously could not route to it. `hc_grid_length`
  is now actually read by the DA glue (it was silently inert before).
- R gains `cv_seed` / `cv_n_folds` / `cv_n_lambda` in `trex_gvs_control()` — the
  cross-validation fold controls for the CV `lambda2_method` paths (`cv_seed`
  enables per-trial fold reproducibility), at parity with Python.
- `TRexGVSSelector` gains read-only `$groups` (1-based per-variable cluster
  labels, length `p`) and `$group_labels`, so cluster diagnostics (e.g. purity)
  can be computed R-side; Python exposes the same via `GVSSelectionResult`.

### 2026-07-07

#### Shared-buffer safety guard (new runtime check)

- `TRexSelector` (and every derived selector) normalizes the input matrix `X`
  in place via an `Eigen::Map` and restores it when `select()` finishes or on
  destruction. Two selectors mapped onto the SAME buffer therefore silently
  corrupted each other: the first to restore left the buffer un-normalized, so
  the second ran on raw data (typically selecting everything). The core now
  claims a buffer when it normalizes it and throws a clear error if a second
  live selector is constructed on the same matrix. Fix each caller by giving
  each selector its own copy of `X`, or by running selectors one at a time
  (construct, `select()`, and let each go out of scope before the next). The
  guard is in the C++ core, so C++, R, and Python all benefit; internal
  sequential orchestrators (SPCA per-PC, biobank screen->fallback) are
  unaffected because `select()` releases the claim before the next selector
  is built.

#### R <-> Python binding parity, elastic-net model selection

- Elastic-net model selection is now exposed in BOTH languages: `ElasticNet`
  (glmnet-style coordinate-descent coefficient path, backed by `enet_gaussian`)
  and `ElasticNetCV` (K-fold CV lambda.min/1se selection, backed by
  `enet_cv_ccd`). `RidgeCV` (SVD-path ridge CV, `ridge_cv_svd`) is added to
  Python, which previously exposed no model-selection CV at all. Verified
  R and Python produce bit-identical elastic-net paths on shared data.
- R gains `da_method = "NN"` in `trex_da_control()` — the nearest-neighbour
  correlation-threshold DA sweep (`DAMethod::NN`), which Python already
  exposed; the R glue previously rejected it. `hc_grid_length = 0` lets the
  core auto-select `min(20, p)`.
- R gains `tenet_aug_use_lars` in `trex_gvs_control()` and
  `trex_spca_control()` — the LARS-vs-LASSO inner-path switch for `TENET_AUG`
  (Python already had it). Documentation clarifies that `en_solver`
  (`TENET` vs `TENET_AUG`) is a solver-EQUIVALENCE knob (both select the same
  variables), NOT the LARS-vs-LASSO distinction.
- `TENETAug_Solver` / `TIENETAug_Solver` are exported from the R package (were
  internal-only), with plain and mmap creators, 1-based group accessors, and
  save/load.

#### GVS / SPCA / clustering fixes

- BREAKING (R): `gvs_type = "IEN"` now derives the `TIENET_AUG` solver
  (matching the 2026-07-05 solver rework and the C++/Python wrappers); the R
  wrapper previously forced the old `TLASSO` solver.
- `TRexGVSSelector` now emits a warning when `control$solver` / `solver_type`
  is set to a value that does not match the solver derived from `gvs_type`
  (the field is silently overridden).
- `lambda_2 == 0` (degenerate no-ridge / pure T-LASSO) now emits a warning —
  the `-1` auto / `0` degenerate / `> 0` fixed sentinel convention had tripped
  in-house callers.
- Ward + `Correlation_LSH_Approx` is now permitted in both the R and Python
  clustering glues (the core dispatcher supports it, running Ward in a 64-D
  SimHash-projected Euclidean space; the glues wrongly rejected every
  non-Euclidean metric under Ward).

#### Python API

- `TRexBiobankScreeningSelector`: the control parameter `biosctrex_ctrl` is
  renamed to `bio_ctrl`, and `BiobankScreenTRexControl` now exposes its nested
  `trex_screen_ctrl` (and that control's nested `trex_ctrl`), so Python can set
  K, solver, screening method, etc., at parity with the R knobs.
- Scalers gain returning, layout-agnostic `transform()` / `fit_transform()` /
  `inverse_transform()` methods alongside the strict zero-copy
  `*_inplace` variants (which require a writeable Fortran-ordered float64
  buffer), removing the sharpest edge in the Python scaler API.

#### Core fixes

- `TENETAug_Solver` / `TIENETAug_Solver` deserialization: loading into an
  already-constructed solver (the R/Python bindings' `load()` path) now rebuilds
  the augmented maps and reconnects the inner solver unconditionally on load,
  instead of gating on a null-map check that only held for fresh-object loads —
  fixing checkpoint resume through the bindings.
- `cmake --install` now prunes the package-owned header trees before copying,
  so a renamed or deleted header can no longer poison the local install tree
  (a stale header that `#include`d a since-renamed file previously broke every
  consumer until the install was cleaned by hand).

### 2026-07-05

#### T-solver review fixes (tsolvers module)

- Full code review of `cpp/src/tsolvers/` with correctness fixes: stale
  correlations after T-Stagewise NNLS drops, missing dummy de-normalization in
  T-ENET's `getBeta`/`getBetaPath`, a data race and a scale-aware
  near-constant-column drop threshold in the preprocessing, guarded
  `getBeta(step)`/`getCp()` accessors, and a consistent
  actives/inactives/dropped partition across all solvers. `restore()` no
  longer corrupts the caller's `y` (the response is copied internally and was
  never centered in place).
- API: `executeStep()` with `T_stop = 0` now computes the full solution path as
  documented; `setTieSeed()` and `getWarnings()`/`clearWarnings()` are public
  and exposed in Python; warnings print unconditionally and are recorded
  per solver; TENETAug mirrors its inner solver's diagnostics, validates
  `lambda2`, and supports `save()`/`load()`.
- Performance: RAII guard restores Eigen's global thread count after solver
  runs; beta-path storage grows geometrically instead of per-step; dead
  Cholesky backup copies removed.
- T-ACGP now applies the conjugate correction across active-set growth steps
  via zero-padded previous directions (Blumensath & Davies 2008).
- Internals deduplicated (correlation refresh, tie scans, save/load,
  cycling-ratio tracking); tie-breaking RNG state, tolerance, and warnings are
  serialized. NOTE: the checkpoint format changed — `.bin` files saved with
  earlier builds cannot be loaded.

#### DA lifecycle refactor and NN-setup parallelisation

- `TRexDASelector` no longer overrides `select()`: the dependency-structure
  setup moved into an `onSelectBegin()` override and the DA selection /
  result widening into a `finalizeSelectionResult()` override, so DA now
  runs the inherited base pipeline like GVS does (behavior-neutral; the
  duplicated scaffolding — voting-grid setup, loop drivers, cleanup,
  X denormalization — existed twice before and could drift).
- The DA-NN neighbourhood setup is OpenMP-parallelised: each variable's
  neighbour list is built independently (race-free row-wise scan instead of
  the symmetric pair loop), with an early exit over the ascending rho grid.
- `corr_max` (GVS) documents that the default 0.5 matches the R reference
  and that the EUSIPCO 2022 paper's GWAS experiments used rho_thr = 1/3.

#### T-Rex+GVS rework: solver-encapsulated augmentation and the TIENETAug solver

- New `TIENETAug_Solver` (tsolvers, LARS family): the Informed Elastic Net
  (Machkour et al., CAMSAP 2023, Theorem 1) as a terminating forward selector.
  Builds the group-informed row-augmented system `[X; B]`, `[D; B tiled per
  dummy layer]`, `[y; 0_M]` (B(m, j) = sqrt(lambda2)/sqrt(p_m) on group-m
  columns) internally from a 0-based group assignment, applies the R-faithful
  post-augmentation column scaling, and runs an inner T-LASSO (or pure T-LARS)
  — full save/load support, registered in the polymorphic solver tests.
- `TRexGVSSelector` now hands every solver the plain (n x p) design, the plain
  (n x L) cluster-MVN dummy block, and the centered response; all augmentation
  lives in the solvers. `GVSType::IEN` routes through `TIENETAug_Solver`
  (new `SolverTypeForTRex::TIENET_AUG`, also in Python; IEN previously
  required TLASSO — breaking config change), and `en_solver = TENET_AUG`
  routes through `TENETAug_Solver`, which finally makes the
  `tenet_aug_use_lars` R-parity flag functional (it was silently ignored).
  The inline augmentation machinery (X_aug_/y_aug_ members, five build
  helpers, the variable effective row count, and the EN-aug mmap
  reinterpretation) is deleted; memory-mapped dummy files now always have n
  rows. EN-aug thereby switches from post-augmentation re-normalization to
  the demo-verified as-constructed convention that reproduces the Gram-based
  TENET path exactly (asserted by a new equivalence test).
- Review fixes: the GVS solver cache is cleared BEFORE the dummy buffers it
  views are reassigned (transient-dangling-view hardening, mirroring the
  base-class contract); EN dummy normalization goes through the shared
  data-normalizer (degenerate columns warn and keep scale 1.0 instead of
  throwing).
- New end-to-end GVS tests (grouped-recovery for EN/TENET, EN/TENETAug,
  EN/TENETAug with pure-LARS inner, IEN/TIENETAug, plus TENET==TENETAug
  selection equivalence). The IEN test pins lambda_2: the ridge-CV value
  (identical to the R reference's, which shares one CV and one * p/2
  conversion between EN and IEN) can make the sqrt(lambda2)-scaled group
  rows dominate the augmented geometry on n > p designs, leaving nothing
  selectable — a documented sensitivity of the IEN track (see
  computeLambda2()).

#### T-Rex selector review fixes (trex_selector_methods module)

- Warm starts now actually engage: `WarmStartManager` never stored solvers or
  checkpoint paths, so every T-loop step silently re-solved from scratch. The
  manager now retains solvers in-memory (co-retaining the dummy matrix for
  the PERMUTATION/DIRECT strategies, whose D_k is a per-call temporary) and
  registers serialized checkpoints for the memory-mapped path; `invalidate()`
  keeps the K slots repopulatable instead of shrinking them away. The T-loop
  now continues each solver's path incrementally, as in the R reference;
  results are unchanged (warm/cold equality is asserted by new tests). The
  checkpoint temp directory is only created for serialized mode.
- DIRECT / PERMUTATION_DIRECT dummy generation honours the user seed: it
  previously derived from the PERMUTATION-only base seed (always 0, so
  different seeds produced identical dummies) and, when unseeded, drew fresh
  `random_device` entropy on every call — changing the dummies between
  T-steps. The base seed is now resolved once per `DummyGenerator` and
  reused, making unseeded runs internally consistent and seeded runs
  reproducible across instances.
- Documentation: the intentional `Phi_prime` [0, 1] clamp (deviation from the
  R reference / paper to avoid negative FDP estimates) now documents its
  conservative/anti-conservative asymmetry; the DA-BT deflation cites
  Definition 1 of the T-Rex+DA paper (empty-group penalty Ψ = 1/2) and the
  deliberate R-parity choice of terminal-Φ deltas vs. the paper's per-step
  penalties (Eq. (10)).
- Tests: warm-start engagement and warm/cold equality (in-memory, DIRECT, and
  an end-to-end memory-mapped vs. in-memory run that asserts the T-loop
  actually continues), DIRECT seed handling; fixed a checkpoint filename race
  between the typed serialization tests under parallel ctest.
- `tloop_stagnation_stop` is now tri-state (`std::optional<bool>`, Python:
  `bool | None`). The default (auto) resolves by solver family: DISABLED for
  the equiangular LARS-path solvers (TLARS/TLASSO/TENET/TENET_AUG), which
  terminate properly on their own — matching the R reference and the T-Rex
  paper, neither of which has a stagnation stop — and ENABLED for greedy
  solvers, which otherwise run into a noise trap and select until the
  maximum number of dummies is reached. An explicit true/false overrides the
  family default.
- Cleanups from the review follow-up: the voting-grid sentinel uses machine
  epsilon instead of the solver tolerance (a large user tol with K >= 100
  could make the grid non-monotone; also matches the R reference grid); the
  AR1 window fallback for an exactly-zero correlation estimate is the
  formula's limit (±1 window) instead of the full window; the
  equi-correlation estimator excludes near-constant columns from the pair
  count; warm-start solvers are invalidated before the dummy matrices they
  view are mutated (STANDARD/HCONCAT), with the buffer-reallocation contract
  documented on the DummyGenerator; dead validation branches removed; the
  Yule-Walker vs. `arima(..., method="ML")` auto-estimation difference for
  the AR1 `cor_coef` is documented on the parameter and covered by a
  known-rho recovery test.

## TRexSelector 2.0.0

### 2026-06-11

#### Architecture

- Complete architectural rework: C++ core library extracted into a standalone
  CMake project (`TRexSelector`) with full `find_package()` support; R and
  Python bindings are now thin language layers on top.
- C++20 standard adopted throughout; Eigen3, Boost, Cereal, and OpenMP are
  managed via vcpkg or system package managers.
- Simulation and demo executables separated into a standalone sibling project
  (`TRexSelector_Simulations`); the core library no longer depends on Matplot++.

#### Selector variants

- `TRexSelector` — base FDR-controlled selector for linear regression.
- `TRexDASelector` — dependency-aware variant for correlated predictors.
- `TRexGVSSelector` — grouped variable selection.
- `TRexScreeningSelector` — fast FDR-controlled variable pre-screening for
  large *p*.
- `TRexBiobankScreeningSelector` — high-throughput genomic / biobank screening.

#### T-algorithm solvers

- LARS-based family: T-LARS, T-LASSO, T-ENET, T-Stagewise, T-Stepwise, TIENET.
- OMP-based family: T-OMP, T-GP, T-ACGP, T-MP, T-NCGMP, T-OLS.
- AFS-based family: T-AFS.
- All solvers support Cereal polymorphic serialization for warm-start workflows.

#### CMake / build system

- Four exported CMake targets:
  `TRexSelector::trex_utils`, `TRexSelector::trex_ml_methods`,
  `TRexSelector::trex_tsolvers`, `TRexSelector::trex_selector_methods`.
- `cmake --install` produces a fully relocatable install tree consumed via
  `find_package(TRexSelector REQUIRED)`.
- `TREX_PORTABLE_BUILD` option disables `-march=native` for portable wheel
  builds (PyPI / CI).
- `TREX_USE_BLAS_LAPACK` option controls BLAS/LAPACK backend (default ON;
  disabled automatically for Python wheel builds).
- CMakePresets.json provides `debug`, `release`, `release-libs`, and
  `vcpkg-release` presets.

#### R package (version 2.0.0)

- New R6 object-oriented API replaces the previous functional `trex()` API.
- C++ backend is compiled via Rcpp/RcppEigen; no longer depends on the `tlars`
  R package.
- R6 classes: `TRexSelector`, `TRexDASelector`, `TRexGVSSelector`,
  `TRexScreeningSelector`, `TRexBiobankScreeningSelector`.
- Helper functions: `compute_fdp()`, `compute_tpp()`.
- Full testthat test suite and a comprehensive vignette added.
- `R CMD check --as-cran` passes with 0 errors, 0 warnings, 1 NOTE (private
  GitHub URL, expected for new submission).
- Compiler flags set to `-O3 -funroll-loops` in Makevars.in / Makevars.win for
  improved runtime performance.

#### Python package (version 0.1.2)

- pybind11 bindings built via scikit-build-core.
- API mirrors the R6 interface; indices are 0-based.
- Classes: `TRexSelector`, `TRexDASelector`, `TRexGVSSelector`,
  `TRexScreeningSelector`, `TRexBiobankScreeningSelector`.
- 355 pytest tests covering all selectors, all solvers, ML utilities, and
  memory-boundary correctness.
- GIL released during long-running C++ computations.
- `pyproject.toml` contains full PyPI metadata (authors, classifiers, URLs).

#### Documentation

- Root `README.md` updated with C++ developer installation guide, full
  `find_package` consume instructions, and published Elsevier paper references.
- R `README.Rmd` and vignette updated with published journal references
  (Signal Processing, 2025).
- `inst/CITATION` lists both published papers.

---

## TRexSelector 0.1.0

### 2026-05-11

First installable release of the C++ TRexSelector library.

#### Package infrastructure

- `cmake --install` produces a fully relocatable install tree:
  `include/`, `lib/`, `lib/cmake/TRexSelector/`.
- Downstream projects can use `find_package(TRexSelector REQUIRED)` and link
  against `TRexSelector::trex_selector_methods`.

#### CMake changes

- All four library targets declare `FILE_SET HEADERS` for correct header
  installation and IDE indexing.
- Single authoritative `install(EXPORT TRexSelectorTargets)` in root
  `CMakeLists.txt`.
- `CMakePresets.json`: added `release-libs`, `vcpkg-release` presets.

#### CPack packaging

- `cmake --build <dir> --target package` produces binary archives.
- `cmake --build <dir> --target package_source` produces source archives.

#### vcpkg dependency manifest

- `vcpkg.json` declares eigen3, boost-headers, boost-iostreams, cereal, and
  libomp (macOS only) as managed dependencies.

#### Licensing

- GNU General Public License v3 added.
