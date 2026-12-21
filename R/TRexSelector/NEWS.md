# TRexSelector 2.1.0

## Removed

* The coordinate-descent solver family is no longer part of the package, as TRexSelector 2.0.2
  announced. This covers the classes `TCDLASSO_Solver`, `TCDENET_Solver`, `TCDIENET_Solver` and
  `TCDTIKNET_Solver` with their base `TCDSolver_Base`, the solver names `"TCDLASSO"`, `"TCDENET"`,
  `"TCDIENET"` and `"TCDTIKNET"` of `trex_control(solver = )`, and
  `trex_gvs_control(en_solver = "TCDENET")`. The homotopy solvers of the same problems replace them,
  `TLASSO_Solver`, `TENET_Solver`, `TIENET_Solver` and `TIKNET_Solver` with the solver names
  `"TLASSO"`, `"TENET"`, `"TIENET"` and `"TIKNET"`. A call that names a member of the family is an
  error.
* The options that only the family read went with it. These are `cd_lambda_rel_tol`, `cd_tol_certify`,
  `cd_tol_probe`, `cd_gram_cap`, `cd_max_sweeps` and `cd_certified_localization` of `trex_control()`
  and `tsolver_options()`, `kappa_dummy`, `fold_dummies` and `group_penalty` of `tsolver_options()`,
  and `fold_dummy_coupling` of `trex_tikhonov_control()`. A call that passes one of them is an error.
* The selections of the other solvers do not change.
* The base control `control` of `TRexDASelector$new()`, `TRexGVSSelector$new()`, `TRexScreeningSelector$new()`,
  `TRexTikhonovSelector$new()`, `TRexBiobankScreeningSelector$new()`, `trex_gvs_lambda2_power_rule()` and
  `trex_tikhonov_lambda2_power_rule()` is gone, and so is `screen_control` of
  `TRexBiobankScreeningSelector$new()`. Each selector takes one control now. A call that passes one of them
  stops with an error that names the new way, and `NULL` in their place passes.

## Changed

* `tol` of a control and of `tsolver_options()` must be positive and finite, and so must the argument of
  `set_tolerance()`. Another value stops with "tol must be positive and finite". Up to 2.0.3 a selector
  replaced `tol <= 0` and `NaN` by machine epsilon without a word, while its solvers ran with the value as
  given, and `set_tolerance()` took any number.
* The warning for dummy columns of near-zero scale no longer depends on `verbose`. It comes once per call
  and names the number of such columns and the first of them, counted from 1.
* The voting grid of the selectors ends at its last level below 1, `1 - 1/K` for an even `K` (0.95 for the
  default `K = 20`), as in the T-Rex paper. Up to 2.0.3 it closed with the level `1 - .Machine$double.eps`,
  and the 1.x versions did so for an even `K`. A selection of the variables that all `K` random experiments
  include now reports `v_thresh = 0.95` instead of a value that prints as 1, and `voting_grid`,
  `FDP_hat_mat` and `R_mat` have one column less. The selections of `TRexSelector` do not change, because
  its relative occurrences are multiples of `1/K`. The T-loop of `TRexDASelector` reads its stop at the new
  last level and ends earlier in some runs. In a paired study of 480 runs on AR(1), block and independent
  designs (the methods `"BT"`, `"NN"`, `"AR1"` and `"EQUI"`, prior groups, and `"BT"` with `"TOMP"`) the
  selections were the same in every run, and `T_stop` was lower in 81 runs and higher in one. An empty
  selection reports the highest level of the grid when a cell without selected variables meets the target,
  and `v_thresh = 1` with `T_star = 0` when no cell meets it.
* `grid_index` of `lambda2_cv_diagnostics` (`TRexGVSSelector`, `TRexTikhonovSelector`) counts from 1, as every
  other position in the package does, and is `NA` when no tuner ran. It counted from 0 before and was -1
  without a tuner. The warning on a boundary pick names the first or the last grid point without a position.
* `$get_rss()`, `$get_r2()`, `$get_cp()` and `$get_dof()` of the T-solvers return the all-zero start first
  and one value per step after it, `$get_num_steps() + 1` values. The C++ library, the Python package and
  the R package lars count like this, and so do the columns of `$get_beta_path()`. The four methods left
  the first value out before, so code that reads a value by its position finds it one place later now.
  `tail(x, k)` gives the values of the last `k` steps.
* The vignettes 3 to 13 say what the pages of the C++ and the Python guide say. They gain the paragraphs,
  the tables of the rules and the outputs that the other two guides had, such as the stopping time `T_star`,
  `$get_result()` and `metric_summary()`. Four vignettes wrote the penalty without its subscript in formulas,
  which is corrected. The example of the informed elastic net leaves the penalty to its rule, as the other
  guides do.
* The references of the help pages, the vignettes and the README follow the IEEE reference style with titles
  in sentence case, as the Python and the C++ documentation do. The overview vignette and the vignette
  "Getting started" are rewritten together with the two other guides. They say that the methods aim to control
  the false discovery rate, list the selectors with their papers, and explain the installation and OpenMP,
  which is optional and runs one thread by default.
* The error texts of the library start with the public class or function name and a colon. The C++ form
  `Class::method` and the names of internal building blocks left them, so a text reads the same in R, Python
  and C++, for example "PCA: get_means() called before fit().".
* The error texts of the ML methods, the metrics and the utilities follow one form. A text that states a
  bound reads `<name> must be <relation>` and ends with `Got:` and the value, and a number prints with all
  its digits. `ml_svd()$compute(X, M = 0)` stops with "SVD: compute(): M must be >= 1. Got: 0", where 2.0.3
  said "M must be at least 1". A response of another length stops with "Ridge: solve(): y must have one entry
  per row of X. Got: 39 entries and 40 rows.", in the same words from `ml_ridge()`, `ml_ridge_cv()`,
  `ml_elastic_net()` and `ml_elastic_net_cv()`. The texts of the clustering start with
  "agglomerative_cluster: " or "cut_tree: ", and the texts of a memory-mapped matrix name its modes as
  "READ_ONLY" and "READ_WRITE". Code that matches an error text of 2.0.3 has to follow.
* The texts of the T-solvers follow the same form. An error or a warning starts with the tag of the solver,
  such as "TLARS: " or "TAFS: ", where some texts named the class ("TSolverAFS: ") and three named nothing.
  Five checks that every solver shares keep "T-solver: " at construction, among them the ones of the
  tolerance and of the thread count, and `$set_tolerance()` and `$set_num_threads()` of a built solver answer
  under its tag. A warning prints as "TLARS: variable 12 is collinear with the active set and was dropped."
  and no longer as "[TLARS] [WARNING] Variable 12 collinear; dropped.", and `$get_warnings()` returns the
  sentence alone, as before. `tsolver_enet_aug()` and `tsolver_ienet_aug()` speak in the words of
  `tsolver_enet()` and `tsolver_ienet()` under their own tag, also where their inner solver raises the error
  or the warning: a step beyond the path reads "TENETAug: get_beta(): step must be in [0, 9]. Got: 9999",
  where 2.0.3 named the inner solver ("TLASSO: "). Inside `$load()` one refusal still names the inner solver
  behind the tag, the one of a file that was written with another C++ standard library. A solver that ends
  its path early says so in one sentence that closes with "so the path ends here.".
* The texts of the selectors follow the same form. A check that the selectors share names the selector that
  was built: `trex_gvs_selector()` stops with "TRexGVSSelector: K must be >= 2. Got: 1", where 2.0.3 said
  "Number of random experiments K must be >= 2. Got: 1" for every selector. The checks of `X` and `y` carry
  the name as well, such as "TRexDASelector: X[4, 6] is not finite (NaN or Inf). ...". A response of another
  length stops with "TRexSelector: y must have one entry per row of X. Got: 39 entries and 40 rows.", and a
  response that is not finite names its first such entry ("y[3] is not finite (NaN or Inf)."). One condition
  has one text across the selectors, such as the linkage ("hc_linkage must be SINGLE, COMPLETE, AVERAGE or
  WPGMA.") and a strategy that a selector does not run, whose text closes with the name of the strategy
  ("Got: PERMUTATION"). A bound of a control ends with its value, for example "TRexTikhonovSelector: pilot_T
  must be >= 1. Got: 0". The warnings of a control start with the name of the selector and no longer with
  "[TRexSelector Warning]". So does the warning for design columns off the unit scale under
  `scaling_mode = "NONE"`, which starts with "TRex data normalizer: " from `trex_normalize_design()`, as the
  warning for dummy columns without a scale does.
  The text for a constant column of `trex_spca_selector()` says that T-Rex+SPCA centers `X` in every scaling
  mode, where it pointed to the scaling mode `"NONE"`. Code that matches an error text of 2.0.3 has to follow.
* The texts that the R package writes itself follow the same form. A text starts with the name that the
  library uses for the object, such as "TRexDASelector: ", "PCA: " or "MemoryMappedMatrix: ", and with the name
  of the R function where only R has it, such as "trex_control: " or "mem_create: ". R no longer prints its
  call in front, as it never did for a text of the library. `trex_control(max_dummy_multiplier = 0)` stops with
  "trex_control: max_dummy_multiplier must be >= 1. Got: 0". A control function that builds on another one
  keeps its own name, so `trex_da_control()` answers as "trex_da_control: ". A write to a field stops with
  "TRexDASelector: tFDR is read-only.", where 2.0.3 said "Field is read-only.". An index outside a
  memory-mapped matrix names the index and the size ("MemoryMappedMatrix: the row index 12 is out of bounds of
  the 10 x 5 matrix."). An argument of the wrong type ends with what was passed ("Got: a data.frame"), a text
  says "a memory-mapped matrix" where it said "mmap_matrix", and a check that answered in R's own words
  ("is.numeric(y) is not TRUE") names the class and the argument ("RidgeCV: fit(): y must be numeric. ...").
  A control list that was changed by hand stops with the control function that documents the field, for
  example "trex_da_control: da_method must be one of ...". `trex_spca_selector()` leaves the bounds of `M` and
  `tFDR` to the library, which answers "TRexSPCASelector: M must be <= min(n, p). Got: M = 11, n = 30,
  p = 10" with the class `std::invalid_argument`. Code that matches an error text of 2.0.3 has to follow.
* A few checks and lines follow the others. A logical where a number belongs stops with its own text, such as
  "trex_control: K must be numeric. Got: a logical value", where the glue read `TRUE` as 1. This holds for
  every argument with a number as its default in the control functions and `tsolver_options()`, for the
  index vectors of the metric functions, for the fits of `ml_elastic_net()`, `ml_elastic_net_cv()` and
  `ml_ridge_cv()`, for the two scalers and for the T-solver methods that take a number, `$execute_step()`
  among them. A logical response counts as 0 and 1 in the T-solvers and in
  `trex_biobank_screening_selector()`, as in the other selectors. A `K` above 2147483647 stops with "K must
  be <= 2147483647". `$execute_step()` of a T-solver refuses a negative fraction such as -0.5 as no whole
  number, while a negative whole number keeps its deprecated meaning. `ml_svd()` takes `min_dim_thresh` and
  `block_size` as whole numbers up to 2^53 and refuses a negative `min_dim_thresh`. An empty list in the place
  of a control says "Got: an empty list.". The run of `trex_biobank_screening_selector()` on one phenotype
  prints the lines of its result ("Method", "Selected", "Est. FDR"), as the run over a response matrix does,
  and the memory line of the clustering gives its size in MiB with two decimals, where a small matrix showed
  "0 MB".
* `trex_gvs_selector()`, `trex_tikhonov_selector()`, `trex_spca_selector()` and the two power rules check the
  group numbers of `prior_groups` in the control they are given, as the control functions do. A control list
  that was changed by hand stops with "TRexGVSSelector: prior_groups must number the groups 1 to M without
  gaps, with one whole number per variable.", where the library answered with a group id counted from 0.
* The help of the sixteen T-solver classes describes each solver in a few sentences: what it computes, its
  penalty and options, and what a user has to know. The C++ library and the Python package carry the same
  text. The help named T-NCGMP a "gradient" pursuit, and it is the norm-corrective generalized matching
  pursuit.
* Before `$select()` the fields `Z`, `V`, `active_sets`, `adjusted_explained_variance` and
  `cumulative_explained_variance` of `trex_spca_selector()` are empty, as `$get_result()` gives them and as
  the fields of every other selector are. They were `NULL`.
* `$get_scores()`, `$get_loadings()` and `$get_explained_variance()` of `ml_pca()` stop before `$fit()`, as
  the C++ library and the Python package do. They returned `NULL` there. `$transform()` stops with the same
  kind of text. An object of the deprecated call `ml_pca(X, M)` still returns `NULL` for one release.
* The help of `TRexDASelector` no longer says that `"FeasibleOnly"` mitigates the FDR excess of BT, NN
  and prior groups at a very high correlation within the groups. Both rules exceed the target alike
  there. A greedy solver lowers the excess slightly and does not remove it.
* `tsolver_options()` takes `scaling_mode` and `ncgmp_variant` in any case, and `ncgmp_variant` is
  `"LINE_SEARCH"` or `"FULLY_CORRECTIVE"`, the enumerators of the C++ library and the Python package. The
  strings of the versions before, `"line_search"` and `"fully_corrective"`, are the same enumerators in
  lower case and keep working. A string must be written out, so an abbreviation such as `"Z"` for
  `"ZSCORE"` is an error now.
* The control functions take every enumerated argument as the enumerator of the C++ library and the Python
  package, in any case, such as `solver_type = "tlasso"` or `hc_linkage = "SINGLE"`, and the lists hold
  the enumerators in upper case. A string must be written out, so an abbreviation, which `match.arg()` took
  for some arguments, is an error now.
* A control list with a field that the package does not know is an error that names the field and the
  control function. Before, a list built by hand with an old name kept the default of the field without a
  word.
* Every selector takes one control. The control functions of the methods take the arguments of
  `trex_control()` behind their own, so `trex_da_control(da_method = "AR1", K = 50)` sets the method and
  the base settings in one list, as the control classes of the C++ library and the Python package do.
  `trex_spca_control()` takes the arguments of `trex_gvs_control()` as well, and
  `trex_biobank_screening_control()` those of `trex_screening_control()`. `lambda2` of the GVS, SPCA and
  Tikhonov controls and `tenet_aug_use_lars` of the GVS and SPCA controls keep the meaning of their method.
  The solver of `trex_gvs_control()` is `"TENET"` by default and that of `trex_tikhonov_control()`
  `"TIKNET"`, as the base control of these selectors had it.
* Every selector takes its data and one control, such as
  `trex_da_selector(X, y, trex_da_control(tFDR = 0.2, seed = 42))`, and `$select()` runs it. The target FDR
  level `tFDR`, the seed `seed` and the progress output `verbose` are arguments of the seven control
  functions, `tFDR` as the first argument and `seed` and `verbose` as the last ones, because the controls of
  the C++ library and the Python package hold them as fields. The defaults are those of 2.0.3, `tFDR = 0.1`
  and `seed = -1`, and `verbose = TRUE` except in `trex_biobank_screening_control()` and
  `trex_spca_control()`. A control function that took its first argument by position in 2.0.3 stops now,
  because a string, a flag or a matrix is no target, except the old names `trex_biobank_control()` and
  `trex_screen_control()`, which keep the order of 2.0.3. `seed` is a whole number in the range of the integers of
  R. A selector function stops with an error that names the control function when a number stands in the
  place of its control, as in `trex_selector(X, y, 0.05)`. `trex_biobank_screening_control()` takes the
  target of the fallback selector as `tFDR`, and `tFDR` of `trex_screening_control()` has no effect, because
  the screening estimates the FDR and aims at no target.
* The progress lines of `verbose` stand on their own lines. The empty line behind every line of the selectors
  and of the biobank screening is gone, as is the one behind a line of the clustering and of a verbose
  T-solver, and the empty line behind the end of a phase stays. The header block of a verbose T-solver keeps
  its separator. The lines are ASCII: the biobank screening
  writes its estimates as `alpha_hat` and `alpha_hat_C`, each with four digits, and T-Rex+Screening with a
  dependency-aware method writes `kappa` and `rho`. The line of the estimated FDR no longer leaves four fixed
  digits on the console stream for the output that follows. A line from inside a parallel region waits until
  the main thread writes its next line or the call ends, so R is never called from a worker thread.
* A selector function or a power rule stops with an error that names the selector when it gets a derived
  control list, the list of a method that builds on its own, such as
  `trex_selector(X, y, trex_gvs_control())` or `trex_gvs_selector(X, y, trex_spca_control())`, because it
  would drop the fields of that method. The C++ library refuses such a control when the program compiles, and
  the Python package with a `TypeError`.
* `trex_spca_control()` takes the number of components `M` and the target `tFDR`, with the defaults
  `M = 2` and `tFDR = 0.1`, so `trex_spca_selector(X)` runs. Up to 2.0.3 both were required arguments of
  `TRexSPCASelector$new()`.
* `trex_gvs_lambda2_power_rule()` and `trex_tikhonov_lambda2_power_rule()` take the data, the control of their
  selector and a rule control, `trex_lambda2_power_rule_control(grid, knee_tolerance)`, which defaults to the
  default grid and the knee tolerance 1. `tFDR`, `seed` and `verbose` come from the control of the selector.
  The seed defaults to -1 there, where the rules of 2.0.3 used 0. A negative seed draws one seed that every
  probe shares, and `seed` of the result reports it, so a run with that seed repeats the profile. Under
  `verbose = TRUE`, the default of both controls, a rule prints one line per grid point with `lambda2`, the
  number of selected variables and the seconds, while the probes run quiet. A default call of 2.0.3 printed
  nothing.
* The records of the lambda2 rules and of the biobank screening have the names and the shape of the C++
  library and the Python package, and an S3 class each. `lambda2_cv_diagnostics` is a
  `Lambda2CVDiagnostics` with `num_profile_at_edge`. The pilot record `lambda2_pilot` is a
  `Lambda2PilotResult` and the result of the two power rules a `Lambda2PowerRuleResult`, which hold the
  pick in `pick`, a `Lambda2PickInfo` with `index`, `max_num_selected` and `num_ties`. The power rule
  result holds the selection at the pick in `selection`, and its probes are `Lambda2Probe` records with
  `selected_indices`. `dummy_clusters` of T-Rex+Tikhonov is a `DummyClusters` with `assigned_groups`,
  `num_groups` and `hc_linkage_used`. A biobank record is a `TRexBiobankScreeningResult` with
  `estimated_FDR_ordinary`, `estimated_FDR_bootstrap`, `selected_indices_ordinary`,
  `selected_indices_bootstrap` and `fallback_used`. An old element name, such as `max_selected` or
  `used_fallback_trex`, gives its value for one release and warns, and `grid` of a power rule result
  gives the `lambda2` of its probes.
* `$get_lambda()` of `tsolver_enet()` returns one value per step, the knot where the step starts, as the other
  LARS solvers do. Up to 2.0.3 it returned k + 1 values for k steps, the last one the current lambda1, as the
  elastic net of the 1.x versions did. `$get_alpha()` reads the current lambda1 as before. A file of an earlier
  release loads with its last value moved into the current lambda1.
* `tsolver_enet_aug()` honors `normalize` and `intercept` at every `lambda2`. It standardizes copies of `X`, `D`
  and `y`, appends the ridge rows and returns the coefficients on the original scale with the intercept. Up to
  2.0.3 it ignored both options for `lambda2 > 0`. `tsolver_ienet_aug()` returns its coefficients on the
  original scale with the intercept, where up to 2.0.3 it returned them on the standardized scale with the
  intercept 0. Under the same options each augmented solver now gives the path, the coefficients and the
  statistics of `tsolver_enet()` and `tsolver_ienet()`, exactly in arithmetic and numerically on data without
  ties. The pure T-LARS inner path of `tenet_aug_use_lars` stays outside this equivalence.
* `$get_rss()`, `$get_r2()` and `$get_residuals()` of `tsolver_enet()`, `tsolver_enet_aug()` and
  `tsolver_ienet_aug()` count the n data rows. Up to 2.0.3 `$get_residuals()` of `tsolver_enet()` returned the
  n + p + L entries of the augmented residual, and RSS and R-squared of the two augmented solvers counted the
  penalty rows at `lambda2 > 0`. `$get_cp()` of `tsolver_enet()` takes the rule of the other solvers. Up to 2.0.3
  it had a rule of its own, which gave NaN at every step for n <= p + L + 1.
* `tsolver_ienet_aug()` bounds the active set by n - 1 + M on centered data, M the number of groups, as
  `tsolver_ienet()` does. Up to 2.0.3 its inner T-LASSO allowed n + M. In 300 small high-dimensional runs of
  `trex_gvs_selector()` with `"TIENET_AUG"` no selection changed, and the relative occurrences changed in 72
  runs, all of them where a path reached the bound. They now agree with `"TIENET"`.
* The files of `tsolver_enet_aug()` and `tsolver_ienet_aug()` start with a marker of the solver, and a file of
  the other solver is refused. Files of earlier releases load and are migrated.
* `tsolver_enet_aug()` and `tsolver_ienet_aug()` give no warning on data that look preprocessed, because they
  standardize copies of their own. Inside `trex_gvs_selector()` with `"TIENET_AUG"` the warning came from every
  experiment before.
* `trex_gvs_control()` names the solver of both tracks with `solver_type`: `"TENET"` (default) or
  `"TENET_AUG"` for `gvs_type = "EN"`, and `"TIENET"` (default) or `"TIENET_AUG"` for `gvs_type = "IEN"`.
  Up to 2.0.3 `en_solver` chose the solver of the EN track, and the IEN track needed its solver named in the
  base control. `trex_spca_control()` takes `solver_type = "TENET_AUG"` by default and refuses a solver
  outside the elastic net, where up to 2.0.3 `en_solver` chose it and `solver` of the base control had no
  effect. The old argument `en_solver` stays for one release and warns.
* The warnings of the C++ library reach R as R warnings, so `tryCatch()`, `withCallingHandlers()`,
  `suppressWarnings()` and `options(warn = 2)` act on them. A text that occurs several times in one call is
  given once, with the number of times. Up to 2.0.3 they were printed on the console and could not be caught.
  The warning of `lambda2 = 0` of `trex_gvs_selector()` and `trex_spca_selector()` is the one of the library
  now, and it comes when the selector is constructed.
* `$get_actives()`, `$get_inactives()` and `$get_active_dummy_indices()` of the T-solvers count in the merged
  index space of the predictors and the dummies, as the C++ library and the Python package do, so an index of
  R is the index of C++ plus 1. Up to 2.0.3 the first two left the dummies out, and the third counted inside
  the block of the dummies. A dummy index is now a row of `$get_beta_path()`, and
  `$get_active_predictor_indices()` gives the predictors alone. `$get_actives()` and `$get_inactives()`
  return integer vectors, as the other index methods do.
* `cv_n_lambda` of `trex_gvs_control()` defaults to 100 points, as in `trex_tikhonov_control()` and in
  `cv.glmnet()`, which the 1.x versions called. It was 1000. The default rule `"CV_1SE_CCD"` reads it, so a
  selection that leaves `lambda2` to this rule chooses it on a coarser grid and can arrive at another `lambda2`,
  and its cross-validation runs faster. `trex_spca_control()` keeps 1000, because a component regresses its PCA
  score, a response without noise, whose CV error falls toward the floor of the grid, and the finer grid keeps
  the pick of the one-standard-error rule off its last point.
* `trex_spca_selector()` and `trex_biobank_screening_selector()` run once, as the five other selectors. A second
  `select()` stops with "this selector has run already and can no longer run. Construct a new one.". In 2.0.3 a
  second `select()` ran again.
* `hc_grid_length` of `trex_da_control()` is between 1 and `p` for the methods `"BT"` and `"NN"` and for prior
  groups, and `0` still takes `min(20, p)`. A larger value stops the construction of the selector with
  "hc_grid_length must be between 1 and p = 20, or 0 for min(20, p). Got: 21". In 2.0.3 the length had no
  upper bound, and a grid of 21 thresholds for `p = 20` held 20 distinct ones.
* The two bounds of `trex_biobank_screening_control()` must satisfy
  `0 <= lower_bound_FDR <= upper_bound_FDR <= 1`, and `trex_biobank_screening_selector()` stops for other
  values and for `NaN`. In 2.0.3 no code checked them, so a lower bound above the upper one sent every
  phenotype to the fallback T-Rex selector without a word.
* A solver that needs the data of another selector, `"TIENET"`, `"TIENET_AUG"` or `"TIKNET"`, is refused with
  the text of the C++ library, such as "TRexSelector: solver_type = TIENET needs a group assignment. Use
  TRexGVSSelector with gvs_type = IEN.". The package had a text of its own.
* An error of the C++ library names its kind by its class. The condition carries the C++ class as its first
  class, and the library has one class per kind of failure now: `std::invalid_argument` for an argument,
  `std::out_of_range` for an index or a step, `std::logic_error` for an object in the wrong state, and
  `std::runtime_error` for a failure of the data of a fit and for a file. So a second `select()`, a
  `select()` after `restore()` and a design that another selector holds are `std::logic_error`, where 2.0.3
  gave `std::runtime_error`, and a step of `get_beta()` outside the path is `std::out_of_range`, where 2.0.3
  gave `std::invalid_argument`. The texts are as they were, and a handler for `"error"` is not affected. An
  error that the R code of the package raises itself, such as a check of a control function, is a plain error.
* An error of the C++ library carries no call, so it prints as "Error : ..." without the name of an internal
  function. This held in 2.0.3 through the way Rcpp looked the call up. The package sets
  `RCPP_DEFAULT_INCLUDE_CALL=false` now, so it no longer depends on that.
* `$execute_step()` of a T-solver has the default `T_stop = 0`, as in the C++ library and the Python package,
  where 2.0.3 had `-1`. Both compute the full path, so a call without `T_stop` runs as before. A missing
  `T_stop` stops with "TLARS: execute_step(): T_stop must be a whole number >= 0. Got: NA", where 2.0.3
  computed the full path.
* `$save()` and `$load()` of a T-solver name the solver and the file when the file cannot be opened, as the
  C++ library and the Python package do, such as "TLASSO: save(): Cannot open '<file>'". The error has the
  class `std::runtime_error`. 2.0.3 gave "tsolver_save: Cannot open file for saving." and "tsolver_load:
  Cannot open file for loading.". The refusal of a writer by `$load()` names the solver and the file as well
  and has the class `std::logic_error`.
* `$save()` of a T-solver with `verbose = TRUE` prints its line, such as "[Info] [TLASSO] saved to '<file>'",
  as the C++ library and the Python package do. 2.0.3 printed nothing there.
* `avg_beta` and `dummy_betas` of `trex_screening_selector()` are plain numeric vectors, as in the C++
  library and the Python package. In 2.0.3 `beta_mat`, the old name of `avg_beta`, and `dummy_betas` were
  matrices with one column.
* A count of a record is an integer, as a count of a selector such as `T_stop` is. This holds for `K_pilot`,
  `T_pilot`, `L_0`, `dummy_tag`, `counts`, `calibrated`, `group_majority`, `groups_qualifying` and
  `curve_majority` of the pilot record, for `max_num_selected` and `num_ties` of its pick, for `counts` of a
  power rule and `T_stop` of its probes, and for `phenotype_index` of a biobank record. In 2.0.3 they were
  doubles, so a comparison such as `identical(pilot$K_pilot, 5)` needs `5L` now.
* A field of a result that is not set or not used has one value in the sibling results. `lambda2_used` of
  `trex_gvs_selector()` is -1 before a run, as for `trex_tikhonov_selector()`, where 2.0.3 gave 0, which is
  also a value that a user can supply. `corr_coef_used` of `trex_da_selector()` is 0 before a run and for the
  methods `"BT"`, `"NN"` and `"PRIOR_GROUPS"`, which use no coefficient, as for `"TREX"` of
  `trex_screening_selector()`. 2.0.3 gave the value of the control there, -2 by default.
* `trex_spca_selector()` runs component m with `seed + m - 1`, so the first component takes the seed itself,
  as the biobank screening runs phenotype i with `seed + i - 1`. 2.0.3 derived the seed of each component
  with a hash that no function of the package gave. A seeded run draws other dummies than in 2.0.3, so its
  result can differ.
* A count with a fraction stops with an error that names the argument and the value, such as "cv_n_folds must
  be a single whole number. Got: 2.5". This holds for the counts and seeds of the control functions, for the
  ML functions (`M`, `n_folds`, `n_lambda`, `max_iter`), for `n_threads`, for the index vectors of the
  `metric_` functions and for the setters of a T-solver. 2.0.3 cut the fraction off without a word, so
  `cv_n_folds = 2.5` ran as 2 and `trex_fdp(c(1.5, 2), 1)` counted the index 1. A whole number in double
  storage, such as 3, runs as before. A count is a number: a string of digits and a logical stop as well,
  such as `cv_n_folds = "5"` ("cv_n_folds must be a single whole number. Got: character") and
  `cv_n_folds = TRUE`, which 2.0.3 read as 5 and 1. So does a string at an index of the `metric_` functions,
  where `trex_fdp("1", 1)` of 2.0.3 returned 0.
* An option string is the name of an enumerator in any case, in every function and in a control list whose
  field was set by hand. `trex_normalize_design(scaling_mode = "zscore")` runs, where 2.0.3 stopped and took
  the prefix `"Z"` instead, which is refused now. A list with `ctrl$scaling_mode <- "zscore"` runs, where
  2.0.3 stopped with "Unknown scaling_mode: zscore". The default of `scaling_mode` in
  `trex_normalize_design()` is the string `"L2"`.
* Where the C++ library checks a value, R no longer checks it first, so the text and the class of the error
  are those of the library on the three surfaces. `ml_ridge()$solve(X, y, -1)` stops with "Ridge: solve():
  lambda must be >= 0." and the class `std::invalid_argument`, where 2.0.3 gave "lambda >= 0 is not TRUE".
  The same holds for the sizes of `y`, the range of `M`, `n_threads` and `n_clusters`, and for a linkage
  that needs Euclidean distances. Three getters of `ml_pca()` before `$fit()` stop with the class
  `std::logic_error`.
* A control function no longer refuses a value that its run does not read. The pilot options of
  `trex_tikhonov_control()` are checked by the selector when the pilot runs, and `n_blocks = 0` of
  `trex_screening_control()` is refused for `"TREX_DA_BLOCK_EQUI"` alone, as in the C++ library. A negative
  `lambda2_ridge_loadings` is refused by `trex_spca_selector()` in both modes, where 2.0.3 refused it in
  `trex_spca_control()`. The C++ library and the Python package refuse it in the constructor as well.
* `trex_dummy_distribution()` stops on a parameter that its type does not read, such as `a` for
  `"NORMAL"`, and names the parameters that the type reads. 2.0.3 kept such a parameter without a word.
* The methods `$transform_inplace()`, `$inverse_transform_inplace()` and `$fit_transform_inplace()` of
  `ml_zscore_scaler()` and `ml_lp_norm_scaler()` write into their argument and return nothing of it.
  `$fit_transform_inplace()` returns the scaler invisibly, and the other two return `NULL` invisibly, as in
  the C++ library and the Python package. 2.0.3 returned the scaled matrix, so `X <- scaler$transform_inplace(X)`
  must become `scaler$transform_inplace(X)`. The three methods stop for an input that cannot be written in
  place, such as a matrix in integer storage or a data frame. 2.0.3 scaled a copy of such an input and
  returned it, while the object of the caller stayed unscaled. `$transform()`, `$fit_transform()` and
  `$inverse_transform()` take such an input and return a scaled copy.
* `$get_centers()`, `$get_scales()` and `$get_dropped_indices()` of the two scalers stop before `$fit()`
  with "ZScoreScaler: get_centers() called before fit()." and the class `std::logic_error`, as in the C++
  library and the Python package. 2.0.3 returned an empty vector.
* `$get_dropped_indices()` of `ml_zscore_scaler()` and `ml_lp_norm_scaler()` returns an integer vector, as
  the T-solvers and `which()` do. 2.0.3 returned the positions in double storage.
* `ml_agglomerative_cluster()` stops for `use_memory_mapping = FALSE` when `data` is a memory-mapped matrix,
  because the distances of such a matrix stay in a memory-mapped file. The default counts as `TRUE` for such
  an input. 2.0.3 ignored the argument then. The Python package refuses it in the same words.

* `$get_beta()` of a T-solver returns the p + L coefficients, the predictors first and then the dummies, as
  the column of `$get_beta_path()` at the step, as in the C++ library and the Python package. 2.0.3 returned
  the first p, so an index of `$get_active_dummy_indices()` gave `NA` there. Code that reads `$get_beta()[j]`
  for a predictor `j` is not affected, while `length()` grows by the number of dummies.
* `$get_beta()` and `$get_intercept()` of a T-solver stop for a negative `step` other than -1, which reads the
  last step, and `$get_intercept()` names itself in the text of a step outside the path. 2.0.3 read the last
  step for every negative step.
* A file that `$save()` of a T-solver writes names the class of the solver, and `$load()` stops for a file of
  another class with "TLASSO: load(): the file holds a 'TSolverLARS' and not a 'TSolverLASSO'.". A file of
  2.0.3 loads as before, while 2.0.3 cannot read a file of this release. In 2.0.3 a file of another class
  loaded in silence, and some solvers then ran on a path of no solver.
* `n_threads` of `ml_ridge_cv()` and `ml_elastic_net_cv()` changes nothing: a fit and its folds run their
  products at one thread, so the CV errors and the pick are the same for every budget. With a larger budget
  they differed in the last bit in builds without a BLAS, and the budget gave no speed-up.

## Fixed

* The shared object of the package keeps its debug symbols on Linux. Up to 2.0.3 a rule of `src/Makevars`
  removed them after linking with `strip --strip-debug`, and the CRAN policy asks packages not to remove
  diagnostic information such as symbols in shared objects. The installed package is larger on Linux for
  it. The code and the results do not change.
* The estimated FDR of an empty screening selection is 0 again, because an empty selection makes no
  false discovery, and one over the number of selected variables otherwise. 2.0.2 had set it to 1.
  `trex_biobank_screening_selector()` runs the T-Rex selector whenever the screening variant that it takes
  selected nothing, as step 2.3 of Algorithm 1 of the screening paper says. An acceptance window that
  reaches up to 1 accepted an empty screening result before and returned it. With the default window of
  0.05 to 0.15 the decisions are those of 2.0.3, and the two screening estimates that a result reports for
  an empty selection move from 1 to 0.
* Help texts that said something else than the code are corrected. `max_dummy_multiplier` of
  `trex_biobank_screening_control()` is used by the fallback T-Rex selector, where the help said "Not used",
  and `use_bootstrap_ci` has no effect there. `exch_tie_floor` lies in `[0, 1)` and is clamped into it. The
  estimate of `corr_coef` for `"AR1"` is the magnitude of the mean lag-1 autocorrelation of the rows, and
  the help names the estimator of the 1.x versions. `$fit()` of `ml_zscore_scaler()` and
  `ml_lp_norm_scaler()` takes a file opened `"READ_ONLY"`. `lambda2` of `tsolver_options()` is read by five
  solvers. The help of `hc_linkage` names the refusal of `"MEDIAN"` and `"CENTROID"`, the help of `lambda2`
  the warning for `0`, and the help of `corr_max` of `trex_gvs_control()` its range.
* Help texts that left something out are completed. A control function states the rules that its selector
  applies to the base settings, such as the L-loop strategies that `trex_gvs_selector()` and
  `trex_screening_selector()` refuse, and it names its selector by the function. The help of
  `ml_agglomerative_cluster()` says what each metric computes and describes the columns of the linkage
  matrix. The methods of `ml_zscore_scaler()`, `ml_lp_norm_scaler()` and `ml_ridge_cv()` state what they
  return, where 23 of them said "Value.". The help of `$get_cv_min()` gives the scale of the lambda, which
  T-Rex+GVS multiplies by `p / 2`. The in-place methods of the scalers say that every name of the matrix
  changes. The metric functions take every index once. The two forms of `prior_groups` name each other.
* A count of a control list is checked before it reaches the library. A negative or missing `K` or
  `hc_grid_length` stops with an error that names the argument, such as "trex_control: K must be a whole
  number >= 0. Got: -1". In 2.0.3 such a value went through a conversion that C++ leaves undefined. On an Apple
  silicon Mac `K = -1` was read as 0 and refused with "Got: 0", and `hc_grid_length = -1` ended the R session.
  `max_dummy_multiplier` and `tloop_max_stagnant_steps` get the same check for a control list that is changed
  by hand. The control function stops a negative value of the two itself, as it did in 2.0.3. The range of a
  count stays with the library, so `K = 1` stops with its text as before.
* `set_tie_seed()` of a T-solver stops for a seed that is negative, missing or above 4294967295, and so does
  `tsolver_options(tie_seed = NA)` when the solver is built. In 2.0.3 such a value was converted without a
  check and the call returned without a word. A negative `tie_seed` of the options keeps its meaning, a seed
  from the entropy source.
* `set_kahan_refresh_interval()` of a T-solver of the LARS family stops for an interval that is negative,
  missing or 0, and the interval stays as it was. In 2.0.3 an interval of -1 was stored as the largest count
  there is, so the refresh never ran, and the solver reported an interval of -1, and an interval of 0 gave a
  line on the console. The warning for an interval above 100 is a warning of R now and can be caught.
* `ml_svd(block_size = 0)` is refused by the library as well, so the C++ library and the Python package no
  longer run without an end on a wide design or on the randomized path. R refused the value before.
* A getter of a fitted quantity of `ml_ridge_cv()`, `ml_elastic_net_cv()` and `ml_elastic_net()` stops
  before `fit()` with a text that names it, such as "RidgeCV: get_index_min() called before fit().". In 2.0.3
  `index_min()` and `index_1se()` answered 1 and `get_lambdas()` an empty vector, which a caller could not
  tell from a result.
* A `NaN` is refused where a range is checked: `opt_thresh`, `lambda2` and `rho_afs` of a control, `lambda2`
  and `rho_afs` of `tsolver_options()`, `corr_max` of `trex_gvs_control()`, and the ratio and `alpha` of the
  cross-validations. In 2.0.3 a `NaN` passed these checks.
* `mem_matrix()` stops for a negative size with a text of the package, where 2.0.3 gave "size_t overflow in
  18446744073709551615 * 2". The new `mem_create()` checks its sizes the same way.
* `fit()` of `ml_ridge_cv()` and of `ml_elastic_net_cv()` stops for a seed that is negative, missing or above
  4294967295, and takes a seed above the integers of R. In 2.0.3 a negative or missing seed was converted
  without a check.
* `metric_fdp_dense()` and `metric_tpp_dense()`, the new names of `trex_fdp_dense()` and `trex_tpp_dense()`,
  count a coefficient as zero when its absolute value is at most machine epsilon, `.Machine$double.eps`, by
  default. The default of `eps` was 1e-15, while the C++ library and the 1.x versions of the package use
  machine epsilon. A result changes only when a coefficient has an absolute value between 2.2e-16 and 1e-15.
  A call that passes `eps` is not affected.
* `metric_fdp()`, the new name of `trex_fdp()`, returns 1 for a non-empty selection under an empty true
  support, the null model, where every selected variable is a false positive. `trex_fdp()` returned 0 in
  that case in the versions 2.0.0 to 2.0.3, while `trex_fdp_dense()`, the C++ library, the Python package
  and the 1.x versions of the package return 1. An average of the FDP over runs of a null model was 0 for
  that reason, whatever was selected. A result changes only for an empty true support. An empty selection
  keeps the FDP 0.
* `mem_matrix()` refuses a `mode` that names no access mode. In the versions 2.0.0 to 2.0.3, where the modes
  were `"readwrite"` and `"readonly"`, every string but `"readonly"` mapped the file for writing, without a
  message. After a typo such as `mode = "read"` or `mode = "readOnly"` the handle refused `[<-`, but the
  methods that write in place did not, so `MLZScoreScaler$transform_inplace()` changed a file that was meant
  to be read alone. `mode = "read"` is an error now, and `mode = "readOnly"` opens the file read-only.
* `$load()` of a T-solver refuses a writer built on other data or with other options than the saved solver.
  In the versions 2.0.0 to 2.0.3 such a load was accepted, and the writer later wrote its own matrices back
  with the saved statistics and changed them, in a probe by up to 15 in `X`. The documented resume, a writer
  built with the same options on the same data, is not affected. The help of `$load()` called the loaded
  solver a reader in every case, and it now states the contract of the class page.
* A memory-mapped matrix that is open in `"READ_ONLY"` mode returns a single element, as in `x[1, 1]`. In
  the versions 2.0.0 to 2.0.3 such a read stopped with "Cannot write element: matrix is in ReadOnly mode",
  while a row, a column and a block were read. A matrix that is open for writing was not affected.
* `$get_norm_type()` of the Lp-norm scaler returns the norm that `norm_type` took, `"L1"` or `"L2"`. In
  the versions 2.0.0 to 2.0.3 it returned 0 and 1, where its help said 1 and 2. The scaling itself was not
  affected.
* T-LARS, T-LASSO, also inside `tsolver_enet_aug()` and `tsolver_ienet_aug()`, and T-Stagewise take the full
  least-squares step once the active set reaches its bound. No variable joins then, and a LASSO drop can still
  end the step, as in `lars` and `tlars` and as `tsolver_enet()` and `tsolver_ienet()` did. Up to 2.0.3 the step
  ended at an entry time, which at the bound rests on rounding, and the augmented solvers could part from their
  twins there. No step is longer than the full step, as in `lars`. In 225 runs of `trex_selector()` with
  `"TLARS"`, `"TLASSO"` and `"TSTAGEWISE"` and in 294 runs of the selectors of the elastic nets no result
  changed.
* `trex_gvs_selector()` and `trex_spca_selector()` pass the tolerance `tol` of their control, 1e-6 by default,
  to their solvers, as `trex_selector()` does. Up to 2.0.3 they ran at machine epsilon and ignored `tol`. A
  path that reaches the rank of its data now ends there by the end test of the solver instead of going on with
  steps that rest on rounding. In 294 probe runs no selection changed, and the relative occurrences changed in
  8, all on one design with n = 20 and p = 60.
* `trex_gvs_selector()` with `gvs_type = "IEN"` and `"TIENET_AUG"` hands the solver the centered dummies and the
  options of `"TIENET"`. Up to 2.0.3 the solver centered `X`, `D` and `y` itself, which under
  `scaling_mode = "NONE"` on data that are not centered solved another problem than `"TIENET"`. The selections
  differed in 8 of 12 probe runs. Under `"L2"` and `"ZSCORE"` no result changes.
* `trex_spca_selector()` under `scaling_mode = "NONE"` lets its T-Rex+GVS runs count the intercept of the data,
  which it centers in every run. Up to 2.0.3 they allowed one active variable more, as on data that are not
  centered.
* `$load()` of `tsolver_enet_aug()` and `tsolver_ienet_aug()` at `lambda2 = 0` with `normalize` or `intercept`
  continues the saved path. Up to 2.0.3 the load into the solver continued on another path, in a probe in 96 of
  384 configurations, all of them at `lambda2 = 0` with one of the two options.
* A refused `$load()` leaves the solver as it was. Up to 2.0.3 a reader whose load was refused had its fields
  overwritten already.
* `$reconnect()` of a solver that holds a response refuses `X` with another number of rows. Up to 2.0.3 it was
  accepted without a message.
* `$load()` of a T-OMP solver on another response continues with the products of that response. Up to 2.0.3
  the solver kept the cached products of the old one.
* `$load()` refuses a file that another C++ standard library wrote, with an error that names the solver. The
  file holds the state of the tie breaker as text, and libstdc++ (Linux, Windows) and libc++ (macOS) write it in
  different forms. Up to 2.0.3 such a file loaded with a partial state of the tie breaker, without a message.
* An error about the temporary directory names the directory and the reason of the system. Up to 2.0.3 a
  directory that did not exist or could not be written gave "Failed to create temp directory after 10
  attempts", and the memory-mapped distance matrix of the clustering gave "Failed to create mmap file."
  without the file.
* `$load()` of every T-solver and of `ml_zscore_scaler()` and `ml_lp_norm_scaler()` refuses a damaged file
  before it allocates a size stored in it, with an error that names the solver or scaler and the file. Up to
  2.0.3 a damaged length asked for an allocation of its own size. In a probe a length of 2^28 allocated 2 GiB
  before the read failed, and a length of 2^40 ended the process.
* No warning of the C++ library calls R from a worker thread anymore. Up to 2.0.3 a warning of a random
  experiment, such as a dummy column of near-zero scale under `verbose = TRUE` or a warning of a solver, was
  printed from a worker thread of the parallel region, where R must not be called. No crash was seen, and the
  evidence is the code path. Now the worker threads collect such a warning, and it reaches R after the call.
* A selector that refuses an option of its own leaves `X` as it was. In 2.0.3 `trex_da_selector()`,
  `trex_gvs_selector()`, `trex_screening_selector()` and `trex_tikhonov_selector()` checked their own options
  after the design had been standardized in place, so a refusal such as `rho_thresh_da = 2` or `corr_max = 2`
  gave `X` back equal up to rounding only. In a probe 444 of 2,000 entries differed from their values before
  the call. The checks run before `X` is touched now, behind those of the base control.
* `trex_spca_selector()` checks its whole control and the design when it is constructed. In 2.0.3 `K = 1`, a
  `NaN` in `X` and a constant column of `X` passed the construction and stopped `select()`, after `X` had been
  centered and the PCA had run. The construction reads `X` and does not change it.
* `trex_biobank_screening_selector()` checks its control and the data when it is constructed. In 2.0.3 `K = 1`,
  a `NaN` in `X` or in the response stopped `select()` at the first phenotype, and a target `tFDR` outside
  [0, 1] was reported only when a phenotype needed the fallback T-Rex selector, so a run whose estimates met
  the bounds ended without an error.
* `trex_gvs_selector()` refuses a `lambda2` that is not finite, as `trex_tikhonov_selector()` does. In 2.0.3
  `lambda2 = NaN` was read as "not supplied" and the cross-validation chose a value, and `lambda2 = Inf` ran
  as a fixed value.
* `trex_gvs_selector()` checks `cv_n_folds`, `cv_n_lambda`, `cv_n_lambda1` and `cv_n_lambda2` at construction
  when a rule will choose `lambda2`, with a text that names the selector and the argument, such as
  "TRexGVSSelector: cv_n_folds must be in [2, n]. Got: cv_n_folds = 1, n = 80". In 2.0.3 the tuner stopped
  `select()` with
  "enet_cv_ccd::fit: n_folds >= 2".
* `trex_spca_control()` leaves the range of `K` to the library, as the other control functions do, so `K = 0`
  and `K = 1` stop the construction of the selector with "TRexSPCASelector: K must be >= 2. Got: 0". In 2.0.3
  `trex_spca_control(K = 0)` stopped with "K >= 1L is not TRUE", and `K = 1` passed until `select()`.
* An error whose positions the package rewrites to those of R keeps the C++ class of the library. In 2.0.3 a
  non-finite entry or a constant column of `X` stopped a selector with a plain error, so
  `tryCatch(..., "std::invalid_argument" = )` passed it by, while it caught `K = 1`.
* The metric functions that take index vectors (`metric_fdp()`, `metric_tpp()`, `metric_precision()`,
  `metric_recall()`, `metric_f1()`, `metric_summary()` and the three counts) stop for an index that is missing
  or negative, with a text that names the function, the argument and the position, such as "metric_fdp:
  selected_indices must hold whole numbers >= 0. Got: NA at position 2". In 2.0.3 such an index went through
  a conversion that C++ leaves undefined. On an Apple silicon Mac it was read as the index 0, so
  `trex_fdp(c(NA, -5, 0), 0)` returned 0 without an error.
* An error of `ml_agglomerative_cluster()` speaks of the matrix as it was passed. An entry that is not
  finite is named by its row and its column, counted from 1, such as "data[4, 2] is not finite". 2.0.3 named
  the same entry "row 1, column 3", with the row and the column exchanged and counted from 0. A matrix with
  one row stops with "data must have at least 2 rows, the objects to cluster", where 2.0.3 asked for "at
  least 2 columns".
* `tsolver_ienet()` and `tsolver_ienet_aug()` check `groups` in the terms of R, as the selectors do. The
  groups are numbered 1 to M without gaps, with one whole number per variable, and other numbers stop with
  an error that names this rule. In 2.0.3 the texts counted from 0, as the C++ library does. Groups that
  were counted from 0 stopped with "groups must be 0-based non-negative ids", a missing group 2 with "id 1
  is missing", and a fraction such as 1.5 was cut off without a word.
* A warning of a T-solver that names a dropped column counts it from 1, as `$get_dropped_indices()` does. A
  duplicate of another column in column 13 warns "TLARS: variable 13 is collinear with the active set and
  was dropped.", and `$get_warnings()` holds the same number. In 2.0.3 the warning and the record showed the
  position of the C++ library, which counts from 0 ("Variable 12 collinear; dropped.").
* `trex_control()` and the control functions that build on it refuse a missing value and a vector at
  `max_dummy_multiplier`, `tloop_max_stagnant_steps`, `max_outer_threads` and `max_inner_threads` with the text
  of the package, such as "trex_control: max_dummy_multiplier must be >= 1. Got: NA". In 2.0.3
  `trex_control(max_dummy_multiplier = NA)` stopped with R's "missing value where TRUE/FALSE needed".
* `ml_ridge_cv()$fit()`, `ml_elastic_net()$fit()` and `ml_elastic_net_cv()$fit()` stop for a design without
  columns with "RidgeCV: fit(): the number of columns of X must be >= 1. Got: 0", and the same sentence for
  the other two. In 2.0.3 such a call aborted the R session.
* `ml_cut_tree()` and `ml_cut_tree_by_height()` stop for an id or a size of the linkage matrix that is no whole
  number ("cut_tree: merge 1 refers to cluster id 1.5, which is no whole number."), where 2.0.3 cut it off.
  A merge has to record the sum of the sizes of its two clusters, so an `n_objects` that does not fit the
  matrix stops ("... so the linkage matrix and n_objects = 7 do not fit together."), where 2.0.3 returned a
  label for an object that does not exist. The texts of the cut count the merges and the ids from 1, as R
  does: "cut_tree: merge 2 refers to cluster id 0, which does not exist at that step (valid: 1 .. 7).", where
  2.0.3 said "merge 1 refers to cluster id -1" and "(valid: 0 .. 6)".

* A selector whose construction fails after it standardized `X`, such as for memory-mapped dummies without
  the disk space or the temporary directory, gives `X` back. 2.0.3 left the matrix of the caller standardized.
* Under `options(warn = 2)` a warning at the construction of a selector or a T-solver, which turns into an
  error, gives `X` back at once. 2.0.3 left it standardized and held until the next garbage collection.
* An R session that ends while a selector or a writer T-solver holds a memory-mapped file gives the file back,
  as the C++ library and the Python package do. 2.0.3 left the file standardized.
* `mem_matrix()` stops for a file that exists and holds data of another size, with "MemoryMappedMatrix: the
  file '...' has 160 bytes, and the 2 x 3 matrix needs 48. ...", and for `rows` or `cols` of 0. 2.0.3 cut or
  grew the file to the given size, so a wrong `rows` or `cols` lost the data of the file, and a second handle
  of the file then ended R with a bus error. `mem_matrix_from()` replaces a file that exists, so a handle that
  maps it keeps its own data.
* `[` and `[<-` of a memory-mapped matrix stop for a logical index with "the row index must be numeric. Got:
  a logical value". 2.0.3 read `TRUE` as 1 and read or wrote one element in silence. A lone `NA` goes on to
  the check of the bounds, as at the other numbers of the package.
* `$execute_step()` of a writer T-solver stops after `$restore()`, until `$reconnect()` binds matrices in the
  standardized state of the solver. 2.0.3 ran on the raw matrices with the state of the standardized ones
  and gave a wrong path without a word.
* A writer T-solver stops for an entry of `X` or `D` that is not finite, with "TLARS: X[5, 2] is not finite
  (NaN or Inf). ...", before it writes. 2.0.3 turned the whole column into `NaN`, also in the matrix of the
  caller after `$restore()`. A T-solver stops for a design without rows or columns.
* `ml_pca()$fit()` with centering or normalization holds its matrix as a writer T-solver does, so a selector
  or a writer on that matrix stops until `$restore()`, and the in-place transforms of the scalers stop for a
  matrix that a selector, a writer or a PCA holds. 2.0.3 let them write into the held matrix, and the selector
  then wrote its own inverse over it, so the data stayed changed.
* `trex_normalize_design()` stops for a design without rows with "trex_normalize_design: X must have at least
  one row and one column. Got: 0 x 5". 2.0.3 ended the R session.
* `$load()` of a TIKNET file with a damaged index of its penalty matrix stops as a damaged file. 2.0.3 ended
  the R session. The load of a scaler stops for centers and scales of other lengths, and a refused load
  leaves the scaler as it was.
* A refit of `ml_ridge_cv()` or `ml_elastic_net_cv()` that stops after its checks leaves no earlier fit, so
  the getters stop as before a first fit. 2.0.3 read the indices of the earlier fit on the new grid.
  `ml_elastic_net_cv()` stops for a training fold of fewer than 2 rows before it fits.
* `trex_tikhonov_selector()` and `trex_tikhonov_lambda2_power_rule()` take a symmetric or a dense
  `tikhonov_K` of the package Matrix, such as the `dsCMatrix` that `Matrix()` gives for a symmetric matrix,
  as `tsolver_tiknet()` does. 2.0.3 stopped with "Need S4 class dgCMatrix for a sparse matrix".
* The selectors that cluster the columns stop for a design of one column at construction, with their own
  name, such as "TRexGVSSelector: without prior_groups the selector clusters the columns, which needs at least
  2 of them. Got: p = 1". These are `trex_gvs_selector()` without `prior_groups`, `trex_da_selector()` with
  `da_method = "BT"` and `trex_tikhonov_selector()` with `cluster_dummies` and without `prior_groups`. 2.0.3
  stopped in `$select()` with a text of the clustering.
* The cluster dummies of `trex_gvs_selector()` and `trex_tikhonov_selector()` are the same for every thread
  count. In a build without a BLAS a cluster of about 200 columns and more changed in the last bits with it.
* A memory-mapped run asks for no fixed 5 GiB of free disk for the checkpoints of its warm starts, which are
  ordinary files, and a dummy file that fails takes the temporary directory of the run with it.

## New

* The metrics that evaluate a selection have the prefix `metric_`, because they serve any selector and not
  the T-Rex selectors alone. `metric_fdp()`, `metric_tpp()`, `metric_precision()`, `metric_recall()`,
  `metric_fdp_dense()` and `metric_tpp_dense()` are the new names of `trex_fdp()`, `trex_tpp()`,
  `trex_precision()`, `trex_recall()`, `trex_fdp_dense()` and `trex_tpp_dense()`.
* `metric_true_positives()`, `metric_false_positives()` and `metric_false_negatives()` return the three
  counts of a selection. `metric_f1()` returns the F1 score of a selection, and `metric_f1_score()` the F1
  score of a given precision and a given recall. The C++ library and the Python package have the same
  functions.
* `metric_summary()` returns the three counts, the FDP, the TPP, the precision and the F1 score of a
  selection in one named numeric vector. In the loop of a simulation study `replicate()` gives the matrix
  of all runs at once, and its row means estimate the FDR and the TPR.
* `trex_set_temp_dir()` moves the temporary files of the package, the memory-mapped dummy matrices of
  `trex_control(use_memory_mapping = TRUE)` and the memory-mapped distance matrices of the clustering,
  from `tempdir()` to another directory, for example to a volume with more free space. The C++ library
  (`TempDirManager::set_custom_temp_dir()`) and the Python package (`trexselector.utils.set_temp_dir()`)
  have the same setter. A directory that does not exist is refused at once, with an error that names it,
  and so is an empty string, which the library reads as the default of the system and not of the package.
  `trex_get_temp_dir()` tells the directory in use, as `trexselector.utils.get_temp_dir()` does in Python.
* `ml_cut_tree_by_height()` cuts a linkage matrix at a height. The merges up to this distance are kept, and
  the result holds the cluster of each object. The height is on the scale of the third column of the
  linkage matrix. The C++ library and the Python package have the same function, `cut_tree_by_height()`.
* `trex_library_version()` tells the version of the C++ library that the package is built from, which
  differs from the version of the package. The Python package tells it with
  `trexselector.utils.library_version()`, and the C++ library with `trex::utils::library_version()`.
* `options(TRexSelector.old_names = "error")` makes a call under a deprecated name stop instead of warn,
  which finds the old names of a script. The default is `"warn"`.
* The memory-mapped matrix has six more functions, which the C++ library and the Python package have as
  well. `mem_create()` gives a new file of zeros and refuses a file that exists unless `overwrite = TRUE`.
  `mem_info()` returns the file name, the shape, the size in bytes, the access mode and whether the matrix
  is open. `mem_close()` writes the pages back and releases the mapping, and `mem_unlink()` removes the
  file as well. `is_mem_matrix()` tests for a memory-mapped matrix, and `as_mem_matrix()` coerces a numeric
  matrix to one.
* `mem_close()` and `mem_unlink()` are refused while an object still holds the matrix, because they release
  the memory that the object works on. A selector, a T-solver and an `MLPCA` object hold the matrix they
  were constructed on. After `rm()` of the object the call works, without a call of `gc()`.
* A closed memory-mapped matrix answers `dim()`, `print()` and `mem_info()`, and `print()` shows the line
  "State: closed". Every access to its data is an error.
* The T-solvers have `holds_preprocessed()` and `reconnect(X, D)` of the C++ library. `holds_preprocessed()`
  is `TRUE` for a writer that holds `X` and `D` preprocessed in place and `FALSE` for a reader and after
  `$restore()`. `reconnect()` binds a solver to other matrices of the same sizes, such as a memory-mapped
  copy of the data, and refuses a writer that holds its matrices preprocessed for other ones.
* Every selector has the field `T_star`, the stopping time of the selection, as the C++ library and the
  Python package have it.
* `$select()` of a T-Rex selector ends with a jackknife of its FDP estimate over the K random experiments,
  which gives the two new fields `mean_FDP_hat` and `sd_FDP_hat`. The jackknife leaves each experiment out
  once and forms the estimate of the selected cell (`v_thresh`, `T_star`) again from the others, with the
  selection of the run held. `mean_FDP_hat` is the mean of the K pseudo-values, cut to the range from 0
  to 1, and `sd_FDP_hat` is the standard error of the estimate with respect to the random experiments, the
  standard deviation of the pseudo-values over the square root of K. It describes the influence of the
  dummies on the estimate and carries no confidence level. The step has no option of the control, reads
  the outcomes of the experiments and changes no other result. T-Rex, T-Rex+Tikhonov, T-Rex+GVS and
  T-Rex+DA compute the two numbers, T-Rex+DA at its selected cell. Both are `NaN` before `$select()`, and
  T-Rex+Screening reports `NaN` after a run as well, because its estimate, one over the number of selected
  variables, cannot move over the random experiments once the selection is held. A run with an empty
  selection reports 0 for both. `$get_result()` holds the two fields behind `voting_grid`, and the C++
  library and the Python package have the same fields. T-Rex+SPCA reports one pair per component, in two
  vectors of length `M` beside `active_sets`, which are empty before `$select()` and hold 0 for a component
  without a selected variable.
* Every selector with `$select()` has `$get_result()`, which returns the result as a plain list of the class
  of the C++ library, such as `TRexDAResult`, with the fields of that result in their order. The list holds
  no pointer, so it survives `saveRDS()` and the return from a parallel worker. For the methods `"BT"`,
  `"NN"` and `"PRIOR_GROUPS"` of T-Rex+DA the matrices `FDP_hat_mat` and `Phi_mat` of the result are empty,
  as in the C++ library and the Python package, because the values of every correlation threshold are in
  `FDP_hat_array_bt`, `Phi_array_bt` and `R_array_bt`. The fields of the selector hold the two matrices at
  the reference threshold.
* The selector objects print one line with the class, n, p and the target FDR, then the selection and the
  stopping times. The results and the records print their class and one line per element.
* Every selector has `$can_select()`, which tells whether `$select()` can still run. A selector runs once,
  so it is `FALSE` after `$select()`, also one that ended with an error, after `$restore()` gave `X` back
  and after `$run_pilot_only()` of `trex_tikhonov_selector()`. The print of a selector reads it and says
  that such a selector can no longer run. The C++ library and the Python package have the same method.
* The result of `$get_result()` holds `selected_indices`, the indices of the selected variables counted from
  1, beside the logical vector `selected_var`. The results of the C++ library and of the Python package
  hold the same field, counted from 0.
* `$get_statistics(results)` of the biobank screening returns the statistics of the records of
  `$select()` as a `TRexBiobankScreeningStatistics`, as the C++ library and the Python package do.
* `mem_release_residency()` writes the changed pages of a memory-mapped matrix to its file and lets the
  system drop the pages from memory. The matrix stays open, and the next read loads the data from the file
  again. A call after each block keeps the memory small while a large file is filled block by block. The
  C++ library and the Python package have the same function.
* `trex_da_control(da_method = )` takes `"PRIOR_GROUPS"`, as the C++ library and the Python package do. The
  method needs `prior_groups` and is refused without them. A selector sets it itself when `prior_groups` are
  supplied, so a run does not change.
* `mem_info()` returns a list of the class `MemoryMappedMatrixInfo`, and `$compute()` of `ml_svd()` a list
  of the class `SVDResult`, the names of the C++ library and the Python package. Both print their class and
  one line per element, and every read of an element is as before.
* `ml_pca()` takes the settings `center`, `normalize` and `n_threads`, and `$fit(X, M)` takes the data, the
  shape of the C++ library and the Python package. `$fit(X, M)` returns the result, a list of the class
  `PCAResult` with the scores `Z`, the loadings `V` and `explained_variance`. A second `$fit()` gives the
  matrix of the first one back and fits the new data. A memory-mapped file opened in `"READ_ONLY"` mode is
  fitted without a write when `center` and `normalize` are off. `mem_close()` waits for the object from its
  `$fit()` on.
* `trex_control(precentered = )` and the controls of every selector state under `scaling_mode = "NONE"` that the
  caller centered `X` and `y`. The solvers then count the intercept, so the active set is capped at n - 1 as
  under `"L2"` and `"ZSCORE"`, and a design pre-normalized with `trex_normalize_design()` selects exactly as the
  raw design under `"L2"`. The selector warns once if a column or the response is not centered. The default
  `FALSE` takes `X` and `y` as supplied, for example a dictionary whose columns must not be centered. In
  `trex_spca_control()` the field has no effect, because T-Rex+SPCA centers `X` in every run.
* `$get_lambda()` of `tsolver_enet_aug()` and `tsolver_ienet_aug()`, one value per step on the scale of the
  twin, and `$get_alpha()` of `tsolver_enet_aug()`, as `tsolver_enet()` has them.
* More T-solvers have the getters of their quantities, as in the C++ library. `tsolver_ienet()` and
  `tsolver_tiknet()` remove variables as `tsolver_lasso()` does and have `$get_num_removals()` and
  `$get_cycling_ratio()`. The Kahan refresh interval acts in the steps of `tsolver_lasso()`,
  `tsolver_stagewise()`, `tsolver_ienet()` and `tsolver_tiknet()` as it does in `tsolver_lars()`, and the four
  have `$get_kahan_refresh_interval()` and `$set_kahan_refresh_interval()`. `tsolver_enet()` and
  `tsolver_enet_aug()` have `$get_lambda2()`.

## Deprecated

* `trex_fdp()`, `trex_tpp()`, `trex_precision()`, `trex_recall()`, `trex_fdp_dense()` and `trex_tpp_dense()`
  are deprecated. Each one stays for one release, raises a deprecation warning that names its new name and
  calls it. The new name has the prefix `metric_` in place of `trex_`, so `trex_fdp()` becomes
  `metric_fdp()`. The help of an old name is the page of the new function.
* `$new()` of the eight ML classes, such as `MLZScoreScaler$new()`, is deprecated and warns, and so are the
  sixteen old method names of the ML classes and the old argument names of the clustering. Each stays for
  one release. A class of a user that inherits from an ML class keeps working.
* `ml_linkage_method` and `ml_distance_metric` are deprecated. Each use of an entry warns and gives its
  string, so `ml_linkage_method$Ward` is `"WARD"`. The integer codes of the versions before, such as
  `method = 0`, warn and are read as their strings.
* `ml_agglomerative_cluster()` without `method` is deprecated, warns and uses `"WARD"`, because the C++
  library and the Python package require the argument.
* The argument `mat` of `mem_matrix_from()` has the name `data`, as in the C++ library and the Python package.
  The old name stays for one release and raises a deprecation warning. A call by position is not affected.
* A function of the prefix `ml_` constructs each ML method: `ml_zscore_scaler()`, `ml_lp_norm_scaler()`,
  `ml_svd()`, `ml_pca()`, `ml_ridge()`, `ml_ridge_cv()`, `ml_elastic_net()` and `ml_elastic_net_cv()`. The
  objects keep their classes, such as `MLZScoreScaler`.
* Sixteen methods of the ML classes have the names of the C++ library and the Python package. In
  `MLRidgeCV` and `MLElasticNetCV` these are `get_cv_min()`, `get_cv_1se()`, `get_index_min()`,
  `get_index_1se()`, `get_cv_mse()` and `get_cv_sem()` for `cv_min()`, `cv_1se()`, `index_min()`,
  `index_1se()`, `get_cv_errors()` and `get_cv_std()`, and in `MLRidgeCV` also `is_interpolating()` and
  `is_selection_at_grid_edge()` for `interpolates()` and `selection_at_grid_edge()`. In `MLElasticNet` they
  are `get_converged()` and `get_num_nonconverged()` for `converged()` and `n_nonconverged()`.
* The ML classes have the methods of the C++ library and the Python package that R lacked. Seven classes
  have `get_num_threads()` and `set_num_threads()`, `MLRidgeCV`, `MLElasticNet` and `MLElasticNetCV` have
  `is_low_memory()` and `set_low_memory()`, and `MLElasticNetCV` has `is_grid_truncated()` and
  `is_selection_at_grid_edge()`. The two scalers have `transform()`, `fit_transform()` and
  `inverse_transform()`, which return a scaled copy and leave their input unchanged, beside the methods
  that scale in place.
* `ml_agglomerative_cluster()` takes the linkage and the metric as strings in any case, such as
  `method = "WARD"` and `metric = "EUCLIDEAN"`, the enumerators of the C++ library and the Python package.
  Its argument `use_mmap` has the name `use_memory_mapping`, and the arguments `num_orig_objs` and
  `num_clusters` of `ml_cut_tree()` have the names `n_objects` and `n_clusters`.
* The access mode of `mem_matrix(mode = )` is `"READ_ONLY"` or `"READ_WRITE"`, the enumerators of the C++
  library and the Python package. R takes them in any case, so `"read_only"` works as well. `mem_info()` and
  `print()` show the enumerator. The old strings `"readonly"` and `"readwrite"` stay for one release and
  raise a deprecation warning.
* `bt_selection_mode` of `trex_da_control()` is deprecated. `"FeasibleOnly"`, the default, is the rule of
  Algorithm 1 of the dependency-aware T-Rex selector and becomes the only rule. `"RFaithful"` still runs,
  and `TRexDASelector` raises a deprecation warning for it. It is the rule of the 1.x versions of the
  package, which lets a cell of the calibration grid win although its FDP estimate exceeds the target.
  That is not the rule of Algorithm 1, and the FDR control theorem does not cover it. In the simulations
  behind this step it was in no setting better beyond the noise. It raised the realized FDR and lowered
  the power, most with NN at low correlation, where it exceeded the target.
* `$new()` of the sixteen T-solver classes, such as `TLARS_Solver$new()`, is deprecated and warns. A
  function of the prefix `tsolver_` constructs each solver, such as `tsolver_lars()`, and the classes have
  the names of the C++ library and the Python package, such as `TSolverLARS`, with `TSolverOOLS` for
  `TOOLS_Solver`. For one release an object carries its old class name as well, so
  `inherits(solver, "TLARS_Solver")` stays `TRUE`, and a class of a user that inherits from an old name
  keeps working.
* `get_cp_with_sigma()` of the T-solvers is deprecated and warns, because `get_cp(sigma_hat_sq)` takes the
  noise variance now. `get_tikhonov_k()` of the TIKNET solver has the name `get_tikhonov_K()`, and the old
  name warns. Both old names stay for one release.
* `trex_screen_control()` and `trex_biobank_control()` have the names `trex_screening_control()` and
  `trex_biobank_screening_control()`, the names of the C++ library and the Python package. Sixteen arguments
  of the control functions have the names of the C++ library and the Python package as well. These are
  `solver_type` and `opt_thresh` of `trex_control()`, `corr_coef` and `rho_thresh_da` of the DA and the
  screening control, `lambda2` of the GVS, SPCA and Tikhonov controls, `solver_type` of the GVS and the
  SPCA control in place of `en_solver`, `prior_groups` of the GVS control, `screening_method` and
  `use_bootstrap_ci` of the screening control, `spca_mode` of the SPCA control and `pilot_dummy_multiplier` of
  the Tikhonov control. Each old name stays for one release and raises a deprecation warning.
* The dummy types `"StudentT"`, `"UniformSphere"` and `"ConstrainedSparseRademacher"` and the SPCA mode
  `"ActiveSet"` are deprecated. Each warns and is read as `"STUDENT_T"`, `"UNIFORM_SPHERE"`,
  `"CONSTRAINED_SPARSE_RADEMACHER"` or `"ACTIVE_SET"`.
* The arguments of the constructors are named by the type of their control: `trex_control` of
  `TRexSelector$new()`, `screening_control`, `tikhonov_control`, `biobank_screening_control` and
  `spca_control`. The old names `control`, `screen_control`, `tik_control` and `biobank_control` stay for one
  release and warn when a call writes them.
* `$new()` of the seven selector classes, such as `TRexSelector$new()`, is deprecated and warns. A
  function constructs each selector, `trex_selector()`, `trex_da_selector()`, `trex_gvs_selector()`,
  `trex_screening_selector()`, `trex_biobank_screening_selector()`, `trex_spca_selector()` and
  `trex_tikhonov_selector()`. The functions take the data and one control, `(X, y, <method>_control)` and
  `trex_spca_selector(X, spca_control)`, as the C++ library and the Python package do, and a control of
  `NULL` takes the default control. For one release `$new()` takes the arguments of 2.0.3 in their order and
  writes `tFDR`, `seed` and `verbose`, and `M` for T-Rex+SPCA, into a copy of the control. A field that the
  call leaves out keeps the value of the control. The class names do not change, so
  `inherits(sel, "TRexDASelector")` and a class of a user that inherits from a selector keep working.
* The calls of `trex_gvs_lambda2_power_rule()` and `trex_tikhonov_lambda2_power_rule()` in the order of 2.0.3,
  `(X, y, tFDR, <control>, control, seed, grid, knee_tolerance, verbose)`, and the calls with `tik_control` are
  deprecated. They run for one release and warn once. By name, each of `tFDR`, `seed`, `verbose`, `grid` and
  `knee_tolerance` beside a call of today warns and goes into a copy of its control. Such a call keeps the
  seed 0 of 2.0.3 for a control at its default seed, so a seed that the control sets stays, and it runs quiet
  unless it passes `verbose`.
* `target_FDR_trex` of `trex_biobank_screening_control()` has the name `tFDR`, and the old name warns for one
  release. The old function name `trex_biobank_control()` keeps the argument order of 2.0.3,
  `(lower_bound_FDR, upper_bound_FDR, target_FDR_trex)`, and `trex_screen_control()` keeps its order and its
  argument names of 2.0.3, `(use_bootstrap_CI, R_boot, ci_grid_step, trex_method, cor_coef, rho_thr_DA,
  n_blocks)`.
* `trex_gamma_to_k()` and `trex_build_group_centering_k()` have the names `trex_gamma_to_K()` and
  `trex_build_group_centering_K()`, with the K of the papers. The old names warn for one release.
* Four arguments have the names of the C++ library and the Python package. `threshold` of `$fit()`,
  `$fit_transform()` and `$fit_transform_inplace()` of the two scalers is `thresh`, `X` of their
  `$inverse_transform_inplace()` is `X_scaled`, and `n` of `trex_set_num_threads()` is `n_threads`. The old
  names stay for one release and warn. A call by position is not affected.
* `ml_lp_norm_scaler(norm_type = )` takes `"L1"` and `"L2"`, in any case, the enumerators of the C++ library
  and the Python package. The numbers 1 and 2 stay for one release and warn.
* The fields of the selectors have the names of the C++ library and the Python package:
  `dummy_multiplier_L`, `FDP_hat_mat`, `Phi_mat`, `Phi_prime`, `R_mat`, `max_dummy_multiplier`,
  `use_max_T_stop`, `tloop_stagnation_stop`, `X_means` and `X_scales` of every selector, `corr_coef_used`
  and the arrays `FDP_hat_array_bt`, `Phi_array_bt` and `R_array_bt` of T-Rex+DA, `assigned_groups`,
  `num_groups` and `hc_linkage_used` of T-Rex+GVS, `avg_beta`, `bootstrap_used` and `corr_coef_used` of
  T-Rex+Screening, and `adjusted_explained_variance` and `cumulative_explained_variance` of T-Rex+SPCA.
  The old names, such as `L`, `phi_mat` and `max_clusters`, stay for one release and warn.
* The call `ml_pca(X, M)`, with the data in front of the settings, is deprecated. It stays for one release,
  warns and behaves as before: `X` is preprocessed at once, and `$fit()` without arguments fits once and
  returns the object. Use `ml_pca()` and `$fit(X, M)`.
* A negative `T_stop` of `$execute_step()` of a T-solver is deprecated. For one release it computes the full
  path as before and raises a deprecation warning. Use `T_stop = 0`.

# TRexSelector 2.0.3

## Fixed

* `TRexSelector`, `TRexDASelector`, `TRexGVSSelector`, `TRexTikhonovSelector`, `TRexScreeningSelector`,
  `TRexBiobankScreeningSelector` and `TRexSPCASelector` lost the class and the message of an error that was
  raised inside their random experiments, on systems where the package is built with the C++ library libc++
  while the R process also holds the GNU C++ library. R reported "c++ exception (unknown reason)". This is
  the configuration of CRAN's check flavor r-devel-linux-x86_64-fedora-clang, where the error of an
  unconverged coordinate descent of `TRexGVSSelector` arrived without its message. The error keeps its
  class and its message now. The defect was present since 2.0.0. Selections do not change.

# TRexSelector 2.0.2

## Changed

* `TRexDASelector` takes the penalty of the methods `"AR1"` and `"EQUI"` from the last step of the
  evaluated path and applies it to every step, as `"BT"`, `"NN"` and the prior groups always did. Up to
  2.0.1 the two methods recomputed the penalty at every step, which is the literal reading of the
  papers. A penalty per step makes the deflated occurrence history non-monotone, and the FDP estimate is
  then too small. In a Monte Carlo comparison of the two constructions for all methods (1,000 runs per
  setting) a penalty per step exceeded a target FDR of 0.1 with the nearest-neighbour method (0.15 and
  0.13 against 0.00 and 0.03 with the last step), and `"AR1"` gained 0.01 to 0.02 in true positive rate
  on AR(1) designs with the last step.
* Selections of `"AR1"` can differ slightly from 2.0.1. Those of `"EQUI"` did not change in any tested
  setting. The help of `TRexDASelector` and the vignette "T-Rex+DA" state the construction, the
  deviation from the papers and the evidence.
* `TRexDASelector` runs the greedy solvers with the exchangeable-tie band by default. `exch_tie_alpha`
  of `trex_control()` defaults to -1, which leaves the choice to the selector: `TRexDASelector` runs
  with a band of 0.25, every other selector without the band. A value of 0 switches the band off, and a
  positive value sets its width. Up to 2.0.1 the default was 0. Without the band the selector exceeded
  a target FDR of 0.2 with every greedy solver at a correlation of 0.9 between neighbouring variables,
  with an FDR of 0.21 to 0.27 in a Monte Carlo study on AR(1) designs (1,000 runs per setting), against
  0.13 to 0.17 with the band. The study shows the control up to a correlation of 0.9. At 0.95 the
  target no longer held, for the path solver `"TLARS"` as well. Selections of `TRexDASelector` with a
  greedy solver can differ from 2.0.1, and `exch_tie_alpha = 0` gives the run of 2.0.1.
* The exchangeable-tie band acts in every greedy solver. `"TGP"`, `"TACGP"`, `"TMP"` and `"TNCGMP"`
  ignored `exch_tie_alpha` up to 2.0.1, in a selector and as the stand-alone classes `TGP_Solver`,
  `TACGP_Solver`, `TMP_Solver` and `TNCGMP_Solver`. The help of the option names the seven solvers.
* `tsolver_options()` defaults to `lambda2 = 0.1` and `rho_afs = 0.3`, the values a selector hands to its
  solvers. Up to 2.0.1 they were 0 and 1. A stand-alone elastic-net solver built without `lambda2` no
  longer equals its lasso, and a stand-alone `TAFS_Solver` no longer runs forward stepwise. `lambda2 = 0`
  and `rho_afs = 1` give the earlier behaviour. The selectors do not change.
* `hc_linkage` of `trex_da_control()`, `trex_gvs_control()` and `trex_tikhonov_control()` takes the
  linkage in lower case, `"single"`, `"complete"`, `"average"` or `"wpgma"`, as the field
  `hc_method_used` returns it. The capitalized names of 2.0.1 (`"Single"`) are still accepted.
* `TRexScreeningSelector` and `TRexBiobankScreeningSelector` take the `lloop_strategy` of the control.
  Up to 2.0.1 they replaced it by `"STANDARD"` without a word. `"SEEDED"`, `"PERMUTATION"` and
  `"PERMUTATION_SEEDED"` now run, as in C++ and Python, and `"HCONCAT"` and `"SKIPL"` are refused with
  an error, because the screening is one pass at L = p. The default `"STANDARD"` gives the results of
  2.0.1.
* `TRexBiobankScreeningSelector` is quiet by default (`verbose = FALSE`), as in C++ and Python. Up to
  2.0.1 it printed its progress by default.
* `trex_biobank_control()` gains `target_FDR_trex`, the target FDR level of the fallback T-Rex selector
  (default 0.1), as in C++ and Python. `tFDR` of the constructor defaults to `NULL` and still works: a
  supplied value replaces the target of the control.
* `TRexTikhonovSelector` and `trex_tikhonov_lambda2_power_rule()` read their `lambda_2` grid
  (`pilot_grid`, `grid`) as values for columns of unit norm. Under `scaling_mode = "ZSCORE"` they run at
  the grid times `n - 1`, as the cross-validation rules already returned their pick. Up to 2.0.1 the
  grid was used as it was, so under `"ZSCORE"` the default grid meant a shrinkage `n - 1` times weaker
  than under `"L2"`. Selections with `"ZSCORE"` and a grid can differ from 2.0.1, those with the default
  `"L2"` do not. The pick is reported on the working scale, and the pilot record and the result of the
  power rule gain `grid_scale`. A single supplied `lambda_2` is used as it is, as before.
* `TRexSPCASelector` takes `tFDR` in [0, 1], as the other selectors do and as C++ and Python do. Up to
  2.0.1 it refused 0 and 1. An `M` above `min(n, p)` is refused at construction. Up to 2.0.1 that error
  came in `select()`.
* `TRexTikhonovSelector` and `trex_tikhonov_lambda2_power_rule()` run on the homotopy solver `"TIKNET"`
  and on it alone, as C++ and Python do. Up to 2.0.1 the default was the coordinate-descent solver
  `"TCDTIKNET"`, which stops at its sweep budget before it has converged once `lambda_2` times the
  penalty matrix is large. The default pilot rule then picked the largest `lambda_2` of its grid from
  unconverged runs: on the chain Laplacian of the vignette the default run of 2.0.1 selected 33
  variables with an FDP of 0.70 at a target of 0.1. Results change for every run of 2.0.1 that named
  no solver.
* The `control` of `TRexTikhonovSelector` and of `trex_tikhonov_lambda2_power_rule()` defaults to
  `NULL`, which runs the defaults of `trex_control()` with the solver `"TIKNET"`. A control that is
  passed is taken as it is and has to name the solver, `trex_control(solver = "TIKNET", ...)`. Up to
  2.0.1 the default `"TLARS"` of `trex_control()` was replaced by the default solver without a word,
  and every other solver gave a warning and was replaced. Both are errors now, so a call that passes
  `trex_control(K = 10)` needs the solver in it.
* `TRexTikhonovSelector` no longer accepts the coordinate-descent solver `"TCDTIKNET"`, on any of the
  three surfaces. It was not finally developed: once `lambda_2` times K is large it stops at its sweep
  budget before it has converged. A base control that names it is an error. With it goes
  `fold_dummy_coupling = FALSE` of `trex_tikhonov_control()`, the decoupled dummy block that only this
  solver had, which is an error as well. The class `TCDTIKNET_Solver` stays, deprecated, until 2.1.0.
* `TRexGVSSelector` and `trex_gvs_lambda2_power_rule()` take the base control as C++ and Python do.
  `control` defaults to `NULL`, which runs the defaults of `trex_control()` with the solver `"TENET"`. A
  control that is passed is taken as it is and has to name a solver of the track: `"TENET"` or the
  solver of `en_solver` for `gvs_type = "EN"`, and `"TIENET"` or `"TIENET_AUG"` for `gvs_type = "IEN"`.
  Up to 2.0.1 the default `"TLARS"` of `trex_control()` gave the solver of the track without a word, and
  every other solver gave a warning and was replaced. Both are errors now, so a call that passes
  `trex_control(K = 10)` needs the solver in it, and `gvs_type = "IEN"` needs a base control,
  `trex_control(solver = "TIENET", ...)`, where 2.0.1 ran `"TIENET"` on its own. The selections do not
  change.
* `TRexBiobankScreeningSelector` gives every phenotype a seed of its own. With a seed `s` the first
  phenotype runs with `s`, the second with `s + 1` and so on, for its screening and for its fallback
  T-Rex selector. Up to 2.0.1 all phenotypes of a seeded run competed against the same dummies. The
  results of the first phenotype and of a run with one phenotype do not change, those of the later
  phenotypes of a seeded run do.
* `estimated_FDR` of `TRexScreeningSelector` is 1 for an empty selection, as its estimator
  1 / max(1, R) says. Up to 2.0.1 it was 0. `TRexBiobankScreeningSelector` decides as before with its
  default acceptance window of 0.05 to 0.15, and only the two screening estimates that it reports for
  an empty result move from 0 to 1.
* A coordinate-descent solver that stops at its sweep budget `cd_max_sweeps` before it has converged
  ends with an error. Up to 2.0.1 it warned once, and the selection was built on the iterate it had.
  The message names the budget, the violation and the way out, a larger `cd_max_sweeps` or the homotopy
  solver of the same problem.
* A `select()` that ends with an error gives the design back at once. Up to 2.0.1 the design stayed
  standardized until the selector was removed.
* `tloop_max_stagnant_steps = 0` of `trex_control()` is refused, as in C++ and Python. A value of 0 has
  no meaning of its own, and up to 2.0.1 it acted as 1. Use 1 for the same run.
* The errors of the data normalizer count rows and columns from 1, as R does. Up to 2.0.1 a constant
  fifth column was reported as "column 4 (0-based)". The message now says "column 5", an entry that is
  not finite is named as `X[3, 7]`, and the scaling mode is spelled as the argument,
  `scaling_mode = "NONE"`. This holds for the seven selectors, the two power rules and
  `trex_normalize_design()`.
* The package compiles in less time. The Rcpp bindings compile as one unit, so the build has 37 objects
  where 2.0.1 had 48.

## Fixed

* A selector runs once. `select()` gives the design back when it ends, and up to 2.0.1 a second
  `select()` on the same object ran on the design at its original scale, without an error, and returned
  a wrong selection (all variables in a test with 10 true ones among 60). The second call is an error
  now, for `TRexSelector`, `TRexDASelector`, `TRexGVSSelector`, `TRexScreeningSelector` and
  `TRexTikhonovSelector`. Construct a new selector to run again. The fields keep the results of the run.
* A target FDR that is `NaN` is refused. Up to 2.0.1 it was accepted and nothing was selected.
* The AR1 window of `TRexDASelector` follows the magnitude of `cor_coef`. Up to 2.0.1 a supplied
  negative coefficient gave the window of all variables. `rho_thr_DA = 1` is refused for
  `da_method = "AR1"`, where it switched the correction off without a message. Runs with the estimated
  coefficient do not change.
* A supplied `cor_coef` outside [-1, 1] gives a warning and is replaced by the estimate. Up to 2.0.1
  only the value -2 requested the estimate, and a value such as -1.5 was taken as a coefficient.
* `TRexScreeningSelector` checks `R_boot` and `ci_grid_step` of `trex_screen_control()` at construction.
  `R_boot` is at least 2, and `ci_grid_step` lies in (0, 1]. Up to 2.0.1 a step of 0 never ended.
* `TRexTikhonovSelector` checks its control at construction. A penalty matrix that is not finite, not
  symmetric or not positive semi-definite, and a wrong number of folds of a cross-validation rule were
  reported in `select()`, under the name of a solver or a tuner. `lambda_2 = NaN` ended in an internal
  error, and `lambda_2 = Inf` was accepted and selected nothing. All of them are errors of the
  constructor now.
* Under `penalty_structure = "GROUP_CENTERING"` a supplied `tikhonov_K` is compared with the centering
  matrix of `prior_groups`, and another matrix is an error. Up to 2.0.1 it was taken as it was, and a
  cross-validation rule then tuned `lambda_2` on a penalty that the solver did not apply.
* `TRexTikhonovSelector` checks the penalty matrix once. Up to 2.0.1 every solver of a selection
  checked it again with a matrix factorization, at least 110 times in a default run. For a dense matrix
  at p = 2,000 these checks alone took about 73 seconds.
* The help of `trex_da_control()` no longer offers `hc_linkage = "Ward"`, which the selector rejects, and
  the error names the supported linkages. The help of the fields `FDP_hat_array_BT`, `Phi_array_BT` and
  `R_array_BT` of `TRexDASelector` states what the arrays hold. The vignette "T-Rex+DA" is titled
  "T-Rex+DA: dependent variables", because every dependency-aware method draws ordinary independent
  dummies.
* The strategy table of the README and of the vignette "The T-Rex selector" describes `"PERMUTATION"`
  as what it is, one base dummy matrix whose rows are permuted per experiment.
* Four vignettes print the difference between the design before and after a run. Their comments now say
  "restored up to rounding", because the design comes back with differences of the order of 1e-16, and
  the vignette "Working without data copies" says so in its text.
* The help of the fields `max_num_dummies` and `max_T_stop` says what they hold, the cap of the dummy
  multiplier and whether the bound on the stopping time is on. The help of `max_dummy_multiplier` and
  `use_max_T_stop` in `trex_control()` names the bound, `ceiling(n / 2)`.
* The help of `trex_da_control(da_method = )` and the vignette "T-Rex+DA" say which dependency model
  each method is made for.
* The field `da_method_used` of `TRexDASelector` returned `"UNKNOWN"` for a run with prior groups. It
  returns `"PRIOR_GROUPS"`.
* The help of `TRexDASelector` gains the section "The reference threshold". The methods `"BT"`, `"NN"`
  and the prior groups run their loops on one threshold of the grid and search all thresholds for the
  selection, so `fdp_hat_mat`, `phi_mat` and `phi_prime` belong to the reference threshold, while
  `r_mat`, `v_thresh` and the selection belong to `rho_thresh`. The vignette "T-Rex+DA" says the same.
* The help of the fields `rho_thresh`, `rho_grid`, `da_method_used` and `cor_coef` of `TRexDASelector`
  says what they hold, among it that `rho_thresh` is -2 for `"AR1"` and `"EQUI"`. The help of
  `trex_da_control()` says which methods use `hc_linkage` and `hc_grid_length`, how `cor_coef` is
  estimated, and gives the formula of the AR1 window, `ceiling(log(rho_thr_DA) / log(abs(cor_coef)))`
  columns to each side.
* The help of `TRexDASelector` gains the section "FDR limitation of BT, NN and prior groups". At a very
  high correlation within the groups and with no independent predictors the three methods can exceed
  the target FDR with the solver `"TLARS"`. The C++ documentation carried the paragraph before.
* The help of `TRexDASelector` says how the reference threshold is rounded. The package rounds a half
  up, while the 1.x versions rounded it to the even number, so they took one element lower for the grid
  lengths 6, 14, 22, 30 and so on. The default length 20 is not affected.
* `trex_gvs_control()` checks `groups` with the words of R: "groups must number the groups 1 to M
  without gaps". The errors of the core had asked for 0-based labels and had named a missing group
  by its 0-based number. A wrong length of `groups` is reported with the name of the argument.
* `trex_tikhonov_control()` checks `prior_groups` the same way: "prior_groups must number the groups 1
  to M without gaps". Up to 2.0.1 labels that started at 0 gave "prior_groups must be 0-based
  non-negative integers", and a missing group was named by its 0-based number. A wrong length is
  reported with the name of the argument, by the selector and by the power rule.
* The help of `trex_gvs_control()` and of `TRexGVSSelector` is corrected. `corr_max` bounds the
  correlation between clusters with `"Single"` linkage only. A supplied `lambda_2` refers to the scale
  of the standardized columns, not to LARS units, so `scaling_mode = "ZSCORE"` needs the value times
  `n - 1`. `tenet_aug_use_lars` also acts for `gvs_type = "IEN"` with the solver `"TIENET_AUG"`.
  `gvs_type` is the penalty of the grouped selection. The fields `lambda2_used`, `max_clusters`,
  `hc_method_used` and `groups` say what they hold, and the help names the L-loop strategies the
  selector takes.
* The help of `TRexScreeningSelector` and of `trex_screen_control()` is corrected. The fields
  `estimated_correlation`, `beta_mat`, `dummy_betas`, `confidence_level` and `used_bootstrap` say what
  they hold. The variants of `trex_method` are described as dependency-aware filters of the screening.
  A new section says which values the fields inherited from `TRexSelector` have after a screening run,
  among them `fdp_hat_mat`, which stays 0, because the screening estimates no FDP per voting level.
* The help of `TRexBiobankScreeningSelector` states the decision rule per phenotype, names the values
  of `method_used` and says that `use_bootstrap_CI` of the screening control has no effect there,
  because both variants are computed for every phenotype. Its example printed `NULL`, because
  `Gauss_data$y` is a one-column matrix and the selector then returns a list of records. It now passes
  a vector and prints the selection. The help also says what `estimated_FDR` of a result is, the
  estimate of the accepted screening variant or, for a fallback result, the target level of the T-Rex
  selector, and that `used_fallback_trex` tells the two apart.
* The help example of `TRexDASelector` runs on an AR(1) design. The example of 2.0.1 ran on independent
  columns and selected nothing.
* The vignette "T-Rex Tikhonov: a general penalty matrix" and the help of `trex_tikhonov_control()` say
  which penalty is which. The group-mean matrix reproduces the penalty of the informed elastic net, the
  centering matrix of `penalty_structure = "GROUP_CENTERING"` asks the members of a group to share a
  coefficient and needs `prior_groups`, the penalty carries the factor one half of the code, and
  `tikhonov_K` is optional under `"GROUP_CENTERING"`. The vignette no longer runs the deprecated solver
  `"TCDTIKNET"` with the decoupled dummy block.
* The help of `TRexTikhonovSelector`, of `trex_tikhonov_control()` and of
  `trex_tikhonov_lambda2_power_rule()` is rewritten after the C++ class. The class gains the sections on
  the penalty, the solver, the dummies, the L-loop strategies and the rules for `lambda_2`. Wrong
  statements are corrected. The class no longer "drives the Tikhonov-net solvers" with TCDTIKNET as an
  equal choice. `lambda_2` and `lambda2_used` were "on the solver scale" and refer to the scale of the
  standardized columns. `lambda2_used` named a supplied value and a cross-validation only, the default
  is the pick of the pilot rule. `prior_groups` was "ignored when `cluster_dummies = FALSE`", although
  the groups also define the penalty under `"GROUP_CENTERING"` and the count `"GROUP_MAJORITY"`.
  `corr_max` bounded the correlation between clusters, which holds for single linkage only. `"ward"`
  linkage is named as rejected. The record `lambda2_pilot` and the result of the power rule say what
  every field holds, among them `curve_soft`, `calibrated`, `group_majority`, `groups_qualifying` and
  `probe_seconds`. The vignette "T-Rex Tikhonov" gains the paragraph on the scale of `lambda_2` and of
  the grids.
* Three vignettes say why they copy the design with `X + 0`.
* The help of `tol` in `trex_control()` and in `tsolver_options()` says that the selector and the
  stand-alone solver have different defaults on purpose.
* The vignettes no longer show the deprecated coordinate-descent solver family. Its help pages keep the
  deprecation notice.
* The vignette "T-Rex GVS: grouped variable selection" describes the informed elastic net as its paper
  does. It keeps the grouping effect of the elastic net and is the elastic net when every variable is
  its own group.
* The help of `TRexSPCASelector` and of `trex_spca_control()` is corrected. `cumulative_ev` is a
  fraction of the total variance of the centered design, not a percentage, and `adjusted_ev` is a
  variance, given with its definition. In `"Thresholded"` mode the non-zero loadings can be other
  variables than the selected set `active_sets`, for which the FDR control holds. A component without a
  selected variable has a zero column in `V` and `Z`. A supplied `lambda_2` refers to the scale of the
  standardized columns, not to LARS units. The help of the control says that every other parameter of
  the inner T-Rex+GVS runs stays at its default. The short form of the method is T-Rex+SPCA. The
  vignette "T-Rex SPCA" gives `adjusted_ev` and `cumulative_ev` with their right units.
* The help of `TRexSelector` says what `T_stop` is, the stopping time at which the T-loop stopped, and
  that the selection is taken from an earlier stopping time. It states the rule of the selection: the
  largest number of selected variables among the stopping times before `T_stop` whose FDP estimate does
  not exceed the target. `r_mat` therefore has one row less than `fdp_hat_mat` and `phi_mat`. The help
  of `x_l2_norms` says that the field holds the scale divisors of the scaling mode: the L2 norms under
  `"L2"`, the sample standard deviations under `"ZSCORE"`, ones under `"NONE"`. The vignette "The T-Rex
  selector" explains `T_stop` in the same way.
* The help of `trex_control()` says what `opt_threshold` is (the reference voting level of the L-loop),
  what each L-loop strategy does, that `use_memory_mapping` concerns the dummy matrices and what
  `tloop_max_stagnant_steps` counts. Its note on seeds no longer says that a fixed seed raises the FDR
  of a Monte Carlo study: a seed of 0 or more makes a run reproducible, and a study gives every trial a
  seed of its own or uses -1.
* The help of `trex_dummy_distribution()` names the defaults, among them `s = 0.1` of
  `"ConstrainedSparseRademacher"`, and says that `a` is also the lower bound of `"Triangle"` and `b` its
  mode.
* The help of `TRexScreeningSelector` gains the section "A response without signal". On a response of
  pure noise the screening selected at least one variable in a quarter to a half of the runs in
  simulations, so a small selection is no evidence of a signal, and `estimated_FDR` rests on the
  expected number of false discoveries, about one, and is no bound on the FDP of a run. The help of
  `trex_screen_control()` says that `use_bootstrap_CI = TRUE` mostly selects nothing together with a
  dependency-aware variant. The vignette on the screening says the same and no longer claims that the
  L-loop strategy is forced to `"STANDARD"`.
* The vignette "The T-Rex selector" describes the stagnation stop as it works (the selection no longer
  grows) and says that `scaling_mode = "NONE"` rejects all-zero columns only.
* The references in the help of `TSTAGEWISE_Solver` and `TAFS_Solver` carry the numbers of the two
  articles in their volumes of the Journal of Machine Learning Research. The reference in the help of
  `TNCGMP_Solver` names the Proceedings of Machine Learning Research as its series and carries its pages.

## New

* `trex_screen_control()` takes `trex_method = "TREX_DA_NN"`, a nearest-neighbour variant of the
  screening, as C++ and Python do. A variable is compared with the neighbours inside the AR(1) window
  whose sample correlation reaches `rho_thr_DA`, and a variable without such a neighbour keeps its
  relative occurrence. In simulations (1,000 runs per setting) the variant selected as `"TREX_DA_AR1"`
  at the default threshold and gained power at larger thresholds, at the price of more false
  discoveries. With a threshold at or above the correlation of the data no neighbour is left, and the
  variant selects as `"TREX"`.
* `trex_screen_control()` gains `cor_coef`, `rho_thr_DA` and `n_blocks`, the parameters of the
  dependency-aware variants, as in C++ and Python. They are checked at construction: `rho_thr_DA` lies
  in [0, 1], below 1 for `"TREX_DA_AR1"`, and `n_blocks` between 1 and p for `"TREX_DA_BLOCK_EQUI"`.
* A memory-mapped design opened with `mem_matrix(mode = "readonly")` serves wherever nothing is written
  into it: every selector under `scaling_mode = "NONE"` and every T-solver with `normalize` and
  `intercept` off. Up to 2.0.1 such a design was refused everywhere. `TRexSPCASelector` centers the
  design in every run and refuses it with a message of its own.
* The dummy matrix `D` of a T-solver and the response matrix `Y` of `TRexBiobankScreeningSelector` can
  be memory-mapped files, as the design `X` could.
* `trex_dummy_distribution()` gains `p1` and `p2`, the two probabilities of `"Mammen"`, as in C++ and
  Python. Without them the golden-ratio probabilities apply, as before.
* `trex_da_control()` gains `bt_selection_mode` and `trex_gvs_control()` gains `group_labels`. Both
  parameters existed in C++ and Python.
* `tsolver_options()` gains `tikhonov_validated`. With `TRUE` the solvers `TIKNET_Solver` and
  `TCDTIKNET_Solver` take their penalty matrix as checked by the caller and skip their own check.
* `TRexTikhonovSelector` gains what the C++ class has. The method `run_pilot_only()` runs the `lambda_2`
  pilot without the selection and returns its record. The field `dummy_clusters` reports the clusters
  the dummies were drawn for, with the names `groups`, `max_clusters` and `hc_method_used` of
  `TRexGVSSelector`. The pilot record `lambda2_pilot` gains `dummy_tag`.
* `trex_gvs_lambda2_power_rule()` is the power rule on `TRexGVSSelector`: one selection per value of a
  `lambda_2` grid with common dummies, and the knee of that profile.
* `trex_tikhonov_lambda2_power_rule()` takes a memory-mapped design, as the selectors do. Up to 2.0.1 it
  refused one.
* `trex_default_lambda2_grid()` returns the default `lambda_2` grid of the C++ core. It is the default
  of `pilot_grid` in `trex_tikhonov_control()` and of `grid` in the two power rules, which held the
  numbers themselves up to 2.0.1.
* `trex_build_group_centering_k()` builds the centering matrix of a group assignment, the penalty of
  `penalty_structure = "GROUP_CENTERING"`.

## Deprecated

* The coordinate-descent solver family is deprecated and will be removed in TRexSelector 2.1.0. This
  covers the classes `TCDLASSO_Solver`, `TCDENET_Solver`, `TCDIENET_Solver` and `TCDTIKNET_Solver` with
  their base `TCDSolver_Base`, the solver names `"TCDLASSO"`, `"TCDENET"`, `"TCDIENET"` and
  `"TCDTIKNET"` of `trex_control(solver = )`, and `trex_gvs_control(en_solver = "TCDENET")`. The
  homotopy solvers of the same problems replace them, `TLASSO_Solver`, `TENET_Solver`, `TIENET_Solver`
  and `TIKNET_Solver` with the solver names `"TLASSO"`, `"TENET"`, `"TIENET"` and `"TIKNET"`. The
  family brought no gain over them in speed or in the selections, and its two structured members do
  not converge within a practical sweep budget on every design.
* Constructing one of the four classes raises a deprecation warning, and so does a selector that
  receives one of the solver names. The warning comes once per call and names the replacement. The name
  `"TCDTIKNET"` is the exception, because `TRexTikhonovSelector` refuses it (see "Changed").
* The options that only the family reads go with it. These are `cd_lambda_rel_tol`, `cd_tol_certify`,
  `cd_tol_probe`, `cd_gram_cap`, `cd_max_sweeps` and `cd_certified_localization` of `trex_control()`
  and `tsolver_options()`, `kappa_dummy`, `fold_dummies` and `group_penalty` of `tsolver_options()`,
  and `fold_dummy_coupling` of `trex_tikhonov_control()`. Their help says so, and they raise no warning.

# TRexSelector 2.0.1

A patch release. CRAN's daily checks of 2.0.0 reported "Installation failed" on the macOS builders for
R-release (x86_64) and R-oldrel (arm64 and x86_64), which compile with Apple clang 14.0.3. That compiler
accepts C++20 but its standard library has no ranges algorithms, and the backend used `std::ranges::find`
and `std::ranges::sort` at three places. The three calls are `std::find` and `std::sort` now, with identical
results.

On Linux with R 4.6 or R-devel the package compiled without OpenMP, because `R CMD config` no longer serves
`SHLIB_OPENMP_CXXFLAGS` there. The configure script reads the flags from R's Makeconf instead, so those builds
run their parallel regions again. The README is reorganised. It opens with a description of the method, gives
an overview of the selectors, T-solvers, ML methods and utilities, and installs from CRAN first, as the
getting-started vignette does. A new vignette, "Data dimensionality and FDR control", follows the getting-started
vignette with the three regimes of the number of variables against the number of observations in one map,
and an overview vignette, `vignette("TRexSelector")`, introduces the package and lists the pages. The
overview and the thirteen pages share a stylesheet and a navigation header, with a table of contents on
the left that follows the scroll, the list of pages under it, and previous/next links with the copyright
line at the end of every page, a search box over the titles and headings of the pages in the top bar,
and they follow a dark system appearance. Four pages carry figures (the T-Rex framework and a design with
dummies, the regime map, the memory model), five draw their results with ggplot2, and the method pages link
the demos of the Examples repository. The package title reads "T-Rex Selector: High-Dimensional Variable
Selection and FDR Control", and the package entry of `citation("TRexSelector")` names Team T-Rex as its
author. Nothing else changes.

# TRexSelector 2.0.0

The package is rewritten as R bindings to the TRexSelector C++ library. The pure-R implementation of
1.0.0 and its dependencies (tlars, MASS, glmnet, boot, parallel, doParallel, foreach, doRNG) are gone.

## Breaking changes

* The functional interface of 1.0.0 (`trex()`, `FDP()`, `TPP()`, `add_dummies_GVS()` and the other
  helpers) is replaced by R6 classes and control lists:
  `TRexSelector$new(X, y, tFDR, control = trex_control(...))$select()`, with `trex_fdp()` and
  `trex_tpp()` as the metrics.
* R 4.3 or newer and a C++20 compiler are required. OpenMP is optional.

## New

* Selector variants as R6 classes: `TRexDASelector` (dependency-aware), `TRexGVSSelector` (grouped
  variable selection with the elastic net and the informed elastic net), `TRexScreeningSelector` and
  `TRexBiobankScreeningSelector` (screening), `TRexSPCASelector` (sparse PCA) and
  `TRexTikhonovSelector` (a general Tikhonov penalty).
* The twenty terminating solvers as classes of their own (`TLARS_Solver`, `TLASSO_Solver`, ...) with
  `tsolver_options()`, working on the caller's matrices without copying.
* Machine learning utilities: scalers, ridge and elastic-net regression with cross-validation, SVD,
  PCA and hierarchical clustering (the `ML*` classes and `ml_*` functions).
* Memory-mapped matrices (`mem_matrix()`, `mem_matrix_from()`), accepted everywhere a matrix is.
* Twelve vignettes, and `citation("TRexSelector")` lists the package entry with the method papers.
