# T-Rex+Screening and the biobank screening {#screening}

[TOC]

## Screening before selecting

A genomics biobank holds hundreds of thousands of variables and hundreds of phenotypes. Running the full
T-Rex calibration on every phenotype is expensive, and most phenotypes yield no selection anyway.

T-Rex+Screening \cite machkour2023screen offers a fast first pass. It runs the random experiments once,
without the L-loop and the T-loop, with \f$K\f$ experiments of \f$p\f$ dummies each, stopped at the
first dummy. Instead of aiming to control the FDR at a target level, it estimates the FDR from the
selection, as one over the number of selected variables, or 0 when there is none, because an empty
selection makes no false discovery.

Biobank screening wraps this fast pass in a decision rule per phenotype. If the estimated FDR falls
inside an acceptance window and the selection is not empty, the screening result is kept. Otherwise,
the full T-Rex selector runs as a fallback.

## T-Rex+Screening

The screening selector takes no target FDR. The headers and names of this page:

\snippet{trimleft} screening.cpp includes

A small helper prints index vectors:

\snippet{trimleft} screening.cpp helpers

The data are synthetic and drawn with a fixed seed, with five active variables of coefficient 2 among
300, and the indices are 0-based.

\snippet{trimleft} screening.cpp data

As on \ref trex_selector "page 3", the variables are independent, so their correlations resemble
Figure 3 there.

The control of `TRexScreeningSelector` is `TRexScreeningControl`, which sets the options of T-Rex+Screening
and also holds the settings of `TRexControl`, such as `K`. `select()` returns the base result, and
`get_result()` the screening result with the estimated FDR. Every screening field of that result is a
getter of the selector as well, such as `get_estimated_FDR()`.

Three base settings follow special rules under T-Rex+Screening.

| Field                  | Rule under T-Rex+Screening                                                    |
| ---------------------- | ----------------------------------------------------------------------------- |
| `max_dummy_multiplier` | Pinned to 1, because screening always uses exactly \f$L = p\f$ dummies.       |
| `lloop_strategy`       | `HCONCAT` and `SKIPL` are not allowed.                                        |
| `tFDR`                 | Has no effect, because the screening estimates the FDR and aims at no target. |

\snippet{trimleft} screening.cpp screen
\output{screening.screen.txt}

The estimated FDR does not bound the FDP of a single run, as the section "A response without signal"
shows.

Two fields keep the coefficients of the run. `avg_beta` holds the coefficient of each original variable
at the stop, averaged over the experiments, and `dummy_betas` collects the non-zero dummy coefficients,
the sample of the bootstrap in the next section. Under the default L-loop strategy `STANDARD`, fresh
dummies are drawn for every experiment.

\snippet{trimleft} screening.cpp mats
\output{screening.mats.txt}

### A bootstrap confidence interval

Setting `use_bootstrap_ci = true` in the `TRexScreeningControl` selects the variables by their averaged
coefficients instead of their votes. It resamples the non-zero dummy coefficients `R_boot` times, at
least twice, to build a confidence interval for their mean, and selects every variable whose averaged
coefficient lies outside that interval. The estimated FDR stays one over the number of selected
variables.

The selector searches `confidence_level` on a grid that starts at 0 with the step `ci_grid_step`, a
value in \f$(0, 1]\f$, and picks the smallest level whose selection is no larger than the ordinary one.
Use this variant only with the plain screening. With a dependency-aware variant it mostly selects
nothing, because the dependency filter already lowers the ordinary count that the confidence level has
to match.

\snippet{trimleft} screening.cpp boot
\output{screening.boot.txt}

### Dependent variables

`screening_method` makes the screening dependency-aware, with the `ScreeningMethod` enum. The dummies stay
independent, and each variant penalizes a variable that closely resembles its correlated neighbors,
through a comparison within a group of variables. The variants differ in how that group arises. All of
them read the correlation coefficient `corr_coef` and the threshold `rho_thresh_da` (0.02 by default).

`TREX_DA_AR1` is made for variables whose correlation decays with their distance in the column order, as
in a first-order autoregressive process. It compares a variable with those inside a window that reaches
`ceil(log(rho_thresh_da) / log(|corr_coef|))` columns to each side, up to the first lag whose
correlation `|corr_coef|^lag` has fallen to `rho_thresh_da`, a threshold in \f$[0, 1)\f$.

`TREX_DA_NN` keeps only those neighbors in that window whose sample correlation with the variable
reaches `rho_thresh_da`. A variable without such a neighbor is not penalized. This variant is a filter of
its own and not the nearest-neighbor method of \ref trex_da "page 4". With a threshold at or above the
correlation of the data, no neighbor is left and the variant selects as `TREX`. The threshold therefore
stays below the correlation that the filter is meant to guard against. At the default, the variant
selected as `TREX_DA_AR1` in simulations.

`TREX_DA_EQUI` is made for variables that all share one correlation and compares a variable with all
others. It is skipped when `|corr_coef|` does not exceed `rho_thresh_da`.

`TREX_DA_BLOCK_EQUI` makes the same comparison inside contiguous blocks of columns, `n_blocks` of them
(5 by default), and is skipped under the same condition.

All four variants use the magnitude of `corr_coef`. Setting it to `-2` (the constant
`AUTO_ESTIMATE_CORRELATION`), the default, estimates it from the data, and `corr_coef_used` reports the
value that was used. Any other value outside \f$[-1, 1]\f$ gives a warning and is replaced by the
estimate. The design of this page has independent columns, so the estimate is close to zero.

\snippet{trimleft} screening.cpp da
\output{screening.da.txt}

### A response without signal

Because the screening stops at the first dummy, about one null variable is expected to enter before it.
On pure noise the screening selected at least one variable in a quarter to a half of the simulated runs,
though fewer than one variable on average. A small selection is therefore no evidence of a real signal.

The estimated FDR rests on that expected number of false discoveries and does not bound the FDP of a
single run. When two or more variables are selected on pure noise, the estimate drops to 0.5 or below,
although every selected variable is false. Biobank screening guards against this, because it accepts
only a non-empty screening result inside its FDR window and falls back to the full T-Rex selector
otherwise. On pure noise, the fallback returned no variable in about 99 % of the runs.

## Biobank screening

`TRexBiobankScreeningSelector` screens one or more phenotypes against a single genotype matrix. The
constructor takes `Y` as an `Eigen::Map` of a vector for one phenotype or of a matrix with one column
per phenotype.

Its control, `TRexBiobankScreeningControl`, sets the acceptance window through `lower_bound_FDR` and
`upper_bound_FDR`. It takes the screening and the base settings on one level, and the base settings
serve both the screening runs and the fallback selector. The target level of the fallback is the
field `tFDR` of the control. `use_bootstrap_ci` has no effect here, because both the ordinary and
the bootstrap variant are always computed, and `HCONCAT` and `SKIPL` stay not allowed. Each variant
whose estimate lies in the window is accepted. Of two accepted variants the one with the larger
estimate is kept, and the bootstrap variant on a tie. When the kept variant selected nothing, the
fallback runs as well.

The phenotypes draw independent dummies, because phenotype `i` (0-based) runs with `seed + i`. A
single-phenotype run with that seed reproduces it exactly. `select()` returns one record per
phenotype, and `screen_phenotype()` returns a single record instead of a vector.

\snippet{trimleft} screening.cpp biobank
\output{screening.biobank.txt}

Each record reports the phenotype, the method used and whether the fallback ran. For an accepted
screening result, `estimated_FDR` is the estimate of that variant. For a fallback result, it is the
target `tFDR` of the fallback. An estimate can equal the target, so `fallback_used` tells the two apart.

\snippet{trimleft} screening.cpp records
\output{screening.records.txt}

Each record also keeps the ordinary and the bootstrap screening results (`selected_indices_ordinary`,
`estimated_FDR_bootstrap`, ...), so you can audit the decision. `get_statistics(results)`, a method of
the selector, summarizes a run with the number of phenotypes, the results per screening variant and from
the fallback, and the averages of `estimated_FDR` and of the number of selected variables.

## Large designs

Both screening selectors accept a memory-mapped design matrix (the `get_map()` view of a
`MemoryMappedMatrix`, see \ref memory_mapping "the memory-mapping page"). Biobank screening also accepts a
memory-mapped response matrix `Y`, which it only reads. Pairing the screening with memory-mapped designs
is what made it possible to solve sparse regression problems with five million variables on a laptop
\cite scheidt2023bigtrex.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+Screening and the biobank screening,
in memory and memory-mapped, with their results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_screening),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_screening)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_screening).