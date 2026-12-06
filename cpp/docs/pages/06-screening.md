# T-Rex+Screening and the biobank screening {#screening}

[TOC]

## Screening before selecting

A genomics biobank holds hundreds of thousands of variables and several hundred phenotypes. Running the
full T-Rex calibration on every phenotype is costly, and for most phenotypes the answer is that nothing
is selected. T-Rex+Screening \cite machkour2023screen is a single-pass version of the random experiments
without the L-loop and the T-loop: \f$K\f$ experiments with \f$p\f$ dummies each, stopped at the first
dummy, and a false discovery rate (FDR) estimate read off the vote. The estimate is one over the number
of selected variables, and it is 1 when nothing is selected. The screening reports this estimated FDR
instead of controlling a target, so it is a fast first pass. The biobank screening wraps it in a
decision rule per phenotype. When its estimated FDR falls into an acceptance window, the screening
result is kept, and otherwise the full T-Rex selector runs as a fallback.

## T-Rex+Screening

The screening selector takes no target FDR. The headers and names of this page:

\snippet{trimleft} screening.cpp includes

A small helper prints index vectors:

\snippet{trimleft} screening.cpp helpers

The data are generated with a fixed seed, five active variables of coefficient 2 among 300, and the
indices are 0-based.

\snippet{trimleft} screening.cpp data

The variables are independent, as on \ref trex_selector "page 3", so their correlations look like Figure 3 there.

The control of TRexScreeningSelector is TRexScreeningControl, which also holds the settings of
TRexControl, such as `K`. `select()` returns the base result, and `get_result()` the screening result
with the estimated FDR. Each screening field of that result is a getter of the selector as well, such as
`get_estimated_FDR()`.

Two base settings follow a rule of this selector.

| Field                  | Rule under T-Rex+Screening                                            |
| ---------------------- | --------------------------------------------------------------------- |
| `max_dummy_multiplier` | Pinned to 1, because screening runs with exactly \f$L = p\f$ dummies. |
| `lloop_strategy`       | `HCONCAT` and `SKIPL` are refused.                                    |

\snippet{trimleft} screening.cpp screen
\output{screening.screen.txt}

The estimate is no bound on the false discovery proportion (FDP) of one run, as the section on a
response without signal shows.

`avg_beta` holds the coefficients of the original variables at the stop, averaged over the experiments,
and `dummy_betas` the non-zero coefficients of the dummies collected during the screening, the sample of
the bootstrap of the next section. The dummies are fresh per experiment under the default L-loop
strategy `STANDARD`.

\snippet{trimleft} screening.cpp mats
\output{screening.mats.txt}

### A bootstrap confidence interval

`use_bootstrap_ci = true` in the TRexScreeningControl selects by the coefficients instead of the vote.
The non-zero dummy coefficients of the experiments are resampled `R_boot` times, at least twice, for a
confidence interval of their mean, and a variable is selected when its averaged coefficient lies outside
that interval. `confidence_level` is the smallest level at which the selection is no larger than the
ordinary one, searched on a grid from 0 with the step `ci_grid_step`, a value in \f$(0, 1]\f$. The
estimated FDR is again one over the number of selected variables. The confidence-based variant is meant
for the plain screening. With a dependency-aware variant it mostly selects nothing, because the filter
lowers the ordinary count that the confidence level has to reach.

\snippet{trimleft} screening.cpp boot
\output{screening.boot.txt}

### Dependent variables

`screening_method` makes the screening dependency-aware, with the ScreeningMethod enum. The dummies stay
independent, and the variants lower the relative occurrence of a variable that resembles its correlated
neighbors. `TREX_DA_AR1` compares a variable with the neighbors inside a window, which holds the lags
whose correlation `|corr_coef|^lag` reaches `rho_thresh_da`. `TREX_DA_NN` keeps the neighbors of that
window whose sample correlation reaches `rho_thresh_da`, and a variable without such a neighbor keeps
its relative occurrence. With a threshold at or above the correlation of the data no neighbor is left,
and `TREX_DA_NN` selects as `TREX`, so the threshold stays below the correlation that the filter is
meant to guard against. At the default the variant selected as `TREX_DA_AR1` in simulations.
`TREX_DA_EQUI` compares a variable with all others and `TREX_DA_BLOCK_EQUI` with those of its block out
of `n_blocks`, and both are skipped when `|corr_coef|` does not exceed `rho_thresh_da`. Setting
`corr_coef` to `-2`, the default, estimates it from the data, and `corr_coef_used` reports the value
that was used. The design of this page has independent columns, so the estimate is close to zero.

\snippet{trimleft} screening.cpp da
\output{screening.da.txt}

### A response without signal

The screening stops at the first dummy, so about one null variable is expected to enter before it.
On a response of pure noise it selected at least one variable in a quarter to a half of the runs in
simulations, with fewer than one selected variable on average. A small selection is therefore no
evidence of a signal. The estimated FDR rests on that expected number of false discoveries and is no
bound on the FDP of a run. With two or more variables selected on noise
it is 0.5 or less, while every one of them is false. The biobank screening below accepts a screening
result only when the estimate lies in its window and runs the T-Rex selector otherwise, which
selected nothing on noise in about 99 % of the runs.

## The biobank screening

TRexBiobankScreeningSelector screens one or many phenotypes against one genotype matrix. The constructor
takes `Y` as a vector map for one phenotype or as a matrix map with one column for each. The
control is a TRexBiobankScreeningControl, whose `lower_bound_FDR` and `upper_bound_FDR` are the
acceptance window of the estimated FDR. The argument `tFDR` of the constructor is the target of the
fallback selector. The control holds the settings of the screening runs and the base settings on one
level, and the latter serve both the screening runs and the fallback selector. Its `use_bootstrap_ci`
has no effect, because both variants are computed for every phenotype, and `HCONCAT` and `SKIPL` are
refused as under T-Rex+Screening. The phenotypes draw independent dummies, because phenotype `i`
(0-based) runs with `seed + i`, and a single-phenotype run with that seed reproduces it. `select()`
returns one record per phenotype.

\snippet{trimleft} screening.cpp biobank
\output{screening.biobank.txt}

Each record names the phenotype, the method that produced the result and whether the fallback ran. For a
screening result `estimated_FDR` is the estimate of the accepted variant. For a fallback result it is
the target level `tFDR` of the T-Rex selector that ran instead. An estimate can equal the target, so
`fallback_used` tells the two cases apart.

\snippet{trimleft} screening.cpp records
\output{screening.records.txt}

The record also keeps the ordinary and the bootstrap screening results
(`selected_indices_ordinary`, `estimated_FDR_bootstrap`, ...), so the decision can be
audited. For a single phenotype `screen_phenotype()` returns one record instead of a vector.
The statistics of the records, the number of phenotypes, how many results came from each screening
variant and from the fallback selector, and the averages of `estimated_FDR` and of the number of
selected variables, come from `get_statistics(results)`, a method of the selector.

## Large designs

Both screening selectors accept a memory-mapped design (the `get_map()` view of a
MemoryMappedMatrix), which \ref memory_mapping "the memory-mapping page" describes, and the biobank
screening a memory-mapped response matrix `Y`, which it only reads. The combination of the screening
and a memory-mapped design is what solved sparse regression problems with five million variables on
a laptop \cite scheidt2023bigtrex.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+Screening and the biobank screening,
in memory and memory-mapped, with their results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_screening),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_screening)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_screening).