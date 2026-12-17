---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# T-Rex+Screening and the biobank screening

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## Screening before selecting

A genomics biobank holds hundreds of thousands of variables and hundreds of phenotypes. Running the full
T-Rex calibration on every phenotype is expensive, and most phenotypes yield no selection anyway.

T-Rex+Screening {cite}`machkour2023screen` offers a fast first pass. It runs the random experiments
once, without the L-loop and the T-loop, with $K$ experiments of $p$ dummies each, stopped at the first
dummy. Instead of aiming to control the FDR at a target level, it estimates the FDR from the selection,
as one over the number of selected variables, or 0 when there is none, because an empty selection makes
no false discovery.

Biobank screening wraps this fast pass in a decision rule per phenotype. If the estimated FDR falls
inside an acceptance window and the selection is not empty, the screening result is kept. Otherwise,
the full T-Rex selector runs as a fallback.

## T-Rex+Screening

The screening selector takes no target FDR. The data are synthetic and drawn with a fixed seed, with
five active variables of coefficient 2 among 300, and the indices are 0-based.

```{code-cell} python
import numpy as np
import trexselector as tsn
from trexselector import metrics

rng = np.random.default_rng(2024)
n, p = 100, 300
true_support = [2, 49, 119, 199, 279]
beta = np.zeros(p)
beta[true_support] = 2.0
X = np.asfortranarray(rng.standard_normal((n, p)))
y = X @ beta + rng.standard_normal(n)
```

As on [page 3](03-trex-selector.md), the variables are independent, so their correlations resemble
Figure 3 there.

The control of `TRexScreeningSelector` is `TRexScreeningControl`, which sets the options of
T-Rex+Screening and also holds the settings of `TRexControl`, such as `K`. `select()` returns a
`TRexScreeningResult` with the estimated FDR, as `get_result()` does after the run. Every screening
field of that result is an attribute of the selector as well, such as `estimated_FDR`.

Three base settings follow special rules under T-Rex+Screening.

| Field                  | Rule under T-Rex+Screening                                                    |
| ---------------------- | ----------------------------------------------------------------------------- |
| `max_dummy_multiplier` | Pinned to 1, because screening always uses exactly $L = p$ dummies.           |
| `lloop_strategy`       | `HCONCAT` and `SKIPL` are not allowed.                                        |
| `tFDR`                 | Has no effect, because the screening estimates the FDR and aims at no target. |

```{code-cell} python
control = tsn.TRexScreeningControl()
control.K = 20

control.seed = 3
control.verbose = False
scr = tsn.TRexScreeningSelector(X, y, control)
res = scr.select()
print("selected:     ", scr.selected_indices)
print("estimated FDR:", round(res.estimated_FDR, 3))
print("FDP:", round(metrics.fdp(scr.selected_indices, true_support), 3))
print("TPP:", round(metrics.tpp(scr.selected_indices, true_support), 3))
```

The estimated FDR does not bound the FDP of a single run, as the section "A response without signal"
shows.

Two fields keep the coefficients of the run. `avg_beta` holds the coefficient of each original variable
at the stop, averaged over the experiments, and `dummy_betas` collects the non-zero dummy coefficients,
the sample of the bootstrap in the next section. Under the default L-loop strategy `STANDARD`, fresh
dummies are drawn for every experiment.

```{code-cell} python
print("avg_beta:   ", res.avg_beta.shape)
print("dummy_betas:", res.dummy_betas.shape)
```

### A bootstrap confidence interval

Setting `use_bootstrap_ci = True` in the `TRexScreeningControl` selects the variables by their averaged
coefficients instead of their votes. It resamples the non-zero dummy coefficients `R_boot` times, at
least twice, to build a confidence interval for their mean, and selects every variable whose averaged
coefficient lies outside that interval. The estimated FDR stays one over the number of selected
variables.

The selector searches `confidence_level` on a grid that starts at 0 with the step `ci_grid_step`, a
value in $(0, 1]$, and picks the smallest level whose selection is no larger than the ordinary one. Use
this variant only with the plain screening. With a dependency-aware variant it mostly selects nothing,
because the dependency filter already lowers the ordinary count that the confidence level has to match.

```{code-cell} python
boot_control = tsn.TRexScreeningControl()
boot_control.K = 20
boot_control.use_bootstrap_ci = True
boot_control.R_boot = 200

boot_control.seed = 3
boot_control.verbose = False
boot = tsn.TRexScreeningSelector(X, y, boot_control)
boot_res = boot.select()
print("bootstrap_used:  ", boot_res.bootstrap_used)
print(f"confidence_level: {boot_res.confidence_level:g}")
print("estimated FDR:   ", round(boot_res.estimated_FDR, 3))
print("selected:        ", boot.selected_indices)
```

### Dependent variables

`screening_method` makes the screening dependency-aware, with the `ScreeningMethod` enum. The dummies
stay independent, and each variant penalizes a variable that closely resembles its correlated neighbors,
through a comparison within a group of variables. The variants differ in how that group arises. All of
them read the correlation coefficient `corr_coef` and the threshold `rho_thresh_da` (0.02 by default).

`TREX_DA_AR1` is made for variables whose correlation decays with their distance in the column order, as
in a first-order autoregressive process. It compares a variable with those inside a window that reaches
`ceil(log(rho_thresh_da) / log(abs(corr_coef)))` columns to each side, up to the first lag whose
correlation `abs(corr_coef)**lag` has fallen to `rho_thresh_da`, a threshold in $[0, 1)$.

`TREX_DA_NN` keeps only those neighbors in that window whose sample correlation with the variable
reaches `rho_thresh_da`. A variable without such a neighbor is not penalized. This variant is a filter of
its own and not the nearest-neighbor method of [page 4](04-trex-da.md). With a threshold at or above the
correlation of the data, no neighbor is left and the variant selects as `TREX`. The threshold therefore
stays below the correlation that the filter is meant to guard against. At the default, the variant
selected as `TREX_DA_AR1` in simulations.

`TREX_DA_EQUI` is made for variables that all share one correlation and compares a variable with all
others. It is skipped when `abs(corr_coef)` does not exceed `rho_thresh_da`.

`TREX_DA_BLOCK_EQUI` makes the same comparison inside contiguous blocks of columns, `n_blocks` of them
(5 by default), and is skipped under the same condition.

All four variants use the magnitude of `corr_coef`. Setting it to `-2`, the default, estimates it from
the data, and `corr_coef_used` reports the value that was used. Any other value outside $[-1, 1]$ gives a
warning and is replaced by the estimate. The design of this page has independent columns, so the
estimate is close to zero.

```{code-cell} python
ar_control = tsn.TRexScreeningControl()
ar_control.K = 20
ar_control.screening_method = tsn.ScreeningMethod.TREX_DA_AR1

ar_control.seed = 3
ar_control.verbose = False
ar = tsn.TRexScreeningSelector(X, y, ar_control)
ar_res = ar.select()
print("estimated correlation:", round(ar_res.corr_coef_used, 3))
```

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

`TRexBiobankScreeningSelector` screens one or more phenotypes against a single genotype matrix. Pass `Y`
as a vector for one phenotype or as a matrix with one column per phenotype.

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
phenotype, or a single record instead of a list when `Y` is a vector.

```{code-cell} python
Y = np.asfortranarray(np.column_stack([y, X @ (0.5 * beta) + rng.standard_normal(n),
                                       rng.standard_normal(n)]))
phenotypes = ["strong", "weak", "null"]

biobank_screening_control = tsn.TRexBiobankScreeningControl()
biobank_screening_control.K = 20
biobank_screening_control.lower_bound_FDR = 0.05
biobank_screening_control.upper_bound_FDR = 0.15
biobank_screening_control.tFDR = 0.1

biobank_screening_control.seed = 3
bio = tsn.TRexBiobankScreeningSelector(X, Y, biobank_screening_control)
records = bio.select()
len(records)
```

Each record reports the phenotype, the method used and whether the fallback ran. For an accepted
screening result, `estimated_FDR` is the estimate of that variant. For a fallback result, it is the
target `tFDR` of the fallback. An estimate can equal the target, so `fallback_used` tells the two apart.

```{code-cell} python
print(f"{'phenotype':<10}{'selected':>9}{'estimated_FDR':>15}  {'method':<24}{'fallback':>9}")
for r in records:
    print(f"{phenotypes[r.phenotype_index]:<10}{len(r.selected_indices):>9}"
          f"{round(r.estimated_FDR, 3):>15}  {r.method_used:<24}{str(r.fallback_used):>9}")
print("selected for 'strong':", records[0].selected_indices)
```

On these data the screening of every phenotype falls outside the window, so the fallback gives all three
selections.

Each record also keeps the ordinary and the bootstrap screening results (`selected_indices_ordinary`,
`estimated_FDR_bootstrap`, ...), so you can audit the decision. `get_statistics(results)`, a method of
the selector, summarizes a run with the number of phenotypes, the results per screening variant and from
the fallback, and the averages of `estimated_FDR` and of the number of selected variables.

## Large designs

Both screening selectors accept a memory-mapped design matrix (the `to_numpy()` view of a
`MemoryMappedMatrix`, see [the memory-mapping page](11-memory-mapping.md)). Biobank screening also
accepts a memory-mapped response matrix `Y`, which it only reads. Pairing the screening with
memory-mapped designs is what made it possible to solve sparse regression problems with five million
variables on a laptop {cite}`scheidt2023bigtrex`.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+Screening and the biobank screening,
in memory and memory-mapped, with their results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_screening),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_screening)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_screening).