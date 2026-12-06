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

A genomics biobank holds hundreds of thousands of variables and several hundred phenotypes. Running the
full T-Rex calibration on every phenotype is costly, and for most phenotypes the answer is that nothing
is selected. T-Rex+Screening {cite}`machkour2023screen` is a single-pass version of the random
experiments without the L-loop and the T-loop: $K$ experiments with $p$ dummies each, stopped at the
first dummy, and a false discovery rate (FDR) estimate read off the vote. The estimate is one over the
number of selected variables, and it is 1 when nothing is selected. The screening reports this estimated
FDR instead of controlling a target, so it is a fast first pass. The biobank screening wraps it in a
decision rule per phenotype. When its estimated FDR falls into an acceptance window, the screening
result is kept, and otherwise the full T-Rex selector runs as a fallback.

## T-Rex+Screening

The screening selector takes no target FDR. The data are generated with a fixed seed, five active
variables of coefficient 2 among 300, and the indices are 0-based.

```{code-cell} python
import numpy as np
import trexselector as tsn
from trexselector import metrics

rng = np.random.default_rng(2024)
n, p = 100, 300
true_support = [2, 49, 119, 199, 279]
beta = np.zeros(p)
beta[true_support] = 2.0
X = rng.standard_normal((n, p))
y = X @ beta + rng.standard_normal(n)
```

The variables are independent, as on [page 3](03-trex-selector.md), so their correlations look like Figure 3 there.

The control of `TRexScreeningSelector` is `TRexScreeningControl`, which also holds the settings of
`TRexControl`, such as `K`. `select()` returns a `TRexScreeningResult` with the estimated FDR, as
`get_result()` does after the run. Each screening field of that result is an attribute of the selector
as well, such as `estimated_FDR`.

Two base settings follow a rule of this selector.

| Field                  | Rule under T-Rex+Screening                                        |
| ---------------------- | ----------------------------------------------------------------- |
| `max_dummy_multiplier` | Pinned to 1, because screening runs with exactly $L = p$ dummies. |
| `lloop_strategy`       | `HCONCAT` and `SKIPL` are refused.                                |

```{code-cell} python
control = tsn.TRexScreeningControl()
control.K = 20

scr = tsn.TRexScreeningSelector(X, y, screening_control=control, seed=3, verbose=False)
res = scr.select()
print("selected:     ", scr.selected_indices)
print("estimated FDR:", res.estimated_FDR)
print("FDP:", metrics.fdp(scr.selected_indices, true_support))
print("TPP:", metrics.tpp(scr.selected_indices, true_support))
```

The estimate is no bound on the false discovery proportion (FDP) of one run, as the section on a
response without signal shows.

`avg_beta` holds the coefficients of the original variables at the stop, averaged over the experiments,
and `dummy_betas` the non-zero coefficients of the dummies collected during the screening, the sample of
the bootstrap of the next section. The dummies are fresh per experiment under the default L-loop
strategy `STANDARD`.

```{code-cell} python
print("avg_beta:   ", res.avg_beta.shape)
print("dummy_betas:", res.dummy_betas.shape)
```

### A bootstrap confidence interval

`use_bootstrap_ci = True` in the `TRexScreeningControl` selects by the coefficients instead of the vote.
The non-zero dummy coefficients of the experiments are resampled `R_boot` times, at least twice, for a
confidence interval of their mean, and a variable is selected when its averaged coefficient lies outside
that interval. `confidence_level` is the smallest level at which the selection is no larger than the
ordinary one, searched on a grid from 0 with the step `ci_grid_step`, a value in $(0, 1]$. The estimated
FDR is again one over the number of selected variables. The confidence-based variant is meant for the
plain screening. With a dependency-aware variant it mostly selects nothing, because the filter lowers
the ordinary count that the confidence level has to reach.

```{code-cell} python
boot_control = tsn.TRexScreeningControl()
boot_control.K = 20
boot_control.use_bootstrap_ci = True
boot_control.R_boot = 200

boot = tsn.TRexScreeningSelector(X, y, screening_control=boot_control, seed=3, verbose=False)
boot_res = boot.select()
print("bootstrap_used:  ", boot_res.bootstrap_used)
print(f"confidence_level: {boot_res.confidence_level:g}")
print("estimated FDR:   ", boot_res.estimated_FDR)
print("selected:        ", boot.selected_indices)
```

### Dependent variables

`screening_method` makes the screening dependency-aware, with the `ScreeningMethod` enum. The dummies
stay independent, and the variants lower the relative occurrence of a variable that resembles its
correlated neighbors. `TREX_DA_AR1` compares a variable with the neighbors inside a window, which holds
the lags whose correlation `abs(corr_coef)**lag` reaches `rho_thresh_da`. `TREX_DA_NN` keeps the
neighbors of that window whose sample correlation reaches `rho_thresh_da`, and a variable without such a
neighbor keeps its relative occurrence. With a threshold at or above the correlation of the data no
neighbor is left, and `TREX_DA_NN` selects as `TREX`, so the threshold stays below the correlation that
the filter is meant to guard against. At the default the variant selected as `TREX_DA_AR1` in
simulations. `TREX_DA_EQUI` compares a variable with all others and `TREX_DA_BLOCK_EQUI` with those of
its block out of `n_blocks`, and both are skipped when `abs(corr_coef)` does not exceed `rho_thresh_da`.
Setting `corr_coef` to `-2`, the default, estimates it from the data, and `corr_coef_used` reports the
value that was used. The design of this page has independent columns, so the estimate is close to zero.

```{code-cell} python
ar_control = tsn.TRexScreeningControl()
ar_control.K = 20
ar_control.screening_method = tsn.ScreeningMethod.TREX_DA_AR1

ar = tsn.TRexScreeningSelector(X, y, screening_control=ar_control, seed=3, verbose=False)
ar_res = ar.select()
print("estimated correlation:", round(ar_res.corr_coef_used, 3))
```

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

`TRexBiobankScreeningSelector` screens one or many phenotypes against one genotype matrix. `Y` is a
vector for one phenotype or a matrix with one column for each. The control is a
`TRexBiobankScreeningControl`, whose `lower_bound_FDR` and `upper_bound_FDR` are the acceptance window
of the estimated FDR. The argument `tFDR` of the constructor is the target of the fallback selector. The
control holds the settings of the screening runs and the base settings on one level, and the latter
serve both the screening runs and the fallback selector. Its `use_bootstrap_ci` has no effect, because
both variants are computed for every phenotype, and `HCONCAT` and `SKIPL` are refused as under
T-Rex+Screening. The phenotypes draw independent dummies, because phenotype `i` (0-based) runs with
`seed + i`, and a single-phenotype run with that seed reproduces it. `select()` returns one record per
phenotype.

```{code-cell} python
Y = np.column_stack([y, X @ (0.5 * beta) + rng.standard_normal(n), rng.standard_normal(n)])
phenotypes = ["strong", "weak", "null"]

biobank_screening_control = tsn.TRexBiobankScreeningControl()
biobank_screening_control.K = 20
biobank_screening_control.lower_bound_FDR = 0.05
biobank_screening_control.upper_bound_FDR = 0.15

bio = tsn.TRexBiobankScreeningSelector(X, Y, tFDR=0.1, biobank_screening_control=biobank_screening_control, seed=3,
                                       verbose=False)
records = bio.select()
len(records)
```

Each record names the phenotype, the method that produced the result and whether the fallback ran. For a
screening result `estimated_FDR` is the estimate of the accepted variant. For a fallback result it is
the target level `tFDR` of the T-Rex selector that ran instead. An estimate can equal the target, so
`fallback_used` tells the two cases apart.

```{code-cell} python
print(f"{'phenotype':<10}{'selected':>9}{'estimated_FDR':>15}  {'method':<24}{'fallback':>9}")
for r in records:
    print(f"{phenotypes[r.phenotype_index]:<10}{len(r.selected_indices):>9}"
          f"{round(r.estimated_FDR, 3):>15}  {r.method_used:<24}{str(r.fallback_used):>9}")
print("selected for 'strong':", records[0].selected_indices)
```

The record also keeps the ordinary and the bootstrap screening results
(`selected_indices_ordinary`, `estimated_FDR_bootstrap`, ...), so the decision can be
audited. For a single phenotype `select()` returns one record instead of a list.
The statistics of the records, the number of phenotypes, how many results came from each screening
variant and from the fallback selector, and the averages of `estimated_FDR` and of the number of
selected variables, come from `get_statistics(results)`, a method of the selector.

## Large designs

Both screening selectors accept a memory-mapped design (the `to_numpy()` view of a
`MemoryMappedMatrix`), which [the memory-mapping page](11-memory-mapping.md) describes, and the
biobank screening a memory-mapped response matrix `Y`, which it only reads. The combination of the
screening and a memory-mapped design is what solved sparse regression problems with five million
variables on a laptop {cite}`scheidt2023bigtrex`.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+Screening and the biobank screening,
in memory and memory-mapped, with their results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_screening),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_screening)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_screening).