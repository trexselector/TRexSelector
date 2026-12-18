# T-Rex+SPCA: sparse principal components {#trex_spca}

[TOC]

## Sparse loadings from selected variables

Principal component analysis (PCA) finds the directions of largest variance, and every variable
contributes to every loading vector. Sparse PCA asks for loadings with few non-zero entries, so that a
component can be read as a small set of variables. The sparse PCA of Zou, Hastie and Tibshirani
\cite zou2006spca obtains such loadings from an elastic net per component, and its implementation
`spca()` in the R package elasticnet \cite zou2020elasticnet leaves the sparsity of each component to
the user. The T-Rex sparse PCA (T-Rex+SPCA) \cite machkour2024spca selects the variables of each
component with the T-Rex selector at a target FDR. Like `spca()`, it assembles the loadings with a
small ridge penalty of \f$10^{-6}\f$ (`lambda2_ridge_loadings`). For each of the \f$M\f$ components,
ordinary PCA supplies the response, a T-Rex+GVS run with the elastic net selects the variables for it at
the target FDR, and a sparse loading vector is assembled from the selected set. The selection of every
component aims to control the FDR at the target.

## Data with two sparse factors

The headers and names of this page:

\snippet{trimleft} trex_spca.cpp includes

A small helper prints the selected set of every component:

\snippet{trimleft} trex_spca.cpp helpers

Two latent factors, the first loading on variables 0 to 9 and the second on 30 to 39 (0-based), plus
noise.

\snippet{trimleft} trex_spca.cpp data

\snippet{trimleft} trex_spca.cpp corr

\image html trex_spca_corr.png "Figure 1: Absolute correlations of the variables. The two factors show as two blocks, the second lighter at its smaller scale, and green ticks mark the true supports." width=60%

## Running the selector

`TRexSPCASelector(X, spca_control)` takes the design and one control, which holds the number of
components `M` (2 by default), the target FDR `tFDR` of each component and the `seed`, and `select()`
extracts the components and returns the result. The elastic-net penalty of the inner selector is chosen by
cross-validation by default. `X` is centered in place during `select()` and restored on return. The
number of random experiments `K` of the inner selector is a field of the control.

\snippet{trimleft} trex_spca.cpp run
\output{trex_spca.run.txt}

The results are the scores `Z` (\f$n \times M\f$), the sparse loadings `V` (\f$p \times M\f$), the
selected sets, and the explained variance. The selector has a getter for each of them, such as
`get_Z()`, beside `get_result()`.

Sparse components are not orthogonal in general, so the explained variance is adjusted for the
non-orthogonality by a QR decomposition of the scores. `adjusted_explained_variance` is the adjusted
variance of each component, and `cumulative_explained_variance` their running sum as a fraction of the
total variance of the centered `X`.

`mean_FDP_hat` and `sd_FDP_hat` hold one entry per component, the mean and the standard error of the FDP
estimate of the selection of that component over the `K` random experiments, as the T-Rex selector
reports them for one response. A component without a selected variable has 0 in both. The components
belong to different responses, so the entries are not pooled.

\snippet{trimleft} trex_spca.cpp fields
\output{trex_spca.fields.txt}

The block below prints the non-zero entries of the two loading vectors and the share of each squared
norm that falls on the true support, variables 0 to 9 for the first loading and 30 to 39 for the
second.

\snippet{trimleft} trex_spca.cpp loadings
\output{trex_spca.loadings.txt}

\image html trex_spca_loadings.png "Figure 2: The two sparse loading vectors. The true supports are variables 0 to 9 and 30 to 39." width=90%

## The control

The constructor takes one control, a `TRexSPCAControl`. It holds the assembly of the loadings, the
settings of the group selector of each component (`TRexGVSControl`) and those of its random
experiments (`TRexControl`) on one level.

- `spca_mode`: `SPCAMode::ACTIVE_SET` (default) assembles the loading by a ridge
  regression of the component on the selected variables with penalty `lambda2_ridge_loadings`,
  `SPCAMode::THRESHOLDED` keeps the top \f$|A|\f$ ordinary loadings and normalizes them.
- `lambda2` and `lambda2_method`: the elastic-net penalty of the inner group
  selector, fixed or chosen by ridge cross-validation (`CV_1SE_CCD` by default when `lambda2 < 0`).
  A value of 0 is the lasso case without the ridge part and gives a warning.
- `solver_type`: `TSolverType::TENET_AUG` or `TENET`, two forms of the same elastic net.
  `TRexSPCAControl` starts with `TENET_AUG`, the form of the paper, while `TRexGVSControl` starts with
  `TENET`. Any other solver is refused with `std::invalid_argument`.
- `K` and `max_dummy_multiplier`: the random experiments and the dummy cap of
  the inner selector.

T-Rex+SPCA is defined on the elastic net and not on the IEN, so three inherited settings follow a rule
of this selector.

| Field            | Rule under T-Rex+SPCA                                                |
| ---------------- | -------------------------------------------------------------------- |
| `gvs_type`       | `EN`. `IEN` is refused.                                              |
| `lambda2_method` | The four rules of the elastic net. The rules of the IEN are refused. |
| `lloop_strategy` | `PERMUTATION` and `PERMUTATION_SEEDED` are refused.                  |

The thresholded mode keeps the top \f$|A|\f$ entries of the ordinary loading, which can lie outside the selected set.

\snippet{trimleft} trex_spca.cpp thresholded
\output{trex_spca.thresholded.txt}

On these data both modes give the same positions, and the loadings differ in their values.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+SPCA, with their results and a
README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_spca),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_spca)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_spca).