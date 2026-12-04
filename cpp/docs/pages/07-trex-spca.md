# T-Rex+SPCA: sparse principal components under FDR control {#trex_spca}

[TOC]

## Sparse loadings with a guarantee

Principal component analysis (PCA) finds the directions of largest variance, and every variable
contributes to every loading vector. Sparse PCA asks for loadings with few non-zero entries, so that
a component can be read as a small set of variables. The T-Rex sparse PCA (T-Rex+SPCA)
\cite machkour2024spca decides which variables enter a loading vector with the T-Rex selector. For
each of the \f$M\f$ components, ordinary PCA gives the component as a response, a T-Rex+GVS run with
the elastic net selects the variables for it at the target false discovery rate (FDR), and a sparse
loading vector is assembled from the selected set. The selected set of every component is
FDR-controlled.

## Data with two sparse factors

The headers and names of this page:

\snippet{trimleft} trex_spca.cpp includes

A small helper prints the selected set of every component:

\snippet{trimleft} trex_spca.cpp helpers

Two latent factors, the first loading on variables 0 to 9 and the second on variables 30 to 39
(0-based), plus noise.

\snippet{trimleft} trex_spca.cpp data

## Running the selector

`TRexSPCASelector(X, M, tFDR, spca_control, seed, verbose)` takes the
design, the number of components `M`, the target FDR and one control, and `select()` extracts the
components and returns the result. The elastic-net penalty of the inner selector is chosen by
cross-validation by default. `X` is centered in place during `select()` and restored on return. The
number of random experiments `K` of the inner selector is a field of the control.

\snippet{trimleft} trex_spca.cpp run
\output{trex_spca.run.txt}

The results are the scores `Z` (\f$n \times M\f$), the sparse loadings `V` (\f$p \times M\f$), the
selected sets, and the explained variance. The selector has a getter for each of them, such as
`get_Z()`, beside `get_result()`.

\snippet{trimleft} trex_spca.cpp fields
\output{trex_spca.fields.txt}

The non-zero entries of the two loading vectors and the share of each loading's squared norm that
falls on its true support. The true supports are variables 0 to 9 and 30 to 39.

\snippet{trimleft} trex_spca.cpp loadings
\output{trex_spca.loadings.txt}

\image html trex_spca_loadings.png "Figure 1: The two sparse loading vectors. The true supports are variables 0 to 9 and 30 to 39." width=90%

Sparse components are not orthogonal in general, so the explained variance is adjusted for the
non-orthogonality by a QR decomposition of the scores. `adjusted_explained_variance` is the adjusted variance of
each component, and `cumulative_explained_variance` is the cumulative adjusted variance as a fraction of the total
variance of the centered `X`.

## The control

The constructor takes one control, a TRexSPCAControl. It holds the assembly of the loadings, the
settings of the group selector of each component (TRexGVSControl) and those of its random
experiments (TRexControl) on one level.

- `spca_mode`: `SPCAMode::ACTIVE_SET` (default) assembles the loading by a ridge
  regression of the component on the selected variables with penalty `lambda2_ridge_loadings`,
  `SPCAMode::THRESHOLDED` keeps the top \f$|A|\f$ ordinary loadings and normalizes them.
- `lambda2` and `lambda2_method`: the elastic-net penalty of the inner group
  selector, fixed or chosen by ridge cross-validation (`CV_1SE_CCD` by default when `lambda2 < 0`).
  A value of 0 is the lasso case without the ridge part.
- `en_solver_type`: `ENSolverType::TENET_AUG` or `TENET`, two forms of the same
  elastic net. A fresh TRexSPCAControl names `TENET_AUG`, the form of the paper, while a fresh
  TRexGVSControl names `TENET`.
- `K` and `max_dummy_multiplier`: the random experiments and the dummy cap of
  the inner selector.

T-Rex+SPCA is defined on the elastic net and not on the informed elastic net (IEN), so four inherited
settings follow a rule of this selector.

| Field            | Rule under T-Rex+SPCA                                                |
| ---------------- | -------------------------------------------------------------------- |
| `gvs_type`       | `EN`. `IEN` is refused.                                              |
| `lambda2_method` | The four rules of the elastic net. The rules of the IEN are refused. |
| `solver_type`    | No effect, because the selector sets it from `en_solver_type`.       |
| `lloop_strategy` | `PERMUTATION` and `PERMUTATION_SEEDED` are refused.                  |

\snippet{trimleft} trex_spca.cpp thresholded
\output{trex_spca.thresholded.txt}

## Memory-mapped data

`X` may be the `get_map()` view of a MemoryMappedMatrix opened in `AccessMode::READ_WRITE` (see
\ref memory_mapping "the memory-mapping page"). It is centered in the file during `select()` and
restored. The centering happens under every scaling mode, so `get_map()` of a file opened in
`AccessMode::READ_ONLY` is refused. Assigning a matrix to the map writes it into the file.

\snippet{trimleft} trex_spca.cpp mmap
\output{trex_spca.mmap.txt}

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+SPCA, with their results and a
README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_spca),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_spca)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_spca).