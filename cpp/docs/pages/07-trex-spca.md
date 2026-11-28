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

`TRexSPCASelector(X, M, tFDR, spca_control, gvs_control, trex_control, seed, verbose)` takes the
design, the number of components `M`, the target FDR and three controls, and `select()` extracts the
components. The elastic-net penalty of the inner selector is chosen by cross-validation by default.
`X` is centered in place during `select()` and restored on return. The number of random experiments
`K` of the inner selector is set in the base control `trex_control`.

\snippet{trimleft} trex_spca.cpp run
\output{trex_spca.run.txt}

The results are the scores `Z` (\f$n \times M\f$), the sparse loadings `V` (\f$p \times M\f$), the
selected sets, and the explained variance.

\snippet{trimleft} trex_spca.cpp fields
\output{trex_spca.fields.txt}

The non-zero entries of the two loading vectors and the share of each loading's squared norm that
falls on its true support. The true supports are variables 0 to 9 and 30 to 39.

\snippet{trimleft} trex_spca.cpp loadings
\output{trex_spca.loadings.txt}

\image html trex_spca_loadings.png "Figure 1: The two sparse loading vectors. The true supports are variables 0 to 9 and 30 to 39." width=90%

Sparse components are not orthogonal in general, so the explained variance is adjusted for the
non-orthogonality by a QR decomposition of the scores. `adjusted_explained_variance` is the marginal adjusted
variance per component and `cumulative_explained_variance` the cumulative fraction of the total variance of the
centered design.

## The controls

The constructor takes three controls side by side. TRexSPCAControl sets the assembly of the
loadings, a TRexGVSControl the group selector of each component and a TRexControl its random
experiments. The last two start from `TRexSPCASelector::default_gvs_control()` and
`TRexSPCASelector::default_trex_control()`.

- `spca_mode` of the SPCA control: `SPCAMode::ACTIVE_SET` (default) assembles the loading by a ridge
  regression of the component on the selected variables with penalty `lambda2_ridge_loadings`,
  `SPCAMode::THRESHOLDED` keeps the top \f$|A|\f$ ordinary loadings and normalizes them.
- `lambda2` and `lambda2_method` of the GVS control: the elastic-net penalty of the inner group
  selector, fixed or chosen by ridge cross-validation (`CV_1SE_CCD` by default when `lambda2 < 0`).
  A value of 0 is the lasso case without the ridge part.
- `en_solver_type` of the GVS control: `ENSolverType::TENET_AUG` or `TENET`, two forms of the same
  elastic net. `default_gvs_control()` names `TENET_AUG`, the form of the paper, while a fresh
  TRexGVSControl names `TENET`.
- `K` and `max_dummy_multiplier` of the base control: the random experiments and the dummy cap of
  the inner selector.

T-Rex+SPCA is defined on the elastic net, and `gvs_type = GVSType::IEN` in the GVS control is
rejected.

\snippet{trimleft} trex_spca.cpp thresholded
\output{trex_spca.thresholded.txt}

## Memory-mapped data

`X` may be the `get_map()` view of a MemoryMappedMatrix opened in `AccessMode::READ_WRITE` (see
\ref memory_mapping "the memory-mapping page"). It is centered in the file during `select()` and
restored. The centering happens under every scaling mode, so a file opened in
`AccessMode::READ_ONLY` does not serve. Assigning a matrix to the map writes it into the file.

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