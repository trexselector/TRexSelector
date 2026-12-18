---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# T-Rex+SPCA: sparse principal components

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## Sparse loadings from selected variables

Principal component analysis (PCA) finds the directions of largest variance, and every variable
contributes to every loading vector. Sparse PCA asks for loadings with few non-zero entries, so that a
component can be read as a small set of variables. The sparse PCA of Zou, Hastie and Tibshirani
{cite}`zou2006spca` obtains such loadings from an elastic net per component, and its implementation
`spca()` in the R package elasticnet {cite}`zou2020elasticnet` leaves the sparsity of each component to
the user. The T-Rex sparse PCA (T-Rex+SPCA) {cite}`machkour2024spca` selects the variables of each
component with the T-Rex selector at a target FDR. Like `spca()`, it assembles the loadings with a
small ridge penalty of $10^{-6}$ (`lambda2_ridge_loadings`). For each of the $M$ components, ordinary
PCA supplies the response, a T-Rex+GVS run with the elastic net selects the variables for it at the
target FDR, and a sparse loading vector is assembled from the selected set. The selection of every
component aims to control the FDR at the target.

## Data with two sparse factors

Two latent factors, the first loading on variables 0 to 9 and the second on 30 to 39 (0-based), plus
noise.

```{code-cell} python
import numpy as np
import trexselector as tsn

rng = np.random.default_rng(77)
n, p = 200, 60
Z_true = rng.standard_normal((n, 2))
V_true = np.zeros((p, 2))
V_true[0:10, 0] = 1 / np.sqrt(10)
V_true[30:40, 1] = 1 / np.sqrt(10)
X = np.asfortranarray(6 * np.outer(Z_true[:, 0], V_true[:, 0]) + 3 * np.outer(Z_true[:, 1], V_true[:, 1])
                      + rng.standard_normal((n, p)))
```

```{code-cell} python
:mystnb:
:  figure:
:    caption: |
:      Figure 1: Absolute correlations of the variables. The two factors show as two blocks, the second lighter
:      at its smaller scale, and green ticks mark the true supports.
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

teal = LinearSegmentedColormap.from_list("teal", ["#FFFFFF", "#BFDDDA", "#6BB2AD", "#336C68", "#1E3F3C"])
corr = np.abs(np.corrcoef(X, rowvar=False))   # absolute correlations of the columns
w = len(corr)
fig, ax = plt.subplots(figsize=(5.2, 4.4))
im = ax.imshow(corr, cmap=teal, vmin=0, vmax=1, interpolation="nearest")
ax.vlines(list(range(0, 10)) + list(range(30, 40)), -0.5 - 0.06 * w, -0.5, colors="#1A9850", linewidth=2, clip_on=False)
ax.set_ylim(w - 0.5, -0.5 - 0.07 * w)
ax.grid(False)
ax.set_xlabel("Variable")
ax.set_ylabel("Variable")
fig.colorbar(im, ax=ax, label="|correlation|")
plt.show()
```

## Running the selector

`TRexSPCASelector(X, spca_control)` takes the design and one control, which holds the number of
components `M` (2 by default), the target FDR `tFDR` of each component and the `seed`, and `select()`
extracts the components and returns the result.
The elastic-net penalty of the inner selector is chosen by cross-validation by default. `X` is
centered in place during `select()` and restored on return. The number of random experiments `K` of
the inner selector is a field of the control.

```{code-cell} python
spca_control = tsn.TRexSPCAControl()
spca_control.K = 10

spca_control.seed = 9
spca = tsn.TRexSPCASelector(X, spca_control)
res = spca.select()
res.active_sets
```

The results are the scores `Z` ($n \times M$), the sparse loadings `V` ($p \times M$), the selected
sets, and the explained variance. The selector has an attribute for each of them, such as `Z`, beside
`get_result()`.

Sparse components are not orthogonal in general, so the explained variance is adjusted for the
non-orthogonality by a QR decomposition of the scores. `adjusted_explained_variance` is the adjusted
variance of each component, and `cumulative_explained_variance` their running sum as a fraction of the
total variance of the centered `X`.

`mean_FDP_hat` and `sd_FDP_hat` hold one entry per component, the mean and the standard error of the
FDP estimate of the selection of that component over the `K` random experiments, as the T-Rex selector
reports them for one response. A component without a selected variable has 0 in both. The components
belong to different responses, so the entries are not pooled.

```{code-cell} python
print("Z:", res.Z.shape)
print("V:", res.V.shape)
print("adjusted_explained_variance:  ", np.round(res.adjusted_explained_variance, 3))
print("cumulative_explained_variance:", np.round(res.cumulative_explained_variance, 3))
```

The block below prints the non-zero entries of the two loading vectors and the share of each squared
norm that falls on the true support, variables 0 to 9 for the first loading and 30 to 39 for the
second.

```{code-cell} python
supports = [range(0, 10), range(30, 40)]
for m in range(2):
    print(f"loading {m + 1}, non-zero at:", np.flatnonzero(res.V[:, m]).tolist())
    on_support = float(np.sum(res.V[list(supports[m]), m] ** 2))
    print("   squared norm on the true support:", round(on_support, 3))
```

```{code-cell} python
:mystnb:
:  figure:
:    caption: |
:      Figure 2: The two sparse loading vectors. The true supports are variables 0 to 9 and 30 to 39.
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
variable = np.arange(res.V.shape[0])
for m, ax in enumerate(axes):
    on = np.isin(variable, list(supports[m]))
    ax.vlines(variable[on], 0, res.V[on, m], color="C0", linewidth=2, label="true support")
    ax.vlines(variable[~on], 0, res.V[~on, m], color="C1", linewidth=2, label="other")
    ax.axhline(0, color="0.3", linewidth=0.5)
    ax.set_xlabel("Variable")
    ax.set_ylabel(f"Loading {m + 1}")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside center right")
plt.show()
```

## The control

The constructor takes one control, a `TRexSPCAControl`. It holds the assembly of the loadings, the
settings of the group selector of each component (`TRexGVSControl`) and those of its random
experiments (`TRexControl`) on one level.

- `spca_mode`: `SPCAMode.ACTIVE_SET` (default) assembles the loading by a ridge regression of the component
  on the selected variables with penalty `lambda2_ridge_loadings`, `SPCAMode.THRESHOLDED` keeps the
  top $|A|$ ordinary loadings and normalizes them.
- `lambda2` and `lambda2_method`: the elastic-net penalty of the inner group
  selector, fixed or chosen by ridge cross-validation (`CV_1SE_CCD` by default when `lambda2 < 0`).
  A value of 0 is the lasso case without the ridge part and gives a warning.
- `solver_type`: `TSolverType.TENET_AUG` or `TENET`, two forms of the same elastic net.
  `TRexSPCAControl()` starts with `TENET_AUG`, the form of the paper, while `TRexGVSControl()` starts
  with `TENET`. Any other solver raises `ValueError`.
- `K` and `max_dummy_multiplier`: the random experiments and the dummy cap of the inner selector.

T-Rex+SPCA is defined on the elastic net and not on the IEN, so three inherited settings follow a rule
of this selector.

| Field            | Rule under T-Rex+SPCA                                                |
| ---------------- | -------------------------------------------------------------------- |
| `gvs_type`       | `EN`. `IEN` is refused.                                              |
| `lambda2_method` | The four rules of the elastic net. The rules of the IEN are refused. |
| `lloop_strategy` | `PERMUTATION` and `PERMUTATION_SEEDED` are refused.                  |

The thresholded mode keeps the top $|A|$ entries of the ordinary loading, which can lie outside the selected set.

```{code-cell} python
thr_control = tsn.TRexSPCAControl()
thr_control.spca_mode = tsn.SPCAMode.THRESHOLDED
thr_control.K = 10

thr_control.seed = 9
thr = tsn.TRexSPCASelector(X, thr_control)
thr_res = thr.select()
for m in range(2):
    print(f"loading {m + 1}, non-zero at:", np.flatnonzero(thr_res.V[:, m]).tolist())
print("cumulative_explained_variance:", np.round(thr_res.cumulative_explained_variance, 3))
```

On these data both modes give the same positions, and the loadings differ in their values.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+SPCA, with their results and a
README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_spca),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_spca)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_spca).