---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# T-Rex+SPCA: sparse principal components under FDR control

```{code-cell} python
:tags: [remove-cell]
# The pages build on at most two threads.
import trexselector.utils
trexselector.utils.set_num_threads(min(2, trexselector.utils.get_max_threads()))
```

## Sparse loadings with a guarantee

Principal component analysis (PCA) finds the directions of largest variance, and every variable
contributes to every loading vector. Sparse PCA asks for loadings with few non-zero entries, so that
a component can be read as a small set of variables. The T-Rex sparse PCA (T-Rex+SPCA)
{cite}`machkour2024spca` decides which variables enter a loading vector with the T-Rex selector. For
each of the $M$ components, ordinary PCA gives the component as a response, a T-Rex+GVS run with the
elastic net selects the variables for it at the target false discovery rate (FDR), and a sparse
loading vector is assembled from the selected set. The selected set of every component is
FDR-controlled.

## Data with two sparse factors

Two latent factors, the first loading on variables 0 to 9 and the second on variables 30 to 39
(0-based), plus noise.

```{code-cell} python
import numpy as np
import trexselector as tsn

rng = np.random.default_rng(77)
n, p = 200, 60
Z_true = rng.standard_normal((n, 2))
V_true = np.zeros((p, 2))
V_true[0:10, 0] = 1 / np.sqrt(10)
V_true[30:40, 1] = 1 / np.sqrt(10)
X = (6 * np.outer(Z_true[:, 0], V_true[:, 0]) + 3 * np.outer(Z_true[:, 1], V_true[:, 1])
     + rng.standard_normal((n, p)))
```

## Running the selector

`TRexSPCASelector(X, M, tFDR, spca_control, seed, verbose)` takes the design, the number of components
`M`, the target FDR and one control, and `select()` extracts the components and returns the result.
The elastic-net penalty of the inner selector is chosen by cross-validation by default. `X` is
centered in place during `select()` and restored on return. The number of random experiments `K` of
the inner selector is a field of the control.

```{code-cell} python
spca_control = tsn.TRexSPCAControl()
spca_control.K = 10

spca = tsn.TRexSPCASelector(X, M=2, tFDR=0.1, spca_control=spca_control, seed=9, verbose=False)
res = spca.select()
res.active_sets
```

The results are the scores `Z` ($n \times M$), the sparse loadings `V` ($p \times M$), the selected
sets, and the explained variance. The selector has an attribute for each of them, such as `Z`, beside
`get_result()`.

```{code-cell} python
print("Z:", res.Z.shape)
print("V:", res.V.shape)
print("adjusted_explained_variance:  ", np.round(res.adjusted_explained_variance, 3))
print("cumulative_explained_variance:", np.round(res.cumulative_explained_variance, 3))
```

The non-zero entries of the two loading vectors and the share of each loading's squared norm that
falls on its true support. The true supports are variables 0 to 9 and 30 to 39.

```{code-cell} python
supports = [range(0, 10), range(30, 40)]
for m in range(2):
    print(f"loading {m + 1}, non-zero at:", np.flatnonzero(res.V[:, m]).tolist())
    on_support = float(np.sum(res.V[list(supports[m]), m] ** 2))
    print("   squared norm on the true support:", round(on_support, 3))
```

```{code-cell} python
:tags: [hide-input]
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
variable = np.arange(res.V.shape[0])
supports = [range(0, 10), range(30, 40)]
for m, ax in enumerate(axes):
    on = np.isin(variable, list(supports[m]))
    ax.vlines(variable[on], 0, res.V[on, m], color="C0", linewidth=2, label="true support")
    ax.vlines(variable[~on], 0, res.V[~on, m], color="C1", linewidth=2, label="other")
    ax.axhline(0, color="0.3", linewidth=0.5)
    ax.set_xlabel("Variable")
    ax.set_ylabel(f"Loading {m + 1}")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside center right")
fig.suptitle("The two sparse loading vectors. The true supports are variables 0 to 9 and 30 to 39.",
             fontsize=9)
plt.show()
```

Sparse components are not orthogonal in general, so the explained variance is adjusted for the
non-orthogonality by a QR decomposition of the scores. `adjusted_explained_variance` is the adjusted variance of
each component, and `cumulative_explained_variance` is the cumulative adjusted variance as a fraction of the total
variance of the centered `X`.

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
- `en_solver_type`: `ENSolverType.TENET_AUG` or `TENET`, two forms of the same elastic net. A fresh
  `TRexSPCAControl()` names `TENET_AUG`, the form of the paper, while a fresh `TRexGVSControl()` names
  `TENET`.
- `K` and `max_dummy_multiplier`: the random experiments and the dummy cap of the inner selector.

T-Rex+SPCA is defined on the elastic net and not on the informed elastic net (IEN), so four inherited
settings follow a rule of this selector.

| Field            | Rule under T-Rex+SPCA                                                |
| ---------------- | -------------------------------------------------------------------- |
| `gvs_type`       | `EN`. `IEN` is refused.                                              |
| `lambda2_method` | The four rules of the elastic net. The rules of the IEN are refused. |
| `solver_type`    | No effect, because the selector sets it from `en_solver_type`.       |
| `lloop_strategy` | `PERMUTATION` and `PERMUTATION_SEEDED` are refused.                  |

```{code-cell} python
thr_control = tsn.TRexSPCAControl()
thr_control.spca_mode = tsn.SPCAMode.THRESHOLDED
thr_control.K = 10

thr = tsn.TRexSPCASelector(X, M=2, tFDR=0.1, spca_control=thr_control, seed=9, verbose=False)
thr_res = thr.select()
print("active sets:  ", thr_res.active_sets)
print("cumulative_explained_variance:", np.round(thr_res.cumulative_explained_variance, 3))
```

## Memory-mapped data

`X` may be the `to_numpy()` view of a `MemoryMappedMatrix` opened in `AccessMode.READ_WRITE` (see
[the memory-mapping page](11-memory-mapping.md)). It is centered in the file during `select()` and
restored. The centering happens under every scaling mode, so the view of a file opened in
`AccessMode.READ_ONLY` is refused. `MemoryMappedMatrix.from_array()` writes an array to such a file
and returns the handle.

```{code-cell} python
import os
import shutil
import tempfile
from trexselector.utils import MemoryMappedMatrix

workdir = tempfile.mkdtemp()
path = os.path.join(workdir, "X.bin")
X_map = MemoryMappedMatrix.from_array(X, path)
mapped = tsn.TRexSPCASelector(X_map.to_numpy(), M=2, tFDR=0.1, spca_control=spca_control, seed=9, verbose=False)
mapped_res = mapped.select()
print("same active sets:", mapped_res.active_sets == res.active_sets)
print("file restored:   ", np.allclose(X_map.to_numpy(), X))

del mapped, mapped_res, X_map
shutil.rmtree(workdir)
```

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of T-Rex+SPCA, with their results and a
README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_spca),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_spca)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_spca).