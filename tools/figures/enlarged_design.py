"""Draw the enlarged design of one random experiment for the T-Rex selector page of the three user guides:
the design X with its active and null variables and the dummy matrix D_k with L columns, in the symbols of
the page and the colors of its occurrence figure (true support green, other variables orange).

usage: python enlarged_design.py <output folder>
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED = "#24292f", "#57606a"
ACTIVE, NULL, DUMMY = "#BFE5CB", "#F7CFAE", "#CFD9EC"            # light tints of the cell fills
ACTIVE_EDGE, NULL_EDGE, DUMMY_EDGE = "#1A9850", "#D95F02", "#4A6FA5"

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out.mkdir(parents=True, exist_ok=True)

N_ROWS, N_ACTIVE, N_NULL, N_DUMMY = 8, 5, 15, 20    # L = p, the start of the L-loop
P = N_ACTIVE + N_NULL
X0 = 0.0                                              # left edge of the matrix
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
fig, ax = plt.subplots(figsize=(10.5, 3.6))


def cells(x_start, n_cols, face, edge):
    """A block of n_cols columns of N_ROWS cells each."""
    for c in range(n_cols):
        for r in range(N_ROWS):
            ax.add_patch(plt.Rectangle((x_start + c, r), 1, 1, facecolor=face, edgecolor=edge, linewidth=0.4))


def brace(x_a, x_b, y, up, label, color=INK):
    """A horizontal curly brace from x_a to x_b at height y, pointing up or down, with its label."""
    # Two sigmoids per half: a step up at the outer end and one at the tip in the middle.
    beta, height = 9.0, 0.55 if up else -0.55
    x_half = np.linspace(x_a, (x_a + x_b) / 2, 201)
    half = (1 / (1 + np.exp(-beta * (x_half - x_half[0]))) + 1 / (1 + np.exp(-beta * (x_half - x_half[-1]))))
    ys = y + height * (np.concatenate([half, half[-2::-1]]) - 0.5)
    xs = np.linspace(x_a, x_b, ys.size)
    ax.plot(xs, ys, color=color, linewidth=1.3, solid_capstyle="round")
    ax.text((x_a + x_b) / 2, y + height * 1.25, label, ha="center", va="bottom" if up else "top", color=color,
            fontsize=12)


cells(X0, N_ACTIVE, ACTIVE, ACTIVE_EDGE)
cells(X0 + N_ACTIVE, N_NULL, NULL, NULL_EDGE)
cells(X0 + P, N_DUMMY, DUMMY, DUMMY_EDGE)
ax.plot([X0 + P, X0 + P], [-0.4, N_ROWS + 0.4], color=INK, linewidth=2.0)     # X | D_k

# The brackets of the matrix.
for x, d in ((X0 - 0.5, 0.6), (X0 + P + N_DUMMY + 0.5, -0.6)):
    ax.plot([x + d, x, x, x + d], [-0.5, -0.5, N_ROWS + 0.5, N_ROWS + 0.5], color=INK, linewidth=1.4)

brace(X0, X0 + P, N_ROWS + 0.8, True, r"$\mathbf{X} \in \mathbb{R}^{n \times p}$")
brace(X0 + P, X0 + P + N_DUMMY, N_ROWS + 0.8, True, r"$\mathbf{D}_k \in \mathbb{R}^{n \times L}$")
brace(X0, X0 + N_ACTIVE, -0.8, False, "active variables " + r"$\mathcal{A}$", ACTIVE_EDGE)
brace(X0 + N_ACTIVE, X0 + P, -0.8, False, "null variables", NULL_EDGE)
brace(X0 + P, X0 + P + N_DUMMY, -0.8, False, "dummies, drawn independently of the data", DUMMY_EDGE)
ax.text(X0 - 1.6, N_ROWS / 2, r"$\widetilde{\mathbf{X}}_k = [\mathbf{X} \;\; \mathbf{D}_k] =$", ha="right",
        va="center", fontsize=15, color=INK)

ax.set_xlim(X0 - 12.5, X0 + P + N_DUMMY + 1.5)
ax.set_ylim(-3.4, N_ROWS + 3.4)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout(pad=0.2)
fig.savefig(out / "enlarged_design.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
print("written", out / "enlarged_design.png")
