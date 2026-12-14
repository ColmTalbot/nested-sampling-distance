"""Whole-run summary of the toy runs (toy_tests.pdf): which tests flag the runs,
and the damage to the evidence, as a function of chain length n.

Reads results/toy_runs.json; runs nothing.

Usage:
    python scripts/plot_toy_tests.py [out.pdf]
Each target is a grid of tests x n; every cell is split into two triangles, the
random walk (upper left) and differential evolution (lower right), shaded by the
number of the eight runs that the test flags.
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors
import matplotlib.patches
import matplotlib.ticker
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style  # noqa: E402

R = json.load(open("results/toy_runs.json"))
groups = defaultdict(list)
for r in R:
    groups[(r["target"], r["proposal"], r["n_steps"])].append(r)

TARGETS = [("unimodal", "Unimodal Gaussian"), ("correlated", "Correlated Gaussian"),
           ("bimodal", "Bimodal Gaussian")]
PROPOSALS = [("rwm", "Random walk"), ("de", "Differential evolution")]
NS = [2, 8, 32, 128]
Z = 2.576

# Failure rule for each test in a single run, matching the toy-runs table.
# Rows follow the order in which the flowchart (Fig. 1) applies the tests;
# tests the flowchart does not use come last.
TESTS = [
    ("Never moved", lambda r: r["repeats"] > 0, "#1f1f1e", (0, (0.6, 1.2))),
    ("Likelihood index", lambda r: r["like_p"] < 0.01, "#ee7fac", (0, (2.5, 1.5))),
    ("Distance index", lambda r: r["dist_rank_p"] < 0.01, "#00b894", (0, (1, 1.2))),
    ("Gaussian\n(median bandwidth)", lambda r: abs(r["t_rbf"]) > Z, "#f2a600", (0, (5, 1.5, 1, 1.5))),
    ("Multi-scale", lambda r: r["bank_p"] < 0.01, "#257de0", "-"),
    ("Log score", lambda r: abs(r["t_log"]) > Z, "#f47230", (0, (5, 1.5))),
    ("RJD mean $< 1.1$", lambda r: r["rjd_geo_mean"] < 1.1, "#008a17", (0, (6, 1.5, 1, 1.5, 1, 1.5))),
    ("RJD fraction $< 0.7$", lambda r: r["rjd_frac_gt1"] < 0.7, "#ec4647", (0, (3, 1, 3, 3))),
]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
})
paper_style.use_paper_fonts()

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
# One sequential ramp per proposal: blue for the random walk, orange for differential evolution.
CMAPS = {"rwm": matplotlib.colors.LinearSegmentedColormap.from_list("rw", ["#f4f3ef", "#1b64be"]),
         "de": matplotlib.colors.LinearSegmentedColormap.from_list("de", ["#f4f3ef", "#c4501a"])}

fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.3), constrained_layout=True,
                         gridspec_kw=dict(height_ratios=[1.75, 1]))

_dof = 7  # eight runs per row
BAND = tuple(np.sqrt(stats.chi2.ppf([0.025, 0.975], _dof) / _dof))


def flagged(target, prop, n, fail):
    return sum(bool(fail(r)) for r in groups[(target, prop, n)])


def triangle(x, y, upper):
    """Upper-left or lower-right half of the unit cell centred on (x, y); y points down."""
    if upper:
        pts = [(x - 0.5, y - 0.5), (x + 0.5, y - 0.5), (x - 0.5, y + 0.5)]
    else:
        pts = [(x + 0.5, y - 0.5), (x + 0.5, y + 0.5), (x - 0.5, y + 0.5)]
    return matplotlib.patches.Polygon(pts, closed=True, ec="white", lw=0.8)


for col, (target, title) in enumerate(TARGETS):
    ax = axes[0, col]
    for i, test in enumerate(TESTS):
        for j, n in enumerate(NS):
            for (prop, _), upper in zip(PROPOSALS, (True, False)):
                k = flagged(target, prop, n, test[1])
                tri = triangle(j, i, upper)
                tri.set_facecolor(CMAPS[prop](k / 8))
                ax.add_patch(tri)
                dx = -0.2 if upper else 0.2
                ax.text(j + dx, i + dx, f"${k}$", ha="center", va="center", fontsize=6,
                        color="white" if k >= 5 else INK)
    ax.set_xlim(-0.5, len(NS) - 0.5)
    ax.set_ylim(len(TESTS) - 0.5, -0.5)
    ax.set_aspect("auto")
    ax.set_xticks(range(len(NS)))
    ax.set_xticklabels([f"${n}$" for n in NS])
    ax.set_yticks(range(len(TESTS)))
    ax.set_yticklabels([t[0] for t in TESTS] if col == 0 else [])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", y=1.0)
    ax.set_xlabel("Chain length $n$")

    # Evidence row: scatter of ln Z over runs relative to the quoted uncertainty.
    ax = axes[1, col]
    # Central 95 per cent range of (scatter / true error) for 8 runs with correct error bars.
    ax.axhspan(*BAND, color=GRID, lw=0, zorder=0)
    for (prop, prop_title), ls in zip(PROPOSALS, ["-", (0, (5, 1.5))]):
        color = CMAPS[prop](1.0)
        ratio = [np.std([r["log_z"] for r in groups[(target, prop, n)]], ddof=1)
                 / np.mean([r["log_z_err"] for r in groups[(target, prop, n)]]) for n in NS]
        ax.plot(NS, ratio, color=color, lw=1.2, ls=ls, label=prop_title, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.4, 50)
    ax.set_yticks([0.5, 1, 3, 10, 30])
    ax.set_yticklabels(["$0.5$", "$1$", "$3$", "$10$", "$30$"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xscale("log")
    ax.set_xticks(NS)
    ax.set_xticklabels([f"${n}$" for n in NS])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Chain length $n$")
    if col == 0:
        ax.set_ylabel(r"$\ln {\cal Z}$ scatter / quoted")

# Key for the split cells, above the left-hand grid.
kax = axes[0, 0].inset_axes([-0.1, 1.015, 0.075, 0.085])
for upper, c in ((True, CMAPS["rwm"](0.8)), (False, CMAPS["de"](0.8))):
    tri = triangle(0, 0, upper)
    tri.set_facecolor(c)
    kax.add_patch(tri)
kax.set_xlim(-0.5, 0.5)
kax.set_ylim(0.5, -0.5)
kax.axis("off")
kax.text(-0.65, -0.22, "Random walk", ha="right", va="center", fontsize=7)
kax.text(-0.65, 0.3, "Differential evolution", ha="right", va="center", fontsize=7)

h2, l2 = axes[1, 0].get_legend_handles_labels()
axes[1, 0].legend(h2, l2, frameon=False, loc="upper right", handlelength=2.4)

out = ARGS[0] if ARGS else "toy_tests.pdf"
fig.savefig(out, dpi=200)
print("wrote", out)
