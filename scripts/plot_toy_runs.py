"""Plot the windowed test statistic T (Gaussian score) for the toy runs, and on
the same axis the distance insertion index test in the same windows as
|z| = Phi^{-1}(1 - p/2), which is on the same scale as T.  Pass --cumulative to
plot the index test over all iterations up to the end of each window instead.
Pass --sliding for overlapping windows (N iterations, moved 50 at a time)."""
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style  # noqa: E402

R = json.load(open("results/toy_runs.json"))
# --sliding: overlapping windows of N iterations moved STRIDE iterations at a
# time, recomputed from the per-iteration terms in results/toy_per_iteration.npz
# (written by toy_per_iteration.py).
SLIDING = "--sliding" in sys.argv
STRIDE = 50
if SLIDING:
    from toy_nested_sampling import N_LIVE, WINDOW, ks_abs_z  # noqa: E402
    per_it = np.load("results/toy_per_iteration.npz")
    for r in R:
        key = f"{r['target']}_{r['proposal']}_{r['n_steps']}_{r['seed']}"
        c, v = per_it[key + "_c_rbf"], per_it[key + "_v_rbf"]
        ranks = per_it[key + "_dist_rank"]
        assert np.array_equal(ranks, r["dist_rank"]), key   # same run as toy_runs.json
        u = (ranks + np.random.default_rng(1).uniform(size=ranks.size)) / (N_LIVE * (N_LIVE - 1) // 2)
        r["windows"] = [dict(start=a, stop=a + WINDOW,
                             t_rbf=float(c[a:a + WINDOW].sum() / np.sqrt(v[a:a + WINDOW].sum())),
                             dist_z=ks_abs_z(u[a:a + WINDOW]), dist_z_cum=ks_abs_z(u[:a + WINDOW]))
                        for a in range(0, len(c) - WINDOW + 1, STRIDE)]
groups = defaultdict(list)
for r in R:
    groups[(r["target"], r["proposal"], r["n_steps"])].append(r)

TARGETS = [("unimodal", "Unimodal Gaussian"), ("correlated", "Correlated Gaussian"),
           ("bimodal", "Bimodal Gaussian")]
# Ordinal one-hue ramp (validated light->dark), exact reference in neutral ink.
STYLE = {2: "#86b6ef", 8: "#3987e5", 32: "#1c5cab", 128: "#0d366b"}
# Orange ramp for the cumulative distance index (the hue of Figure 2's
# differential-evolution ramp), at the same OKLCH lightness and chroma as each
# blue step; validated as an ordinal ramp.
ORANGE = {2: "#e79e81", 8: "#d45e2c", 32: "#9c3a06", 128: "#611f00"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
})
paper_style.use_paper_fonts()
PROPOSALS = [("rwm", "Random walk"), ("de", "Differential evolution")]
CUMULATIVE = "--cumulative" in sys.argv
Z_KEY, Z_NAME = ("dist_z_cum", "cumulative $|z|$") if CUMULATIVE else ("dist_z", "$|z|$")
fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharey=True, sharex="col", constrained_layout=True)
for (row, (prop, prop_title)), (col, (key, title)) in [((r, p), (c, t)) for r, p in enumerate(PROPOSALS)
                                                        for c, t in enumerate(TARGETS)]:
    ax = axes[row, col]
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    for level in (-2.58, 2.58):
        ax.axhline(level, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=0)
    for n in [0, 2, 8, 32, 128]:
        rs = groups[(key, "exact" if n == 0 else prop, n)]
        n_win = min(len(r["windows"]) for r in rs)
        mid = np.array([[0.5 * (w["start"] + w["stop"]) for w in r["windows"][:n_win]] for r in rs]).mean(0)
        t = np.array([[w["t_rbf"] for w in r["windows"][:n_win]] for r in rs])
        med = np.nanmedian(t, axis=0)
        stop = np.array([[w["stop"] for w in r["windows"][:n_win]] for r in rs]).mean(0)
        z_x = stop if CUMULATIVE else mid
        z = np.median([[w[Z_KEY] for w in r["windows"][:n_win]] for r in rs], axis=0)
        if n == 0:
            ax.plot(mid, med, color=INK, lw=1.2, ls=(0, (1, 1.5)), label="exact", zorder=3)
            ax.plot(z_x, z, color=INK, lw=1.0, ls=(0, (1, 1.5, 4, 1.5)), zorder=3, label="exact")
        else:
            ax.plot(mid, med, color=STYLE[n], lw=1.4, label=f"$n = {n}$", zorder=2)
            ax.plot(z_x, z, color=ORANGE[n], lw=1.1, ls=(0, (4, 1.5)), zorder=2, label=f"$n = {n}$")
    if row == 0:
        ax.set_title(title, loc="left")
    if row == len(PROPOSALS) - 1:
        ax.set_xlabel("Iteration")
    if col == 0:
        ax.set_ylabel(prop_title + "\n" + r"$T_{\cal W}$ and $|z|$ (median of 8 runs)")
    ax.grid(False)
# Both statistics are on the scale of a standard normal deviate, so they share
# one axis, which is symmetric and roughly logarithmic about zero (linear within
# +-1, logarithmic outside), as in the bottom panel of the comb figure.
for a in axes.flat:
    a.set_yscale("symlog", linthresh=1, linscale=0.6)
top = max(np.nanmax(np.asarray(line.get_ydata(), float)) for a in axes.flat for line in a.get_lines())
axes[0, 0].set_ylim(-5, 1.5 * top)
yt = [t for t in [-1, 0, 1, 10, 100] if t < 1.5 * top]
axes[0, 0].set_yticks(yt)
axes[0, 0].set_yticklabels([f"${t:g}$" for t in yt])
axes[0, 0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
# Two legend rows, T (blue) above |z| (orange).  Each n is plotted as a T curve
# then a |z| curve, and the legend fills column by column, so the handles are
# already in the right order.
handles, labels = axes[0, 0].get_legend_handles_labels()
labels[0] = r"$T_{\cal W}$: exact"
labels[1] = Z_NAME + ": exact"
fig.legend(handles, labels, frameon=False, loc="outside lower center", ncol=len(handles) // 2)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = args[0] if args else ("toy_drift_windows_sliding.pdf" if SLIDING else "toy_drift_windows.pdf")
fig.savefig(out, dpi=200)
print("wrote", out)
