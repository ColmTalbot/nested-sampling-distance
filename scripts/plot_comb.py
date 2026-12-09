"""Plot the fraction of comb runs flagged by each test as a function of M.

Reads the per-case .npz files in results/comb_sweep (written by comb_sweep.py);
runs nothing.
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines
import matplotlib.patches
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style  # noqa: E402
from scipy import stats

cases = [dict(np.load(f)) for f in sorted(glob.glob("results/comb_sweep/*.npz"))]
sticky = sorted((c for c in cases if str(c["kind"]) == "sticky"), key=lambda c: int(c["M"]))
exact = [c for c in cases if str(c["kind"]) == "exact"]
Ms = np.array([int(c["M"]) for c in sticky])
Z = 2.576

# Same failure rules as the comb table.
TESTS = [
    ("Multi-scale", lambda r: r["p_bank"] < 0.01, "o"),
    ("Log score", lambda r: np.abs(r["t_log"]) > Z, "s"),
    ("Distance index", lambda r: r["dist_p"] < 0.01, "D"),
    ("Gaussian (median bandwidth)", lambda r: np.abs(r["t_median"]) > Z, "^"),
    ("Likelihood index", lambda r: r["like_p"] < 0.01, "v"),
]
# Validated categorical slots 1-5, in fixed order; markers give a second channel.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
})
paper_style.use_paper_fonts()
# Tests are distinguished by line style; "--markers" adds marker shapes instead.
NO_MARKERS = "--markers" not in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
DASHES = ["-", (0, (5, 1.5)), (0, (1, 1.2)), (0, (5, 1.5, 1, 1.5)), (0, (2.5, 1.5))]

fig, (ax, ax_z) = plt.subplots(2, 1, figsize=(3.3, 4.4), sharex=True, constrained_layout=True,
                               gridspec_kw=dict(height_ratios=[2.3, 1.3]))

# Logit axis: resolves fractions near 0 and 1.  A fraction of 0 or 1 is drawn at
# 1/(2n) or 1 - 1/(2n), the floor and ceiling of the axis.
n_runs = int(sticky[0]["runs"])
lo, hi = 1 / (2 * n_runs), 1 - 1 / (2 * n_runs)
exact_max = max(np.mean(f(r)) for r in exact for _, f, _ in TESTS)

# Central 95 per cent range of the flagged fraction for a perfect sampler (rate 0.01).
band = stats.binom.ppf([0.025, 0.975], n_runs, 0.01) / n_runs
ax.axhspan(*band, color=GRID, lw=0, zorder=0)
ax.text(1.0, band[0] * 0.92, "perfect sampler", color=MUTED, fontsize=7, va="top")

for (label, fail, marker), color, dash in zip(TESTS, COLORS, DASHES):
    frac = np.clip([np.mean(fail(r)) for r in sticky], lo, hi)
    if NO_MARKERS:
        ax.plot(Ms, frac, color=color, lw=1.2, ls=dash, label=label, zorder=3)
    else:
        ax.plot(Ms, frac, color=color, lw=1.2, marker=marker, ms=2.5,
                mec="white", mew=0.3, label=label, zorder=3)

ax.set_xscale("log")
ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000) if t <= Ms.max() * 1.1]
ax.set_xticks(ticks)
ax.set_xticklabels([f"${t}$" for t in ticks])
ax.minorticks_off()
ax.set_xlim(0.85, Ms.max() * 1.18)
ax.set_yscale("logit")
ax.set_ylim(lo * 0.8, 1 - (1 - hi) * 0.8)
yt = [lo, 0.01, 0.1, 0.5, 0.9, 0.99, hi]
ax.set_yticks(yt)
ax.set_yticklabels(["$0$"] + [f"${t:g}$" for t in yt[1:-1]] + ["$1$"])
ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_ylabel("Fraction of runs flagged ($p < 0.01$)")

# Evidence panel: distribution over runs of the error in ln Z (truth = 0) for each
# sampler: median, mean, and the 5th and 95th percentiles (central 90 per cent).
exact_s = sorted(exact, key=lambda c: int(c["M"]))
ax_z.axhline(0, color=MUTED, lw=0.6, zorder=1)
# Sticky kernel in categorical slot 7 (unused by the tests); exact reference in neutral grey.
STICKY, EXACT = "#6a4ce2", "#6b6a64"
MEAN_LS, RANGE_LS = (0, (3, 1.5)), (0, (1, 1.2))
for runs_, color in [(sticky, STICKY), (exact_s, EXACT)]:
    m = np.array([int(r["M"]) for r in runs_])
    q = np.array([np.percentile(r["dlogz"], [5, 50, 95]) for r in runs_])
    ax_z.plot(m, q[:, 1], color=color, lw=1.0, zorder=3)
    ax_z.plot(m, [np.mean(r["dlogz"]) for r in runs_], color=color, lw=1.0, ls=MEAN_LS, zorder=3)
    for k in (0, 2):
        ax_z.plot(m, q[:, k], color=color, lw=0.9, ls=RANGE_LS, zorder=2)
line = lambda c, ls="-": matplotlib.lines.Line2D([], [], color=c, lw=1.0, ls=ls)
z_handles = [line(STICKY), line(EXACT), line(INK), line(INK, MEAN_LS), line(INK, RANGE_LS)]
z_labels = ["sticky kernel", "exact sampler", "median", "mean", r"90\% range"]
ax_z.legend(z_handles, z_labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3,
            fontsize=7, handlelength=1.8, columnspacing=1.2, borderaxespad=0)
# Symmetric, roughly logarithmic axis about zero: linear within +-0.03, log outside.
ax_z.set_yscale("symlog", linthresh=0.03, linscale=0.5)
ax_z.set_ylim(-1.2, 1.2)
zt = [-1, -0.1, 0, 0.1, 1]
ax_z.set_yticks(zt)
ax_z.set_yticklabels([f"${t:g}$" for t in zt])
ax_z.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax_z.set_ylabel(r"$\ln {\cal Z} - \ln {\cal Z}_{\rm true}$")
ax_z.set_xlabel("Number of modes $M$")
fig.legend(frameon=False, loc="outside upper center", ncol=2, handlelength=2.5 if NO_MARKERS else 1.8,
           columnspacing=1.2)

out = ARGS[0] if ARGS else "comb_detection.pdf"
fig.savefig(out)
print("wrote", out)

# Plain-text summary for choosing the next batch of M.
print("M     " + "  ".join(f"{t[0][:10]:>10s}" for t in TESTS) + "   sd lnZ (sticky/exact)")
ex = {int(c["M"]): c for c in exact}
for r in sticky:
    M = int(r["M"])
    sd_e = f"{np.std(ex[M]['dlogz'], ddof=1):.2f}" if M in ex else "  --"
    print(f"{M:<5d} " + "  ".join(f"{np.mean(f(r)):10.2f}" for _, f, _ in TESTS)
          + f"   {np.std(r['dlogz'], ddof=1):.2f}/{sd_e}")
print("exact max false-positive rate:", round(exact_max, 3))
