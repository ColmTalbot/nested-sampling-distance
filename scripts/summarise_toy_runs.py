"""Aggregate results/toy_runs.json by target, proposal and chain length.

Prints a plain-text summary and writes the LaTeX table toy_runs_table.tex.
"""
import json
from collections import defaultdict

import numpy as np

R = json.load(open("results/toy_runs.json"))
groups = defaultdict(list)
for r in R:
    groups[(r["target"], r["proposal"], r["n_steps"])].append(r)

TARGETS = ["unimodal", "correlated", "bimodal"]
NAMES = {"unimodal": "Unimodal", "correlated": "Correlated", "bimodal": "Bimodal"}
PROP_NAMES = {"exact": "exact", "rwm": "RW", "de": "DE"}
CONFIGS = [("exact", 0)] + [(p, n) for p in ["rwm", "de"] for n in [2, 8, 32, 128]]


def clean(x, digits):
    """Round, and avoid printing -0.0."""
    return np.round(x, digits) + 0.0


print("target     prop    n   iters  dlogZ mean±sd  quoted  T_log med  maxwin med  T>3  drift med  "
      "repeats%  like<.01  RJDgm  modefrac")
for target in TARGETS:
    for prop, n in CONFIGS:
        rs = groups[(target, prop, n)]
        dz = np.array([r["log_z"] for r in rs])
        print(f"{target:<10s} {prop:<5s} {n:>3d} {np.mean([r['iterations'] for r in rs]):7.0f}  "
              f"{dz.mean():+.3f}±{dz.std(ddof=1):.3f}  {np.mean([r['log_z_err'] for r in rs]):.3f}  "
              f"{np.median([r['t_log'] for r in rs]):+8.1f}  {np.median([r['t_log_max_window'] for r in rs]):+8.1f}  "
              f"{sum(r['t_log'] > 3 for r in rs)}/{len(rs)}  {np.median([r['drift_log'] for r in rs]):+.4f}  "
              f"{100 * np.mean([r['repeats'] / r['iterations'] for r in rs]):6.1f}  "
              f"{sum(r['like_p'] < 0.01 for r in rs)}/{len(rs)}    "
              f"{np.mean([r['rjd_geo_mean'] for r in rs]):.2f}  "
              f"{np.mean([r['mode_fraction'] for r in rs]):.2f}±{np.std([r['mode_fraction'] for r in rs], ddof=1):.2f}")

# ------------------------------------------------------------- LaTeX table
# New material is marked red until reviewed; set RED = "" to remove the colour.
RED = ""
Z_CRIT = 2.576  # two-sided p < 0.01, matching the p < 0.01 used for the KS tests
rows = []
for target in TARGETS:
    for i, (prop, n) in enumerate(CONFIGS):
        rs = groups[(target, prop, n)]
        dz = np.array([r["log_z"] for r in rs])
        rep = 100 * np.mean([r["repeats"] / r["iterations"] for r in rs])
        label = NAMES[target] if i == 0 else ""
        n_label = "--" if n == 0 else f"{n}"
        rows.append(
            f"        {label} & {PROP_NAMES[prop]} & {n_label} & {rep:.1f} & "
            f"${clean(np.median([r['drift_log'] for r in rs]), 3):+.3f} \\pm {np.median([r['drift_log_err'] for r in rs]):.3f}$ & "
            f"${np.median([r['t_rbf'] for r in rs]):+.1f}$ & "
            f"{sum(abs(r['t_rbf']) > Z_CRIT for r in rs)}/{len(rs)} & "
            f"{RED}{{{sum(r['bank_p'] < 0.01 for r in rs)}/{len(rs)}}} & "
            f"{sum(r['like_p'] < 0.01 for r in rs)}/{len(rs)} & {sum(r['dist_rank_p'] < 0.01 for r in rs)}/{len(rs)} & "
            f"{np.mean([r['rjd_geo_mean'] for r in rs]):.2f} & {np.mean([r['rjd_frac_gt1'] for r in rs]):.2f} & "
            f"${clean(dz.mean(), 2):+.2f} \\pm {dz.std(ddof=1):.2f}$ & {np.mean([r['log_z_err'] for r in rs]):.2f} \\\\")
    rows.append("        \\hline")

table = r"""\begin{table*}
    \centering
    \caption{Full nested sampling runs on the toy targets ($N = 250$, $D = 5$, eight runs per row). ``RW'' is the Gaussian random walk and ``DE'' the differential-evolution proposal, each run for $n$ steps; ``exact'' replaces each point with an independent draw from the constrained prior. ``Repeats'' is the percentage of iterations in which the chain never moved, each of which is an outright failure. $\hat{\Delta}_{\log} \pm \hat{\sigma}$ is the drift estimate and its standard error for the log score over the iterations in which the chain moved (median over runs). $T_{\rm G}$ is the whole-run test statistic for the Gaussian score, which includes every iteration (median over runs). The next """ + (RED + "{four}" if RED else "four") + r""" columns count the runs that fail at the $p < 0.01$ level: the two-sided test on $T_{\rm G}$ ($|T_{\rm G}| > 2.58$), """ + RED + r"""{the multi-scale test of Section~\ref{sec:multi-scale},} the likelihood insertion index test of \citet{Fowlie2020}, and the distance insertion index test, each over the whole run. ``RJD'' gives the two summaries of the relative jump distance of \citet{Buchner2024}, averaged over runs: the geometric mean over iterations in which the chain moved, and the fraction of all iterations with RJD $> 1$; \citet{Buchner2024} associate trustworthy runs with values above 1.1 and 0.7 respectively. $\delta \ln {\cal Z}$ is the mean and standard deviation over runs of the error in the log evidence (the true value is zero), and $\sigma_{\ln {\cal Z}}$ is the mean quoted uncertainty.}
    \label{tab:toy-runs}
    \footnotesize
    \setlength{\tabcolsep}{3pt}
    \begin{tabular}{lllrrrrrrrrrrr}
        \hline
        & & & & & & \multicolumn{4}{c}{Runs with $p < 0.01$} & \multicolumn{2}{c}{RJD} & & \\
        Target & Proposal & $n$ & Repeats (\%) & $\hat{\Delta}_{\log} \pm \hat{\sigma}$ & $T_{\rm G}$ & Gaussian & """ + RED + r"""{Multi-scale} & Likelihood & Distance & mean & $> 1$ & $\delta \ln {\cal Z}$ & $\sigma_{\ln {\cal Z}}$ \\
        \hline
""" + "\n".join(rows) + r"""
    \end{tabular}
\end{table*}
"""
with open("toy_runs_table.tex", "w") as f:
    f.write(table)
print("wrote toy_runs_table.tex")
