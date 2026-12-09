"""
Nested sampling on a comb of M identical modes, with a positive kernel that
mixes perfectly between modes but poorly within them.

Prior: uniform on the circle theta in [0, 1) (circumference one, distances
chordal).  Likelihood: L = exp(KAPPA cos(2 pi M theta)), so the true evidence
is I_0(KAPPA) for every M.  Write theta = (m + psi) / M with mode m and phase
psi in [-1/2, 1/2); the constrained prior is uniform on |psi| < a in every mode.

Kernel: n steps of a Gaussian random walk in psi with standard deviation
SIG * a, reflected at +-a (the method-of-images Neumann heat kernel, which is
reversible, positive at every n, and always moves), followed by a move to a
uniformly random mode (a projection, so positive).  The two parts commute, so
the kernel is positive and Proposition 1 applies.  For M = 1 the kernel is just
the sticky walk; for M > 1 the within-mode dynamics, and hence the damage to
the evidence, are identical, but the dependence lives at the scale 1/M.

The "exact" sampler draws psi uniformly from (-a, a) instead of walking.

Per run we record the log-evidence error and, over the whole run:
  * T for the Gaussian score with bandwidth = median pairwise distance over
    {theta_j} u S (as in the toy runs),
  * the multi-scale test: max |T| over Gaussian scores with bandwidths equal to
    the distance from theta_j to its r-th nearest point of S, r = 1, 2, 4, ...,
    and the median pairwise distance, with its p-value from relabelling which point of
    S is the new point (Lemma 1),
  * T for the log score,
  * KS p-values of the likelihood insertion index and of the global distance
    insertion index (the rank of the start-to-new distance among the distances
    of all other pairs of {theta_j} u S, uniform on {0, ..., N(N-1)/2 - 1}
    under H0),
  * the number of iterations in which the chain never moved.

Usage:
    python scripts/comb_nested_sampling.py            # all cases
    python scripts/comb_nested_sampling.py --quick    # smoke test
Writes results/comb_runs.json and comb_table.tex.
"""
import argparse
import json
import os

import numpy as np
from scipy import stats
from scipy.special import i0e, logsumexp

KAPPA = 50.0
N_LIVE = 100
N_ITER = 8 * N_LIVE
RUNS = 400
N_STEPS = 2
SIG = 0.05
N_PERM = 500
LOGZ_TRUE = np.log(i0e(KAPPA)) + KAPPA
CASES = [("exact", 1), ("exact", 20), ("exact", 100),
         ("sticky", 1), ("sticky", 4), ("sticky", 20), ("sticky", 100)]


def chord(dtheta):
    """Chordal distance on a circle of circumference one."""
    return np.abs(np.sin(np.pi * dtheta)) / np.pi


def bank_ranks(n_compared):
    """Neighbour ranks r = 1, 2, 4, ... up to half the compared set."""
    ranks, r = [], 1
    while r <= n_compared / 2:
        ranks.append(r)
        r *= 2
    return ranks


def gaussian(d, h):
    """Gaussian score with bandwidth h (shape broadcastable to d); a zero
    bandwidth scores 1 at zero distance and 0 elsewhere."""
    safe = np.where(h > 0, h, 1.0)
    return np.where(h > 0, np.exp(-0.5 * (d / safe) ** 2), (d == 0).astype(float))


def median_pairwise(x):
    """Median chordal distance over distinct pairs within each row of x."""
    iu = np.triu_indices(x.shape[1], 1)
    return np.median(chord(x[:, iu[0]] - x[:, iu[1]]), 1)[:, None]


def reflect(y, a):
    """Fold y into [-a, a] by reflection at the boundaries."""
    t = (y + a) % (4 * a)
    return np.where(t < 2 * a, t - a, 3 * a - t)


def ks_uniform(ranks, n_values, rng):
    return stats.kstest((ranks + rng.uniform(size=ranks.size)) / n_values, "uniform").pvalue


def run_case(kind, M, seed, runs):
    rng = np.random.default_rng([seed, M, kind == "exact"])
    rng_perm = np.random.default_rng([seed, M, kind == "exact", 99])
    iu = np.triu_indices(N_LIVE, 1)
    target = (iu[0] == 0) & (iu[1] == N_LIVE - 1)     # the pair (theta_j, phi)
    pair_i0, pair_i1 = iu[0][~target], iu[1][~target]
    R, N = runs, N_LIVE
    rows = np.arange(R)
    ranks = bank_ranks(N - 1)
    K = len(ranks) + 1
    live = rng.random((R, N))
    log_w = []
    log_x_prev = 0.0
    c_med, v_med = np.zeros(R), np.zeros(R)
    c_log, v_log = np.zeros(R), np.zeros(R)
    c_bank, v_bank = np.zeros((K, R)), np.zeros((K, R))
    c_perm = np.zeros((K, R, N_PERM))
    like_rank, dist_rank = [], []
    never_moved = np.zeros(R, int)
    for it in range(N_ITER):
        psi_all = (M * live + 0.5) % 1 - 0.5
        ll = KAPPA * np.cos(2 * np.pi * psi_all)
        dead = np.argmin(ll, 1)
        a = np.abs(psi_all[rows, dead])
        log_x = -(it + 1) / N
        log_w.append(ll[rows, dead] + np.log(np.exp(log_x_prev) - np.exp(log_x)))
        log_x_prev = log_x
        keep = np.ones((R, N), bool)
        keep[rows, dead] = False
        surv = live[keep].reshape(R, N - 1)
        j = rng.integers(0, N - 1, R)
        theta_j = surv[rows, j]
        keep = np.ones((R, N - 1), bool)
        keep[rows, j] = False
        controls = surv[keep].reshape(R, N - 2)

        psi = (M * theta_j + 0.5) % 1 - 0.5
        if kind == "exact":
            psi = a * (2 * rng.random(R) - 1)
        else:
            for _ in range(N_STEPS):
                psi = reflect(psi + SIG * a * rng.standard_normal(R), a)
        phi = ((rng.integers(0, M, R) + psi) / M) % 1

        S = np.concatenate([controls, phi[:, None]], 1)
        d = chord(S - theta_j[:, None])
        moved = d[:, -1] > 0
        never_moved += ~moved

        # Gaussian score with the median pairwise bandwidth over {theta_j} u S
        h_med = median_pairwise(np.concatenate([theta_j[:, None], S], 1))
        k = gaussian(d, h_med)
        c_med += k[:, -1] - k.mean(1)
        v_med += k.var(1)

        # multi-scale bank: r-th nearest distances and the median
        ds = np.sort(d, 1)
        hs = [ds[:, r - 1:r] for r in ranks] + [h_med]
        pick = rng_perm.integers(0, N - 1, (R, N_PERM))
        for i, h in enumerate(hs):
            k = gaussian(d, h)
            m = k.mean(1)
            c_bank[i] += k[:, -1] - m
            v_bank[i] += k.var(1)
            c_perm[i] += np.take_along_axis(k, pick, 1) - m[:, None]

        # log score, iterations in which the chain moved
        kl = -np.log(np.where(d > 0, d, 1.0))
        c_log += np.where(moved, kl[:, -1] - kl.mean(1), 0.0)
        v_log += np.where(moved, kl.var(1), 0.0)

        # insertion indices
        psi_s = (M * surv + 0.5) % 1 - 0.5
        like_rank.append((np.abs(psi_s) > np.abs(psi)[:, None]).sum(1))
        P = np.concatenate([theta_j[:, None], S], 1)       # theta_j first, phi last
        dist_rank.append((chord(P[:, pair_i0] - P[:, pair_i1]) < d[:, -1:]).sum(1))

        live = np.concatenate([surv, phi[:, None]], 1)

    psi_all = (M * live + 0.5) % 1 - 0.5
    ll = KAPPA * np.cos(2 * np.pi * psi_all)
    log_z = logsumexp(np.concatenate([np.array(log_w).T, ll + log_x_prev - np.log(N)], 1), axis=1)

    t_bank = c_bank / np.sqrt(v_bank)
    t_max = np.abs(t_bank).max(0)
    t_perm_max = np.abs(c_perm / np.sqrt(v_bank)[..., None]).max(0)       # R x N_PERM
    p_bank = (1 + (t_perm_max >= t_max[:, None]).sum(1)) / (N_PERM + 1)

    prng = np.random.default_rng(0)
    like_rank, dist_rank = np.array(like_rank).T, np.array(dist_rank).T
    return dict(
        kind=kind, M=M, runs=R,
        dlogz=(log_z - LOGZ_TRUE).tolist(),
        t_median=(c_med / np.sqrt(v_med)).tolist(),
        t_log=(c_log / np.sqrt(v_log)).tolist(),
        t_bank_max=t_max.tolist(),
        p_bank=p_bank.tolist(),
        like_p=[ks_uniform(r, N, prng) for r in like_rank],
        dist_p=[ks_uniform(r, N * (N - 1) // 2, prng) for r in dist_rank],
        never_moved=never_moved.tolist(),
    )


def write_table(results, path):
    Z = 2.576
    rows = []
    for r in results:
        dz = np.array(r["dlogz"])
        frac = lambda x: f"{np.mean(x):.2f}"
        label = "exact" if r["kind"] == "exact" else "sticky"
        rows.append(
            f"        {label} & {r['M']} & ${np.round(dz.mean(), 2) + 0.0:+.2f} \\pm {dz.std(ddof=1) / np.sqrt(len(dz)):.2f}$ & "
            f"{dz.std(ddof=1):.2f} & "
            f"{frac(np.abs(r['t_median']) > Z)} & {frac(np.array(r['p_bank']) < 0.01)} & "
            f"{frac(np.abs(r['t_log']) > Z)} & {frac(np.array(r['like_p']) < 0.01)} & "
            f"{frac(np.array(r['dist_p']) < 0.01)} & {frac(np.array(r['never_moved']) > 0)} \\\\")
    n_runs = results[0]["runs"]
    table = r"""\begin{table*}
    \centering
    \caption{Nested sampling on a comb of $M$ identical modes ($N = """ + str(N_LIVE) + r"""$, """ + str(n_runs) + r""" runs per row). ``Sticky'' is a positive kernel that moves to a uniformly random mode but takes """ + {1: "one", 2: "two", 4: "four"}.get(N_STEPS, str(N_STEPS)) + r""" short reflected random-walk steps within the mode; ``exact'' draws a fresh point within the mode. $\delta \ln {\cal Z}$ is the mean error in the log evidence with its standard error, and ``sd'' is its standard deviation over runs. The remaining columns give the fraction of runs that fail each test at the $p < 0.01$ level over the whole run: the Gaussian score with the median bandwidth, the multi-scale test of Section~\ref{sec:multi-scale}, the log score, the likelihood and distance insertion index tests, and the count of chains that never moved.}
    \label{tab:comb}
    \begin{tabular}{lrrrrrrrrr}
        \hline
        & & & & \multicolumn{6}{c}{Fraction of runs with $p < 0.01$} \\
        Sampler & $M$ & $\delta \ln {\cal Z}$ & sd & Gaussian & Multi-scale & Log & Likelihood & Distance & Never moved \\
        \hline
""" + "\n".join(rows) + r"""
        \hline
    \end{tabular}
\end{table*}
"""
    with open(path, "w") as f:
        f.write(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    runs = 20 if args.quick else RUNS
    results = []
    for i, (kind, M) in enumerate(CASES):
        r = run_case(kind, M, seed=i, runs=runs)
        results.append(r)
        dz = np.array(r["dlogz"])
        print(f"{kind:6s} M={M:3d}  dlnZ={dz.mean():+.3f}±{dz.std(ddof=1) / np.sqrt(len(dz)):.3f} "
              f"sd={dz.std(ddof=1):.3f}  fail: median-G={np.mean(np.abs(r['t_median']) > 2.576):.2f} "
              f"bank={np.mean(np.array(r['p_bank']) < 0.01):.2f} log={np.mean(np.abs(r['t_log']) > 2.576):.2f} "
              f"like={np.mean(np.array(r['like_p']) < 0.01):.2f} dist={np.mean(np.array(r['dist_p']) < 0.01):.2f} "
              f"never-moved={np.mean(np.array(r['never_moved']) > 0):.2f}", flush=True)
    if not args.quick:
        os.makedirs("results", exist_ok=True)
        with open("results/comb_runs.json", "w") as f:
            json.dump(results, f)
        write_table(results, "comb_table.tex")
        print("wrote results/comb_runs.json and comb_table.tex")
