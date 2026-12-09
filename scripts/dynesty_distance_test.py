"""
Distance-based tests of chain-based replacement, computed after the run from
a dynesty result.

Requires a static or dynamic dynesty run made with a dynesty version that
records, for each MCMC chain, its start point and the iteration whose live
set the start point was drawn from (proposal_stats['u_start'] and
proposal_stats['it_start']; branch store-mcmc-start).  Nothing else beyond
the standard results is needed: the live set at every iteration is rebuilt
from samples_id (the live-point slot of each sample).

Conventions follow scripts/toy_nested_sampling.py and Algorithm 1 of the
paper.  At the iteration where the chain was started:
  * survivors: the N - 1 live points left after the dead point is removed;
  * theta_j:   the survivor the chain started from;
  * controls:  the N - 2 survivors other than theta_j;
  * phi:       the point the chain returned (the replacement inserted into
               the live set).
With queue_size > 1 a chain can be inserted a few iterations after it was
started; the distance statistics use the live set at the start of the chain,
the likelihood insertion index uses the survivors at insertion.

Dynamic runs.  Each batch is its own nested sampling run with its own live
points, so the live sets are rebuilt batch by batch (samples_batch), with N
the number of live points of that batch.  A batch after the first starts
from live points made by MCMC chains started from earlier samples, not from
the batch's own live set; those chains are not tested.  With queue_size > 1
a few of them can be left over in the queue and inserted in the first
iterations of the batch: these are recognised because their start point is
not in the batch's live set, and are counted as "skipped".

Distances are Euclidean in the unit cube (samples_u) after scaling each
coordinate by its standard deviation over {theta_j} u controls u {phi}.
Periodic parameters are not wrapped.

The distance insertion index is the global (all-pairs) index of the paper:
the number of pairs of points of {theta_j} u controls u {phi}, other than
(theta_j, phi), that are closer together than theta_j and phi.  Under the
null hypothesis it is uniform on {0, ..., N(N-1)/2 - 1}.  It is computed from
all the controls, without splitting them into a proposal set and a test set.

Usage:
    python scripts/dynesty_distance_test.py RESULTS.pkl [--json OUT.json]
    python scripts/dynesty_distance_test.py --self-check
RESULTS.pkl is a pickled dynesty Results object, e.g. written with
pickle.dump(sampler.results, f).  (Checkpoint files are not accepted: they
also store the likelihood, which needs the user's own code to unpickle.)
Only load files you trust: unpickling runs code.
--self-check runs dynesty (a static and a dynamic run), records the live set
while it runs, and checks that the reconstruction from the results
reproduces every per-iteration input and statistic exactly.
"""

import argparse
import json
import pickle

import numpy as np
from scipy import stats
from scipy.spatial.distance import pdist

BANK_PERMS = 1000   # relabellings used to calibrate the multi-scale test
SEED = 0            # seed for the relabellings and the KS jitter


# ------------------------------------------------------ per-iteration scores
def centred(scores):
    """scores[-1] is phi; returns centred score c and null variance v."""
    mean = scores.mean()
    return scores[-1] - mean, ((scores - mean) ** 2).mean()


def bank_scores(dist, h_med):
    """Gaussian scores with bandwidths equal to the distance from theta_j to
    its r-th nearest point of S (r = 1, 2, 4, ... up to half of S) and to
    h_med.  Returns an array of shape (n_bandwidths, len(dist))."""
    ds = np.sort(dist)
    ranks, r = [], 1
    while r <= len(dist) / 2:
        ranks.append(r)
        r *= 2
    hs = [ds[r - 1] for r in ranks] + [h_med]
    return np.array([np.exp(-0.5 * (dist / h) ** 2) if h > 0
                     else (dist == 0).astype(float) for h in hs])


def iteration_scores(theta_j, controls, phi, survivor_logl, logl_phi):
    """All per-iteration quantities of Algorithm 1 for one chain."""
    group = np.vstack([theta_j, controls, phi])           # theta_j, S
    sd = group.std(axis=0)
    dist = np.linalg.norm((group[1:] - theta_j) / sd, axis=1)  # controls, phi
    # Global distance insertion index: rank of |theta_j - phi| among the
    # distances of all other pairs of the N points (same scaling).
    pairs = pdist(group / sd)
    d_jphi = pairs[len(group) - 2]   # condensed index of the pair (0, N - 1)
    out = dict(
        moved=bool(np.any(phi != theta_j)),
        duplicate=bool(np.any(dist[:-1] == 0)),
        dist_rank=int((pairs < d_jphi).sum()),
        like_rank=int((survivor_logl < logl_phi).sum()),
    )
    if out["moved"] and not out["duplicate"]:
        out["c_log"], out["v_log"] = centred(-np.log(dist))
    else:
        out["c_log"], out["v_log"] = np.nan, np.nan
    h = np.median(pairs)
    out["c_rbf"], out["v_rbf"] = centred(np.exp(-0.5 * (dist / h) ** 2))
    out["bank"] = bank_scores(dist, h)
    return out


# ----------------------------------------------------- rebuild the live sets
def batch_indices(res):
    """(batch, N, sample indices of the batch in order) for each batch.  A
    static run is a single batch."""
    keys = res.keys()
    if "samples_batch" not in keys:
        return [(0, int(res["nlive"]), np.arange(len(res["samples_id"])))]
    batch = np.asarray(res["samples_batch"])
    nlive = np.asarray(res["batch_nlive"])
    return [(int(b), int(nlive[b]), np.nonzero(batch == b)[0])
            for b in np.unique(batch)]


def chain_inputs(res):
    """The inputs of iteration_scores for every tested chain, in order of
    insertion within each batch, and the points returned by the chains that
    were skipped because they started from a batch's seed points (dynamic
    runs only)."""
    ids_all = np.asarray(res["samples_id"])
    u_all = np.asarray(res["samples_u"])
    logl_all = np.asarray(res["logl"])
    inputs, skipped = [], []
    for b, nlive, sel in batch_indices(res):
        ids, u, logl = ids_all[sel], u_all[sel], logl_all[sel]
        n_samples = len(sel)
        n_dead = n_samples - nlive
        if len(np.unique(ids)) != nlive or n_dead < 0:
            raise RuntimeError(f"batch {b}: cannot identify {nlive} "
                               "live-point slots")

        # Successor of each sample in its live-point slot: the point that
        # replaced it.  The final live points have no successor.
        successor = np.full(n_samples, -1)
        last = {}
        for k in range(n_samples - 1, -1, -1):
            successor[k] = last.get(ids[k], -1)
            last[ids[k]] = k
        # live[k]: batch-local indices of the live set just before sample k
        # dies, i.e. at iteration k + 1 of the batch (the numbering of
        # it_start).
        occupant = dict(last)
        live = []
        for k in range(n_dead):
            live.append(np.array(sorted(occupant.values())))
            occupant[ids[k]] = successor[k]

        for k in range(n_dead):
            ps = res["proposal_stats"][sel[k]]
            if ps is None or "u_start" not in ps:
                continue      # unit-cube phase, or uniform sampling
            it_start = int(ps["it_start"])
            start_set = live[it_start - 1]
            survivors = start_set[start_set != it_start - 1]
            match = survivors[np.all(u[survivors] == ps["u_start"], axis=1)]
            if len(match) == 0:
                if b > 0 and it_start == 1:
                    # started from the batch's seed points
                    skipped.append(u[successor[k]])
                    continue
                raise RuntimeError(f"batch {b}: start point of chain {k} is "
                                   f"not in the live set of iteration "
                                   f"{it_start}")
            j = match[0]
            phi = successor[k]
            insert_survivors = live[k][live[k] != k]
            inputs.append(dict(
                batch=b, nlive=nlive, k=int(sel[k]), it_start=it_start,
                theta_j=u[j], controls=u[survivors[survivors != j]],
                phi_u=u[phi], survivor_logl=logl[insert_survivors],
                logl_phi=logl[phi],
            ))
    return inputs, skipped


def per_iteration(res):
    inputs, skipped = chain_inputs(res)
    rows = []
    for inp in inputs:
        sc = iteration_scores(inp["theta_j"], inp["controls"], inp["phi_u"],
                              inp["survivor_logl"], inp["logl_phi"])
        sc.update(batch=inp["batch"], nlive=inp["nlive"], k=inp["k"],
                  it_start=inp["it_start"])
        rows.append(sc)
    return rows, len(skipped)


# ------------------------------------------------------------------ summary
def t_stat(c, v):
    c, v = np.asarray(c, float), np.asarray(v, float)
    ok = np.isfinite(c)
    return float(c[ok].sum() / np.sqrt(v[ok].sum())) if ok.any() else np.nan


def drift(c, nlive):
    """Window-averaged drift and its standard error; the factor
    (N - 1)/(N - 2) is applied per iteration, so N may vary."""
    c, nlive = np.asarray(c, float), np.asarray(nlive, float)
    ok = np.isfinite(c)
    fc = (nlive[ok] - 1) / (nlive[ok] - 2) * c[ok]
    return float(fc.mean()), float(fc.std(ddof=1) / np.sqrt(len(fc)))


def ks_uniform(ranks, n_values, rng):
    """KS test of jittered ranks; n_values may differ between ranks."""
    ranks = np.asarray(ranks)
    return float(stats.kstest((ranks + rng.uniform(size=ranks.size))
                              / np.asarray(n_values), "uniform").pvalue)


def bank_test(rows, rng):
    """max_b |T_b| over the bandwidth bank and its relabelling p-value.
    All rows must have the same N, so that the banks match."""
    K = len(rows[0]["bank"])
    c = np.zeros(K)
    v = np.zeros(K)
    c_perm = np.zeros((BANK_PERMS, K))
    for r in rows:
        kb = r["bank"]
        mean = kb.mean(axis=1)
        c += kb[:, -1] - mean
        v += ((kb - mean[:, None]) ** 2).mean(axis=1)
        c_perm += kb[:, rng.integers(0, kb.shape[1], BANK_PERMS)].T - mean
    t_max = np.abs(c / np.sqrt(v)).max()
    t_perm = np.abs(c_perm / np.sqrt(v)).max(axis=1)
    return float(t_max), float((1 + (t_perm >= t_max).sum()) / (BANK_PERMS + 1))


def group_summary(rows, rng, with_windows):
    col = {key: [r[key] for r in rows]
           for key in ["c_log", "v_log", "c_rbf", "v_rbf", "moved",
                       "duplicate", "dist_rank", "like_rank", "nlive"]}
    nlive = np.asarray(col["nlive"])
    d, d_err = drift(col["c_log"], nlive)
    out = dict(
        chains=len(rows),
        never_moved=int(len(rows) - sum(col["moved"])),
        duplicate_iterations=int(sum(col["duplicate"])),
        t_rbf=t_stat(col["c_rbf"], col["v_rbf"]),
        t_log=t_stat(col["c_log"], col["v_log"]),
        drift_log=d, drift_log_err=d_err, distance_ratio=float(np.exp(-d)),
        dist_rank_p=ks_uniform(col["dist_rank"], nlive * (nlive - 1) // 2,
                               rng),
        like_rank_p=ks_uniform(col["like_rank"], nlive, rng),
        bank_t_max=None, bank_p=None,
    )
    if len(np.unique(nlive)) == 1:
        out["bank_t_max"], out["bank_p"] = bank_test(rows, rng)
    if with_windows:
        window = int(nlive[0])
        windows = []
        for a in range(0, len(rows), window):
            b = min(a + window, len(rows))
            if b - a < window // 2:
                continue
            t_max, p = bank_test(rows[a:b], rng)
            windows.append(dict(
                first_sample=rows[a]["k"], last_sample=rows[b - 1]["k"],
                t_rbf=t_stat(col["c_rbf"][a:b], col["v_rbf"][a:b]),
                t_log=t_stat(col["c_log"][a:b], col["v_log"][a:b]),
                bank_t_max=t_max, bank_p=p,
                never_moved=int(b - a - sum(col["moved"][a:b])),
            ))
        out["windows"] = windows
        out["windows_failing_t_rbf"] = int(sum(abs(w["t_rbf"]) > 2.58
                                               for w in windows))
        out["windows_failing_bank"] = int(sum(w["bank_p"] < 0.01
                                              for w in windows))
    return out


def summarise(rows, skipped):
    """Whole-run statistics, and the full set (with windows) per batch."""
    rng = np.random.default_rng(SEED)
    summary = group_summary(rows, rng, with_windows=False)
    summary["skipped_seed_chains"] = skipped
    summary["batches"] = []
    for b in sorted({r["batch"] for r in rows}):
        sub = [r for r in rows if r["batch"] == b]
        s = group_summary(sub, rng, with_windows=True)
        s.update(batch=b, nlive=sub[0]["nlive"])
        summary["batches"].append(s)
    return summary


def _fmt(x, spec):
    return "-" if x is None else format(x, spec)


def print_summary(s):
    n_batches = len(s["batches"])
    print(f"chains tested            {s['chains']}"
          + (f" in {n_batches} batches" if n_batches > 1 else
             f" (N = {s['batches'][0]['nlive']})"))
    if s["skipped_seed_chains"]:
        print(f"chains skipped           {s['skipped_seed_chains']} "
              "(started from a batch's seed points)")
    print(f"chains that never moved  {s['never_moved']}")
    print(f"likelihood index KS p    {s['like_rank_p']:.3g}")
    print(f"distance index KS p      {s['dist_rank_p']:.3g}")
    print(f"T (Gaussian, whole run)  {s['t_rbf']:+.2f}")
    print(f"T (log, whole run)       {s['t_log']:+.2f}")
    print(f"log drift                {s['drift_log']:+.4f} +/- "
          f"{s['drift_log_err']:.4f}  (distance ratio {s['distance_ratio']:.3f})")
    if s["bank_p"] is not None:
        print(f"multi-scale max|T|, p    {s['bank_t_max']:.2f}, {s['bank_p']:.3g}")
    if n_batches == 1:
        b = s["batches"][0]
        print(f"windows with |T| > 2.58  {b['windows_failing_t_rbf']} of "
              f"{len(b['windows'])}")
        print(f"windows with bank p<0.01 {b['windows_failing_bank']} of "
              f"{len(b['windows'])}")
        return
    print()
    print("batch    N  chains  never  T_rbf  T_log  ratio  bank_p  "
          "dist_p  like_p  windows |T|>2.58  bank p<0.01")
    for b in s["batches"]:
        nw = len(b["windows"])
        print(f"{b['batch']:5d} {b['nlive']:4d} {b['chains']:7d} "
              f"{b['never_moved']:6d} {b['t_rbf']:+6.2f} {b['t_log']:+6.2f} "
              f"{b['distance_ratio']:6.3f} {_fmt(b['bank_p'], '7.3g')} "
              f"{b['dist_rank_p']:7.3g} {b['like_rank_p']:7.3g} "
              f"{b['windows_failing_t_rbf']:4d} of {nw:<4d}  "
              f"{b['windows_failing_bank']:4d} of {nw}")


def load_results(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------- self-check
def _logl(x):
    return -0.5 * np.sum(x ** 2)


def _prior(u):
    return 20 * u - 10


def self_check(dynamic, queue_size=4, nlive=200, ndim=3, seed=1):
    """Run dynesty while recording the true live sets, then check that the
    reconstruction from the results gives identical inputs and scores.
    Snapshots are keyed by the point each chain returned, which is unique."""
    import multiprocessing as mp
    import dynesty
    import dynesty.dynamicsampler as dynamicsampler
    from dynesty.sampler import Sampler

    launch, insert, from_seed = {}, {}, set()
    in_setup = [False]
    fill, new_point = Sampler._fill_queue, Sampler._new_point
    configure = dynamicsampler._configure_batch_sampler

    def recording_fill(self, loglstar):
        # live set when the chains are started; the dead point is still in it
        snapshot = (self.live_u.copy(), int(np.argmin(self.live_logl)))
        out = fill(self, loglstar)
        for ret in self.queue:
            launch[ret.u.tobytes()] = snapshot
            if in_setup[0]:
                from_seed.add(ret.u.tobytes())
        return out

    def recording_configure(*args, **kwargs):
        # chains started while a batch makes its initial live points start
        # from the batch's seed points
        in_setup[0] = True
        try:
            return configure(*args, **kwargs)
        finally:
            in_setup[0] = False

    def recording_new_point(self, loglstar):
        before_logl = self.live_logl.copy()
        out = new_point(self, loglstar)
        insert[out[0].tobytes()] = dict(
            live_logl=before_logl, worst=int(np.argmin(before_logl)),
            u=out[0], logl=float(out[2]), stats=out[4])
        return out

    Sampler._fill_queue, Sampler._new_point = recording_fill, recording_new_point
    dynamicsampler._configure_batch_sampler = recording_configure
    try:
        with mp.Pool(queue_size) as pool:
            kwargs = dict(sample="rwalk", pool=pool, queue_size=queue_size,
                          rstate=np.random.default_rng(seed))
            if dynamic:
                sampler = dynesty.DynamicNestedSampler(_logl, _prior, ndim,
                                                       **kwargs)
                # a batch size that is not a multiple of queue_size leaves
                # chains started from the seed points in the queue, which
                # exercises the skipping of those chains
                sampler.run_nested(nlive_init=nlive,
                                   nlive_batch=nlive // 2 - 1,
                                   maxbatch=3, print_progress=False)
            else:
                sampler = dynesty.NestedSampler(_logl, _prior, ndim,
                                                nlive=nlive, **kwargs)
                sampler.run_nested(print_progress=False)
    finally:
        Sampler._fill_queue, Sampler._new_point = fill, new_point
        dynamicsampler._configure_batch_sampler = configure
    res = sampler.results

    inputs, skipped = chain_inputs(res)
    for inp in inputs:
        key = inp["phi_u"].tobytes()
        rec = insert[key]
        live_u, worst = launch[key]
        survivors = np.delete(live_u, worst, axis=0)
        # drop one copy of the start point (an earlier chain that never
        # moved can leave a duplicate of it among the controls)
        first = np.argmax(np.all(survivors == rec["stats"]["u_start"], axis=1))
        theta_j = survivors[first]
        controls = np.delete(survivors, first, axis=0)
        insert_logl = np.delete(rec["live_logl"], rec["worst"])
        # identical inputs (controls compared as sets of rows)
        assert np.array_equal(theta_j, inp["theta_j"])
        assert np.array_equal(rec["u"], inp["phi_u"])
        assert np.array_equal(np.unique(controls, axis=0),
                              np.unique(inp["controls"], axis=0))
        assert np.array_equal(np.sort(insert_logl),
                              np.sort(inp["survivor_logl"]))
        # identical scores; controls in the same order, so this is exact
        truth = iteration_scores(theta_j, inp["controls"], rec["u"],
                                 insert_logl, rec["logl"])
        rebuilt = iteration_scores(inp["theta_j"], inp["controls"],
                                   inp["phi_u"], inp["survivor_logl"],
                                   inp["logl_phi"])
        for key in truth:
            assert np.array_equal(truth[key], rebuilt[key], equal_nan=True), key
    # every recorded chain is either tested or skipped, and the skipped
    # chains are exactly the seed chains that were inserted in the run
    tested = {inp["phi_u"].tobytes() for inp in inputs}
    assert not tested & from_seed
    recorded = [k for k, ps in enumerate(res["proposal_stats"])
                if ps is not None and "u_start" in ps]
    assert len(inputs) + len(skipped) == len(recorded)
    assert all(phi.tobytes() in from_seed for phi in skipped)
    print(f"self-check passed ({'dynamic' if dynamic else 'static'}, "
          f"queue_size={queue_size}): {len(inputs)} chains reproduced "
          f"exactly, {len(skipped)} skipped seed chains (all confirmed to "
          f"start from seed points)")
    return res


# ---------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="?", help="pickled dynesty results")
    parser.add_argument("--json", help="write the summary to this file")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        runs = [("static", self_check(dynamic=False)),
                ("dynamic", self_check(dynamic=True))]
    elif args.results:
        runs = [(args.results, load_results(args.results))]
    else:
        parser.error("give a results file or --self-check")

    summaries = {}
    for label, res in runs:
        rows, skipped = per_iteration(res)
        if not rows:
            raise SystemExit("no chains with a recorded start point: was the "
                             "run made with an MCMC sampler on the "
                             "store-mcmc-start branch?")
        summaries[label] = summarise(rows, skipped)
        print(f"\n=== {label}")
        print_summary(summaries[label])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summaries if len(summaries) > 1
                      else summaries[runs[0][0]], f, indent=1)


if __name__ == "__main__":
    main()
