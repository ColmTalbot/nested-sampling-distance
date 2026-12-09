"""Run the comb experiment for a list of M values, one compressed .npz per case.

Each case (sampler kind, M) is the same 400-run simulation as
comb_nested_sampling.run_case, stored as results/comb_sweep/<kind>_M<M>.npz
with one array per recorded quantity (one entry per run).  Existing files are
skipped, so the sweep can be extended a batch of M values at a time.

Usage:
    python scripts/comb_sweep.py 1 2 4 7 13 ...       # sticky and exact at each M
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import comb_nested_sampling as comb  # noqa: E402

OUT = "results/comb_sweep"
SEED = 1


def path(kind, M):
    return os.path.join(OUT, f"{kind}_M{M:04d}.npz")


def run(case):
    kind, M = case
    t0 = time.time()
    r = comb.run_case(kind, M, seed=SEED, runs=comb.RUNS)
    arrays = {k: np.asarray(v) for k, v in r.items() if isinstance(v, list)}
    np.savez_compressed(path(kind, M), M=M, kind=kind, runs=r["runs"], seed=SEED, **arrays)
    return kind, M, time.time() - t0


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    Ms = sorted({int(m) for m in sys.argv[1:]})
    cases = [(k, M) for M in Ms for k in ("sticky", "exact") if not os.path.exists(path(k, M))]
    print(f"{len(cases)} cases to run", flush=True)
    with ProcessPoolExecutor(max_workers=min(12, len(cases) or 1)) as ex:
        for kind, M, dt in ex.map(run, cases):
            print(f"{kind:6s} M={M:4d}  {dt:5.0f} s", flush=True)
