"""
Single-iteration checks of the distance-based nested-sampling diagnostics.

Abstraction of one nested-sampling replacement step:
    X   ~ pi                (start point of the MCMC, a random live point)
    Y   ~ K^n(X, .)         (new point returned by the chain)
    Z_l ~ pi, l = 1..N-2    (the other surviving live points, "controls")

Under the null hypothesis H0 (K^n(x, .) = pi for pi-a.e. x) the N-1 points
{Z_1, ..., Z_{N-2}, Y} are exchangeable given X.  For any score s(x, y) the
centred score
    c = s(X, Y) - mean_{y in {Z, Y}} s(X, y)
therefore has *exactly* zero conditional mean, with a conditional variance
that can be computed from the observed set.  This gives an exact
finite-N_live null for any kernel, which we pool over replicates into the
standardised statistic T (standard normal under H0).

Replicates where the chain returned its start point exactly (Y == X) are an
outright failure of H0; they are counted ("repeats") and excluded from the
log-score statistics (where they are infinite).  The bounded Gaussian score
includes every replicate.

Statistics reported for each case:
    log    : s = -log||x - y||: drift estimate Delta_hat +- standard error, and T
    rbf    : s = exp(-||x-y||^2 / 2h^2) (bounded characteristic kernel): T
    rank   : global distance insertion index, the rank of ||X - Y|| among the
             distances of all other pairs of {X, Z_1, ..., Z_{N-2}, Y}
             (uniform on {0, ..., N(N-1)/2 - 1} under H0): standardised mean
             and KS p-value of its full distribution (all replicates)
"""

import numpy as np
from scipy import stats

rng = np.random.default_rng(42)
N_LIVE = 100
N_CTRL = N_LIVE - 2
M = 20_000


# ---------------------------------------------------------------- utilities
def circle_embed(t):
    """Angle in units of turns -> point on unit-circumference circle in R^2."""
    r = 1 / (2 * np.pi)
    return np.stack([r * np.cos(2 * np.pi * t), r * np.sin(2 * np.pi * t)], -1)


def torus_embed(uv):
    """(u, v) in turns -> Clifford torus in R^4 (Euclidean chord metric)."""
    return np.concatenate([circle_embed(uv[..., 0]), circle_embed(uv[..., 1])], -1)


_IU = np.triu_indices(N_LIVE, 1)
_OTHER = ~((_IU[0] == 0) & (_IU[1] == N_LIVE - 1))   # every pair except (X, Y)
PAIR_I0, PAIR_I1 = _IU[0][_OTHER], _IU[1][_OTHER]
N_PAIRS = N_LIVE * (N_LIVE - 1) // 2


def global_rank(X, Y, Z, dY, chunk=500):
    """Number of pairs of {X, Z_1, ..., Z_{N-2}, Y}, other than (X, Y), that
    are closer together than X and Y."""
    out = np.empty(len(X), int)
    for a in range(0, len(X), chunk):
        P = np.concatenate([X[a:a + chunk, None], Z[a:a + chunk], Y[a:a + chunk, None]], axis=1)
        d = np.linalg.norm(P[:, PAIR_I0] - P[:, PAIR_I1], axis=-1)
        out[a:a + chunk] = (d < dY[a:a + chunk, None]).sum(axis=1)
    return out


def summarise(name, X, Y, Z, h):
    """X: (M, d), Y: (M, d), Z: (M, N_CTRL, d)."""
    dY = np.linalg.norm(X - Y, axis=-1)
    dZ = np.linalg.norm(X[:, None, :] - Z, axis=-1)
    moved = dY > 0
    n_repeat = int((~moved).sum())
    scale = (N_CTRL + 1) / N_CTRL  # E[c] = (N-2)/(N-1) * Delta
    out = {}
    for label, f in [
        ("log", lambda r: -np.log(r)),
        ("rbf", lambda r: np.exp(-0.5 * (r / h) ** 2)),
    ]:
        keep = moved if label == "log" else np.ones_like(moved)  # Gaussian is bounded: keep all
        sY, sZ = f(dY[keep]), f(dZ[keep])
        allv = np.concatenate([sZ, sY[:, None]], axis=1)
        mean = allv.mean(axis=1)
        c = sY - mean
        var = ((allv - mean[:, None]) ** 2).mean(axis=1)
        t_stat = c.sum() / np.sqrt(var.sum())
        delta = scale * c.mean()
        delta_se = scale * c.std(ddof=1) / np.sqrt(len(c))
        out[label] = (delta, delta_se, t_stat)
    rank = global_rank(X, Y, Z, dY)
    n_rep = rank.size
    ks = stats.kstest((rank + rng.uniform(size=n_rep)) / N_PAIRS, "uniform").pvalue
    # Under H0 the rank is uniform on {0, ..., N_PAIRS - 1}.
    z_mean = (rank.mean() - (N_PAIRS - 1) / 2) / np.sqrt((N_PAIRS ** 2 - 1) / 12 / n_rep)
    print(
        f"{name:<46s}"
        f" repeats={n_repeat:>5d}"
        f" | log: Delta={out['log'][0]:+.4f}±{out['log'][1]:.4f} T={out['log'][2]:+6.1f}"
        f" | rbf: T={out['rbf'][2]:+6.1f}"
        f" | mean rank={z_mean:+6.1f} | rank KS p={ks:.2g}"
    )


# ------------------------------------------------- A: non-reversible circle
def case_A():
    tX = rng.uniform(size=M)
    tZ = rng.uniform(size=(M, N_CTRL))
    tY = (tX + rng.uniform(0, 0.5, size=M)) % 1  # always step "forward"
    summarise("A circle, one-sided step (non-reversible)", circle_embed(tX),
              circle_embed(tY), circle_embed(tZ), h=0.1)


# ------------------------------------- B: reversible quadrant kernel on T^2
def quadrant_increment(size):
    u = rng.uniform(-0.5, 0.5, size=(size, 2))
    flip = np.sign(u[:, 0]) != np.sign(u[:, 1])
    u[flip, 1] *= -1  # fold quadrants 2/4 onto 1/3: uniform on {uv >= 0}
    return u


def case_B(n):
    uX = rng.uniform(size=(M, 2))
    uZ = rng.uniform(size=(M, N_CTRL, 2))
    uY = uX.copy()
    for _ in range(n):
        uY = (uY + quadrant_increment(M)) % 1
    summarise(f"B torus, quadrant kernel (reversible), n={n}", torus_embed(uX),
              torus_embed(uY), torus_embed(uZ), h=0.1)


# ------------------ C: reversible circle kernel with cancelling eigenvalues
def q_density(t, a=0.125):
    return 1 + 2 * a * np.cos(2 * np.pi * t) - 4 * a * np.cos(4 * np.pi * t)


def sample_q(size):
    out = np.empty(0)
    while out.size < size:
        t = rng.uniform(-0.5, 0.5, size=2 * size)
        keep = rng.uniform(0, 1.75, size=t.size) < q_density(t)
        out = np.concatenate([out, t[keep]])
    return out[:size]


def case_C(n):
    tX = rng.uniform(size=M)
    tZ = rng.uniform(size=(M, N_CTRL))
    tY = tX.copy()
    for _ in range(n):
        tY = (tY + sample_q(M)) % 1
    summarise(f"C circle, symmetric q (reversible), n={n}", circle_embed(tX),
              circle_embed(tY), circle_embed(tZ), h=0.1)


# ----------------------------- D: bimodal "antithetic" kernel (reversible)
def bimodal_draw(size, sign=None):
    base = rng.normal(0, 0.3, size=(*np.atleast_1d(size), 2))
    if sign is None:
        sign = rng.choice([-1, 1], size=base.shape[:-1])
    base[..., 0] += 3 * sign
    return base


def case_D(p, n):
    X = bimodal_draw(M)
    Z = bimodal_draw((M, N_CTRL))
    s = np.sign(X[:, 0])
    for _ in range(n):  # refresh within a mode; switch mode w.p. p
        s = np.where(rng.uniform(size=M) < p, -s, s)
    Y = bimodal_draw(M, sign=s)
    summarise(f"D bimodal, swap prob p={p}, n={n}", X, Y, Z, h=1.0)


# ----------------- E: realistic constrained prior, RWM inside unit d-ball
def ball_draw(size, d):
    g = rng.normal(size=(*np.atleast_1d(size), d))
    g /= np.linalg.norm(g, axis=-1, keepdims=True)
    r = rng.uniform(size=(*np.atleast_1d(size), 1)) ** (1 / d)
    return g * r


def case_E(d, n, scale):
    X = ball_draw(M, d)
    Z = ball_draw((M, N_CTRL), d)
    Y = X.copy()
    for _ in range(n):
        prop = Y + scale * rng.normal(size=Y.shape)
        ok = np.linalg.norm(prop, axis=-1) < 1
        Y[ok] = prop[ok]
    summarise(f"E unit {d}-ball, RWM, n={n:>3d}", X, Y, Z, h=0.5)


# ------- F: positive kernel whose mean insertion index is exactly correct
def case_F(n_rep=40_000, c=0.9):
    """Step density q(t) = 1 + c cos(4 pi t): symmetric with non-negative
    Fourier coefficients, so the kernel is positive for every n. The mean
    insertion index is exactly right because int |t| cos(4 pi t) dt = 0."""
    tX = rng.uniform(size=n_rep)
    tZ = rng.uniform(size=(n_rep, N_CTRL))
    steps = np.empty(0)
    while steps.size < n_rep:
        t = rng.uniform(-0.5, 0.5, size=2 * n_rep)
        keep = rng.uniform(0, 1 + c, size=t.size) < 1 + c * np.cos(4 * np.pi * t)
        steps = np.concatenate([steps, t[keep]])
    tY = (tX + steps[:n_rep]) % 1
    summarise("F circle, positive q, mean index exact, n=1", circle_embed(tX),
              circle_embed(tY), circle_embed(tZ), h=0.1)


if __name__ == "__main__":
    print(f"N_live={N_LIVE}, replicates={M}\n")
    case_A()
    for n in (1, 2):
        case_B(n)
    for n in (1, 2):
        case_C(n)
    for p, n in ((0.5, 1), (0.9, 1), (0.9, 2), (0.1, 1)):
        case_D(p, n)
    for n in (1, 2, 5, 10, 25, 50, 100):
        case_E(5, n, scale=0.3)
    case_F()
