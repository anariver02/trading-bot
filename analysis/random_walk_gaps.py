# The Dickey-Fuller test again, using only pairs of prices that are exactly one minute apart (steps across a gap are left out).
# In the simulated days a gap of g minutes moves the price by g random one-minute moves, and that step is left out of the statistic too.
import sys
import os
import io
import contextlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    from landings import M, H, FULL, OP, np
from multiprocessing import Pool

N = 8000


def day(d):
    rng = np.random.default_rng([11, int(d[-2:])])
    m = M[d][OP].dropna()
    X = np.log(m.values / H[d].reindex(OP).values)
    g = np.round(np.diff(m.index.values) / np.timedelta64(1, "m")).astype(int)
    ok = g == 1
    D = np.diff(X, axis=0)
    V = D[ok]
    s2 = V.var(axis=0)
    T = g.sum()
    ends = np.cumsum(g)

    def st(X):
        l = X[:-1][ok]
        e = np.diff(X, axis=0)[ok]
        return (e * l / s2).sum() / np.sqrt((l * l / s2).sum())

    s = st(X)
    l = X[:-1][ok]
    b = (V * l / s2).sum() / (l * l / s2).sum()
    sim = np.empty(N)
    for i in range(N):
        idx = np.concatenate([rng.permutation(len(V)), rng.integers(len(V), size=T - len(V))])
        rng.shuffle(idx)
        P = np.cumsum(V[idx] * rng.choice([-1, 1], T)[:, None], axis=0)
        sim[i] = st(np.vstack([X[:1], X[:1] + P[ends - 1]]))
    return (
        "%s one-minute steps %d, steps across a gap left out %d | beta %.3f, t %.1f, 5%% critical value %.1f, p=%.4f"
        % (d, ok.sum(), (~ok).sum(), b, s, np.quantile(sim, 0.05), (1 + (sim <= s).sum()) / (N + 1))
    )


if __name__ == "__main__":
    with Pool() as p:
        print("\n".join(p.map(day, FULL[1:], chunksize=1)))
