# Dickey-Fuller test with a known home level (no constant), stocks pooled. The null comes from simulated random walks:
# the day's real one-minute moves in random order and with random signs, all stocks moved together.
import sys
import os
import io
import contextlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    from landings import M, H, FULL, OP, S18, np, pd
from multiprocessing import Pool

N = 32000


def stat(X):  # X: time x stock, log distance from home
    d = np.diff(X, axis=0)
    l = X[:-1]
    s2 = d.var(axis=0)
    return (d * l / s2).sum() / np.sqrt((l * l / s2).sum())


def day(a):
    nm, sy, d = a
    rng = np.random.default_rng([7, int(d[-2:]), len(sy)])
    m = M[d][sy].ffill().dropna()
    h = H[d].reindex(sy)
    sy2 = [s for s in sy if h.notna()[s]]
    X = np.log(m[sy2].values / h[sy2].values)
    D = np.diff(X, axis=0)
    l = X[:-1]
    s2 = D.var(axis=0)
    s = stat(X)
    within = (np.abs(X) < 0.04).mean()
    T = len(D)
    sim = np.empty(N)
    simw = np.empty(N)
    for i in range(N):
        p = rng.permutation(T)
        sg = rng.choice([-1, 1], T)[:, None]
        Y = np.vstack([X[:1], X[:1] + np.cumsum(D[p] * sg, axis=0)])
        sim[i] = stat(Y)
        simw[i] = (np.abs(Y) < 0.04).mean()
    beta = (D * l / s2).sum() / (l * l / s2).sum()
    small = np.abs(D) < 0.05
    bs = (D * l * small).sum() / (l * l * small).sum()  # without the moves above 5%
    e = (D - bs * l) * small
    se = np.sqrt(((l * e).sum(1) ** 2).sum()) / (l * l * small).sum()
    return (
        "%-15s %s minutes %d | beta %.3f, DF t %.1f, 5%% critical value %.1f, p=%.4f | within 4%% of home %.0f%%, simulated median %.0f%% | without moves above 5%%: beta %.3f (t %.1f)"
        % (
            nm,
            d,
            T + 1,
            beta,
            s,
            np.quantile(sim, 0.05),
            (1 + (sim <= s).sum()) / (N + 1),
            100 * within,
            100 * np.median(simw),
            bs,
            bs / se,
        )
    )


if __name__ == "__main__":
    with Pool() as pool:
        print(
            "\n".join(
                pool.map(
                    day,
                    [
                        (nm, sy, d)
                        for nm, sy in [("4 option stocks", OP), ("18 symbols", S18)]
                        for d in FULL[1:]
                    ],
                    chunksize=1,
                )
            )
        )
