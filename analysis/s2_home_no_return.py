# The same two versions of S2 on simulated days where prices never return home on purpose (random walk: each day's real moves, random order and signs), without the stop.
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2_home as s
from s2_home import *


def main(n=200):
    rng = np.random.default_rng(3)
    R = {"avg": [], "home": []}
    real = dict(M)
    for d in DAYS[1:]:
        lp = np.log(real[d])
        D = lp.diff().iloc[1:].values
        for i in range(n):
            X = np.vstack(
                [
                    lp.iloc[0].values,
                    lp.iloc[0].values
                    + np.cumsum(D[rng.permutation(len(D))] * rng.choice([-1, 1], D.shape), axis=0),
                ]
            )
            s.M[d] = pd.DataFrame(np.exp(X), index=lp.index, columns=lp.columns)
            for k, f in (("avg", avg), ("home", hom)):
                r = run(d, f(d))[0]
                R[k].append((r["pnl"], r["dip"], r["pnl"] < -10000 or r["dip"] < -10000))
        s.M[d] = real[d]
    for k, v in R.items():
        v = np.array(v, float)
        print(
            k,
            "mean pnl",
            round(v[:, 0].mean()),
            "median largest dip",
            round(np.median(v[:, 1])),
            "5% worst pnl",
            round(np.quantile(v[:, 0], 0.05)),
        )


main()
