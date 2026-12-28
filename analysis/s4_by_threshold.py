# S4 replayed on every day with jump thresholds from 3% to 10%.
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s4_replay import *
from multiprocessing import Pool


def f(a):
    d, ju = a
    p = load(d)
    c, sn, _ = run(p, "A2", "E0", jump_u=ju, home_tol=0.05, start_anchor=True)
    return dict(day=d, jump=ju, n=len(sn), **summary(c))


if __name__ == "__main__":
    R = pd.DataFrame(
        Pool().map(
            f,
            [
                (d, j)
                for d in ["15", "17", "18", "21", "22", "23"]
                for j in [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10]
            ],
        )
    )
    x = R.pivot_table(index="jump", columns="day", values="pnl")
    x["dev"] = x[["15", "17", "18", "21"]].sum(axis=1)
    x["test"] = x[["22", "23"]].sum(axis=1)
    print(x.round(0).to_string())
    print(R.pivot_table(index="jump", columns="day", values="worst_dip").to_string())
