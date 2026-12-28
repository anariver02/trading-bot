# S2 against its 30-minute average (as live) or against the home level of the earlier days, on all 18 stocks and ETFs.
# Same cap ($10k per symbol), market-neutral, decided on the minute median and traded at the next one, 2 bp per trade.
# With home, the position is -distance/4% (S4's entry distance), capped at 1 unit, and zero within 1% (a normal minute). The grid moves both numbers.
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import *

M = {d: mins(d)[S18].ffill().dropna() for d in DAYS}


def land(d):
    m = M[d]
    r = np.log(m).diff()
    g = m.index.to_series().diff().dt.total_seconds() / 60
    return pd.DataFrame(
        [
            (d, u, m[u].iloc[k + 1 : k + 4].median())
            for u in S18
            for k in np.where((r[u].abs() > 0.05) & (g <= 3))[0]
            if k + 3 < len(m)
        ],
        columns="d u a".split(),
    )


L = pd.concat([land(d) for d in DAYS])


def home(d):
    return L[L.d < d].groupby("u").a.median().reindex(S18)


def run(d, u, cost=2e-4, neutral=True):
    m = M[d]
    u = u.fillna(0)
    if neutral:
        u = u.sub(u.mean(axis=1), axis=0).clip(-1, 1)
    q = (u * 1e4 / m).round().shift(1).fillna(0)
    q.iloc[-1] = 0
    tr = q.diff().fillna(q).abs()
    p = (q.shift(1) * m.diff()).sum(axis=1) - (tr * m).sum(axis=1) * cost
    c = p.cumsum()
    return (
        dict(
            pnl=round(p.sum()),
            sharpe=round(p.mean() / p.std() * np.sqrt(len(p)), 1),
            dip=round((c - c.cummax().clip(lower=0)).min()),
            traded=round((tr * m).sum().sum() / 1e6, 1),
        ),
        p,
    )


def avg(d):
    lp = np.log(M[d])
    z = (lp - lp.rolling(30).mean()) / lp.diff().rolling(30).std()
    return (-z / 2).clip(-1, 1).where(z.abs() >= 1, 0)


def hom(d, full=0.04, dead=0.01, shift=0):
    x = np.log(M[d] / (home(d) * (1 + shift)))
    return (-x / full).clip(-1, 1).where(x.abs() >= dead, 0)


if __name__ == "__main__":
    print("symbols without a home", {d[-2:]: list(home(d).index[home(d).isna()]) for d in DAYS[1:]})
    for d in DAYS[1:]:
        a, pa = run(d, avg(d))
        b, pb = run(d, hom(d))
        w, _ = run(d, hom(d).where(avg(d).notna() & (np.arange(len(M[d])) >= 30)[:, None], 0))
        g = [run(d, hom(d, f, z))[0] for f in (0.02, 0.04, 0.06, 0.08) for z in (0, 0.01, 0.02)]
        s = [run(d, hom(d, shift=k))[0]["pnl"] for k in (-0.03, 0.03)]
        print(
            d[-2:],
            "30-min average",
            a,
            "| home",
            b,
            "| home, starting after 30 min",
            w,
            "| grid pnl",
            min(x["pnl"] for x in g),
            max(x["pnl"] for x in g),
            "sharpe",
            min(x["sharpe"] for x in g),
            max(x["sharpe"] for x in g),
            "| home off by -3/+3%",
            s,
            "| corr",
            round(pa.corr(pb), 2),
        )
