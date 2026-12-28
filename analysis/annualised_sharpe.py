# Annualised Sharpe ratio of the competition with its 95% range, then two checks on the jumps:
# how close each jump lands to the home level of the earlier days, and a sign test by group of jumps.
import sys
import os
import io
import contextlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    from landings import *
from scipy import stats
from scipy.optimize import brentq

D = []
for d in DAYS[1:]:
    e = pd.read_csv(W + d + "/equity.csv")
    e["time"] = pd.to_datetime(e.time, utc=True, format="ISO8601")
    s = e.sort_values("time").set_index("time").equity.resample("1min").last().ffill()
    st = (e.equity - e.pnl_today).median()
    D.append((e.sort_values("time").pnl_today.iloc[-1] / st, s.pct_change().dropna()))
r5 = np.array([x[0] for x in D])
r8 = np.r_[0, 0, 0, r5]
for rf in (0, 0.04 / 252):
    for r in (r8, r5):
        x = r - rf
        n = len(x)
        sr = x.mean() / x.std(ddof=1)
        t = sr * n**0.5
        lo = brentq(lambda nc: stats.nct.sf(t, n - 1, nc) - 0.025, -5, 20)
        hi = brentq(lambda nc: stats.nct.cdf(t, n - 1, nc) - 0.025, -5, 40)
        print(
            "rf",
            rf,
            n,
            "mean %.1f%% sd %.1f%%" % (100 * x.mean(), 100 * x.std(ddof=1)),
            "ann %.1f" % (sr * 252**0.5),
            "95%% CI %.1f-%.1f" % (lo / n**0.5 * 252**0.5, hi / n**0.5 * 252**0.5),
            "log-ret ann %.1f" % (np.log1p(r).mean() / np.log1p(r).std(ddof=1) * 252**0.5),
        )
p = pd.concat([x[1] for x in D])
print(
    "minute pooled daily-scale",
    p.mean() / p.std() * 480**0.5,
    "annual",
    p.mean() / p.std() * (480 * 252) ** 0.5,
    [round(x[1].mean() / x[1].std() * len(x[1]) ** 0.5 * 252**0.5) for x in D],
)
# distance between the home level of the earlier days and where today's jumps land
for d in FULL[1:]:
    e = landings(d, 0.06)
    h = H[d]
    e["h"] = e.u.map(h)
    e["b"] = e.before / e.h - 1
    e["a"] = e.after / e.h - 1
    e = e[e.b.abs() > 0.04].dropna()
    z = e.groupby("u").a.median()
    o = e[e.u.isin(OP)]
    print(
        d,
        "n",
        len(e),
        len(o),
        "median landing vs prior home: typical |diff| %.2f%%, max %.2f%% (%s)"
        % (100 * z.abs().median(), 100 * z.abs().max(), z.abs().idxmax()),
        "med |before| %.1f%% med |after| %.2f%%" % (100 * e.b.abs().median(), 100 * e.a.abs().median()),
        "4:",
        o.groupby("u").after.median().round(1).to_dict(),
        "closer %.0f%%" % (100 * (e.a.abs() < e.b.abs()).mean()),
    )
    # sign test at episode level
    e = e.sort_values("t")
    e["cl"] = (e.t.diff().dt.total_seconds() / 60 > 5).cumsum()
    c = e.assign(tw=np.sign(e.r) == -np.sign(e.b)).groupby("cl").tw.mean()
    k = (c > 0.5).sum()
    n = len(c)
    print("   episodes", n, "toward", k, "binom p %.4f" % stats.binomtest(k, n, 0.5, "greater").pvalue)
# all jumps, including those that start near home
for d in FULL:
    e = landings(d, 0.06, OP)
    h = pd.Series(HOME)
    b = e.before / e.u.map(h) - 1
    print(d, "jumps", len(e), "starting >4% away", (b.abs() > 0.04).sum())
