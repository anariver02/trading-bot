# The largest falls of each day, with the distance from home of the four option stocks when they began and ended.
import sys
import os
import io
import contextlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    from landings import *
HM = pd.Series(HOME)
print("home-based reset gaps (any of 4)")
for d in FULL:
    m = M[d][OP]
    X = (m / HM - 1).values
    t = [m.index[0]]
    c = 0
    for k in range(1, len(X) - 1):
        if ((np.abs(X[k - 1]) > 0.04) & ((np.abs(X[k]) < 0.015) | (np.abs(X[k + 1]) < 0.015))).any():
            t.append(m.index[k])
            c += 1
    t.append(m.index[-1])
    g = [(b - a).total_seconds() / 60 for a, b in zip(t, t[1:])]
    i = int(np.argmax(g))
    print(d, c, max(g), t[i].strftime("%H:%M"))
print("DRAWDOWNS")
for d in [x for x in DAYS if not x.endswith("15")]:
    e = pd.read_csv(W + d + "/equity.csv")
    e["time"] = pd.to_datetime(e.time, utc=True, format="ISO8601")
    s = e.set_index("time").equity.resample("1min").last().ffill()
    dd = s / s.cummax() - 1
    dol = s - s.cummax()
    # list top 3 separate drawdown episodes
    eps = []
    pk = s.cummax()
    grp = (s >= pk).cumsum()
    for g, z in dd.groupby(grp):
        if z.min() < -0.0005:
            b = z.idxmin()
            eps.append((z.min(), dol[b], z.index[0], b, z.index[-1]))
    eps.sort(key=lambda q: q[0])
    m = mins(d).ffill()
    for v, q, a, b, c in eps[:3]:
        pa = m.asof(a)[OP] / HM - 1
        pb = m.asof(b)[OP] / HM - 1
        f = lambda t: t.tz_convert("Europe/London").strftime("%H:%M")
        line = "%s %.2f%% $%.0f peak %s trough %s recovered %s | dist home at peak %s at trough %s" % (
            d,
            100 * v,
            q,
            f(a),
            f(b),
            f(c),
            (100 * pa).round(1).to_dict(),
            (100 * pb).round(1).to_dict(),
        )
        for nm, col in [("s3", "s2_pnl"), ("s3", "s3_pnl"), ("s4", "s4_pnl")]:
            fn = W + d + "/" + nm + ".csv"
            if os.path.exists(fn):
                x = pd.read_csv(fn)
                x["time"] = pd.to_datetime(x.time, utc=True, format="ISO8601")
                x = x.set_index("time")[col].sort_index().resample("1min").last().ffill()
                line += " %s %+.0f" % (col, x.asof(b) - x.asof(a) if a >= x.index[0] else float("nan"))
        print(line)
    # share of time in drawdown, average distance
