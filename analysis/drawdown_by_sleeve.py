# The largest falls of each day, split by strategy and by stock.
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import *
from s4_replay import bs, IV


def rd(d):
    t = pd.read_csv(W + d + "/trades.csv", low_memory=False)
    t["time"] = pd.to_datetime(t.time, utc=True, format="ISO8601", errors="coerce")
    for c in ("fill", "qty", "commission"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t = t[t.fill.notna() & t.time.notna() & t.response.astype(str).str.contains("filled")]
    t["sg"] = np.where(t.side == "buy", 1, -1)
    return t


def dec(d, a, b):
    t = rd(d)
    tk = ticks(d).ffill()
    a = pd.Timestamp(d + " " + a, tz="Europe/London") + pd.Timedelta("59s")
    b = pd.Timestamp(d + " " + b, tz="Europe/London") + pd.Timedelta("59s")
    t0 = tk.index[0]
    out = {}
    t["sl"] = np.where(t.symbol.str.count("_") == 3, t.reason.str[:2], "S2")

    def val(ts):
        S = tk.asof(ts)
        q = t[t.time <= ts]
        r = {}
        for (sl, sy), z in q.groupby(["sl", "symbol"]):
            n = (z.qty * z.sg).sum()
            if sl == "S2":
                v = n * S[sy] if sy in S else 0
                mul = 1
                u = "stk"
            else:
                x = sy.split("_")
                u = x[0]
                v = (
                    n
                    * 100
                    * bs(
                        S[u],
                        float(x[3]),
                        max(7 / 365 - (ts - t0).total_seconds() / 86400 / 365, 1e-4),
                        IV[u],
                        x[2],
                    )
                )
                mul = 100
            r[(sl, u)] = (
                r.get((sl, u), 0) + v - (z.qty * z.sg * z.fill * mul).sum() - z.commission.fillna(0).sum()
            )
        return pd.Series(r)

    dl = (val(b) - val(a)).round(0)
    print(d, a.strftime("%H:%M"), b.strftime("%H:%M"), dl.groupby(level=0).sum().to_dict(), dl.to_dict())
    print(
        "   total",
        dl.sum(),
        "premium paid in window",
        (t[(t.time > a) & (t.time <= b) & (t.sl != "S2")].eval("qty*sg*fill*100").groupby(t.sl).sum())
        .round(0)
        .to_dict(),
    )
    m = tk[OP].loc[a:b]
    print(
        "   path dist home",
        {
            u: [round(100 * (m[u].iloc[int(i)] / HOME[u] - 1), 1) for i in np.linspace(0, len(m) - 1, 8)]
            for u in OP
        },
    )


print(pd.read_csv(W + "2026-12-22/trades.csv").groupby("reason").size().to_dict())
dec("2026-12-21", "15:39", "16:21")
dec("2026-12-22", "15:01", "15:15")
dec("2026-12-23", "10:08", "10:11")
dec("2026-12-23", "11:18", "11:21")
dec("2026-12-17", "15:19", "15:40")
dec("2026-12-21", "14:26", "14:28")
# PnL per minute in the minutes with a jump, against the others
for d in DAYS[1:]:
    e = pd.read_csv(W + d + "/equity.csv")
    e["time"] = pd.to_datetime(e.time, utc=True, format="ISO8601")
    s = e.set_index("time").equity.resample("1min").last().ffill()
    r = s.pct_change().dropna()
    top = r.sort_values(ascending=False)
    print(
        d,
        "n",
        len(r),
        "sd %.3f%%" % (100 * r.std()),
        "skew %.1f" % r.skew(),
        "Sharpe %.2f" % (r.mean() / r.std() * len(r) ** 0.5),
        "max min %.2f%% min min %.2f%%" % (100 * r.max(), 100 * r.min()),
        "downside dev %.3f%%" % (100 * np.sqrt((r.clip(upper=0) ** 2).mean())),
    )
