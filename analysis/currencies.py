# Currencies: S1 replayed on every recorded day, and a slower rule that trades back to a fixed home level.
# No look-ahead: decisions use only quotes already seen, home comes from earlier days only, and orders fill at the average
# of the quotes in the three minutes after the decision (or at the single next quote, as a check), plus costs.
import copy
import itertools
import os
import numpy as np
import pandas as pd

W = os.path.join(os.environ.get("COMP_DATA", "data"), "")
FX = ["EURUSD=X", "GBPUSD=X", "JPY=X"]
DAYS = ["2026-12-15", "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23"]
UNIT, COST, STOP = (
    50_000,
    2.0,
    16 * 60 + 50,
)  # $ per pair, bp per fill (half the spread plus commission), flat at 16:50


def quotes(d):
    if d.endswith("15"):
        p = pd.read_csv(W + d + "/prices.csv")
        p.index = pd.to_datetime(p.time_uk, utc=True)
        return p[FX].astype(float).dropna()
    t = pd.read_csv(W + d + "/tape.csv", low_memory=False)
    t = t[t.symbol.isin(FX)].copy()
    t["time"] = pd.to_datetime(t.time, utc=True, format="ISO8601", errors="coerce")
    t["mid"] = pd.to_numeric(t.mid, errors="coerce")
    p = (
        t.dropna(subset=["time", "mid"])
        .pivot_table(index="time", columns="symbol", values="mid", aggfunc="last")
        .sort_index()[FX]
        .dropna()
    )
    moved = p.diff().abs().sum(axis=1) > 0
    moved.iloc[0] = True
    return p[moved]  # frozen repeats dropped


class Day:
    def __init__(s, d):
        p = quotes(d)
        s.t = p.index
        s.x = np.log(p.values) * 1e4  # log price in bp
        s.min = ((s.t - pd.Timestamp(d, tz="UTC")).total_seconds() / 60).values
        m = np.floor(s.min).astype(int)
        s.dec = np.flatnonzero(np.diff(m) > 0) + 1
        s.dec = s.dec[s.dec < len(m) - 1]
        s.dm = m[s.dec]  # one decision per minute
        s.after = np.array(
            [s.x[i : max(np.searchsorted(s.min, s.min[i] + 3), i + 1)].mean(0) for i in range(len(s.x))]
        )
        f = pd.DataFrame(s.x, index=s.t)
        s.med = {w: f.rolling(f"{w}min").median().values for w in (1, 5, 10, 20)}


def pnl(day, units, cost=COST, single_quote=False, delay=0):
    u = np.vstack([np.zeros((delay, 3)), units[:-delay]]) if delay else units.copy()
    u[day.dm >= STOP] = 0
    u[-1] = 0
    f = day.dec + 1  # never filled at the quote it decided on
    du = np.diff(np.vstack([np.zeros(3), u]), axis=0)
    mark = day.after[f]
    px = day.x[f] if single_quote else mark
    held = np.vstack([np.zeros(3), u[:-1] * np.diff(mark, axis=0)])
    return (held - du * (px - mark) - np.abs(du) * cost) * UNIT / 1e4


def s1(day, mean=10, vol=30, medians=False):
    c = pd.DataFrame((day.med[1] if medians else day.x)[day.dec])
    z = (c - c.rolling(mean).mean()) / c.diff().rolling(vol).std(ddof=0)
    want = (-z / 2).clip(-1, 1).where(z.abs() >= 1, 0).fillna(0).values
    out = np.zeros_like(want)
    pos = np.zeros(3)
    for i, w in enumerate(want):
        pos = np.where((np.abs(w - pos) > 0.1) | (w == 0), w, pos)
        out[i] = pos
    return out


def home_rule(day, home, window=10, enter=30, leave=10):
    gap = day.med[window][day.dec] - home
    warm = day.min[day.dec] - day.min[0] >= 0.8 * window
    out = np.zeros_like(gap)
    pos = np.zeros(3)
    for i in range(len(gap)):
        if warm[i]:
            for j in range(3):
                g = gap[i, j]
                if pos[j] == 0:
                    pos[j] = -1 if g > enter else 1 if g < -enter else 0
                elif pos[j] * g > -leave:
                    pos[j] = 0
        out[i] = pos
    return out


def trend(day, window, back, enter):
    m = pd.DataFrame(day.med[window][day.dec])
    d = (m - m.shift(back)).values
    return np.where(d > enter, 1.0, np.where(d < -enter, -1.0, 0.0))


D = {d: Day(d) for d in DAYS}


def home(k):
    return np.median(np.vstack([D[d].med[10] for d in DAYS[:k]]), axis=0)  # earlier days only


if __name__ == "__main__":
    r = lambda v: [int(round(float(x))) for x in v]
    hours = [pd.Series(pnl(x, s1(x)).sum(1)).groupby(x.dm // 60).sum() for x in D.values()]
    h = np.concatenate([v[v.abs() > 1e-9].values for v in hours])
    print(
        "S1 as built, after costs",
        r(pnl(x, s1(x)).sum() for x in D.values()),
        "| before costs",
        r(pnl(x, s1(x), cost=0).sum() for x in D.values()),
    )
    print("S1 hours with a loss", (h < 0).sum(), "of", len(h))
    for m, v in [(10, 30), (30, 30), (60, 60), (120, 120)]:
        print(
            "S1 on one-minute medians, windows", m, v, r(pnl(x, s1(x, m, v, True)).sum() for x in D.values())
        )
    T = [
        [pnl(x, trend(x, *g)).sum() for x in D.values()]
        for g in itertools.product([5, 10], [10, 20, 30, 60], [10, 20, 30])
    ]
    print("trend, variants with a positive total", sum(sum(t) > 0 for t in T), "of", len(T))
    test = [(D[DAYS[k]], home(k)) for k in range(1, 6)]
    print("home levels for 23 Dec", np.exp(test[-1][1] / 1e4).round(4))
    print(
        "home rule",
        r(pnl(x, home_rule(x, h)).sum() for x, h in test),
        "by pair",
        [r(pnl(x, home_rule(x, h)).sum(0)) for x, h in test],
    )
    print(
        "  single next quote",
        r(pnl(x, home_rule(x, h), single_quote=True).sum() for x, h in test),
        "| one more minute",
        r(pnl(x, home_rule(x, h), delay=1).sum() for x, h in test),
        "| double costs",
        r(pnl(x, home_rule(x, h), cost=2 * COST).sum() for x, h in test),
    )
    print(
        "  home 30 bp too high",
        r(pnl(x, home_rule(x, h + 30)).sum() for x, h in test),
        "| too low",
        r(pnl(x, home_rule(x, h - 30)).sum() for x, h in test),
    )
    grid = [(w, e, l) for w in (5, 10, 20) for e in (20, 30, 40, 50) for l in (0, 10, 20) if l < e]
    print(
        "  variants positive on every day",
        sum(all(pnl(x, home_rule(x, h, *g)).sum() > 0 for x, h in test) for g in grid),
        "of",
        len(grid),
    )
    rng = np.random.default_rng(7)
    obs = sum(pnl(x, home_rule(x, h)).sum() for x, h in test)
    N = 2000
    sim = []
    for _ in range(N):  # same moves in 30-minute pieces, random order and direction, same quote noise
        tot = 0
        for x, h in test:
            d = copy.copy(x)
            b = (x.min // 30).astype(int)
            step = np.diff(x.after, axis=0, prepend=x.after[:1])
            parts = np.unique(b)
            sg = rng.choice([-1, 1], (len(parts), 3))
            path = x.after[0] + np.cumsum(
                np.vstack([step[b == q] * sg[i] for i, q in enumerate(rng.permutation(parts))]), axis=0
            )
            d.after = path
            d.med = {
                10: pd.DataFrame(path + rng.permutation(x.x - x.after, axis=0), index=x.t)
                .rolling("10min")
                .median()
                .values
            }
            tot += pnl(d, home_rule(d, h)).sum()
        sim.append(tot)
    print("  simulated days without a home: share that earned as much", (np.array(sim) >= obs).mean())
