"""16 December, every figure of Appendix A.2 of the journal, from two price files.
Run:  python3 check_16_dec.py tape_2026-12-16.csv prices_2026-12-15.csv      (needs numpy and pandas, takes a few seconds)
Times are UK time. Each rule is written once, with the choices that change the result marked CHOICE."""

import sys
from math import erf, exp, log, sqrt
import numpy as np
import pandas as pd

OPT = ["SPY", "AAPL", "MSFT", "NVDA"]
IV = {"SPY": 0.20, "AAPL": 0.28, "MSFT": 0.24, "NVDA": 0.30}
STOCKS = "SPY QQQ IWM EEM XLE XLF GLD TLT HYG USO AAPL MSFT NVDA AMZN META GOOGL TSLA JPM".split()
FX = ["EURUSD=X", "GBPUSD=X", "JPY=X"]


def load(tape16, prices15):
    a = pd.read_csv(tape16)
    a["time"] = pd.to_datetime(a.time, utc=True, format="ISO8601")
    a["mid"] = pd.to_numeric(a.mid, errors="coerce")
    a = (
        a.dropna(subset=["mid"])
        .pivot_table(index="time", columns="symbol", values="mid", aggfunc="last")
        .sort_index()
    )
    b = pd.read_csv(prices15)
    b.index = pd.to_datetime(b.time_uk, utc=True)
    return a, b


q16, q15 = load(*sys.argv[1:3])
med = lambda q, cols: q[cols].astype(float).resample("1min").median().dropna(how="all")  # one-minute medians
m16, m15 = med(q16, STOCKS), med(q15, STOCKS)


# ---- jumps and home levels
def jumps(m, threshold, cols):
    r = np.log(m).diff()
    gap = m.index.to_series().diff().dt.total_seconds() / 60
    out = []
    for u in cols:
        for k in np.where((r[u].abs() > threshold) & (gap <= 3))[0]:  # log moves, as in the bot
            if k + 3 < len(m):
                out.append((m.index[k], u, m[u].iloc[k - 1], m[u].iloc[k + 1 : k + 4].median(), r[u].iloc[k]))
    return pd.DataFrame(out, columns="time stock before after move".split())


home_landing = (
    jumps(m15, 0.05, OPT).groupby("stock").after.median()
)  # CHOICE 1: where 15 Dec's jumps above 5% landed (journal)
home_median = m15[OPT].median()  #           or the median price of the whole 15 Dec


def jump_test(home):
    j = jumps(m16, 0.06, OPT)
    h = j.stock.map(home)
    b, a = j.before / h - 1, j.after / h - 1
    far = b.abs() > 0.04
    return far.sum(), (np.sign(j.move) == -np.sign(b))[far].sum(), (a[far].abs() < 0.02).sum()


def df_stat(X):
    d, l = np.diff(X, axis=0), X[:-1]
    s2 = d.var(axis=0)
    return (d * l / s2).sum() / np.sqrt((l * l / s2).sum()), (d * l / s2).sum() / (l * l / s2).sum()


def dickey_fuller(home, n=5000):
    X = np.log(m16[OPT].ffill().dropna().values / home[OPT].values)
    D = np.diff(X, axis=0)
    rng = np.random.default_rng(1)
    s = np.empty(n)
    w = np.empty(n)
    for i in range(n):  # random walk: same moves, random order and signs, the four stocks together
        Y = np.vstack(
            [
                X[:1],
                X[:1] + np.cumsum(D[rng.permutation(len(D))] * rng.choice([-1, 1], len(D))[:, None], axis=0),
            ]
        )
        s[i] = df_stat(Y)[0]
        w[i] = (np.abs(Y) < 0.04).mean()
    t, beta = df_stat(X)
    return (
        beta,
        t,
        np.quantile(s, 0.05),
        (1 + (s <= t).sum()) / (n + 1),
        (np.abs(X) < 0.04).mean(),
        np.median(w),
    )


# ---- options, Black-Scholes at the simulator's fixed implied volatility, 4% interest, 1 cent of half spread per option
N = lambda x: 0.5 * (1 + erf(x / sqrt(2)))


def bs(S, K, T, s, kind, r=0.04):
    d1 = (log(S / K) + (r + s * s / 2) * T) / (s * sqrt(T))
    c = S * N(d1) - K * exp(-r * T) * N(d1 - s * sqrt(T))
    return c if kind == "C" else c - S + K * exp(-r * T)


Q = q16[OPT].astype(float).ffill().dropna()
years = (Q.index - Q.index[0]).total_seconds().values / 86400 / 365
LAST = (
    pd.Series(range(len(Q)), index=Q.index).resample("1min").last().dropna().astype(int).values
)  # last quote of each minute


def s3(
    take=2, every_quote=False, days=0.0216 * 365
):  # CHOICE 2: the 2x check once a minute (journal, as in the bot) or at every quote
    total = {}
    for u in OPT:
        S, T = Q[u].values, days / 365 - years
        both = lambda i, K: [bs(S[i], K, T[i], IV[u], k) for k in "CP"]
        sell = lambda i, K: sum(max(v - 0.01, 0) for v in both(i, K))
        when = np.arange(len(S)) if every_quote else LAST
        K = S[when[0]]
        cost = sum(both(when[0] + 1, K)) + 0.02
        pnl = 0
        for i in when[1:]:
            if sell(i, K) >= take * cost:
                j = min(i + 1, len(S) - 1)
                pnl += sell(j, K) - cost
                K = S[i]
                cost = sum(both(j, K)) + 0.02  # filled at the next quote
        total[u] = (pnl + sell(len(S) - 1, K) - cost) * 100
    return "+$%.1fk" % (sum(total.values()) / 1000), {u: round(float(v) / 1000, 1) for u, v in total.items()}


def s4(
    home, use_median=True, days=7
):  # CHOICE 3: distance from home measured on the minute median (journal, as in the bot) or on the last quote
    M = m16[OPT].reindex(Q.index[LAST].floor("1min"))
    profit = bets = won = 0
    for u in OPT:
        S, T = Q[u].values, days / 365 - years
        op, parked = [], []
        for n, i in enumerate(LAST):
            f = min(i + 1, len(S) - 1) if use_median else i
            px = M[u].iloc[n] if use_median else S[i]
            gap = px / home[u] - 1
            val = lambda o: max(bs(S[f], o[0], T[f], IV[u], o[1]) - 0.01, 0)
            worth = [(o, val(o)) for o in op + parked]
            op = [o for o, v in worth if v >= 0.05]
            parked = [
                o for o, v in worth if v < 0.05
            ]  # below 5 cents a bet is parked and stops counting as open
            if op and (abs(gap) < 0.015 or gap < 0 and op[0][1] == "P" or gap > 0 and op[0][1] == "C"):
                for o in op:
                    v = val(o)
                    profit += (v - o[2]) * 100
                    won += v > o[2]
                op = []
                continue
            if not op and abs(gap) > 0.04:
                kind = "P" if gap > 0 else "C"
                K = px * (0.95 if kind == "P" else 1.05)
                op = [(K, kind, bs(S[f], K, T[f], IV[u], kind) + 0.01)]
                bets += 1
        for o in op + parked:
            v = max(bs(S[-1], o[0], T[-1], IV[u], o[1]) - 0.01, 0)
            profit += (v - o[2]) * 100
            won += v > o[2]
    return round(profit / 1000, 1), bets, int(won)


# ---- S2, stocks: 30-minute z-score, $10k per stock, market-neutral, traded at the next minute's median, 1 bp of half spread
def s2(m):
    M = m[STOCKS].ffill()
    lp = np.log(M)
    z = (lp - lp.rolling(30).mean()) / lp.diff().rolling(30).std()
    u = (-z / 2).clip(-1, 1).where(z.abs() >= 1, 0).where(z.notna(), 0)
    u = u.sub(u.mean(axis=1), axis=0).clip(-1, 1)
    pos = (u * 10000 / M).round().shift(1).fillna(0)
    trade = pos.diff().fillna(pos).abs()
    c = ((pos.shift(1) * M.diff()).sum(axis=1) - (trade * M).sum(axis=1) * 1e-4).cumsum()
    return round(float(c.iloc[-1])), round(float((c - c.cummax()).min()))


# ---- currencies, $50k per pair, 2 bp per fill
class Day:
    def __init__(s, q, day):
        q = q[FX].astype(float).dropna()
        moved = q.diff().abs().sum(axis=1) > 0
        moved.iloc[0] = True
        q = q[moved]
        s.x = np.log(q.values) * 1e4
        s.min = ((q.index - pd.Timestamp(day, tz="UTC")).total_seconds() / 60).values
        m = np.floor(s.min).astype(int)
        s.dec = np.flatnonzero(np.diff(m) > 0) + 1
        s.dec = s.dec[s.dec < len(m) - 1]
        s.dm = m[s.dec]
        f = pd.DataFrame(s.x, index=q.index)
        s.med = {w: f.rolling(f"{w}min").median().values for w in (5, 10, 20)}


def fx_pnl(
    d, units, cost=2.0, fill="3min"
):  # CHOICE 4: filled at the average quote of the next 3 minutes (journal), the next quote, or the quote it reacts to
    u = units.copy()
    u[d.dm >= 16 * 60 + 50] = 0
    u[-1] = 0
    f = d.dec + (fill != "own")
    px = (
        d.x[f]
        if fill in ("next", "own")
        else np.array([d.x[i : max(np.searchsorted(d.min, d.min[i] + 3), i + 1)].mean(0) for i in f])
    )
    trade = np.abs(np.diff(np.vstack([np.zeros(3), u]), axis=0))
    return round(float((u[:-1] * np.diff(px, axis=0)).sum() - trade.sum() * cost) * 5)


def s1(d):  # z-score against the last 10 minutes, one quote a minute
    c = pd.DataFrame(d.x[d.dec])
    z = (c - c.rolling(10).mean()) / c.diff().rolling(30).std(ddof=0)
    want = (-z / 2).clip(-1, 1).where(z.abs() >= 1, 0).fillna(0).values
    pos = np.zeros(3)
    out = []
    for w in want:
        pos = np.where((np.abs(w - pos) > 0.1) | (w == 0), w, pos)
        out.append(pos)
    return np.array(out)


def slower(d, home, window=10, enter=30, leave=10):
    gap = d.med[window][d.dec] - home
    warm = d.min[d.dec] - d.min[0] >= 0.8 * window
    pos = np.zeros(3)
    out = []
    for g, ok in zip(gap, warm):
        if ok:
            pos = np.where(
                pos == 0,
                np.where(g > enter, -1.0, np.where(g < -enter, 1.0, 0.0)),
                np.where(pos * g > -leave, 0.0, pos),
            )
        out.append(pos)
    return np.array(out)


if __name__ == "__main__":
    print("HOME LEVELS from 15 Dec")
    print(
        pd.DataFrame({"where jumps landed": home_landing, "median of the day": home_median})
        .round(1)
        .to_string()
    )
    for name, h in (("where jumps landed (journal)", home_landing), ("median of the day", home_median)):
        n, t, l = jump_test(h)
        b, s, cv, p, near, sim = dickey_fuller(h)
        a, k, w = s4(h)
        print(
            f"\nHOME = {name}\n  jumps {n}, towards home {t}, within 2% {l}\n  Dickey-Fuller beta {b:.2f}, t {s:.1f}, critical value {cv:.2f}, p {p:.4f} | within 4% of home {near:.0%}, random walk {sim:.0%}"
        )
        print(
            f"  S4 on minute medians +${a}k ({w} of {k} won) | on the last quote of each minute +${s4(h, False)[0]}k ({s4(h, False)[2]} of {s4(h, False)[1]} won)"
        )
    print("\nS3 at 2x, checked once a minute", s3(), "| at every quote", s3(every_quote=True, days=7))
    print("S3 at 1.5x and 3x", s3(1.5), s3(3))
    print("S2 profit and largest dip", s2(m16))
    d, e = Day(q16, "2026-12-16"), Day(q15, "2026-12-15")
    u = s1(d)
    print(
        "S1 before and after costs, by fill:",
        {f: (fx_pnl(d, u, 0, f), fx_pnl(d, u, 2, f)) for f in ("3min", "next", "own")},
    )
    grid = [(w, i, o) for w in (5, 10, 20) for i in (20, 30, 40, 50) for o in (0, 10, 20) if o < i]
    for name, h in (
        ("10-minute medians (journal)", np.median(e.med[10], axis=0)),
        ("raw quotes", np.median(e.x, axis=0)),
    ):
        v = [fx_pnl(d, slower(d, h, *g)) for g in grid]
        print(
            "Slower rule, home =",
            name,
            fx_pnl(d, slower(d, h)),
            "| positive",
            sum(q > 0 for q in v),
            "of",
            len(v),
        )
    for name, r in (
        ("log moves (journal, as in the bot)", lambda k: np.log(m16[OPT]).diff(k)),
        ("percentage moves", lambda k: m16[OPT].pct_change(k)),
    ):
        hit = ((r(1).abs() > 0.06) | (r(2).abs() > 0.06)).any(axis=1)
        t = [m16.index[0]] + list(m16.index[hit]) + [m16.index[-1]]
        print(
            "Longest gap of the two-minute detector,",
            name,
            round(max((b - a).total_seconds() / 60 for a, b in zip(t, t[1:]))),
            "min",
        )
