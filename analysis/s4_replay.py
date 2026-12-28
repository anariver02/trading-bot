# S4 replayed quote by quote with one contract per bet, at the quoted implied volatility and 1 cent of half spread.
# rule: how the home level is set
#   A0  updated when the four stocks jump together (median move above 3%)
#   A1  updated after each stock's own jump above 6%
#   A2  the same as A1, accepted only within 5% of the known home level (the rule the bot used from 22 Dec)
#   A3  the known home level, never updated
# exit_mode: E0 decides once a minute on the median price (as the bot), E1 on every quote with one confirmation
import pandas as pd
import numpy as np
from math import erf, log, sqrt, exp

N = lambda x: 0.5 * (1 + erf(x / sqrt(2)))


def bs(S, K, T, s, cp, r=0.04):
    d1 = (log(S / K) + (r + 0.5 * s * s) * T) / (s * sqrt(T))
    d2 = d1 - s * sqrt(T)
    c = S * N(d1) - K * exp(-r * T) * N(d2)
    return c if cp == "C" else c - S + K * exp(-r * T)


IV = {"SPY": 0.20, "AAPL": 0.28, "MSFT": 0.24, "NVDA": 0.30}
HOME = {"SPY": 680.0, "AAPL": 269.0, "MSFT": 514.0, "NVDA": 203.0}  # prior from 15-18 Dec (before 21 Dec)
U = list(IV)
H = 0.01
DUST = 0.05


def load(d):
    import sys
    import os

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from load import ticks

    p = ticks("2026-12-" + d)[U].ffill().dropna()
    return p


def run(
    p,
    rule="A0",
    exit_mode="E0",
    entry=0.04,
    strike=0.05,
    exitb=0.015,
    T0=7 / 365,
    jump_u=0.06,
    home_tol=0.05,
    start_anchor=False,
):
    ticks = p.index
    t0 = ticks[0]
    Tm = lambda ts: max(T0 - (ts - t0).total_seconds() / 86400 / 365, 1e-4)
    minute = ticks.floor("1min")
    meds = []
    anc = {u: (HOME[u] if (rule == "A3" or start_anchor) else None) for u in U}
    last = -99
    pend = None
    pend_u = {}
    snaps = []
    pos = {u: [] for u in U}  # open options: dict K,cp
    dust = {u: [] for u in U}
    cash = 0.0
    curve = []
    buf = {u: [] for u in U}
    cur = None
    confirm = {}
    vals = p.values
    n = len(ticks)

    def val(u, o, S, ts):
        return max(bs(S, o["K"], Tm(ts), IV[u], o["cp"]) - H, 0)

    for i in range(n):
        ts = ticks[i]
        m = minute[i]
        S = dict(zip(U, vals[i]))
        newmin = cur is not None and m > cur
        if newmin:
            done = {u: float(np.median(buf[u])) for u in U}
            meds.append(done)
            k = len(meds) - 1
            buf = {u: [] for u in U}
            # ----- snap detection / anchor -----
            if k >= 1:
                mv = {u: abs(log(meds[k][u] / meds[k - 1][u])) for u in U}
                if rule == "A0":
                    if np.median(list(mv.values())) > 0.03 and k - last >= 5:
                        last = k
                        pend = k + 3
                        snaps.append((ts, "all"))
                    if pend == k + 0 and k >= 3:
                        pass
                elif rule in ("A1", "A2"):
                    for u in U:
                        if (
                            mv[u] > jump_u and k - pend_u.get(u, (-99,))[0] >= 5
                            if u in pend_u
                            else mv[u] > jump_u
                        ):
                            pend_u[u] = (k, k + 3)
                            snaps.append((ts, u))
            if rule == "A0" and pend is not None and k == pend:
                for u in U:
                    anc[u] = float(np.median([meds[j][u] for j in range(k - 2, k + 1)]))
                pend = None
            if rule in ("A1", "A2"):
                for u, (ks, kp) in list(pend_u.items()):
                    if k == kp:
                        a = float(np.median([meds[j][u] for j in range(k - 2, k + 1)]))
                        if rule == "A1" or abs(a / HOME[u] - 1) < home_tol:
                            anc[u] = a
            # ----- S4 at minute start (bot behaviour) -----
            for u in U:
                # options under 5 cents are set aside, and come back if they recover
                for o in list(pos[u]):
                    if val(u, o, S[u], ts) < DUST:
                        pos[u].remove(o)
                        dust[u].append(o)
                for o in list(dust[u]):
                    if val(u, o, S[u], ts) >= DUST:
                        dust[u].remove(o)
                        pos[u].append(o)
                a = anc[u]
                if a is None:
                    continue
                px = done[u]
                sold = False
                if exit_mode == "E0":
                    for o in list(pos[u]):
                        back = (
                            abs(px / a - 1) < exitb
                            or (o["cp"] == "P" and px < a)
                            or (o["cp"] == "C" and px > a)
                        )
                        if back:
                            cash += val(u, o, S[u], ts) * 100
                            pos[u].remove(o)
                            sold = True
                if sold or pos[u]:
                    continue
                if abs(px / a - 1) > entry:
                    cp = "P" if px > a else "C"
                    K = px * (1 - strike if cp == "P" else 1 + strike)
                    c = bs(S[u], K, Tm(ts), IV[u], cp) + H
                    cash -= c * 100
                    pos[u].append(dict(K=K, cp=cp))
        if exit_mode == "E1":  # every tick: live price, 2-tick confirmation
            for u in U:
                a = anc[u]
                if a is None or not pos[u]:
                    confirm[u] = 0
                    continue
                o0 = pos[u][0]
                px = S[u]
                back = abs(px / a - 1) < exitb or (o0["cp"] == "P" and px < a) or (o0["cp"] == "C" and px > a)
                confirm[u] = confirm.get(u, 0) + 1 if back else 0
                if confirm[u] >= 2:
                    for o in list(pos[u]):
                        cash += val(u, o, S[u], ts) * 100
                        pos[u].remove(o)
                    # and the options that had been given up as worthless
                    for o in list(dust[u]):
                        v = val(u, o, S[u], ts)
                        if v >= DUST:
                            cash += v * 100
                            dust[u].remove(o)
                    confirm[u] = 0
        for u in U:
            buf[u].append(S[u])
        cur = m
        mark = sum(val(u, o, S[u], ts) * 100 for u in U for o in pos[u] + dust[u])
        curve.append(cash + mark)
    c = pd.Series(curve, index=ticks)
    # end of day: sell everything at last tick (already in mark)
    return c, snaps, anc


def summary(c):
    m = c.resample("1min").last().dropna()
    return dict(pnl=round(m.iloc[-1]), worst_dip=round((m - m.cummax()).min()))


if __name__ == "__main__":
    import sys

    rows = []
    for d in ["15", "17", "21"]:
        p = load(d)
        for rule, sa in [("A0", False), ("A1", False), ("A2", False), ("A2", True), ("A3", True)]:
            for em in ["E0", "E1"]:
                c, sn, _ = run(p, rule, em, start_anchor=sa)
                s = summary(c)
                rows.append(
                    dict(
                        day=d,
                        rule=rule + ("+prior" if sa and rule != "A3" else ""),
                        exit=em,
                        **s,
                        snaps=len(sn)
                    )
                )
    df = pd.DataFrame(rows)
    print(df.to_string())
    print(df.groupby(["rule", "exit"])[["pnl", "worst_dip"]].agg(["sum", "min"]).round(0))
