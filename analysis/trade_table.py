# Trades per sleeve from the fills. S3: one straddle (both legs) from purchase to sale. S4: one bet from purchase to sale.
# S2 rebalances all the time, so one trade is a symbol's position from flat (or a change of side) back to flat.
import os
import pandas as pd
import numpy as np

W = os.path.join(os.environ.get("COMP_DATA", "data"), "")


def load(d):
    t = pd.read_csv(W + f"2026-12-{d}/trades.csv")
    t = t[t.fill.notna()].copy()
    t["time"] = pd.to_datetime(t.time, utc=True, format="ISO8601")
    t["commission"] = t.commission.fillna(0)
    if d == "18":
        t = t[
            ~t.time.between("2026-12-18 12:39:20", "2026-12-18 12:39:30")
        ]  # the server undid these 12 trades before it went down; without them all 18 stocks end the day flat
    return t.sort_values("time")


def options(t, sleeve):
    """FIFO lots per option symbol; unsold lots are worth what was never received (0)."""
    x = t[t.reason.astype(str).str.startswith(sleeve) & t.symbol.str.contains("_20")]
    op = {}
    lots = []
    for r in x.itertuples():
        if r.side == "buy":
            l = dict(
                u=r.symbol.split("_")[0],
                sym=r.symbol,
                t0=r.time,
                q=r.qty,
                left=r.qty,
                pnl=-r.qty * r.fill * 100 - r.commission,
                cost=r.qty * r.fill * 100,
                t1=None,
            )
            op.setdefault(r.symbol, []).append(l)
            lots.append(l)
        else:
            q = r.qty
            for l in op.get(r.symbol, []):
                k = min(q, l["left"])
                if k > 0:
                    l["left"] -= k
                    l["pnl"] += k * r.fill * 100 - r.commission * k / r.qty
                    l["t1"] = r.time
                    q -= k
            if q > 1e-9:
                print("   sold without a purchase in the file", r.symbol, q, r.time)
    return pd.DataFrame(lots)


def straddles(l):
    """The two legs of a straddle share the underlying, the expiry and the strike, and are bought within ten minutes of each other."""
    l = l.assign(strike=l.sym.str.replace(r"_[CP]_", "_", regex=True)).sort_values("t0")
    out = []
    for k, g in l.groupby("strike"):
        n = (g.t0.diff().dt.total_seconds() > 600).cumsum()
        out.append(
            g.groupby(n)
            .agg(
                pnl=("pnl", "sum"),
                cost=("cost", "sum"),
                legs=("pnl", "size"),
                left=("left", "sum"),
                t0=("t0", "first"),
                t1=("t1", "max"),
                u=("u", "first"),
            )
            .assign(strike=k)
        )
    return pd.concat(out, ignore_index=True).sort_values("t0")


def queued(d):
    """First order of each stock that went to the dark pool. It may have filled later, and that fill is not in the file."""
    t = pd.read_csv(W + f"2026-12-{d}/trades.csv")
    t = t[t.response.astype(str).str.contains("queued_dark") & ~t.symbol.astype(str).str.contains("_20")]
    return pd.to_datetime(t.time, utc=True, format="ISO8601").groupby(t.symbol).min().to_dict()


def stocks(t, stop={}):
    x = t[~t.symbol.str.contains("_20") & ~t.symbol.str.contains("=")]
    out = []
    for s, g in x.groupby("symbol"):
        pos = 0.0
        cash = 0.0
        if s in stop:
            full = g.qty.where(g.side == "buy", -g.qty).sum()
            if abs(full) > 1e-9:
                g = g[g.time < stop[s]]
        for r in g.itertuples():
            q = r.qty if r.side == "buy" else -r.qty
            cash -= r.commission
            if pos * q >= 0:
                pos += q
                cash -= q * r.fill
                continue
            c = min(abs(q), abs(pos)) * np.sign(q)
            cash -= c * r.fill
            pos += c
            rest = q - c
            if abs(pos) < 1e-9:
                out.append((s, cash))
                cash = 0.0
                pos = rest
                cash -= rest * r.fill
        if abs(pos) > 1e-9:
            print("   open at the end", s, pos)
    return pd.DataFrame(out, columns=["u", "pnl"])


def show(n, p):
    print(
        f"{n:14s} trades {len(p):5d} | wins {(p>0).mean():.1%} | avg win {p[p>0].mean():9.0f} | avg loss {p[p<=0].mean():9.0f} | worst {p.min():9.0f} | best {p.max():9.0f} | total {p.sum():11.0f}"
    )


if __name__ == "__main__":
    A = {"S2": [], "S3": [], "S4": [], "S4b": []}
    for d in ("17", "18", "21", "22", "23"):
        t = load(d)
        print(d)
        s2 = stocks(t, queued(d)).pnl
        show("S2", s2)
        A["S2"].append(s2)
        if d == "17":
            continue
        s3 = straddles(options(t, "s3"))
        print("   legs", s3.legs.value_counts().to_dict(), "unsold", int((s3.left > 0).sum()))
        show("S3", s3.pnl)
        A["S3"].append(s3.pnl)
        l = options(t, "s4")
        big = l.t0 >= "2026-12-23 16:18"
        show("S4", l[~big].pnl)
        A["S4"].append(l[~big].pnl)
        print("   unsold", int((l.left > 0).sum()))
        if big.any():
            show("S4 big bets", l[big].pnl)
            A["S4b"].append(l[big].pnl)
    print("ALL")
    [show(k, pd.concat(v)) for k, v in A.items()]
