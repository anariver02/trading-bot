# My live S4 bets of 18, 21, 22 and 23 Dec (before the 16:18 sizing test), replayed with each bet at a fixed share of current equity.
# Same entry and exit times and prices as live. With a cap, no order is larger than CAP contracts (1,521 is the largest order that filled live).
import os
import pandas as pd

W = os.path.join(os.environ.get("COMP_DATA", "data"), "")


def bets(d):
    t = pd.read_csv(W + d + "/trades.csv")
    t = t[t.fill.notna()]
    t["time"] = pd.to_datetime(t.time, utc=True, format="ISO8601")
    t = t[t.reason.astype(str).str.startswith("s4")].sort_values("time")
    op = {}
    out = []
    for r in t.itertuples():
        if r.side == "buy":
            if d.endswith("23") and r.time.hour * 60 + r.time.minute >= 978:
                continue
            op.setdefault(r.symbol, []).append(
                dict(t0=r.time, q=r.qty, px=r.fill, left=r.qty, got=0.0, t1=None)
            )
            out.append(op[r.symbol][-1])
            out[-1].update(u=r.symbol.split("_")[0], end=pd.Timestamp(d + " 23:00", tz="UTC"))
        else:
            q = r.qty
            for b in op.get(r.symbol, []):
                k = min(q, b["left"])
                b["left"] -= k
                b["got"] += k * r.fill
                q -= k
                if k > 0:
                    b["t1"] = r.time
    return out


def run(f, B, eq, cap=None, stock=None, total=None):
    ev = sorted(
        [(b["t0"], 1, i) for i, b in enumerate(B)] + [(b["t1"] or b["end"], 0, i) for i, b in enumerate(B)]
    )
    cash = eq
    op = {}
    for _, buy, i in ev:
        b = B[i]
        if buy:
            e = cash + sum(op.values())
            s = f * e  # open bets valued at cost
            if cap:
                s = min(s, cap * b["px"] * 100)
            if stock:
                s = min(s, max(0, stock * e - sum(v for j, v in op.items() if B[j]["u"] == b["u"])))
            if total:
                s = min(s, max(0, total * e - sum(op.values())))
            op[i] = s
            cash -= s
        else:
            s = op.pop(i)
            cash += s * b["got"] / (b["q"] * b["px"])
    return cash


if __name__ == "__main__":
    A = {d: bets("2026-12-" + d) for d in ("18", "21", "22", "23")}
    print(
        "live profit",
        round(sum(b["got"] - b["q"] * b["px"] for B in A.values() for b in B) * 100),
        "largest order",
        max(b["q"] for B in A.values() for b in B),
    )
    for f in (0.001, 0.005, 0.01):
        print("22 Dec from $1M", f, "%.3g" % run(f, A["22"], 1e6))
    ALL = sum(A.values(), [])
    for cap in (50, 100, 1521):
        print(
            "18 to 23 Dec from $1.055M, cap",
            cap,
            "%.4g" % run(0.0005, ALL, 1_055_073, cap, 0.0025, 0.006),
            "| without the limits per stock and in total",
            "%.4g" % run(0.0005, ALL, 1_055_073, cap),
        )
