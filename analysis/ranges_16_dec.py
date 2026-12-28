# 16 Dec: how much the S3 and S4 replays change with the details of the test. Uses the rules of check_16_dec.py.
# Run: python3 ranges_16_dec.py tape_2026-12-16.csv prices_2026-12-15.csv
import numpy as np
import pandas as pd
import check_16_dec as c

home = c.home_landing
k = lambda x: float(str(x).strip("+$k"))


def s3_at(second):  # S3 checked at a given second of every minute, on the latest quote known by then
    t = pd.date_range(c.Q.index[0].floor("1min"), c.Q.index[-1], freq="1min") + pd.Timedelta(seconds=second)
    i = c.Q.index.searchsorted(t, side="right") - 1
    keep = c.LAST
    c.LAST = np.unique(i[i >= 0])
    try:
        return k(c.s3(2)[0])
    finally:
        c.LAST = keep


def s4(
    strike=0.05, days=7, fill=1
):  # S4 with another strike, days to expiry or fill (number of quotes after the decision)
    M = c.m16[c.OPT].reindex(c.Q.index[c.LAST].floor("1min"))
    total = 0
    for u in c.OPT:
        S, T = c.Q[u].values, days / 365 - c.years
        op, parked = [], []
        for n, i in enumerate(c.LAST):
            f = min(i + fill, len(S) - 1)
            px = M[u].iloc[n]
            gap = px / home[u] - 1
            val = lambda o: max(c.bs(S[f], o[0], T[f], c.IV[u], o[1]) - 0.01, 0)
            worth = [(o, val(o)) for o in op + parked]
            op = [o for o, v in worth if v >= 0.05]
            parked = [o for o, v in worth if v < 0.05]
            if op and (abs(gap) < 0.015 or gap < 0 and op[0][1] == "P" or gap > 0 and op[0][1] == "C"):
                total += sum(val(o) - o[2] for o in op)
                op = []
                continue
            if not op and abs(gap) > 0.04:
                kind = "P" if gap > 0 else "C"
                K = px * (1 - strike if kind == "P" else 1 + strike)
                op = [(K, kind, c.bs(S[f], K, T[f], c.IV[u], kind) + 0.01)]
        total += sum(max(c.bs(S[-1], o[0], T[-1], c.IV[u], o[1]) - 0.01, 0) - o[2] for o in op + parked)
    return round(total / 10, 1)


if __name__ == "__main__":
    v = [s3_at(s) for s in range(60)]
    print(
        "S3 at 2x by second of the minute, $k: lowest",
        min(v),
        "highest",
        max(v),
        "median",
        np.median(v),
        "| last quote of the minute",
        c.s3(2)[0],
    )
    one = {
        "as described": s4(),
        "strike 4%": s4(strike=0.04),
        "strike 6%": s4(strike=0.06),
        "filled at once": s4(fill=0),
        "filled two quotes later": s4(fill=2),
        "three quotes later": s4(fill=3),
        "6.5 days to expiry": s4(days=6.5),
        "7.9 days": s4(days=7.9),
    }
    print("S4, one change at a time, $k:", one, "| lowest", min(one.values()), "highest", max(one.values()))
