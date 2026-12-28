# Jump thresholds from 3% to 10%: share that end at home, returns home that are caught, and longest wait between jumps.
import sys
import os
import io
import contextlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    from landings import *
print(
    "noise: 1.4826*MAD pooled per day %",
    {d[-2:]: round(float((1.4826 * np.log(M[d][OP]).diff().abs().median() * 100).mean()), 2) for d in FULL},
)
HM = pd.Series(HOME)


def info(d, syms=OP):
    m = M[d][syms]
    x = np.log(m / HM.reindex(syms)) if syms == OP else np.log(m / H[d].reindex(syms))
    r = np.log(m).diff()
    g = m.index.to_series().diff().dt.total_seconds() / 60
    return m, x, r, g


rows = []
for th in [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10]:
    for grp, ds in [
        ("dev 15-21", ["2026-12-15", "2026-12-17", "2026-12-18", "2026-12-21"]),
        ("test 22,23", ["2026-12-22", "2026-12-23"]),
        ("all", FULL),
    ]:
        n = home = 0
        tot = hit = hit2 = 0
        mg = []
        for d in ds:
            m, x, r, g = info(d)
            X = x.values
            R = r.values
            G = g.values
            R2 = np.vstack([np.full((2, 4), np.nan), X[2:] - X[:-2]])
            f1 = (np.abs(R) > th) & (G[:, None] <= 3)
            for k, u in zip(*np.where(f1)):
                if k + 3 >= len(X):
                    continue
                n += 1
                home += abs(np.median(X[k + 1 : k + 4, u])) < 0.02 or abs(X[k, u]) < 0.02
            # returns home whatever the size of the jump: more than 4% away, then near home within two minutes
            for u in range(4):
                k = 1
                while k < len(X) - 1:
                    if (
                        abs(X[k - 1, u]) > 0.04
                        and G[k] <= 3
                        and (abs(X[k, u]) < 0.015 or abs(X[k + 1, u]) < 0.015)
                    ):
                        tot += 1
                        hit += f1[k : k + 2, u].any()
                        hit2 += (np.abs(R2[k : k + 3, u]) > th).any() or f1[k : k + 2, u].any()
                        k += 5
                    else:
                        k += 1
            for w in (1, 2):
                fl = (
                    (np.abs(R) > th).any(1)
                    if w == 1
                    else ((np.abs(R) > th).any(1) | (np.abs(R2) > th).any(1))
                )
                t = [m.index[0]] + list(m.index[fl]) + [m.index[-1]]
                mg.append(
                    (
                        d[-2:],
                        w,
                        int(
                            max(np.diff(t)) / np.timedelta64(1, "m")
                            if 0
                            else max((b - a).total_seconds() / 60 for a, b in zip(t, t[1:]))
                        ),
                    )
                )
        rows.append(
            (
                th,
                grp,
                n,
                round(100 * home / n),
                tot,
                round(100 * hit / tot),
                round(100 * hit2 / tot),
                max(v for _, w, v in mg if w == 1),
                max(v for _, w, v in mg if w == 2),
            )
        )
print(
    pd.DataFrame(rows, columns="th group jumps pct_home resets caught1m caught2m maxgap1 maxgap2".split())
    .sort_values("group")
    .to_string(index=False)
)
# longest gap when a snap is a return home (from more than 4% away to within 1.5%, in two minutes at most)
for d in FULL:
    m, x, r, g = info(d)
    X = x.values
    G = g.values
    T = []
    for u in range(4):
        k = 1
        while k < len(X) - 1:
            if abs(X[k - 1, u]) > 0.04 and G[k] <= 3 and (abs(X[k, u]) < 0.015 or abs(X[k + 1, u]) < 0.015):
                T.append(m.index[k])
                k += 5
            else:
                k += 1
    t = [m.index[0]] + sorted(T) + [m.index[-1]]
    print(
        d,
        "longest gap between returns home, minutes",
        max((b - a).total_seconds() / 60 for a, b in zip(t, t[1:])),
    )
