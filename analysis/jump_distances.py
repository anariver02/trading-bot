# The jump test with other distances, and with a home level updated after each jump.
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import *

M = {d: mins(d) for d in DAYS}


def J(d, th, look=1):
    m = M[d]
    r = np.log(m).diff()
    g = m.index.to_series().diff().dt.total_seconds() / 60
    o = []
    for u in OP:
        for k in np.where((r[u].abs() > th) & (g <= 3))[0]:
            if k + 3 < len(m):
                o.append(
                    (d, k, m.index[k], u, m[u].iloc[k - 1], m[u].iloc[k + 1 : k + 4].median(), r[u].iloc[k])
                )
    return pd.DataFrame(o, columns="d k t u b a r".split())


L5 = pd.concat([J(d, 0.05) for d in DAYS])
H = {d: L5[L5.d < d].groupby("u").a.median() for d in DAYS[1:]}


def ev(th, far, near, mode):
    tot = tw = ld = 0
    eps = 0
    per = []
    bad = []
    for d in DAYS[1:]:
        e = J(d, th).sort_values("t")
        n = t_ = l = 0
        ts = []
        home = H[d].copy()
        pend = []
        for x in e.itertuples():
            if mode == "live":
                for p in [p for p in pend if p[0] < x.k]:
                    home[p[1]] = p[2]
                pend = [p for p in pend if p[0] >= x.k]
            h = home[x.u]
            if abs(x.b / h - 1) > far:
                n += 1
                T = np.sign(x.r) == -np.sign(x.b / h - 1)
                t_ += T
                W = abs(x.a / h - 1) < near
                l += W
                ts.append(x.t)
                if not (T and W):
                    bad.append(
                        (d[-2:], str(x.t)[11:16], x.u, round(x.b, 1), round(x.a, 1), round(h, 1), T, W)
                    )
            if mode == "live" and abs(x.a / H[d][x.u] - 1) < 0.05:
                pend.append((x.k + 3, x.u, x.a))
        s = pd.Series(sorted(ts))
        eps += int((s.diff().dt.total_seconds() > 300).sum() + 1) if len(s) else 0
        tot += n
        tw += t_
        ld += l
        per.append((d[-2:], n, t_, l))
    return tot, tw, ld, eps, per, bad


for mode in ["prior", "live"]:
    r = ev(0.06, 0.04, 0.02, mode)
    print(mode, r)
    for th in [0.04, 0.05, 0.06, 0.07, 0.08, 0.1]:
        print(" jump", th, ev(th, 0.04, 0.02, mode)[:4])
    for f in [0.02, 0.03, 0.04, 0.05, 0.06]:
        print(" far", f, ev(0.06, f, 0.02, mode)[:4])
    for n in [0.01, 0.015, 0.02, 0.03]:
        print(" near", n, ev(0.06, 0.04, n, mode)[:4])
print(pd.DataFrame({d[-2:]: H[d] for d in H}).round(1))
# landing spread vs home, after-landing 1-min noise
a = [abs(np.log(M[d][u]).diff()).dropna() for d in DAYS for u in OP]
a = pd.concat(a)
print(
    "1min |move| quantiles",
    a.quantile([0.5, 0.8, 0.9, 0.95, 0.99]).round(4).to_dict(),
    "share>6%",
    (a > 0.06).mean(),
    "share>4%",
    (a > 0.04).mean(),
)
# jumps between 3% and 6%
print("hist", np.histogram(a, [0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.2, 0.5]))
x = pd.concat([abs(L5[(L5.d == d)].a / L5[L5.d == d].u.map(H[d]) - 1) for d in DAYS[1:]])
print("landing dist q", x.quantile([0.5, 0.8, 0.9, 0.95, 0.99]).round(4).to_dict())
