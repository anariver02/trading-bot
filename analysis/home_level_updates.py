# Which reference stays closer to the home level of the earlier days: a 30-minute average, or a level updated after each jump.
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import *

M = {d: mins(d) for d in DAYS}
rows = []


def land(d):
    m = M[d]
    r = np.log(m).diff()
    g = m.index.to_series().diff().dt.total_seconds() / 60
    o = []
    for u in OP:
        for k in np.where((r[u].abs() > 0.05) & (g <= 3))[0]:
            if k + 3 < len(m):
                o.append((d, u, m[u].iloc[k + 1 : k + 4].median()))
    return pd.DataFrame(o, columns="d u a".split())


L = pd.concat([land(d) for d in DAYS])
allA = []
allL = []
allP = []
for d in DAYS[1:]:
    H = L[L.d < d].groupby("u").a.median()
    m = M[d][OP]
    r = np.log(m).diff()
    g = m.index.to_series().diff().dt.total_seconds() / 60
    avg = m.rolling("30min", min_periods=15).mean()
    live = pd.DataFrame(index=m.index, columns=OP, dtype=float)
    for u in OP:
        h = H[u]
        pend = None
        for k in range(len(m)):
            if pend is not None and k >= pend + 3:
                a = m[u].iloc[pend + 1 : pend + 4].median()
                if abs(a / H[u] - 1) < 0.05:
                    h = a
                pend = None
            live.iloc[k, OP.index(u)] = h
            if abs(r[u].iloc[k]) > 0.06 and g.iloc[k] <= 3:
                pend = k
    q = avg.notna()
    allA.append(((avg / H - 1).abs()).stack())
    allL.append((live / H - 1).abs().stack())
A = pd.concat(allA)
B = pd.concat(allL)
for n, x in [("30-min avg", A), ("live home", B)]:
    print(n, x.quantile([0.5, 0.75, 0.9, 0.95]).round(4).to_dict(), "share>4%", round((x > 0.04).mean(), 3))
