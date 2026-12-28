# The jump test. For each one-minute jump that starts more than 4% from home, does it go towards home and does it
# land within 2% of it? Home is the median landing level of the earlier days only.
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import *

rng = np.random.default_rng(1)
FULL = DAYS
M = {d: mins(d) for d in DAYS}


def landings(d, th=0.05, syms=S18):
    m = M[d]
    r = np.log(m).diff()
    g = m.index.to_series().diff().dt.total_seconds() / 60
    out = []
    for u in syms:
        for k in np.where((r[u].abs() > th) & (g <= 3))[0]:
            if k + 3 < len(m):
                out.append(
                    (d[-2:], m.index[k], u, m[u].iloc[k - 1], m[u].iloc[k + 1 : k + 4].median(), r[u].iloc[k])
                )
    return pd.DataFrame(out, columns="d t u before after r".split())


L = pd.concat([landings(d) for d in DAYS])
# landing level by day (robust: median)
print(
    L[L.u.isin(OP)]
    .pivot_table(index="u", columns="d", values="after", aggfunc=["median", "count"])
    .round(1)
    .to_string()
)
# home from prior days only (walk forward), all 18
H = {}
for i, d in enumerate(DAYS):
    if i == 0:
        continue
    prev = L[L.d.isin([x[-2:] for x in DAYS[:i]])]
    H[d] = prev.groupby("u").after.median()
P = pd.DataFrame({d[-2:]: H[d] for d in H})
print(P.round(1).to_string())
for th in [0.05, 0.06]:
    for d in FULL[1:]:
        for nm, sy in [("4", OP), ("18", S18)]:
            e = landings(d, th, sy)
            h = e.u.map(H[d])
            ok = h.notna()
            e = e[ok]
            h = h[ok]
            b = e.before / h - 1
            a = e.after / h - 1
            far = b.abs() > 0.04
            e = e[far]
            b = b[far]
            a = a[far]
            toward = np.sign(e.r) == -np.sign(b)
            land = a.abs() < 0.02
            t = e.t.sort_values()
            cl = (t.diff().dt.total_seconds() / 60 > 5).cumsum()
            e = e.assign(tw=toward, ld=land, cl=cl)
            c = e.groupby("cl").tw.mean()
            print(
                th,
                d,
                nm,
                "jumps from >4%% away: %d, toward home %d (%.0f%%), landed within 2%%: %d (%.0f%%); episodes %d, majority toward %d"
                % (
                    len(e),
                    toward.sum(),
                    100 * toward.mean(),
                    land.sum(),
                    100 * land.mean(),
                    len(c),
                    (c > 0.5).sum(),
                ),
            )
