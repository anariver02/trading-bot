# 62 currency variants judged with the 15 and 17 Dec prices only, and the best one then run untouched on the later days.
from currencies import *

d15, d17 = D[DAYS[0]], D[DAYS[1]]
later = [2, 3, 4, 5]
C = {}
for g in [(w, e, l) for w in (5, 10, 20) for e in (20, 30, 40, 50) for l in (0, 10, 20) if l < e]:
    C[("home",) + g] = (
        pnl(d17, home_rule(d17, home(1), *g)).sum(),
        [pnl(D[DAYS[k]], home_rule(D[DAYS[k]], home(k), *g)).sum() for k in later],
    )
for g in itertools.product([5, 10], [10, 20, 30, 60], [10, 20, 30]):
    C[("trend",) + g] = (
        pnl(d17, trend(d17, *g)).sum(),
        [pnl(D[DAYS[k]], trend(D[DAYS[k]], *g)).sum() for k in later],
    )
for m, v in [(10, 30), (30, 30), (60, 60), (120, 120)]:
    C[("s1med", m, v)] = (
        pnl(d17, s1(d17, m, v, True)).sum(),
        [pnl(D[DAYS[k]], s1(D[DAYS[k]], m, v, True)).sum() for k in later],
    )
C[("s1",)] = (pnl(d17, s1(d17)).sum(), [pnl(D[DAYS[k]], s1(D[DAYS[k]])).sum() for k in later])
o = sorted(C, key=lambda k: -C[k][0])
print(len(C))
for k in o[:3]:
    print(k, round(C[k][0]), [round(x) for x in C[k][1]], round(sum(C[k][1])))
print("best non-home", next((k, round(C[k][0])) for k in o if k[0] != "home"))
h = [sum(C[k][1]) for k in C if k[0] == "home"]
print("home variants, total of 18-23 Dec: min median max", round(min(h)), round(np.median(h)), round(max(h)))
