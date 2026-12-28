# The search of currencies_known_on_17_dec.py with the partial 16 Dec log added, and again without 15 Dec.
# Rules are chosen with data up to 17 Dec and then run untouched on 18, 21, 22 and 23 Dec.
from currencies import *

A = ["2026-12-15", "2026-12-16"] + DAYS[1:]
X = {d: D.get(d) or Day(d) for d in A}


def variants():
    for g in [(w, e, l) for w in (5, 10, 20) for e in (20, 30, 40, 50) for l in (0, 10, 20) if l < e]:
        yield ("home",) + g, lambda x, h, g=g: home_rule(x, h, *g)
    for g in itertools.product([5, 10], [10, 20, 30, 60], [10, 20, 30]):
        yield ("trend",) + g, lambda x, h, g=g: trend(x, *g)
    for m, v in [(10, 30), (30, 30), (60, 60), (120, 120)]:
        yield ("s1med", m, v), lambda x, h, m=m, v=v: s1(x, m, v, True)
    yield ("s1",), lambda x, h: s1(x)


def level(days):
    return np.median(np.vstack([X[d].med[10] for d in days]), axis=0)


def search(first, score):
    V = dict(variants())
    use = [d for d in A if d >= first]
    hm = {d: level([q for q in use if q < d]) for d in use if d > first}
    val = {k: {d: float(pnl(X[d], f(X[d], hm[d])).sum()) for d in use if d > first} for k, f in V.items()}
    o = sorted(val, key=lambda k: -sum(val[k][d] for d in score))
    print("home from", first, "| chosen on", score, "|", len(o), "variants")
    for k in o[:3]:
        print(
            "  ",
            k,
            "chosen on",
            round(sum(val[k][d] for d in score)),
            {d[-2:]: round(v) for d, v in val[k].items()},
            "after",
            round(sum(val[k][d] for d in A[3:])),
        )
    print("   best non-home", next((k, round(sum(val[k][d] for d in score))) for k in o if k[0] != "home"))
    b = val[("home", 10, 30, 10)]
    print("   rule of B.5", {d[-2:]: round(v) for d, v in b.items()})


search(A[0], [A[1], A[2]])
search(A[0], [A[2]])
search(A[1], [A[2]])
for d in A:
    print(d, "home that day", np.exp(level([d]) / 1e4).round(4))
