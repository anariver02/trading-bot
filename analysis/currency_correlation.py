# Correlation of the slower currency rule with the bot's PnL, over one and ten minutes
from currencies import *

for k in range(1, 6):
    x = D[DAYS[k]]
    s = pd.Series(pnl(x, home_rule(x, home(k))).sum(1), index=x.t[x.dec]).cumsum()
    e = pd.read_csv(W + DAYS[k] + "/equity.csv")
    e.index = pd.to_datetime(e.time, utc=True, format="ISO8601")
    e = e.sort_index().equity
    print(
        DAYS[k],
        {
            w: round(
                pd.concat([v.resample(w).last().ffill().diff() for v in (s, e)], axis=1)
                .dropna()
                .corr()
                .iloc[0, 1],
                2,
            )
            for w in ("1min", "10min")
        },
    )
