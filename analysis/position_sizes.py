# Size of each S3 straddle and S4 bet per day, as a share of the equity at the open (23 Dec up to the 16:18 test).
import os
import pandas as pd

W = os.path.join(os.environ.get("COMP_DATA", "data"), "")
EQ = {"18": 1055073, "21": 1673789, "22": 3348085, "23": 5259671}
for d, e in EQ.items():
    t = pd.read_csv(W + f"2026-12-{d}/trades.csv")
    t = t[t.fill.notna() & (t.side == "buy")].copy()
    t["time"] = pd.to_datetime(t.time, utc=True, format="ISO8601")
    t["cost"] = t.qty * t.fill * 100
    t["u"] = t.symbol.str.split("_").str[0]
    if d == "23":
        t = t[t.time < "2026-12-23 16:18"]
    s4 = t[t.reason.astype(str).str.startswith("s4")]
    s3 = t[t.reason.astype(str).str.startswith("s3") & t.symbol.str.contains("_")]
    # the two legs of a straddle are bought within seconds of each other
    st = (
        s3.sort_values("time")
        .groupby("u")
        .apply(
            lambda g: g.groupby((g.time.diff().dt.total_seconds() > 30).cumsum()).agg(
                cost=("cost", "sum"), legs=("cost", "size"), q=("qty", "first")
            ),
            include_groups=False,
        )
    )
    st = st[st.legs == 2]
    print(
        d,
        "S3 straddles",
        len(st),
        "by contracts",
        st.groupby("q").cost.agg(["size", "median"]).round().to_dict("index"),
        "median $",
        round(st.cost.median()),
        f"{st.cost.median()/e:.2%}",
        "| S4 bets",
        len(s4),
        "by contracts",
        s4.groupby("qty").cost.agg(["size", "median"]).round().to_dict("index"),
        "median $",
        round(s4.cost.median()),
        f"{s4.cost.median()/e:.3%}",
    )
