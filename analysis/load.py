# Reads the recorded prices. Used by most of the other scripts.
# COMP_DATA is the folder with one subfolder per trading day.
import pandas as pd
import numpy as np
import os
from functools import lru_cache

W = os.path.join(os.environ.get("COMP_DATA", "data"), "")
DAYS = ["2026-12-15", "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23"]
HOME = {"SPY": 680.0, "AAPL": 269.0, "MSFT": 514.0, "NVDA": 203.0}
OP = list(HOME)
S18 = "SPY QQQ IWM EEM XLE XLF GLD TLT HYG USO AAPL MSFT NVDA AMZN META GOOGL TSLA JPM".split()


def ticks(d):
    """Every quote of one day, one column per symbol. 15 December has its own file format."""
    if d.endswith("15"):
        p = pd.read_csv(W + d + "/prices.csv")
        p.index = pd.to_datetime(p.time_uk, utc=True)
        return p[S18].astype(float)
    t = pd.read_csv(W + d + "/tape.csv", low_memory=False)
    t["time"] = pd.to_datetime(t.time, utc=True, format="ISO8601", errors="coerce")
    t["mid"] = pd.to_numeric(t.mid, errors="coerce")
    t = t.dropna(subset=["time", "mid"])
    return t.pivot_table(index="time", columns="symbol", values="mid", aggfunc="last").sort_index()[S18]


@lru_cache(maxsize=None)
def mins(d):
    """Price of each minute, as the median of its quotes."""
    return ticks(d).resample("1min").median().dropna(how="all")
