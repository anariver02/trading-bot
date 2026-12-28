# 16 Dec (partial day, 11:39 to 15:00 UK), tested with home levels from 15 Dec only: jumps, Dickey-Fuller, gaps, and the figure.
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io
import contextlib

with contextlib.redirect_stdout(io.StringIO()):
    import landings as L
    import random_walk_test as R
from load import *

d = "2026-12-16"
m = mins(d)
h = L.H["2026-12-17"]
L.M[d] = R.M[d] = m
R.H[d] = h  # H for 17 Dec comes from 15 Dec only
e = L.landings(d, 0.06, OP)
hh = e.u.map(h)
b = e.before / hh - 1
a = e.after / hh - 1
k = b.abs() > 0.04
print(
    "jumps",
    k.sum(),
    "towards home",
    (np.sign(e.r) == -np.sign(b))[k].sum(),
    "within 2%",
    (a[k].abs() < 0.02).sum(),
)
print(R.day(("4 option stocks", OP, d)))
import matplotlib

matplotlib.use("Agg")
import glob
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager as fm

ssp = glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/adobe/sourcesanspro/SourceSansPro-*.otf")
for f in ssp:
    fm.fontManager.addfont(f)
plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "Source Sans Pro" if ssp else "DejaVu Sans",
        "text.color": "#191919",
        "axes.labelcolor": "#666666",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.edgecolor": "#e6e6e6",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 3,
        "axes.axisbelow": True,
    }
)
fig, ax = plt.subplots(1, 4, figsize=(6.3, 1.8), sharey=True)
for x, u in zip(ax, OP):
    x.axhspan(-4, 4, color="#f2f2f2", lw=0)
    x.plot(m.index, (m[u] / h[u] - 1) * 100, color="#257de0", lw=0.9)
    q = e[k & (e.u == u)]
    x.scatter(q.t, (q.after / h[u] - 1) * 100, s=16, color="#191919", zorder=3)
    x.set_title(u, fontsize=8)
    x.xaxis.set_major_locator(mdates.HourLocator())
    x.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
ax[0].set_ylabel("% from home", fontsize=7.5)
ax[0].set_ylim(-25, 25)
fig.tight_layout(w_pad=0.5)
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"), exist_ok=True)
fig.savefig(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "16_december.pdf"),
    bbox_inches="tight",
    pad_inches=0.02,
)
