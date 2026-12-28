# Jumps before and after, by day (Figure 1 of the journal). Distance from home before and after each one-minute jump above 6% that started more than 4% away.
# Home levels come from the earlier days only (see landings.py).
import sys
import os
import io
import contextlib
import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    from landings import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

ssp = glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/adobe/sourcesanspro/SourceSansPro-*.otf")
for f in ssp:
    fm.fontManager.addfont(f)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "Source Sans Pro" if ssp else "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": GRID,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 3 if ssp else 42,
    }
)
LBL = {"17": "Thu 17 Dec", "18": "Fri 18 Dec", "21": "Mon 21 Dec", "22": "Tue 22 Dec", "23": "Wed 23 Dec"}
fig, axs = plt.subplots(1, 5, figsize=(6.3, 2.5), sharey=True)
for ax, d in zip(axs, FULL[1:]):
    e = landings(d, 0.06, OP)
    h = e.u.map(H[d])
    b = 100 * (e.before / h - 1)
    a = 100 * (e.after / h - 1)
    k = b.abs() > 4
    b, a = b[k], a[k]
    ax.axhspan(-2, 2, color="#ececec", lw=0)
    for x, y in zip(b, a):
        ax.plot([0, 1], [x, y], color="#257de0", lw=0.8, alpha=0.55, zorder=2)
    ax.scatter([0] * len(b), b, s=9, color="#257de0", zorder=3)
    ax.scatter([1] * len(a), a, s=9, color="#257de0", zorder=3)
    ax.set_title(f"{LBL[d[-2:]]}\n{len(b)} jumps", fontsize=8, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Before", "After"])
    ax.set_xlim(-0.2, 1.2)
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("Distance from home (%)")
fig.tight_layout(w_pad=0.5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(out, exist_ok=True)
fig.savefig(out + "/jumps_home.pdf", bbox_inches="tight", pad_inches=0.02)
