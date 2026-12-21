# -*- coding: utf-8 -*-
"""
Draws Figure 3 (delay and false alarms by detector and drift type) and
Figure 4 (missed drift rate against false alarms over the parameter sweep)
from raw_alarms.csv.

    python make_figures.py [path/to/raw_alarms.csv] [output folder]
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A

RAW = sys.argv[1] if len(sys.argv) > 1 else "raw_alarms.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
raw = pd.read_csv(RAW, keep_default_na=False)
NAME = {"PageHinkley": "Page–Hinkley"}

# ---------------- Figure 3 ----------------
m = A.metrics(raw[raw.is_default == 1])
t23 = A.table23(m)
TCOL = {"abrupt": "#3B6FB6", "gradual": "#D97F30", "recurring": "#4E9C63"}
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 4.4), sharex=True, gridspec_kw={"hspace": 0.28})
x = np.arange(len(A.DET)); bw = 0.26
for j, t in enumerate(A.TYPES):
    mu = np.array([t23[(d, t)]["delay"][0] for d in A.DET]); sd = np.array([t23[(d, t)]["delay"][1] for d in A.DET])
    fa = np.array([t23[(d, t)]["fa"] for d in A.DET])
    xx = x + (j - 1) * bw
    ok = ~np.isnan(mu)
    lo = np.minimum(sd[ok], mu[ok])                      # error bar clipped at zero
    a1.bar(xx[ok], mu[ok], bw, color=TCOL[t], edgecolor="black", linewidth=0.5, label=t.capitalize(), zorder=2)
    a1.errorbar(xx[ok], mu[ok], yerr=[lo, sd[ok]], fmt="none", ecolor="black", elinewidth=0.8, capsize=2.5, zorder=3)
    for xi in xx[~ok]:
        a1.text(xi, 40, "no detection", rotation=90, ha="center", va="bottom", fontsize=8, color="0.35", style="italic")
    a2.bar(xx, fa, bw, color=TCOL[t], edgecolor="black", linewidth=0.5, zorder=2)
a1.set_ylabel("detection delay\n(samples)"); a2.set_ylabel("false alarms\nper run")
a1.set_ylim(0, 980); a2.set_ylim(0, 6.4)
for a in (a1, a2):
    a.yaxis.grid(True, color="0.92", linewidth=0.6, zorder=0)
a1.text(-0.02, 1.02, "(a)", transform=a1.transAxes, ha="left", va="bottom")
a2.text(-0.02, 1.02, "(b)", transform=a2.transAxes, ha="left", va="bottom")
a2.set_xticks(x); a2.set_xticklabels([NAME.get(d, d) for d in A.DET])
a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=3, frameon=False)
fig.savefig(os.path.join(OUT, "delay_false_alarms.png"))
plt.close(fig)

# ---------------- Figure 4 ----------------
ms = A.metrics(raw)
summ = (ms.groupby(["detector", "value", "drift_type"])
          .agg(missed=("missed", "sum"), n=("n_truth", "sum"), fa=("fa", "mean")).reset_index())
summ["miss_pct"] = 100 * summ.missed / summ.n
COL = {"ADWIN": "#0072B2", "DDM": "#E69F00", "HDDM_W": "#009E73", "KSWIN": "#CC79A7", "PageHinkley": "#D55E00"}
MK = {"ADWIN": "o", "DDM": "s", "HDDM_W": "^", "KSWIN": "D", "PageHinkley": "v"}
DEF = {"ADWIN": 0.002, "DDM": 3.0, "HDDM_W": 0.001, "KSWIN": 0.005, "PageHinkley": 50.0}
FLOOR = 0.01
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7})
fig, axes = plt.subplots(1, 3, figsize=(6.1, 2.55), sharey=True, gridspec_kw={"wspace": 0.08})
titles = {"abrupt": "Abrupt drift", "gradual": "Gradual drift", "recurring": "Recurring drift"}
for ax, ty, letter in zip(axes, A.TYPES, "abc"):
    for ref in (1, 3):
        ax.axvline(ref, color="0.85", lw=0.6, zorder=0)
    for d in A.DET:
        s = summ[(summ.detector == d) & (summ.drift_type == ty)].sort_values("value")
        xv = np.maximum(s.fa.values, FLOOR); yv = s.miss_pct.values
        ax.plot(xv, yv, color=COL[d], lw=1.0, zorder=2)
        for xi, yi, v, fa0 in zip(xv, yv, s.value.values, s.fa.values):
            dflt = np.isclose(v, DEF[d])
            ax.plot(xi, yi, marker=MK[d], ms=5.5 if dflt else 3.6, mfc="white" if fa0 == 0 else COL[d],
                    mec="black" if dflt else COL[d], mew=0.9 if dflt else 0.8, zorder=3)
    ax.set_xscale("log"); ax.set_xlim(0.007, 120)
    ax.xaxis.set_major_locator(FixedLocator([FLOOR, 0.1, 1, 10, 100]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0", "0.1", "1", "10", "100"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(-4, 104)
    ax.set_title(titles[ty], loc="left")
    ax.text(-0.22 if letter == "a" else -0.12, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
axes[0].set_ylabel("Missed drift rate (%)")
axes[1].set_xlabel("False alarms per run (log scale)")
axes[0].text(0.012, 3, "better ↙", fontsize=7, color="0.35", ha="left", va="bottom")
handles = [plt.Line2D([], [], color=COL[d], marker=MK[d], lw=1.0, ms=4, label=NAME.get(d, d)) for d in A.DET]
handles.append(plt.Line2D([], [], color="0.4", marker="o", lw=0, ms=5.5, mfc="white", mec="black", mew=0.9, label="default setting"))
fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.13), frameon=False,
           handlelength=1.6, columnspacing=1.0, fontsize=7)
fig.savefig(os.path.join(OUT, "tradeoff.png"))
plt.close(fig)
print("saved:", sorted(os.listdir(OUT)))
