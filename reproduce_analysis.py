# -*- coding: utf-8 -*-
"""
Recomputes every statistic reported in the revised manuscript from
raw_alarms.csv (no detector is re-run).

    python reproduce_analysis.py  [path/to/raw_alarms.csv]  [output folder]

Outputs (CSV): table2_3_default.csv, friedman_tests.csv, friedman_40_pairs.csv, art_default.csv,
art_leave_one_generator_out.csv, sensitivity_default.csv, sensitivity_tests.csv,
gradual_miss_decomposition.csv, ddm_gradual_alarms.csv, sweep_summary.csv, matched_fa.csv.  Requires numpy, pandas, scipy, statsmodels.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A

RAW = sys.argv[1] if len(sys.argv) > 1 else "raw_alarms.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "reproduced"
os.makedirs(OUT, exist_ok=True)
raw = pd.read_csv(RAW, keep_default_na=False)
dflt = raw[raw.is_default == 1]

# --- Tables 2-3, and Friedman / Holm tests within each drift type (Table 4) ---
m = A.metrics(dflt)
t23 = A.table23(m)
pd.DataFrame([dict(detector=d, drift_type=t, mean_delay=v["delay"][0], sd_delay=v["delay"][1], n_detected=v["n_det"],
                   missed_pct=v["miss"], fa_per_run=v["fa"]) for (d, t), v in t23.items()]
             ).to_csv(os.path.join(OUT, "table2_3_default.csv"), index=False)
rows = []
for col in ["miss_rate", "fa", "pen_delay"]:
    for types in [[t] for t in A.TYPES]:
        f = A.friedman(m, col, types)
        rows.append(dict(response=col, drift_types="+".join(types), chi2=f["chi2"], p=f["p"], W=f["W"],
                         **{"rank_" + d: f["ranks"][d] for d in A.DET},
                         holm_significant="; ".join(f"{a}-{b} ({p:.3g})" for (a, b), p in A.holm_pairs(m, col, types) if p < 0.05)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "friedman_tests.csv"), index=False)

# --- Section 5.2: pooled tests with the 40 (generator, seed) pairs as blocks (main pooled analysis) ---
rows = []
for col in ["miss_rate", "fa", "pen_delay"]:
    f = A.friedman_pairs(m, col)
    rows.append(dict(response=col, blocks=f["n"], chi2=f["chi2"], p=f["p"], W=f["W"],
                     **{"rank_" + d: f["ranks"][d] for d in A.DET},
                     holm=", ".join(f"{a}-{b} ({q:.3g})" for (a, b), q in f["holm"])))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "friedman_40_pairs.csv"), index=False)

# --- Table 5: ART ANOVA with (generator, seed) as subject, split-plot check, paired permutation test ---
rows = []
for col in ["miss_rate", "fa", "pen_delay"]:
    within = A.art_within(m, col)
    split = {"drift_type": A.art_main(m, col, "drift_type"), "detector": A.art_main(m, col, "detector"),
             "interaction": A.art_interaction(m, col)}
    perm = A.perm_interaction_paired(m, col, n_perm=4999, seed=1)
    for e in ["drift_type", "detector", "interaction"]:
        w = within[e]
        rows.append(dict(response=col, effect=e, F=w["F"], df1=w["df1"], df2=w["df2"], p=w["p"], p_gg=w["p_gg"], eta_p2=w["eta_p2"],
                         p_split_plot=split[e]["p"], perm_p_paired=perm if e == "interaction" else np.nan))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "art_default.csv"), index=False)

# --- Section 5.3: ART interaction with one generator left out at a time ---
rows = []
for drop in sorted(m.generator.unique()):
    mm = m[m.generator != drop]
    for col in ["miss_rate", "fa", "pen_delay"]:
        wi = A.art_within(mm, col)["interaction"]
        rows.append(dict(left_out=drop, response=col, F=wi["F"], p=wi["p"], p_gg=wi["p_gg"], eta_p2=wi["eta_p2"]))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "art_leave_one_generator_out.csv"), index=False)

# --- Table 6: tolerance-window width and gradual anchor ---
SETTINGS = {"Δ=500": (500, 0), "Δ=1000 (main)": (1000, 0), "Δ=2000": (2000, 0),
            "gradual anchored at t*−w/2, Δ=1000": (1000, -1000),
            "gradual anchored at t*−w/2, Δ=2000": (2000, -1000)}
cells, tests = [], []
for name, (tol, shift) in SETTINGS.items():
    mm = A.metrics(dflt, tol=tol, gradual_anchor_shift=shift)
    g = mm.groupby(["detector", "drift_type"]).agg(missed=("missed", "sum"), n=("n_truth", "sum"), fa=("fa", "mean"))
    for (d, t), r in g.iterrows():
        cells.append(dict(setting=name, detector=d, drift_type=t, miss=100 * r.missed / r.n, fa=r.fa))
    rec = dict(setting=name)
    for col in ["miss_rate", "fa", "pen_delay"]:
        wi = A.art_within(mm, col)["interaction"]
        rec[col + "_p"], rec[col + "_p_gg"] = wi["p"], wi["p_gg"]
        rec[col + "_p_split"] = A.art_interaction(mm, col)["p"]
    tests.append(rec)
pd.DataFrame(cells).to_csv(os.path.join(OUT, "sensitivity_default.csv"), index=False)
pd.DataFrame(tests).to_csv(os.path.join(OUT, "sensitivity_tests.csv"), index=False)

# --- Section 5.4: gradual misses under the main convention and alarms near the transition centre (t* = 10,000) ---
rows = []
for det in A.DET:
    s = dflt[(dflt.drift_type == "gradual") & (dflt.detector == det)]
    miss = early = late = near = 0
    for r in s.itertuples(index=False):
        al = A.parse(r.alarms)
        if any(10000 < a <= 11000 for a in al):       # detected under the main convention
            continue
        miss += 1
        early += any(9000 < a <= 10000 for a in al)    # alarm in the 1,000 samples before the centre
        late += any(11000 < a <= 12000 for a in al)    # alarm 1,000-2,000 samples after the centre
        near += any(9000 < a <= 12000 for a in al)     # alarm from 1,000 before to 2,000 after the centre
    rows.append(dict(detector=det, missed=miss, alarm_1000_before_centre=early,
                     alarm_1000_to_2000_after_centre=late, alarm_1000_before_to_2000_after=near))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "gradual_miss_decomposition.csv"), index=False)

# --- Section 5.5: alarms of DDM on the gradual streams at each drift threshold ---
rows = []
for v in sorted(raw[raw.detector == "DDM"].value.unique()):
    s = raw[(raw.detector == "DDM") & (raw.value == v) & (raw.drift_type == "gradual")]
    al = [a for x in s.alarms for a in A.parse(x)]
    rows.append(dict(drift_threshold=v, alarms=len(al), alarms_before_centre=sum(a <= 10000 for a in al)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "ddm_gradual_alarms.csv"), index=False)

# --- Figure 4: parameter sweep, main convention ---
ms = A.metrics(raw)
summ = (ms.groupby(["detector", "value", "drift_type"])
          .agg(missed=("missed", "sum"), n=("n_truth", "sum"), fa=("fa", "mean"), pdel=("pen_delay", "mean"))
          .reset_index())
summ["miss_pct"] = 100 * summ.missed / summ.n
summ.to_csv(os.path.join(OUT, "sweep_summary.csv"), index=False)

def interp_at(det, ty, fa_target):
    """Missed rate at a given false alarm rate: piecewise linear in log(FA) between neighbouring settings."""
    s = summ[(summ.detector == det) & (summ.drift_type == ty)].sort_values("fa")
    x, y = s.fa.values, s.miss_pct.values
    if fa_target < x.min() or fa_target > x.max():
        return np.nan
    return float(np.interp(np.log(fa_target), np.log(np.maximum(x, 1e-3)), y))

pd.DataFrame([dict(fa_per_run=t, detector=d, drift_type=ty, miss_pct=interp_at(d, ty, t))
              for t in (1.0, 3.0) for d in A.DET for ty in A.TYPES]).to_csv(os.path.join(OUT, "matched_fa.csv"), index=False)
print("done:", sorted(os.listdir(OUT)))
