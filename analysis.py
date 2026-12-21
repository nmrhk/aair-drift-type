# -*- coding: utf-8 -*-
"""Analysis of raw_alarms.csv for the revised manuscript."""
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

DET = ["ADWIN", "DDM", "HDDM_W", "KSWIN", "PageHinkley"]
TYPES = ["abrupt", "gradual", "recurring"]


def parse(s):
    s = str(s)
    return [int(v) for v in s.split(";")] if s and s != "nan" else []


def match(alarms, truths, tol=1000, anchors=None):
    anchors = truths if anchors is None else anchors
    matched, delays, missed = set(), [], 0
    for t0, a0 in zip(truths, anchors):
        w = [a for a in alarms if a0 < a <= a0 + tol]
        if w:
            delays.append(w[0] - t0); matched.update(w)
        else:
            delays.append(None); missed += 1
    return delays, missed, len([a for a in alarms if a not in matched])


def metrics(df, tol=1000, gradual_anchor_shift=0, penalty=None):
    """Per-run metrics. gradual_anchor_shift moves the gradual window start
    (e.g. -1000 gives the early anchor t* - w/2 = 9,000 of Section 4.3; penalised
    delay is then measured from that anchor)."""
    rows = []
    for r in df.itertuples(index=False):
        al, tr = parse(r.alarms), parse(r.truths)
        anc = [t + gradual_anchor_shift for t in tr] if r.drift_type == "gradual" else tr
        d, m, fa = match(al, tr, tol, anc)
        pen = tol if penalty is None else penalty
        # delay measured from the window anchor, missed drift -> penalty
        dpen = [(x - (a - t)) if x is not None else pen for x, a, t in zip(d, anc, tr)]
        rows.append(dict(generator=r.generator, drift_type=r.drift_type, detector=r.detector,
                         seed=r.seed, value=r.value, is_default=r.is_default,
                         delays=[x for x in d if x is not None], missed=m, n_truth=len(tr),
                         miss_rate=m / len(tr), fa=fa, pen_delay=float(np.mean(dpen))))
    return pd.DataFrame(rows)


def table23(m):
    out = {}
    for det in DET:
        for t in TYPES:
            s = m[(m.detector == det) & (m.drift_type == t)]
            ds = [x for l in s.delays for x in l]
            out[(det, t)] = dict(
                delay=(np.mean(ds), np.std(ds, ddof=1)) if len(ds) > 1 else (np.nan, np.nan),
                miss=100 * s.missed.sum() / s.n_truth.sum(), fa=s.fa.mean(), n_det=len(ds))
    return out


def wide(m, col, types=TYPES):
    s = m[m.drift_type.isin(types)]
    return s.pivot_table(index=["generator", "drift_type", "seed"], columns="detector", values=col)[DET]


def friedman(m, col, types=TYPES):
    w = wide(m, col, types)
    n, k = w.shape
    chi, p = stats.friedmanchisquare(*[w[d].values for d in DET])
    ranks = w.rank(axis=1).mean().round(2).to_dict()
    return dict(n=n, chi2=chi, p=p, W=chi / (n * (k - 1)), ranks=ranks)


def holm_pairs(m, col, types=TYPES):
    w = wide(m, col, types)
    pairs, ps = [], []
    for i in range(len(DET)):
        for j in range(i + 1, len(DET)):
            a, b = w[DET[i]], w[DET[j]]
            try:
                p = stats.wilcoxon(np.round(a.values - b.values, RANK_DIGITS)).pvalue
            except ValueError:
                p = 1.0
            pairs.append((DET[i], DET[j])); ps.append(p)
    adj = multipletests(ps, method="holm")[1]
    return sorted(zip(pairs, adj), key=lambda t: t[1])


def _splitplot_interaction(d, ycol):
    """Exact split-plot ANOVA for the detector x drift-type interaction in a balanced
    design: blocks (generator, seed) nested in drift type, every detector in every block.
    Error term = detector x block(type) residual, df = (k-1)(B-T)."""
    y = d[ycol].astype(float)
    mu = y.mean()
    mD = d.groupby("detector")[ycol].transform("mean")
    mT = d.groupby("drift_type")[ycol].transform("mean")
    mDT = d.groupby(["detector", "drift_type"])[ycol].transform("mean")
    mB = d.groupby("block")[ycol].transform("mean")
    ss_int = ((mDT - mD - mT + mu) ** 2).sum()
    ss_err = ((y - mB - mDT + mT) ** 2).sum()
    k = d.detector.nunique(); T = d.drift_type.nunique(); B = d.block.nunique()
    df1, df2 = (k - 1) * (T - 1), (k - 1) * (B - T)
    F = (ss_int / df1) / (ss_err / df2)
    return F, df1, df2, stats.f.sf(F, df1, df2), ss_int / (ss_int + ss_err)


# Aligned responses that are equal in exact arithmetic can differ in the last bits
# of floating-point results; as in ARTool, they are rounded before ranking so that
# such values share a tied rank.
RANK_DIGITS = 8
def _rank(x):
    return pd.Series(np.round(np.asarray(x, dtype=float), RANK_DIGITS), index=x.index).rank(method="average")


def art_interaction(m, col):
    """Aligned rank transform (Wobbrock et al. 2011) for the detector x drift-type
    interaction, followed by the split-plot ANOVA on the aligned ranks."""
    d = m[["generator", "drift_type", "seed", "detector", col]].copy()
    d["block"] = d.generator + "_" + d.drift_type + "_" + d.seed.astype(str)
    y = d[col].astype(float)
    cell = d.groupby(["detector", "drift_type"])[col].transform("mean")
    mD = d.groupby("detector")[col].transform("mean")
    mT = d.groupby("drift_type")[col].transform("mean")
    d["aligned"] = (y - cell) + (cell - mD - mT + y.mean())
    d["r"] = _rank(d["aligned"])
    F, df1, df2, p, eta = _splitplot_interaction(d, "r")
    # checks: aligned responses carry no detector or type main effect (ART validity)
    chk = max(abs(d.groupby("detector")["aligned"].mean() - d["aligned"].mean()).max(),
              abs(d.groupby("drift_type")["aligned"].mean() - d["aligned"].mean()).max())
    return dict(F=F, df1=df1, df2=df2, p=p, eta_p2=eta, check_max_main_effect=chk)


def art_main(m, col, factor):
    """ART for a main effect in the split-plot design. factor='drift_type' is tested
    against blocks(type) (df 2, B-T); factor='detector' against detector x block(type)."""
    d = m[["generator", "drift_type", "seed", "detector", col]].copy()
    d["block"] = d.generator + "_" + d.drift_type + "_" + d.seed.astype(str)
    y = d[col].astype(float); mu = y.mean()
    cell = d.groupby(["detector", "drift_type"])[col].transform("mean")
    mf = d.groupby(factor)[col].transform("mean")
    d["r"] = _rank((y - cell) + (mf - mu))
    r = d["r"]; rmu = r.mean()
    mD = d.groupby("detector")["r"].transform("mean"); mT = d.groupby("drift_type")["r"].transform("mean")
    mDT = d.groupby(["detector", "drift_type"])["r"].transform("mean"); mB = d.groupby("block")["r"].transform("mean")
    k = d.detector.nunique(); T = d.drift_type.nunique(); B = d.block.nunique()
    if factor == "drift_type":
        ss_f = ((mT - rmu) ** 2).sum(); df1 = T - 1
        ss_e = ((mB - mT) ** 2).sum(); df2 = B - T
    else:
        ss_f = ((mD - rmu) ** 2).sum(); df1 = k - 1
        ss_e = ((r - mB - mDT + mT) ** 2).sum(); df2 = (k - 1) * (B - T)
    F = (ss_f / df1) / (ss_e / df2)
    return dict(F=F, df1=df1, df2=df2, p=stats.f.sf(F, df1, df2), eta_p2=ss_f / (ss_f + ss_e))


# ---------------------------------------------------------------------------
# Paired (within-subject) version: the same (generator, seed) pair is used in
# all three drift types, so (generator, seed) is treated as the subject and
# both drift type and detector as within-subject factors.
# ---------------------------------------------------------------------------
def _within_anova(d, ycol):
    """Two-way fully within-subject ANOVA (subject = generator x seed) on column ycol.
    Returns {effect: (F, df1, df2, p, partial eta^2)}."""
    y = d[ycol].astype(float); mu = y.mean()
    g = lambda keys: d.groupby(keys)[ycol].transform("mean")
    mT, mD, mS = g("drift_type"), g("detector"), g("subject")
    mTD, mTS, mDS = g(["drift_type", "detector"]), g(["drift_type", "subject"]), g(["detector", "subject"])
    T, K, n = d.drift_type.nunique(), d.detector.nunique(), d.subject.nunique()
    ss = {"drift_type": ((mT - mu) ** 2).sum(), "detector": ((mD - mu) ** 2).sum(),
          "interaction": ((mTD - mT - mD + mu) ** 2).sum()}
    err = {"drift_type": ((mTS - mT - mS + mu) ** 2).sum(), "detector": ((mDS - mD - mS + mu) ** 2).sum(),
           "interaction": ((y - mTD - mTS - mDS + mT + mD + mS - mu) ** 2).sum()}
    df = {"drift_type": (T - 1, (T - 1) * (n - 1)), "detector": (K - 1, (K - 1) * (n - 1)),
          "interaction": ((T - 1) * (K - 1), (T - 1) * (K - 1) * (n - 1))}
    out = {}
    for e in ss:
        F = (ss[e] / df[e][0]) / (err[e] / df[e][1])
        out[e] = (F, df[e][0], df[e][1], stats.f.sf(F, *df[e]), ss[e] / (ss[e] + err[e]))
    return out


def art_within(m, col):
    """Aligned rank transform with (generator, seed) as the subject: one alignment and
    ranking per effect (Wobbrock et al. 2011), each followed by the within-subject ANOVA."""
    d = m[["generator", "drift_type", "seed", "detector", col]].copy()
    d["subject"] = d.generator + "_" + d.seed.astype(str)
    y = d[col].astype(float); mu = y.mean()
    cell = d.groupby(["drift_type", "detector"])[col].transform("mean")
    mT = d.groupby("drift_type")[col].transform("mean"); mD = d.groupby("detector")[col].transform("mean")
    est = {"drift_type": mT - mu, "detector": mD - mu, "interaction": cell - mT - mD + mu}
    res = {}
    for e, effect in est.items():
        d["r"] = _rank(y - cell + effect)
        F, df1, df2, p, eta = _within_anova(d, "r")[e]
        Y = (d.pivot_table(index="subject", columns=["drift_type", "detector"], values="r")
               .reindex(columns=pd.MultiIndex.from_product([TYPES, DET])).values.reshape(-1, len(TYPES), len(DET)))
        eps = _gg_epsilon(Y, e)
        res[e] = dict(F=F, df1=df1, df2=df2, p=p, eta_p2=eta, gg_eps=eps, p_gg=stats.f.sf(F, df1 * eps, df2 * eps))
    return res


def _helmert(k):
    H = np.zeros((k, k - 1))
    for j in range(1, k):
        H[:j, j - 1] = 1; H[j, j - 1] = -j
    return H / np.linalg.norm(H, axis=0)


def _gg_epsilon(Y, effect):
    """Greenhouse-Geisser epsilon for a two-way within-subject design; Y: subjects x types x detectors."""
    CT, CD = _helmert(Y.shape[1]), _helmert(Y.shape[2])
    if effect == "drift_type":
        Z = Y.mean(axis=2) @ CT
    elif effect == "detector":
        Z = Y.mean(axis=1) @ CD
    else:
        Z = np.einsum("stk,ta,kb->sab", Y, CT, CD).reshape(len(Y), -1)
    S = np.cov(Z, rowvar=False)
    return np.trace(S) ** 2 / (S.shape[0] * np.trace(S @ S))


def friedman_pairs(m, col):
    """Pooled Friedman test with the 40 (generator, seed) pairs as blocks (each detector averaged over the
    drift types), followed by Holm-corrected Wilcoxon tests."""
    w0 = m.groupby(["generator", "seed", "detector"])[col].mean().unstack()[DET]
    w = w0.round(RANK_DIGITS)
    n, k = w.shape
    chi, p = stats.friedmanchisquare(*[w[d].values for d in DET])
    pairs, ps = [], []
    for i in range(k):
        for j in range(i + 1, k):
            # paired differences are rounded as well, so that differences equal in exact arithmetic
            # (including exact zeros) are treated as ties
            diff = np.round(w0[DET[i]].values - w0[DET[j]].values, RANK_DIGITS)
            pairs.append((DET[i], DET[j])); ps.append(stats.wilcoxon(diff).pvalue)
    adj = multipletests(ps, method="holm")[1]
    return dict(n=n, chi2=chi, p=p, W=chi / (n * (k - 1)), ranks=w.rank(axis=1).mean().round(2).to_dict(),
                holm=sorted(zip(pairs, adj), key=lambda t: t[1]))


def perm_interaction_paired(m, col, n_perm=4999, seed=1):
    """Permutation test of the interaction that keeps the (generator, seed) pairing:
    within each subject the three drift-type labels are permuted together with the
    detector values of that run. Statistic: interaction sum of squares of the raw values
    after the block (run) mean is removed."""
    rng = np.random.default_rng(seed)
    w = wide(m, col)
    X = w.values
    subj = np.array([f"{g}_{s}" for g, _, s in w.index]); typ = np.array(w.index.get_level_values(1))
    Xc = X - X.mean(axis=1, keepdims=True)
    groups = [np.where(subj == s)[0] for s in np.unique(subj)]
    def stat(t):
        return sum((t == tt).sum() * ((Xc[t == tt].mean(axis=0) - Xc.mean(axis=0)) ** 2).sum() for tt in TYPES)
    obs = stat(typ); cnt = 0
    for _ in range(n_perm):
        tp = typ.copy()
        for idx in groups:
            tp[idx] = rng.permutation(tp[idx])
        cnt += stat(tp) >= obs
    return (cnt + 1) / (n_perm + 1)
