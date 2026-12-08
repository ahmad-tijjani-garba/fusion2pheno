"""Round-7 review (Major 8.1): coverage of interval methods when the models are RETRAINED in every gene assignment,
across gene-frequency structures, class imbalance and a null-effect scenario.

Generative model (one dataset): G genes, each with latent effect z_g ~ N(0,1) and an 8-dimensional feature vector
x_g = loading * z_g + noise; pair popularity follows a Zipf law with exponent `zipf`; M head::tail pairs; label
y ~ Bernoulli(sigmoid(b0 + 1.5 (z_h + z_t) + e)) with b0 setting the prevalence. Two learning procedures, both logistic
regression on pair features [x_h, x_t]: procedure A sees features 1-4, procedure B features 1-8 (null scenario: B sees
features 1-4 with independent noise of the same size, so the true difference is zero).
Estimand: the expected AUROC difference B - A of the two procedures, trained on a training set of this design and tested
on pairs of new genes; computed once per scenario by Monte Carlo (60 independent datasets, each scored on 20,000 pairs of
5,000 fresh genes).
Per simulated dataset: 10 gene assignments (genes 70/15/15; train on pairs with both genes in training, test on pairs with
both genes in test), statistic = mean over assignments of the AUROC difference. Intervals (95%):
  pair       test pairs resampled within each assignment (models fixed);
  vertex     genes resampled, pair weight = product of gene counts, same draw for all assignments (models fixed);
  two_level  assignments resampled with replacement, then genes (models fixed);
  nb         corrected resampled t interval (Nadeau and Bengio) over assignments, test/train gene ratio.
Coverage over datasets, mean width, and the Monte Carlo SE of coverage.
Usage: python round7_coverage.py <out dir> [n_sims] [n_boot]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

OUT = Path(sys.argv[1])
NSIM = int(sys.argv[2]) if len(sys.argv) > 2 else 200
B = int(sys.argv[3]) if len(sys.argv) > 3 else 200
G, M, K = 800, 3000, 10
SCEN = {  # name: (zipf exponent, intercept b0, null effect)
    "moderate": (0.8, 0.0, False),
    "skewed_genes": (1.2, 0.0, False),
    "imbalanced": (0.8, -2.2, False),
    "null_effect": (0.8, 0.0, True),
}


def make(rng, n_genes, n_pairs, zipf, b0, null):
    z = rng.normal(size=n_genes)
    load = np.array([0.9, 0.7, 0.5, 0.3, 0.8, 0.6, 0.6, 0.4])
    X = z[:, None] * load[None, :] + rng.normal(scale=1.0, size=(n_genes, 8))
    if null:  # B's extra features carry no signal; same dimensionality as A's informative block
        X[:, 4:] = rng.normal(scale=np.sqrt(1 + 0.0), size=(n_genes, 4)) * np.sqrt(1 + (load[:4] ** 2).mean())
    pop = 1.0 / np.arange(1, n_genes + 1) ** zipf
    pop = rng.permutation(pop / pop.sum())
    h = rng.choice(n_genes, size=n_pairs, p=pop); t = rng.choice(n_genes, size=n_pairs, p=pop)
    k = h != t; h, t = h[k], t[k]
    lin = b0 + 1.5 * (z[h] + z[t]) + rng.normal(size=len(h))
    y = (rng.random(len(h)) < 1 / (1 + np.exp(-lin))).astype(int)
    return X, h, t, y


def feats(X, h, t, cols):
    return np.hstack([X[h][:, cols], X[t][:, cols]])


A_COLS, B_COLS = [0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 6, 7]


def fit_pair(X, h, t, y, tr, te, null):
    out = []
    for cols in (A_COLS, B_COLS):
        m = LogisticRegression(max_iter=2000).fit(feats(X, h[tr], t[tr], cols), y[tr])
        out.append(m.predict_proba(feats(X, h[te], t[te], cols))[:, 1])
    return out


def wauc(y, s, W):
    pos, neg = y == 1, y == 0
    gt = (s[pos][:, None] > s[neg][None, :]).astype(float) + 0.5 * (s[pos][:, None] == s[neg][None, :])
    num = np.einsum("rp,pn,rn->r", W[:, pos], gt, W[:, neg])
    den = W[:, pos].sum(1) * W[:, neg].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def estimand(rng, zipf, b0, null):
    diffs = []
    for _ in range(60):
        X, h, t, y = make(rng, G, M, zipf, b0, null)
        part = rng.choice(3, size=G, p=(0.70, 0.15, 0.15))
        tr = np.where((part[h] == 0) & (part[t] == 0))[0]
        Xf, hf, tf, yf = make(rng, 5000, 20000, zipf, b0, null)
        pa, pb = [], []
        for cols in (A_COLS, B_COLS):
            m = LogisticRegression(max_iter=2000).fit(feats(X, h[tr], t[tr], cols), y[tr])
            (pa if cols is A_COLS else pb).append(m.predict_proba(feats(Xf, hf, tf, cols))[:, 1])
        diffs.append(roc_auc_score(yf, pb[0]) - roc_auc_score(yf, pa[0]))
    return float(np.mean(diffs))


rows = []
rng = np.random.default_rng(2027)
t0 = time.time()
for scen, (zipf, b0, null) in SCEN.items():
    truth = estimand(rng, zipf, b0, null)
    for sim in range(NSIM):
        X, h, t, y = make(rng, G, M, zipf, b0, null)
        blocks = []
        for k in range(K):
            part = rng.choice(3, size=G, p=(0.70, 0.15, 0.15))
            tr = np.where((part[h] == 0) & (part[t] == 0))[0]
            te = np.where((part[h] == 2) & (part[t] == 2))[0]
            if len(te) < 10 or not (0 < y[te].sum() < len(te)) or not (0 < y[tr].sum() < len(tr)):
                continue
            pa, pb = fit_pair(X, h, t, y, tr, te, null)
            ratio = len(set(np.r_[h[te], t[te]])) / max(1, len(set(np.r_[h[tr], t[tr]])))
            blocks.append((te, pa, pb, ratio))
        if len(blocks) < 3:
            continue
        d_k = np.array([roc_auc_score(y[te], pb) - roc_auc_score(y[te], pa) for te, pa, pb, _ in blocks])
        est = d_k.mean()
        # pair bootstrap
        pdraw = np.zeros(B)
        for te, pa, pb, _ in blocks:
            idx = rng.integers(0, len(te), size=(B, len(te)))
            W = np.zeros((B, len(te))); np.add.at(W, (np.repeat(np.arange(B), len(te)), idx.ravel()), 1.0)
            pdraw += wauc(y[te], pb, W) - wauc(y[te], pa, W)
        pdraw /= len(blocks)
        # vertex and two-level
        C = rng.multinomial(G, np.full(G, 1 / G), size=B).astype(float)
        per = np.full((B, len(blocks)), np.nan)
        for j, (te, pa, pb, _) in enumerate(blocks):
            Wv = C[:, h[te]] * C[:, t[te]]
            per[:, j] = wauc(y[te], pb, Wv) - wauc(y[te], pa, Wv)
        vdraw = np.nanmean(per, axis=1)
        sel = rng.integers(0, len(blocks), size=(B, len(blocks)))
        tdraw = np.array([np.nanmean(per[b, sel[b]]) for b in range(B)])
        # Nadeau-Bengio corrected resampled t
        n = len(d_k); r = np.mean([b[3] for b in blocks])
        se = np.sqrt((1 / n + r) * d_k.var(ddof=1))
        q = stats.t.ppf(0.975, n - 1)
        ivs = {"pair": np.nanpercentile(pdraw, [2.5, 97.5]), "vertex": np.nanpercentile(vdraw, [2.5, 97.5]),
               "two_level": np.nanpercentile(tdraw, [2.5, 97.5]), "nb": (est - q * se, est + q * se)}
        for name, (lo, hi) in ivs.items():
            rows.append({"scenario": scen, "zipf": zipf, "intercept": b0, "null_effect": null, "sim": sim, "method": name,
                         "truth": truth, "estimate": est, "lo": lo, "hi": hi, "covers": lo <= truth <= hi,
                         "excludes_zero": not (lo <= 0 <= hi), "width": hi - lo, "prevalence": y.mean(),
                         "n_assignments": len(blocks), "median_test_pairs": float(np.median([len(b[0]) for b in blocks]))})
        if sim % 25 == 0:
            print(f"{scen} sim {sim} {time.time() - t0:.0f}s", flush=True)
res = pd.DataFrame(rows)
summ = res.groupby(["scenario", "method"]).agg(coverage=("covers", "mean"), rejection_rate=("excludes_zero", "mean"),
                                               mean_width=("width", "mean"), sims=("sim", "nunique"),
                                               truth=("truth", "first"), mean_estimate=("estimate", "mean"),
                                               sd_estimate=("estimate", "std"), prevalence=("prevalence", "mean"),
                                               median_test_pairs=("median_test_pairs", "median")).reset_index()
summ["mc_se_coverage"] = np.sqrt(summ.coverage * (1 - summ.coverage) / summ.sims)
for k, v in {"genes": G, "pairs": M, "assignments": K, "bootstrap_samples": B, "procedure_A": "LR on features 1-4",
             "procedure_B": "LR on features 1-8 (null: uninformative 5-8)", "seed": 2027}.items():
    summ[k] = v
OUT.mkdir(parents=True, exist_ok=True)
res.to_csv(OUT / "coverage_retrain_runs.csv", index=False)
summ.to_csv(OUT / "coverage_retrain.csv", index=False)
pd.set_option("display.width", 250)
print(summ[["scenario", "method", "coverage", "mc_se_coverage", "rejection_rate", "mean_width", "truth", "sd_estimate", "prevalence"]].round(3).to_string())
