"""Round-5 review (R1 M2, R3 M5): coverage of pair-resampled and gene-resampled (vertex) bootstrap intervals for a
difference in AUROC on held-out genes, in simulated data with the structure of fusion benchmarks.

Generative model (one simulated dataset):
  * G genes with latent effects z_g ~ N(0, 1) and Zipf-like popularity, so that a few genes recur in many pairs;
  * M head::tail pairs drawn with probability proportional to popularity; label y ~ Bernoulli(sigmoid(1.5 (z_h + z_t) + e));
  * two fixed models score each pair as z_h + z_t + gene-specific errors (a_h + a_t for model A, b_h + b_t for model B)
    + pair noise; model B's gene errors are smaller, so B has a slightly higher population AUROC;
  * the estimand is the population difference AUROC(B) - AUROC(A) on pairs of new genes, computed once on 400,000 pairs
    from 40,000 fresh genes.
Estimation as in the manuscript: 10 gene assignments (genes split 70/15/15; test pairs have both genes in the test
set); the statistic is the mean over assignments of the AUROC difference. Intervals (95%, 500 bootstrap samples):
  pair      test pairs resampled within each assignment independently;
  vertex    genes drawn with replacement from the full gene set, pair weight = product of gene counts, the same draw
            for every assignment (Equation 2 of the manuscript).
Coverage = share of 300 simulated datasets whose interval contains the estimand; also the mean interval width.
Usage: python round5_coverage.py <out dir> [n_sims] [sd_gene_A sd_gene_B sd_pair]   (default 0.9 0.6 0.8; a second
scenario with stronger gene effects used 1.4 1.0 0.4)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1])
NSIM = int(sys.argv[2]) if len(sys.argv) > 2 else 300
G, M, K, B = 800, 3000, 10, 500
SD_A, SD_B, SD_PAIR = (float(x) for x in sys.argv[3:6]) if len(sys.argv) > 5 else (0.9, 0.6, 0.8)


def wauc(y, s, W):
    """Weighted AUROC for each row of W [R, n]; ties count one half."""
    pos, neg = y == 1, y == 0
    gt = (s[pos][:, None] > s[neg][None, :]).astype(float) + 0.5 * (s[pos][:, None] == s[neg][None, :])
    wp, wn = W[:, pos], W[:, neg]
    num = np.einsum("rp,pn,rn->r", wp, gt, wn)
    den = wp.sum(1) * wn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def simulate(rng, n_genes, n_pairs):
    z = rng.normal(size=n_genes)
    a = rng.normal(scale=SD_A, size=n_genes)
    b = rng.normal(scale=SD_B, size=n_genes)
    pop = 1.0 / np.arange(1, n_genes + 1) ** 0.8
    pop = rng.permutation(pop / pop.sum())
    h = rng.choice(n_genes, size=n_pairs, p=pop)
    t = rng.choice(n_genes, size=n_pairs, p=pop)
    keep = h != t
    h, t = h[keep], t[keep]
    lin = 1.5 * (z[h] + z[t]) + rng.normal(size=len(h))
    y = (rng.random(len(h)) < 1 / (1 + np.exp(-lin))).astype(int)
    sa = z[h] + z[t] + a[h] + a[t] + rng.normal(scale=SD_PAIR, size=len(h))
    sb = z[h] + z[t] + b[h] + b[t] + rng.normal(scale=SD_PAIR, size=len(h))
    return h, t, y, sa, sb


def auc_fast(y, s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks); ranks = (sums / cnt)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


rng = np.random.default_rng(2026)
# estimand on fresh genes
h, t, y, sa, sb = simulate(rng, 40000, 400000)
TRUE = auc_fast(y, sb) - auc_fast(y, sa)
print(f"population difference AUROC(B) - AUROC(A) = {TRUE:.4f}", flush=True)

rows = []
for sim in range(NSIM):
    h, t, y, sa, sb = simulate(rng, G, M)
    blocks = []
    for k in range(K):
        part = rng.choice(3, size=G, p=(0.70, 0.15, 0.15))
        m = (part[h] == 2) & (part[t] == 2)
        if 0 < y[m].sum() < m.sum():
            blocks.append(np.where(m)[0])
    est = np.mean([auc_fast(y[i], sb[i]) - auc_fast(y[i], sa[i]) for i in blocks])
    # pair bootstrap: resample test pairs within each assignment
    pair_draws = np.zeros(B)
    for i in blocks:
        idx = rng.integers(0, len(i), size=(B, len(i)))
        W = np.zeros((B, len(i)))
        np.add.at(W, (np.repeat(np.arange(B), len(i)), idx.ravel()), 1.0)
        pair_draws += wauc(y[i], sb[i], W) - wauc(y[i], sa[i], W)
    pair_draws /= len(blocks)
    # vertex bootstrap: one gene draw for all assignments
    C = rng.multinomial(G, np.full(G, 1 / G), size=B).astype(float)
    num, cnt = np.zeros(B), np.zeros(B)
    for i in blocks:
        W = C[:, h[i]] * C[:, t[i]]
        d = wauc(y[i], sb[i], W) - wauc(y[i], sa[i], W)
        ok = ~np.isnan(d); num[ok] += d[ok]; cnt[ok] += 1
    vert_draws = num / np.maximum(cnt, 1)
    for name, dr in (("pair", pair_draws), ("vertex", vert_draws)):
        lo, hi = np.nanpercentile(dr, [2.5, 97.5])
        rows.append({"sim": sim, "method": name, "estimate": est, "lo": lo, "hi": hi, "covers": lo <= TRUE <= hi, "width": hi - lo,
                     "n_assignments": len(blocks), "median_test_pairs": float(np.median([len(i) for i in blocks]))})
    if sim % 50 == 0:
        print(f"sim {sim}", flush=True)
res = pd.DataFrame(rows)
summ = res.groupby("method").agg(coverage=("covers", "mean"), mean_width=("width", "mean"), median_width=("width", "median"),
                                 sims=("sim", "nunique")).reset_index()
summ["true_difference"] = TRUE
summ["sd_gene_A"], summ["sd_gene_B"], summ["sd_pair"] = SD_A, SD_B, SD_PAIR
summ["sd_estimate"] = res[res.method == "pair"].estimate.std()
summ["mean_estimate"] = res.groupby("method").estimate.mean().values
summ["median_test_pairs"] = res.median_test_pairs.median()
OUT.mkdir(parents=True, exist_ok=True)
res.to_csv(OUT / "coverage_simulation_runs.csv", index=False)
summ.to_csv(OUT / "coverage_simulation.csv", index=False)
print(summ.round(4).to_string())
