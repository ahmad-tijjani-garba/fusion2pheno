"""Round-4 review analyses on saved predictions (no training): A1 and A4 of peer_review/round4_aiim/meta_review.md.

A1  FusionPath-style labels, genes held out (10 assignments): every pLM MLP against gene names, 3-mer composition
    and homology (4 x 3 = 12 primary comparisons), gene-resampled 95% CIs (reanalysis.gene_boot, B = 1000, seed 0),
    two-sided bootstrap p, Holm correction within the family of 12.
A4  Gene-role-free labels, pairs with both genes unseen and no read-through transcripts (AB_nonRT):
    - per-assignment counts of negative pairs and per-assignment gains of embedding+shortcuts over shortcuts;
    - how often a bootstrap draw leaves an assignment with no weight on one class (that assignment's AUROC is then
      undefined and the draw averages over the remaining assignments; reanalysis.gene_boot);
    - a label-permutation test within assignments (labels permuted among each assignment's test pairs, keeping the
      number of positives; 2,000 permutations), for 11 (main) and 50 (seeds50) assignments.
Usage: python round4_local.py <manuscript results/rev1 dir> <out dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reanalysis as RA  # noqa: E402

RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
rows = []

# ------------------------------------------------------------------ A1
pr = pd.concat([pd.read_csv(f) for f in sorted((RES / "fp_rev").glob("predictions_*.csv.gz"))])
q = pr[(pr.labelset == "as_published") & pr.split.str.startswith("genes_held_out")]
genes = sorted(set(pr[pr.labelset == "as_published"].hgene) | set(pr[pr.labelset == "as_published"].tgene))
plms = ["esm2_650m/mlp", "esm2_3b/mlp", "prot_t5/mlp", "fuson_plm/mlp"]
bases = ["gene_name", "kmer3", "homology"]
models = plms + bases
wide = q.pivot_table(index=["split", "row_id", "hgene", "tgene", "label"], columns="model", values="score").reset_index()
blocks = [wide[wide.split == f"genes_held_out_{k}"].dropna(subset=models) for k in range(1, 11)]
pt, dr, per = RA.gene_boot(blocks, models, genes)
j = {m: i for i, m in enumerate(models)}
a1 = []
for m in plms:
    for b in bases:
        d = dr[:, j[m]] - dr[:, j[b]]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        p1 = float(np.nanmean(d <= 0))
        a1.append({"pLM": m, "baseline": b, "AUROC_pLM": pt[j[m]], "AUROC_baseline": pt[j[b]], "difference": pt[j[m]] - pt[j[b]],
                   "ci_lo": lo, "ci_hi": hi, "p_two_sided": min(1.0, 2 * min(p1, 1 - p1)),
                   "wins": f"{int((per[:, j[m]] > per[:, j[b]]).sum())}/{len(per)}"})
a1 = pd.DataFrame(a1)
order = np.argsort(a1.p_two_sided.to_numpy())
m_ = len(a1)
adj = np.empty(m_)
running = 0.0
for rank, idx in enumerate(order):
    running = max(running, (m_ - rank) * a1.p_two_sided.iloc[idx])
    adj[idx] = min(1.0, running)
a1["p_holm"] = adj
a1["holm_significant"] = a1.p_holm < 0.05
a1.to_csv(OUT / "a1_primary_comparisons.csv", index=False)
print(a1.round(4).to_string())

# ------------------------------------------------------------------ A4
def load_v2(run):
    d = RES / "v2_rev" / run
    fs = [d / "predictions.csv.gz"] + ([d / "predictions_checks.csv.gz"] if (d / "predictions_checks.csv.gz").exists() else [])
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def split_genes(pair):
    h, t = pair.split("::", 1)
    return h, t


a4 = []
perm_rows = []
rng = np.random.default_rng(4)
for run in ["main", "seeds50"]:
    v = load_v2(run)
    v = v[(v.subset == "AB_nonRT") & v.both_unseen.astype(bool)]
    v["hgene"], v["tgene"] = zip(*v.pair.map(split_genes))
    embs = ["esm2+shortcuts", "esm2_3b+shortcuts", "fuson+shortcuts", "prot_t5+shortcuts"]
    models = ["shortcuts"] + embs
    wide = v.pivot_table(index=["seed", "pair", "hgene", "tgene", "label"], columns="model", values="p").reset_index()
    blocks = [g.dropna(subset=models) for _, g in wide.groupby("seed")]
    blocks = [b for b in blocks if 0 < b.label.sum() < len(b)]
    g_all = sorted(set(wide.hgene) | set(wide.tgene))
    # undefined-AUROC frequency under the gene bootstrap
    gi = {g: i for i, g in enumerate(g_all)}
    C = np.random.default_rng(0).multinomial(len(g_all), np.full(len(g_all), 1 / len(g_all)), size=RA.B).astype(np.float32)
    undefined = []
    for b in blocks:
        h = np.array([gi[x] for x in b.hgene]); t = np.array([gi[x] for x in b.tgene])
        W = C[:, h] * C[:, t]
        y = b.label.to_numpy()
        undefined.append(float(np.mean((W[:, y == 1].sum(1) == 0) | (W[:, y == 0].sum(1) == 0))))
    for k, b in enumerate(blocks):
        y = b.label.to_numpy()
        base = RA.wauc_draws(y, b["shortcuts"].to_numpy(float), np.ones((1, len(y))))[0]
        for e in embs:
            a = RA.wauc_draws(y, b[e].to_numpy(float), np.ones((1, len(y))))[0]
            a4.append({"run": run, "seed": int(b.seed.iloc[0]), "n_test": len(b), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
                       "model": e, "gain": a - base, "p_undefined_in_bootstrap": undefined[k]})
    # permutation test on the mean-over-assignments gain
    for e in embs:
        obs = np.mean([RA.wauc_draws(b.label.to_numpy(), b[e].to_numpy(float), np.ones((1, len(b))))[0]
                       - RA.wauc_draws(b.label.to_numpy(), b["shortcuts"].to_numpy(float), np.ones((1, len(b))))[0] for b in blocks])
        null = np.zeros(2000)
        for r in range(2000):
            gains = []
            for b in blocks:
                y = rng.permutation(b.label.to_numpy())
                gains.append(RA.wauc_draws(y, b[e].to_numpy(float), np.ones((1, len(y))))[0]
                             - RA.wauc_draws(y, b["shortcuts"].to_numpy(float), np.ones((1, len(y))))[0])
            null[r] = np.mean(gains)
        perm_rows.append({"run": run, "n_assignments": len(blocks), "model": e, "mean_gain": obs,
                          "p_perm_one_sided": float((1 + (null >= obs).sum()) / (1 + len(null))),
                          "median_neg_per_assignment": float(np.median([(b.label == 0).sum() for b in blocks])),
                          "min_neg": int(min((b.label == 0).sum() for b in blocks)),
                          "mean_p_undefined": float(np.mean(undefined))})
pd.DataFrame(a4).to_csv(OUT / "a4_subset_per_assignment.csv", index=False)
perm = pd.DataFrame(perm_rows)
perm.to_csv(OUT / "a4_subset_permutation.csv", index=False)
print(perm.round(4).to_string())
