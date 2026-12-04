"""Round-5 review: paired permutation test for the both-genes-unseen, no-read-through subset (gene-role-free labels).

Null hypothesis: adding an embedding to the shortcut features does not change the ranking, i.e. for every test pair
the two models' scores are exchangeable. Each permutation swaps, independently for each test pair, the score of the
embedding + shortcut model with that of the shortcut model (both converted to within-assignment ranks so the scales
match); the statistic is the mean over assignments of AUROC(embedding + shortcuts) - AUROC(shortcuts).
10,000 permutations; one-sided p = (1 + #{null >= observed}) / (1 + 10,000). Assignments share negative pairs, so the
p-values are approximate. Runs: first 11 assignments (main) and 50 (seeds50).
Usage: python round5_paired_perm.py <manuscript results/rev1 dir> <out dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
R = 10000
rng = np.random.default_rng(5)


def auc_rows(S, y):
    """AUROC of each row of S [R, n] against labels y [n] (ties count one half)."""
    pos, neg = S[:, y == 1], S[:, y == 0]
    gt = (pos[:, :, None] > neg[:, None, :]).mean(axis=(1, 2))
    eq = (pos[:, :, None] == neg[:, None, :]).mean(axis=(1, 2))
    return gt + 0.5 * eq


rows = []
for run in ["main", "seeds50"]:
    d = RES / "v2_rev" / run
    fs = [d / "predictions.csv.gz"] + ([d / "predictions_checks.csv.gz"] if (d / "predictions_checks.csv.gz").exists() else [])
    v = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    v = v[(v.subset == "AB_nonRT") & v.both_unseen.astype(bool)]
    wide = v.pivot_table(index=["seed", "pair", "label"], columns="model", values="p").reset_index()
    for emb in ["esm2+shortcuts", "esm2_3b+shortcuts", "fuson+shortcuts", "prot_t5+shortcuts"]:
        obs, null = [], np.zeros(R)
        for _, b in wide.groupby("seed"):
            b = b.dropna(subset=["shortcuts", emb])
            y = b.label.to_numpy()
            if not 0 < y.sum() < len(y):
                continue
            a, s = rankdata(b[emb]) / len(b), rankdata(b["shortcuts"]) / len(b)
            obs.append(auc_rows(a[None, :], y)[0] - auc_rows(s[None, :], y)[0])
            swap = rng.random((R, len(y))) < 0.5
            null += auc_rows(np.where(swap, s, a), y) - auc_rows(np.where(swap, a, s), y)
        k = len(obs)
        null /= k
        o = float(np.mean(obs))
        rows.append({"run": run, "n_assignments": k, "model": emb, "mean_gain": o,
                     "p_paired_perm_one_sided": float((1 + (null >= o).sum()) / (1 + R))})
        print(rows[-1], flush=True)
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(OUT / "a4_subset_paired_permutation.csv", index=False)
