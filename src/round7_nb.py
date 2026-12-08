"""Round 7 (Major 8): Nadeau-Bengio corrected resampled t intervals for the primary family (per-assignment AUROC
differences, test/train gene ratio 0.075), from the saved held-out-gene predictions."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f2p_root import F2P_CACHE, F2P_ROOT, MMSEQS  # noqa: E402,F401

P = F2P_ROOT
main = pd.concat([pd.read_csv(f) for f in sorted((P / "results/fp_rev").glob("predictions_*.csv.gz"))])
main = main[(main.labelset == "as_published") & main.split.str.startswith("genes_held_out")]
wt = pd.read_csv(P / "results/round4/fpextra_predictions.csv.gz"); wt = wt[(wt.labelset == "as_published") & (wt.model == "wt_only/mlp")]
ph = pd.read_csv(P / "results/round7/physfp_predictions.csv.gz")
allp = pd.concat([main, wt, ph], ignore_index=True)
plm = ["esm2_650m/mlp", "esm2_3b/mlp", "prot_t5/mlp", "fuson_plm/mlp"]; base = ["kmer3", "homology", "physchem/mlp", "wt_only/mlp"]
au = allp[allp.model.isin(plm + base)].groupby(["split", "model"]).apply(lambda q: roc_auc_score(q.label, q.score)).unstack()
rows = []
for a in plm:
    for b in base:
        d = (au[a] - au[b]).dropna().to_numpy(); n = len(d); r = 0.075
        se = np.sqrt((1 / n + r) * d.var(ddof=1)); q = stats.t.ppf(0.975, n - 1)
        rows.append({"comparison": f"{a} - {b}", "mean_difference": d.mean(), "nb_lo": d.mean() - q * se, "nb_hi": d.mean() + q * se, "n_assignments": n})
out = pd.DataFrame(rows); out.to_csv(P / "results/round7/physfp_primary_family_nb.csv", index=False); print(out.round(3).to_string())
