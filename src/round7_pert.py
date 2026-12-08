"""Round-7 review (Major 13): does a classifier on a fusion-protein embedding respond to the fusion itself?

Uses the perturbations from round7_seq.py (derived/perturb_meta.csv) embedded with ESM-2 650M and FusOn-pLM
(data/embeddings/<tag>_pert). Classifiers: logistic regression on the embedding alone, trained once on all gene-role-free
labelled sequences (C = 0.1) and once on all FusionPath-style labelled records (class-balanced, C = 0.1), in both cases
with every pair of a perturbation target removed from training. For each target: classifier score and cosine similarity
to the original for alternative breakpoints, a masked or shuffled junction window, the head and tail fragments alone, and
the length-weighted mean of the two fragment embeddings ("pooled fragments", which keeps partner content but removes
the joined context). Alternative breakpoints are also classified by whether they keep the Pfam domains of the original
product. Outputs: results/round7/perturb_scores.csv, perturb_summary.csv
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f2p_root import F2P_CACHE, F2P_ROOT, MMSEQS  # noqa: E402,F401

P = F2P_ROOT
OUT = P / "results/round7"
SUFFIX = os.environ.get("F2P_PERT_SUFFIX", "_pert")  # _pertg: the GPU (float16) embeddings


def emb_dir(tag):
    ix = pd.read_csv(P / f"data/embeddings/{tag}/index.csv")
    E = np.load(P / f"data/embeddings/{tag}/emb.npy").astype(np.float32)
    return E, dict(zip(ix.seq_sha1, ix.seq_idx))


def main():
    import fp_benchmark_rev as B
    import train_v2 as T
    meta = pd.read_csv(P / "derived/perturb_meta.csv")
    target_pairs = set(meta.pair)
    rows = []
    for key, tag_v2, tag_fp in (("esm2", "esm2", "esm2_650m"), ("fuson", "fuson", "fuson_plm")):
        Ep, lp = emb_dir(tag_fp + SUFFIX)
        X = Ep[[lp[s] for s in meta.sha1]]
        clfs = {}
        s, emb = T.load()
        keep = ~s.pair.isin(target_pairs)
        d = s[keep.to_numpy()]
        Xs = emb[tag_v2][keep.to_numpy()]
        sc = StandardScaler().fit(Xs)
        clfs["gene_role_free"] = (sc, LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced").fit(sc.transform(Xs), d.label))
        fp = B.load("as_published")
        Ef, lf = B.load_emb(tag_fp)
        fp = fp[fp.sha1.isin(lf) & ~fp.pair.isin(target_pairs)]
        Xf = Ef[[lf[x] for x in fp.sha1]]
        sc2 = StandardScaler().fit(Xf)
        clfs["fusionpath_style"] = (sc2, LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced").fit(sc2.transform(Xf), fp.label))
        m = meta.copy()
        m["model"] = key
        for lab, (sc_, clf) in clfs.items():
            m[f"score_{lab}"] = clf.predict_proba(sc_.transform(X))[:, 1]
        # pooled fragments and cosine similarities
        pooled = []
        for tg, q in m.groupby("target"):
            o = q[q.kind == "original"]
            if o.empty:
                continue
            xo = X[o.index[0]]
            for i in q.index:
                m.loc[i, "cosine_to_original"] = float(np.dot(X[i], xo) / np.linalg.norm(X[i]) / np.linalg.norm(xo))
            hf, tf = q[q.kind == "head_fragment"], q[q.kind == "tail_fragment"]
            if len(hf) and len(tf):
                lh, lt = hf.length.iloc[0], tf.length.iloc[0]
                xp = (X[hf.index[0]] * lh + X[tf.index[0]] * lt) / (lh + lt)
                r = {"target": tg, "set": o.set.iloc[0], "pair": o.pair.iloc[0], "label": o.label.iloc[0], "kind": "pooled_fragments",
                     "model": key, "length": o.length.iloc[0],
                     "cosine_to_original": float(np.dot(xp, xo) / np.linalg.norm(xp) / np.linalg.norm(xo))}
                for lab, (sc_, clf) in clfs.items():
                    r[f"score_{lab}"] = float(clf.predict_proba(sc_.transform(xp[None, :]))[0, 1])
                pooled.append(r)
        rows.append(pd.concat([m, pd.DataFrame(pooled)], ignore_index=True))
    R = pd.concat(rows, ignore_index=True)
    # domain retention of alternative breakpoints
    hits = pd.read_csv(P / "data/domains/r7_pfam_hits.csv.gz")
    dom = hits.groupby("seq_sha1").pfam_name.apply(lambda x: frozenset(x))
    R["domains"] = R.sha1.map(dom)
    orig_dom = R[R.kind == "original"].drop_duplicates("target").set_index("target").domains
    R["keeps_original_domains"] = [(d_ if isinstance(d_, frozenset) else frozenset()) >= (orig_dom.get(t) if isinstance(orig_dom.get(t), frozenset) else frozenset())
                                   for d_, t in zip(R.domains, R.target)]
    R.drop(columns=["domains"]).to_csv(OUT / "perturb_scores.csv", index=False)
    summ = []
    for (mod, st), q in R.groupby(["model", "set"]):
        o = q[q.kind == "original"].set_index("target")
        for lab in ("gene_role_free", "fusionpath_style"):
            for kind, z in q[q.kind != "original"].groupby("kind"):
                zz = z.groupby("target")[f"score_{lab}"].mean()
                base = o[f"score_{lab}"].reindex(zz.index)
                dlt = (zz - base).dropna()
                rec = {"model": mod, "set": st, "classifier_labels": lab, "perturbation": kind, "targets": len(dlt),
                       "mean_score_change": dlt.mean(), "median_abs_change": dlt.abs().median(),
                       "share_call_flipped_at_0.5": float(((zz > 0.5) != (base > 0.5)).reindex(dlt.index).mean()),
                       "mean_cosine_to_original": z.cosine_to_original.mean(),
                       "wilcoxon_p": stats.wilcoxon(dlt).pvalue if len(dlt) > 5 and dlt.abs().sum() > 0 else np.nan}
                summ.append(rec)
                if kind == "alternative_breakpoint":
                    for kd, zk in z.groupby("keeps_original_domains"):
                        zk2 = zk.groupby("target")[f"score_{lab}"].mean()
                        dk = (zk2 - o[f"score_{lab}"].reindex(zk2.index)).dropna()
                        summ.append({**rec, "perturbation": f"alternative_breakpoint, keeps original domains={kd}", "targets": len(dk),
                                     "mean_score_change": dk.mean(), "median_abs_change": dk.abs().median(),
                                     "share_call_flipped_at_0.5": np.nan, "mean_cosine_to_original": zk.cosine_to_original.mean(),
                                     "wilcoxon_p": stats.wilcoxon(dk).pvalue if len(dk) > 5 and dk.abs().sum() > 0 else np.nan})
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "perturb_summary.csv", index=False)
    # separation of labels: does the original separate positives from negatives better than pooled fragments?
    from sklearn.metrics import roc_auc_score
    sep = []
    for (mod,), q in R[R.set == "gene_role_free"].groupby(["model"]):
        for kind in ("original", "pooled_fragments", "junction_masked", "junction_shuffled", "head_fragment", "tail_fragment"):
            z = q[q.kind == kind].drop_duplicates("target")
            for lab in ("gene_role_free", "fusionpath_style"):
                if z.label.nunique() == 2:
                    sep.append({"model": mod, "kind": kind, "classifier_labels": lab, "targets": len(z),
                                "AUROC_pos_vs_neg": roc_auc_score(z.label, z[f"score_{lab}"])})
    pd.DataFrame(sep).to_csv(OUT / "perturb_separation.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string()); print(pd.DataFrame(sep).round(3).to_string())


if __name__ == "__main__":
    main()
