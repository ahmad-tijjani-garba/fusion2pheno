"""Equal-budget hyperparameter search for the primary comparisons. Training on CPU.

Every arm gets the same budget, chosen on validation AUROC within each gene assignment:
  logistic regression: C in {1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100}
  MLP (one hidden layer, ReLU): width {256, 512} x dropout {0.2, 0.5} x weight decay {1e-4, 1e-2}, AdamW lr 1e-3,
       early stopping as in the original code; the selected configuration is then refitted with 3 seeds/initialisations.
Parts (python equal_budget_tuning.py <part> [--splits ...] [--subsets ...] --run-name x):
  fp      FusionPath-style labels as published, genes held out (assignments 1-10 of fp_benchmark_rev.py): tuned LR for
          gene names, 3-mer composition, ESM-2 650M, ESM-2 3B, ProtT5-XL, FusOn-pLM and the FusionPath-like features;
          tuned MLP for the four pLMs and the FusionPath-like features. Homology has no hyperparameter (saved scores).
  fpboot  gene-resampled CIs: tuned pLM MLPs against tuned gene names, tuned 3-mer and homology (Holm within the 12),
          and tuned against untuned models.
  v2      gene-role-free labels: shortcut features and each embedding + shortcut features, tuned LR and tuned MLP, and the
          family (LR or MLP) chosen on validation ("sel"); pooled sources (AB_all, AB_nonRT; seeds 42, 1-10) and single
          sources (A_fusionpath, fusiongdb2, fusionpath_db, fuson_db; seeds 42, 1-20), as in the manuscript.
  v2boot  gene-resampled CIs for embedding + shortcuts against shortcuts, per subset and family.
Outputs: results/checks_baselines/tune_*.csv
"""
from f2p_root import F2P_ROOT  # paths: see src/f2p_root.py
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy import sparse

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp_benchmark_rev as B  # noqa: E402
import reanalysis as RA  # noqa: E402

OUT = P / "results/checks_baselines"
TAGS5 = ["esm2_650m", "fuson_plm", "fuson_plm_native", "esm2_3b", "prot_t5"]
PLMS = ["esm2_650m", "esm2_3b", "prot_t5", "fuson_plm"]
GRID_C = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
GRID_MLP = [(h, d, wd) for h in (256, 512) for d in (0.2, 0.5) for wd in (1e-4, 1e-2)]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def auc(y, p):
    return roc_auc_score(y, p) if 0 < np.sum(y) < len(y) else np.nan


# ------------------------------------------------------------------ FusionPath-style models
def lr_tuned(Xtr, ytr, Xva, yva, Xte, scale=True):
    if scale:
        sc = StandardScaler(with_mean=not sparse.issparse(Xtr)).fit(Xtr)
        Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = (-1, None, None)
    for C in GRID_C:
        m = LogisticRegression(max_iter=5000, class_weight="balanced", C=C, random_state=B.SEED).fit(Xtr, ytr)
        a = auc(yva, m.predict_proba(Xva)[:, 1])
        if a > best[0]:
            best = (a, C, m)
    return best[2].predict_proba(Xte)[:, 1], {"C": best[1], "val_auroc": best[0]}


def mlp_fp(Xtr, ytr, Xva, yva, Xte, seed, hidden, dropout, wd):
    """train_seq_models.train_mlp with configurable width, dropout and weight decay; returns (val, test) scores."""
    torch.manual_seed(seed); np.random.seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
                              torch.nn.Linear(hidden, 1)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    pw = torch.tensor([(1 - ytr.mean()) / max(ytr.mean(), 1e-6)], device=DEV)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    Xtr_t, ytr_t = torch.tensor(Xtr, device=DEV), torch.tensor(ytr, dtype=torch.float32, device=DEV)
    Xva_t, Xte_t = torch.tensor(Xva, device=DEV), torch.tensor(Xte, device=DEV)
    best, best_state, patience = -1, None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    for epoch in range(60):
        net.train()
        perm = torch.randperm(len(Xtr_t), generator=g).to(DEV)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            lossf(net(Xtr_t[b]).squeeze(1), ytr_t[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pva = torch.sigmoid(net(Xva_t).squeeze(1)).cpu().numpy()
        score = average_precision_score(yva, pva) if len(np.unique(yva)) > 1 else 0
        if score > best:
            best, patience = score, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            patience += 1
            if patience >= 8:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return (torch.sigmoid(net(Xva_t).squeeze(1)).cpu().numpy(), torch.sigmoid(net(Xte_t).squeeze(1)).cpu().numpy())


def mlp_tuned_fp(Xtr, ytr, Xva, yva, Xte):
    sc = StandardScaler().fit(Xtr)
    a, b, c = [sc.transform(z).astype(np.float32) for z in (Xtr, Xva, Xte)]
    scores = []
    for cfg in GRID_MLP:
        pva, _ = mlp_fp(a, ytr, b, yva, c, 0, *cfg)
        scores.append(auc(yva, pva))
    cfg = GRID_MLP[int(np.nanargmax(scores))]
    p = np.mean([mlp_fp(a, ytr, b, yva, c, s, *cfg)[1] for s in (0, 1, 2)], axis=0)
    return p, {"hidden": cfg[0], "dropout": cfg[1], "weight_decay": cfg[2], "val_auroc": float(np.nanmax(scores))}


def part_fp(a):
    emb = {t: B.load_emb(t) for t in TAGS5}
    W, wlut = B.load_emb("protbert_wt")
    wt = B.wt_lookup()
    d = B.load("as_published")
    d = d[np.logical_and.reduce([d.sha1.isin(emb[t][1]).to_numpy() for t in TAGS5])]
    S = B.splits(d, 10)
    K, _ = B.kmer_matrix(d.seq.to_numpy())
    K = K.tocsr()
    pos = {rid: i for i, rid in enumerate(d.index)}
    Ef, lutf = emb["fuson_plm_native"]
    preds, cfgs = [], []
    for k in a.splits:
        t0 = time.time()
        tr, va, te = S[f"genes_held_out_{k}"]
        T_, V, E = d.loc[tr], d.loc[va], d.loc[te]
        ytr, yva, yte = T_.label.to_numpy(), V.label.to_numpy(), E.label.to_numpy()
        out = {}
        enc = OneHotEncoder(handle_unknown="ignore").fit(T_[["hgene", "tgene"]])
        G = [enc.transform(Z[["hgene", "tgene"]]) for Z in (T_, V, E)]
        out["gene_name/lr_tuned"] = lr_tuned(*G[:1], ytr, G[1], yva, G[2], scale=False)
        ri = lambda X: K[[pos[r] for r in X.index]]  # noqa: E731
        out["kmer3/lr_tuned"] = lr_tuned(ri(T_), ytr, ri(V), yva, ri(E))
        feats = {t: [emb[t][0][[emb[t][1][s] for s in Z.sha1]] for Z in (T_, V, E)] for t in PLMS}
        feats["fusionpath_like"] = [B.fusionpath_like(Q, Ef, lutf, W, wlut, wt) for Q in (T_, V, E)]
        for name, F in feats.items():
            out[f"{name}/lr_tuned"] = lr_tuned(F[0], ytr, F[1], yva, F[2])
            out[f"{name}/mlp_tuned"] = mlp_tuned_fp(F[0], ytr, F[1], yva, F[2])
        for m, (p, cfg) in out.items():
            preds.append(pd.DataFrame({"split": f"genes_held_out_{k}", "model": m, "row_id": E.index, "hgene": E.hgene.to_numpy(),
                                       "tgene": E.tgene.to_numpy(), "label": yte, "score": p}))
            cfgs.append({"split": f"genes_held_out_{k}", "model": m, **cfg, "test_auroc": auc(yte, p)})
        print(f"fp tuned, assignment {k}: {time.time() - t0:.0f}s", flush=True)
        pd.concat(preds).to_csv(OUT / f"tune_fp_predictions_{a.run_name}.csv.gz", index=False)
        pd.DataFrame(cfgs).to_csv(OUT / f"tune_fp_configs_{a.run_name}.csv", index=False)


def part_fpboot(a):
    q = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("tune_fp_predictions_*.csv.gz"))])
    old = pd.concat([pd.read_csv(f) for f in sorted((P / "results/fp_rev").glob("predictions_*.csv.gz"))])
    old = old[(old.labelset == "as_published") & old.split.str.startswith("genes_held_out")].drop(columns=["genes_seen", "labelset", "pair"])
    keep_old = ["homology", "gene_name", "kmer3"] + [f"{t}/mlp" for t in PLMS] + ["fusionpath_like/mlp"]
    old = old[old.model.isin(keep_old)]
    allq = pd.concat([q, old])
    models = sorted(allq.model.unique())
    wide = allq.pivot_table(index=["split", "row_id", "hgene", "tgene", "label"], columns="model", values="score").reset_index()
    blocks = [g.dropna(subset=models) for _, g in wide.groupby("split")]
    d = B.load("as_published")
    genes = sorted(set(d.hgene) | set(d.tgene))
    pt, dr, per = RA.gene_boot(blocks, models, genes)
    j = {m: i for i, m in enumerate(models)}
    prim = []
    for t in PLMS:
        for b_ in ["gene_name/lr_tuned", "kmer3/lr_tuned", "homology"]:
            dd = dr[:, j[f"{t}/mlp_tuned"]] - dr[:, j[b_]]
            lo, hi = np.nanpercentile(dd, [2.5, 97.5])
            p1 = float(np.nanmean(dd <= 0))
            prim.append({"pLM": f"{t}/mlp_tuned", "baseline": b_, "AUROC_pLM": pt[j[f"{t}/mlp_tuned"]], "AUROC_baseline": pt[j[b_]],
                         "difference": pt[j[f"{t}/mlp_tuned"]] - pt[j[b_]], "ci_lo": lo, "ci_hi": hi,
                         "p_two_sided": min(1.0, 2 * min(p1, 1 - p1)),
                         "wins": f"{int((per[:, j[f'{t}/mlp_tuned']] > per[:, j[b_]]).sum())}/{len(per)}"})
    prim = pd.DataFrame(prim)
    order = np.argsort(prim.p_two_sided.to_numpy()); adj = np.empty(len(prim)); run = 0.0
    for r_, i in enumerate(order):
        run = max(run, (len(prim) - r_) * prim.p_two_sided.iloc[i]); adj[i] = min(1.0, run)
    prim["p_holm"] = adj
    prim.to_csv(OUT / "tune_fp_primary.csv", index=False)
    comps = [(f"{t}/mlp_tuned", f"{t}/mlp") for t in PLMS] + [(f"{t}/lr_tuned", f"{t}/mlp") for t in PLMS] + \
            [("fusionpath_like/mlp_tuned", "fusionpath_like/mlp"), ("kmer3/lr_tuned", "kmer3"), ("gene_name/lr_tuned", "gene_name")]
    res = pd.DataFrame(RA.summarise(pt, dr, per, models, comps, {"analysis": "tune_fp"}))
    res.to_csv(OUT / "tune_fp.csv", index=False)
    pd.set_option("display.width", 250)
    print(prim.round(4).to_string()); print(res[res.kind == "model"][["name", "AUROC", "ci_lo", "ci_hi"]].round(4).to_string())
    print(res[res.kind == "difference"][["name", "AUROC", "ci_lo", "ci_hi", "wins"]].round(4).to_string())


# ------------------------------------------------------------------ gene-role-free labels
def part_v2(a):
    import train_v2 as T
    import train_v2_checks as Ck
    import train_v2_matched as TM
    s, emb = T.load()
    s = s.join(Ck.provenance(s, s), on=["pair", "sha1"])
    allpairs = s.drop_duplicates("pair")[["pair", "hgene", "tgene"]]
    tags = {"esm2": "esm2", "esm2_3b": "esm2_3b", "prot_t5": "prot_t5", "fuson": "fuson"}
    tags = {k: v for k, v in tags.items() if v in emb}

    def fit_lr(F, ytr, wtr, va, ):
        sc = StandardScaler().fit(F[0], sample_weight=wtr)
        X = [sc.transform(f) for f in F]
        best = (-1, None, None)
        for C in GRID_C:
            m = LogisticRegression(C=C, max_iter=5000).fit(X[0], ytr, sample_weight=wtr)
            a_ = T.pair_auc(va, m.predict_proba(X[1])[:, 1])
            if a_ > best[0]:
                best = (a_, C, m)
        return best[2].predict_proba(X[2])[:, 1], best[0], best[1]

    def mlp_once(F, ytr, wtr, va, hidden, dropout, wd, init_seeds):
        sc = StandardScaler().fit(F[0], sample_weight=wtr)
        Tt = lambda x: torch.tensor(sc.transform(x), dtype=torch.float32, device=DEV)  # noqa: E731
        Xtr_t, Xva_t, Xte_t = Tt(F[0]), Tt(F[1]), Tt(F[2])
        y_t = torch.tensor(ytr, dtype=torch.float32, device=DEV)
        w_t = torch.tensor(wtr, dtype=torch.float32, device=DEV)
        pv, pt_ = [], []
        for init in init_seeds:
            torch.manual_seed(init)
            net = torch.nn.Sequential(torch.nn.Linear(F[0].shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
                                      torch.nn.Linear(hidden, 1)).to(DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
            g = torch.Generator().manual_seed(init)
            best, state, patience = -1, None, 0
            for epoch in range(100):
                net.train()
                perm = torch.randperm(len(Xtr_t), generator=g).to(DEV)
                for i in range(0, len(perm), 128):
                    b = perm[i:i + 128]
                    opt.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xtr_t[b]).squeeze(1), y_t[b], reduction="none")
                    ((loss * w_t[b]).sum() / w_t[b].sum()).backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    a_ = T.pair_auc(va, torch.sigmoid(net(Xva_t).squeeze(1)).cpu().numpy())
                if a_ > best:
                    best, patience = a_, 0
                    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    patience += 1
                    if patience >= 10:
                        break
            net.load_state_dict(state); net.eval()
            with torch.no_grad():
                pv.append(torch.sigmoid(net(Xva_t).squeeze(1)).cpu().numpy())
                pt_.append(torch.sigmoid(net(Xte_t).squeeze(1)).cpu().numpy())
        return np.mean(pv, 0), np.mean(pt_, 0)

    def fit_mlp_tuned(F, ytr, wtr, va, seed):
        scores = [T.pair_auc(va, mlp_once(F, ytr, wtr, va, *cfg, [1000 * seed])[0]) for cfg in GRID_MLP]
        cfg = GRID_MLP[int(np.nanargmax(scores))]
        _, p = mlp_once(F, ytr, wtr, va, *cfg, [1000 * seed + i for i in range(3)])
        return p, float(np.nanmax(scores)), cfg

    preds, cfgs = [], []
    for sub in a.subsets:
        if sub in ("AB_all", "AB_nonRT"):
            d0 = (s if sub == "AB_all" else s[s.rt == 0]).copy()
            seeds = T.SEEDS
        else:
            d0 = TM.subset(s, sub).copy()
            seeds = [42] + list(range(1, 21))
        for seed in seeds:
            t0 = time.time()
            part, _ = T.split(allpairs, seed)
            d = d0.assign(part=d0.pair.map(part))
            test_seqs = set(d.sha1[d.part == "test"])
            tr = d[(d.part == "train") & ~d.sha1.isin(test_seqs)]
            va = d[(d.part == "val") & ~d.sha1.isin(test_seqs)]
            te = d[d.part == "test"]
            n = [(x.drop_duplicates("pair").label == c).sum() for x in (tr, va, te) for c in (0, 1)]
            if min(n) < 2:
                continue
            vocab = {g: j for j, g in enumerate(sorted(set(tr.hgene) | set(tr.tgene)))}
            ytr, wtr = tr.label.to_numpy(), T.weights(tr)
            arms = {"shortcuts": [T.features("shortcuts", x, vocab, None) for x in (tr, va, te)]}
            for k, tag in tags.items():
                arms[f"{k}+shortcuts"] = [T.features("plm+shortcuts", x, vocab, emb[tag][x.index.to_numpy()]) for x in (tr, va, te)]
            for arm, F in arms.items():
                p1, v1, C = fit_lr(F, ytr, wtr, va)
                p2, v2, cfg = fit_mlp_tuned(F, ytr, wtr, va, seed)
                for fam, p, v in (("lr_tuned", p1, v1), ("mlp_tuned", p2, v2), ("sel", p1 if v1 >= v2 else p2, max(v1, v2))):
                    preds.append(T.pair_scores(te, p).reset_index().assign(subset=sub, seed=seed, model=f"{arm}/{fam}"))
                cfgs.append({"subset": sub, "seed": seed, "arm": arm, "C": C, "val_lr": v1, "hidden": cfg[0], "dropout": cfg[1],
                             "weight_decay": cfg[2], "val_mlp": v2, "selected": "lr" if v1 >= v2 else "mlp"})
            print(f"v2 tuned {sub} seed {seed}: {time.time() - t0:.0f}s", flush=True)
            pd.concat(preds).to_csv(OUT / f"tune_v2_predictions_{a.run_name}.csv.gz", index=False)
            pd.DataFrame(cfgs).to_csv(OUT / f"tune_v2_configs_{a.run_name}.csv", index=False)


def part_v2boot(a):
    import train_v2 as T
    s, _ = T.load()
    genes = sorted(set(s.hgene) | set(s.tgene))
    gof = dict(zip(s.pair, zip(s.hgene, s.tgene)))
    pr = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("tune_v2_predictions_*.csv.gz"))])
    pr["hgene"] = pr.pair.map(lambda z: gof[z][0]); pr["tgene"] = pr.pair.map(lambda z: gof[z][1])
    rows = []
    for sub, q in pr.groupby("subset"):
        models = sorted(q.model.unique())
        wide = q.pivot_table(index=["seed", "pair", "hgene", "tgene", "label"], columns="model", values="p").reset_index()
        bl = [b.dropna(subset=models) for _, b in wide.groupby("seed")]
        bl = [b for b in bl if 0 < b.label.sum() < len(b)]
        comps = [(m, f"shortcuts/{m.split('/')[1]}") for m in models if not m.startswith("shortcuts/")]
        pt, dr, per = RA.gene_boot(bl, models, genes)
        rows += RA.summarise(pt, dr, per, models, comps, {"analysis": "tune_v2", "subset": sub})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "tune_v2.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[res.kind == "difference"][["subset", "name", "AUROC", "ci_lo", "ci_hi", "wins"]].round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--splits", nargs="*", type=int, default=list(range(1, 11)))
    ap.add_argument("--subsets", nargs="*", default=["AB_all", "AB_nonRT"])
    ap.add_argument("--run-name", default="all")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    globals()[f"part_{a.part}"](a)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
