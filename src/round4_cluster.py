"""Round-4 review analyses (peer_review/round4_aiim/meta_review.md, A2, A3, A5, A6, A7). CPU only.

Parts (python round4_cluster.py <part> [options]); outputs in results/round4/:
  fpextra   FusionPath-style labels as published, genes held out (the 10 assignments of fp_benchmark_rev.py):
            A6 data-source baselines (one-hot primary source database; + tissue/TCGA project), A7 wild-type-only
            model (ProtBERT embeddings of the wild-type head and tail proteins + missing flags, no fusion embedding;
            MLP and LR), and log length. Gene-resampled CIs with the saved fp_rev predictions.
  orrule    A2: FusionPath-style labels under the published OR reading of the criteria (records that the released
            code leaves 'Uncertain' become pathogenic: a cancer-derived record with a partner that has a role or is
            in ClinGen or CIViC). Genes held out; --splits to run chunks; 'orboot' merges chunks and bootstraps.
  panel     A5 (and A2): panel scored by models trained on FusionPath-style labels (--labelset as_published|or_rule),
            5 calibration repeats as in fp_panel_rev.py, with length, length + gene role and shortcut baselines
            (length + gene role + gene names; panel isoforms have no coordinates, so no layout), and for or_rule also
            the pLM MLPs and the FusionPath-like model.
  matched   A3: the provenance- and layout-matched set of round3b.py redrawn with matching seeds 0-20 (seed 0 =
            published draw), 50 gene assignments each, LR models; gene-resampled CIs per draw.
  format    A6: sequence formatting by origin (our translation vs database) and class, and a formatting-only
            baseline (initial Met, non-standard residues, length at the 2,000-residue cap) on the 50 gene
            assignments of the gene-role-free labels.
"""
from f2p_root import F2P_ROOT  # paths: see src/f2p_root.py
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp_benchmark_rev as B  # noqa: E402
import reanalysis as RA  # noqa: E402
from build_labels_v2 import norm  # noqa: E402
from train_seq_models import train_mlp  # noqa: E402

OUT = P / "results/round4"
TAGS5 = ["esm2_650m", "fuson_plm", "fuson_plm_native", "esm2_3b", "prot_t5"]  # same embedding filter as fp_benchmark_rev
MERGED = P / "data/fusionpath_rebuild/01_source_data/merged" / B.FILES["as_published"]
ROLE_COLS = [f"{s}_{k}" for s in "ht" for k in ("onc", "tsg", "clingen", "civic")]


def lr(X, y, Xs, C=1.0, scale=True):
    if scale:
        sc = StandardScaler().fit(X)
        X, Xs = sc.transform(X), [sc.transform(z) for z in Xs]
    m = LogisticRegression(max_iter=5000, class_weight="balanced", C=C, random_state=B.SEED).fit(X, y)
    return [m.predict_proba(z)[:, 1] for z in Xs]


def mlp(X, y, Xva, yva, Xte):
    sc = StandardScaler().fit(X)
    a, b, c = [sc.transform(z).astype(np.float32) for z in (X, Xva, Xte)]
    return np.mean([train_mlp(a, y, b, yva, c, s) for s in (0, 1, 2)], axis=0)


def extra_cols(d):
    x = pd.read_csv(MERGED, usecols=["primary_source", "cancer"], low_memory=False)
    x.index = np.arange(len(x))
    d = d.join(x, how="left")
    d["log_len"] = np.log10(d.seq.str.len())
    return d


def load_or():
    """As fp_benchmark_rev.load('as_published') but 'Uncertain' records are pathogenic (published OR reading)."""
    d = pd.read_csv(MERGED, low_memory=False, usecols=["hgene", "tgene", "hgene_role", "tgene_role", "aa_seq", "cancer_label"])
    d["row_id"] = np.arange(len(d))
    d = d.set_index("row_id")
    d = d[d.cancer_label.isin(["Benign", "Pathogenic", "Uncertain"]) & d.aa_seq.notna()].copy()
    d["label"] = (d.cancer_label != "Benign").astype(int)
    d["raw_h"] = d.hgene.fillna("?").astype(str).str.upper()
    d["raw_t"] = d.tgene.fillna("?").astype(str).str.upper()
    d["hgene"], d["tgene"] = d.raw_h.map(norm), d.raw_t.map(norm)
    d["pair"] = d.hgene + "::" + d.tgene
    d["seq"] = d.aa_seq.map(B.seq_norm)
    d["sha1"] = d.seq.map(B.sha)
    clingen, civic = B.annotation_sets()
    clingen, civic = {norm(g) for g in clingen}, {norm(g) for g in civic}
    for side, g, r in [("h", "hgene", "hgene_role"), ("t", "tgene", "tgene_role")]:
        role = d[r].fillna("").astype(str).str.upper()
        d[f"{side}_onc"] = role.str.contains("ONCOGENE").astype(int)
        d[f"{side}_tsg"] = role.str.contains("TSG").astype(int)
        d[f"{side}_clingen"] = d[g].isin(clingen).astype(int)
        d[f"{side}_civic"] = d[g].isin(civic).astype(int)
    return d


def load_labelset(name, emb):
    d = B.load("as_published") if name == "as_published" else load_or()
    if emb is not None:  # None: keep every labelled record (baselines that need no embedding)
        d = d[np.logical_and.reduce([d.sha1.isin(emb[t][1]).to_numpy() for t in TAGS5])]
    return extra_cols(d)


def boot(blocks, models, genes, comps, extra):
    blocks = [b.dropna(subset=models) for b in blocks]
    blocks = [b for b in blocks if 0 < b.label.sum() < len(b)]
    pt, dr, per = RA.gene_boot(blocks, models, genes)
    return RA.summarise(pt, dr, per, models, comps, extra)


# ------------------------------------------------------------------ fpextra (A6 on FusionPath-style labels, A7)
def part_fpextra(a):
    emb = {t: B.load_emb(t) for t in TAGS5}
    W, wlut = B.load_emb("protbert_wt")
    wt = B.wt_lookup()
    d = load_labelset("as_published", emb)
    S = B.splits(d, 10)
    Ef, lutf = emb["fuson_plm_native"]
    nf = Ef.shape[1]
    preds = []
    src = OneHotEncoder(handle_unknown="ignore").fit(d[["primary_source"]])
    srct = OneHotEncoder(handle_unknown="ignore").fit(d[["primary_source", "cancer"]])
    for k in range(1, 11):
        tr, va, te = S[f"genes_held_out_{k}"]
        T_, V, E = d.loc[tr], d.loc[va], d.loc[te]
        ytr, yva, yte = T_.label.to_numpy(), V.label.to_numpy(), E.label.to_numpy()
        out = {}
        out["data_source"] = lr(src.transform(T_[["primary_source"]]), ytr, [src.transform(E[["primary_source"]])], scale=False)[0]
        out["data_source+tissue"] = lr(srct.transform(T_[["primary_source", "cancer"]]), ytr,
                                       [srct.transform(E[["primary_source", "cancer"]])], scale=False)[0]
        out["length"] = lr(T_[["log_len"]].to_numpy(), ytr, [E[["log_len"]].to_numpy()])[0]
        Z = [B.fusionpath_like(Q, Ef, lutf, W, wlut, wt)[:, nf:] for Q in (T_, V, E)]  # wild-type blocks only
        out["wt_only/mlp"] = mlp(Z[0], ytr, Z[1], yva, Z[2])
        out["wt_only/logreg"] = lr(Z[0], ytr, [Z[2]], C=0.1)[0]
        for m, p in out.items():
            preds.append(pd.DataFrame({"labelset": "as_published", "split": f"genes_held_out_{k}", "model": m, "row_id": E.index,
                                       "hgene": E.hgene.to_numpy(), "tgene": E.tgene.to_numpy(), "pair": E.pair.to_numpy(),
                                       "label": yte, "score": p}))
        print(f"fpextra assignment {k}: train {len(T_):,} test {len(E):,} ({int(yte.sum())} pos)", flush=True)
    new = pd.concat(preds)
    new.to_csv(OUT / "fpextra_predictions.csv.gz", index=False)
    old = pd.concat([pd.read_csv(f) for f in sorted((P / "results/fp_rev").glob("predictions_*.csv.gz"))])
    old = old[(old.labelset == "as_published") & old.split.str.startswith("genes_held_out")].drop(columns="genes_seen")
    q = pd.concat([old, new])
    models = ["gene_name", "gene_role", "kmer3", "esm2_650m/mlp", "fuson_plm_native/mlp", "fusionpath_like/mlp",
              "data_source", "data_source+tissue", "length", "wt_only/mlp", "wt_only/logreg"]
    wide = q.pivot_table(index=["split", "row_id", "hgene", "tgene", "label"], columns="model", values="score").reset_index()
    blocks = [wide[wide.split == f"genes_held_out_{k}"] for k in range(1, 11)]
    genes = sorted(set(d.hgene) | set(d.tgene))
    comps = [("data_source", "gene_name"), ("data_source+tissue", "gene_name"), ("esm2_650m/mlp", "data_source"),
             ("esm2_650m/mlp", "data_source+tissue"), ("length", "gene_name"), ("wt_only/mlp", "gene_name"),
             ("wt_only/mlp", "esm2_650m/mlp"), ("fusionpath_like/mlp", "wt_only/mlp"), ("wt_only/mlp", "fuson_plm_native/mlp"),
             ("wt_only/logreg", "gene_name")]
    res = pd.DataFrame(boot(blocks, models, genes, comps, {"analysis": "fpextra", "labelset": "as_published"}))
    res.to_csv(OUT / "fpextra.csv", index=False)
    print(res.round(4).to_string())


# ------------------------------------------------------------------ orrule (A2)
OR_MODELS_EMB = ["esm2_650m", "prot_t5", "fuson_plm", "fuson_plm_native"]


def part_orrule(a):
    emb = {t: B.load_emb(t) for t in TAGS5}
    W, wlut = B.load_emb("protbert_wt")
    wt = B.wt_lookup()
    d = load_labelset("or_rule", emb)
    print(f"or_rule: {len(d):,} records, {d.label.mean():.3f} pathogenic", flush=True)
    S = B.splits(d, 10)
    K, _ = B.kmer_matrix(d.seq.to_numpy())
    K = K.tocsr()
    pos = {rid: i for i, rid in enumerate(d.index)}
    Ef, lutf = emb["fuson_plm_native"]
    preds, rows = [], []
    for k in a.splits:
        tr, va, te = S[f"genes_held_out_{k}"]
        T_, V, E = d.loc[tr], d.loc[va], d.loc[te]
        ytr, yva, yte = T_.label.to_numpy(), V.label.to_numpy(), E.label.to_numpy()
        out = {}
        enc = OneHotEncoder(handle_unknown="ignore").fit(T_[["hgene", "tgene"]])
        out["gene_name"] = lr(enc.transform(T_[["hgene", "tgene"]]), ytr, [enc.transform(E[["hgene", "tgene"]])], scale=False)[0]
        out["gene_role"] = lr(T_[ROLE_COLS].to_numpy(float), ytr, [E[ROLE_COLS].to_numpy(float)], scale=False)[0]
        out["length"] = lr(T_[["log_len"]].to_numpy(), ytr, [E[["log_len"]].to_numpy()])[0]
        ri = lambda X: K[[pos[r] for r in X.index]]  # noqa: E731
        sc = StandardScaler(with_mean=False).fit(ri(T_))
        out["kmer3"] = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0, random_state=B.SEED).fit(
            sc.transform(ri(T_)), ytr).predict_proba(sc.transform(ri(E)))[:, 1]
        out["homology"] = B.homology_scores(T_.seq.to_numpy(), ytr, E.seq.to_numpy(), a.threads)
        for tag in OR_MODELS_EMB:
            Em, lut = emb[tag]
            X = lambda Zd: Em[[lut[s] for s in Zd.sha1]]  # noqa: E731
            out[f"{tag}/mlp"] = mlp(X(T_), ytr, X(V), yva, X(E))
        Z = [B.fusionpath_like(Q, Ef, lutf, W, wlut, wt) for Q in (T_, V, E)]
        out["fusionpath_like/mlp"] = mlp(Z[0], ytr, Z[1], yva, Z[2])
        for m, p in out.items():
            preds.append(pd.DataFrame({"labelset": "or_rule", "split": f"genes_held_out_{k}", "model": m, "row_id": E.index,
                                       "hgene": E.hgene.to_numpy(), "tgene": E.tgene.to_numpy(), "pair": E.pair.to_numpy(),
                                       "label": yte, "score": p}))
            rows.append({"split": f"genes_held_out_{k}", "model": m, "n_test": len(yte), "pos": int(yte.sum()),
                         "AUROC": roc_auc_score(yte, p) if 0 < yte.sum() < len(yte) else np.nan})
        print(f"or_rule assignment {k}: train {len(T_):,} ({ytr.mean():.3f} pos) test {len(E):,} ({int(yte.sum())} pos)", flush=True)
        pd.concat(preds).to_csv(OUT / f"orrule_predictions_{a.run_name}.csv.gz", index=False)
        pd.DataFrame(rows).to_csv(OUT / f"orrule_metrics_{a.run_name}.csv", index=False)


def part_orboot(a):
    q = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("orrule_predictions_*.csv.gz"))])
    models = ["gene_name", "gene_role", "length", "kmer3", "homology"] + [f"{t}/mlp" for t in OR_MODELS_EMB] + ["fusionpath_like/mlp"]
    wide = q.pivot_table(index=["split", "row_id", "hgene", "tgene", "label"], columns="model", values="score").reset_index()
    blocks = [g for _, g in wide.groupby("split")]
    genes = sorted(set(q.hgene) | set(q.tgene))  # test genes only would bias weights; use all genes of the label set
    emb = {t: B.load_emb(t) for t in TAGS5}
    d = load_labelset("or_rule", emb)
    genes = sorted(set(d.hgene) | set(d.tgene))
    comps = [(m, "gene_name") for m in models if m != "gene_name"] + \
            [(f"{t}/mlp", b) for t in ("esm2_650m", "prot_t5", "fuson_plm") for b in ("kmer3", "homology", "length")] + \
            [("fusionpath_like/mlp", "fuson_plm_native/mlp"), ("gene_role", "esm2_650m/mlp")]
    res = pd.DataFrame(boot(blocks, models, genes, comps, {"analysis": "orrule", "labelset": "or_rule"}))
    sizes = q.drop_duplicates(["split", "row_id"]).groupby("split").agg(n_test=("label", "size"), pos=("label", "sum"))
    res.to_csv(OUT / "orrule.csv", index=False)
    sizes.to_csv(OUT / "orrule_test_sizes.csv")
    print(sizes.to_string()); print(res.round(4).to_string())


# ------------------------------------------------------------------ panel (A5, A2)
def part_panel(a):
    import fp_panel_rev as FPP
    from fusondb_paediatric_coverage import PANEL, names
    emb = {t: B.load_emb(t) for t in TAGS5}
    W, wlut = B.load_emb("protbert_wt")
    wt = B.wt_lookup()
    d = load_labelset(a.labelset, emb)
    panel_pairs = {f"{norm(hh)}::{norm(tt)}" for h, t, _ in PANEL for hh in names(h) for tt in names(t)}
    d = d[~d.pair.isin(panel_pairs)]
    ps = pd.read_csv(P / "derived/panel_isoforms.csv")
    with open(P / "derived/panel_isoforms.fasta") as f:
        lines = f.read().split("\n")
    seq_of = {lines[i][1:]: lines[i + 1] for i in range(0, len(lines) - 1, 2) if lines[i].startswith(">")}
    ps["seq"] = ps.sha1.map(seq_of)
    ps["raw_h"], ps["raw_t"] = ps.hgene.str.upper(), ps.tgene.str.upper()
    ps["hgene"], ps["tgene"] = ps.raw_h.map(norm), ps.raw_t.map(norm)
    ps["length"] = ps.seq.str.len()
    ps["log_len"] = np.log10(ps.length)
    for k in ("onc", "tsg", "clingen", "civic"):
        flag = pd.concat([d.groupby("hgene")[f"h_{k}"].max(), d.groupby("tgene")[f"t_{k}"].max()]).groupby(level=0).max()
        ps[f"h_{k}"] = ps.hgene.map(flag).fillna(0).astype(int)
        ps[f"t_{k}"] = ps.tgene.map(flag).fillna(0).astype(int)
    full = a.labelset == "or_rule"
    if full:
        pemb = {t: FPP.panel_emb(t, ps.sha1.tolist()) for t in OR_MODELS_EMB}
        Ef, lutf = emb["fuson_plm_native"]
        P_fpl = B.fusionpath_like(ps, pemb["fuson_plm_native"], {s: i for i, s in enumerate(ps.sha1)}, W, wlut, wt)
    upairs = pd.unique(d.pair.to_numpy())
    iso, cal_rows = [], []
    for rep in range(101, 106):
        rng = np.random.default_rng(rep)
        cal_pairs = set(rng.choice(upairs, size=int(0.15 * len(upairs)), replace=False))
        m = d.pair.isin(cal_pairs).to_numpy()
        tr, cal = d[~m], d[m]
        ytr, ycal = tr.label.to_numpy(), cal.label.to_numpy()
        scores = {}
        enc = OneHotEncoder(handle_unknown="ignore").fit(tr[["hgene", "tgene"]])
        gn = lambda Z: enc.transform(Z[["hgene", "tgene"]]).toarray()  # noqa: E731
        c1, p1 = lr(enc.transform(tr[["hgene", "tgene"]]), ytr, [enc.transform(cal[["hgene", "tgene"]]),
                                                                 enc.transform(ps[["hgene", "tgene"]])], scale=False)
        scores["gene_name"] = (c1, p1)
        c1, p1 = lr(tr[ROLE_COLS].to_numpy(float), ytr, [cal[ROLE_COLS].to_numpy(float), ps[ROLE_COLS].to_numpy(float)], scale=False)
        scores["gene_role"] = (c1, p1)
        L = lambda Z: np.c_[Z.log_len, Z.log_len ** 2]  # noqa: E731
        scores["length"] = tuple(lr(L(tr), ytr, [L(cal), L(ps)]))
        LR_ = lambda Z: np.c_[L(Z), Z[ROLE_COLS].to_numpy(float)]  # noqa: E731
        scores["length+gene_role"] = tuple(lr(LR_(tr), ytr, [LR_(cal), LR_(ps)]))
        from scipy import sparse
        SH = lambda Z: sparse.hstack([sparse.csr_matrix(StandardScaler().fit(LR_(tr)).transform(LR_(Z))),  # noqa: E731
                                      enc.transform(Z[["hgene", "tgene"]])]).tocsr()
        scores["shortcuts"] = tuple(lr(SH(tr), ytr, [SH(cal), SH(ps)], scale=False))
        if full:
            for t in OR_MODELS_EMB:
                E, lut = emb[t]
                X = lambda Z: E[[lut[s] for s in Z.sha1]]  # noqa: E731
                sc = StandardScaler().fit(X(tr))
                Xtr, Xc, Xp = sc.transform(X(tr)).astype(np.float32), sc.transform(X(cal)).astype(np.float32), sc.transform(pemb[t]).astype(np.float32)
                both = np.mean([train_mlp(Xtr, ytr, Xc, ycal, np.vstack([Xc, Xp]), s) for s in (0, 1, 2)], axis=0)
                scores[f"{t}/mlp"] = (both[:len(Xc)], both[len(Xc):])
            Z = [B.fusionpath_like(Q, Ef, lutf, W, wlut, wt) for Q in (tr, cal)]
            sc = StandardScaler().fit(Z[0])
            Ztr, Zc, Zp = sc.transform(Z[0]).astype(np.float32), sc.transform(Z[1]).astype(np.float32), sc.transform(P_fpl).astype(np.float32)
            both = np.mean([train_mlp(Ztr, ytr, Zc, ycal, np.vstack([Zc, Zp]), s) for s in (0, 1, 2)], axis=0)
            scores["fusionpath_like/mlp"] = (both[:len(Zc)], both[len(Zc):])
        tr_genes = set(tr.hgene) | set(tr.tgene)
        for name, (cs, pp) in scores.items():
            neg = cs[ycal == 0]
            thr = np.quantile(neg, 0.90)
            fs = pd.Series(pp).groupby(ps.fusion.to_numpy()).mean()
            cal_rows.append({"repeat": rep, "model": name, "cal_auroc": roc_auc_score(ycal, cs), "threshold": thr,
                             "panel_vs_cal_benign_auroc": roc_auc_score(np.r_[np.ones(len(fs)), np.zeros(len(neg))], np.r_[fs.to_numpy(), neg])})
            iso.append(ps[["fusion", "disease", "sha1", "length"]].assign(
                repeat=rep, model=name, score=pp, called=pp > thr,
                genes_seen=ps.hgene.isin(tr_genes).astype(int) + ps.tgene.isin(tr_genes).astype(int)))
        print(f"panel {a.labelset} repeat {rep}: {len(tr):,} train ({ytr.mean():.3f} pos)", flush=True)
    iso = pd.concat(iso)
    fus = iso.groupby(["model", "repeat", "fusion"]).agg(share=("called", "mean"), median_len=("length", "median"),
                                                         genes_seen=("genes_seen", "min")).reset_index()
    fus["called"] = fus.share > 0.5
    fus.to_csv(OUT / f"panel_{a.labelset}_fusion_calls.csv", index=False)
    cb = pd.DataFrame(cal_rows)
    cb.to_csv(OUT / f"panel_{a.labelset}_calibration.csv", index=False)
    per = fus.groupby(["model", "repeat"]).agg(called=("called", "sum"),
                                               called_unseen_partner=("called", lambda x: int((x & (fus.loc[x.index, "genes_seen"] < 2)).sum())),
                                               called_long=("called", lambda x: int((x & (fus.loc[x.index, "median_len"] > 1500)).sum())))
    tab = per.groupby("model").agg(called_mean=("called", "mean"), called_min=("called", "min"), called_max=("called", "max"),
                                   called_unseen_partner_mean=("called_unseen_partner", "mean"), called_long_mean=("called_long", "mean"))
    tab = tab.join(cb.groupby("model")[["cal_auroc", "panel_vs_cal_benign_auroc"]].mean())
    tab["n_fusions"] = fus.fusion.nunique()
    tab["n_unseen_partner_fusions"] = fus.drop_duplicates("fusion").genes_seen.lt(2).sum()
    tab.to_csv(OUT / f"panel_{a.labelset}.csv")
    print(tab.round(3).to_string())


# ------------------------------------------------------------------ matched (A3)
def part_matched(a):
    import train_v2 as T
    import train_v2_checks as Ck
    s, emb = T.load()
    s = s.join(Ck.provenance(s, s), on=["pair", "sha1"])
    d = s[s.rt == 0].copy()
    d["log_nseq"] = np.log10(d.groupby("pair").sha1.transform("nunique"))
    g = d.groupby("pair").agg(label=("label", "first"), inter=("inter", "first"), loglen=("log_len", "median"),
                              trans=("A_pipeline", "mean"))
    g["lenbin"] = pd.qcut(g.loglen, 4, labels=False, duplicates="drop")
    g["origin"] = np.where(g.trans == 1, "translated", np.where(g.trans == 0, "database", "mixed"))
    allpairs = s.drop_duplicates("pair")[["pair", "hgene", "tgene"]]
    genes = sorted(set(s.hgene) | set(s.tgene))
    jobs = ["length", "geometry", "shortcuts", "source", "esm2_logreg", "fuson_logreg"]
    comps = [("esm2_logreg", "shortcuts"), ("fuson_logreg", "shortcuts"), ("esm2_logreg", "source"), ("fuson_logreg", "source"),
             ("source", "shortcuts")]
    rows = []
    for draw in a.draws:
        rng = np.random.default_rng(draw)
        keep = []
        for _, q in g.groupby(["inter", "lenbin", "origin"]):
            pos, neg = q.index[q.label == 1].to_numpy(), q.index[q.label == 0].to_numpy()
            n = min(len(pos), len(neg))
            if n:
                keep += list(rng.choice(pos, n, replace=False)) + list(rng.choice(neg, n, replace=False))
        dm = d[d.pair.isin(set(keep))]
        preds = []
        for seed in range(1, 51):
            part, _ = T.split(allpairs, seed)
            x = dm.assign(part=dm.pair.map(part))
            test_seqs = set(x.sha1[x.part == "test"])
            tr = x[(x.part == "train") & ~x.sha1.isin(test_seqs)]
            va = x[(x.part == "val") & ~x.sha1.isin(test_seqs)]
            te = x[x.part == "test"]
            n = [(z.drop_duplicates("pair").label == c).sum() for z in (tr, va, te) for c in (0, 1)]
            if min(n) < 2:
                continue
            vocab = {gg: k for k, gg in enumerate(sorted(set(tr.hgene) | set(tr.tgene)))}
            ytr, wtr = tr.label.to_numpy(), T.weights(tr)
            for name in jobs:
                k = name.split("_")[0]
                if name in ("length", "geometry", "shortcuts"):
                    F = [T.features(name, z, vocab, None) for z in (tr, va, te)]
                elif name == "source":
                    F = [Ck.feats("source", z, vocab, None) for z in (tr, va, te)]
                else:
                    F = [emb[k][z.index.to_numpy()] for z in (tr, va, te)]
                p, _ = T.fit_logreg(F[0], ytr, wtr, F[1], va, F[2])
                preds.append(T.pair_scores(te, p).reset_index().assign(seed=seed, model=name))
        pr = pd.concat(preds)
        gof = dict(zip(s.pair, zip(s.hgene, s.tgene)))
        pr["hgene"] = pr.pair.map(lambda z: gof[z][0]); pr["tgene"] = pr.pair.map(lambda z: gof[z][1])
        wide = pr.pivot_table(index=["seed", "pair", "hgene", "tgene", "label"], columns="model", values="p").reset_index()
        bl = [b for _, b in wide.groupby("seed")]
        rows += boot(bl, jobs, genes, comps, {"analysis": "matched", "draw": draw, "pairs_kept": len(keep)})
        print(f"matched draw {draw}: {len(keep)} pairs", flush=True)
        pd.DataFrame(rows).to_csv(OUT / f"matched_draws_{a.run_name}.csv", index=False)


# ------------------------------------------------------------------ format (A6)
def part_format(a):
    import train_v2 as T
    import train_v2_checks as Ck
    from embed_sequences import labelled_sequences
    s, emb = T.load()
    s = s.join(Ck.provenance(s, s), on=["pair", "sha1"])
    seqs = {hashlib.sha1(x.encode()).hexdigest(): x for x in labelled_sequences()}
    for line in open(P / "data/labels_v2/strict/new_sequences.fasta"):
        if line.strip() and not line.startswith(">"):
            x = line.strip().replace("*", "").upper()
            seqs[hashlib.sha1(x.encode()).hexdigest()] = x
    sq = s.sha1.map(seqs)
    s["starts_M"] = sq.str.startswith("M").astype(float)
    s["nonstandard"] = sq.str.contains("[XBZUOJ]", regex=True).astype(float)
    s["at_cap"] = (sq.str.len() == 2000).astype(float)
    s["origin"] = np.where(s.A_pipeline == 1, "our translation", "database")
    s["log_nseq"] = np.log10(s.groupby("pair").sha1.transform("nunique"))
    desc = s.groupby(["origin", "label"]).agg(sequences=("sha1", "size"), starts_M=("starts_M", "mean"),
                                              nonstandard=("nonstandard", "mean"), at_2000_cap=("at_cap", "mean"),
                                              median_length=("length", "median")).reset_index()
    desc.to_csv(OUT / "format_descriptive.csv", index=False)
    print(desc.round(4).to_string())
    FMT = ["starts_M", "nonstandard", "at_cap"]
    allpairs = s.drop_duplicates("pair")[["pair", "hgene", "tgene"]]
    preds = []
    for seed in range(1, 51):
        part, _ = T.split(allpairs, seed)
        x = s.assign(part=s.pair.map(part))
        test_seqs = set(x.sha1[x.part == "test"])
        tr = x[(x.part == "train") & ~x.sha1.isin(test_seqs)]
        va = x[(x.part == "val") & ~x.sha1.isin(test_seqs)]
        te = x[x.part == "test"]
        vocab = {gg: k for k, gg in enumerate(sorted(set(tr.hgene) | set(tr.tgene)))}
        ytr, wtr = tr.label.to_numpy(), T.weights(tr)
        for name in ["format", "source", "shortcuts", "format+source"]:
            if name == "format":
                F = [z[FMT].to_numpy(np.float32) for z in (tr, va, te)]
            elif name == "source":
                F = [Ck.feats("source", z, vocab, None) for z in (tr, va, te)]
            elif name == "shortcuts":
                F = [T.features("shortcuts", z, vocab, None) for z in (tr, va, te)]
            else:
                F = [np.hstack([z[FMT].to_numpy(np.float32), Ck.feats("source", z, vocab, None)]) for z in (tr, va, te)]
            p, _ = T.fit_logreg(F[0], ytr, wtr, F[1], va, F[2])
            preds.append(T.pair_scores(te, p).reset_index().assign(seed=seed, model=name))
    pr = pd.concat(preds)
    gof = dict(zip(s.pair, zip(s.hgene, s.tgene)))
    pr["hgene"] = pr.pair.map(lambda z: gof[z][0]); pr["tgene"] = pr.pair.map(lambda z: gof[z][1])
    models = ["format", "source", "shortcuts", "format+source"]
    wide = pr.pivot_table(index=["seed", "pair", "hgene", "tgene", "label"], columns="model", values="p").reset_index()
    res = pd.DataFrame(boot([b for _, b in wide.groupby("seed")], models, sorted(set(s.hgene) | set(s.tgene)),
                            [("format", "shortcuts"), ("format+source", "source"), ("source", "format")],
                            {"analysis": "format", "subset": "AB_all"}))
    res.to_csv(OUT / "format.csv", index=False)
    print(res.round(4).to_string())


# ------------------------------------------------------------------ orbase (A2, full OR-rule label set, no embeddings)
def part_orbase(a):
    d = load_labelset("or_rule", None)
    print(f"or_rule, all records: {len(d):,}, {d.label.mean():.3f} pathogenic", flush=True)
    S = B.splits(d, 10)
    K, _ = B.kmer_matrix(d.seq.to_numpy())
    K = K.tocsr()
    pos = {rid: i for i, rid in enumerate(d.index)}
    preds = []
    for k in range(1, 11):
        tr, va, te = S[f"genes_held_out_{k}"]
        T_, E = d.loc[tr], d.loc[te]
        ytr, yte = T_.label.to_numpy(), E.label.to_numpy()
        out = {}
        enc = OneHotEncoder(handle_unknown="ignore").fit(T_[["hgene", "tgene"]])
        out["gene_name"] = lr(enc.transform(T_[["hgene", "tgene"]]), ytr, [enc.transform(E[["hgene", "tgene"]])], scale=False)[0]
        out["gene_role"] = lr(T_[ROLE_COLS].to_numpy(float), ytr, [E[ROLE_COLS].to_numpy(float)], scale=False)[0]
        out["length"] = lr(T_[["log_len"]].to_numpy(), ytr, [E[["log_len"]].to_numpy()])[0]
        ri = lambda X: K[[pos[r] for r in X.index]]  # noqa: E731
        sc = StandardScaler(with_mean=False).fit(ri(T_))
        out["kmer3"] = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0, random_state=B.SEED).fit(
            sc.transform(ri(T_)), ytr).predict_proba(sc.transform(ri(E)))[:, 1]
        out["homology"] = B.homology_scores(T_.seq.to_numpy(), ytr, E.seq.to_numpy(), a.threads)
        for m, p in out.items():
            preds.append(pd.DataFrame({"split": f"genes_held_out_{k}", "model": m, "row_id": E.index, "hgene": E.hgene.to_numpy(),
                                       "tgene": E.tgene.to_numpy(), "label": yte, "score": p}))
        print(f"orbase assignment {k}: train {len(T_):,} ({ytr.mean():.3f} pos) test {len(E):,} ({int(yte.sum())} pos)", flush=True)
    q = pd.concat(preds)
    q.to_csv(OUT / "orbase_predictions.csv.gz", index=False)
    models = ["gene_name", "gene_role", "length", "kmer3", "homology"]
    wide = q.pivot_table(index=["split", "row_id", "hgene", "tgene", "label"], columns="model", values="score").reset_index()
    comps = [(m, "gene_name") for m in models if m != "gene_name"] + [("gene_role", "kmer3"), ("gene_role", "homology")]
    res = pd.DataFrame(boot([g for _, g in wide.groupby("split")], models, sorted(set(d.hgene) | set(d.tgene)), comps,
                            {"analysis": "orbase", "labelset": "or_rule_all_records"}))
    sizes = q.drop_duplicates(["split", "row_id"]).groupby("split").agg(n_test=("label", "size"), pos=("label", "sum"))
    res.to_csv(OUT / "orbase.csv", index=False)
    sizes.to_csv(OUT / "orbase_test_sizes.csv")
    print(sizes.to_string()); print(res.round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--splits", nargs="*", type=int, default=list(range(1, 11)))
    ap.add_argument("--draws", nargs="*", type=int, default=list(range(0, 21)))
    ap.add_argument("--labelset", default="as_published")
    ap.add_argument("--run-name", default="all")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (P / "tmp").mkdir(exist_ok=True)
    t0 = time.time()
    globals()[f"part_{a.part}"](a)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
