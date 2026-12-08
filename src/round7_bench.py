"""Round-7 review analyses (approved 2026-12-08). Outputs in results/round7/.

scen_fp     Major 5: one design for both label sets. Genes (or HGNC families) assigned 70/15/15 per seed; models trained on
            records whose genes are both in the training set, with 15% of those pairs held out; tested on C1 (held-out
            pairs, both genes seen), C2a (head unseen, tail seen), C2b (head seen, tail unseen), C3 (both unseen) and, with
            families held out, C4 (both families unseen). Also random rows, full and size-matched to the gene-disjoint
            training set. FusionPath-style labels; logistic regression (C = 1 for gene names, roles, 3-mers, length and
            physicochemical features; C = 0.1 for embeddings); record- and pair-level metrics; gene-resampled CIs.
scen_grf    The same design for gene-role-free labels (pair-level; logistic regression with C chosen on validation pairs).
physfp      Major 6: physicochemical/disorder baseline on the exact FusionPath-style held-out-gene splits, and the primary
            family of pLM MLPs against 3-mer composition, homology, physicochemical/disorder features and wild-type partner
            embeddings (Holm), from the saved predictions.
matched2    Major 3: matched set; provenance-adjusted baseline (shortcut + data-source features) against the same plus each
            embedding, plus 32 principal components, and stacked.
concordant  Major 4: gene-role-free analyses repeated on concordant, high-confidence translations only, and on breakpoints
            with a single in-frame product.
attrition2  Major 4: coordinate and strand diagnostics, reasons for attrition by source and label, gene-identity
            disagreements, and a verification set against FusionPath's own sequences.
exposure    Major 7: FusOn-pLM pretraining exposure (exact sequence, homologue by MMseqs2, gene pair, 50-residue partner
            fragment, junction window) of panel isoforms, triage candidates and gene-role-free sequences.
subsetstats Major 8.3: both-genes-unseen subset with a fixed eligible set (assignments with >= 3 negatives) and pooled
            (micro-averaged) AUROC, gene-resampled.
Usage: python round7_bench.py <part> [--seeds 1 2 ...]
"""
import argparse
import hashlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f2p_root import F2P_CACHE, F2P_ROOT, MMSEQS  # noqa: E402,F401

P = F2P_ROOT
import physchem as PC  # noqa: E402
import reanalysis as RA  # noqa: E402

OUT = P / "results/round7"
OUT.mkdir(parents=True, exist_ok=True)
sha = lambda s: hashlib.sha1(s.encode()).hexdigest()  # noqa: E731
TAGS_FP = ["esm2_650m", "prot_t5", "fuson_plm"]


def auprc_at(y, p, prev=0.10):
    """AUPRC re-weighted to a fixed prevalence, so scenarios with different prevalence are comparable."""
    w = np.where(y == 1, prev / max(y.mean(), 1e-9), (1 - prev) / max(1 - y.mean(), 1e-9))
    return average_precision_score(y, p, sample_weight=w)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def boot_family(blocks, models, genes, comps, extra):
    pt, dr, per = RA.gene_boot(blocks, models, genes)
    rows = RA.summarise(pt, dr, per, models, comps, extra)
    j = {m: i for i, m in enumerate(models)}
    for r in rows:
        if r.get("kind") == "difference":
            a, b = [x.strip() for x in r["name"].split(" - ")]
            d = dr[:, j[a]] - dr[:, j[b]]
            d = d[~np.isnan(d)]
            r["p_two_sided"] = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) else np.nan
            r["n_boot"] = len(d)
    return rows


# ------------------------------------------------------------------ shared: split design
def assign(units, seed, p=(0.70, 0.15, 0.15)):
    return dict(zip(units, np.random.default_rng(seed).choice(3, size=len(units), p=p)))


def scenario_masks(h, t, pairs, seed):
    """h, t: set of each record's head and tail (0 train, 1 val, 2 test). Returns train mask, val mask and test masks."""
    pool = (h == 0) & (t == 0)
    up = pd.unique(pairs[pool])
    rng = np.random.default_rng(seed + 1000)
    held = set(rng.choice(up, size=int(round(0.15 * len(up))), replace=False))
    c1 = pool & np.isin(pairs, list(held))
    train = pool & ~c1
    val = ((h <= 1) & (t <= 1)) & ((h == 1) | (t == 1))
    tests = {"C1": c1, "C2a": (h == 2) & (t == 0), "C2b": (h == 0) & (t == 2), "C3": (h == 2) & (t == 2)}
    return train, val, tests


# ------------------------------------------------------------------ scen_fp
def part_scen_fp(a):
    import fp_benchmark_rev as B
    import train_v2 as T
    d = B.load("as_published")
    emb = {t: B.load_emb(t) for t in TAGS_FP}
    d = d[np.logical_and.reduce([d.sha1.isin(emb[t][1]).to_numpy() for t in TAGS_FP])]
    role_cols = [f"{s}_{k}" for s in "ht" for k in ("onc", "tsg", "clingen", "civic")]
    K, _ = B.kmer_matrix(d.seq.to_numpy()); K = K.tocsr()
    PH = PC.matrix(d.seq.to_numpy())
    d["log_len"] = np.log10(d.seq.str.len())
    genes = np.array(sorted(set(d.hgene) | set(d.tgene)))
    fam = {g: T.family_of(g) for g in genes}
    pairs = d.pair.to_numpy()
    preds, counts = [], []

    def fit_predict(tr, tests):
        T_ = d.iloc[tr]; ytr = T_.label.to_numpy(); out = {}
        if len(np.unique(ytr)) < 2:
            return out
        enc = OneHotEncoder(handle_unknown="ignore").fit(T_[["hgene", "tgene"]])
        mods = {"gene_name": (lambda Z: enc.transform(Z[["hgene", "tgene"]]), 1.0, False),
                "gene_role": (lambda Z: Z[role_cols].to_numpy(float), 1.0, False),
                "kmer3": (lambda Z: K[d.index.get_indexer(Z.index)], 1.0, True),
                "length": (lambda Z: Z[["log_len"]].to_numpy(float), 1.0, True),
                "physchem": (lambda Z: PH[d.index.get_indexer(Z.index)], 1.0, True)}
        for tag in TAGS_FP:
            Em, lut = emb[tag]
            mods[f"{tag}/logreg"] = (lambda Z, Em=Em, lut=lut: Em[[lut[s] for s in Z.sha1]], 0.1, True)
        for name, (f, C, scale) in mods.items():
            Xtr = f(T_)
            if scale:
                from scipy import sparse
                sc = StandardScaler(with_mean=not sparse.issparse(Xtr)).fit(Xtr)
                tf = sc.transform
            else:
                tf = lambda x: x  # noqa: E731
            m = LogisticRegression(max_iter=3000, class_weight="balanced", C=C, random_state=42).fit(tf(Xtr), ytr)
            for sc_name, idx in tests.items():
                if len(idx):
                    out.setdefault(sc_name, {})[name] = m.predict_proba(tf(f(d.iloc[idx])))[:, 1]
        return out

    for seed in a.seeds:
        t0 = time.time()
        for mode in ("gene", "family"):
            if mode == "gene":
                am = assign(genes, seed)
            else:
                units = np.array(sorted(set(fam.values()))); af = assign(units, seed + 100); am = {g: af[fam[g]] for g in genes}
            h, t = d.hgene.map(am).to_numpy(), d.tgene.map(am).to_numpy()
            train, val, tests = scenario_masks(h, t, pairs, seed)
            if mode == "family":
                tests = {"C4": tests["C3"]}
            tr = np.where(train)[0]
            tests_idx = {k: np.where(v)[0] for k, v in tests.items()}
            res = fit_predict(tr, tests_idx)
            for sc_name, ms in res.items():
                E = d.iloc[tests_idx[sc_name]]
                counts.append({"labelset": "FusionPath-style", "seed": seed, "scenario": sc_name, "n_train": len(tr),
                               "n_train_pos": int(d.label.iloc[tr].sum()), "n_test": len(E), "n_test_pos": int(E.label.sum()),
                               "n_test_pairs": E.pair.nunique()})
                for mname, p in ms.items():
                    preds.append(pd.DataFrame({"seed": seed, "scenario": sc_name, "model": mname, "row_id": E.index,
                                               "hgene": E.hgene.to_numpy(), "tgene": E.tgene.to_numpy(), "pair": E.pair.to_numpy(),
                                               "label": E.label.to_numpy(), "score": p}))
            if mode == "gene":
                n_match = len(tr)
        perm = np.random.default_rng(seed + 2000).permutation(len(d))
        te = perm[: int(0.30 * len(d))]; rest = perm[int(0.30 * len(d)):]
        for sc_name, trr in (("R_random_rows", rest), ("R_random_rows_size_matched", rest[:n_match])):
            res = fit_predict(trr, {sc_name: te})
            E = d.iloc[te]
            counts.append({"labelset": "FusionPath-style", "seed": seed, "scenario": sc_name, "n_train": len(trr),
                           "n_train_pos": int(d.label.iloc[trr].sum()), "n_test": len(E), "n_test_pos": int(E.label.sum()),
                           "n_test_pairs": E.pair.nunique()})
            for mname, p in res.get(sc_name, {}).items():
                preds.append(pd.DataFrame({"seed": seed, "scenario": sc_name, "model": mname, "row_id": E.index,
                                           "hgene": E.hgene.to_numpy(), "tgene": E.tgene.to_numpy(), "pair": E.pair.to_numpy(),
                                           "label": E.label.to_numpy(), "score": p}))
        print(f"scen_fp seed {seed}: {time.time() - t0:.0f}s", flush=True)
    tag = "_".join(map(str, a.seeds))
    pd.concat(preds).to_csv(OUT / f"scen_fp_predictions_{tag}.csv.gz", index=False)
    pd.DataFrame(counts).to_csv(OUT / f"scen_fp_counts_{tag}.csv", index=False)


def summarise_scen(label, files_pred, files_count, record_level):
    pr = pd.concat([pd.read_csv(f) for f in files_pred]); ct = pd.concat([pd.read_csv(f) for f in files_count])
    rows = []
    for (seed, sc, m), q in pr.groupby(["seed", "scenario", "model"]):
        y, p = q.label.to_numpy(), q.score.to_numpy()
        if len(np.unique(y)) < 2:
            continue
        g = q.groupby("pair").agg(label=("label", "mean"), score=("score", "mean"))
        gl = (g.label >= 0.5).astype(int)
        r = {"labelset": label, "seed": seed, "scenario": sc, "model": m, "pair_AUROC": roc_auc_score(gl, g.score) if gl.nunique() == 2 else np.nan,
             "prevalence_pairs": gl.mean()}
        if record_level:
            r.update({"record_AUROC": roc_auc_score(y, p), "record_AUPRC": average_precision_score(y, p),
                      "record_AUPRC_at_10pct": auprc_at(y, p), "prevalence_records": y.mean()})
        rows.append(r)
    met = pd.DataFrame(rows)
    # gene-resampled CIs on pair-level scores per scenario
    genes = sorted(set(pr.hgene) | set(pr.tgene))
    models = sorted(pr.model.unique())
    plm = [m for m in models if "/" in m or m.endswith("_logreg") or "+" in m]
    base = [m for m in ("physchem", "kmer3", "length", "gene_name", "shortcuts", "source") if m in models]
    comps = [(x, b) for x in plm for b in base]
    brow = []
    for sc, q in pr.groupby("scenario"):
        g = q.groupby(["seed", "pair", "hgene", "tgene", "model"]).agg(label=("label", "mean"), p=("score", "mean")).reset_index()
        g["label"] = (g.label >= 0.5).astype(int)
        wide = g.pivot_table(index=["seed", "pair", "hgene", "tgene", "label"], columns="model", values="p").reset_index()
        bl = [b.dropna(subset=models) for _, b in wide.groupby("seed")]
        bl = [b for b in bl if 0 < b.label.sum() < len(b)]
        if len(bl) < 2:
            continue
        brow += boot_family(bl, models, genes, comps, {"labelset": label, "scenario": sc, "n_assignments": len(bl)})
    return met, ct, pd.DataFrame(brow)


# ------------------------------------------------------------------ gene-role-free helpers
def load_grf():
    import train_v2 as T
    import train_v2_checks as Ck
    s, emb = T.load()
    s = s.join(Ck.provenance(s, s), on=["pair", "sha1"])
    from embed_sequences import labelled_sequences
    seqs = {sha(x): x for x in labelled_sequences()}
    for line in open(P / "data/labels_v2/strict/new_sequences.fasta"):
        if line.strip() and not line.startswith(">"):
            x = line.strip().replace("*", "").upper(); seqs[sha(x)] = x
    s["seq"] = s.sha1.map(seqs)
    assert s.seq.notna().all()
    return s, emb


GRF_TAGS = ["esm2", "esm2_3b", "prot_t5", "fuson"]


def grf_jobs(T, Ck, emb, vocab, PH):
    jobs = {"shortcuts": lambda x: T.features("shortcuts", x, vocab, None),
            "gene_name": lambda x: T.features("gene_name", x, vocab, None),
            "length": lambda x: T.features("length", x, vocab, None),
            "physchem": lambda x: PH[x.index.to_numpy()],
            "source": lambda x: Ck.feats("source", x, vocab, None)}
    for k in GRF_TAGS:
        jobs[f"{k}_logreg"] = lambda x, k=k: emb[k][x.index.to_numpy()]
    for k in ("esm2", "prot_t5"):
        jobs[f"{k}+shortcuts"] = lambda x, k=k: T.features("plm+shortcuts", x, vocab, emb[k][x.index.to_numpy()])
    jobs["physchem+shortcuts"] = lambda x: np.hstack([T.features("shortcuts", x, vocab, None), PH[x.index.to_numpy()]])
    return jobs


def part_scen_grf(a):
    import train_v2 as T
    import train_v2_checks as Ck
    s, emb = load_grf()
    s["log_nseq"] = np.log10(s.groupby("pair").sha1.transform("nunique"))
    PH = PC.matrix(s.seq.to_numpy())
    genes = np.array(sorted(set(s.hgene) | set(s.tgene)))
    fam = {g: T.family_of(g) for g in genes}
    preds, counts = [], []
    for seed in a.seeds:
        for mode in ("gene", "family"):
            if mode == "gene":
                am = assign(genes, seed)
            else:
                units = np.array(sorted(set(fam.values()))); af = assign(units, seed + 100); am = {g: af[fam[g]] for g in genes}
            h, t = s.hgene.map(am).to_numpy(), s.tgene.map(am).to_numpy()
            train, val, tests = scenario_masks(h, t, s.pair.to_numpy(), seed)
            if mode == "family":
                tests = {"C4": tests["C3"]}
            test_seqs = set(s.sha1[np.logical_or.reduce(list(tests.values()))])
            tr = s[train & ~s.sha1.isin(test_seqs).to_numpy()]; va = s[val & ~s.sha1.isin(test_seqs).to_numpy()]
            if min(tr.label.nunique(), va.label.nunique()) < 2:
                continue
            vocab = {g: j for j, g in enumerate(sorted(set(tr.hgene) | set(tr.tgene)))}
            ytr, wtr = tr.label.to_numpy(), T.weights(tr)
            te_all = s[np.logical_or.reduce(list(tests.values()))]
            for sc_name, msk in tests.items():
                te = s[msk]
                counts.append({"labelset": "gene-role-free", "seed": seed, "scenario": sc_name, "n_train_pairs": tr.pair.nunique(),
                               "n_train_pos_pairs": int(tr.drop_duplicates("pair").label.sum()), "n_test_pairs": te.pair.nunique(),
                               "n_test_pos_pairs": int(te.drop_duplicates("pair").label.sum())})
            for name, f in grf_jobs(T, Ck, emb, vocab, PH).items():
                p, _ = T.fit_logreg(f(tr), ytr, wtr, f(va), va, f(te_all))
                ps = pd.Series(p, index=te_all.index)
                for sc_name, msk in tests.items():
                    te = s[msk]
                    if te.label.nunique() < 2:
                        continue
                    g = T.pair_scores(te, ps.loc[te.index].to_numpy()).reset_index()
                    g["hgene"] = g.pair.str.split("::").str[0]; g["tgene"] = g.pair.str.split("::").str[1]
                    preds.append(g.rename(columns={"p": "score"}).assign(seed=seed, scenario=sc_name, model=name))
        print(f"scen_grf seed {seed} done", flush=True)
    tag = "_".join(map(str, a.seeds))
    pd.concat(preds).to_csv(OUT / f"scen_grf_predictions_{tag}.csv.gz", index=False)
    pd.DataFrame(counts).to_csv(OUT / f"scen_grf_counts_{tag}.csv", index=False)


def part_scen_summary(a):
    for lab, pref, rec in (("FusionPath-style", "scen_fp", True), ("gene-role-free", "scen_grf", False)):
        fp = sorted(OUT.glob(f"{pref}_predictions_*.csv.gz")); fc = sorted(OUT.glob(f"{pref}_counts_*.csv"))
        if not fp:
            continue
        met, ct, br = summarise_scen(lab, fp, fc, rec)
        met.to_csv(OUT / f"{pref}_metrics.csv", index=False); ct.to_csv(OUT / f"{pref}_counts.csv", index=False)
        br.to_csv(OUT / f"{pref}_bootstrap.csv", index=False)
        pd.set_option("display.width", 250)
        cols = [c for c in ("record_AUROC", "pair_AUROC") if c in met]
        print(met.groupby(["scenario", "model"])[cols].mean().unstack(0).round(3).to_string())
        print(ct.groupby("scenario").median(numeric_only=True).round(0).to_string())


# ------------------------------------------------------------------ physfp
def part_physfp(a):
    import fp_benchmark_rev as B
    from train_seq_models import train_mlp
    d = B.load("as_published")
    emb = {t: B.load_emb(t) for t in ["esm2_650m", "fuson_plm", "fuson_plm_native", "esm2_3b", "prot_t5"]}
    d = d[np.logical_and.reduce([d.sha1.isin(emb[t][1]).to_numpy() for t in emb])]
    S = B.splits(d, 10)
    PH = PC.matrix(d.seq.to_numpy())
    preds = []
    for k in range(1, 11):
        tr, va, te = S[f"genes_held_out_{k}"]
        T_, V, E = d.loc[tr], d.loc[va], d.loc[te]
        ix = lambda Z: d.index.get_indexer(Z.index)  # noqa: E731
        sc = StandardScaler().fit(PH[ix(T_)])
        Xtr, Xva, Xte = [sc.transform(PH[ix(Z)]).astype(np.float32) for Z in (T_, V, E)]
        p_lr = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0).fit(Xtr, T_.label).predict_proba(Xte)[:, 1]
        p_mlp = np.mean([train_mlp(Xtr, T_.label.to_numpy(), Xva, V.label.to_numpy(), Xte, s_) for s_ in (0, 1, 2)], axis=0)
        for name, p in (("physchem/logreg", p_lr), ("physchem/mlp", p_mlp)):
            preds.append(pd.DataFrame({"labelset": "as_published", "split": f"genes_held_out_{k}", "model": name, "row_id": E.index,
                                       "hgene": E.hgene.to_numpy(), "tgene": E.tgene.to_numpy(), "pair": E.pair.to_numpy(),
                                       "label": E.label.to_numpy(), "score": p}))
        print(f"physfp split {k}", flush=True)
    phys = pd.concat(preds); phys.to_csv(OUT / "physfp_predictions.csv.gz", index=False)
    main = pd.concat([pd.read_csv(f) for f in sorted((P / "results/fp_rev").glob("predictions_*.csv.gz"))])
    main = main[(main.labelset == "as_published") & main.split.str.startswith("genes_held_out")]
    wt = pd.read_csv(P / "results/round4/fpextra_predictions.csv.gz")
    wt = wt[(wt.labelset == "as_published") & (wt.model == "wt_only/mlp")]
    allp = pd.concat([main, wt, phys], ignore_index=True)
    plm = ["esm2_650m/mlp", "esm2_3b/mlp", "prot_t5/mlp", "fuson_plm/mlp"]
    base = ["kmer3", "homology", "physchem/mlp", "wt_only/mlp"]
    models = plm + base + ["gene_name", "physchem/logreg"]
    wide = allp[allp.model.isin(models)].pivot_table(index=["split", "row_id", "hgene", "tgene", "label"], columns="model",
                                                      values="score").reset_index()
    bl = [b.dropna(subset=models) for _, b in wide.groupby("split")]
    genes = sorted(set(d.hgene) | set(d.tgene))
    comps = [(x, b) for x in plm for b in base]
    rows = boot_family(bl, models, genes, comps, {"analysis": "primary_family_r7", "n_assignments": len(bl)})
    res = pd.DataFrame(rows)
    dif = res.kind == "difference"
    res.loc[dif, "p_holm"] = holm(res.loc[dif, "p_two_sided"].fillna(1).to_numpy())
    res.to_csv(OUT / "physfp_primary_family.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[res.kind == "model"][["name", "AUROC", "ci_lo", "ci_hi"]].round(3).to_string())
    print(res[dif][["name", "AUROC", "ci_lo", "ci_hi", "p_two_sided", "p_holm"]].round(3).to_string())


# ------------------------------------------------------------------ matched2
def part_matched2(a):
    import train_v2 as T
    import train_v2_checks as C
    s, emb = T.load()
    s = s.join(C.provenance(s, s), on=["pair", "sha1"])
    d = s[s.rt == 0].copy()
    d["log_nseq"] = np.log10(d.groupby("pair").sha1.transform("nunique"))
    g = d.groupby("pair").agg(label=("label", "first"), inter=("inter", "first"), loglen=("log_len", "median"), trans=("A_pipeline", "mean"))
    g["lenbin"] = pd.qcut(g.loglen, 4, labels=False, duplicates="drop")
    g["origin"] = np.where(g.trans == 1, "translated", np.where(g.trans == 0, "database", "mixed"))
    rng = np.random.default_rng(0); keep = []
    for _, q in g.groupby(["inter", "lenbin", "origin"]):
        pos, neg = q.index[q.label == 1].to_numpy(), q.index[q.label == 0].to_numpy(); n = min(len(pos), len(neg))
        if n:
            keep += list(rng.choice(pos, n, replace=False)) + list(rng.choice(neg, n, replace=False))
    dm = d[d.pair.isin(set(keep))]
    print(f"matched set: {len(keep)} pairs, {len(dm)} sequences", flush=True)
    allpairs = s.drop_duplicates("pair")[["pair", "hgene", "tgene"]]
    tags = ["esm2", "fuson", "prot_t5"]
    preds = []
    for seed in range(1, 51):
        part, _ = T.split(allpairs, seed)
        x = dm.assign(part=dm.pair.map(part))
        test_seqs = set(x.sha1[x.part == "test"])
        tr = x[(x.part == "train") & ~x.sha1.isin(test_seqs)]; va = x[(x.part == "val") & ~x.sha1.isin(test_seqs)]; te = x[x.part == "test"]
        n = [(z.drop_duplicates("pair").label == c).sum() for z in (tr, va, te) for c in (0, 1)]
        if min(n) < 2:
            continue
        vocab = {gg: k for k, gg in enumerate(sorted(set(tr.hgene) | set(tr.tgene)))}
        ytr, wtr = tr.label.to_numpy(), T.weights(tr)
        base = [np.hstack([T.features("shortcuts", z, vocab, None), C.feats("source", z, vocab, None)]) for z in (tr, va, te)]
        out = {}
        p0, _ = T.fit_logreg(base[0], ytr, wtr, base[1], va, np.vstack([base[1], base[2]]))
        out["shortcuts+source"] = p0[len(va):]
        pv0 = p0[:len(va)]
        for k in tags:
            E = [emb[k][z.index.to_numpy()] for z in (tr, va, te)]
            F = [np.hstack([base[i], E[i]]) for i in range(3)]
            out[f"{k}+shortcuts+source"], _ = T.fit_logreg(F[0], ytr, wtr, F[1], va, F[2])
            pca = PCA(n_components=32, random_state=0).fit(E[0])
            F = [np.hstack([base[i], pca.transform(E[i])]) for i in range(3)]
            out[f"{k}_pca32+shortcuts+source"], _ = T.fit_logreg(F[0], ytr, wtr, F[1], va, F[2])
            pe, _ = T.fit_logreg(E[0], ytr, wtr, E[1], va, np.vstack([E[1], E[2]]))
            Z_va = np.column_stack([pv0, pe[:len(va)]]); Z_te = np.column_stack([out["shortcuts+source"], pe[len(va):]])
            st = LogisticRegression(max_iter=2000).fit(Z_va, va.label.to_numpy())
            out[f"{k}_stacked+shortcuts+source"] = st.predict_proba(Z_te)[:, 1]
        for name, p in out.items():
            preds.append(T.pair_scores(te, p).assign(seed=seed, model=name))
    pr = pd.concat(preds).reset_index()
    gof = dict(zip(s.pair, zip(s.hgene, s.tgene)))
    pr["hgene"] = pr.pair.map(lambda z: gof[z][0]); pr["tgene"] = pr.pair.map(lambda z: gof[z][1])
    pr.to_csv(OUT / "matched2_predictions.csv.gz", index=False)
    models = sorted(pr.model.unique())
    wide = pr.pivot_table(index=["seed", "pair", "hgene", "tgene", "label"], columns="model", values="p").reset_index()
    bl = [b.dropna(subset=models) for _, b in wide.groupby("seed")]
    bl = [b for b in bl if 0 < b.label.sum() < len(b)]
    comps = [(m, "shortcuts+source") for m in models if m != "shortcuts+source"]
    res = pd.DataFrame(boot_family(bl, models, sorted(set(s.hgene) | set(s.tgene)), comps,
                                   {"analysis": "matched_provenance_adjusted", "n_assignments": len(bl), "matched_pairs": len(keep)}))
    res.to_csv(OUT / "matched2.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[["kind", "name", "AUROC", "ci_lo", "ci_hi"]].round(3).to_string())


# ------------------------------------------------------------------ concordant
def part_concordant(a):
    import build_labels_v2 as BL
    import train_v2 as T
    import train_v2_checks as Ck
    s, emb = T.load()
    s = s.join(Ck.provenance(s, s), on=["pair", "sha1"])
    tr_ = pd.read_csv(P / "data/labels_v2/rebuilt_sequences.csv.gz", low_memory=False)
    tr_ = tr_[tr_.frame == "in_frame"].copy()
    tr_["sha1"] = tr_.aa_seq.astype(str).str.replace("*", "", regex=False).str.upper().map(sha)
    tr_["pair"] = [BL.pkey(h, t) for h, t in zip(tr_.head_gene, tr_.tail_gene)]
    meta = tr_.groupby("sha1").agg(both_mane=("both_mane", "max"), single=("n_unique_inframe", "min"))
    s["both_mane"] = s.sha1.map(meta.both_mane); s["single"] = s.sha1.map(meta.single)  # keeps row order (aligned with emb)
    db = s.A_pipeline == 0
    hi = db | ((s.A_pipeline == 1) & s.both_mane.fillna(False).astype(bool) & (s.single == 1))
    single = db | ((s.A_pipeline == 1) & (s.single == 1))
    variants = {"all": np.ones(len(s), bool), "high_confidence": hi.to_numpy(), "single_product": single.to_numpy()}
    cnt = []
    for v, m in variants.items():
        q = s[m]
        cnt.append({"variant": v, "sequences": len(q), "pairs": q.pair.nunique(), "pos_pairs": int(q.drop_duplicates("pair").label.sum()),
                    "neg_pairs": int((q.drop_duplicates("pair").label == 0).sum()), "translated_sequences": int((q.A_pipeline == 1).sum())})
    pd.DataFrame(cnt).to_csv(OUT / "concordant_counts.csv", index=False)
    print(pd.DataFrame(cnt).to_string(), flush=True)
    allpairs = s.drop_duplicates("pair")[["pair", "hgene", "tgene"]]
    tags = ["esm2", "fuson", "prot_t5", "esm2_3b"]
    preds = []
    for v, m in variants.items():
        for sub in ("AB_all", "AB_nonRT"):
            d0 = s[m & ((s.rt == 0).to_numpy() if sub == "AB_nonRT" else True)].copy()
            d0["log_nseq"] = np.log10(d0.groupby("pair").sha1.transform("nunique"))
            for seed in T.SEEDS:
                part, _ = T.split(allpairs, seed)
                d = d0.assign(part=d0.pair.map(part))
                test_seqs = set(d.sha1[d.part == "test"])
                tr = d[(d.part == "train") & ~d.sha1.isin(test_seqs)]; va = d[(d.part == "val") & ~d.sha1.isin(test_seqs)]; te = d[d.part == "test"]
                n = [(x.drop_duplicates("pair").label == c).sum() for x in (tr, va, te) for c in (0, 1)]
                if min(n) < 2:
                    continue
                vocab = {g: j for j, g in enumerate(sorted(set(tr.hgene) | set(tr.tgene)))}
                ytr, wtr = tr.label.to_numpy(), T.weights(tr)
                jobs = {"shortcuts": lambda x: T.features("shortcuts", x, vocab, None), "source": lambda x: Ck.feats("source", x, vocab, None)}
                for k in tags:
                    jobs[f"{k}_logreg"] = lambda x, k=k: emb[k][x.index.to_numpy()]
                    jobs[f"{k}+shortcuts"] = lambda x, k=k: T.features("plm+shortcuts", x, vocab, emb[k][x.index.to_numpy()])
                for name, f in jobs.items():
                    p, _ = T.fit_logreg(f(tr), ytr, wtr, f(va), va, f(te))
                    preds.append(T.pair_scores(te, p).reset_index().assign(variant=v, subset=sub, seed=seed, model=name))
            print(f"concordant {v} {sub} done", flush=True)
    pr = pd.concat(preds)
    gof = dict(zip(s.pair, zip(s.hgene, s.tgene)))
    pr["hgene"] = pr.pair.map(lambda z: gof[z][0]); pr["tgene"] = pr.pair.map(lambda z: gof[z][1])
    pr.to_csv(OUT / "concordant_predictions.csv.gz", index=False)
    rows = []
    genes = sorted(set(s.hgene) | set(s.tgene))
    for (v, sub), q in pr.groupby(["variant", "subset"]):
        models = sorted(q.model.unique())
        wide = q.pivot_table(index=["seed", "pair", "hgene", "tgene", "label"], columns="model", values="p").reset_index()
        bl = [b.dropna(subset=models) for _, b in wide.groupby("seed")]
        bl = [b for b in bl if 0 < b.label.sum() < len(b)]
        comps = [(f"{k}+shortcuts", "shortcuts") for k in tags] + [(f"{k}_logreg", "shortcuts") for k in tags] + [("source", "shortcuts")]
        rows += boot_family(bl, models, genes, comps, {"variant": v, "subset": sub, "n_assignments": len(bl)})
    res = pd.DataFrame(rows); res.to_csv(OUT / "concordant.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[res.kind == "difference"][["variant", "subset", "name", "AUROC", "ci_lo", "ci_hi"]].round(3).to_string())
    print(res[(res.kind == "model") & res.name.isin(["shortcuts", "source", "esm2_logreg"])][["variant", "subset", "name", "AUROC"]].round(3).to_string())


# ------------------------------------------------------------------ attrition2
def part_attrition2(a):
    import build_labels_v2 as BL
    import translate_breakpoints as TB
    seqs, cds, tx, donors, acceptors = TB.load_transcripts()
    ch = TB.chimeras()
    fpl = pd.read_csv(P / "data/fusionpath_rebuild/01_source_data/merged/merged_fusions.filtered.hg38.formatted.labeled.csv",
                      usecols=["cancer_label"], low_memory=False)
    ch["label"] = np.where(ch.source == "fusionpath", ch.source_row.map(lambda r: fpl.cancer_label.iloc[int(r)] if r == r else None), "normal tissue (Singh)")
    pc_genes = {m["gene_name"] for m in tx.values()}; pc_ids = {m["gene_id"] for m in tx.values()}
    gc = BL.gene_coords()
    key = ["chr1", "bp1", "strand1", "chr2", "bp2", "strand2"]
    u = ch.drop_duplicates(key + ["source"]).copy()

    def status(table, c, st, b):
        if table.get((c, st, b)):
            return "exact"
        if table.get((c, st, b + 1)) or table.get((c, st, b - 1)):
            return "off_by_one"
        return "none"
    u["head_match"] = [status(donors, c, s_, b) for c, s_, b in zip(u.chr1, u.strand1, u.bp1)]
    u["tail_match"] = [status(acceptors, c, s_, b) for c, s_, b in zip(u.chr2, u.strand2, u.bp2)]
    u["head_pc"] = u.gene1.astype(str).str.upper().map(BL.norm).isin(pc_genes) | u.ens1.isin(pc_ids)
    u["tail_pc"] = u.gene2.astype(str).str.upper().map(BL.norm).isin(pc_genes) | u.ens2.isin(pc_ids)

    def in_body(g, c, b):
        x = gc.get(BL.norm(str(g).upper()))
        return bool(x and x[0] == c and x[1] <= b <= x[2])
    u["head_in_gene"] = [in_body(g, c, b) for g, c, b in zip(u.gene1, u.chr1, u.bp1)]
    u["tail_in_gene"] = [in_body(g, c, b) for g, c, b in zip(u.gene2, u.chr2, u.bp2)]
    tr = pd.read_csv(P / "data/labels_v2/rebuilt_sequences.csv.gz", low_memory=False)
    u = u.merge(tr[key + ["frame", "aa_len", "head_gene", "tail_gene", "head_ens", "tail_ens", "both_mane", "n_unique_inframe"]], on=key, how="left")

    def reason(r):
        if not (r.head_pc and r.tail_pc):
            return "a partner gene is not protein-coding"
        if r.head_match == "exact" and r.tail_match == "exact":
            return "translated" if r.frame == "in_frame" else f"exon boundaries, not in frame ({r.frame})"
        if "off_by_one" in (r.head_match, r.tail_match) and "none" not in (r.head_match, r.tail_match):
            return "exon boundary only at +/-1 base"
        if r.head_in_gene and r.tail_in_gene:
            return "breakpoint inside the gene but not at an exon boundary"
        return "breakpoint outside the annotated gene"
    u["reason"] = u.apply(reason, axis=1)
    att = u.groupby(["source", "label", "reason"]).size().unstack(fill_value=0)
    att.to_csv(OUT / "attrition2_reasons.csv")
    sg = u[(u.source == "singh2020") & u.frame.notna()].copy()
    sg["head_agree"] = sg.ens1.astype(str).str.split(".").str[0] == sg.head_ens.astype(str)
    sg["tail_agree"] = sg.ens2.astype(str).str.split(".").str[0] == sg.tail_ens.astype(str)
    dis = sg[~sg.head_agree | ~sg.tail_agree].copy()

    def overlap(gA, gB):
        x, y = gc.get(BL.norm(str(gA).upper())), gc.get(BL.norm(str(gB).upper()))
        return bool(x and y and x[0] == y[0] and x[1] <= y[2] and y[1] <= x[2])
    dis["reported_vs_ours_overlap"] = [overlap(a_, b_) if not ha else overlap(c_, d_) for a_, b_, c_, d_, ha in
                                       zip(dis.gene1, dis.head_gene, dis.gene2, dis.tail_gene, dis.head_agree)]
    dis[["gene1", "gene2", "head_gene", "tail_gene", "head_agree", "tail_agree", "reported_vs_ours_overlap", "frame"]].to_csv(
        OUT / "attrition2_singh_gene_disagreements.csv", index=False)
    summ = {"singh_products": len(sg), "head_agree": float(sg.head_agree.mean()), "tail_agree": float(sg.tail_agree.mean()),
            "disagreements": len(dis), "disagreements_overlapping_genes": float(dis.reported_vs_ours_overlap.mean()) if len(dis) else np.nan}
    pd.DataFrame([summ]).to_csv(OUT / "attrition2_singh_summary.csv", index=False)
    # verification set: FusionPath records with an in-frame product, our junction window against FusionPath's own sequence
    fp = ch[ch.source == "fusionpath"].merge(tr[key + ["frame", "aa_seq", "head_aa", "both_mane"]], on=key, how="inner")
    fp = fp[(fp.frame == "in_frame") & fp.given_aa.notna()].copy()
    fp["given"] = fp.given_aa.astype(str).str.replace("*", "", regex=False).str.upper()
    fp["junction20"] = [s_[max(0, h - 10):h + 10] if isinstance(s_, str) else "" for s_, h in zip(fp.aa_seq, fp.head_aa.astype(int))]
    fp["junction_in_given"] = [j in g for j, g in zip(fp.junction20, fp.given)]
    fp["identical"] = fp.aa_seq == fp.given
    ver = fp.groupby("label").agg(records=("given", "size"), identical=("identical", "mean"), junction_window_in_fusionpath_sequence=("junction_in_given", "mean"))
    ver.to_csv(OUT / "attrition2_verification_summary.csv")
    rng = np.random.default_rng(7)
    smp = pd.concat([q.sample(min(20, len(q)), random_state=7) for _, q in fp.groupby("label")])
    smp[["label", "gene1", "gene2"] + key + ["head_aa", "both_mane", "junction20", "junction_in_given", "identical"]].to_csv(
        OUT / "attrition2_verification_set.csv", index=False)
    pd.set_option("display.width", 250)
    print(att.to_string()); print(summ); print(ver.round(3).to_string())


# ------------------------------------------------------------------ exposure
def part_exposure(a):
    import build_labels_v2 as BL
    snap = next((P / "models/hf_cache/hub/models--ChatterjeeLab--FusOn-pLM/snapshots").iterdir()) / "fuson_plm/data"
    train = pd.read_csv(snap / "splits/train_df.csv", usecols=["sequence"]).sequence.astype(str).str.upper()
    train = train.drop_duplicates()
    db = pd.read_csv(snap / "fuson_db.csv")
    gcol = next(c for c in db.columns if "fusiongenes" in c.lower())
    scol = next(c for c in db.columns if c.lower() in ("aa_seq", "sequence", "seq"))
    tset = set(train.map(sha))
    db["sha1"] = db[scol].astype(str).str.upper().map(sha)
    tpairs = set()
    for fg in db.loc[db.sha1.isin(tset), gcol].astype(str):
        for x in fg.split(","):
            if "::" in x:
                h, t = x.strip().upper().split("::", 1); tpairs.add(f"{BL.norm(h)}::{BL.norm(t)}")
    k50, k20 = set(), set()
    for s_ in train:
        for i in range(0, max(0, len(s_) - 49)):
            k50.add(hash(s_[i:i + 50]))
        for i in range(0, max(0, len(s_) - 19)):
            k20.add(hash(s_[i:i + 20]))
    print(f"FusOn-pLM training split: {len(train)} sequences, {len(tpairs)} gene pairs", flush=True)
    q = []
    ps = pd.read_csv(P / "derived/panel_isoforms.csv")
    lines = open(P / "derived/panel_isoforms.fasta").read().split("\n")
    seq_of = {lines[i][1:]: lines[i + 1] for i in range(0, len(lines) - 1, 2) if lines[i].startswith(">")}
    for r in ps.itertuples():
        q.append({"set": "panel", "id": r.sha1, "fusion": r.fusion if hasattr(r, "fusion") else f"{r.hgene}::{r.tgene}",
                  "pair": f"{BL.norm(str(r.hgene).upper())}::{BL.norm(str(r.tgene).upper())}", "seq": seq_of.get(r.sha1, ""), "head_aa": np.nan})
    for f, nm in (("triage_proteins.csv.gz", "triage_OpenPBTA"), ("cicero_proteins.csv.gz", "triage_CICERO")):
        t = pd.read_csv(P / "data/triage" / f, low_memory=False)
        for r in t.itertuples():
            q.append({"set": nm, "id": r.sha1, "fusion": f"{r.hgene}::{r.tgene}", "pair": f"{BL.norm(str(r.hgene).upper())}::{BL.norm(str(r.tgene).upper())}",
                      "seq": r.aa_full, "head_aa": getattr(r, "head_aa_full", np.nan)})
    s2, _ = load_grf()
    for r in s2.drop_duplicates("sha1").itertuples():
        q.append({"set": "gene_role_free", "id": r.sha1, "fusion": r.pair, "pair": r.pair, "seq": r.seq, "head_aa": np.nan})
    Q = pd.DataFrame(q)
    Q = Q[Q.seq.astype(str).str.len() > 0].drop_duplicates(["set", "id"])
    Q["exact"] = Q.seq.astype(str).str.upper().map(sha).isin(tset)
    Q["pair_seen"] = Q.pair.isin(tpairs)
    Q["fragment50"] = [any(hash(x[i:i + 50]) in k50 for i in range(0, max(0, len(x) - 49), 5)) for x in Q.seq.astype(str)]
    Q["junction20"] = [(hash(x[int(h) - 10:int(h) + 10]) in k20) if h == h and 10 <= h <= len(x) - 10 else np.nan for x, h in zip(Q.seq.astype(str), Q.head_aa)]
    MM = MMSEQS
    with tempfile.TemporaryDirectory(dir=P / "tmp") as td:
        td = Path(td)
        u = Q.drop_duplicates("id")
        with open(td / "q.fa", "w") as f:
            for r in u.itertuples():
                f.write(f">{r.id}\n{r.seq}\n")
        with open(td / "t.fa", "w") as f:
            for i, s_ in enumerate(train):
                f.write(f">t{i}\n{s_}\n")
        subprocess.run([str(MM), "easy-search", str(td / "q.fa"), str(td / "t.fa"), str(td / "hits.m8"), str(td / "mm"),
                        "--min-seq-id", "0.5", "-c", "0.5", "--cov-mode", "2", "--format-output", "query,target,fident,qcov,tcov",
                        "--threads", "16", "-v", "1"], check=True)
        h = pd.read_csv(td / "hits.m8", sep="\t", names=["query", "target", "fident", "qcov", "tcov"])
    h = h[(h.qcov >= 0.8)]
    best = h.groupby("query").fident.max()
    Q["max_identity_qcov80"] = Q.id.map(best).fillna(0)
    Q["homolog90"] = Q.max_identity_qcov80 >= 0.9
    Q["exposure"] = np.select([Q.exact, Q.homolog90, Q.junction20 == True, Q.pair_seen, Q.fragment50],  # noqa: E712
                              ["exact sequence", "homologue (>=90% identity, >=80% coverage)", "junction window", "gene pair", "partner fragment (50 aa)"],
                              "none")
    Q.drop(columns=["seq"]).to_csv(OUT / "exposure.csv", index=False)
    print(Q.groupby(["set", "exposure"]).size().unstack(fill_value=0).to_string())


# ------------------------------------------------------------------ subsetstats
def part_subsetstats(a):
    import train_v2 as T
    rows = []
    for run in ["main", "seeds50"]:
        d = P / "results/v2_rev" / run
        fs = [d / "predictions.csv.gz"] + ([d / "predictions_checks.csv.gz"] if (d / "predictions_checks.csv.gz").exists() else [])
        v = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        v = v[(v.subset == "AB_nonRT") & v.both_unseen.astype(bool)]
        gof = v.drop_duplicates("pair").set_index("pair")
        models = ["shortcuts", "esm2+shortcuts", "esm2_3b+shortcuts", "fuson+shortcuts", "prot_t5+shortcuts"]
        models = [m for m in models if m in set(v.model)]
        wide = v.pivot_table(index=["seed", "pair", "label"], columns="model", values="p").reset_index().dropna(subset=models)
        wide["hgene"] = wide.pair.str.split("::").str[0]; wide["tgene"] = wide.pair.str.split("::").str[1]
        genes = sorted(set(wide.hgene) | set(wide.tgene))
        comps = [(m, "shortcuts") for m in models if m != "shortcuts"]
        for variant in ("all_assignments", "fixed_eligible_ge3_negatives", "pooled_micro_auroc"):
            bl = [b for _, b in wide.groupby("seed") if 0 < b.label.sum() < len(b)]
            if variant == "fixed_eligible_ge3_negatives":
                bl = [b for b in bl if (b.label == 0).sum() >= 3 and (b.label == 1).sum() >= 3]
            if variant == "pooled_micro_auroc":  # within-assignment ranks pooled into one block, so no assignment is ever undefined
                bl2 = []
                for b in bl:
                    b = b.copy()
                    for m in models:
                        b[m] = b[m].rank(pct=True)
                    bl2.append(b)
                bl = [pd.concat(bl2)]
            rows += boot_family(bl, models, genes, comps, {"run": run, "variant": variant, "n_assignments": len(bl),
                                                            "n_pairs": int(sum(len(b) for b in bl))})
    res = pd.DataFrame(rows); res.to_csv(OUT / "subsetstats.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[res.kind == "difference"][["run", "variant", "n_assignments", "name", "AUROC", "ci_lo", "ci_hi", "p_two_sided"]].round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(1, 11)))
    a = ap.parse_args()
    t0 = time.time()
    globals()[f"part_{a.part}"](a)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
