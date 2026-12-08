"""Translation attrition, cut-off and triage-related analyses (CPU only). Outputs in results/checks_triage/.

attrition  Translation pipeline (translate_breakpoints.py, GRCh38 breakpoints, GENCODE v50): breakpoints per source
           (FusionPath, Singh et al.) at each stage (unique breakpoints; both ends on exon boundaries; in frame; >= 20
           residues), the share of representatives chosen by length (neither a MANE nor an Ensembl-canonical pair), and
           the gene-role-free sequences by class and origin. Reads rebuilt_sequences.csv.gz; writes nothing back.
mitelman   Gene-role-free labels with the Mitelman reference-size cut-off at 50 and 500 cases instead of 100: positives
           are CIViC A-C, ChimerKB or >= 2 Mitelman cases from references at or below the cut-off; negatives unchanged.
           Pairs that become positive at 500 are included when every one of their sequences has all embeddings.
           Logistic regression (C chosen on validation, as in train_v2.py) for the shortcut features, data-source features,
           sequence origin, each embedding alone and with the shortcut features; pooled sources (seeds 42, 1-10) and single
           sources (seeds 42, 1-20); gene-resampled CIs.
Usage: python attrition_and_cutoffs.py attrition | mitelman --cap 50|500 | readthrough --rt 100000|200000|500000
"""
from f2p_root import F2P_ROOT  # paths: see src/f2p_root.py
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reanalysis as RA  # noqa: E402

OUT = P / "results/checks_triage"


# ------------------------------------------------------------------ attrition
def part_attrition(a):
    import translate_breakpoints as TB
    ch = TB.chimeras()
    key = ["chr1", "bp1", "strand1", "chr2", "bp2", "strand2"]
    tr = pd.read_csv(P / "data/labels_v2/rebuilt_sequences.csv.gz", low_memory=False)
    m = ch.merge(tr, on=key, how="left")
    rows = []
    for src, q in m.groupby("source"):
        u = q.drop_duplicates(key)
        rows.append({"source": src, "input rows": len(q), "unique breakpoints": len(u),
                     "both ends on exon boundaries": int(u.frame.notna().sum()),
                     "in frame": int((u.frame == "in_frame").sum()),
                     "in frame, >= 20 residues": int(((u.frame == "in_frame") & (u.aa_len >= 20)).sum())})
    att = pd.DataFrame(rows)
    inf = tr[tr.frame == "in_frame"]
    tie = pd.DataFrame([{"in-frame representatives": len(inf), "both MANE": int(inf.both_mane.sum()),
                         "both Ensembl canonical (not MANE)": int((~inf.both_mane & inf.both_canonical).sum()),
                         "chosen by length": int((~inf.both_mane & ~inf.both_canonical).sum()),
                         "chosen by length, share": float((~inf.both_mane & ~inf.both_canonical).mean())}])
    frames = m.dropna(subset=["frame"]).drop_duplicates(key + ["source"]).groupby(["source", "frame"]).size().unstack(0).fillna(0).astype(int)
    import train_v2 as T
    import train_v2_checks as Ck
    s, _ = T.load()
    s = s.join(Ck.provenance(s, s), on=["pair", "sha1"])
    s["origin"] = np.where(s.A_pipeline == 1, "our translation", "database")
    bycls = s.groupby(["origin", "label"]).agg(sequences=("sha1", "nunique"), pairs=("pair", "nunique")).reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    att.to_csv(OUT / "attrition_stages.csv", index=False)
    tie.to_csv(OUT / "attrition_tiebreak.csv", index=False)
    frames.to_csv(OUT / "attrition_frames.csv")
    bycls.to_csv(OUT / "attrition_by_class.csv", index=False)
    pd.set_option("display.width", 250)
    print(att.to_string()); print(tie.to_string()); print(frames.to_string()); print(bycls.to_string())


# ------------------------------------------------------------------ Mitelman cut-off
def relabel(cap):
    e = pd.read_csv(P / "data/labels_v2/pair_evidence_strict.csv", low_memory=False)
    pos_cap = e.tier1.astype(bool) | (e[f"mit_focused_cap{cap}"] >= 2)
    pos100 = e.tier1.astype(bool) | (e.mit_focused_cap100 >= 2)
    return set(e.pair[pos_cap]), set(e.pair[pos100])


def part_mitelman(a):
    import train_v2 as T
    import train_v2_checks as Ck
    import train_v2_matched as TM
    pos_cap, pos100 = relabel(a.cap)
    orig = pd.read_csv

    def patched(path, *args, **kw):  # relabel the strict sequence table when train_v2.load reads it
        df = orig(path, *args, **kw)
        if str(path).replace("\\", "/").endswith("labels_v2/strict/sequences.csv.gz") and "label" in df.columns:
            lab = pd.to_numeric(df.label, errors="coerce")
            drop = df.pair.isin(pos100 - pos_cap) & (lab == 1)           # positives lost at a stricter cut-off
            add = df.pair.isin(pos_cap - pos100) & (lab == -1)          # unlabelled pairs (-1) that become positive
            df.loc[drop, "label"] = -1
            df.loc[add, "label"] = 1
            df.attrs["added"] = df.pair[add].unique().tolist()
        return df
    pd.read_csv = patched
    try:
        s, emb = T.load()
    except AssertionError:
        # some newly positive sequences lack an embedding: drop those pairs and retry
        pd.read_csv = orig
        raw = orig(P / "data/labels_v2/strict/sequences.csv.gz", usecols=["pair", "sha1"], low_memory=False)
        have = None
        for k, tag in T.TAGS.items():
            ids = set()
            for t in [tag, tag + "_v2new"]:
                f = P / f"data/embeddings/{t}/index.csv"
                if f.exists():
                    ids |= set(orig(f).seq_sha1)
            have = ids if have is None else have & ids
        bad = set(raw.pair[~raw.sha1.isin(have)])
        pos_cap -= (pos_cap - pos100) & bad
        pd.read_csv = patched
        s, emb = T.load()
    finally:
        pd.read_csv = orig
    s = s.join(Ck.provenance(s, s), on=["pair", "sha1"])
    u = s.drop_duplicates("pair")
    print(f"cap {a.cap}: {int((u.label == 1).sum())} positive and {int((u.label == 0).sum())} negative pairs", flush=True)
    allpairs = s.drop_duplicates("pair")[["pair", "hgene", "tgene"]]
    tags = [k for k in ("esm2", "esm2_3b", "prot_t5", "fuson") if k in emb]
    preds = []
    for sub in ["AB_all", "AB_nonRT", "A_fusionpath", "fusiongdb2", "fusionpath_db", "fuson_db"]:
        if sub in ("AB_all", "AB_nonRT"):
            d0 = (s if sub == "AB_all" else s[s.rt == 0]).copy(); seeds = T.SEEDS
        else:
            d0 = TM.subset(s, sub).copy(); seeds = [42] + list(range(1, 21))
        d0["log_nseq"] = np.log10(d0.groupby("pair").sha1.transform("nunique"))
        for seed in seeds:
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
            jobs = {"shortcuts": lambda x: T.features("shortcuts", x, vocab, None),
                    "source": lambda x: Ck.feats("source", x, vocab, None),
                    "origin": lambda x: x[["A_pipeline"]].to_numpy(np.float32)}
            for k in tags:
                jobs[f"{k}_logreg"] = lambda x, k=k: emb[k][x.index.to_numpy()]
                jobs[f"{k}+shortcuts"] = lambda x, k=k: T.features("plm+shortcuts", x, vocab, emb[k][x.index.to_numpy()])
            for name, f in jobs.items():
                F = [f(x) for x in (tr, va, te)]
                p, _ = T.fit_logreg(F[0], ytr, wtr, F[1], va, F[2])
                preds.append(T.pair_scores(te, p).reset_index().assign(subset=sub, seed=seed, model=name))
        print(f"cap {a.cap} {sub}: done", flush=True)
    pr = pd.concat(preds)
    gof = dict(zip(s.pair, zip(s.hgene, s.tgene)))
    pr["hgene"] = pr.pair.map(lambda z: gof[z][0]); pr["tgene"] = pr.pair.map(lambda z: gof[z][1])
    OUT.mkdir(parents=True, exist_ok=True)
    pr.to_csv(OUT / f"mitelman_cap{a.cap}_predictions.csv.gz", index=False)
    rows = []
    genes = sorted(set(s.hgene) | set(s.tgene))
    for sub, q in pr.groupby("subset"):
        models = sorted(q.model.unique())
        wide = q.pivot_table(index=["seed", "pair", "hgene", "tgene", "label"], columns="model", values="p").reset_index()
        bl = [b.dropna(subset=models) for _, b in wide.groupby("seed")]
        bl = [b for b in bl if 0 < b.label.sum() < len(b)]
        comps = [(f"{k}+shortcuts", "shortcuts") for k in tags] + [(f"{k}_logreg", "shortcuts") for k in tags] + \
                [("source", "shortcuts"), ("origin", "shortcuts")]
        pt, dr, per = RA.gene_boot(bl, models, genes)
        rows += RA.summarise(pt, dr, per, models, comps, {"analysis": "mitelman", "cap": a.cap, "subset": sub,
                                                           "pos_pairs": int((u.label == 1).sum()), "neg_pairs": int((u.label == 0).sum())})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"mitelman_cap{a.cap}.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[res.kind == "difference"][["subset", "name", "AUROC", "ci_lo", "ci_hi"]].round(3).to_string())
    print(res[(res.kind == "model") & res.name.isin(["shortcuts", "source", "origin", "esm2_logreg"])][["subset", "name", "AUROC"]].round(3).to_string())


def part_readthrough(a):
    """Read-through rule at a different gap cut-off (a.rt bp; 200,000 in the main analysis): the rt flag is recomputed for
    every pair (same chromosome and strand, head upstream, gap below the cut-off), which changes both the genomic-layout
    shortcut feature and which pairs the 'read-through removed' subsets drop. Labels are unchanged. Pooled sources: all
    pairs (11 gene assignments) and read-through pairs removed (gene assignments 1-50, also scored on the pairs with both
    genes unseen); logistic regression as above; gene-resampled CIs."""
    import build_labels_v2 as BL
    import train_v2 as T
    import train_v2_checks as Ck
    s, emb = T.load()
    s = s.join(Ck.provenance(s, s), on=["pair", "sha1"])
    BL.RT_GAP = a.rt
    geo = BL.pair_geometry(set(s.pair), BL.gene_coords())
    old = s.rt.copy()
    s["rt"] = s.pair.map(lambda k: geo[k][1] is True).astype(float)
    u = s.drop_duplicates("pair")
    print(f"rt cut-off {a.rt:,}: read-through pairs positive {int(u.rt[u.label == 1].sum())}, negative {int(u.rt[u.label == 0].sum())} "
          f"(200 kb: {int(old[u.index][u.label == 1].sum())}, {int(old[u.index][u.label == 0].sum())})", flush=True)
    allpairs = u[["pair", "hgene", "tgene"]]
    tags = [k for k in ("esm2", "esm2_3b", "prot_t5", "fuson") if k in emb]
    preds = []
    for sub, seeds in (("AB_all", T.SEEDS), ("AB_nonRT", list(range(1, 51)))):
        d0 = (s if sub == "AB_all" else s[s.rt == 0]).copy()
        d0["log_nseq"] = np.log10(d0.groupby("pair").sha1.transform("nunique"))
        for seed in seeds:
            part, both = T.split(allpairs, seed)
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
            jobs = {"shortcuts": lambda x: T.features("shortcuts", x, vocab, None),
                    "source": lambda x: Ck.feats("source", x, vocab, None)}
            for k in tags:
                jobs[f"{k}_logreg"] = lambda x, k=k: emb[k][x.index.to_numpy()]
                jobs[f"{k}+shortcuts"] = lambda x, k=k: T.features("plm+shortcuts", x, vocab, emb[k][x.index.to_numpy()])
            for name, f in jobs.items():
                F = [f(x) for x in (tr, va, te)]
                p, _ = T.fit_logreg(F[0], ytr, wtr, F[1], va, F[2])
                preds.append(T.pair_scores(te, p).reset_index().assign(subset=sub, seed=seed, model=name,
                                                                        both=lambda z: z.pair.map(both)))
        print(f"rt {a.rt:,} {sub}: done", flush=True)
    pr = pd.concat(preds)
    gof = dict(zip(s.pair, zip(s.hgene, s.tgene)))
    pr["hgene"] = pr.pair.map(lambda z: gof[z][0]); pr["tgene"] = pr.pair.map(lambda z: gof[z][1])
    OUT.mkdir(parents=True, exist_ok=True)
    pr.to_csv(OUT / f"readthrough_{a.rt // 1000}kb_predictions.csv.gz", index=False)
    rows = []
    genes = sorted(set(s.hgene) | set(s.tgene))
    for sub, q in [("AB_all", pr[pr.subset == "AB_all"]), ("AB_nonRT", pr[pr.subset == "AB_nonRT"]),
                   ("AB_nonRT_both_unseen", pr[(pr.subset == "AB_nonRT") & pr.both.astype(bool)])]:
        models = sorted(q.model.unique())
        wide = q.pivot_table(index=["seed", "pair", "hgene", "tgene", "label"], columns="model", values="p").reset_index()
        bl = [b.dropna(subset=models) for _, b in wide.groupby("seed")]
        bl = [b for b in bl if 0 < b.label.sum() < len(b)]
        comps = [(f"{k}+shortcuts", "shortcuts") for k in tags] + [(f"{k}_logreg", "shortcuts") for k in tags] + [("source", "shortcuts")]
        pt, dr, per = RA.gene_boot(bl, models, genes)
        rows += RA.summarise(pt, dr, per, models, comps, {"analysis": "readthrough", "rt_cutoff_bp": a.rt, "subset": sub,
                                                           "n_assignments": len(bl)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"readthrough_{a.rt // 1000}kb.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[res.kind == "difference"][["subset", "name", "AUROC", "ci_lo", "ci_hi"]].round(3).to_string())
    print(res[(res.kind == "model") & res.name.isin(["shortcuts", "source", "esm2_logreg"])][["subset", "name", "AUROC"]].round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--cap", type=int, default=50)
    ap.add_argument("--rt", type=int, default=200_000)
    a = ap.parse_args()
    t0 = time.time()
    globals()[f"part_{a.part}"](a)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
