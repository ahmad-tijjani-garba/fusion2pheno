"""Clinical triage test, step 2 (approved 2026-12-04: "Yes, run both"): train classifiers once on all labelled data and
rank the in-frame fusion candidates of each OpenPBTA tumour; the driver is the fusion named by the molecular subtype.

Settings  pair_unseen   driver pairs removed from training (panel pairs are already excluded from gene-role-free labels)
          genes_unseen  every training pair or record containing a driver gene removed
Label sets
  gene-role-free  shortcut features (LR), each embedding alone (LR) and with the shortcut features (LR), ESM-2 MLP;
                  C and early stopping on a 15% gene-held-out validation part; scores averaged over 5 gene splits
  FusionPath-style  gene-role flags (LR, C = 1) and each embedding (LR, C = 0.1, class-balanced), as fp_benchmark_rev.py
Baselines  supporting reads, Arriba confidence, protein length; and Arriba confidence with ties broken by each model.
Metrics    per tumour: driver ranked first (ties averaged), in the top 3, reciprocal rank; 95% CIs resample participants
           (10,000 samples); paired differences from Arriba confidence.
Inputs     data/triage/triage_proteins.csv.gz, data/embeddings/<tag>{,_v2new,_or,_panel,_triage}
Outputs    results/round5/triage_scores.csv.gz, triage_summary.csv
Usage: python triage_score.py [candidates csv (default data/triage/triage_proteins.csv.gz)] [output prefix (default triage)]
CICERO candidates (cicero_proteins.csv.gz) have no read counts; the caller confidence is the CICERO rating (HQ/LQ).
"""
from f2p_root import F2P_ROOT  # paths: see src/f2p_root.py
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_labels_v2 as BL  # noqa: E402
import fp_benchmark_rev as B  # noqa: E402
import train_v2 as T  # noqa: E402

OUT = P / "results/round5"
SPLIT_SEEDS = [42, 1, 2, 3, 4]
t0 = time.time()

# ------------------------------------------------------------------ candidates
INP = Path(sys.argv[1]) if len(sys.argv) > 1 else P / "data/triage/triage_proteins.csv.gz"
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "triage"
c = pd.read_csv(INP, low_memory=False)
if "rating" in c and "confidence" not in c:
    c["confidence"] = c.rating.map({"HQ": "high", "LQ": "low"})
if "reads" not in c:
    c["reads"] = np.nan
raw_h, raw_t = c.hgene.astype(str), c.tgene.astype(str)
c["hgene"] = c.hgene.astype(str).map(BL.norm); c["tgene"] = c.tgene.astype(str).map(BL.norm)
ren = sorted({f"{a}->{b}" for a, b in zip(pd.concat([raw_h, raw_t]).str.upper(), pd.concat([c.hgene, c.tgene])) if a != b})
print(f"symbols normalised to current HGNC: {ren}", flush=True)
c["pair"] = c.hgene + "::" + c.tgene
c["length"] = c.aa_full.str.len()
c["log_len"] = np.log10(c.length)
geo = BL.pair_geometry(set(c.pair), BL.gene_coords())
gap = c.pair.map(lambda k: geo[k][0]).astype(float)
c["rt"] = c.pair.map(lambda k: geo[k][1] is True).astype(float)
c["geo_missing"] = gap.isna().astype(float)
c["inter"] = np.isinf(gap).astype(float)
c["log_gap"] = np.where(np.isfinite(gap), np.log10(gap.clip(lower=0) + 1), 0.0)
roles = pd.read_csv(P / "data/fusionpath_rebuild/01_source_data/merged/merged_fusions.filtered.hg38.formatted.labeled.csv",
                    usecols=["hgene", "tgene", "hgene_role", "tgene_role"], low_memory=False)
role = {BL.norm(g) for g in pd.concat([roles.hgene[roles.hgene_role.notna()], roles.tgene[roles.tgene_role.notna()]])}
c["role_h"] = c.hgene.isin(role).astype(float); c["role_t"] = c.tgene.isin(role).astype(float)
drivers = c[c.is_driver]
DRIVER_PAIRS = set(drivers.pair)
DRIVER_PAIRS |= {"::".join(k.split("::")[::-1]) for k in DRIVER_PAIRS}  # reverse orientation removed from training too
DRIVER_GENES = set(drivers.hgene) | set(drivers.tgene) | {"C11ORF95"}
print(f"{c.tumor_id.nunique()} tumours, {len(c)} candidates; driver pairs {sorted(DRIVER_PAIRS)}", flush=True)


def cand_emb(tag):
    lut, parts = {}, []
    for t in [tag, tag + "_v2new", tag + "_or", tag + "_panel", tag + "_triage", tag + "_ext"]:
        f = P / f"data/embeddings/{t}"
        if not (f / "emb.npy").exists():
            continue
        ix = pd.read_csv(f / "index.csv")
        want = [(s, i) for s, i in zip(ix.seq_sha1, ix.seq_idx) if s in set(c.sha1) and s not in lut]
        if not want:
            continue
        E = np.load(f / "emb.npy", mmap_mode="r")
        off = sum(len(p) for p in parts)
        parts.append(np.asarray(E[[i for _, i in want]], dtype=np.float32))
        lut.update({s: off + j for j, (s, _) in enumerate(want)})
    row = c.sha1.map(lut)
    assert row.notna().all(), f"{tag}: {row.isna().sum()} candidate sequences without an embedding"
    return np.concatenate(parts)[row.astype(int).to_numpy()]


CE = {k: cand_emb(tag) for k, tag in T.TAGS.items()}
extra = [x for x in ["supported_by_WGS_somaticSV", "rating", "type"] if x in c.columns]
scores = c[["tumor_id", "participant", "driver_group", "pair", "hgene", "tgene", "is_driver", "reads", "confidence", "length"] + extra].copy()

# ------------------------------------------------------------------ gene-role-free labels
s, emb = T.load()
for setting in ["pair_unseen", "genes_unseen"]:
    if setting == "pair_unseen":
        keep = ~s.pair.isin(DRIVER_PAIRS)
    else:
        keep = ~(s.hgene.isin(DRIVER_GENES) | s.tgene.isin(DRIVER_GENES))
    d0 = s[keep.to_numpy()]
    E0 = {k: v[keep.to_numpy()] for k, v in emb.items()}
    pairs = d0.drop_duplicates("pair")[["pair", "hgene", "tgene"]]
    acc = {}
    for seed in SPLIT_SEEDS:
        part, _ = T.split(pairs, seed, p=(0.85, 0.15, 0.0))  # genes 85% train, 15% validation (no test part)
        pr = d0.pair.map(part).to_numpy()
        tr, va = np.where(pr == "train")[0], np.where(pr != "train")[0]
        dtr, dva = d0.iloc[tr], d0.iloc[va]
        vocab = {g: j for j, g in enumerate(sorted(set(dtr.hgene) | set(dtr.tgene)))}
        ytr, wtr = dtr.label.to_numpy(), T.weights(dtr)
        jobs = {"grf_shortcuts": (T.features("shortcuts", dtr, vocab, None), T.features("shortcuts", dva, vocab, None),
                                  T.features("shortcuts", c, vocab, None))}
        for k in CE:
            jobs[f"grf_{k}_logreg"] = (E0[k][tr], E0[k][va], CE[k])
            jobs[f"grf_{k}+shortcuts"] = (T.features("plm+shortcuts", dtr, vocab, E0[k][tr]),
                                          T.features("plm+shortcuts", dva, vocab, E0[k][va]),
                                          T.features("plm+shortcuts", c, vocab, CE[k]))
        for name, (Xtr, Xva, Xc) in jobs.items():
            p, _ = T.fit_logreg(Xtr, ytr, wtr, Xva, dva, Xc)
            acc.setdefault(name, []).append(p)
        p = T.fit_mlp(E0["esm2"][tr], ytr, wtr, E0["esm2"][va], dva, CE["esm2"], seed)
        acc.setdefault("grf_esm2_mlp", []).append(p)
        print(f"gene-role-free {setting} split {seed}: {time.time() - t0:.0f}s", flush=True)
    for name, ps in acc.items():
        scores[f"{setting}|{name}"] = np.mean(ps, axis=0)

# ------------------------------------------------------------------ FusionPath-style labels
fp = B.load("as_published")
role_cols = [f"{x}_{y}" for x in ("h", "t") for y in ("onc", "tsg", "clingen", "civic")]
clingen, civic = B.annotation_sets()
clingen, civic = {BL.norm(g) for g in clingen}, {BL.norm(g) for g in civic}
fprole = fp.groupby("hgene")[["h_onc", "h_tsg"]].max().rename(columns=lambda x: x[2:]).combine_first(
    fp.groupby("tgene")[["t_onc", "t_tsg"]].max().rename(columns=lambda x: x[2:]))
for side, g in (("h", "hgene"), ("t", "tgene")):
    c[f"{side}_onc"] = c[g].map(fprole["onc"]).fillna(0); c[f"{side}_tsg"] = c[g].map(fprole["tsg"]).fillna(0)
    c[f"{side}_clingen"] = c[g].isin(clingen).astype(int); c[f"{side}_civic"] = c[g].isin(civic).astype(int)
FE = {k: B.load_emb(tag) for k, tag in T.TAGS.items()}
for setting in ["pair_unseen", "genes_unseen"]:
    if setting == "pair_unseen":
        d = fp[~fp.pair.isin(DRIVER_PAIRS)]
    else:
        d = fp[~(fp.hgene.isin(DRIVER_GENES) | fp.tgene.isin(DRIVER_GENES))]
    d = d.drop_duplicates(["sha1", "label"])
    d = d[~d.sha1.duplicated(keep=False)]  # sequences with both labels dropped
    y = d.label.to_numpy()
    scores[f"{setting}|fp_gene_role"] = B.lr(d[role_cols].to_numpy(float), y, c[role_cols].to_numpy(float), C=1.0, scale=False)
    for k, (E, lut) in FE.items():
        ok = d.sha1.isin(lut).to_numpy()
        Xtr = E[d.sha1[ok].map(lut).to_numpy()]
        scores[f"{setting}|fp_{k}_logreg"] = B.lr(Xtr, y[ok], CE[k], C=0.1)
    print(f"FusionPath-style {setting}: {time.time() - t0:.0f}s ({len(d)} sequences)", flush=True)

# ------------------------------------------------------------------ metrics
scores["conf"] = scores.confidence.map({"high": 2, "medium": 1, "low": 0}).astype(float)
model_cols = [x for x in scores.columns if "|" in x]
for m in model_cols:  # Arriba confidence, ties broken by the model (model score < 1 never overrides a confidence level)
    scores[f"conf+{m}"] = scores.conf + scores[m].rank(pct=True) * 0.999
base = [b for b in ["reads", "conf", "length"] if scores[b].notna().any()]
cols = base + model_cols + [f"conf+{m}" for m in model_cols]
OUT.mkdir(parents=True, exist_ok=True)
scores.to_csv(OUT / f"{PREFIX}_scores.csv.gz", index=False)

per = []
for col in cols:
    rk = scores.groupby("tumor_id")[col].rank(ascending=False, method="average")
    dr = scores.assign(rk=rk)[scores.is_driver]
    per.append(pd.DataFrame({"tumor_id": dr.tumor_id, "participant": dr.participant, "group": dr.driver_group, "model": col,
                             "top1": (dr.rk <= 1).astype(float), "top3": (dr.rk <= 3).astype(float), "rr": 1 / dr.rk}))
per = pd.concat(per)
n = scores.groupby("tumor_id").size()
chance = pd.DataFrame({"tumor_id": n.index, "top1": 1 / n.values, "top3": np.minimum(3 / n.values, 1),
                       "rr": [np.mean(1 / np.arange(1, k + 1)) for k in n.values]})
wide = {mt: per.pivot_table(index=["participant", "tumor_id"], columns="model", values=mt) for mt in ("top1", "top3", "rr")}
parts = wide["top1"].index.get_level_values(0)
up = np.array(sorted(set(parts)))
rng = np.random.default_rng(0)
idx_by_p = {p: np.where(parts == p)[0] for p in up}
boot = [np.concatenate([idx_by_p[p] for p in rng.choice(up, size=len(up))]) for _ in range(10000)]
rows = []
for mt, W in wide.items():
    X = W.to_numpy()
    est = X.mean(0)
    bs = np.array([X[b].mean(0) for b in boot])
    ref = list(W.columns).index("conf")
    for j, m in enumerate(W.columns):
        dd = bs[:, j] - bs[:, ref]
        rows.append({"metric": mt, "model": m, "value": est[j], "ci_lo": np.percentile(bs[:, j], 2.5), "ci_hi": np.percentile(bs[:, j], 97.5),
                     "minus_conf": est[j] - est[ref], "minus_conf_lo": np.percentile(dd, 2.5), "minus_conf_hi": np.percentile(dd, 97.5)})
    rows.append({"metric": mt, "model": "chance", "value": chance[mt].mean()})
for (g, m), q in per.groupby(["group", "model"]):
    for mt in ("top1", "rr"):
        rows.append({"metric": mt, "model": m, "group": g, "value": q[mt].mean(), "n_tumours": len(q)})
res = pd.DataFrame(rows)
res["n_tumours_total"] = scores.tumor_id.nunique(); res["n_participants"] = len(up)
res.to_csv(OUT / f"{PREFIX}_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
show = res[res.group.isna() & (res.metric == "top1")].sort_values("value", ascending=False)
print(show[["model", "value", "ci_lo", "ci_hi", "minus_conf", "minus_conf_lo", "minus_conf_hi"]].round(3).to_string())
print(res[res.group.isna() & (res.metric == "rr") & ~res.model.str.startswith("conf+")][["model", "value", "ci_lo", "ci_hi"]].round(3).to_string())
print(f"total {time.time() - t0:.0f}s")
