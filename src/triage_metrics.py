"""Triage metrics from the saved per-candidate scores (no training).

Inputs   results/checks_triage/triage_scores.csv.gz (OpenPBTA) and cicero_scores.csv.gz (CICERO), written by triage_score.py.
Primary  candidates with two different genes only (same-gene calls, which are back-splice or duplication-type junctions
         and never drivers, removed); tumours with a driver and >= 2 remaining candidates; top-1 = expected credit under
         random tie-breaking (drivers in the top tie group / size of that group), so that ties are treated as the chance
         row treats them; reciprocal rank of the best-ranked driver with ties at their average rank; a reciprocal product
         of the driver counts as a competitor (protein level).
Sensitivity  all candidates; strict ties (a tie for first counts as a miss); event level (reciprocal products of the
         driver removed from the competitors, since they identify the same rearrangement).
Weighting and intervals  specimen-weighted per cohort; per driver pair; driver-weighted (each driver pair equal, within a
         cohort and over both cohorts). 95% CIs: two-stage bootstrap (driver pairs, then tumours within each driver pair;
         10,000 samples) and, for specimen-weighted values, a patient bootstrap.
Family   each single-pLM classifier (gene-role-free and FusionPath-style, driver genes unseen) against the gene-annotation
         flags, per cohort; two-sided bootstrap p (two-stage), Holm-adjusted over the family; exact sign-flip test over
         driver pairs.
Outputs  triage_metrics_summary.csv, triage_metrics_per_driver.csv, triage_metrics_family.csv, triage_metrics_per_tumour.csv in the output dir.
Usage: python triage_metrics.py <dir with the two score files> [out dir]
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else D
B = int(__import__("os").environ.get("TRIAGE_B", 10000))
rng = np.random.default_rng(0)


def load(f, cohort):
    s = pd.read_csv(D / f, low_memory=False)
    s["cohort"] = cohort
    s["participant"] = cohort + ":" + s.participant.astype(str)
    if "hgene" not in s:
        s["hgene"], s["tgene"] = s.pair.str.split("::").str[0], s.pair.str.split("::").str[1]
    s["same_gene"] = s.hgene == s.tgene
    drv = s[s.is_driver].groupby("tumor_id").pair.apply(lambda x: sorted(set(x)))
    s["driver_pairs"] = s.tumor_id.map(lambda t: "; ".join(drv.get(t, [])))
    rec = s.tumor_id.map(lambda t: {"::".join(p.split("::")[::-1]) for p in drv.get(t, [])})
    s["reciprocal"] = [(p in r) and not d for p, r, d in zip(s.pair, rec, s.is_driver)]
    if "supported_by_WGS_somaticSV" in s:
        s["dna_support"] = s.supported_by_WGS_somaticSV.eq("Y").astype(float)
    s["conf_num"] = s.confidence.map({"high": 2, "medium": 1, "low": 0}).astype(float)
    return s


S = pd.concat([load("triage_scores.csv.gz", "OpenPBTA"), load("cicero_scores.csv.gz", "CICERO")], ignore_index=True)
MODELS = [c for c in S.columns if "|" in c and not c.startswith("conf+")] + ["conf_num", "length", "dna_support", "reads"]
MODELS = [m for m in MODELS if m in S]


def per_tumour(s, strict=False):
    rows = []
    for t, q in s.groupby("tumor_id"):
        if q.is_driver.sum() == 0 or len(q) < 2:
            continue
        r = {"tumor_id": t, "participant": q.participant.iloc[0], "cohort": q.cohort.iloc[0], "driver": q.driver_pairs.iloc[0],
             "n_candidates": len(q), "chance": q.is_driver.sum() / len(q)}
        drv = q.is_driver.to_numpy()
        for m in MODELS:
            x = q[m].to_numpy(dtype=float)
            if np.isnan(x).all():
                r[f"top1|{m}"] = np.nan; r[f"rr|{m}"] = np.nan
                continue
            x = np.nan_to_num(x, nan=-np.inf)
            top = x == x.max()
            r[f"top1|{m}"] = float(drv[top].all() and top.sum() == drv[top].sum()) if strict else drv[top].sum() / top.sum()
            best = x[drv].max()
            rank = (x > best).sum() + ((x == best).sum() - 1) / 2 + 1
            r[f"rr|{m}"] = 1 / rank
        rows.append(r)
    return pd.DataFrame(rows)


def two_stage(df, cols, weight="specimen"):
    """Point estimates and two-stage bootstrap draws (driver pairs, then tumours within). weight: specimen or driver."""
    groups = [g for _, g in df.groupby("driver")]
    X = [g[cols].to_numpy(dtype=float) for g in groups]
    n = [len(g) for g in groups]

    def est(sel):
        if weight == "driver":
            return np.nanmean([np.nanmean(X[i][j], axis=0) for i, j in sel], axis=0)
        return np.nanmean(np.vstack([X[i][j] for i, j in sel]), axis=0)
    point = est([(i, np.arange(n[i])) for i in range(len(groups))])
    draws = np.empty((B, len(cols)))
    for b in range(B):
        gi = rng.integers(0, len(groups), len(groups))
        draws[b] = est([(i, rng.integers(0, n[i], n[i])) for i in gi])
    return point, draws


def patient_boot(df, cols):
    parts = df.participant.to_numpy(); up = np.unique(parts); idx = {p: np.where(parts == p)[0] for p in up}
    X = df[cols].to_numpy(dtype=float)
    draws = np.array([np.nanmean(X[np.concatenate([idx[p] for p in rng.choice(up, len(up))])], axis=0) for _ in range(B)])
    return np.nanmean(X, axis=0), draws


summ, fam, perdrv, keep_pt = [], [], [], []
SETS = {"primary": dict(filt="two_genes", strict=False, event=False), "all_candidates": dict(filt="all", strict=False, event=False),
        "strict_ties": dict(filt="two_genes", strict=True, event=False), "event_level": dict(filt="two_genes", strict=False, event=True)}
for setname, o in SETS.items():
    s = S.copy()
    if o["filt"] == "two_genes":
        s = s[~s.same_gene]
    if o["event"]:
        s = s[~s.reciprocal]
    pt = per_tumour(s, strict=o["strict"])
    pt["analysis"] = setname
    keep_pt.append(pt)
    cols = ["chance"] + [f"top1|{m}" for m in MODELS] + [f"rr|{m}" for m in MODELS]
    for scope, df in [("OpenPBTA", pt[pt.cohort == "OpenPBTA"]), ("CICERO", pt[pt.cohort == "CICERO"]), ("both", pt)]:
        for weight in (["specimen", "driver"]):
            point, dr = two_stage(df, cols, weight)
            lo, hi = np.nanpercentile(dr, [2.5, 97.5], axis=0)
            if weight == "specimen":
                _, pdr = patient_boot(df, cols)
                plo, phi = np.nanpercentile(pdr, [2.5, 97.5], axis=0)
            else:
                plo = phi = np.full(len(cols), np.nan)
            for j, c in enumerate(cols):
                summ.append({"analysis": setname, "scope": scope, "weight": weight, "metric": c.split("|", 1)[0], "model": c.split("|", 1)[-1],
                             "value": point[j], "ci_lo_driver": lo[j], "ci_hi_driver": hi[j], "ci_lo_patient": plo[j], "ci_hi_patient": phi[j],
                             "n_tumours": len(df), "n_driver_pairs": df.driver.nunique()})
        if setname == "primary" and scope != "both":
            g = df.groupby("driver")
            pd_ = g[[f"top1|{m}" for m in MODELS] + ["chance"]].mean()
            pd_["n_tumours"] = g.size(); pd_["cohort"] = scope
            perdrv.append(pd_.reset_index())
            # family: single-pLM classifiers vs gene-annotation flags (driver genes unseen)
            G = "genes_unseen|"
            fam_models = [G + f"grf_{k}" for k in ("esm2_logreg", "esm2_mlp", "esm2_3b_logreg", "prot_t5_logreg", "fuson_logreg", "fuson_native_logreg")] + \
                         [G + f"fp_{k}_logreg" for k in ("esm2", "esm2_3b", "prot_t5", "fuson", "fuson_native")]
            ref = G + "fp_gene_role"
            for m in fam_models:
                d = (df[f"top1|{m}"] - df[f"top1|{ref}"]).to_frame("d").assign(driver=df.driver.values, participant=df.participant.values)
                point, dr = two_stage(d.rename(columns={"d": "x"}), ["x"], "specimen")
                dr = dr[:, 0]
                p_boot = min(1.0, 2 * min((dr <= 0).mean(), (dr >= 0).mean()))
                # exact sign-flip over driver pairs (driver-level mean differences)
                dm = d.groupby("driver").d.mean().to_numpy(); dm = dm[dm != 0]
                if len(dm) == 0:
                    p_flip = 1.0
                else:
                    obs = abs(dm.sum())
                    flips = [abs((dm * np.array(sg)).sum()) for sg in itertools.product([1, -1], repeat=len(dm))] if len(dm) <= 18 else \
                            [abs((dm * rng.choice([1, -1], len(dm))).sum()) for _ in range(100000)]
                    p_flip = float(np.mean(np.array(flips) >= obs - 1e-12))
                fam.append({"cohort": scope, "model": m, "reference": ref, "diff": point[0], "ci_lo": np.percentile(dr, 2.5),
                            "ci_hi": np.percentile(dr, 97.5), "p_boot": p_boot, "p_signflip_drivers": p_flip, "n_driver_pairs_nonzero": len(dm)})
fam = pd.DataFrame(fam)
order = np.argsort(fam.p_boot.to_numpy()); m_ = len(fam); adj = np.empty(m_); run = 0
for k, i in enumerate(order):
    run = max(run, min(1.0, (m_ - k) * fam.p_boot.iloc[i])); adj[i] = run
fam["p_holm"] = adj
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(summ).to_csv(OUT / "triage_metrics_summary.csv", index=False)
pd.concat(perdrv).to_csv(OUT / "triage_metrics_per_driver.csv", index=False)
fam.to_csv(OUT / "triage_metrics_family.csv", index=False)
pd.concat(keep_pt).to_csv(OUT / "triage_metrics_per_tumour.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
sm = pd.DataFrame(summ)
v = sm[(sm.metric == "top1") & sm.model.str.contains("genes_unseen|conf_num|length|dna_support|reads|chance", regex=True)]
w = v.pivot_table(index="model", columns=["analysis", "scope", "weight"], values="value").round(2)
print(w[[c for c in w.columns if c[0] == "primary"]].to_string())
print(w[[c for c in w.columns if c[0] != "primary" and c[2] == "specimen" and c[1] != "both"]].to_string())
print(fam.round(3).to_string())
print(pd.concat(keep_pt).groupby(["analysis", "cohort"]).agg(tumours=("tumor_id", "nunique"), drivers=("driver", "nunique"),
                                                             median_candidates=("n_candidates", "median")).to_string())
