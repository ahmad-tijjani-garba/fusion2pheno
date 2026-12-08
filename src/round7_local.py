"""Round-7 review analyses that need only saved results (no training).

margins     Major 8.6: every reported difference with a 95% CI in Tables 4-7 and the primary family, classified by the
            Equation 3 rule at equivalence margins of 0.02, 0.05 and 0.10 AUROC (at-the-margin tolerance 0.005).
clinical    Major 10 and E1: from the saved triage scores, (i) driver-versus-passenger AUROC over all candidates with two
            different genes, the same caller, translator and sequence rules for both classes (two-stage bootstrap over driver
            fusions and tumours); (ii) patient-level results (specimens of one patient averaged); (iii) recall at top 1 and
            top 3, mean reciprocal rank and expected review workload (mean rank of the driver).
combined    Major 11 / E3: combined clinical-evidence ranking (gene annotations, caller confidence, read or DNA support,
            length, retained kinase or DNA-binding domains) with and without a pLM score; leave-one-driver-fusion-out CV.
Usage: python round7_local.py <manuscript results dir> <out dir> margins|clinical|combined
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R, OUT, PART = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
OUT.mkdir(parents=True, exist_ok=True)
TOL = 0.005


def call(d, lo, hi, delta):
    if lo > 0 + TOL or (lo > 0 and lo > TOL):
        base = "gain"
    elif hi < 0:
        base = "loss"
    else:
        base = None
    eq = (lo > -delta) and (hi < delta)
    if lo > 0:
        res = "gain"
    elif hi < 0:
        res = "loss"
    elif eq:
        res = "equivalent"
    elif hi < delta:
        res = "gain >= margin excluded"
    else:
        res = "inconclusive"
    near = min(abs(lo - delta), abs(hi - delta), abs(lo + delta), abs(hi + delta), abs(lo), abs(hi)) <= TOL
    return res + (" (at the margin)" if near else "")


def part_margins():
    num = r"([+−\-]?\d+\.\d+)"
    pat = re.compile(num + r"\s*\(" + r"(?:95% CI )?" + num + r"\s*(?:to|–)\s*" + num + r"\)")
    rows = []
    tdir = R.parent / "data/tables"
    for n in (4, 5, 6, 7):
        t = pd.read_csv(tdir / f"Table{n}.csv", dtype=str).fillna("")
        for i, r in t.iterrows():
            for c in t.columns:
                m = pat.search(str(r[c]))
                if m:
                    d, lo, hi = (float(x.replace("−", "-")) for x in m.groups())
                    rows.append({"source": f"Table {n}", "row": str(r.iloc[0]), "column": c, "difference": d, "ci_lo": lo, "ci_hi": hi})
    a1 = pd.read_csv(R / "rev1/round4/a1_primary_comparisons.csv")
    for r in a1.itertuples():
        rows.append({"source": "Primary family (S2u)", "row": r.pLM, "column": f"vs {r.baseline}", "difference": r.difference, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi})
    df = pd.DataFrame(rows)
    for dl in (0.02, 0.05, 0.10):
        df[f"call_delta_{dl:.2f}"] = [call(d, lo, hi, dl) for d, lo, hi in zip(df.difference, df.ci_lo, df.ci_hi)]
    df["changes_with_margin"] = df[[f"call_delta_{x:.2f}" for x in (0.02, 0.05, 0.10)]].nunique(axis=1) > 1
    df.to_csv(OUT / "margin_sensitivity.csv", index=False)
    print(len(df), "differences;", int(df.changes_with_margin.sum()), "change category with the margin")
    print(pd.crosstab(df["call_delta_0.05"].str.replace(r" \(at the margin\)", "", regex=True),
                      df["call_delta_0.02"].str.replace(r" \(at the margin\)", "", regex=True)).to_string())


def part_clinical():
    T = R / "rev1/round5/triage"
    B = 2000
    rng = np.random.default_rng(0)
    G = "genes_unseen|"
    models = ["conf", "reads", "length", G + "fp_gene_role", G + "grf_shortcuts", G + "grf_esm2_logreg", G + "grf_esm2_mlp",
              G + "grf_prot_t5_logreg", G + "grf_fuson_native_logreg", G + "fp_prot_t5_logreg", G + "fp_esm2_logreg"]
    rows = []
    for f, coh in (("triage_scores.csv.gz", "OpenPBTA"), ("cicero_scores.csv.gz", "CICERO")):
        s = pd.read_csv(T / f, low_memory=False)
        s = s[s.hgene != s.tgene].copy()
        s["conf"] = s.confidence.map({"high": 2, "medium": 1, "low": 0}).astype(float)
        if "supported_by_WGS_somaticSV" in s:
            s["dna_support"] = s.supported_by_WGS_somaticSV.eq("Y").astype(float)
        drv = s[s.is_driver].groupby("tumor_id").pair.apply(lambda x: "; ".join(sorted(set(x))))
        s = s[s.tumor_id.isin(drv.index)]
        s["driver"] = s.tumor_id.map(drv)
        ms = [m for m in models + ["dna_support"] if m in s and s[m].notna().any()]
        # tumours as arrays, grouped by driver fusion, for a fast two-stage bootstrap
        tum = {t: (q.is_driver.astype(int).to_numpy(), {m: q[m].to_numpy(float) for m in ms}) for t, q in s.groupby("tumor_id")}
        bydrv = [list(q.tumor_id.unique()) for _, q in s.groupby("driver")]
        y_all = s.is_driver.astype(int).to_numpy()
        for m in ms:
            point = roc_auc_score(y_all, s[m].to_numpy(float))
            draws = []
            for _ in range(B):
                ys, xs = [], []
                for gi in rng.integers(0, len(bydrv), len(bydrv)):
                    tl = bydrv[gi]
                    for ti in rng.integers(0, len(tl), len(tl)):
                        yy, xx = tum[tl[ti]]; ys.append(yy); xs.append(xx[m])
                yv = np.concatenate(ys)
                if 0 < yv.sum() < len(yv):
                    draws.append(roc_auc_score(yv, np.concatenate(xs)))
            rows.append({"cohort": coh, "model": m, "driver_vs_passenger_AUROC": point, "ci_lo": np.percentile(draws, 2.5),
                         "ci_hi": np.percentile(draws, 97.5), "n_drivers": int(y_all.sum()), "n_passengers": int((1 - y_all).sum()),
                         "n_tumours": s.tumor_id.nunique(), "n_driver_fusions": len(bydrv)})
    auc = pd.DataFrame(rows)
    auc.to_csv(OUT / "triage_driver_vs_passenger.csv", index=False)
    pt = pd.read_csv(T / "triage_r6_per_tumour.csv")
    pt = pt[pt.analysis == "primary"]
    out = []
    for coh, q in pt.groupby("cohort"):
        for m in [c.split("|", 1)[1] for c in q.columns if c.startswith("top1|")]:
            if q[f"rr|{m}"].isna().all():
                continue
            rank = 1 / q[f"rr|{m}"]
            z = pd.DataFrame({"participant": q.participant, "top1": q[f"top1|{m}"], "top3": (rank <= 3).astype(float),
                              "rr": q[f"rr|{m}"], "rank": rank})
            per_pat = z.groupby("participant").mean()
            out.append({"cohort": coh, "model": m, "specimens": len(z), "patients": len(per_pat),
                        "top1_specimen": z.top1.mean(), "top1_patient": per_pat.top1.mean(), "top3_patient": per_pat.top3.mean(),
                        "mrr_patient": per_pat.rr.mean(), "mean_rank_patient": per_pat["rank"].mean(),
                        "median_candidates": q.n_candidates.median()})
    res = pd.DataFrame(out)
    res.to_csv(OUT / "triage_patient_level.csv", index=False)
    pd.set_option("display.width", 250)
    print(auc.round(3).to_string())
    print(res[res.model.isin(["chance", "conf_num", "reads", "length", "dna_support", G + "fp_gene_role", G + "grf_esm2_logreg",
                              G + "grf_fuson_native_logreg", G + "fp_prot_t5_logreg"])].round(3).to_string())


KINASE = ("Pkinase", "PK_Tyr_Ser-Thr", "Kinase-like")
DBD = ("Ets", "HLH", "Homeodomain", "Homeobox", "PAX", "zf-C2H2", "bZIP_1", "bZIP_2", "HMG_box", "Runt", "Forkhead", "Fork_head",
       "Myb_DNA-binding", "Myb_DNA-bind_6", "SAND", "CUT", "T-box", "SRF-TF", "zf-C4", "Hormone_recep", "TEA", "AT_hook", "SET")


def part_combined():
    """Major 11 / E3: does a pLM score add to a combined clinical-evidence baseline? Leave-one-driver-fusion-out CV."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    T = R / "rev1/round5/triage"
    hits = pd.read_csv(R / "rev1/round7/r7_pfam_hits.csv.gz")
    dom = hits.groupby("seq_sha1").pfam_name.apply(set)
    G = "genes_unseen|"
    frames = []
    for fs, fp, coh in (("triage_scores.csv.gz", "triage_proteins.csv.gz", "OpenPBTA"), ("cicero_scores.csv.gz", "cicero_proteins.csv.gz", "CICERO")):
        s = pd.read_csv(T / fs, low_memory=False); pr = pd.read_csv(T / fp, low_memory=False)
        assert len(s) == len(pr)
        s["sha1"] = pr.sha1.to_numpy(); s["cohort"] = coh
        frames.append(s)
    s = pd.concat(frames, ignore_index=True)
    s = s[s.hgene != s.tgene].copy()
    drv = s[s.is_driver].groupby("tumor_id").pair.apply(lambda x: "; ".join(sorted(set(x))))
    s = s[s.tumor_id.isin(drv.index)]; s["driver"] = s.tumor_id.map(drv)
    n = s.groupby("tumor_id").size(); s = s[s.tumor_id.isin(n.index[n >= 2])]
    s["kinase"] = s.sha1.map(lambda x: float(any(any(k in d for k in KINASE) for d in dom.get(x, set()))))
    s["dna_binding"] = s.sha1.map(lambda x: float(any(d in DBD for d in dom.get(x, set()))))
    s["conf_n"] = s.confidence.map({"high": 1.0, "medium": 0.5, "low": 0.0}).astype(float)
    s["log_reads"] = np.log10(s.reads.fillna(0) + 1)
    s["dna"] = s.get("supported_by_WGS_somaticSV", pd.Series(index=s.index, dtype=object)).eq("Y").astype(float)
    s["is_cicero"] = (s.cohort == "CICERO").astype(float)
    s["log_len"] = np.log10(s.length)
    base = ["annot", "conf_n", "log_reads", "dna", "is_cicero", "log_len", "kinase", "dna_binding"]
    s["annot"] = s[G + "fp_gene_role"]
    plm = {"ESM-2 650M (gene-role-free)": G + "grf_esm2_logreg", "FusOn-pLM 2,000 (gene-role-free)": G + "grf_fuson_native_logreg",
           "ProtT5-XL (FusionPath-style)": G + "fp_prot_t5_logreg", "ProtT5-XL (gene-role-free)": G + "grf_prot_t5_logreg"}
    variants = {"clinical baseline": base}
    for k, c in plm.items():
        variants[f"clinical baseline + {k}"] = base + [c]
        variants[f"{k} alone"] = [c]
    out = {v: np.zeros(len(s)) for v in variants}
    for g in s.driver.unique():
        te = s.driver == g; tr = ~te
        for v, cols in variants.items():
            sc = StandardScaler().fit(s.loc[tr, cols])
            m = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(sc.transform(s.loc[tr, cols]), s.loc[tr, "is_driver"].astype(int))
            out[v][te.to_numpy()] = m.predict_proba(sc.transform(s.loc[te, cols]))[:, 1]
    rows = []
    for t, q in s.groupby("tumor_id"):
        idx = q.index; d_ = q.is_driver.to_numpy()
        r = {"tumor_id": t, "cohort": q.cohort.iloc[0], "driver": q.driver.iloc[0], "participant": q.participant.iloc[0]}
        for v in variants:
            x = pd.Series(out[v], index=s.index).loc[idx].to_numpy()
            top = x == x.max(); best = x[d_].max()
            r[f"top1|{v}"] = d_[top].sum() / top.sum()
            r[f"rr|{v}"] = 1 / ((x > best).sum() + ((x == best).sum() - 1) / 2 + 1)
        rows.append(r)
    pt = pd.DataFrame(rows)
    pt.to_csv(OUT / "triage_combined_per_tumour.csv", index=False)
    rng = np.random.default_rng(0)
    res = []
    for scope, q in [("OpenPBTA", pt[pt.cohort == "OpenPBTA"]), ("CICERO", pt[pt.cohort == "CICERO"]), ("both", pt)]:
        groups = [g for _, g in q.groupby("driver")]
        for v in variants:
            for met in ("top1", "rr"):
                col = f"{met}|{v}"; refc = f"{met}|clinical baseline"
                val = q[col].mean(); dif = (q[col] - q[refc]).mean()
                draws, ddraws = [], []
                for _ in range(2000):
                    pick = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
                    z = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in pick])
                    draws.append(z[col].mean()); ddraws.append((z[col] - z[refc]).mean())
                res.append({"scope": scope, "model": v, "metric": met, "value": val, "ci_lo": np.percentile(draws, 2.5), "ci_hi": np.percentile(draws, 97.5),
                            "minus_baseline": dif, "minus_baseline_lo": np.percentile(ddraws, 2.5), "minus_baseline_hi": np.percentile(ddraws, 97.5),
                            "n_tumours": len(q), "n_driver_fusions": len(groups)})
    res = pd.DataFrame(res); res.to_csv(OUT / "triage_combined.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[res.metric == "top1"].round(3).to_string())


def part_tiers():
    """Major 2 / E1: driver (established or likely) versus likely passenger, uncertain candidates excluded."""
    T = R / "rev1/round5/triage"
    tiers = pd.read_csv(R / "rev1/round7/triage_tiers.csv")
    G = "genes_unseen|"
    models = ["conf", "reads", "length", "dna_support", G + "fp_gene_role", G + "grf_shortcuts", G + "grf_esm2_logreg",
              G + "grf_prot_t5_logreg", G + "grf_fuson_native_logreg", G + "fp_prot_t5_logreg"]
    rng = np.random.default_rng(0); rows = []
    for f, coh in (("triage_scores.csv.gz", "OpenPBTA"), ("cicero_scores.csv.gz", "CICERO")):
        s = pd.read_csv(T / f, low_memory=False)
        tt = tiers[tiers.cohort == coh].reset_index(drop=True)
        assert len(tt) == len(s)
        s["tier"] = tt.tier.to_numpy()
        s = s[(s.hgene != s.tgene) & (s.tier != "uncertain")].copy()
        s["conf"] = s.confidence.map({"high": 2, "medium": 1, "low": 0}).astype(float)
        if "supported_by_WGS_somaticSV" in s:
            s["dna_support"] = s.supported_by_WGS_somaticSV.eq("Y").astype(float)
        drv = s[s.is_driver].groupby("tumor_id").pair.apply(lambda x: "; ".join(sorted(set(x))))
        s = s[s.tumor_id.isin(drv.index)]; s["driver"] = s.tumor_id.map(drv)
        ms = [m for m in models if m in s and s[m].notna().any()]
        tum = {t: (q.is_driver.astype(int).to_numpy(), {m: q[m].to_numpy(float) for m in ms}) for t, q in s.groupby("tumor_id")}
        bydrv = [list(q.tumor_id.unique()) for _, q in s.groupby("driver")]
        for m in ms:
            y = s.is_driver.astype(int).to_numpy(); point = roc_auc_score(y, s[m].to_numpy(float)); draws = []
            for _ in range(2000):
                ys, xs = [], []
                for gi in rng.integers(0, len(bydrv), len(bydrv)):
                    tl = bydrv[gi]
                    for ti in rng.integers(0, len(tl), len(tl)):
                        yy, xx = tum[tl[ti]]; ys.append(yy); xs.append(xx[m])
                yv = np.concatenate(ys)
                if 0 < yv.sum() < len(yv):
                    draws.append(roc_auc_score(yv, np.concatenate(xs)))
            rows.append({"cohort": coh, "model": m, "AUROC_driver_vs_likely_passenger": point, "ci_lo": np.percentile(draws, 2.5),
                         "ci_hi": np.percentile(draws, 97.5), "drivers": int(y.sum()), "likely_passengers": int((1 - y).sum()),
                         "established_drivers": int((s.tier == "established driver").sum())})
    out = pd.DataFrame(rows); out.to_csv(OUT / "triage_tiers_auroc.csv", index=False)
    pd.set_option("display.width", 250); print(out.round(3).to_string())


globals()[f"part_{PART}"]()
