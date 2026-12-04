"""Clinical triage test, step 0 (local, CPU): select OpenPBTA RNA-seq specimens whose molecular subtype names the driver
fusion (KIAA1549::BRAF; ZFTA(C11orf95)::RELA; YAP1::*; EWSR1::FLI1/ERG) with that driver called in frame by Arriba, and
write their in-frame Arriba calls (GRCh38) for translation by triage_translate.py.
Usage: python triage_build.py <dir with pbta-fusion-arriba.tsv.gz and pbta-histologies.tsv (OpenPBTA v23)> <out dir>
"""
import sys, hashlib, pandas as pd, numpy as np
D, OUT = sys.argv[1], sys.argv[2]
a = pd.read_csv(f"{D}/pbta-fusion-arriba.tsv.gz", sep="\t", low_memory=False)
h = pd.read_csv(f"{D}/pbta-histologies.tsv", sep="\t", low_memory=False).set_index("Kids_First_Biospecimen_ID")
a["subtype"] = a.tumor_id.map(h.molecular_subtype)
a["participant"] = a.tumor_id.map(h.Kids_First_Participant_ID)
a["age_days"] = a.tumor_id.map(h.age_at_diagnosis_days)
a["descriptor"] = a.tumor_id.map(h.tumor_descriptor)
ALIAS = {"C11orf95": "ZFTA"}
a["hgene"] = a.gene1.replace(ALIAS); a["tgene"] = a.gene2.replace(ALIAS)
DRIVERS = [("KIAA1549-BRAF", lambda g, t: g == "KIAA1549" and t == "BRAF"),
           ("EPN, ST RELA", lambda g, t: g == "ZFTA" and t == "RELA"),
           ("EPN, ST YAP1", lambda g, t: g == "YAP1"),
           ("EWS", lambda g, t: g == "EWSR1" and t in ("FLI1", "ERG"))]
inf = a[(a.reading_frame == "in-frame") & a.peptide_sequence.notna() & ~a.gene1.str.contains(r"[(,]") & ~a.gene2.str.contains(r"[(,]")].copy()
inf["aa"] = inf.peptide_sequence.str.upper().str.replace(r"[^A-Z*]", "", regex=True).str.split("*").str[0]
inf = inf[inf.aa.str.len() >= 20]
inf["sha1"] = inf.aa.map(lambda s: hashlib.sha1(s.encode()).hexdigest())
inf["reads"] = inf.split_reads1 + inf.split_reads2 + inf.discordant_mates
rows = []
for name, f in DRIVERS:
    sub = inf[inf.subtype.fillna("").str.contains(name, regex=False)]
    drv = sub[[f(g, t) for g, t in zip(sub.hgene, sub.tgene)]]
    tum = sorted(set(drv.tumor_id))
    c = sub[sub.tumor_id.isin(tum)].copy()
    c["driver_group"] = name
    c["is_driver"] = [f(g, t) for g, t in zip(c.hgene, c.tgene)]
    rows.append(c)
c = pd.concat(rows)
c["strand1"] = c["strand1.gene.fusion."].str.split("/").str[1]; c["strand2"] = c["strand2.gene.fusion."].str.split("/").str[1]
c.drop(columns=["peptide_sequence", "fusion_transcript", "read_identifiers"]).to_csv(f"{OUT}/triage_calls_all.csv.gz", index=False)
# one candidate per tumour x gene pair: keep the isoform with most reads (ties: longest)
c = c.sort_values(["reads", "aa"], key=lambda s: s.str.len() if s.name == "aa" else s, ascending=False)
cand = c.drop_duplicates(["tumor_id", "hgene", "tgene"])
n = cand.groupby("tumor_id").size()
cand = cand[cand.tumor_id.isin(n.index[n >= 2])]
keep = ["driver_group", "tumor_id", "participant", "descriptor", "age_days", "subtype", "hgene", "tgene", "breakpoint1", "breakpoint2",
        "type", "confidence", "split_reads1", "split_reads2", "discordant_mates", "reads", "coverage1", "coverage2", "annots", "is_driver", "aa", "sha1"]
cand[keep].to_csv(f"{OUT}/triage_candidates.csv.gz", index=False)
print("tumours with >= 2 in-frame candidate pairs:", cand.tumor_id.nunique(), "participants:", cand.participant.nunique())
print(cand.groupby("driver_group").agg(tumours=("tumor_id", "nunique"), participants=("participant", "nunique"), candidates=("hgene", "size")).to_string())
print("candidates per tumour:", cand.groupby("tumor_id").size().describe().round(1).to_dict())
print("unique sequences:", cand.sha1.nunique(), "max length", cand.aa.str.len().max())
# simple baselines: rank of the driver by reads and by Arriba confidence
cand = cand.assign(conf=cand.confidence.map({"high": 2, "medium": 1, "low": 0}))
for col in ["reads", "conf"]:
    r = cand.groupby("tumor_id", group_keys=False).apply(lambda q: q.assign(rk=q[col].rank(ascending=False, method="average")))
    d = r[r.is_driver]
    print(f"baseline {col}: driver top-1 {np.mean(d.rk <= 1):.3f} (ties averaged), mean rank {d.rk.mean():.2f}")
print("recurrent non-driver partners:", cand[~cand.is_driver].assign(p=cand.hgene + "::" + cand.tgene).p.value_counts().head(12).to_dict())
