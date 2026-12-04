"""Round-5 extensions (CPU; translation only, no training):

cicero     Triage candidates from the CICERO paper (Tian et al. 2020, Additional file 3, sheet 80WGSsamples.CICERO_SV_compare):
           every CICERO call in 80 paediatric tumours (hg19) with the driver flagged (in_driverfusion = Y). Breakpoints
           lifted to GRCh38 with the UCSC hg19ToHg38 chain shipped with FusionPath, translated with the GENCODE v50 translator
           (translate_breakpoints.py); one product per tumour x gene pair (HQ rating first, then longest); tumours with a
           translatable driver and >= 2 candidates. Writes data/triage/cicero_proteins.csv.gz.
junctions  One isoform per panel fusion at a clinically curated junction: CIViC fusion variants (5' end exon / 3' start
           exon on named Ensembl transcripts, mapped to their GENCODE v50 version), otherwise the most often reported
           breakpoint across the source databases merged by FusionPath (GRCh38) that translates in frame. Writes
           derived/panel_junction_isoforms.{csv,fasta}.
Both write data/triage/ext_to_embed.fasta with the sequences that still need embeddings.
Usage: python triage_ext.py cicero junctions
"""
from f2p_root import F2P_ROOT  # paths: see src/f2p_root.py
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import liftover_chain  # noqa: E402
import translate_breakpoints as TB  # noqa: E402
import train_v2 as T  # noqa: E402
from build_labels_v2 import norm  # noqa: E402
from fusondb_paediatric_coverage import PANEL, names  # noqa: E402

import os  # noqa: E402
# UCSC hg19ToHg38 chain, as shipped in the FusionPath repository (fusionpath/data/hg19ToHg38.over.chain.gz)
CHAIN = Path(os.environ.get("F2P_CHAIN", P / "data/labels_external/hg19ToHg38.over.chain.gz"))
D = P / "data/triage"
sha = lambda s: hashlib.sha1(s.encode()).hexdigest()  # noqa: E731
seqs, cds, tx, donors, acceptors = TB.load_transcripts()
LO = liftover_chain.load(CHAIN)


def snap(table, c, s, b, tol):
    """Exon-boundary key at b, or (tol = 1) at b +/- 1 when b itself is not a boundary; returns (hits, offset)."""
    for off in ([0, 1, -1] if tol else [0]):
        hit = table.get((c, s, b + off), [])
        if hit:
            return hit, off
    return [], 0


def translate(c1, b1, s1, c2, b2, s2, only=None, tol=0):
    """Best in-frame product (MANE pair > canonical pair > longest) for a breakpoint pair; only=(head_tx, tail_tx) restricts."""
    hs, _ = snap(donors, c1, s1, b1, tol); ts, _ = snap(acceptors, c2, s2, b2, tol)
    best, classes = None, Counter()
    for h, th in hs:
        for t, tt in ts:
            if only and (h != only[0] or t != only[1]):
                continue
            cls, aa, head_aa = TB.fuse(seqs, cds, h, th, t, tt)
            classes[cls] += 1
            if cls != "in_frame" or len(aa) < 20:
                continue
            rank = (tx[h]["mane"] and tx[t]["mane"], tx[h]["canonical"] and tx[t]["canonical"], len(aa), h + t)
            if best is None or rank > best[0]:
                best = (rank, aa, h, t)
    if best:
        return "in_frame", best[1], best[2], best[3]
    return ("no_exon_boundary" if not (hs and ts) else classes.most_common(1)[0][0]), "", "", ""


def lift(c, p):
    r = LO.lift(c, int(p))
    return (r[0], r[1]) if r and not r[2] else (None, None)


def need_embedding(df):
    have = None
    for k, tag in T.TAGS.items():
        ids = set()
        for t in [tag, tag + "_v2new", tag + "_or", tag + "_panel", tag + "_triage"]:
            f = P / f"data/embeddings/{t}/index.csv"
            if f.exists():
                ids |= set(pd.read_csv(f).seq_sha1)
        have = ids if have is None else have & ids
    return df[~df.sha1.isin(have)].drop_duplicates("sha1")


def excel_symbol(x):
    """Gene symbols that Excel turned into dates (e.g. SEPT9 -> 9-Sep -> 2020-09-09) back to current HGNC symbols."""
    if type(x).__name__ in ("Timestamp", "datetime", "date", "datetime64"):
        t = pd.Timestamp(x)
        prefix = {9: "SEPTIN", 3: "MARCHF", 12: "DELEC"}.get(t.month)
        return f"{prefix}{t.day}" if prefix else str(x)
    return x


def part_cicero():
    c = pd.read_excel(D / "13059_2020_2043_MOESM3_ESM.xlsx", sheet_name="80WGSsamples.CICERO_SV_compare")
    c = c.dropna(subset=["geneA", "geneB"]).copy()
    fixed = int(c.geneA.map(lambda x: not isinstance(x, str)).sum() + c.geneB.map(lambda x: not isinstance(x, str)).sum())
    c["geneA"] = c.geneA.map(excel_symbol).astype(str)
    c["geneB"] = c.geneB.map(excel_symbol).astype(str)
    print(f"gene symbols restored from Excel dates: {fixed}", flush=True)
    c["driver"] = c.in_driverfusion.eq("Y")
    out = []
    for r in c.itertuples(index=False):
        c1, b1 = lift(r.chrA, r.posA); c2, b2 = lift(r.chrB, r.posB)
        if c1 is None or c2 is None:
            out.append(("lift_failed", "", "", "", None, None)); continue
        fr, aa, h, t = translate(c1, b1, r.ortA, c2, b2, r.ortB, tol=1)
        out.append((fr, aa, h, t, b1, b2))
    c[["frame", "aa_full", "head_tx", "tail_tx", "bp1_hg38", "bp2_hg38"]] = pd.DataFrame(out, index=c.index)
    print("CICERO calls by outcome:\n", c.frame.value_counts().to_string())
    print("drivers by outcome:\n", c[c.driver].drop_duplicates(["sample", "geneA", "geneB"]).frame.value_counts().to_string())
    att = []  # attrition per tumour: why tumours drop out of the triage set
    for t, q in c.groupby("sample"):
        drv = q[q.driver].drop_duplicates(["geneA", "geneB"])
        inf = q[q.frame == "in_frame"].drop_duplicates(["geneA", "geneB"])
        att.append({"tumor_id": t, "flagged_drivers": len(drv), "driver_pairs": "; ".join(drv.geneA + "::" + drv.geneB),
                    "driver_outcomes": "; ".join(drv.frame), "driver_in_frame": int((drv.frame == "in_frame").any()),
                    "in_frame_candidates": len(inf)})
    att = pd.DataFrame(att)
    att["reason"] = np.where(att.flagged_drivers == 0, "no flagged driver",
                             np.where(att.driver_in_frame == 0, "driver not translatable as an in-frame fusion protein",
                                      np.where(att.in_frame_candidates < 2, "fewer than 2 in-frame candidates", "retained")))
    att.to_csv(D / "cicero_attrition.csv", index=False)
    print(att.reason.value_counts().to_string(), flush=True)
    ok = c[c.frame == "in_frame"].copy()
    ok["hgene"] = ok.geneA.map(norm); ok["tgene"] = ok.geneB.map(norm)
    ok["hq"] = ok.rating.eq("HQ").astype(int); ok["len"] = ok.aa_full.str.len()
    ok = ok.sort_values(["driver", "hq", "len"], ascending=False)
    rep = ok.drop_duplicates(["sample", "hgene", "tgene"]).copy()
    n = rep.groupby("sample").size()
    rep = rep[rep["sample"].isin(n.index[n >= 2]) & rep["sample"].isin(set(rep["sample"][rep.driver]))]
    rep["sha1"] = rep.aa_full.map(sha)
    rep = rep.rename(columns={"sample": "tumor_id"}).assign(participant=lambda d: d.tumor_id.str.replace(r"_[A-Z]\d*$", "", regex=True))
    rep["is_driver"] = rep.driver
    rep["driver_group"] = rep.tumor_id.str.extract(r"^SJ([A-Z]+)")[0]
    rep.drop(columns=["driver"]).to_csv(D / "cicero_proteins.csv.gz", index=False)
    print(f"CICERO: {rep.tumor_id.nunique()} tumours ({rep.participant.nunique()} patients), {len(rep)} candidates, "
          f"median {rep.groupby('tumor_id').size().median()} per tumour; drivers {sorted(set(rep.hgene[rep.is_driver] + '::' + rep.tgene[rep.is_driver]))}")
    return rep


def part_junctions():
    base = defaultdict(list)
    for tid in tx:
        base[tid.split(".")[0]].append(tid)
    ends, starts = defaultdict(list), defaultdict(list)
    for key, lst in donors.items():
        for tid, te in lst:
            ends[tid].append((te, key))
    for key, lst in acceptors.items():
        for tid, ts in lst:
            starts[tid].append((ts, key))
    for d in (ends, starts):
        for k in d:
            d[k].sort()
    v = pd.read_csv(P / "data/labels_external/civic_nightly/VariantSummaries/nightly-VariantSummaries.tsv", sep="\t", low_memory=False)
    v = v[v["5_prime_end_exon"].notna() & v["3_prime_start_exon"].notna()]
    v = v[v["5_prime_exon_offset"].fillna(0).eq(0) & v["3_prime_exon_offset"].fillna(0).eq(0)]
    v["h"] = v["5_prime_partner"].astype(str).map(norm); v["t"] = v["3_prime_partner"].astype(str).map(norm)
    kb = pd.read_csv(P / "data/fusionpath_rebuild/01_source_data/merged/merged_fusions.filtered.hg38.formatted.labeled.csv",
                     usecols=["hgene", "tgene", "hgene_chr", "hgene_bp", "hgene_strand", "tgene_chr", "tgene_bp", "tgene_strand"], low_memory=False)
    kb = kb.dropna(subset=["hgene_bp", "tgene_bp"]).copy()
    kb["h"] = kb.hgene.astype(str).map(norm); kb["t"] = kb.tgene.astype(str).map(norm)
    cb = pd.read_excel(D / "13059_2020_2043_MOESM2_ESM.xlsx", sheet_name=1, header=6).dropna(subset=["geneA", "geneB", "posA", "posB"])
    cb = pd.DataFrame({"h": cb.geneA.astype(str).map(norm), "t": cb.geneB.astype(str).map(norm), "c1": cb.chrA.astype(str), "b1": cb.posA,
                       "s1": cb.ortA, "c2": cb.chrB.astype(str), "b2": cb.posB, "s2": cb.ortB})
    pb = pd.read_csv(D / "triage_calls_all.csv.gz", low_memory=False)
    pb = pb[pb.is_driver]
    pb = pd.DataFrame({"h": pb.hgene.map(norm), "t": pb.tgene.map(norm), "c1": "chr" + pb.breakpoint1.str.split(":").str[0],
                       "b1": pb.breakpoint1.str.split(":").str[1].astype(int), "s1": pb.strand1,
                       "c2": "chr" + pb.breakpoint2.str.split(":").str[0], "b2": pb.breakpoint2.str.split(":").str[1].astype(int), "s2": pb.strand2})
    print(f"CICERO validated drivers: {len(cb)}; OpenPBTA driver calls: {len(pb)}")
    print(f"CIViC exon-level fusion variants: {len(v)}; merged database records with GRCh38 breakpoints: {len(kb)}")
    rows = []
    for h0, t0, dz in PANEL:
        H = {norm(x) for x in names(h0)}; Tt = {norm(x) for x in names(t0)}
        got = []
        for _, r in v[v.h.isin(H) & v.t.isin(Tt)].iterrows():
            ht = base.get(str(r["5_prime_transcript"]).split(".")[0], []); tt = base.get(str(r["3_prime_transcript"]).split(".")[0], [])
            if not ht or not tt:
                continue
            ht, tt = ht[0], tt[0]
            ne, ms = int(r["5_prime_end_exon"]), int(r["3_prime_start_exon"])
            if ne > len(ends[ht]) or ms > len(starts[tt]):
                continue
            (thpos, dkey), (ttpos, akey) = ends[ht][ne - 1], starts[tt][ms - 1]
            cls, aa, _ = TB.fuse(seqs, cds, ht, thpos, tt, ttpos)
            got.append(dict(source="CIViC", junction=f"{h0} exon {ne}::{t0} exon {ms}", head_tx=ht, tail_tx=tt, frame=cls,
                            aa=aa if cls == "in_frame" else ""))
        for src, tab, build in (("CICERO validated", cb, "hg19"), ("OpenPBTA", pb, "hg38")):
            if any(g["frame"] == "in_frame" and len(g["aa"]) >= 20 for g in got):
                break
            q = tab[tab.h.isin(H) & tab.t.isin(Tt)]
            cnt = Counter(zip(q.c1, q.b1.astype(int), q.s1, q.c2, q.b2.astype(int), q.s2))
            for (c1, p1, s1, c2, p2, s2), n in cnt.most_common():
                if build == "hg19":
                    c1, p1 = lift(c1, p1); c2, p2 = lift(c2, p2)
                    if c1 is None or c2 is None:
                        continue
                fr, aa, ht, tt = translate(c1, int(p1), s1, c2, int(p2), s2, tol=1 if build == "hg19" else 0)
                if fr == "in_frame":
                    got.append(dict(source=src, junction=f"{c1}:{p1}{s1}::{c2}:{p2}{s2} (GRCh38; {n} tumours)", head_tx=ht,
                                    tail_tx=tt, frame=fr, aa=aa))
                    break
        if not any(g["frame"] == "in_frame" and len(g["aa"]) >= 20 for g in got):
            q = kb[kb.h.isin(H) & kb.t.isin(Tt)]
            cnt = Counter(zip(q.hgene_chr, q.hgene_bp.astype(int), q.hgene_strand, q.tgene_chr, q.tgene_bp.astype(int), q.tgene_strand))
            for (c1, p1, s1, c2, p2, s2), n in cnt.most_common():
                fr, aa, ht, tt = translate(str(c1), int(p1), s1, str(c2), int(p2), s2)
                if fr == "in_frame":
                    got.append(dict(source="most reported", junction=f"{c1}:{p1}{s1}::{c2}:{p2}{s2} ({n} records)", head_tx=ht, tail_tx=tt,
                                    frame=fr, aa=aa))
                    break
        sel = [g for g in got if g["frame"] == "in_frame" and len(g["aa"]) >= 20]
        if sel:
            g = sel[0]
            rows.append(dict(hgene=h0, tgene=t0, disease=dz, **{k: g[k] for k in ("source", "junction", "head_tx", "tail_tx")}, aa_seq=g["aa"]))
        else:
            rows.append(dict(hgene=h0, tgene=t0, disease=dz, source="none", junction="; ".join(f"{g['junction']} {g['frame']}" for g in got),
                             head_tx="", tail_tx="", aa_seq=""))
    j = pd.DataFrame(rows)
    j["length"] = j.aa_seq.str.len()
    j["sha1"] = [sha(s) if s else "" for s in j.aa_seq]
    out = j[j.aa_seq != ""]
    (P / "derived").mkdir(exist_ok=True)
    j.to_csv(P / "derived/panel_junction_isoforms.csv", index=False)
    with open(P / "derived/panel_junction_isoforms.fasta", "w") as f:
        for r in out.itertuples():
            f.write(f">{r.sha1}\n{r.aa_seq}\n")
    pd.set_option("display.width", 250)
    print(j[["hgene", "tgene", "source", "junction", "length"]].to_string())
    print(f"junction isoforms: {len(out)} of {len(j)} panel fusions ({(out.source == 'CIViC').sum()} CIViC, {(out.source == 'most reported').sum()} most reported; {(out.source == 'CICERO validated').sum()} CICERO; {(out.source == 'OpenPBTA').sum()} OpenPBTA)")
    return out.rename(columns={"aa_seq": "aa_full"})


if __name__ == "__main__":
    parts = []
    for p in sys.argv[1:]:
        parts.append(globals()[f"part_{p}"]()[["sha1", "aa_full"]])
    need = need_embedding(pd.concat(parts))
    with open(D / "ext_to_embed.fasta", "w") as f:
        for r in need.itertuples():
            f.write(f">{r.sha1}\n{r.aa_full}\n")
    print(f"sequences to embed: {len(need)} (max length {need.aa_full.str.len().max()})")
