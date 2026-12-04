"""Clinical triage test, step 1 (CPU): translate OpenPBTA Arriba in-frame calls (GRCh38) into full-length fusion proteins
with the same GENCODE v50 translator as the gene-role-free labels (translate_breakpoints.py), pick one product per
tumour x gene pair (the most-read breakpoint that translates in frame), and list the sequences that still need embeddings.
Input:  data/triage/triage_calls_all.csv.gz   Output: data/triage/triage_proteins.csv.gz, triage_to_embed.fasta, summary
Usage: python triage_translate.py
"""
from f2p_root import F2P_ROOT  # paths: see src/f2p_root.py
import hashlib
import sys
from pathlib import Path

import pandas as pd

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import translate_breakpoints as TB  # noqa: E402
import train_v2 as T  # noqa: E402

D = P / "data/triage"
c = pd.read_csv(D / "triage_calls_all.csv.gz", low_memory=False)
c["chr1"] = "chr" + c.breakpoint1.str.split(":").str[0]; c["bp1"] = c.breakpoint1.str.split(":").str[1].astype(int)
c["chr2"] = "chr" + c.breakpoint2.str.split(":").str[0]; c["bp2"] = c.breakpoint2.str.split(":").str[1].astype(int)
seqs, cds, tx, donors, acceptors = TB.load_transcripts()
key = ["chr1", "bp1", "strand1", "chr2", "bp2", "strand2"]
res = {}
for r in c[key].drop_duplicates().itertuples(index=False):
    hs = donors.get((r.chr1, r.strand1, r.bp1), []); ts = acceptors.get((r.chr2, r.strand2, r.bp2), [])
    best, classes = None, {}
    for h, th in hs:
        for t, tt in ts:
            cls, aa, head_aa = TB.fuse(seqs, cds, h, th, t, tt)
            classes[cls] = classes.get(cls, 0) + 1
            if cls != "in_frame":
                continue
            rank = (tx[h]["mane"] and tx[t]["mane"], tx[h]["canonical"] and tx[t]["canonical"], len(aa), h + t)
            if best is None or rank > best[0]:
                best = (rank, aa, head_aa, tx[h]["gene_name"], tx[t]["gene_name"])
    frame = "in_frame" if best else ("no_exon_boundary" if not (hs and ts) else max(classes, key=classes.get))
    res[tuple(r)] = (frame, best[1] if best else "", best[2] if best else 0, best[3] if best else "", best[4] if best else "")
c[["frame", "aa_full", "head_aa_full", "head_gene_tx", "tail_gene_tx"]] = pd.DataFrame([res[tuple(x)] for x in c[key].itertuples(index=False)], index=c.index)
c["aa_full"] = c.aa_full.fillna("")
print("calls by translation outcome:\n", c.frame.value_counts().to_string(), flush=True)
ok = c[(c.frame == "in_frame") & (c.aa_full.str.len() >= 20)].copy()
ok = ok.sort_values(["reads", "aa_full"], key=lambda s: s.str.len() if s.name == "aa_full" else s, ascending=False)
rep = ok.drop_duplicates(["tumor_id", "hgene", "tgene"]).copy()
n = rep.groupby("tumor_id").size(); rep = rep[rep.tumor_id.isin(n.index[n >= 2])]
drv_t = set(rep.tumor_id[rep.is_driver]); rep = rep[rep.tumor_id.isin(drv_t)]
rep["sha1"] = rep.aa_full.map(lambda s: hashlib.sha1(s.encode()).hexdigest())
rep = rep.drop(columns=["aa"], errors="ignore")
rep.to_csv(D / "triage_proteins.csv.gz", index=False)
have = None
for k, tag in T.TAGS.items():
    ids = set()
    for t in [tag, tag + "_v2new", tag + "_or"]:
        f = P / f"data/embeddings/{t}/index.csv"
        if f.exists():
            ids |= set(pd.read_csv(f).seq_sha1)
    have = ids if have is None else have & ids
need = rep[~rep.sha1.isin(have)].drop_duplicates("sha1")
with open(D / "triage_to_embed.fasta", "w") as f:
    for r in need.itertuples():
        f.write(f">{r.sha1}\n{r.aa_full}\n")
print(f"tumours {rep.tumor_id.nunique()} (participants {rep.participant.nunique()}), candidates {len(rep)}, unique sequences {rep.sha1.nunique()}, "
      f"already embedded {rep.sha1.nunique() - len(need)}, to embed {len(need)} (max length {need.aa_full.str.len().max() if len(need) else 0})")
print(rep.groupby("driver_group").agg(tumours=("tumor_id", "nunique"), candidates=("hgene", "size")).to_string())
print("candidates per tumour", rep.groupby("tumor_id").size().describe().round(1).to_dict())
d = rep[rep.is_driver]; print("driver length median", d.aa_full.str.len().median(), "non-driver", rep[~rep.is_driver].aa_full.str.len().median())
