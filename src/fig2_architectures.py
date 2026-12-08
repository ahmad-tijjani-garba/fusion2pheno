"""Figure 2A data: real fusion protein architectures (replaces part A of fig2_data.py; isoform choice prefers clean junctions). CPU only.

For each example, the isoform shown is the most frequent sequence of the pair that keeps the expected effector domain
(RET fusions: the tyrosine kinase domain; EWSR1::FLI1: the ETS domain), else the most frequent sequence.
FusionPath-style pairs come from the reproduced dataset (label and labelling reason from FusionPath's code);
EWSR1::FLI1, absent from that dataset, comes from the paediatric panel isoforms (FusOn-DB).
Junction: the head part is the first run of fusion positions covered by exact 8-residue matches to the wild-type head
protein, the tail part the last run covered by matches to the wild-type tail protein (MANE; UniProt canonical if the
gene is missing). Pfam-A 39.0 domains with gathering thresholds (pyhmmer), as in pfam_scan.py.
Outputs: results/checks_baselines/fig2_architectures.csv, fig2_domains.csv
"""
from f2p_root import F2P_CACHE, F2P_ROOT  # paths: see src/f2p_root.py
import gzip
import sys
from pathlib import Path

import pandas as pd
import pyhmmer

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp_benchmark_rev as B  # noqa: E402
from build_labels_v2 import norm  # noqa: E402

OUT = P / "results/checks_baselines"
PF = F2P_CACHE / "pfam"
K = 8
EXPECT = {"ERC1::RET": "PK_Tyr_Ser-Thr", "NCOA4::RET": "PK_Tyr_Ser-Thr", "SEPTIN9::BCAS3": None, "EWSR1::FLI1": "Ets"}
TYPE1_LENGTH = 498  # EWSR1 exon 7 (residues 1-264) joined to FLI1 exon 6: the canonical type 1 product


def pfam(seqs):
    alpha = pyhmmer.easel.Alphabet.amino()
    valid = set("ACDEFGHIKLMNPQRSTVWY")
    block = pyhmmer.easel.TextSequenceBlock([pyhmmer.easel.TextSequence(
        name=k.encode(), sequence="".join(c if c in valid else "X" for c in v)) for k, v in seqs.items()]).digitize(alpha)
    rows = []
    with pyhmmer.plan7.HMMFile(gzip.open(PF / "Pfam-A.hmm.gz")) as hf:
        for hits in pyhmmer.hmmsearch(hf, block, cpus=8, bit_cutoffs="gathering"):
            name = hits.query.name.decode() if isinstance(hits.query.name, bytes) else hits.query.name
            for hit in hits.included:
                k = hit.name.decode() if isinstance(hit.name, bytes) else hit.name
                for dm in hit.domains.included:
                    rows.append({"id": k, "pfam_name": name, "start": dm.env_from, "end": dm.env_to, "score": round(dm.score, 1)})
    return pd.DataFrame(rows, columns=["id", "pfam_name", "start", "end", "score"])


# wild-type proteins: MANE (FusionPath's table), then UniProt canonical by gene name
wt = pd.read_csv(P / "external/fusionpath/fusionpath/data/gene_wt_mane_sequences.csv").dropna()
wtseq = {norm(str(g).upper()): B.seq_norm(s) for g, s in zip(wt.gene, wt.sequence)}
uni, name, buf = {}, None, []
with gzip.open(P / "data/raw/uniprot/uniprot_human_sprot_isoforms.fasta.gz", "rt") as f:
    for line in f:
        if line.startswith(">"):
            if name and name not in uni:
                uni[name] = "".join(buf)
            name, buf = None, []
            hdr = line.split()
            gn = [x[3:] for x in hdr if x.startswith("GN=")]
            if gn and "-" not in hdr[0].split("|")[1]:  # canonical entries only
                name = norm(gn[0].upper())
        elif name:
            buf.append(line.strip())
    if name and name not in uni:
        uni[name] = "".join(buf)


def wild_type(g):
    return wtseq.get(g) or uni.get(g, ""), ("MANE" if g in wtseq else "UniProt" if g in uni else "missing")


def covered_runs(seq, ref):
    kmers = {ref[i:i + K] for i in range(len(ref) - K + 1)}
    cov = [False] * len(seq)
    for i in range(len(seq) - K + 1):
        if seq[i:i + K] in kmers:
            for j in range(i, i + K):
                cov[j] = True
    runs, start = [], None
    for i, c in enumerate(cov + [False]):
        if c and start is None:
            start = i
        if not c and start is not None:
            runs.append((start, i))
            start = None
    return runs


d = pd.read_csv(B.M / B.FILES["as_published"], low_memory=False,
                usecols=["hgene", "tgene", "aa_seq", "cancer_label", "label_reason"])
d = d[d.aa_seq.notna()].copy()
d["pair"] = d.hgene.astype(str).str.upper().map(norm) + "::" + d.tgene.astype(str).str.upper().map(norm)
d["seq"] = d.aa_seq.map(B.seq_norm)

cands = {}
for pair in EXPECT:
    q = d[d.pair == pair]
    if len(q):
        vc = q.seq.value_counts()
        cands[pair] = [(f"{pair}|{i}", s, int(n), q[q.seq == s].iloc[0].cancer_label, q[q.seq == s].iloc[0].label_reason,
                        "reproduced FusionPath data") for i, (s, n) in enumerate(vc.items())]
ps = pd.read_csv(P / "derived/panel_isoforms.csv")
lines = open(P / "derived/panel_isoforms.fasta").read().split("\n")
seq_of = {lines[i][1:]: lines[i + 1] for i in range(0, len(lines) - 1, 2) if lines[i].startswith(">")}
for pair in EXPECT:
    if pair in cands:
        continue
    q = ps[ps.fusion == pair]
    cands[pair] = [(f"{pair}|{i}", B.seq_norm(seq_of[s]), 1, "not in the reproduced data (no label)", "",
                    "paediatric panel (FusOn-DB)") for i, s in enumerate(q.sha1)]
allseq = {c[0]: c[1] for v in cands.values() for c in v}
dom = pfam(allseq)
rows, keep = [], []
for pair, cs in cands.items():
    want = EXPECT[pair]
    ok = [c for c in cs if want is None or ((dom.id == c[0]) & (dom.pfam_name == want)).any()]
    h, t = pair.split("::")
    hw, hsrc = wild_type(h)
    tw, tsrc = wild_type(t)

    def clean(c):  # head covered from the first residues, tail to the last, meeting at one junction
        a, b = covered_runs(c[1], hw), covered_runs(c[1], tw)
        return bool(a and b and a[0][0] <= 5 and b[-1][1] >= len(c[1]) - 5 and abs(a[0][1] - b[-1][0]) <= 1)
    good = [c for c in ok if clean(c)] or ok or cs
    if pair == "EWSR1::FLI1":  # type 1: EWSR1 residues 1-264 joined to FLI1 exon 6, a product of about 498 residues
        good = sorted(good, key=lambda c: (abs(covered_runs(c[1], hw)[0][1] - 264) if covered_runs(c[1], hw) else 9999,
                                           abs(len(c[1]) - TYPE1_LENGTH)))
    c = good[0]
    hr, tr = covered_runs(c[1], hw), covered_runs(c[1], tw)
    junction = hr[0][1] if hr and hr[0][0] <= 5 else None
    tail_start = tr[-1][0] if tr and tr[-1][1] >= len(c[1]) - 5 else None
    rows.append({"fusion": pair, "isoform": c[0], "records_of_isoform": c[2], "isoforms_of_pair": len(cs),
                 "isoforms_with_expected_domain": len(ok), "clean_isoforms": len([x for x in ok if clean(x)]), "label": c[3], "label_reason": c[4], "source": c[5],
                 "length": len(c[1]), "junction": junction, "tail_start": tail_start, "head_wt": hsrc, "tail_wt": tsrc,
                 "head_runs": str(hr[:3]), "tail_runs": str(tr[-3:])})
    keep.append(c[0])
arch = pd.DataFrame(rows)
doms = dom[dom.id.isin(keep)].copy()
doms["fusion"] = doms.id.str.split("|").str[0]
arch.to_csv(OUT / "fig2_architectures.csv", index=False)
doms.sort_values(["fusion", "start"]).to_csv(OUT / "fig2_domains.csv", index=False)
pd.set_option("display.width", 250)
print(arch.to_string()); print(doms.sort_values(["fusion", "start"]).to_string())
