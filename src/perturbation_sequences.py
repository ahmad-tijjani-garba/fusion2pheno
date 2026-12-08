"""Sequence perturbations and Pfam domains for triage candidates and perturbed products.

perturbgen  Targets: the 31 curated-junction panel isoforms and 300 gene-role-free pairs translated by our pipeline (150
            positive, 150 negative, one in-frame product each, seed 0). For each target: the original product; up to four
            alternative in-frame breakpoints of the same transcript pair (other exon boundaries); the junction window
            (10 residues each side) masked with X; the same window shuffled; and the head and tail fragments alone.
            Writes derived/perturb_meta.csv and data/triage/perturb_to_embed.fasta (sequences without embeddings).
domains     Pfam-A (gathering thresholds, pyhmmer) on triage candidates (OpenPBTA, CICERO) and perturbed products.
            Writes data/domains/pfam_extended_hits.csv.gz.
Usage: python perturbation_sequences.py perturbgen | domains
"""
import gzip
import hashlib
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f2p_root import F2P_CACHE, F2P_ROOT, MMSEQS  # noqa: E402,F401

P = F2P_ROOT
sha = lambda s: hashlib.sha1(s.encode()).hexdigest()  # noqa: E731
PF = F2P_CACHE / "pfam"  # holds Pfam-A.hmm.gz


def part_perturbgen():
    import build_labels_v2 as BL
    import translate_breakpoints as TB
    import train_v2 as T
    seqs, cds, tx, donors, acceptors = TB.load_transcripts()
    ends, starts = defaultdict(list), defaultdict(list)
    for _, lst in donors.items():
        for tid, te in lst:
            ends[tid].append(te)
    for _, lst in acceptors.items():
        for tid, ts in lst:
            starts[tid].append(ts)
    targets = []
    # curated-junction panel isoforms: find the junction by matching the product among the transcript pair's junctions
    J = pd.read_csv(P / "derived/panel_junction_isoforms.csv")
    J = J[J.aa_seq.notna() & (J.aa_seq != "")]
    for r in J.itertuples():
        hit = None
        for te in sorted(set(ends[r.head_tx])):
            for ts in sorted(set(starts[r.tail_tx])):
                cls, aa, head_aa = TB.fuse(seqs, cds, r.head_tx, te, r.tail_tx, ts)
                if cls == "in_frame" and aa == r.aa_seq:
                    hit = (te, ts, head_aa); break
            if hit:
                break
        if hit:
            targets.append({"target": f"panel:{r.hgene}::{r.tgene}", "set": "panel", "pair": f"{r.hgene}::{r.tgene}", "label": 1,
                            "head_tx": r.head_tx, "tail_tx": r.tail_tx, "te": hit[0], "ts": hit[1], "aa": r.aa_seq, "head_aa": hit[2]})
    # gene-role-free translated pairs
    s, _ = T.load()
    lab = s.drop_duplicates("pair").set_index("pair").label
    tr = pd.read_csv(P / "data/labels_v2/rebuilt_sequences.csv.gz", low_memory=False)
    tr = tr[(tr.frame == "in_frame") & (tr.aa_len >= 50)].copy()
    tr["pair"] = [BL.pkey(h, t) for h, t in zip(tr.head_gene, tr.tail_gene)]
    tr = tr[tr.pair.isin(lab.index)].drop_duplicates("pair")
    tr["label"] = tr.pair.map(lab)
    rng = np.random.default_rng(0)
    for c in (1, 0):
        q = tr[tr.label == c]
        q = q.iloc[rng.permutation(len(q))[:150]]
        for r in q.itertuples():
            # recover the transcript coordinates of this junction from its genomic breakpoint keys
            te = next((x for tid, x in donors.get((r.chr1, r.strand1, r.bp1), []) if tid == r.head_tx), None)
            ts = next((x for tid, x in acceptors.get((r.chr2, r.strand2, r.bp2), []) if tid == r.tail_tx), None)
            hit = None
            if te is not None and ts is not None:
                cls, aa, ha = TB.fuse(seqs, cds, r.head_tx, te, r.tail_tx, ts)
                if cls == "in_frame" and aa == r.aa_seq:
                    hit = (te, ts, ha)
            if hit:
                targets.append({"target": f"grf:{r.pair}", "set": "gene_role_free", "pair": r.pair, "label": int(r.label),
                                "head_tx": r.head_tx, "tail_tx": r.tail_tx, "te": hit[0], "ts": hit[1], "aa": r.aa_seq, "head_aa": hit[2]})
    print(f"targets: {len(targets)} ({sum(t['set'] == 'panel' for t in targets)} panel)", flush=True)
    rows = []
    for tg in targets:
        aa, j = tg["aa"], int(tg["head_aa"])
        base = {k: tg[k] for k in ("target", "set", "pair", "label")}
        rows.append({**base, "kind": "original", "seq": aa, "head_aa": j})
        alts = []
        for te in sorted(set(ends[tg["head_tx"]])):
            for ts in sorted(set(starts[tg["tail_tx"]])):
                if (te, ts) == (tg["te"], tg["ts"]):
                    continue
                cls, a2, ha = TB.fuse(seqs, cds, tg["head_tx"], te, tg["tail_tx"], ts)
                if cls == "in_frame" and len(a2) >= 30 and a2 != aa:
                    alts.append((a2, ha))
        uniq = list(dict.fromkeys(alts))
        for k in rng.permutation(len(uniq))[:4]:
            rows.append({**base, "kind": "alternative_breakpoint", "seq": uniq[k][0], "head_aa": uniq[k][1]})
        if 10 <= j <= len(aa) - 10:
            rows.append({**base, "kind": "junction_masked", "seq": aa[:j - 10] + "X" * 20 + aa[j + 10:], "head_aa": j})
            w = list(aa[j - 10:j + 10]); rng.shuffle(w)
            rows.append({**base, "kind": "junction_shuffled", "seq": aa[:j - 10] + "".join(w) + aa[j + 10:], "head_aa": j})
        if j >= 10:
            rows.append({**base, "kind": "head_fragment", "seq": aa[:j], "head_aa": j})
        if len(aa) - j >= 10:
            rows.append({**base, "kind": "tail_fragment", "seq": aa[j:], "head_aa": 0})
    M = pd.DataFrame(rows)
    M["sha1"] = M.seq.map(sha)
    M["length"] = M.seq.str.len()
    M.drop(columns=["seq"]).to_csv(P / "derived/perturb_meta.csv", index=False)
    u = M.drop_duplicates("sha1")
    with open(P / "data/triage/perturb_to_embed.fasta", "w") as f:
        for r in u.itertuples():
            f.write(f">{r.sha1}\n{r.seq}\n")
    with open(P / "derived/perturb_sequences.fasta", "w") as f:
        for r in u.itertuples():
            f.write(f">{r.sha1}\n{r.seq}\n")
    print(M.groupby(["set", "kind"]).size().unstack(fill_value=0).to_string())
    print(f"unique sequences to embed: {len(u)} (max length {u.length.max()})")


def part_domains():
    import pyhmmer
    txt = lambda b: b.decode() if isinstance(b, bytes) else b  # noqa: E731
    seqs = {}
    for f, col in (("triage_proteins.csv.gz", "aa_full"), ("cicero_proteins.csv.gz", "aa_full")):
        t = pd.read_csv(P / "data/triage" / f, low_memory=False)
        for x in t[col].astype(str):
            seqs[sha(x)] = x
    pf = P / "derived/perturb_sequences.fasta"
    if pf.exists():
        lines = pf.read_text().split("\n")
        for i in range(0, len(lines) - 1, 2):
            if lines[i].startswith(">"):
                seqs[lines[i][1:]] = lines[i + 1]
    alpha = pyhmmer.easel.Alphabet.amino()
    valid = set("ACDEFGHIKLMNPQRSTVWY")
    block = pyhmmer.easel.TextSequenceBlock([pyhmmer.easel.TextSequence(name=k.encode(), sequence="".join(c if c in valid else "X" for c in v))
                                             for k, v in seqs.items()]).digitize(alpha)
    rows = []
    t0 = time.time()
    import os
    with pyhmmer.plan7.HMMFile(gzip.open(PF / "Pfam-A.hmm.gz")) as hf:
        for hits in pyhmmer.hmmsearch(hf, block, cpus=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)), bit_cutoffs="gathering"):
            acc = txt(hits.query.accession) or ""; name = txt(hits.query.name)
            for hit in hits.included:
                for dom in hit.domains.included:
                    rows.append((txt(hit.name), acc.split(".")[0], name, dom.env_from, dom.env_to, round(dom.score, 1)))
    h = pd.DataFrame(rows, columns=["seq_sha1", "pfam_acc", "pfam_name", "env_from", "env_to", "score"])
    out = P / "data/domains/pfam_extended_hits.csv.gz"
    h.to_csv(out, index=False)
    pd.DataFrame({"seq_sha1": list(seqs), "length": [len(v) for v in seqs.values()]}).to_csv(P / "data/domains/pfam_extended_scanned.csv", index=False)
    print(f"{len(h)} domain hits on {h.seq_sha1.nunique()} of {len(seqs)} sequences, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    globals()[f"part_{sys.argv[1]}"]()
