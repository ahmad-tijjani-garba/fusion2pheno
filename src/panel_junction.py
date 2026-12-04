"""Round-5 (R2 M6): the paediatric panel scored at one clinically curated junction per fusion instead of every database
isoform. Runs the unchanged panel scorers (fp_panel_rev.py: FusionPath-style labels; score_panel_v2.py: gene-role-free
labels) with derived/panel_junction_isoforms.{csv,fasta} (built by triage_ext.py junctions) as the panel.
Outputs: results/round5/panel_junction_fp/ and results/round5/panel_junction_v2/
Usage: python panel_junction.py fp | v2
"""
from f2p_root import F2P_ROOT  # paths: see src/f2p_root.py
import builtins
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_labels_v2 import norm, pkey  # noqa: E402

J = pd.read_csv(P / "derived/panel_junction_isoforms.csv")
J = J[J.aa_seq.notna() & (J.aa_seq != "")].copy()
J["fusion"] = J.hgene + "::" + J.tgene
SUFFIXES = ["", "_v2new", "_or", "_panel", "_triage", "_ext"]
print(f"junction panel: {len(J)} fusions ({J.source.value_counts().to_dict()})", flush=True)


def lookup(tag, sha1s):
    lut, parts = {}, []
    for suf in SUFFIXES:
        d = P / f"data/embeddings/{tag}{suf}"
        if not (d / "index.csv").exists():
            continue
        ix = pd.read_csv(d / "index.csv")
        want = [(s, i) for s, i in zip(ix.seq_sha1, ix.seq_idx) if s in set(sha1s) and s not in lut]
        if want:
            E = np.load(d / "emb.npy", mmap_mode="r")
            off = sum(len(p) for p in parts)
            parts.append(np.asarray(E[[i for _, i in want]], dtype=np.float32))
            lut.update({s: off + j for j, (s, _) in enumerate(want)})
    missing = [s for s in sha1s if s not in lut]
    assert not missing, f"{tag}: {len(missing)} junction isoforms without an embedding"
    return np.concatenate(parts)[[lut[s] for s in sha1s]]


if sys.argv[1] == "fp":
    import fp_panel_rev as F
    F.OUT = P / "results/round5/panel_junction_fp"
    csv_orig, open_orig = pd.read_csv, builtins.open

    def read_csv(path, *a, **k):
        if str(path).replace("\\", "/").endswith("derived/panel_isoforms.csv"):
            return J[["fusion", "disease", "hgene", "tgene", "sha1"]].copy()
        return csv_orig(path, *a, **k)

    def fopen(path, *a, **k):
        if str(path).replace("\\", "/").endswith("derived/panel_isoforms.fasta"):
            path = P / "derived/panel_junction_isoforms.fasta"
        return open_orig(path, *a, **k)
    F.pd.read_csv = read_csv
    F.open = fopen
    F.panel_emb = lookup
    F.main()
else:
    import score_panel_v2 as S
    import train_v2 as T
    S.OUT = P / "results/round5/panel_junction_v2"

    def panel_isoforms():
        ps = J[["fusion", "disease", "hgene", "tgene", "aa_seq", "sha1", "length"]].copy().reset_index(drop=True)
        ps["hgene"] = ps.hgene.map(norm); ps["tgene"] = ps.tgene.map(norm)
        ps["pair"] = [pkey(h, t) for h, t in zip(ps.hgene, ps.tgene)]
        return ps
    S.panel_isoforms = panel_isoforms
    S.panel_embeddings = lambda ps: {k: lookup(tag, ps.sha1.tolist()) for k, tag in T.TAGS.items()}
    sys.argv = [sys.argv[0]]
    S.main()
