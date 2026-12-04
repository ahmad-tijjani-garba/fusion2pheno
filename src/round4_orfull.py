"""Round-4 review (A2 completed): FusionPath-style labels under the published OR reading with every record embedded.

Same code as round4_cluster.py (parts orrule, orboot, panel --labelset or_rule), but embeddings are read from
<tag>, <tag>_v2new and <tag>_or (the 22,875 OR-rule sequences that lacked embeddings, embedded with embed_any.py),
and outputs go to results/round4/orfull/.
Usage: python round4_orfull.py orrule --splits ... --run-name x | orboot | panel --labelset or_rule
"""
from f2p_root import F2P_ROOT  # paths: see src/f2p_root.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp_benchmark_rev as B  # noqa: E402
import round4_cluster as R4  # noqa: E402


def load_emb_all(tag):
    parts, lut = [], {}
    for t in [tag, tag + "_v2new", tag + "_or"]:
        f = P / f"data/embeddings/{t}"
        if not (f / "emb.npy").exists():
            continue
        ix = pd.read_csv(f / "index.csv")
        E = np.load(f / "emb.npy", mmap_mode="r")
        keep = [(s, i) for s, i in zip(ix.seq_sha1, ix.seq_idx) if s not in lut]
        off = sum(len(p) for p in parts)
        parts.append(np.asarray(E[[i for _, i in keep]], dtype=np.float32))
        lut.update({s: off + j for j, (s, _) in enumerate(keep)})
    return np.concatenate(parts), lut


B.load_emb = load_emb_all  # every caller in round4_cluster_v2 goes through fp_benchmark_rev.load_emb
R4.OUT = P / "results/round4/orfull"

if __name__ == "__main__":
    R4.main()
