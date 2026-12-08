"""Round-7 review (Major 2, E1): evidence tiers for the triage candidates from the gene-role-free evidence table.
established driver   designated driver with CIViC A-C or ChimerKB evidence for the pair (tier1)
likely driver        designated driver without such evidence
likely passenger     non-driver candidate of the same tumour without cancer evidence (not CIViC A-C, ChimerKB or Mitelman)
uncertain            non-driver candidate with some cancer evidence
Writes results/round7/triage_tiers.csv (tumor_id, pair, tier) for both cohorts."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f2p_root import F2P_CACHE, F2P_ROOT, MMSEQS  # noqa: E402,F401

P = F2P_ROOT
from build_labels_v2 import norm
e = pd.read_csv(P / "data/labels_v2/pair_evidence_strict.csv", low_memory=False).set_index("pair")
rows = []
for f, coh in (("triage_scores.csv.gz", "OpenPBTA"), ("cicero_scores.csv.gz", "CICERO")):
    s = pd.read_csv(P / "results/round5" / f, low_memory=False)
    for r in s.itertuples():
        pair = f"{norm(str(r.hgene))}::{norm(str(r.tgene))}"
        ev = e.loc[pair] if pair in e.index else None
        tier1 = bool(ev is not None and bool(ev.tier1))
        cancer = bool(ev is not None and (bool(ev.tier1) or (ev.get("mitelman_cases", 0) or 0) > 0 or bool(ev.get("cancer_any", False))))
        if r.is_driver:
            tier = "established driver" if tier1 else "likely driver"
        else:
            tier = "uncertain" if cancer else "likely passenger"
        rows.append({"cohort": coh, "tumor_id": r.tumor_id, "pair": r.pair, "is_driver": r.is_driver, "tier": tier})
out = pd.DataFrame(rows); out.to_csv(P / "results/round7/triage_tiers.csv", index=False)
print(out.groupby(["cohort", "tier"]).size().unstack(fill_value=0).to_string())
