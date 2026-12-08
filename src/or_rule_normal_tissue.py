"""OR reading of FusionPath's criteria with the benign normal-tissue rule applied case-insensitively.

or_rule_full.py relabelled every 'Uncertain' record as pathogenic, including 1,489 normal-tissue ('Non-Cancer')
records that the released code leaves uncertain only because its benign rule compares an upper-cased status with
'Non-Cancer'. Here a record is benign if the released code labels it benign or its tissue is Non-Cancer (any case),
and pathogenic otherwise (the OR reading). Every record embedded (<tag>, <tag>_v2new, <tag>_or).
Usage: python or_rule_normal_tissue.py orrule --splits ... --run-name x | orboot | panel --labelset or_rule
Outputs: results/checks_triage/orfix/
"""
from f2p_root import F2P_ROOT  # paths: see src/f2p_root.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp_benchmark_rev as B  # noqa: E402
import baselines_extended as BX  # noqa: E402
import or_rule_full as RF  # noqa: E402  (sets B.load_emb to read every embedding folder)
from build_labels_v2 import norm  # noqa: E402


def load_or_fixed():
    d = pd.read_csv(BX.MERGED, low_memory=False,
                    usecols=["hgene", "tgene", "hgene_role", "tgene_role", "aa_seq", "cancer_label", "cancer"])
    d["row_id"] = np.arange(len(d))
    d = d.set_index("row_id")
    d = d[d.cancer_label.isin(["Benign", "Pathogenic", "Uncertain"]) & d.aa_seq.notna()].copy()
    normal = d.cancer.astype(str).str.upper().eq("NON-CANCER")
    d["label"] = ((d.cancer_label != "Benign") & ~normal).astype(int)
    d = d.drop(columns="cancer")
    d["raw_h"] = d.hgene.fillna("?").astype(str).str.upper()
    d["raw_t"] = d.tgene.fillna("?").astype(str).str.upper()
    d["hgene"], d["tgene"] = d.raw_h.map(norm), d.raw_t.map(norm)
    d["pair"] = d.hgene + "::" + d.tgene
    d["seq"] = d.aa_seq.map(B.seq_norm)
    d["sha1"] = d.seq.map(B.sha)
    clingen, civic = B.annotation_sets()
    clingen, civic = {norm(g) for g in clingen}, {norm(g) for g in civic}
    for side, g, r in [("h", "hgene", "hgene_role"), ("t", "tgene", "tgene_role")]:
        role = d[r].fillna("").astype(str).str.upper()
        d[f"{side}_onc"] = role.str.contains("ONCOGENE").astype(int)
        d[f"{side}_tsg"] = role.str.contains("TSG").astype(int)
        d[f"{side}_clingen"] = d[g].isin(clingen).astype(int)
        d[f"{side}_civic"] = d[g].isin(civic).astype(int)
    return d


BX.load_or = load_or_fixed
BX.OUT = P / "results/checks_triage/orfix"

if __name__ == "__main__":
    BX.main()
