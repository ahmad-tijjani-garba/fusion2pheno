"""Figure 2B data: embedding map of the gene-role-free sequences. CPU only; writes results/checks_baselines/fig2_embedding_map.csv.

ESM-2 650M mean embeddings of every gene-role-free sequence (train_v2.load), PCA to 50 dimensions, then t-SNE
(perplexity 30, PCA initialisation, random_state 0); also the first two principal components.
"""
from f2p_root import F2P_ROOT  # paths: see src/f2p_root.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

P = F2P_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = P / "results/checks_baselines"

import train_v2 as T  # noqa: E402
import train_v2_checks as Ck  # noqa: E402
s, emb = T.load()
s = s.join(Ck.provenance(s, s), on=["pair", "sha1"])
X = PCA(n_components=50, random_state=0).fit_transform(emb["esm2"])
pc = PCA(n_components=2, random_state=0).fit(emb["esm2"])
xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X)
m = pd.DataFrame({"pair": s.pair, "sha1": s.sha1, "label": s.label, "readthrough": s.rt, "inter": s.inter,
                  "origin": np.where(s.A_pipeline == 1, "our translation", "database"), "length": s.length,
                  "tsne_1": xy[:, 0], "tsne_2": xy[:, 1], "pc_1": pc.transform(emb["esm2"])[:, 0],
                  "pc_2": pc.transform(emb["esm2"])[:, 1]})
m.to_csv(OUT / "fig2_embedding_map.csv", index=False)
print(f"map: {len(m):,} sequences; PCA variance explained {pc.explained_variance_ratio_.round(3)}")
print(m.groupby(["origin", "label"]).size())
