"""Sequence-only physicochemical and intrinsic-disorder features (round-7 review, Major 6 and E8).

For each protein: log10 length; GRAVY (Kyte-Doolittle mean hydropathy); net charge per residue (K+R-D-E)/L; fraction of
charged (DEKR), aromatic (FWY), disorder-promoting (ARGQSPEK; Dunker et al. 2001) and P/G/S/Q residues; mean TOP-IDP
disorder propensity (Campen et al. 2008); fraction of residues whose 21-residue window has mean TOP-IDP >= 0.2 (a simple
disorder-propensity heuristic, not a trained disorder predictor); and fraction of residues in low-complexity 12-residue
windows (Shannon entropy < 2.2 bits). No external tool or download is needed.
"""
import math

import numpy as np

KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8,
          P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
TOPIDP = dict(W=-0.884, F=-0.697, Y=-0.510, I=-0.486, M=-0.397, L=-0.326, V=-0.121, N=0.007, C=0.02, T=0.059, A=0.06,
              G=0.166, R=0.180, D=0.192, H=0.303, Q=0.318, K=0.586, S=0.341, E=0.736, P=0.987)
NAMES = ["log_len", "gravy", "net_charge", "frac_charged", "frac_aromatic", "frac_disorder_promoting", "frac_PGSQ",
         "mean_topidp", "frac_topidp_window", "frac_low_complexity"]


def _window_mean(v, w):
    if len(v) < w:
        return np.array([v.mean()]) if len(v) else np.array([0.0])
    c = np.cumsum(np.r_[0, v])
    return (c[w:] - c[:-w]) / w


def features(seq):
    s = "".join(ch for ch in str(seq).upper() if ch in KD)
    L = max(len(s), 1)
    cnt = {a: s.count(a) for a in KD}
    top = np.array([TOPIDP[ch] for ch in s]) if s else np.zeros(1)
    wm = _window_mean(top, 21)
    lc = 0
    if len(s) >= 12:
        flags = np.zeros(len(s), bool)
        for i in range(len(s) - 11):
            win = s[i:i + 12]
            ent = -sum((win.count(a) / 12) * math.log2(win.count(a) / 12) for a in set(win))
            if ent < 2.2:
                flags[i:i + 12] = True
        lc = flags.mean()
    return [math.log10(L), sum(KD[ch] for ch in s) / L, (cnt["K"] + cnt["R"] - cnt["D"] - cnt["E"]) / L,
            sum(cnt[a] for a in "DEKR") / L, sum(cnt[a] for a in "FWY") / L, sum(cnt[a] for a in "ARGQSPEK") / L,
            sum(cnt[a] for a in "PGSQ") / L, float(top.mean()), float((wm >= 0.2).mean()), float(lc)]


def matrix(seqs):
    return np.array([features(x) for x in seqs], dtype=np.float32)
