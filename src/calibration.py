"""Calibration and precision-recall of the held-out-gene classifiers.

Inputs (per-record predictions written by the main analyses):
  results/fp_benchmark/predictions_[A-D].csv.gz   FusionPath-style labels, ten held-out-gene assignments (record level)
  results/audit/physfp_predictions.csv.gz  physicochemical baseline on the same assignments
  results/v2_benchmark/main/predictions.csv.gz    gene-role-free labels, eleven held-out-gene assignments (pair level)
For each model and gene assignment: Brier score, Brier skill against the test-set prevalence, expected calibration error
(10 equal-frequency bins), calibration intercept (logistic recalibration with the logit score as offset) and slope
(logistic regression of the label on the logit score), mean predicted probability, observed prevalence and AUPRC.
FusionPath-style models were fitted with class-balanced weights, so their probabilities are expected to exceed the
prevalence; the recalibration slope is unaffected by that shift. Models whose scores are not probabilities
(homology bit scores) are skipped. Summaries are means (min-max) over assignments.
Usage: python calibration.py <predictions_dir> <out_dir>
       (predictions_dir holds the input files flattened as fp_benchmark_predictions_A.csv.gz, ..., v2_benchmark_main_predictions.csv.gz)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ece(y, p, bins=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    d = pd.DataFrame({"y": y, "p": p, "b": q})
    g = d.groupby("b").agg(n=("y", "size"), y=("y", "mean"), p=("p", "mean"))
    return float((g.n * (g.y - g.p).abs()).sum() / g.n.sum())


def _newton(X, y, offset, iters=50):
    """Unpenalised logistic regression by Newton-Raphson (returns NaN if it does not converge)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ b + offset)))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None])
        try:
            step = np.linalg.solve(H, X.T @ (y - mu))
        except np.linalg.LinAlgError:
            return np.full(X.shape[1], np.nan)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            return b
    return np.full(X.shape[1], np.nan)


def calib(y, p):
    y, p = np.asarray(y, int), np.asarray(p, float)
    lp = logit(p)
    one = np.ones((len(y), 1))
    slope = _newton(np.column_stack([one, lp]), y, 0.0)[1] if np.ptp(lp) > 0 else np.nan
    intercept = _newton(one, y, lp)[0]
    prev = y.mean()
    b = brier_score_loss(y, p)
    return {"n": len(y), "positives": int(y.sum()), "prevalence": prev, "mean_predicted": p.mean(), "brier": b,
            "brier_skill": 1 - b / (prev * (1 - prev)), "ece": ece(y, p), "cal_intercept": intercept,
            "cal_slope": slope, "auprc": average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan}


def summarise(per, keys):
    num = [c for c in per.columns if c not in keys + ["assignment"]]
    g = per.groupby(keys)[num]
    out = g.mean().add_suffix("_mean").join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max"))
    out["assignments"] = per.groupby(keys).size()
    return out.reset_index()


def main(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fp = pd.concat([pd.read_csv(src / f"fp_benchmark_predictions_{x}.csv.gz") for x in "ABCD"]
                   + [pd.read_csv(src / "audit_physfp_predictions.csv.gz")], ignore_index=True)
    fp = fp[fp.split.str.startswith("genes_held_out")]
    rows = []
    for (m, s), q in fp.groupby(["model", "split"]):
        if q.score.min() < 0 or q.score.max() > 1:  # similarity scores (homology) are not probabilities
            continue
        rows.append({"labels": "FusionPath-style", "model": m, "assignment": s, **calib(q.label, q.score)})
    v2 = pd.read_csv(src / "v2_benchmark_main_predictions.csv.gz")
    v2 = v2[v2.subset == "AB_all"]
    for (m, s), q in v2.groupby(["model", "seed"]):
        rows.append({"labels": "gene-role-free", "model": m, "assignment": int(s), **calib(q.label, q.p)})
    per = pd.DataFrame(rows)
    per.to_csv(out / "calibration_per_assignment.csv", index=False)
    S = summarise(per, ["labels", "model"])
    S.to_csv(out / "calibration_summary.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["labels", "model", "assignments", "prevalence_mean", "mean_predicted_mean", "brier_mean", "brier_skill_mean",
            "ece_mean", "cal_intercept_mean", "cal_slope_mean", "cal_slope_min", "cal_slope_max", "auprc_mean"]
    print(S[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
