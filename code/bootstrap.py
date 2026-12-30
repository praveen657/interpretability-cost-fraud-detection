"""Bootstrap confidence intervals and paired bootstrap tests on the saved test-set scores (Section 4.6).

Usage: python code/bootstrap.py {ulb,paysim}
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from common import RANDOM_STATE, RESULTS_DIR, TOP_K_CUTS

N_BOOTSTRAP = 2000
SCORE_COLS = {"A": "scorecard_score", "B": "gradient_boosting_score", "C": "isolation_forest_score"}
CI_LABELS = {"A": "A_woe_scorecard", "B": "B_gradient_boosting", "C": "C_isolation_forest"}
PAIRED_LABELS = {"A": "A_scorecard", "B": "B_gradient_boosting", "C": "C_isolation_forest"}


def metrics(y, scores, amounts=None):
    out = {"pr_auc": average_precision_score(y, scores)}
    order = np.argsort(-scores)
    y_sorted = y[order]
    total_fraud = y.sum()
    for k in TOP_K_CUTS:
        cut = max(1, int(len(scores) * k))
        flagged = y_sorted[:cut].sum()
        tag = f"top{int(k * 100)}pct"
        if amounts is None:
            out[f"recall_at_{tag}"] = flagged / total_fraud
            continue
        amt_sorted = amounts[order]
        out[f"precision_at_{tag}"] = flagged / cut
        out[f"recall_at_{tag}"] = flagged / total_fraud
        out[f"pct_fraud_dollars_caught_at_{tag}"] = (amt_sorted[:cut][y_sorted[:cut] == 1].sum()
                                                     / amounts[y == 1].sum())
    return out


def confidence_intervals(y, amounts, score_dict):
    rows = []
    for key, scores in score_dict.items():
        rng = np.random.default_rng(RANDOM_STATE)
        point = metrics(y, scores, amounts)
        draws = []
        for _ in range(N_BOOTSTRAP):
            idx = rng.integers(0, len(y), size=len(y))
            if y[idx].sum() > 0:
                draws.append(metrics(y[idx], scores[idx], amounts[idx]))
        draws = pd.DataFrame(draws)
        for metric, value in point.items():
            vals = draws[metric].dropna().values
            rows.append({"model": CI_LABELS[key], "metric": metric, "point_estimate": float(value),
                         "bootstrap_mean": float(np.mean(vals)),
                         "ci_low_2.5pct": float(np.percentile(vals, 2.5)),
                         "ci_high_97.5pct": float(np.percentile(vals, 97.5)),
                         "n_valid_resamples": int(len(vals))})
    return pd.DataFrame(rows)


def paired_tests(y, score_dict):
    """Every resample scores all three models on the same rows, so differences are paired."""
    rng = np.random.default_rng(RANDOM_STATE)
    point = {k: metrics(y, s) for k, s in score_dict.items()}
    draws = {k: [] for k in score_dict}
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(y), size=len(y))
        if y[idx].sum() == 0:
            continue
        for k, s in score_dict.items():
            draws[k].append(metrics(y[idx], s[idx]))
    draws = {k: pd.DataFrame(v) for k, v in draws.items()}
    rows = []
    for metric in draws["A"].columns:
        for a, b in [("A", "B"), ("A", "C"), ("B", "C")]:
            diff = draws[a][metric].values - draws[b][metric].values
            point_diff = point[a][metric] - point[b][metric]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p = 2 * min((diff <= 0).mean() if point_diff >= 0 else (diff >= 0).mean(), 0.5)
            rows.append({"metric": metric, "model_a": PAIRED_LABELS[a], "model_b": PAIRED_LABELS[b],
                         "point_diff_a_minus_b": float(point_diff), "ci_low_2.5pct": float(lo),
                         "ci_high_97.5pct": float(hi), "significant_at_0.05": bool(lo > 0 or hi < 0),
                         "bootstrap_p_value": float(p)})
    return pd.DataFrame(rows)


def main(name):
    out = RESULTS_DIR / name
    df = pd.read_csv(out / "test_set_scores.csv")
    y, amounts = df["Class"].values, df["Amount"].values
    score_dict = {k: df[c].values for k, c in SCORE_COLS.items()}
    ci = confidence_intervals(y, amounts, score_dict)
    ci.to_csv(out / "bootstrap_confidence_intervals.csv", index=False)
    paired = paired_tests(y, score_dict)
    paired.to_csv(out / "paired_significance_tests.csv", index=False)
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
