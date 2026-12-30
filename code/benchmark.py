"""Chronological holdout, cost sweep, rank agreement and random 5-fold CV (Sections 4.2-4.8, 5.1-5.4, 5.6).

Usage: python code/benchmark.py {ulb,paysim}
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from common import (RANDOM_STATE, RESULTS_DIR, build_scorecard, chronological_split, cost_sensitivity_sweep,
                    evaluate_model, fit_gradient_boosting, fit_isolation_forest, load_dataset, rank_agreement)

MODELS = ["A_woe_scorecard", "B_gradient_boosting", "C_isolation_forest"]


def fit_all(train, test, spec):
    table, included, sc = build_scorecard(train, test, spec)
    gb = fit_gradient_boosting(train, test, spec["model_features"])
    iso = fit_isolation_forest(train, test, spec["model_features"])
    return table, included, sc, gb, iso


def cross_validated_pr_auc(df, spec, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    folds = {"scorecard": [], "gradient_boosting": [], "isolation_forest": []}
    for i, (tr_idx, te_idx) in enumerate(skf.split(df, df["Class"])):
        tr, te = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
        _, _, *scores = fit_all(tr, te, spec)
        for key, s in zip(folds, scores):
            folds[key].append(average_precision_score(te["Class"], s))
        print(f"  fold {i + 1}/{n_splits} done")
    return {m: {"mean_pr_auc": float(np.mean(v)), "std_pr_auc": float(np.std(v)), "folds": v}
            for m, v in folds.items()}


def main(name):
    out = RESULTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    df, spec = load_dataset(name)
    train, test = chronological_split(name, df)
    print(f"{name}: train {len(train):,} ({train['Class'].sum()} fraud), test {len(test):,} ({test['Class'].sum()} fraud)")

    table, included, *scores = fit_all(train, test, spec)
    print(f"  {len(included)} of {len(table)} fields kept: {included}")
    y, amount = test["Class"], test[spec["amount"]]

    holdout = pd.DataFrame([evaluate_model(m, y, s, amount) for m, s in zip(MODELS, scores)])
    sweep = pd.concat([cost_sensitivity_sweep(y, s, amount).assign(model=m) for m, s in zip(MODELS, scores)],
                      ignore_index=True)
    agreement = rank_agreement(scores[0], scores[2], y)
    print(holdout.to_string(index=False))

    print("Random 5-fold cross-validation...")
    cv = cross_validated_pr_auc(df, spec)

    table.to_csv(out / "field_scorecard_iv.csv", index=False)
    holdout.to_csv(out / "holdout_evaluation.csv", index=False)
    sweep.to_csv(out / "cost_sensitivity_sweep.csv", index=False)
    test_scores = pd.DataFrame({"Class": y, "Amount": amount, "scorecard_score": scores[0],
                                "gradient_boosting_score": scores[1], "isolation_forest_score": scores[2]})
    test_scores.to_csv(out / "test_set_scores.csv", index=False)
    (out / "rank_agreement.json").write_text(json.dumps(agreement, indent=2))
    (out / "cv_pr_auc.json").write_text(json.dumps(cv, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
