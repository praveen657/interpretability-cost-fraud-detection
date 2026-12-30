"""Walk-forward comparison of static and periodically refitted models (Sections 4.8 and 5.5).

Usage: python code/refitting.py {ulb,paysim}
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from common import RESULTS_DIR, fit_isolation_forest, fit_woe_bins, load_dataset, score_with_scorecard, select_fields

N_BLOCKS = 5
INITIAL_WINDOW_FRAC = 0.50


def fit_and_score(train, block, spec):
    info = fit_woe_bins(train, spec["numeric"], spec["categorical"])
    included = select_fields(info)
    sc = score_with_scorecard(block, info, included)
    iso = fit_isolation_forest(train, block, spec["model_features"])
    return sc, iso, len(included)


def main(name):
    df, spec = load_dataset(name)
    initial_cut = int(len(df) * INITIAL_WINDOW_FRAC)
    remaining = df.iloc[initial_cut:]
    edges = np.linspace(0, len(remaining), N_BLOCKS + 1).astype(int)
    initial = df.iloc[:initial_cut].copy()

    rows, pooled_scores = [], {k: [] for k in ["sc_static", "sc_periodic", "if_static", "if_periodic"]}
    labels = []
    for b in range(N_BLOCKS):
        block = remaining.iloc[edges[b]:edges[b + 1]].copy()
        sc_s, if_s, _ = fit_and_score(initial, block, spec)
        sc_p, if_p, n_fields = fit_and_score(df.iloc[:initial_cut + edges[b]].copy(), block, spec)
        y = block["Class"]
        for k, s in zip(pooled_scores, [sc_s, sc_p, if_s, if_p]):
            pooled_scores[k].append(s)
        labels.append(y)
        rows.append({"block": b + 1, "n_txns": len(block), "n_fraud": int(y.sum()),
                     "scorecard_static_pr_auc": average_precision_score(y, sc_s),
                     "scorecard_periodic_pr_auc": average_precision_score(y, sc_p),
                     "isolation_forest_static_pr_auc": average_precision_score(y, if_s),
                     "isolation_forest_periodic_pr_auc": average_precision_score(y, if_p),
                     "n_fields_periodic_fit": n_fields})
        print(rows[-1])

    y_all = pd.concat(labels)
    pooled = {
        "scorecard_static_pooled_pr_auc": average_precision_score(y_all, pd.concat(pooled_scores["sc_static"])),
        "scorecard_periodic_pooled_pr_auc": average_precision_score(y_all, pd.concat(pooled_scores["sc_periodic"])),
        "isolation_forest_static_pooled_pr_auc": average_precision_score(y_all, pd.concat(pooled_scores["if_static"])),
        "isolation_forest_periodic_pooled_pr_auc": average_precision_score(y_all, pd.concat(pooled_scores["if_periodic"])),
        "n_pooled_txns": len(y_all), "n_pooled_fraud": int(y_all.sum()),
    }
    out = RESULTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "periodic_refitting_by_block.csv", index=False)
    (out / "periodic_refitting_pooled.json").write_text(json.dumps(pooled, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
