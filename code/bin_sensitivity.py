"""Scorecard PR-AUC on the chronological test set for 5, 10, 20 and 50 bins (Section 5.7)."""
import pandas as pd
from sklearn.metrics import average_precision_score

from common import RESULTS_DIR, build_scorecard, chronological_split, load_dataset

if __name__ == "__main__":
    for name in ("ulb", "paysim"):
        df, spec = load_dataset(name)
        train, test = chronological_split(name, df)
        rows = [{"n_bins": n, "pr_auc": average_precision_score(test["Class"], build_scorecard(train, test, spec, n)[2])}
                for n in (5, 10, 20, 50)]
        out = pd.DataFrame(rows)
        out.to_csv(RESULTS_DIR / name / "bin_count_sensitivity.csv", index=False)
        print(name, out, sep="\n")
