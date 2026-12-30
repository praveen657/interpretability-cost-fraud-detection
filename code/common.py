"""Shared models, metrics and data loading for both datasets."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

RANDOM_STATE = 42
N_BINS = 10
IV_THRESHOLD = 0.02
TOP_K_CUTS = (0.01, 0.05, 0.10)
ADMIN_COST = 10.0
COST_SENSITIVITY_VALUES = [2.0, 5.0, 10.0, 25.0, 50.0]

PAYSIM_SAMPLE_SIZE = 800_000
PAYSIM_NUMERIC = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                  "errorBalanceOrig", "errorBalanceDest", "step"]
PAYSIM_CATEGORICAL = ["type", "isFlaggedFraud"]


def load_dataset(name):
    """Return the time-sorted data frame (target column `Class`) and its field specification."""
    if name == "ulb":
        df = pd.read_parquet(DATA_DIR / "creditcard.parquet")
        df["Class"] = df["Class"].astype(int)
        df = df.sort_values("Time", kind="stable").reset_index(drop=True)
        fields = [c for c in df.columns if c != "Class"]
        return df, {"numeric": fields, "categorical": [], "model_features": fields, "amount": "Amount"}
    if name == "paysim":
        df = pd.read_parquet(DATA_DIR / "paysim.parquet")
        df["isFraud"] = df["isFraud"].astype(int)
        df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
        df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
        rng = np.random.default_rng(RANDOM_STATE)
        fraud = df[df["isFraud"] == 1]
        legit_idx = rng.choice(df.index[df["isFraud"] == 0], size=PAYSIM_SAMPLE_SIZE - len(fraud),
                               replace=False)
        df = pd.concat([fraud, df.loc[legit_idx]]).sort_values("step", kind="stable").reset_index(drop=True)
        df = df.rename(columns={"isFraud": "Class"})
        df["type_code"] = df["type"].astype("category").cat.codes
        model_features = [c for c in PAYSIM_NUMERIC if c != "step"] + ["type_code"]
        return df, {"numeric": PAYSIM_NUMERIC, "categorical": PAYSIM_CATEGORICAL,
                    "model_features": model_features, "amount": "amount"}
    raise ValueError(f"unknown dataset: {name}")


def chronological_split(name, df, train_frac=0.70):
    if name == "ulb":
        cut = int(len(df) * train_frac)
        return df.iloc[:cut].copy(), df.iloc[cut:].copy()
    cut_step = df["step"].quantile(train_frac)
    return df[df["step"] <= cut_step].copy(), df[df["step"] > cut_step].copy()


def _woe_iv(bins, y, total_fraud, total_legit):
    counts = pd.DataFrame({"bin": bins, "y": y}).groupby("bin", observed=True)["y"].agg(["sum", "count"])
    n = len(counts)
    p = (counts["sum"] + 0.5) / (total_fraud + 0.5 * n)
    q = (counts["count"] - counts["sum"] + 0.5) / (total_legit + 0.5 * n)
    woe = np.log(p / q)
    return woe, float(((p - q) * woe).sum())


def fit_woe_bins(train, numeric_fields, categorical_fields, target_col="Class", n_bins=N_BINS):
    total_fraud = train[target_col].sum()
    total_legit = (train[target_col] == 0).sum()
    field_info = {}
    for col in numeric_fields:
        try:
            binned, edges = pd.qcut(train[col], q=n_bins, duplicates="drop", retbins=True)
        except ValueError:
            continue
        woe, iv = _woe_iv(binned, train[target_col], total_fraud, total_legit)
        woe = woe.reindex(binned.cat.categories).fillna(0.0)
        field_info[col] = {"type": "numeric", "edges": edges, "woe_by_bin": woe.to_dict(),
                           "information_value": iv}
    for col in categorical_fields:
        woe, iv = _woe_iv(train[col].astype(str), train[target_col], total_fraud, total_legit)
        field_info[col] = {"type": "categorical", "woe_by_bin": woe.to_dict(), "information_value": iv}
    return field_info


def iv_table(field_info):
    return pd.DataFrame([
        {"field": col, "type": info["type"], "information_value": info["information_value"]}
        for col, info in field_info.items()
    ]).sort_values("information_value", ascending=False).reset_index(drop=True)


def select_fields(field_info, iv_threshold=IV_THRESHOLD):
    table = iv_table(field_info)
    return table.loc[table["information_value"] >= iv_threshold, "field"].tolist()


def score_with_scorecard(df, field_info, included_fields, woe_scale=20):
    score = pd.Series(0.0, index=df.index)
    for col in included_fields:
        info = field_info[col]
        if info["type"] == "numeric":
            # Bins are matched by position; values outside the training range fall in the outer bins.
            woe = np.array(list(info["woe_by_bin"].values()), dtype=float)
            pos = np.searchsorted(info["edges"][1:-1], df[col].to_numpy(), side="left")
            points = pd.Series(woe[pos] * woe_scale, index=df.index)
        else:
            points = df[col].astype(str).map(info["woe_by_bin"]).astype(float).fillna(0.0) * woe_scale
        score = score + points
    return score


def build_scorecard(train, test, spec, n_bins=N_BINS):
    field_info = fit_woe_bins(train, spec["numeric"], spec["categorical"], n_bins=n_bins)
    included = select_fields(field_info)
    return iv_table(field_info), included, score_with_scorecard(test, field_info, included)


def fit_gradient_boosting(train, test, feature_cols, target_col="Class"):
    pos = train[target_col].sum()
    neg = (train[target_col] == 0).sum()
    sample_weight = train[target_col].map({0: 1.0, 1: neg / pos}).values
    model = HistGradientBoostingClassifier(max_iter=300, max_depth=4, learning_rate=0.05,
                                           random_state=RANDOM_STATE)
    model.fit(train[feature_cols], train[target_col], sample_weight=sample_weight)
    return pd.Series(model.predict_proba(test[feature_cols])[:, 1], index=test.index)


def fit_isolation_forest(train, test, feature_cols):
    model = IsolationForest(n_estimators=200, contamination="auto", random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(train[feature_cols])
    return pd.Series(-model.score_samples(test[feature_cols]), index=test.index)


def evaluate_model(name, y_true, scores, amounts, admin_cost=ADMIN_COST):
    y, s, amt = np.asarray(y_true), np.asarray(scores), np.asarray(amounts)
    results = {"model": name, "pr_auc": float(average_precision_score(y, s)),
               "roc_auc": float(roc_auc_score(y, s))}
    order = np.argsort(-s)
    y_sorted, amt_sorted = y[order], amt[order]
    total_fraud, total_fraud_amount = y.sum(), amt[y == 1].sum()
    for k in TOP_K_CUTS:
        cut = max(1, int(len(s) * k))
        flagged = y_sorted[:cut].sum()
        caught = amt_sorted[:cut][y_sorted[:cut] == 1].sum()
        missed = amt_sorted[cut:][y_sorted[cut:] == 1].sum()
        tag = f"top{int(k * 100)}pct"
        results[f"precision_at_{tag}"] = float(flagged / cut)
        results[f"recall_at_{tag}"] = float(flagged / total_fraud)
        results[f"pct_fraud_dollars_caught_at_{tag}"] = float(caught / total_fraud_amount)
        results[f"bahnsen_cost_at_{tag}_usd"] = float(admin_cost * cut + missed)
    return results


def cost_sensitivity_sweep(y_true, scores, amounts, top_k=0.10, admin_costs=COST_SENSITIVITY_VALUES):
    """Bahnsen et al. (2013) cost: admin cost per reviewed transaction plus the amount of each missed fraud."""
    order = np.argsort(-np.asarray(scores))
    y, amt = np.asarray(y_true)[order], np.asarray(amounts)[order]
    cut = max(1, int(len(y) * top_k))
    missed = amt[cut:][y[cut:] == 1].sum()
    return pd.DataFrame([{"admin_cost_usd": ca, "top_k": top_k, "total_cost_usd": ca * cut + missed}
                         for ca in admin_costs])


def rank_agreement(scorecard_scores, iforest_scores, y_true, top_k=0.10):
    rho, pval = spearmanr(scorecard_scores, iforest_scores)
    cut = max(1, int(len(scorecard_scores) * top_k))
    sc_top = set(scorecard_scores.sort_values(ascending=False).index[:cut])
    if_top = set(iforest_scores.sort_values(ascending=False).index[:cut])
    fraud = set(y_true[y_true == 1].index)
    tag = f"top{int(top_k * 100)}pct"
    return {
        "spearman_rho": float(rho), "spearman_pval": float(pval),
        f"jaccard_{tag}": len(sc_top & if_top) / len(sc_top | if_top),
        f"scorecard_recall_{tag}": len(sc_top & fraud) / len(fraud),
        f"isolation_forest_recall_{tag}": len(if_top & fraud) / len(fraud),
        f"both_agree_recall_{tag}": len(sc_top & if_top & fraud) / len(fraud),
    }
