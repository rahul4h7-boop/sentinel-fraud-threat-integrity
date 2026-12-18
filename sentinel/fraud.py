"""Fraud transaction detection.

Pipeline
  1. Behavioural features computed **only from each customer's past** (no look-ahead leakage):
     spend vs. personal baseline, velocity, new device / country / merchant type, distance from home.
  2. Three detectors compared on a time-based hold-out (train on the past, test on the future):
       * rules baseline          — what many fraud teams start with
       * Isolation Forest        — unsupervised, needs no labels
       * Gradient boosting       — supervised, tuned with time-series cross-validation
  3. Alert threshold chosen by business cost (missed fraud $ vs. analyst review cost),
     tuned on a validation window, then reported on unseen test data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from .data_gen import HIGH_RISK_MCC

FEATURES = [
    "log_amount", "amount_z_user", "history_len", "secs_since_last", "txn_count_1h",
    "txn_count_24h", "amount_sum_24h_ratio", "is_new_device", "is_new_country", "is_new_mcc",
    "dist_from_home_km", "hour", "is_night", "is_high_risk_mcc", "is_online",
]
REVIEW_COST = 5.0  # $ cost for an analyst to review one alert


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _window_stats(times: np.ndarray, amounts: np.ndarray, window_ns: int):
    """Count and sum of *previous* events within `window_ns` for one customer (sorted times)."""
    start = np.searchsorted(times, times - window_ns, side="left")
    idx = np.arange(len(times))
    csum = np.concatenate([[0.0], np.cumsum(amounts)])
    return idx - start, csum[idx] - csum[start]


def build_features(tx: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    df = tx.merge(users[["user_id", "home_lat", "home_lon"]], on="user_id", how="left")
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    g = df.groupby("user_id", sort=False)

    df["log_amount"] = np.log1p(df["amount"])
    n_prev = g.cumcount()
    df["history_len"] = n_prev
    s1 = g["log_amount"].cumsum() - df["log_amount"]
    s2 = (df["log_amount"] ** 2).groupby(df["user_id"]).cumsum() - df["log_amount"] ** 2
    mean = s1 / n_prev.replace(0, np.nan)
    var = (s2 / n_prev.replace(0, np.nan) - mean ** 2).clip(lower=0)
    df["amount_z_user"] = ((df["log_amount"] - mean) / np.sqrt(var + 0.05)).where(n_prev >= 3, 0.0)

    df["secs_since_last"] = g["timestamp"].diff().dt.total_seconds().fillna(1e7)

    c1, c24, s24 = (np.zeros(len(df)) for _ in range(3))
    times = df["timestamp"].values.astype("int64")
    amts = df["amount"].values
    for _, idx in g.indices.items():
        idx = np.asarray(idx)
        c1[idx], _ = _window_stats(times[idx], amts[idx], 3_600 * 10**9)
        c24[idx], s24[idx] = _window_stats(times[idx], amts[idx], 86_400 * 10**9)
    df["txn_count_1h"], df["txn_count_24h"] = c1, c24
    typical = np.exp(mean.fillna(df["log_amount"])) - 1
    df["amount_sum_24h_ratio"] = (s24 + df["amount"]) / (typical + 1)

    has_hist = n_prev > 0
    df["is_new_device"] = ((df.groupby(["user_id", "device_id"]).cumcount() == 0) & has_hist).astype(int)
    df["is_new_country"] = ((df.groupby(["user_id", "country"]).cumcount() == 0) & has_hist).astype(int)
    df["is_new_mcc"] = ((df.groupby(["user_id", "merchant_category"]).cumcount() == 0) & has_hist).astype(int)
    df["dist_from_home_km"] = haversine_km(df["home_lat"], df["home_lon"], df["lat"], df["lon"])
    df["hour"] = df["timestamp"].dt.hour
    df["is_night"] = df["hour"].between(0, 5).astype(int)
    df["is_high_risk_mcc"] = df["merchant_category"].isin(HIGH_RISK_MCC).astype(int)
    df["is_online"] = (df["channel"] == "online").astype(int)
    return df.sort_values("timestamp").reset_index(drop=True)


def rules_score(df: pd.DataFrame) -> np.ndarray:
    """Classic hand-written fraud rules → 1 if any rule fires."""
    r1 = (df["is_new_device"] == 1) & (df["is_new_country"] == 1)
    r2 = (df["amount_z_user"] > 3) & (df["is_high_risk_mcc"] == 1)
    r3 = df["txn_count_1h"] >= 5
    return (r1 | r2 | r3).astype(float).values


def _threshold_by_cost(y, scores, amounts):
    """Pick the score threshold that minimises missed-fraud $ + review cost."""
    best = (np.inf, 0.5)
    for q in np.linspace(0.90, 0.9995, 200):
        thr = np.quantile(scores, q)
        alert = scores >= thr
        cost = amounts[(y == 1) & ~alert].sum() + REVIEW_COST * alert.sum()
        if cost < best[0]:
            best = (cost, thr)
    return best[1]


def _evaluate(name, y, scores, amounts, threshold, budget=0.01):
    alert = scores >= threshold
    k = max(1, int(len(scores) * budget))
    top = np.argsort(-scores)[:k]
    caught_amt = amounts[(y == 1) & alert].sum()
    total_amt = amounts[y == 1].sum()
    cost = amounts[(y == 1) & ~alert].sum() + REVIEW_COST * alert.sum()
    return {
        "model": name,
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision": float(precision_score(y, alert, zero_division=0)),
        "recall": float(recall_score(y, alert)),
        "f1": float(f1_score(y, alert)),
        "alerts": int(alert.sum()),
        "recall_at_1pct_budget": float(y[top].sum() / max(1, y.sum())),
        "fraud_dollars_caught_pct": float(caught_amt / total_amt) if total_amt else 0.0,
        "net_savings": float(total_amt - cost),
    }


def run(tx: pd.DataFrame, users: pd.DataFrame, test_frac: float = 0.3, seed: int = 0) -> dict:
    df = build_features(tx, users)
    t_cut = df["timestamp"].quantile(1 - test_frac)
    train, test = df[df["timestamp"] < t_cut], df[df["timestamp"] >= t_cut]
    v_cut = train["timestamp"].quantile(0.8)
    fit, val = train[train["timestamp"] < v_cut], train[train["timestamp"] >= v_cut]

    X = lambda d: d[FEATURES].values
    y = lambda d: d["is_fraud"].values
    amt = lambda d: d["amount"].values

    # --- supervised: gradient boosting, tuned with time-series CV ---------- #
    pos_w = (len(fit) - y(fit).sum()) / max(1, y(fit).sum())
    w = np.where(y(fit) == 1, np.sqrt(pos_w), 1.0)
    grid = GridSearchCV(
        HistGradientBoostingClassifier(max_iter=250, random_state=seed),
        {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "l2_regularization": [0.0, 1.0]},
        scoring="average_precision", cv=TimeSeriesSplit(n_splits=3), n_jobs=-1,
    )
    grid.fit(X(fit), y(fit), sample_weight=w)
    gb = grid.best_estimator_

    # --- unsupervised: isolation forest ----------------------------------- #
    iso = IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1).fit(X(fit))

    scorers = {
        "Gradient Boosting": lambda d: gb.predict_proba(X(d))[:, 1],
        "Isolation Forest": lambda d: -iso.score_samples(X(d)),
        "Rules baseline": lambda d: rules_score(d),
    }
    results, curves, test_scores = [], {}, {}
    for name, score in scorers.items():
        sv, st = score(val), score(test)
        thr = 0.5 if name == "Rules baseline" else _threshold_by_cost(y(val), sv, amt(val))
        results.append({**_evaluate(name, y(test), st, amt(test), thr), "threshold": float(thr)})
        p, r, _ = precision_recall_curve(y(test), st)
        step = max(1, len(p) // 400)
        curves[name] = {"precision": p[::step].tolist(), "recall": r[::step].tolist()}
        test_scores[name] = st

    # recall by fraud pattern for the best model
    gb_res = results[0]
    alert = test_scores["Gradient Boosting"] >= gb_res["threshold"]
    by_type = (test.assign(alert=alert)[test["is_fraud"] == 1]
               .groupby("fraud_type")["alert"].agg(["sum", "count"]).reset_index())
    by_type["recall"] = by_type["sum"] / by_type["count"]

    # interpretability: permutation importance on a stratified test sample
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y(test) == 1)
    neg = rng.choice(np.flatnonzero(y(test) == 0), size=min(12000, (y(test) == 0).sum()), replace=False)
    sample = test.iloc[np.concatenate([pos, neg])]
    imp = permutation_importance(gb, X(sample), y(sample), scoring="average_precision",
                                 n_repeats=5, random_state=seed, n_jobs=-1)
    importance = (pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean})
                  .sort_values("importance", ascending=False))

    scored = test.assign(fraud_score=test_scores["Gradient Boosting"], alert=alert)
    top_alerts = (scored[scored["alert"]].sort_values("fraud_score", ascending=False)
                  [["txn_id", "user_id", "timestamp", "amount", "merchant_category", "country",
                    "device_id", "fraud_score", "is_fraud", "fraud_type"]])
    return {
        "metrics": results, "pr_curves": curves, "best_params": grid.best_params_,
        "recall_by_type": by_type.to_dict("records"), "importance": importance.to_dict("records"),
        "top_alerts": top_alerts, "split": {"train_rows": int(len(train)), "test_rows": int(len(test)),
                                            "test_start": str(t_cut), "test_fraud": int(y(test).sum())},
    }
