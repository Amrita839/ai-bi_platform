"""Churn prediction with honest, out-of-fold evaluation.

Fixes vs. the old version:
- did not copy the dataframe, so churn_probability / churn_risk were written back
  into the user's data and leaked into the next run as features
- returned a hard-coded AUC of 0.90 when the test split had one class
- ignored all text columns (Plan, Region, ...)
- crashed on Yes/No style targets and on tiny datasets (stratify error)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

POSITIVE_LABELS = {"1", "yes", "y", "true", "churned", "churn", "left", "exited"}


def binary_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if df[c].dropna().nunique() == 2]
    # put obvious names first
    return sorted(cols, key=lambda c: 0 if "churn" in c.lower() or "exit" in c.lower() else 1)


def _encode_target(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
        vals = sorted(s.dropna().unique())
        return (s == vals[-1]).astype(int)
    low = s.astype(str).str.strip().str.lower()
    if low.isin(POSITIVE_LABELS).any():
        return low.isin(POSITIVE_LABELS).astype(int)
    vals = sorted(low.dropna().unique())
    return (low == vals[-1]).astype(int)


def _id_like(df: pd.DataFrame) -> list[str]:
    n = len(df)
    return [c for c in df.columns
            if (not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 0.5 * n)
            or c.lower() in ("id", "customerid", "customer_id", "user_id")]


def run_churn_prediction(df: pd.DataFrame, target_col: str) -> dict:
    if target_col not in df.columns:
        return {"success": False, "error": f"Column '{target_col}' not found."}

    data = df.dropna(subset=[target_col]).copy()
    y = _encode_target(data[target_col])
    if y.nunique() < 2:
        return {"success": False, "error": "The churn column needs both churned and retained customers."}

    id_cols = _id_like(data)
    feature_df = data.drop(columns=[target_col] + id_cols)
    feature_df = feature_df.drop(columns=[c for c in feature_df.columns if feature_df[c].nunique() <= 1])
    cat_cols = [c for c in feature_df.columns if not pd.api.types.is_numeric_dtype(feature_df[c])
                and feature_df[c].nunique() <= 30]
    num_cols = [c for c in feature_df.columns if pd.api.types.is_numeric_dtype(feature_df[c])]
    X = pd.concat([feature_df[num_cols].fillna(feature_df[num_cols].median()),
                   pd.get_dummies(feature_df[cat_cols].astype(str), prefix_sep=" = ", dtype=int)], axis=1)
    if X.shape[1] == 0:
        return {"success": False, "error": "No usable feature columns found."}

    minority = int(y.value_counts().min())
    folds = min(5, minority)
    if folds < 2:
        return {"success": False, "error": "Need at least 2 examples of each class to evaluate the model."}

    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    model = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.9,
                          colsample_bytree=0.9, scale_pos_weight=pos_weight,
                          eval_metric="logloss", random_state=42)

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (oof >= 0.5).astype(int)

    model.fit(X, y)
    importance = (pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_})
                  .sort_values("Importance", ascending=False).head(10))

    scored = data.copy()
    scored["Churn probability"] = oof.round(3)
    scored["Risk"] = pd.cut(oof, [-0.01, 0.4, 0.7, 1.0], labels=["Low", "Medium", "High"]).astype(str)
    scored = scored.sort_values("Churn probability", ascending=False)

    return {
        "success": True,
        "target": target_col,
        "folds": folds,
        "accuracy": round(accuracy_score(y, pred), 3),
        "auc_roc": round(roc_auc_score(y, oof), 3),
        "precision": round(precision_score(y, pred, zero_division=0), 3),
        "recall": round(recall_score(y, pred, zero_division=0), 3),
        "churn_rate": round(float(y.mean()) * 100, 1),
        "high_risk_count": int((scored["Risk"] == "High").sum()),
        "total": len(scored),
        "importance": importance,
        "scored": scored,
        "id_cols": id_cols,
    }
