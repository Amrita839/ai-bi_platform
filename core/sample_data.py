"""Generates the 600-row demo customer dataset (deterministic, no file needed)."""
import numpy as np
import pandas as pd


def make_sample(n: int = 600, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    join = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
    region = rng.choice(["North", "South", "East", "West"], n, p=[.3, .25, .25, .2])
    plan = rng.choice(["Basic", "Standard", "Premium"], n, p=[.45, .35, .2])
    base = {"Basic": 399, "Standard": 799, "Premium": 1499}
    monthly = np.array([base[p] for p in plan]) * rng.normal(1, .12, n)
    age = rng.integers(19, 65, n)
    gender = rng.choice(["M", "F"], n)
    tenure = np.maximum(1, ((pd.Timestamp("2025-12-01") - join).days / 30).astype(int))
    products = rng.integers(1, 6, n)
    last_purchase = rng.integers(1, 240, n)
    calls = rng.poisson(1.6, n)
    logit = (-1.2 + 0.012 * last_purchase + 0.45 * calls - 0.06 * tenure
             - 0.35 * products + 0.4 * (plan == "Basic"))
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({
        "CustomerID": [f"C{i:04d}" for i in range(1, n + 1)],
        "JoinDate": join.strftime("%Y-%m-%d"), "Region": region, "Plan": plan,
        "Age": age, "Gender": gender, "Tenure": tenure,
        "MonthlyCharges": monthly.round(0).astype(int),
        "TotalCharges": (monthly * tenure).round(0).astype(int),
        "NumProducts": products, "LastPurchaseDays": last_purchase,
        "SupportCalls": calls, "Churned": churn,
    })
    return df.sort_values("JoinDate").reset_index(drop=True)
