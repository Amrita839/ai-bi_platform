"""Automatic profiling of an uploaded dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px

from core.theme import style_fig, ACCENT, SEQUENTIAL, DIVERGING


def run_auto_eda(df: pd.DataFrame) -> dict:
    missing = df.isnull().sum()
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": missing.to_dict(),
        "missing_total": int(missing.sum()),
        "missing_pct": (missing / max(len(df), 1) * 100).round(2).to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "numeric_cols": df.select_dtypes(include=[np.number]).columns.tolist(),
    }


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "Column": c,
            "Type": "Numeric" if numeric else ("Date" if _looks_like_date(s) else "Text"),
            "Missing %": round(s.isna().mean() * 100, 1),
            "Unique": int(s.nunique()),
            "Mean": f"{s.mean():,.2f}" if numeric else "—",
            "Min": f"{s.min():,.4g}" if numeric else "—",
            "Max": f"{s.max():,.4g}" if numeric else "—",
            "Top value": "—" if numeric else (str(s.mode().iloc[0]) if not s.mode().empty else "—"),
        })
    return pd.DataFrame(rows)


def _looks_like_date(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s):
        return False
    sample = s.dropna().astype(str).head(50)
    if sample.empty:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() > 0.9


def date_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if _looks_like_date(df[c])]


def get_correlation_fig(df: pd.DataFrame):
    num = df.select_dtypes(include=[np.number])
    num = num.loc[:, num.nunique() > 1]
    if num.shape[1] < 2:
        return None
    corr = num.corr().round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale=DIVERGING,
                    zmin=-1, zmax=1, aspect="auto")
    fig.update_traces(textfont_size=10)
    fig.update_coloraxes(showscale=False)
    return style_fig(fig, height=420)


def get_distribution_fig(df: pd.DataFrame, column: str):
    s = df[column]
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 12:
        fig = px.histogram(df, x=column, nbins=30, color_discrete_sequence=[ACCENT])
        fig.update_traces(marker_line_width=0)
    else:
        counts = s.astype(str).value_counts().head(20).reset_index()
        counts.columns = [column, "Count"]
        fig = px.bar(counts, x=column, y="Count", color_discrete_sequence=[ACCENT])
    fig.update_layout(bargap=0.08)
    return style_fig(fig, height=340)


def get_missing_fig(df: pd.DataFrame):
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values()
    if missing.empty:
        return None
    fig = px.bar(x=missing.values, y=missing.index, orientation="h",
                 labels={"x": "Missing", "y": ""}, color_discrete_sequence=[SEQUENTIAL[-1]])
    return style_fig(fig, height=max(200, 28 * len(missing) + 80))
