"""AI executive summary + PDF / Excel export (returned as bytes for download)."""
from __future__ import annotations

import io
import re
from datetime import datetime

import numpy as np
import pandas as pd
from fpdf import FPDF

from core.llm import LLMNotConfigured, friendly_error, generate

PROMPT = """You are a senior business analyst. Write a short executive summary of this dataset
for a business audience.

Rows: {rows}   Columns: {cols}
Column overview:
{profile}

Numeric summary:
{describe}

{extra}

Write three short sections with these exact headings:
## Overview
## Key findings
## Recommendations
Use plain language, cite specific numbers, use short bullet points under the last two headings.
Do not invent data that is not shown above."""


def _profile(df: pd.DataFrame) -> str:
    out = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            out.append(f"- {c}: numeric, mean {s.mean():.2f}, missing {s.isna().sum()}")
        else:
            top = s.astype(str).value_counts().head(4)
            out.append(f"- {c}: text, {s.nunique()} unique, top: " + ", ".join(f"{k} ({v})" for k, v in top.items()))
    return "\n".join(out[:40])


def fallback_summary(df: pd.DataFrame) -> str:
    num = df.select_dtypes(include=[np.number])
    lines = ["## Overview",
             f"The dataset has {len(df):,} rows and {df.shape[1]} columns "
             f"({num.shape[1]} numeric). {int(df.isna().sum().sum()):,} values are missing and "
             f"{int(df.duplicated().sum())} rows are duplicates.",
             "", "## Key findings"]
    for c in num.columns[:6]:
        lines.append(f"- **{c}** averages {num[c].mean():,.2f} (min {num[c].min():,.2f}, max {num[c].max():,.2f}).")
    if num.shape[1] >= 2:
        corr = num.corr().abs().where(~np.eye(num.shape[1], dtype=bool)).stack()
        if not corr.empty:
            (a, b), v = corr.idxmax(), corr.max()
            lines.append(f"- Strongest relationship: **{a}** and **{b}** (|r| = {v:.2f}).")
    lines += ["", "## Recommendations",
              "- Add a Gemini API key to get a written narrative with business recommendations."]
    return "\n".join(lines)


def generate_summary(df: pd.DataFrame, extra_context: str = "") -> tuple[str, bool]:
    """Returns (markdown, used_ai)."""
    try:
        text = generate(PROMPT.format(rows=len(df), cols=df.shape[1], profile=_profile(df),
                                      describe=df.describe().round(2).to_string(),
                                      extra=extra_context), temperature=0.4)
        return text, True
    except LLMNotConfigured:
        return fallback_summary(df), False
    except Exception as e:
        return fallback_summary(df) + f"\n\n_AI summary unavailable: {friendly_error(e)}_", False


def _latin(s: str) -> str:
    s = s.replace("—", "-").replace("–", "-").replace("’", "'").replace("“", '"').replace("”", '"')
    return s.encode("latin-1", "replace").decode("latin-1")


def build_pdf(markdown: str, title: str, dataset_name: str) -> bytes:
    pdf = FPDF()
    pdf.set_margins(20, 20, 20)
    pdf.add_page()
    pdf.set_text_color(118, 113, 106)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, _latin(f"{dataset_name}  |  {datetime.now():%d %b %Y}").upper(), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(28, 27, 25)
    pdf.set_font("Times", "", 24)
    pdf.cell(0, 14, _latin(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(230, 227, 222)
    pdf.line(20, pdf.get_y() + 2, 190, pdf.get_y() + 2)
    pdf.ln(8)

    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            pdf.ln(2)
            continue
        if line.startswith("#"):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(0, 7, _latin(line.lstrip("# ")), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
            continue
        bullet = line.startswith(("- ", "* "))
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", line[2:] if bullet else line).replace("_", "")
        pdf.set_font("Helvetica", "", 10.5)
        if bullet:
            pdf.set_x(24)
            pdf.multi_cell(0, 6, _latin("-  " + text), new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.multi_cell(0, 6, _latin(text), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def build_excel(df: pd.DataFrame, summary: str) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"Summary": summary.splitlines()}).to_excel(xw, sheet_name="Summary", index=False)
        df.to_excel(xw, sheet_name="Data", index=False)
        df.describe(include="all").T.to_excel(xw, sheet_name="Statistics")
    return buf.getvalue()
