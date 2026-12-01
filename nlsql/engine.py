"""Natural language -> SQL -> results, on the uploaded dataframe."""
from __future__ import annotations

import re
import sqlite3

import pandas as pd

from core.llm import LLMNotConfigured, friendly_error, generate

TABLE = "uploaded_data"


# ── Schema description sent to the model ────────────────────────────────────
def _sqlite_type(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_integer_dtype(s):
        return "INTEGER"
    if pd.api.types.is_float_dtype(s):
        return "REAL"
    return "TEXT"


def describe_schema(df: pd.DataFrame) -> str:
    lines = []
    for col in df.columns:
        s = df[col]
        info = f'"{col}" {_sqlite_type(s)}'
        if _sqlite_type(s) == "TEXT":
            uniq = s.dropna().astype(str).unique()
            if 0 < len(uniq) <= 12:
                info += "  -- values: " + ", ".join(repr(u) for u in uniq[:12])
            else:
                info += f"  -- e.g. {s.dropna().astype(str).head(2).tolist()}"
        else:
            info += f"  -- range {s.min()} to {s.max()}"
        lines.append(info)
    return "\n".join(lines)


PROMPT = """You translate business questions into a single SQLite query.

Table: {table}
Columns:
{schema}

Rules:
- Return only the SQL, no explanation and no markdown.
- One SELECT (or WITH ... SELECT) statement. Never modify data.
- Always wrap column names in double quotes, exactly as written above.
- Text values are case-sensitive; use the listed values.
- Dates are stored as TEXT 'YYYY-MM-DD'; use strftime() / date() for date logic.
- Round averages and ratios to 2 decimals. Add LIMIT 200 unless the question asks for all rows.

Question: {question}
SQL:"""

FIX_PROMPT = """The SQLite query below failed.

Table: {table}
Columns:
{schema}

Question: {question}
Query:
{sql}
Error: {error}

Return only the corrected SQL, no explanation."""


def _clean_sql(text: str) -> str:
    text = re.sub(r"```(?:sql)?", "", text, flags=re.I).replace("```", "").strip()
    # keep from the first SELECT/WITH onwards
    m = re.search(r"\b(with|select)\b", text, flags=re.I)
    if m:
        text = text[m.start():]
    return text.strip().rstrip(";").strip()


def is_read_only(sql: str) -> bool:
    s = sql.strip().rstrip(";")
    if ";" in s:
        return False
    return bool(re.match(r"^\s*(select|with)\b", s, flags=re.I))


# ── Execution in an isolated, read-only in-memory database ─────────────────
def _authorizer(action, *_):
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
               getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def run_sql(sql: str, df: pd.DataFrame) -> pd.DataFrame:
    if not is_read_only(sql):
        raise ValueError("Only a single SELECT query is allowed.")
    conn = sqlite3.connect(":memory:")
    try:
        out = df.copy()
        for c in out.columns:  # sqlite can't store datetimes / categories directly
            if pd.api.types.is_datetime64_any_dtype(out[c]):
                out[c] = out[c].dt.strftime("%Y-%m-%d")
        out.to_sql(TABLE, conn, index=False)
        conn.set_authorizer(_authorizer)
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()


def nl_to_sql(question: str, df: pd.DataFrame) -> str:
    return _clean_sql(generate(PROMPT.format(table=TABLE, schema=describe_schema(df), question=question)))


def execute_nl_query(question: str, df: pd.DataFrame) -> dict:
    """Question -> SQL -> DataFrame. Retries once, letting the model fix its own SQL."""
    result = {"success": False, "question": question, "sql": None, "data": None, "error": None}
    try:
        sql = nl_to_sql(question, df)
    except Exception as e:
        result["error"] = friendly_error(e)
        result["needs_key"] = isinstance(e, LLMNotConfigured)
        return result

    result["sql"] = sql
    try:
        result["data"] = run_sql(sql, df)
        result["success"] = True
        return result
    except Exception as first_err:
        try:
            fixed = _clean_sql(generate(FIX_PROMPT.format(
                table=TABLE, schema=describe_schema(df), question=question, sql=sql, error=first_err)))
            result["sql"] = fixed
            result["data"] = run_sql(fixed, df)
            result["success"] = True
        except Exception as e:
            result["error"] = f"The generated query could not run: {friendly_error(e)}"
    return result
