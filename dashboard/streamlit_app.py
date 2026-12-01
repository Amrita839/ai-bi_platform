import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import plotly.express as px
import streamlit as st

from core import analytics, llm
from core.theme import ACCENT, CSS, POSITIVE, NEGATIVE, RISK_COLORS, style_fig
from database.db_setup import init_db, log_query, log_upload, recent_queries
from eda.auto_eda import (column_profile, date_columns, get_correlation_fig,
                          get_distribution_fig, get_missing_fig, run_auto_eda)
from models.churn import binary_columns, run_churn_prediction
from models.forecasting import FREQS, build_series, driver_importance, get_forecast_fig, run_forecasting
from nlsql.engine import execute_nl_query, run_sql
from reports.gemini_report import build_excel, build_pdf, generate_summary
from core.sample_data import make_sample

APP_NAME = "AI-Powered BI Platform"

st.set_page_config(page_title=APP_NAME, page_icon="📊", layout="wide", initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)
analytics.inject_ga()


@st.cache_resource
def _init():
    init_db()


_init()

for k, v in {"df": None, "name": None, "nl_result": None, "summary": None, "churn": None, "forecast": None}.items():
    st.session_state.setdefault(k, v)


# ── small UI helpers ────────────────────────────────────────────────────────
def header(eyebrow: str, title: str, sub: str):
    st.markdown(f'<div class="page-eyebrow">{eyebrow}</div><div class="page-title">{title}</div>'
                f'<p class="page-sub">{sub}</p>', unsafe_allow_html=True)


def section(label: str):
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


def stats(items: list[tuple]):
    html = "".join(
        f'<div class="stat"><div class="k">{k}</div><div class="v">{v}</div>'
        + (f'<div class="d">{d}</div>' if d else "") + "</div>"
        for k, v, *rest in items for d in [rest[0] if rest else ""]
    )
    st.markdown(f'<div class="stat-row">{html}</div>', unsafe_allow_html=True)


def empty(title: str, body: str):
    st.markdown(f'<div class="empty"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def fmt(n) -> str:
    if isinstance(n, (int,)) or (isinstance(n, float) and n.is_integer()):
        return f"{int(n):,}"
    return f"{n:,.2f}"


def load_df(file) -> pd.DataFrame:
    return pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)


def set_data(df: pd.DataFrame, name: str):
    st.session_state.update(df=df, name=name, nl_result=None, summary=None, churn=None, forecast=None)


# ── sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f'<div class="brand">{APP_NAME}</div><div class="brand-sub">Auto EDA · NL-to-SQL · Forecasting · Churn</div>',
                unsafe_allow_html=True)

    page = st.radio("Navigate", ["Auto EDA", "NL-to-SQL", "Forecasting", "Churn Prediction", "AI Reports"],
                    label_visibility="collapsed")

    st.markdown('<div class="side-label">Dataset</div>', unsafe_allow_html=True)
    up = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"], label_visibility="collapsed")
    if up is not None and up.name != st.session_state.name:
        try:
            frame = load_df(up)
            set_data(frame, up.name)
            log_upload(up.name, *frame.shape)
        except Exception as e:
            st.error(f"Could not read file: {e}")

    if st.session_state.df is not None:
        r, c = st.session_state.df.shape
        st.markdown(f'<div class="dataset-pill">{st.session_state.name}<span>{r:,} rows · {c} columns</span></div>',
                    unsafe_allow_html=True)
    if st.button("Use sample dataset", width="stretch"):
        set_data(make_sample(), "sample_customers.csv")
        st.rerun()

    st.markdown('<div class="side-label">AI</div>', unsafe_allow_html=True)
    if llm.is_configured():
        st.markdown(f'<div class="status"><span class="dot" style="background:{POSITIVE}"></span>Gemini connected</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="status"><span class="dot" style="background:{NEGATIVE}"></span>No API key</div>',
                    unsafe_allow_html=True)
        with st.expander("Add a key for this session"):
            key = st.text_input("Gemini API key", type="password", placeholder="AIza…",
                                help="Kept in memory for this browser session only.")
            if key:
                st.session_state.session_api_key = key
                st.rerun()
            st.caption("Get a free key at aistudio.google.com")

df: pd.DataFrame | None = st.session_state.df


def need_data():
    empty("No dataset loaded", "Upload a CSV or Excel file below, or start with the sample dataset.")
    st.write("")
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    with c1:
        main_up = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"], key=f"main_upload_{page}",
                                   label_visibility="collapsed")
    with c2:
        sample = st.button("Use sample dataset", key=f"main_sample_{page}", type="primary", width="stretch")
    if main_up is not None:
        try:
            frame = load_df(main_up)
            set_data(frame, main_up.name)
            log_upload(main_up.name, *frame.shape)
            st.rerun()
        except Exception as e:
            st.error(f"Could not read file: {e}")
    if sample:
        set_data(make_sample(), "sample_customers.csv")
        st.rerun()


# ── Overview ────────────────────────────────────────────────────────────────
if page == "Auto EDA":
    header("Auto EDA", "Know your data", "A quick profile of what's in the file: size, quality, and how columns relate.")
    if df is None:
        need_data()
    else:
        eda = run_auto_eda(df)
        complete = 100 - eda["missing_total"] / max(df.size, 1) * 100
        stats([("Rows", f"{eda['shape'][0]:,}"), ("Columns", eda["shape"][1], f"{len(eda['numeric_cols'])} numeric"),
               ("Completeness", f"{complete:.1f}%", f"{eda['missing_total']:,} missing cells"),
               ("Duplicates", f"{eda['duplicates']:,}")])

        section("Preview")
        st.dataframe(df.head(50), width="stretch", height=300, hide_index=True)

        section("Columns")
        st.dataframe(column_profile(df), width="stretch", hide_index=True)

        left, right = st.columns([1.15, 1], gap="large")
        with left:
            section("Correlation")
            fig = get_correlation_fig(df)
            if fig:
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            else:
                st.markdown('<p class="muted">Needs at least two numeric columns.</p>', unsafe_allow_html=True)
        with right:
            section("Distribution")
            col = st.selectbox("Column", df.columns.tolist(), label_visibility="collapsed")
            st.plotly_chart(get_distribution_fig(df, col), width="stretch", config={"displayModeBar": False})

        miss = get_missing_fig(df)
        if miss:
            section("Missing values")
            st.plotly_chart(miss, width="stretch", config={"displayModeBar": False})


# ── Ask your data (NL → SQL) ────────────────────────────────────────────────
elif page == "NL-to-SQL":
    header("NL-to-SQL", "Ask your data",
           "Type a question in plain English. It's translated to SQL, run on your dataset, and the result is shown below.")
    if df is None:
        need_data()
    else:
        if not llm.is_configured():
            st.info("Add a Gemini API key (sidebar → AI) to translate questions. "
                    "You can still write SQL yourself below — the table is called `uploaded_data`.")

        suggestions = ["How many customers churned in each region?",
                       "Average monthly charges by plan",
                       "Top 10 customers by total charges",
                       "Monthly new customers in 2025"] if "Churned" in df.columns else [
                       "How many rows are there?", f"Average of each numeric column",
                       f"Top 10 rows by {df.select_dtypes('number').columns[0]}" if len(df.select_dtypes('number').columns) else "Show 10 rows"]
        pick = st.pills("Try", suggestions, label_visibility="collapsed", key="pick")

        with st.form("ask", border=False):
            q = st.text_area("Question", value=pick or "", height=80, label_visibility="collapsed",
                             placeholder="e.g. Which plan has the highest churn rate?")
            submitted = st.form_submit_button("Run query", disabled=not llm.is_configured())
        if submitted and q.strip():
            with st.spinner("Translating and running…"):
                res = execute_nl_query(q.strip(), df)
            log_query(q.strip(), res.get("sql"), res["success"])
            analytics.track("nl_query", {"success": res["success"]})
            st.session_state.nl_result = res

        res = st.session_state.nl_result
        if res:
            if res["sql"]:
                section("SQL")
                st.code(res["sql"], language="sql")
            if res["success"]:
                data = res["data"]
                section(f"Result · {len(data):,} rows")
                st.dataframe(data, width="stretch", hide_index=True)
                # quick chart when result is a label + number
                if data.shape[1] == 2 and 1 < len(data) <= 40 and pd.api.types.is_numeric_dtype(data.iloc[:, 1]):
                    x, y = data.columns
                    fig = px.bar(data, x=x, y=y, color_discrete_sequence=[ACCENT])
                    st.plotly_chart(style_fig(fig, 320), width="stretch", config={"displayModeBar": False})
                st.download_button("Download CSV", data.to_csv(index=False).encode(), "query_result.csv", "text/csv")
            else:
                st.error(res["error"])

        with st.expander("Write or edit SQL"):
            manual = st.text_area("SQL", value=(res or {}).get("sql") or 'SELECT * FROM uploaded_data LIMIT 20',
                                  height=120, label_visibility="collapsed")
            if st.button("Run SQL"):
                try:
                    out = run_sql(manual, df)
                    st.dataframe(out, width="stretch", hide_index=True)
                except Exception as e:
                    st.error(str(e))

        history = recent_queries()
        if history:
            section("Recent questions")
            for h in history:
                st.markdown(f'<p class="muted">{h.question}</p>', unsafe_allow_html=True)


# ── Forecast ────────────────────────────────────────────────────────────────
elif page == "Forecasting":
    header("Forecasting", "Project a metric forward",
           "Builds a time series from your data and forecasts the next periods with a gradient-boosted model, "
           "checked against a simple baseline.")
    if df is None:
        need_data()
    else:
        num_cols = df.select_dtypes("number").columns.tolist()
        dcols = date_columns(df)
        if not num_cols:
            empty("No numeric columns", "Forecasting needs at least one numeric column.")
        else:
            c1, c2, c3, c4, c5 = st.columns([1.3, 1.2, 1, 1, 0.8])
            default_t = num_cols.index("MonthlyCharges") if "MonthlyCharges" in num_cols else 0
            target = c1.selectbox("Metric", num_cols, index=default_t)
            date_col = c2.selectbox("Date column", dcols + ["None (row order)"])
            date_col = None if date_col.startswith("None") else date_col
            freq = c3.selectbox("Frequency", list(FREQS), index=2, disabled=date_col is None)
            agg = c4.selectbox("Aggregate", ["sum", "mean", "count"], disabled=date_col is None)
            horizon = c5.number_input("Periods", 1, 24, 5)

            if st.button("Run forecast", type="primary"):
                series = build_series(df, target, date_col, freq, agg)
                st.session_state.forecast = (run_forecasting(series, int(horizon)), target, agg if date_col else "")
                analytics.track("forecast_run")

            if st.session_state.forecast:
                r, t, a = st.session_state.forecast
                if not r["success"]:
                    st.warning(r["error"])
                else:
                    label = f"{t} ({a})" if a else t
                    better = r["mae"] < r["naive_mae"]
                    stats([("Next period", fmt(round(r["forecast"].iloc[0], 2))),
                           ("Back-test MAE", fmt(r["mae"]), f"baseline {fmt(r['naive_mae'])}"),
                           ("Back-test R²", r["r2"], f"MAPE {r['mape']}%" if r["mape"] is not None else ""),
                           ("Vs. baseline", "Better" if better else "Not better",
                            "model beats 'repeat last value'" if better else "treat with caution")])
                    section("Forecast")
                    st.plotly_chart(get_forecast_fig(r, label), width="stretch", config={"displayModeBar": False})
                    tbl = pd.DataFrame({"Period": r["forecast"].index.astype(str),
                                        "Forecast": r["forecast"].round(2).values,
                                        "Low": r["lower"].round(2).values, "High": r["upper"].round(2).values})
                    st.dataframe(tbl, width="stretch", hide_index=True)

            imp = driver_importance(df, target)
            if imp is not None:
                section(f"What moves {target}")
                fig = px.bar(imp, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[ACCENT], labels={"Feature": ""})
                st.plotly_chart(style_fig(fig, max(220, 30 * len(imp) + 60)), width="stretch",
                                config={"displayModeBar": False})


# ── Churn ───────────────────────────────────────────────────────────────────
elif page == "Churn Prediction":
    header("Churn Prediction", "Who is likely to leave",
           "Trains a classifier on your customer history and scores every customer. "
           "Metrics are out-of-fold, so they reflect performance on unseen customers.")
    if df is None:
        need_data()
    else:
        options = binary_columns(df)
        if not options:
            empty("No yes/no column found", "Churn analysis needs a column with two values, e.g. Churned = 0/1 or Yes/No.")
        else:
            c1, _ = st.columns([1, 2])
            target = c1.selectbox("Churn column", options)
            if st.button("Run analysis", type="primary"):
                with st.spinner("Training…"):
                    st.session_state.churn = run_churn_prediction(df, target)
                analytics.track("churn_run")

            r = st.session_state.churn
            if r and not r["success"]:
                st.warning(r["error"])
            elif r:
                stats([("Churn rate", f"{r['churn_rate']}%"),
                       ("High-risk customers", f"{r['high_risk_count']:,}", f"of {r['total']:,}"),
                       ("AUC", r["auc_roc"], f"{r['folds']}-fold cross-validated"),
                       ("Precision / recall", f"{r['precision']:.2f} / {r['recall']:.2f}")])

                left, right = st.columns([1, 1.3], gap="large")
                with left:
                    section("Risk split")
                    counts = r["scored"]["Risk"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
                    fig = px.bar(x=counts.values, y=counts.index, orientation="h", color=counts.index,
                                 color_discrete_map=RISK_COLORS, labels={"x": "Customers", "y": ""})
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(style_fig(fig, 240), width="stretch", config={"displayModeBar": False})
                with right:
                    section("Top drivers")
                    imp = r["importance"].sort_values("Importance")
                    fig = px.bar(imp, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[ACCENT], labels={"Feature": ""})
                    st.plotly_chart(style_fig(fig, 300), width="stretch", config={"displayModeBar": False})

                section("Customers at risk")
                show = r["scored"]
                cols = r["id_cols"][:1] + ["Churn probability", "Risk"] + \
                    [c for c in show.columns if c not in r["id_cols"] + ["Churn probability", "Risk", r["target"]]][:6]
                st.dataframe(show[cols].head(100), width="stretch", hide_index=True,
                             column_config={"Churn probability": st.column_config.ProgressColumn(
                                 format="%.2f", min_value=0, max_value=1)})
                st.download_button("Download scored customers", show.to_csv(index=False).encode(),
                                   "churn_scores.csv", "text/csv")


# ── Report ──────────────────────────────────────────────────────────────────
elif page == "AI Reports":
    header("AI Reports", "Executive summary",
           "A written summary of the dataset for stakeholders, exportable as PDF or Excel.")
    if df is None:
        need_data()
    else:
        if not llm.is_configured():
            st.info("Without an API key you'll get a statistical summary. Add a Gemini key for a written narrative.")
        if st.button("Generate summary", type="primary"):
            extra = ""
            if st.session_state.churn and st.session_state.churn.get("success"):
                c = st.session_state.churn
                extra = (f"Churn model results: churn rate {c['churn_rate']}%, AUC {c['auc_roc']}, "
                         f"top drivers {', '.join(c['importance']['Feature'].head(5))}.")
            with st.spinner("Writing…"):
                st.session_state.summary = generate_summary(df, extra)
            analytics.track("report_generated")

        if st.session_state.summary:
            text, used_ai = st.session_state.summary
            with st.container(border=True):
                st.markdown(text.replace("## ", "##### "))
            st.caption("Written by Gemini" if used_ai else "Statistical summary (no AI)")
            name = os.path.splitext(st.session_state.name or "dataset")[0]
            c1, c2, _ = st.columns([1, 1, 3])
            c1.download_button("Download PDF", build_pdf(text, "Executive summary", st.session_state.name or ""),
                               f"{name}_summary.pdf", "application/pdf", width="stretch")
            c2.download_button("Download Excel", build_excel(df, text), f"{name}_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               width="stretch")
