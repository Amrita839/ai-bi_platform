"""Visual system: palette, Plotly styling and the app stylesheet."""
import plotly.graph_objects as go

INK = "#1C1B19"
MUTED = "#76716A"
BORDER = "#E6E3DE"
SURFACE = "#FFFFFF"
BG = "#F7F6F3"
ACCENT = "#2F4B6E"       # deep slate blue
ACCENT_SOFT = "#A9B8CC"
POSITIVE = "#3F6F5A"
WARNING = "#B7893B"
NEGATIVE = "#A6483E"

SEQUENTIAL = ["#E9EDF2", "#C6D1DE", "#8FA3BC", "#5C7899", ACCENT]
DIVERGING = [[0, NEGATIVE], [0.5, "#F3F1EC"], [1, ACCENT]]
RISK_COLORS = {"High": NEGATIVE, "Medium": WARNING, "Low": "#9BAA9F"}

FONT = "Inter, -apple-system, Segoe UI, sans-serif"


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        template="none",
        font=dict(family=FONT, size=12, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=24, b=8),
        title=None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=11, color=MUTED), title=None),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(family=FONT, color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, tickfont=dict(color=MUTED, size=11),
                     title_font=dict(color=MUTED, size=11), zeroline=False)
    fig.update_yaxes(gridcolor="#EFEDE9", linecolor="rgba(0,0,0,0)", tickfont=dict(color=MUTED, size=11),
                     title_font=dict(color=MUTED, size=11), zeroline=False)
    return fig


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Fraunces:opsz,wght@9..144,500&family=JetBrains+Mono:wght@400&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
    font-family: {FONT};
}}
.stApp {{ background: {BG}; }}
.block-container {{ padding-top: 2.6rem; padding-bottom: 4rem; max-width: 1180px; }}

/* hide streamlit chrome */
#MainMenu, footer, [data-testid="stMainMenu"], [data-testid="stHeaderActionElements"], [data-testid="stDecoration"], [data-testid="stAppDeployButton"], .stDeployButton {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
/* clearly labelled button to reopen the sidebar */
[data-testid="stExpandSidebarButton"] {{
    display: flex !important; visibility: visible !important; align-items: center; gap: 6px;
    position: fixed; top: 14px; left: 14px; z-index: 999990;
    background: {INK} !important; border: 1px solid {INK} !important; border-radius: 8px;
    padding: 7px 14px 7px 10px !important; box-shadow: 0 2px 8px rgba(0,0,0,.12);
}}
[data-testid="stExpandSidebarButton"] span {{ color: #fff !important; }}
[data-testid="stExpandSidebarButton"]::after {{ content: "Menu"; color: #fff; font-size: 14px; font-weight: 500; font-family: {FONT}; }}
[data-testid="stExpandSidebarButton"]:hover {{ background: #000 !important; }}

/* typography */
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; font-weight: 600; }}
.page-eyebrow {{ font-size: 11px; letter-spacing: .14em; text-transform: uppercase; color: {MUTED}; margin-bottom: .35rem; }}
.page-title {{ font-family: 'Fraunces', Georgia, serif !important; font-weight: 500; font-size: 2.1rem; color: {INK}; line-height: 1.15; margin: 0; }}
.page-sub {{ color: {MUTED} !important; font-size: .95rem !important; line-height: 1.55; margin: .7rem 0 2rem !important; max-width: 640px; }}
.section-label {{ font-size: 12px; font-weight: 600; color: {INK}; text-transform: uppercase; letter-spacing: .08em;
    margin: 2rem 0 .75rem; padding-bottom: .5rem; border-bottom: 1px solid {BORDER}; }}
.muted {{ color: {MUTED}; font-size: .88rem; }}

/* stat tiles */
.stat-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: .5rem; }}
.stat {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 16px 18px; }}
.stat .k {{ font-size: 12px; color: {MUTED}; margin-bottom: 6px; }}
.stat .v {{ font-size: 1.6rem; font-weight: 500; color: {INK}; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }}
.stat .d {{ font-size: 12px; color: {MUTED}; margin-top: 4px; }}

/* cards & empty states */
.card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 18px 20px; }}
.empty {{ background: {SURFACE}; border: 1px dashed #D6D2CB; border-radius: 12px; padding: 44px 32px; text-align: center; }}
.empty h4 {{ margin: 0 0 6px; font-weight: 600; color: {INK}; }}
.empty p {{ margin: 0; color: {MUTED}; font-size: .92rem; }}
.report {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 28px 32px; line-height: 1.7; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.5rem; }}
.brand {{ font-family: 'Fraunces', Georgia, serif; font-size: 1.35rem; color: {INK}; margin: 0 0 2px; }}
.brand-sub {{ font-size: 12px; color: {MUTED}; margin-bottom: 1.4rem; }}
.side-label {{ font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: {MUTED}; margin: 1.4rem 0 .5rem; }}
.dataset-pill {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 10px 12px; font-size: 13px; color: {INK}; background: {BG}; }}
.dataset-pill span {{ color: {MUTED}; display: block; font-size: 12px; margin-top: 2px; }}
.status {{ display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: {MUTED}; }}
.dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}

/* sidebar nav built from st.radio */
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 2px; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    padding: 7px 10px; border-radius: 7px; margin: 0; width: 100%; cursor: pointer; transition: background .12s;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: {BG}; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {{ display: none !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {{ font-size: 14px; color: {MUTED}; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"] {{ background: #EEF1F5; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"] p {{ color: {INK}; font-weight: 500; }}

.report-body h2, .report-body h3 {{ font-size: 1.05rem !important; font-weight: 600; margin: 1.4rem 0 .4rem !important; padding: 0 !important; }}
/* widgets */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
    border-radius: 8px; border: 1px solid {BORDER}; background: {SURFACE}; color: {INK};
    font-weight: 500; font-size: 14px; padding: .45rem 1rem; box-shadow: none;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {INK}; color: {INK}; background: {SURFACE}; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button {{ background: {INK}; color: #fff; border-color: {INK}; }}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {{ background: #000; color: #fff; }}
.stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div {{
    border-radius: 8px !important; border-color: {BORDER} !important; background: {SURFACE} !important;
}}
.stTextArea textarea {{ font-size: 15px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; overflow: hidden; }}
[data-testid="stFileUploaderDropzone"] {{ background: {BG}; border: 1px dashed #D6D2CB; border-radius: 8px; padding: 12px; }}
[data-testid="stFileUploaderDropzone"] small {{ display: none; }}
code, pre {{ font-family: 'JetBrains Mono', monospace !important; font-size: 13px !important; }}
[data-testid="stCode"] pre {{ background: #F1EFEA !important; border-radius: 8px; }}
[data-testid="stExpander"] details {{ border: 1px solid {BORDER}; border-radius: 10px; background: {SURFACE}; }}
.stAlert > div {{ border-radius: 10px; background: {SURFACE} !important; border: 1px solid {BORDER}; }}
.stAlert [data-testid="stMarkdownContainer"] p {{ color: {INK} !important; font-size: 14px; }}
div[data-testid="stPills"] button {{ font-size: 13px; }}
</style>
"""
