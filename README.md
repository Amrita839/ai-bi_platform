# Insight Studio — AI Business Intelligence Platform

Upload a CSV or Excel file and get a data profile, plain-English querying, forecasts, churn scoring and an executive summary — in one Streamlit app.

Built by **Amrita Kumari**.

| Page | What it does |
|---|---|
| **Overview** | Rows, completeness, duplicates, column profile, correlation and distributions |
| **Ask your data** | Question in English → SQL (Gemini) → result table + chart. SQL is read-only and auto-corrected once if it fails. You can also write SQL yourself. |
| **Forecast** | Builds a time series (by date column or row order), forecasts N periods with XGBoost lag features, back-tests it and compares against a naive baseline |
| **Churn** | XGBoost classifier with cross-validated AUC / precision / recall, top drivers, and a downloadable list of at-risk customers |
| **Report** | AI-written executive summary (or a statistical summary without a key), exported to PDF and Excel |

## Tech stack
Python · Streamlit · pandas · XGBoost · scikit-learn · Plotly · SQLite / SQLAlchemy · Google Gemini (`google-genai`)

## Project structure
```
├── dashboard/streamlit_app.py   # the app (all pages)
├── core/llm.py                  # Gemini client, key lookup, model fallback
├── core/theme.py                # colours, chart style, CSS
├── nlsql/engine.py              # NL → SQL → result
├── eda/auto_eda.py              # profiling + charts
├── models/forecasting.py        # time-series forecast
├── models/churn.py              # churn model
├── reports/gemini_report.py     # summary, PDF, Excel
├── database/db_setup.py         # upload + query history
├── core/sample_data.py          # generates the 600-row demo dataset
├── data/sample_data.csv         # small example file you can upload
└── .streamlit/config.toml       # theme
```

## Run locally
```bash
git clone https://github.com/Amrita839/ai-bi_platform.git
cd ai-bi_platform
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Add your Gemini API key
1. Go to <https://aistudio.google.com/apikey> and create a key (free tier is enough).
2. Put it in **one** of these places:
   - `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`):
     ```toml
     GEMINI_API_KEY = "your-key"
     ```
   - or `.env` (copy `.env.example`): `GEMINI_API_KEY=your-key`
   - or paste it in the sidebar (**AI → Add a key for this session**) — kept in memory only.

Both `.env` and `secrets.toml` are git-ignored. Never commit a real key.

Optional: set `GEMINI_MODEL` to pin a model. By default the app uses `gemini-flash-latest` and falls back to `gemini-2.5-flash` if that's unavailable.

### Start
```bash
streamlit run dashboard/streamlit_app.py
```
Open <http://localhost:8501> and click **Use sample dataset**.

## Deploy (Streamlit Community Cloud — free)
1. Push this repo to GitHub (public or private).
2. Go to <https://share.streamlit.io> → **Create app** → pick the repo, branch `main`, main file `dashboard/streamlit_app.py`.
3. **Advanced settings** → Python 3.11+ → **Secrets**, paste:
   ```toml
   GEMINI_API_KEY = "your-key"
   ```
4. Deploy. You get a `*.streamlit.app` URL you can put on your resume.

Notes: the SQLite history file is reset whenever the app restarts on Streamlit Cloud (that's fine for a demo). For a persistent history set `DATABASE_URL` to a hosted Postgres (e.g. Neon or Supabase) in secrets and add `psycopg2-binary` to `requirements.txt`.

Alternatives: Hugging Face Spaces (Streamlit SDK) or Render (`streamlit run dashboard/streamlit_app.py --server.port $PORT --server.address 0.0.0.0`).
