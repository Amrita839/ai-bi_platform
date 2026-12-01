# AI-Powered Business Intelligence Platform

**Auto EDA + NL-to-SQL + Forecasting + Churn Prediction** | Powered by Gemini AI + XGBoost

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-red?style=flat-square&logo=streamlit)
![Gemini](https://img.shields.io/badge/Gemini_AI-3.5_Flash-purple?style=flat-square&logo=google)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1+-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

Developed by **Amrita Kumari**

---

## ⚡ What Makes This Special

| Feature | Detail |
|---|---|
| 📊 Auto EDA | Instant data analysis on any CSV/Excel upload |
| 💬 NL-to-SQL | Ask questions in plain English, get SQL + results + chart |
| 📈 Forecasting | XGBoost time-series forecasting on any numeric column |
| 👥 Churn Prediction | ML-powered customer churn risk scoring |
| 🤖 AI Reports | Gemini AI generated PDF + Excel reports |
| 🧭 Sidebar Navigation | Switch between all five modules from the sidebar |

## 🏗️ Architecture

```
CSV / Excel Upload
        ↓
  Auto EDA Engine
  (Pandas + NumPy)
        ↓
   ┌────┴────┐
   ▼         ▼
NL-to-SQL   ML Models
(Gemini AI) (XGBoost)
   ↓         ↓
SQL Query  Forecasting +
Results    Churn Scores
        ↓
  Streamlit Dashboard
        ↓
  Gemini AI Reports
  (PDF + Excel Export)
```

## 🛠️ Tech Stack

| Category | Technology | Why Used |
|---|---|---|
| EDA | Pandas + NumPy | Fast automated data analysis |
| NL-to-SQL | Gemini AI 3.5 Flash (via `google-genai`) | Free API, strong SQL generation |
| Forecasting | XGBoost Regressor | Lag-feature time-series forecasting |
| Churn | XGBoost Classifier | Handles imbalanced customer data |
| Dashboard | Streamlit | Rapid interactive UI development |
| Visualization | Plotly | Interactive charts and heatmaps |
| Reports | Gemini AI + FPDF | Auto PDF/Excel report generation |
| Analytics | Google Analytics + Mixpanel (optional) | Real user behavior tracking |
| Database | SQLAlchemy + SQLite | Query logging and history |

## 📋 Specs

```
Supported Formats   : CSV, Excel (.xlsx)
Max File Size       : 200MB
SQL Safety          : Read-only, single SELECT, auto-corrected once on error
Model Evaluation    : Churn = cross-validated AUC / precision / recall
                      Forecast = back-tested R² / MAE vs. naive baseline
```

## 🚀 Quick Start

**Step 1 — Clone & Install**
```bash
git clone https://github.com/Amrita839/ai-bi_platform.git
cd ai-bi_platform
pip install -r requirements.txt
```

**Step 2 — Setup Environment**
```bash
cp .env.example .env
# Add your keys in .env:
# GEMINI_API_KEY=your_key_here
# GA_MEASUREMENT_ID=G-XXXXXXXXXX   (optional)
# MIXPANEL_TOKEN=your_token_here   (optional)
```

**Step 3 — Initialize Database**
```bash
python database/db_setup.py
```

**Step 4 — Launch Dashboard**
```bash
streamlit run dashboard/streamlit_app.py
# Open http://localhost:8501
```

Use the **sidebar** to switch between Auto EDA, NL-to-SQL, Forecasting, Churn Prediction and AI Reports. If the sidebar is closed, click **Menu** (top-left).

## 💬 NL-to-SQL Examples

Ask questions in plain English — AI converts to SQL instantly!

```
"Show me top 5 customers with highest monthly charges"
        ↓ Gemini AI
SELECT * FROM uploaded_data
ORDER BY "MonthlyCharges" DESC LIMIT 5

"How many customers have churned?"
        ↓ Gemini AI
SELECT COUNT(*) FROM uploaded_data WHERE "Churned" = 1

"What is the average age of high-value customers?"
        ↓ Gemini AI
SELECT ROUND(AVG("Age"), 2) FROM uploaded_data
WHERE "MonthlyCharges" > 1000
```

## 📁 Project Structure

```
ai-bi_platform/
├── requirements.txt
├── .env.example
├── .streamlit/
│   ├── config.toml          ← Theme + upload limit
│   └── secrets.toml.example ← Keys for Streamlit Cloud
│
├── core/
│   ├── llm.py               ← Gemini client + model fallback
│   ├── theme.py             ← UI styling
│   ├── analytics.py         ← Optional GA + Mixpanel
│   └── sample_data.py       ← 600-row demo dataset generator
│
├── data/
│   └── sample_data.csv      ← Small example file
│
├── eda/
│   └── auto_eda.py          ← Automated EDA engine
│
├── nlsql/
│   └── engine.py            ← Gemini NL-to-SQL converter
│
├── models/
│   ├── forecasting.py       ← XGBoost forecasting
│   └── churn.py             ← Churn prediction model
│
├── dashboard/
│   └── streamlit_app.py     ← Main Streamlit app
│
├── reports/
│   └── gemini_report.py     ← PDF/Excel report generator
│
└── database/
    └── db_setup.py          ← SQLAlchemy ORM setup
```

## 🎯 Features Deep Dive

### 📊 Auto EDA
- Instant shape, dtypes, missing values detection
- Column profile (type, missing %, unique, mean, min, max)
- Correlation heatmap (Plotly)
- Column distribution charts
- Duplicate detection
- Works on any CSV or Excel file

### 💬 NL-to-SQL Engine
- Powered by Gemini AI 3.5 Flash
- Auto-discovers which Gemini models your key can use, so retired model names never break it
- If Google reports a model as busy (503), retries once and falls back to Flash-Lite
- Auto-detects table schema and column values from the uploaded file
- Executes SQL on in-memory, read-only SQLite
- Self-corrects once if the generated SQL fails
- Auto chart for grouped results + CSV download
- Manual SQL editor works even without an API key

### 📈 Auto Forecasting
- XGBoost Regressor on lag features — no manual feature engineering
- Aggregates by any date column (daily / weekly / monthly / quarterly)
- Next 5 periods prediction (adjustable) with an 80% range
- Back-tested R² and MAE, compared against a naive baseline
- Auto feature importance ranking

### 👥 Churn Prediction
- XGBoost Classifier with class balancing
- Uses numeric and categorical columns automatically
- High / Medium / Low risk categorization
- Churn probability per customer (downloadable)
- Cross-validated AUC-ROC, precision and recall

### 🤖 AI Reports
- Gemini-written executive summary (statistical summary if no key)
- One-click PDF and Excel export

## ☁️ Deploy (Streamlit Community Cloud — free)
1. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app**
2. Repo `Amrita839/ai-bi_platform`, branch `main`, file `dashboard/streamlit_app.py`
3. **Advanced settings → Secrets**:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   # GA_MEASUREMENT_ID = "G-XXXXXXXXXX"
   # MIXPANEL_TOKEN = "your_token_here"
   ```
4. **Deploy**

## ⚙️ Requirements
- Python 3.10+
- 4GB RAM minimum
- Gemini API Key (free at [aistudio.google.com](https://aistudio.google.com/))
- Google Analytics account (optional)
- Mixpanel account (optional)

## 📄 License
MIT © Amrita Kumari
