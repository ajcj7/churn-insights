# Churn & Revenue Insights

An end-to-end analytics project on e-commerce data: clean the raw orders, find out which customers are leaving and why, predict who is at risk in the next 90 days, and let a manager ask questions in plain English and see the SQL behind every answer.

## Live Demo

**Try it here: https://churn-insights-esalkgupjjlbppcjnw2bar.streamlit.app/**

[![Open the live app](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://churn-insights-esalkgupjjlbppcjnw2bar.streamlit.app/)

The app sleeps when idle, so the first load can take a few seconds while it builds the data and model.

## Screenshots

### Executive summary
![Executive summary](docs/images/executive-summary.png)

### Churn drivers
![Churn drivers](docs/images/churn-drivers.png)

### Ask your data (plain English to SQL)
![Ask your data](docs/images/ask-your-data.png)

## Overview

The business question: an online store has messy transaction data and no clear view of why customers leave or which segments bring in the most revenue.

What the project does:

1. Cleans the data (duplicates, missing values, typos, outliers) and loads it into SQLite.
2. Answers the main KPI questions in SQL: growth, category ranking, cohorts and RFM segments.
3. Defines churn without data leakage and measures its drivers.
4. Trains a model that scores every customer's risk of churning in the next 90 days.
5. Adds an "Ask your data" box that turns plain-English questions into SQL, with no LLM or API key.

## Architecture

```mermaid
flowchart LR
    A[data/raw CSVs<br/>synthetic, Olist or your own] --> B[pipeline.py<br/>dedupe, impute, cap outliers]
    B --> C[(SQLite<br/>analytics.db)]
    C --> D[RFM features at cutoff<br/>+ 90-day churn label]
    D --> E[train_model.py<br/>LogReg + Gradient Boosting]
    E --> F[metrics.json, model.joblib,<br/>churn_scores table]
    C --> G[sql/kpis.sql<br/>window functions, cohorts]
    C --> H[ask_engine.py<br/>TF-IDF over 27 SQL templates]
    H --> I[sql_guard.py<br/>single SELECT, read-only]
    G --> J[streamlit_app.py<br/>3 tabs]
    F --> J
    I --> J
```

## Churn definition and modelling

- **No leakage:** the cutoff is the last order date minus 90 days. Features use only orders on or before the cutoff. A customer is labelled churned if they placed no order in the 90 days after it. The trained model then scores everyone as of the latest date, giving risk for the next 90 days.
- **Model choice:** logistic regression and gradient boosting are trained and compared on the same held-out 25% of customers. Logistic regression is kept unless gradient boosting wins by more than 0.005 AUC. They tied at 0.941, so the simpler, more explainable model was selected.
- **Drivers** are measured with permutation importance.

## Results

From a run on the default synthetic data (seed 42, 2,500 customers, pandas 2.2.3, scikit-learn 1.6.1). `python -m src.report` regenerates this table from your own run; small differences between library versions are normal.

<!-- RESULTS:START -->
| Item | Result |
|---|---|
| Raw order rows -> clean orders | 33,867 -> 33,071 |
| Duplicates removed / returns dropped / unparseable dates dropped | 663 / 66 / 67 |
| Values imputed | 4,299 |
| Outliers capped | 542 |
| Customers modelled | 2,498 |
| 90-day churn rate | 29.5% |
| Logistic Regression (selected) | AUC 0.941, precision 0.763, recall 0.821, F1 0.791, top-10% lift 3.34x |
| Gradient Boosting | AUC 0.941, precision 0.735, recall 0.842, F1 0.785, top-10% lift 3.29x |
| Top churn drivers (permutation importance) | Days since last order, Average review score, Days since first order, Orders in last 90 days |
| Ask-your-data template accuracy | 90.0% on 30 eval questions (in-scope 89.3%, out-of-scope rejected 2/2) |
| Ask-your-data parameter accuracy | 100.0% on 9 questions with parameters |
| Automated tests | 117 passed |
<!-- RESULTS:END -->

### Key findings (SQL analysis)

| Finding | Evidence |
|---|---|
| Slow-delivery cities churn most | Lucknow 43.9%, Jaipur 42.6%, Kolkata 41.1% vs Pune 23.1%, Bengaluru 25.3% (average delivery 6.6 / 6.0 / 4.9 days vs about 3) |
| Delivery speed | Customers averaging 5-7 days delivery churn 39.8% vs 26.2% at 3-5 days |
| Reviews | Churned customers averaged 3.45 stars vs 4.06 for retained ones |
| Acquisition channel | Paid Ads 38.5% churn vs Referral 23.8% and Organic 24.0% |
| Discount dependence | Customers using discounts on 50%+ of orders churn 37.2% vs 17.2% for occasional users |
| Value concentration | Champions are 24.7% of customers but 48.0% of lifetime value; At Risk churned 54.8% vs 1.6% for Champions |

### Business recommendations

Full write-up in [docs/memo.md](docs/memo.md).

1. Fix delivery in Lucknow, Jaipur and Kolkata first: slowest delivery, lowest reviews, highest churn.
2. Run a weekly call list from the model's top-risk customers. The riskiest 10% churn about 3.3x more than average.
3. Contact "At Risk" customers around 60 days of silence instead of waiting for 90.
4. Shift acquisition budget from Paid Ads toward Referral.
5. Replace blanket discounts with loyalty rewards tied to repeat purchases.
6. Protect Champions, who bring in almost half of the value.

## Ask your data

A free, template-based natural-language-to-SQL layer:

1. **Parameter extraction** with regex and `difflib` fuzzy matching: top N, year, month, city (handles typos like "mumbay" and aliases like "Bangalore") and category.
2. **Normalisation:** parameters become placeholders ("top 5 customers in Mumbai" becomes `top num customer in cityname`) and synonyms are unified (sales to revenue, attrition to churn).
3. **Matching** against about 170 example phrasings of 27 parameterised SQL templates using TF-IDF cosine similarity (word 1-2 grams plus character 3-5 grams for typos).
4. **Answer or suggest:** at confidence 0.40 or higher the SQL runs read-only and the app shows the SQL, parameters, table and an automatic chart. Below that it shows the 3 closest questions instead of guessing.

**SQL guardrails** (`src/sql_guard.py`, tested in `tests/test_guardrails.py`): single statement only, must start with SELECT or WITH, write/DDL/admin keywords rejected, values passed as bound parameters, database opened with `mode=ro` and `PRAGMA query_only`, a SQLite authorizer that allows reads only, plus a row cap and query timeout.

## Project structure

```
churn-insights/
├── streamlit_app.py          # dashboard: Executive summary / Churn drivers / Ask your data
├── colab_run.ipynb           # runs the full pipeline in Google Colab
├── requirements.txt
├── src/
│   ├── make_sample_data.py   # realistic, deliberately messy synthetic data
│   ├── pipeline.py           # clean -> SQLite -> RFM features -> churn label
│   ├── train_model.py        # LR + GB, imbalance handling, metrics, permutation importance
│   ├── ask_engine.py         # TF-IDF + regex + difflib matcher
│   ├── sql_guard.py          # SQL guardrails
│   ├── bootstrap.py          # builds whatever is missing on first launch
│   ├── kpis.py, charts.py, report.py, config.py
├── sql/kpis.sql              # KPI queries, each with a business-insight comment
├── eval/questions.csv        # 30 questions + expected template
├── eval/run_eval.py          # matching accuracy
├── tests/                    # pytest: guardrails, pipeline, model, ask engine
└── docs/                     # memo.md
```

## Running the project

Python 3.10+:

```bash
pip install -r requirements.txt
python -m src.make_sample_data   # messy synthetic CSVs -> data/raw/
python -m src.pipeline           # clean, SQLite, features, churn label
python -m src.train_model        # models, metrics.json, model.joblib, churn_scores
python -m pytest                 # 117 tests
python eval/run_eval.py          # ask-engine accuracy
python -m src.report             # write real results into README.md
streamlit run streamlit_app.py   # dashboard
```

It also runs in Google Colab via `colab_run.ipynb`, and the demo is deployed on Streamlit Community Cloud (main file `streamlit_app.py`). On first launch the app builds the data and model automatically.

**Own data:** put CSVs in `data/raw/` and run `python -m src.bootstrap --force` (or use **Rebuild data & model** in the sidebar). Olist (Kaggle) files are detected automatically. Any orders file works if it has a customer id, an order date and an amount or unit price; common column names are mapped automatically, and about 120 days of history are needed to measure 90-day churn.

## Limitations

- The data is synthetic with planted drivers, so the 0.94 AUC is much higher than expected on real data. Recency dominates because churned customers had already slowed down before the cutoff.
- Olist customers rarely buy twice (about 97% one-time buyers), so 90-day churn there is extremely high; a longer window or a "second purchase" target would fit better.
- Correlation, not causation: drivers need A/B tests before big decisions.
- A single cutoff date, with no time-based cross-validation.
- Ask-your-data only answers the 27 question types it knows. The 30-question eval set was written alongside the templates, so real-world accuracy will be lower.
- Probabilities are not calibrated and the 0.5 threshold is not tuned to a business cost.

## Future work

- Rolling-cutoff backtesting, probability calibration and a cost-based threshold.
- Uplift modelling to target persuadable customers.
- Customer lifetime value (BG/NBD + Gamma-Gamma) to rank by value at risk.
- Grow the question library from unanswered questions.
- Scheduled refresh with GitHub Actions and a warehouse (DuckDB/Postgres) for larger data.

## License

No license file yet; add one (MIT is common for portfolios) before publishing. The demo data is synthetic; Olist data, if used, is under its own Kaggle license.