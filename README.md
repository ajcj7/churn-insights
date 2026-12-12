# Churn & Revenue Insights

**Python data analytics + a free natural-language query layer.** From messy e-commerce
transactions to: which customers are leaving and why, which segments drive revenue,
who to call this week, and a box where a manager can ask questions in plain English.

100% free and open-source: runs in **Google Colab** and deploys to **Streamlit Community Cloud**.
No paid APIs, no API keys, no LLM calls, no downloads at runtime.

### 🔗 Live demo: https://churn-insights-esalkgupjjlbppcjnw2bar.streamlit.app/

> The app may take a few seconds to wake up if it has been idle (free Streamlit hosting).
> On first launch it builds the data and model automatically.

## Dashboard preview

**Executive summary**

![Executive summary](docs/images/executive-summary.png)

**Churn drivers**

![Churn drivers](docs/images/churn-drivers.png)

**Ask your data (plain English to SQL)**

![Ask your data](docs/images/ask-your-data.png)

> New to this? Start with [docs/BEGINNER_GUIDE.md](docs/BEGINNER_GUIDE.md): plain-English
> explanation, click-by-click Colab and deployment steps, glossary and interview talking points.

---

## The problem

An e-commerce company has messy transaction data (duplicates, missing values, typos,
outliers). Leadership doesn't know **why customers leave** or **which segments drive revenue**.
This project:

1. cleans the data and loads it into a SQL database,
2. answers the core KPI questions with SQL (growth, category ranking, cohorts, RFM),
3. defines churn without data leakage and finds its drivers,
4. predicts which customers are at risk in the next 90 days,
5. lets a manager ask questions in plain English and see the exact SQL used.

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

**Model choice.** Both models are trained and compared on the same held-out 25% of customers.
The simpler logistic regression is kept unless gradient boosting beats it by more than 0.005 AUC
(in the run below they tie at 0.941, so the explainable model wins).

**No-leakage churn definition.** `cutoff = last order date − 90 days`. Features use only orders
on/before the cutoff; `churned = 1` if the customer made no order in the 90 days after it.
The trained model then scores every customer as of the latest date → risk for the *next* 90 days.

## Project structure

```
churn-insights/
├── streamlit_app.py          # dashboard: Executive summary / Churn drivers / Ask your data
├── colab_run.ipynb           # run everything in Google Colab + free tunnel
├── requirements.txt
├── src/
│   ├── make_sample_data.py   # realistic, deliberately messy synthetic data
│   ├── pipeline.py           # clean -> SQLite -> RFM features -> churn label
│   ├── train_model.py        # LR + GB, imbalance handling, metrics, permutation importance
│   ├── ask_engine.py         # free "Ask your data" (TF-IDF + regex + difflib)
│   ├── sql_guard.py          # SQL guardrails (validator + read-only + authorizer)
│   ├── bootstrap.py          # builds whatever is missing (used by the app on first launch)
│   ├── kpis.py, charts.py, report.py, config.py
├── sql/kpis.sql              # KPI queries, each commented with its business insight
├── eval/questions.csv        # 30 questions + expected template
├── eval/run_eval.py          # reports real matching accuracy
├── tests/                    # pytest: guardrails, pipeline, model, ask engine
└── docs/                     # BEGINNER_GUIDE.md, memo.md
```

## Setup (nothing to install on your laptop)

### Option 1: Google Colab (testing)
1. Open <https://colab.research.google.com> → **File → Upload notebook** → `colab_run.ipynb`.
2. Run the cells top to bottom; upload `churn-insights.zip` when asked.
3. The notebook installs libraries *inside Colab*, generates data, builds the DB, trains the
   model, runs `pytest` and the eval, writes your real results into this README
   (`python -m src.report`) and gives you a link to the dashboard (Colab proxy or a free
   Cloudflare quick tunnel).

Commands it runs (also work in any Python 3.10+ environment):

```bash
pip install -r requirements.txt
python -m src.make_sample_data   # messy synthetic CSVs -> data/raw/
python -m src.pipeline           # clean, SQLite, features, churn label
python -m src.train_model        # models, metrics.json, model.joblib, churn_scores
python -m pytest                 # tests
python eval/run_eval.py          # ask-engine accuracy
python -m src.report             # write real results into README.md
streamlit run streamlit_app.py   # dashboard
```

### Option 2: Deploy for free (Streamlit Community Cloud)
1. Create a public GitHub repo and upload the *contents* of this folder (web upload is fine).
2. On <https://share.streamlit.io> → **Create app** → choose the repo, main file `streamlit_app.py` → **Deploy**.
3. No manual steps: on first launch the app generates data, builds the DB and trains the model
   (`st.cache_resource`), then caches query results per build (`st.cache_data`).
4. This project is deployed at the live demo link above.

### Use your own data
Put CSVs in `data/raw/` (delete the generated synthetic files first), then click
**Rebuild data & model** in the app sidebar or run `python -m src.bootstrap --force`.
- **Olist** (Kaggle): the `olist_*.csv` files + `product_category_name_translation.csv` are detected
  automatically (uses `customer_unique_id`, translated categories, review scores, delivery days).
- **Any orders file**: needs a customer id, an order date and an amount or unit price. Common names
  are mapped automatically (`CustomerID`, `InvoiceDate`, `UnitPrice`, `price`, `revenue`, `rating`,
  `customer_city`, `Country`...). Line-item files (several rows per invoice) are merged into orders.
  At least ~120 days of history are needed to measure 90-day churn.

## Results

The table below is from an actual run of this exact code on the default synthetic data
(seed 42, 2,500 customers), executed with pandas 2.2.3 / scikit-learn 1.6.1. Running
`python -m src.report` (the Colab notebook does it) regenerates it from **your** run; numbers
can differ slightly across library versions.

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

Supporting SQL findings from the same run (synthetic data):

| Finding | Evidence |
|---|---|
| Slow-delivery cities churn most | Lucknow 43.9%, Jaipur 42.6%, Kolkata 41.1% vs Pune 23.1%, Bengaluru 25.3% (avg delivery 6.6 / 6.0 / 4.9 days vs ~3) |
| Delivery speed | customers averaging 5-7 days delivery churn 39.8% vs 26.2% at 3-5 days |
| Reviews | churned customers averaged 3.45 stars vs 4.06 for retained |
| Acquisition channel | Paid Ads 38.5% churn vs Referral 23.8% and Organic 24.0% |
| Discount dependence | customers using discounts on 50%+ of orders churn 37.2% vs 17.2% for occasional users |
| Value concentration | Champions are 24.7% of customers but 48.0% of lifetime value; At Risk segment churned 54.8% vs Champions 1.6% |

## Business recommendations
(Full write-up in [docs/memo.md](docs/memo.md).)
1. **Fix delivery in Lucknow, Jaipur and Kolkata first**: they have the slowest delivery,
   lowest reviews and highest churn. A logistics SLA there is the most direct lever.
2. **Run a weekly retention call list** from the model's top-risk customers (download button in
   the Churn drivers tab). The riskiest 10% churn ~3.3x more than average, so effort is focused.
3. **Win back "At Risk" customers early**: high past value, long silence. Trigger outreach when
   recency passes ~60 days instead of waiting for 90.
4. **Shift acquisition budget from Paid Ads toward Referral**: referral customers churn far less.
5. **Cap blanket discounts**: heavy discount users have lower order values and churn more;
   prefer loyalty rewards tied to repeat purchases.
6. **Protect Champions** (nearly half of value): priority support and early access.

## How "Ask your data" works (free, no LLM)
1. **Extract parameters** with regex and fuzzy matching (`difflib`): top N, year, month,
   city (handles typos like "mumbay" and aliases like "Bangalore"), category.
2. **Replace them with placeholders** ("top 5 customers in Mumbai" → `top num customer in cityname`)
   and normalise synonyms (sales→revenue, clients→customer, attrition→churn).
3. **Match** against ~170 example phrasings of 27 parameterised SQL templates using TF-IDF cosine
   similarity (word 1-2 grams for meaning + character 3-5 grams for typos).
4. **Answer or suggest**: confidence ≥ 0.40 → run the SQL read-only and show the SQL, the parameters,
   the table and an automatic chart. Lower → show the 3 closest questions instead of guessing.
5. **Never crash**: every error becomes a friendly message with suggestions.

**Guardrails** (`src/sql_guard.py`, tested in `tests/test_guardrails.py`): one statement only,
must start with SELECT/WITH, write/DDL/admin keywords rejected (comments and strings ignored while
checking), values passed as bound parameters, DB opened with `mode=ro` + `PRAGMA query_only`, and a
SQLite authorizer that denies anything except reads. Plus a row cap and a query timeout.

## Limitations
- **Synthetic data with planted drivers.** The model finds what we planted, so AUC (0.94) is much
  higher than you should expect on real data. Recency dominates because churned customers had
  already slowed down before the cutoff.
- **Olist** customers rarely buy twice (~97% one-time buyers), so 90-day churn there is extremely high
  and the model mostly learns recency; a longer window or "second purchase" target suits it better.
- **Correlation, not causation.** "Never uses discounts" customers also churn a lot because many of
  them are one- or two-order customers. Drivers need A/B tests before big decisions.
- **One snapshot.** A single cutoff date; no time-based cross-validation across several cutoffs.
- **Ask-your-data is template-based.** It can only answer the 27 question types it knows. The
  30-question eval set was written by the same author as the templates and was used during
  development, so real-world accuracy will be lower. Fuzzy matching can still mis-read rare words.
- Probabilities are not calibrated; the 0.5 threshold is not tuned to a business cost.

## Future work
- Rolling cutoffs (backtesting) and probability calibration; choose the threshold from the cost of
  a retention offer vs. the value of a saved customer.
- Uplift modelling to target customers who are *persuadable*, not just at risk.
- Customer lifetime value (BG/NBD + Gamma-Gamma) to rank by value at risk.
- Grow the question library from logged unanswered questions; add multi-filter comparisons.
- Scheduled refresh (GitHub Actions) and a proper warehouse (DuckDB/Postgres) for larger data.

## Tests
`python -m pytest` runs 117 tests: guardrails (allowed/blocked SQL, injection, read-only connection),
pipeline (cleaning, churn band 20-40%, no leakage, label window, generic CSV and Olist loaders),
model outputs, every SQL template with and without filters, parameter extraction, low-confidence
suggestions and "never crashes" inputs.

## License
No license file is included yet; add one (MIT is common for portfolios) before publishing.
The demo data is synthetic; Olist data, if you use it, is under its own Kaggle license.