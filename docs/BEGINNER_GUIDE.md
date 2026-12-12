# Beginner guide: what this project is, why it matters, and how to run it

You do **not** need to install anything on your laptop. You only need a web browser,
a free Google account (for Colab) and, if you want a permanent website, a free GitHub account.

---

## 1. Why this project? (the story you tell in an interview)

Every online shop has the same two questions:

1. **Why are customers leaving?** Getting a new customer costs far more than keeping an
   existing one, so knowing who is about to leave (to "churn") is worth real money.
2. **Where does the revenue come from?** Which cities, categories and customer groups
   matter most, and which ones are shrinking?

Leadership usually has a pile of messy transaction data and no clear answers.
This project shows you can go **from raw, messy data to decisions**:

| Skill employers look for | Where it is in this project |
|---|---|
| Data cleaning (pandas) | `src/pipeline.py`: duplicates, missing values, outliers, bad dates |
| SQL (including window functions) | `sql/kpis.sql`: growth, rankings, cohorts, RFM |
| Machine learning done properly | `src/train_model.py`: two models, imbalance handling, no data leakage |
| Explaining models | permutation feature importance, churned vs. retained comparison |
| A product people can use | `streamlit_app.py`: a 3-tab dashboard |
| "AI" features without paid APIs | `src/ask_engine.py`: plain-English questions turned into safe SQL |
| Engineering discipline | `tests/` (pytest), `eval/` (measured accuracy), guardrails |

---

## 2. How it works, step by step

```
messy CSVs ──► clean ──► SQLite database ──► features + churn label ──► model ──► dashboard
                                   │                                              ▲
                                   └────────── "Ask your data" (safe SQL) ────────┘
```

**Step 1: Data** (`src/make_sample_data.py`). We generate ~2,500 customers and ~34,000 orders
for an Indian e-commerce shop. The data is messy on purpose (like real life): missing prices,
duplicate rows, typos in city names ("  mumbai", "MUMBAI"), absurd quantities, broken dates.
We also *planted* reasons to churn (bad reviews, slow delivery in some cities, relying on
discounts, coming from paid ads, buying rarely), so we can check the analysis finds them.

**Step 2: Cleaning** (`src/pipeline.py`).
- *Dedupe*: rows loaded twice are removed.
- *Impute*: a missing price is filled with the typical price of that category (median).
- *Cap outliers*: a quantity of 120 is clearly a typo; values far above normal
  (more than 3 × the interquartile range above the 75th percentile) are pulled back down.
- *Standardise text*: "  mumbai " and "MUMBAI" both become "Mumbai".

**Step 3: Database.** Clean tables go into SQLite (`data/analytics.db`), a database that is just
a file. No server needed.

**Step 4: Churn definition, without cheating.** We pick a *cutoff date* (90 days before the last
order in the data).
- Everything the model learns from (how recently they bought, how often, how much, their
  reviews, delivery times, discount use) is computed **only from orders before the cutoff**.
- The *label* is: did they buy anything in the **90 days after** the cutoff? No → churned.

Using future information to predict the future is called **data leakage**. It makes models look
great in testing and fail in real life. Splitting time like this prevents it.

**Step 5: RFM.** A classic marketing segmentation: **R**ecency (days since last order),
**F**requency (number of orders), **M**onetary (total spend). Each gets a 1-5 score, and simple
rules turn scores into segments such as *Champions*, *Loyal*, *At Risk* and *Hibernating*.

**Step 6: Models** (`src/train_model.py`).
- *Logistic regression*: simple and explainable.
- *Gradient boosting*: many small decision trees; captures more complex patterns.
- *Class imbalance*: only ~30% churn, so we tell both models to weight churners more,
  otherwise they lazily predict "nobody churns".
- *Metrics* on customers the model never saw:
  - **AUC**: pick one churner and one loyal customer at random; how often does the model rank
    the churner as riskier? 0.5 = coin flip, 1.0 = perfect.
  - **Precision**: of the customers we flag, how many really churn? (wasted calls)
  - **Recall**: of the customers who really churn, how many did we flag? (missed customers)
  - **Confusion matrix**: the four counts behind precision and recall.
- *Permutation importance*: shuffle one column and see how much the model gets worse.
  Big drop = important driver.

**Step 7: Ask your data** (`src/ask_engine.py`). This is the "AI" feature, built for free:
1. Pull out details with simple rules: "top **5** customers in **Mumbai** in **2024**".
2. Replace them with placeholders: "top num customer in cityname in yearnum".
3. Compare that sentence with example questions for ~27 ready-made SQL queries, using
   **TF-IDF** (a way to turn text into numbers that weights rare, meaningful words more)
   and **cosine similarity** (how similar two of those number-lists are).
4. If the best match is good enough, run that SQL with the details plugged in safely.
   If not, show the 3 closest questions instead of guessing.

**Step 8: Guardrails** (`src/sql_guard.py`). Only a single `SELECT` can run, the database is
opened read-only, SQLite itself is told to refuse writes, and user values are passed as
parameters (never glued into SQL text), so "SQL injection" tricks do nothing.

**Step 9: Dashboard** (`streamlit_app.py`). Three tabs: Executive summary, Churn drivers
(with a CSV download of at-risk customers) and Ask your data. On first start it builds
everything automatically.

---

## 3. Run it in Google Colab (free, about 5 minutes)

1. Go to <https://colab.research.google.com> and sign in with a Google account.
2. **File → Upload notebook** → choose `colab_run.ipynb` from inside the ZIP
   (unzip the ZIP on your laptop first with right-click → *Extract All*; that is not installing anything).
3. Click the ▶ button on each cell, top to bottom.
   - The first cell asks you to upload a file: choose **churn-insights.zip**.
4. You will see: data generated → pipeline → model metrics → `passed` tests → eval accuracy.
5. The last cells start the dashboard and print a link. Click it.
   - Option A uses Colab's own link. If the page stays blank, use Option B (Cloudflare quick
     tunnel, free, no account).
   - The link stops working when you close Colab. For a permanent link, see the next section.

## 4. Put it online permanently (free): Streamlit Community Cloud

1. Create a free account at <https://github.com>.
2. Click **New repository**, name it `churn-insights`, set it **Public**, create it.
3. Click **uploading an existing file**, then drag in **everything inside** the unzipped
   `churn-insights` folder (not the folder itself, its contents, including the `src`, `sql`,
   `tests`, `eval`, `docs`, `data` folders). Click **Commit changes**.
   - Hidden files such as `.gitignore` may not show in your file browser; that is fine.
4. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app**.
5. Pick your repository, branch `main`, main file `streamlit_app.py`, click **Deploy**.
6. The first launch takes 1-3 minutes (it generates data and trains the model). After that,
   you have a public link to put on your CV and LinkedIn.

## 5. Use real data (optional)

Download the free **Olist Brazilian E-Commerce** dataset from Kaggle, put its CSV files in
`data/raw/` (delete the generated `orders.csv`, `customers.csv`, `SYNTHETIC_DATA.txt` first),
then run `python -m src.bootstrap --force` in Colab. Be aware: most Olist customers only ever buy
once, so churn will be very high there (see README, Limitations).

## 6. Glossary

- **Churn**: a customer stops buying.
- **Cohort**: a group of customers who started in the same month.
- **Retention**: share of a cohort still buying N months later.
- **AOV (average order value)**: revenue ÷ number of orders.
- **Window function (SQL)**: a calculation across related rows without collapsing them
  (e.g. rank categories inside each year, or compare a month with the previous month).
- **Data leakage**: accidentally letting the model see information it would not have at
  prediction time.
- **TF-IDF**: Term Frequency × Inverse Document Frequency; turns text into numbers.

## 7. Interview talking points

- "I defined churn with a cutoff date so features never see the label window. That avoids leakage."
- "Logistic regression and gradient boosting scored the same AUC (0.94), so by design I kept the
  simpler, explainable one: boosting only wins if it is better by more than 0.005 AUC."
- "Recency dominates the model, but the SQL analysis shows *actionable* drivers: slow-delivery
  cities, paid-ads customers and discount-dependent customers churn more."
- "The 'Ask your data' feature is free and offline. It's TF-IDF template matching with
  guardrails, and I measured it on 30 held-out questions instead of claiming it works."
- "Limitations: synthetic data, the planted drivers make the model look better than it would
  on real data, and the eval set is small and written by me."
