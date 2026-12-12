-- =====================================================================
-- Churn & Revenue Insights: KPI queries (SQLite)
--
-- Each query starts with "-- name: <id>" so the app can load it by name.
-- The comment lines right under it explain the business question it
-- answers ("insight"). Every query is a read-only SELECT / WITH statement
-- and is executed through src/sql_guard.py on a read-only connection.
--
-- Tables (built by src/pipeline.py):
--   orders            one row per clean order (order_date 'YYYY-MM-DD', order_month 'YYYY-MM')
--   customers         one row per customer (city, acquisition_channel, signup_date)
--   customer_features RFM + behaviour features at the churn CUTOFF date, plus churned (0/1)
--   current_features  the same features as of the latest date in the data (no label)
--   churn_scores      model churn probability for every customer (src/train_model.py)
-- =====================================================================

-- name: headline
-- insight: One-line health check of the business: how much we sold, how many
--   orders and customers, and how big a typical basket is (average order value).
SELECT ROUND(SUM(amount), 2)            AS total_revenue,
       COUNT(*)                         AS total_orders,
       COUNT(DISTINCT customer_id)      AS buying_customers,
       ROUND(SUM(amount) / COUNT(*), 2) AS avg_order_value,
       MIN(order_date)                  AS first_order_date,
       MAX(order_date)                  AS last_order_date
FROM orders;

-- name: monthly_revenue
-- insight: Is the business growing? Month-over-month growth (LAG window
--   function) and a 3-month moving average smooth out seasonal noise, so
--   leadership can tell a real slowdown from a single bad month.
WITH monthly AS (
    SELECT order_month,
           SUM(amount)                 AS revenue,
           COUNT(*)                    AS orders,
           COUNT(DISTINCT customer_id) AS customers
    FROM orders
    GROUP BY order_month
)
SELECT order_month AS month,
       ROUND(revenue, 2) AS revenue,
       orders,
       customers,
       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY order_month))
             / LAG(revenue) OVER (ORDER BY order_month), 1) AS mom_growth_pct,
       ROUND(AVG(revenue) OVER (ORDER BY order_month
                                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS revenue_3m_avg
FROM monthly
ORDER BY order_month;

-- name: category_ranking
-- insight: Which categories drive revenue each year? RANK() orders them inside
--   each year, revenue_share_pct shows concentration risk, and the running
--   cumulative share shows how few categories make up ~80% of revenue (Pareto).
WITH cat AS (
    SELECT substr(order_date, 1, 4) AS year,
           category,
           SUM(amount) AS revenue,
           COUNT(*)    AS orders
    FROM orders
    GROUP BY year, category
)
SELECT year,
       category,
       ROUND(revenue, 2) AS revenue,
       orders,
       RANK() OVER (PARTITION BY year ORDER BY revenue DESC) AS revenue_rank,
       ROUND(100.0 * revenue / SUM(revenue) OVER (PARTITION BY year), 1) AS revenue_share_pct,
       ROUND(100.0 * SUM(revenue) OVER (PARTITION BY year ORDER BY revenue DESC
                                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
             / SUM(revenue) OVER (PARTITION BY year), 1) AS cumulative_share_pct
FROM cat
ORDER BY year, revenue_rank;

-- name: city_revenue
-- insight: Where is the money? Revenue, customers and average order value per
--   city, ranked. Big cities with a low average order value are upsell targets;
--   small cities with high value are candidates for more marketing spend.
SELECT city,
       ROUND(SUM(amount), 2)                                     AS revenue,
       COUNT(DISTINCT customer_id)                               AS customers,
       ROUND(AVG(amount), 2)                                     AS avg_order_value,
       RANK() OVER (ORDER BY SUM(amount) DESC)                   AS revenue_rank,
       ROUND(100.0 * SUM(amount) / SUM(SUM(amount)) OVER (), 1)  AS revenue_share_pct
FROM orders
GROUP BY city
ORDER BY revenue DESC;

-- name: cohort_retention
-- insight: Do new customers stick? Customers are grouped by the month of their
--   first order (cohort); retention_pct is the share of each cohort that bought
--   again N months later. A steep drop after month 0 means onboarding and the
--   second purchase are the problem, not long-term loyalty.
WITH first_orders AS (
    SELECT customer_id, MIN(order_month) AS cohort_month
    FROM orders
    GROUP BY customer_id
),
activity AS (
    SELECT DISTINCT o.customer_id,
           f.cohort_month,
           (CAST(substr(o.order_month, 1, 4) AS INTEGER) - CAST(substr(f.cohort_month, 1, 4) AS INTEGER)) * 12
           + (CAST(substr(o.order_month, 6, 2) AS INTEGER) - CAST(substr(f.cohort_month, 6, 2) AS INTEGER))
             AS month_number
    FROM orders o
    JOIN first_orders f ON f.customer_id = o.customer_id
),
cohort_size AS (
    SELECT cohort_month, COUNT(*) AS cohort_customers
    FROM first_orders
    GROUP BY cohort_month
)
SELECT a.cohort_month,
       a.month_number,
       COUNT(*)            AS active_customers,
       cs.cohort_customers,
       ROUND(100.0 * COUNT(*) / cs.cohort_customers, 1) AS retention_pct
FROM activity a
JOIN cohort_size cs ON cs.cohort_month = a.cohort_month
WHERE a.month_number BETWEEN 0 AND 12
GROUP BY a.cohort_month, a.month_number, cs.cohort_customers
ORDER BY a.cohort_month, a.month_number;

-- name: rfm_segments
-- insight: Who are our customers today? RFM (Recency, Frequency, Monetary)
--   segments as of the latest date. Compare share of customers with share of
--   value: Champions are usually a small group holding a big slice of revenue,
--   and "At Risk" customers are valuable people who have gone quiet.
SELECT segment,
       COUNT(*)                                                     AS customers,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)           AS share_of_customers_pct,
       ROUND(AVG(recency_days), 0)                                  AS avg_days_since_last_order,
       ROUND(AVG(frequency), 1)                                     AS avg_orders,
       ROUND(AVG(monetary), 2)                                      AS avg_lifetime_value,
       ROUND(SUM(monetary), 2)                                      AS total_value,
       ROUND(100.0 * SUM(monetary) / SUM(SUM(monetary)) OVER (), 1) AS share_of_value_pct
FROM current_features
GROUP BY segment
ORDER BY total_value DESC;

-- name: segment_churn
-- insight: Which RFM segments actually churned in the 90 days after the cutoff?
--   This validates the segmentation: if "At Risk" and "Hibernating" do not churn
--   more than "Champions", the segment rules need rethinking.
SELECT segment,
       COUNT(*)                          AS customers,
       SUM(churned)                      AS churned_customers,
       ROUND(100.0 * AVG(churned), 1)    AS churn_rate_pct
FROM customer_features
GROUP BY segment
ORDER BY churn_rate_pct DESC;

-- name: churn_by_city
-- insight: Churn is often local (delivery partners, competition). Cities with
--   above-average churn are where to look at logistics and service first.
SELECT city,
       COUNT(*)                        AS customers,
       SUM(churned)                    AS churned_customers,
       ROUND(100.0 * AVG(churned), 1)  AS churn_rate_pct,
       ROUND(AVG(avg_delivery_days), 2) AS avg_delivery_days,
       ROUND(AVG(avg_review_score), 2)  AS avg_review_score
FROM customer_features
GROUP BY city
HAVING COUNT(*) >= 5
ORDER BY churn_rate_pct DESC;

-- name: at_risk_top20
-- insight: The 20 customers the model thinks are most likely to stop buying in
--   the next 90 days, among those who still bought in the last 180 days (still
--   reachable). This is the call list for the retention team.
SELECT customer_id,
       city,
       segment,
       recency_days,
       frequency                     AS orders,
       ROUND(monetary, 2)            AS lifetime_value,
       ROUND(churn_probability, 3)   AS churn_probability,
       risk_band
FROM churn_scores
WHERE recency_days <= 180
ORDER BY churn_probability DESC, monetary DESC
LIMIT 20;

-- name: all_scores
-- insight: Every customer with their churn probability, for export to a CRM.
SELECT customer_id,
       city,
       segment,
       top_category,
       recency_days,
       frequency                     AS orders,
       ROUND(monetary, 2)            AS lifetime_value,
       ROUND(avg_order_value, 2)     AS avg_order_value,
       ROUND(churn_probability, 4)   AS churn_probability,
       risk_band
FROM churn_scores
ORDER BY churn_probability DESC;
