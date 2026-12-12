"""FREE "Ask your data": plain-English questions -> safe SQL. No LLM, no API key.

How it works
  1. Parse the question: pull out parameters with regex + fuzzy matching
     (top N, year, month, city, category) and replace them with placeholder
     words ("top 5 customers in Mumbai" -> "top num customer in cityname").
  2. Match: compare the placeholder sentence with example phrasings of ~27
     SQL templates using TF-IDF cosine similarity (word n-grams for meaning,
     character n-grams to survive typos).
  3. If the best match is confident, run that template's parameterised SQL on
     a read-only connection and return the SQL, the table and a chart spec.
     If not, return the 3 closest example questions instead of guessing.
  4. answer() never raises: every failure becomes a friendly message.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import DB_PATH
from src.sql_guard import run_readonly_query

CONFIDENCE_THRESHOLD = 0.40
FUZZY_CUTOFF = 0.80          # difflib ratio for words of 6+ letters: "mumbay" vs "mumbai" = 0.83
FUZZY_CUTOFF_SHORT = 0.88    # short words must be near-exact: "boost" vs "books" = 0.80 is rejected
WORD_WEIGHT, CHAR_WEIGHT = 0.6, 0.4
MAX_QUESTION_CHARS = 300
PARAM_KEYS = ("year", "month", "city", "category", "limit")

ORDER_FILTERS = """(:year IS NULL OR substr(order_date, 1, 4) = :year)
  AND (:month IS NULL OR substr(order_date, 6, 2) = :month)
  AND (:city IS NULL OR city = :city)
  AND (:category IS NULL OR category = :category)"""


@dataclass
class Template:
    id: str
    title: str
    question: str                 # canonical question shown as a suggestion
    examples: list[str]           # other phrasings (placeholders: cityname, categoryname, yearnum, monthname, num)
    sql: str
    params: tuple = ()            # which extracted parameters this template uses
    chart: dict | None = None
    default_limit: int = 10


TEMPLATES: list[Template] = [
    Template(
        "total_revenue", "Total revenue", "What is our total revenue?",
        ["How much revenue did we make?", "Revenue in yearnum", "Total sales in yearnum", "How much did cityname generate in revenue?",
         "Total revenue for categoryname", "Revenue in monthname yearnum", "What was the overall turnover?"],
        f"""SELECT ROUND(SUM(amount), 2) AS total_revenue,
       COUNT(*) AS orders,
       COUNT(DISTINCT customer_id) AS customers,
       ROUND(AVG(amount), 2) AS avg_order_value
FROM orders
WHERE {ORDER_FILTERS}""",
        ("year", "month", "city", "category")),
    Template(
        "revenue_by_month", "Revenue by month", "Show monthly revenue",
        ["Revenue by month", "Monthly revenue in yearnum", "Show the revenue trend over time", "How is revenue trending month by month in yearnum?",
         "Monthly sales for cityname", "Revenue per month for categoryname", "Month on month revenue growth"],
        f"""SELECT order_month AS month,
       ROUND(SUM(amount), 2) AS revenue,
       COUNT(*) AS orders
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY order_month
ORDER BY order_month""",
        ("year", "city", "category"), {"type": "line", "x": "month", "y": "revenue"}),
    Template(
        "revenue_by_category", "Revenue by category", "Which categories bring in the most revenue?",
        ["Revenue by category", "Sales split by product category", "Category wise revenue in yearnum",
         "Revenue per category in cityname", "How much revenue does each category make?"],
        f"""SELECT category,
       ROUND(SUM(amount), 2) AS revenue,
       COUNT(*) AS orders,
       ROUND(100.0 * SUM(amount) / SUM(SUM(amount)) OVER (), 1) AS revenue_share_pct
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY category
ORDER BY revenue DESC
LIMIT :limit""",
        ("year", "month", "city", "limit"), {"type": "bar", "x": "category", "y": "revenue"}, 50),
    Template(
        "revenue_by_city", "Revenue by city", "Which cities generate the most revenue?",
        ["Revenue by city", "City wise sales", "Revenue per city for categoryname", "Top num cities by revenue",
         "Sales in each city in yearnum"],
        f"""SELECT city,
       ROUND(SUM(amount), 2) AS revenue,
       COUNT(DISTINCT customer_id) AS customers,
       ROUND(100.0 * SUM(amount) / SUM(SUM(amount)) OVER (), 1) AS revenue_share_pct
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY city
ORDER BY revenue DESC
LIMIT :limit""",
        ("year", "month", "category", "limit"), {"type": "bar", "x": "city", "y": "revenue"}, 50),
    Template(
        "top_customers", "Top customers by revenue", "Who are our top 10 customers by revenue?",
        ["Top num customers", "Who are our best customers?", "Highest spending customers",
         "Top num customers in cityname", "Biggest buyers by revenue in yearnum", "Most valuable customers"],
        f"""SELECT customer_id,
       city,
       COUNT(*) AS orders,
       ROUND(SUM(amount), 2) AS revenue
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY customer_id, city
ORDER BY revenue DESC
LIMIT :limit""",
        ("year", "month", "city", "category", "limit"), {"type": "bar", "x": "customer_id", "y": "revenue"}),
    Template(
        "category_ranking", "Category ranking per year", "Rank categories by revenue each year",
        ["Category ranking", "Top num categories", "Best selling categories ranked",
         "Which category ranks first in yearnum?", "Category rank and revenue share"],
        """WITH cat AS (
    SELECT substr(order_date, 1, 4) AS year, category, SUM(amount) AS revenue
    FROM orders
    WHERE (:year IS NULL OR substr(order_date, 1, 4) = :year)
      AND (:city IS NULL OR city = :city)
    GROUP BY year, category
), ranked AS (
    SELECT year, category, ROUND(revenue, 2) AS revenue,
           RANK() OVER (PARTITION BY year ORDER BY revenue DESC) AS rank_in_year,
           ROUND(100.0 * revenue / SUM(revenue) OVER (PARTITION BY year), 1) AS share_pct
    FROM cat
)
SELECT * FROM ranked
WHERE rank_in_year <= :limit
ORDER BY year, rank_in_year""",
        ("year", "city", "limit"), {"type": "bar", "x": "category", "y": "revenue", "color": "year"}),
    Template(
        "orders_by_month", "Orders per month", "How many orders do we get each month?",
        ["Number of orders per month", "Order volume trend", "Monthly order count in yearnum",
         "Count of orders by month for cityname"],
        f"""SELECT order_month AS month,
       COUNT(*) AS orders,
       COUNT(DISTINCT customer_id) AS unique_customers
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY order_month
ORDER BY order_month""",
        ("year", "city", "category"), {"type": "line", "x": "month", "y": "orders"}),
    Template(
        "aov_by_month", "Average order value by month", "What is our average order value over time?",
        ["Average order value by month", "AOV trend", "How has the average basket size changed over time?",
         "Average order value in yearnum", "What is our average order value?"],
        f"""SELECT order_month AS month,
       ROUND(AVG(amount), 2) AS avg_order_value,
       COUNT(*) AS orders
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY order_month
ORDER BY order_month""",
        ("year", "city", "category"), {"type": "line", "x": "month", "y": "avg_order_value"}),
    Template(
        "aov_by_city", "Average order value by city", "Which city has the highest average order value?",
        ["Average order value by city", "AOV per city", "Basket size by city"],
        f"""SELECT city,
       ROUND(AVG(amount), 2) AS avg_order_value,
       COUNT(*) AS orders
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY city
ORDER BY avg_order_value DESC""",
        ("year", "month", "category"), {"type": "bar", "x": "city", "y": "avg_order_value"}),
    Template(
        "aov_by_category", "Average order value by category", "Which category has the highest average order value?",
        ["Average order value by category", "AOV per product category", "Which category has the biggest basket size?"],
        f"""SELECT category,
       ROUND(AVG(amount), 2) AS avg_order_value,
       COUNT(*) AS orders
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY category
ORDER BY avg_order_value DESC""",
        ("year", "month", "city"), {"type": "bar", "x": "category", "y": "avg_order_value"}),
    Template(
        "churn_rate_overall", "Churn rate", "What is our churn rate?",
        ["How many customers churned?", "What percentage of customers did we lose?", "Overall customer churn",
         "Churn rate in cityname", "Churn rate for categoryname customers"],
        """SELECT COUNT(*) AS customers,
       SUM(churned) AS churned_customers,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
       MIN(as_of_date) AS cutoff_date
FROM customer_features
WHERE (:city IS NULL OR city = :city)
  AND (:category IS NULL OR top_category = :category)""",
        ("city", "category")),
    Template(
        "churn_by_city", "Churn rate by city", "Which city has the highest churn rate?",
        ["Churn rate by city", "Which city loses the most customers?", "City wise churn", "Customer attrition per city"],
        """SELECT city,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM customer_features
WHERE (:category IS NULL OR top_category = :category)
GROUP BY city
HAVING COUNT(*) >= 5
ORDER BY churn_rate_pct DESC""",
        ("category",), {"type": "bar", "x": "city", "y": "churn_rate_pct"}),
    Template(
        "churn_by_segment", "Churn rate by RFM segment", "Which customer segments churn the most?",
        ["Churn rate by RFM segment", "Churn per customer segment", "Segment wise churn"],
        """SELECT segment,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM customer_features
WHERE (:city IS NULL OR city = :city)
GROUP BY segment
ORDER BY churn_rate_pct DESC""",
        ("city",), {"type": "bar", "x": "segment", "y": "churn_rate_pct"}),
    Template(
        "churn_by_category", "Churn rate by favourite category", "Customers of which category churn the most?",
        ["Churn rate by favourite category", "Churn by category", "Which product category has the highest churn?"],
        """SELECT top_category AS category,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM customer_features
WHERE (:city IS NULL OR city = :city)
GROUP BY top_category
HAVING COUNT(*) >= 5
ORDER BY churn_rate_pct DESC""",
        ("city",), {"type": "bar", "x": "category", "y": "churn_rate_pct"}),
    Template(
        "churn_by_channel", "Churn rate by acquisition channel", "Which acquisition channel brings customers who churn?",
        ["Churn by acquisition channel", "Do paid ads customers churn more?", "Churn rate per marketing channel"],
        """SELECT acquisition_channel AS channel,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
       ROUND(AVG(monetary), 2) AS avg_spend
FROM customer_features
WHERE (:city IS NULL OR city = :city)
GROUP BY acquisition_channel
ORDER BY churn_rate_pct DESC""",
        ("city",), {"type": "bar", "x": "channel", "y": "churn_rate_pct"}),
    Template(
        "discount_impact", "Discount impact on orders", "How do discounts affect order value?",
        ["Impact of discounts on order value", "Do discounts increase sales?", "Revenue by discount level",
         "Discount analysis"],
        f"""SELECT CASE WHEN discount_pct = 0 THEN '0% (no discount)'
            WHEN discount_pct <= 10 THEN '1-10%'
            WHEN discount_pct <= 20 THEN '11-20%'
            ELSE '21%+' END AS discount_band,
       COUNT(*) AS orders,
       ROUND(SUM(amount), 2) AS revenue,
       ROUND(AVG(amount), 2) AS avg_order_value,
       ROUND(AVG(quantity), 2) AS avg_items,
       ROUND(AVG(review_score), 2) AS avg_review
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY discount_band
ORDER BY MIN(discount_pct)""",
        ("year", "month", "city", "category"), {"type": "bar", "x": "discount_band", "y": "avg_order_value"}),
    Template(
        "discount_vs_churn", "Churn by discount dependence", "Do customers who rely on discounts churn more?",
        ["Do discount hunters churn more?", "Churn rate by discount usage",
         "Are customers who use coupons more likely to churn?", "Discount dependence vs churn"],
        """SELECT CASE WHEN discount_share = 0 THEN '1. Never uses discounts'
            WHEN discount_share < 0.5 THEN '2. Sometimes (under 50% of orders)'
            ELSE '3. Mostly (50%+ of orders)' END AS discount_usage,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
       ROUND(AVG(avg_order_value), 2) AS avg_order_value
FROM customer_features
WHERE (:city IS NULL OR city = :city)
GROUP BY discount_usage
ORDER BY discount_usage""",
        ("city",), {"type": "bar", "x": "discount_usage", "y": "churn_rate_pct"}),
    Template(
        "cohort_retention", "Cohort retention", "Show retention by monthly cohort",
        ["Cohort retention", "Retention by signup cohort", "How many customers come back after their first month?",
         "Monthly cohort analysis for yearnum", "Customer retention by cohort month"],
        """WITH first_orders AS (
    SELECT customer_id, MIN(order_month) AS cohort_month
    FROM orders GROUP BY customer_id
), activity AS (
    SELECT DISTINCT o.customer_id, f.cohort_month,
           (CAST(substr(o.order_month, 1, 4) AS INTEGER) - CAST(substr(f.cohort_month, 1, 4) AS INTEGER)) * 12
           + (CAST(substr(o.order_month, 6, 2) AS INTEGER) - CAST(substr(f.cohort_month, 6, 2) AS INTEGER))
             AS month_number
    FROM orders o JOIN first_orders f ON f.customer_id = o.customer_id
), sizes AS (
    SELECT cohort_month, COUNT(*) AS cohort_customers FROM first_orders GROUP BY cohort_month
)
SELECT a.cohort_month, a.month_number, COUNT(*) AS active_customers, s.cohort_customers,
       ROUND(100.0 * COUNT(*) / s.cohort_customers, 1) AS retention_pct
FROM activity a JOIN sizes s ON s.cohort_month = a.cohort_month
WHERE a.month_number BETWEEN 0 AND 12
  AND (:year IS NULL OR substr(a.cohort_month, 1, 4) = :year)
GROUP BY a.cohort_month, a.month_number, s.cohort_customers
ORDER BY a.cohort_month, a.month_number""",
        ("year",), {"type": "heatmap", "index": "cohort_month", "columns": "month_number", "values": "retention_pct"}),
    Template(
        "new_customers_by_month", "New customers per month", "How many new customers do we acquire each month?",
        ["New customers per month", "Customer acquisition trend", "First time buyers by month in yearnum"],
        """WITH firsts AS (
    SELECT customer_id, MIN(order_month) AS first_month
    FROM orders
    WHERE (:city IS NULL OR city = :city)
    GROUP BY customer_id
)
SELECT first_month AS month, COUNT(*) AS new_customers
FROM firsts
WHERE (:year IS NULL OR substr(first_month, 1, 4) = :year)
GROUP BY first_month
ORDER BY first_month""",
        ("year", "city"), {"type": "bar", "x": "month", "y": "new_customers"}),
    Template(
        "rfm_segments", "RFM segments", "Show customers by RFM segment",
        ["Customer segments", "RFM segmentation", "How many customers are champions?", "Segment breakdown"],
        """SELECT segment,
       COUNT(*) AS customers,
       ROUND(AVG(recency_days), 0) AS avg_days_since_last_order,
       ROUND(AVG(frequency), 1) AS avg_orders,
       ROUND(AVG(monetary), 2) AS avg_lifetime_value
FROM current_features
WHERE (:city IS NULL OR city = :city)
GROUP BY segment
ORDER BY customers DESC""",
        ("city",), {"type": "bar", "x": "segment", "y": "customers"}),
    Template(
        "at_risk_customers", "Customers most likely to churn", "Which customers are most likely to churn?",
        ["Which customers are at risk?", "Top num customers likely to churn",
         "Customers with the highest churn probability in cityname", "Who might leave next?", "At risk customers list"],
        """SELECT customer_id, city, segment, recency_days, frequency AS orders,
       ROUND(monetary, 2) AS lifetime_value,
       ROUND(churn_probability, 3) AS churn_probability, risk_band
FROM churn_scores
WHERE recency_days <= 180
  AND (:city IS NULL OR city = :city)
ORDER BY churn_probability DESC, monetary DESC
LIMIT :limit""",
        ("city", "limit"), {"type": "bar", "x": "customer_id", "y": "churn_probability"}),
    Template(
        "delivery_vs_churn", "Churn by delivery speed", "Does slow delivery increase churn?",
        ["Churn rate by delivery time", "Delivery days vs churn", "Do late deliveries make customers leave?"],
        """SELECT CASE WHEN avg_delivery_days <= 3 THEN '1. Up to 3 days'
            WHEN avg_delivery_days <= 5 THEN '2. 3-5 days'
            WHEN avg_delivery_days <= 7 THEN '3. 5-7 days'
            ELSE '4. Over 7 days' END AS avg_delivery,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
       ROUND(AVG(avg_review_score), 2) AS avg_review
FROM customer_features
WHERE avg_delivery_days IS NOT NULL
  AND (:city IS NULL OR city = :city)
GROUP BY avg_delivery
ORDER BY avg_delivery""",
        ("city",), {"type": "bar", "x": "avg_delivery", "y": "churn_rate_pct"}),
    Template(
        "review_by_city", "Reviews and delivery by city", "Which city has the worst reviews?",
        ["Average review score by city", "Customer satisfaction by city", "Which city has the slowest delivery?",
         "Ratings and delivery speed per city"],
        f"""SELECT city,
       ROUND(AVG(review_score), 2) AS avg_review,
       ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
       COUNT(*) AS orders
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY city
ORDER BY avg_review ASC""",
        ("year", "month", "category"), {"type": "bar", "x": "city", "y": "avg_review"}),
    Template(
        "repeat_purchase_rate", "Repeat purchase rate", "What share of customers buy more than once?",
        ["Repeat purchase rate", "How many customers are repeat buyers?", "Returning customer rate"],
        """WITH c AS (
    SELECT customer_id, COUNT(*) AS n_orders
    FROM orders
    WHERE (:year IS NULL OR substr(order_date, 1, 4) = :year)
      AND (:city IS NULL OR city = :city)
    GROUP BY customer_id
)
SELECT COUNT(*) AS customers,
       SUM(CASE WHEN n_orders > 1 THEN 1 ELSE 0 END) AS repeat_customers,
       ROUND(100.0 * SUM(CASE WHEN n_orders > 1 THEN 1 ELSE 0 END) / COUNT(*), 1) AS repeat_rate_pct,
       ROUND(AVG(n_orders), 2) AS avg_orders_per_customer
FROM c""",
        ("year", "city")),
    Template(
        "customers_by_city", "Customers per city", "How many customers do we have in each city?",
        ["Customer count by city", "Where are our customers located?", "Number of customers per city"],
        """SELECT city,
       COUNT(*) AS customers,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct
FROM customers
GROUP BY city
ORDER BY customers DESC
LIMIT :limit""",
        ("limit",), {"type": "bar", "x": "city", "y": "customers"}, 50),
    Template(
        "payment_method_mix", "Payment method mix", "How do customers pay?",
        ["Revenue by payment method", "Payment mode split", "Share of cash on delivery orders"],
        f"""SELECT payment_method,
       COUNT(*) AS orders,
       ROUND(SUM(amount), 2) AS revenue,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_of_orders_pct
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY payment_method
ORDER BY orders DESC""",
        ("year", "month", "city", "category"), {"type": "bar", "x": "payment_method", "y": "orders"}),
    Template(
        "peak_months", "Best months by revenue", "Which month had the highest revenue?",
        ["Best months for sales", "Best month for revenue", "Top num months by revenue",
         "Peak sales month in yearnum"],
        f"""SELECT order_month AS month,
       ROUND(SUM(amount), 2) AS revenue,
       COUNT(*) AS orders
FROM orders
WHERE {ORDER_FILTERS}
GROUP BY order_month
ORDER BY revenue DESC
LIMIT :limit""",
        ("year", "city", "category", "limit"), {"type": "bar", "x": "month", "y": "revenue"}, 5),
]

# ----------------------------------------------------------------------------- text normalisation
MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9,
    "sep": 9, "sept": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "fifty": 50, "hundred": 100}
LIMIT_CUES = {"top", "best", "first", "largest", "biggest", "highest", "lowest", "worst", "bottom", "list"}
LIMIT_NOUNS = {"customer", "customers", "client", "clients", "buyer", "buyers", "category", "categories",
               "city", "cities", "month", "months", "user", "users", "people", "shoppers", "spenders"}
CITY_ALIASES = {"bangalore": "bengaluru", "bombay": "mumbai", "calcutta": "kolkata", "madras": "chennai",
                "new delhi": "delhi", "gurgaon": "gurugram"}

PHRASES = [
    (r"(in|for) (each|every)( of)?", "by"),
    (r"average order values?|avg order values?|average basket( size)?|basket sizes?|average order size|order values?",
     "aov"),
    (r"over time|month by month|month on month|month over month", "trend"),
    (r"how many|number of|count of", "count"),
    (r"likely to (churn|leave)|at risk|going to leave|about to leave|might leave|will leave|churn probability",
     "risk"),
    (r"come back|came back|coming back|stay active", "retention"),
    (r"more than once|buy again|bought again|order again|second order", "repeat"),
    (r"payment (methods?|modes?|types?|options?)|pay with", "payment"),
    (r"acquisition channels?|marketing channels?|traffic sources?|paid ads|paid advertising", "channel"),
    (r"delivery (times?|speed|days)|shipping times?|slow delivery|late deliver(y|ies)", "delivery"),
    (r"customer satisfaction", "review"),
    (r"top selling|best selling", "top"),
    (r"lifetime value|\bclv\b|\bltv\b", "revenue"),
    (r"cash on delivery", "cod"),
]
SYNONYMS = {
    "sales": "revenue", "sale": "revenue", "turnover": "revenue", "income": "revenue", "gmv": "revenue",
    "earnings": "revenue", "earn": "revenue", "earned": "revenue", "money": "revenue", "spend": "revenue",
    "spending": "revenue", "spent": "revenue",
    "customers": "customer", "clients": "customer", "client": "customer", "buyers": "customer",
    "buyer": "customer", "shoppers": "customer", "shopper": "customer", "users": "customer", "user": "customer",
    "consumers": "customer", "people": "customer", "spenders": "customer",
    "churned": "churn", "churning": "churn", "churns": "churn", "attrition": "churn", "leaving": "churn",
    "leave": "churn", "left": "churn", "lost": "churn", "lose": "churn", "loses": "churn", "losing": "churn",
    "quit": "churn",
    "cities": "city", "town": "city", "towns": "city", "location": "city", "locations": "city",
    "located": "city", "region": "city", "regions": "city",
    "categories": "category", "products": "category", "product": "category", "departments": "category",
    "department": "category",
    "months": "month", "monthly": "month",
    "orders": "order", "purchases": "order", "purchase": "order", "transactions": "order",
    "transaction": "order",
    "discounts": "discount", "discounted": "discount", "coupon": "discount", "coupons": "discount",
    "promo": "discount", "promos": "discount", "promotion": "discount", "promotions": "discount",
    "offers": "discount", "deals": "discount",
    "segments": "segment", "segmentation": "segment", "rfm": "segment",
    "reviews": "review", "rating": "review", "ratings": "review", "stars": "review", "satisfied": "review",
    "payments": "payment", "pay": "payment",
    "channels": "channel",
    "deliveries": "delivery", "shipping": "delivery", "shipment": "delivery",
    "cohorts": "cohort", "retained": "retention", "retain": "retention",
    "returning": "repeat", "repeats": "repeat",
    "biggest": "top", "largest": "top", "best": "top", "highest": "top", "peak": "top",
    "per": "by", "each": "by", "every": "by", "wise": "by", "across": "by", "split": "by",
    "breakdown": "by",
    "percentage": "rate", "percent": "rate", "share": "rate", "fraction": "rate", "proportion": "rate",
    "ranking": "rank", "ranked": "rank", "ranks": "rank",
    "trending": "trend",
}
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "of", "to", "for", "me", "show", "give",
    "tell", "please", "our", "we", "us", "do", "does", "did", "i", "you", "what", "which", "how", "can",
    "could", "would", "should", "and", "or", "on", "with", "from", "there", "that", "this", "these",
    "those", "it", "its", "their", "they", "have", "has", "had", "get", "got", "see", "much", "make",
    "made", "generate", "generated", "bring", "brings", "s", "so", "at", "as", "about", "any", "some",
    "who", "whose", "want", "know", "find", "display", "into", "all", "my", "your", "here", "now",
}
# words that must never be read as a city/category name
DOMAIN_WORDS = set(SYNONYMS) | set(SYNONYMS.values()) | STOPWORDS | {
    "revenue", "customer", "category", "city", "month", "order", "churn", "rate", "top", "total",
    "trend", "value", "average", "avg", "most", "least", "risk", "list", "cohort", "segment", "num",
    "cityname", "categoryname", "yearnum", "monthname", "in", "by", "year", "count", "worst", "lowest",
    "highest", "new", "first", "time", "last", "next", "more", "less", "than", "over", "under", "vs",
    "rank", "level", "impact", "growth", "volume", "analysis", "overall",
}


def _normalize(text: str) -> str:
    t = str(text).lower().replace("&", " and ").replace("'", "")
    t = re.sub(r"[^a-z0-9\-\s]", " ", t)
    return " ".join(t.split())


def _finish_tokens(text: str) -> list[str]:
    """Phrase synonyms -> word synonyms -> drop stopwords."""
    for pattern, replacement in PHRASES:
        text = re.sub(rf"\b(?:{pattern})\b", f" {replacement} ", text)
    out = []
    for tok in text.split():
        tok = SYNONYMS.get(tok, tok)
        if tok and tok not in STOPWORDS:
            out.append(tok)
    return out


def _build_entity_index(values) -> dict[str, str]:
    """Map normalised names (and unique distinctive words) to canonical values."""
    index: dict[str, str] = {}
    for v in values:
        if v is None:
            continue
        key = _normalize(v).replace("-", " ")
        if key and key != "unknown":
            index.setdefault(key, str(v))
    word_owner: dict[str, set] = {}
    for key, canonical in index.items():
        words = key.split()
        if len(words) > 1:
            for w in words:
                if len(w) >= 4 and w not in DOMAIN_WORDS and w not in STOPWORDS:
                    word_owner.setdefault(w, set()).add(canonical)
    for w, owners in word_owner.items():
        if len(owners) == 1 and w not in index:
            index[w] = next(iter(owners))
    for alias, target in CITY_ALIASES.items():
        if target in index and alias not in index:
            index[alias] = index[target]
    return index


def _extract_entity(tokens: list[str], index: dict[str, str], placeholder: str):
    if not index or not tokens:
        return tokens, None
    keys = list(index)
    max_n = min(4, max(len(k.split()) for k in keys))
    # exact match first (longest phrase wins)
    for n in range(max_n, 0, -1):
        for i in range(len(tokens) - n + 1):
            gram_tokens = tokens[i:i + n]
            gram = " ".join(gram_tokens)
            if n == 1 and (gram in DOMAIN_WORDS or len(gram) < 3):
                continue
            if gram in index:
                return tokens[:i] + [placeholder] + tokens[i + n:], index[gram]
    # then fuzzy match (typos such as "mumbay", "electronic")
    for n in range(max_n, 0, -1):
        for i in range(len(tokens) - n + 1):
            gram_tokens = tokens[i:i + n]
            if any(t in DOMAIN_WORDS or t.isdigit() for t in gram_tokens):
                continue
            gram = " ".join(gram_tokens)
            if len(gram) < 4:
                continue
            cutoff = FUZZY_CUTOFF if len(gram) >= 6 else FUZZY_CUTOFF_SHORT
            match = difflib.get_close_matches(gram, keys, n=1, cutoff=cutoff)
            if match:
                return tokens[:i] + [placeholder] + tokens[i + n:], index[match[0]]
    return tokens, None


# ----------------------------------------------------------------------------- engine
class AskEngine:
    def __init__(self, db_path: Path = DB_PATH, templates: list[Template] | None = None,
                 threshold: float = CONFIDENCE_THRESHOLD):
        self.db_path = Path(db_path)
        self.threshold = threshold
        self.templates = {t.id: t for t in (templates or TEMPLATES)}
        self.cities: list[str] = []
        self.categories: list[str] = []
        self.max_year: int | None = None
        self._load_vocabulary()
        self.city_index = _build_entity_index(self.cities)
        self.category_index = _build_entity_index(self.categories)

        docs, owners = [], []
        for t in self.templates.values():
            for text in [t.question, t.title, *t.examples]:
                docs.append(" ".join(_finish_tokens(_normalize(text).replace("-", " "))))
                owners.append(t.id)
        self._owners = np.array(owners)
        self._docs = docs
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.word_matrix = self.word_vec.fit_transform(docs)
        self.char_matrix = self.char_vec.fit_transform(docs)

    def _load_vocabulary(self) -> None:
        try:
            # most common first, so example questions use the biggest city / category
            self.cities = [c for c in run_readonly_query(
                self.db_path, "SELECT city FROM customers WHERE city IS NOT NULL "
                              "GROUP BY city ORDER BY COUNT(*) DESC")["city"]
                if str(c) != "Unknown"]
            self.categories = [c for c in run_readonly_query(
                self.db_path, "SELECT category FROM orders WHERE category IS NOT NULL "
                              "GROUP BY category ORDER BY SUM(amount) DESC")["category"]
                if str(c) != "Unknown"]
            year = run_readonly_query(self.db_path, "SELECT MAX(substr(order_date, 1, 4)) AS y FROM orders")["y"]
            self.max_year = int(year.iloc[0]) if len(year) and year.iloc[0] else None
        except Exception:  # missing DB: the engine still works, it just can't answer
            self.cities, self.categories, self.max_year = [], [], None

    # -- parsing -----------------------------------------------------------------
    def parse(self, question: str) -> tuple[str, dict]:
        """Return (placeholder_text, extracted_params)."""
        params: dict = {}
        text = _normalize(question)[:MAX_QUESTION_CHARS]

        m = re.search(r"\b((?:19|20)\d{2})-(0?[1-9]|1[0-2])\b", text)
        if m:
            params["year"], params["month"] = m.group(1), f"{int(m.group(2)):02d}"
            text = text[:m.start()] + " yearnum monthname " + text[m.end():]
        text = text.replace("-", " ")
        if self.max_year:
            if re.search(r"\bthis year\b", text):
                params.setdefault("year", str(self.max_year))
                text = re.sub(r"\bthis year\b", " yearnum ", text)
            if re.search(r"\blast year\b", text):
                params.setdefault("year", str(self.max_year - 1))
                text = re.sub(r"\blast year\b", " yearnum ", text)

        tokens = text.split()
        for i, tok in enumerate(tokens):
            if re.fullmatch(r"(19|20)\d{2}", tok):
                params.setdefault("year", tok)
                tokens[i] = "yearnum"
        for i, tok in enumerate(tokens):
            if tok in MONTHS:
                prev_tok = tokens[i - 1] if i else ""
                next_tok = tokens[i + 1] if i + 1 < len(tokens) else ""
                if tok == "may" and prev_tok not in {"in", "of", "during", "for"} and next_tok != "yearnum":
                    continue  # "may" as a verb
                if tok == "mar" and next_tok != "yearnum":
                    continue
                params.setdefault("month", f"{MONTHS[tok]:02d}")
                tokens[i] = "monthname"

        tokens, category = _extract_entity(tokens, self.category_index, "categoryname")
        if category:
            params["category"] = category
        tokens, city = _extract_entity(tokens, self.city_index, "cityname")
        if city:
            params["city"] = city

        for i, tok in enumerate(tokens):
            number = int(tok) if tok.isdigit() and len(tok) <= 3 else WORD_NUMBERS.get(tok)
            if number is None:
                continue
            prev_tok = tokens[i - 1] if i else ""
            following = tokens[i + 1:i + 4]
            if prev_tok in LIMIT_CUES or (following and (following[0] in LIMIT_CUES
                                                         or any(t in LIMIT_NOUNS for t in following))):
                params.setdefault("limit", max(1, min(int(number), 100)))
            tokens[i] = "num"

        return " ".join(_finish_tokens(" ".join(tokens))), params

    # -- matching ----------------------------------------------------------------
    def rank(self, processed: str) -> list[tuple[str, float]]:
        if not processed.strip():
            return [(tid, 0.0) for tid in self.templates]
        word_sim = (self.word_matrix @ self.word_vec.transform([processed]).T).toarray().ravel()
        char_sim = (self.char_matrix @ self.char_vec.transform([processed]).T).toarray().ravel()
        sims = WORD_WEIGHT * word_sim + CHAR_WEIGHT * char_sim
        best: dict[str, float] = {}
        for owner, score in zip(self._owners, sims):
            if score > best.get(owner, -1.0):
                best[owner] = float(score)
        return sorted(best.items(), key=lambda kv: kv[1], reverse=True)

    def example_questions(self) -> list[str]:
        city = self.cities[0] if self.cities else None
        category = self.categories[0] if self.categories else None
        questions = [
            "What is our total revenue?",
            f"Top 5 customers in {city}" if city else "Top 5 customers",
            "Churn rate by city",
            f"Monthly revenue for {category}" if category else "Show monthly revenue",
            "Do customers who rely on discounts churn more?",
            "Which customers are most likely to churn?",
        ]
        return questions

    def suggestions(self, ranked: list[tuple[str, float]], k: int = 3) -> list[str]:
        return [self.templates[tid].question for tid, _ in ranked[:k]]

    # -- answering ---------------------------------------------------------------
    def answer(self, question) -> dict:
        """Answer a question. Never raises; check result['status'] ('ok', 'suggest', 'error')."""
        result = {"status": "error", "question": question, "template_id": None, "title": None,
                  "confidence": 0.0, "params": {}, "sql": None, "sql_params": {}, "data": pd.DataFrame(),
                  "chart": None, "message": "", "suggestions": [], "alternatives": []}
        try:
            if question is None or not str(question).strip():
                result.update(status="suggest", message="Type a question, or try one of these:",
                              suggestions=self.example_questions()[:3])
                return result
            processed, params = self.parse(str(question))
            ranked = self.rank(processed)
            result["alternatives"] = [{"template_id": tid, "score": round(s, 3)} for tid, s in ranked[:3]]
            best_id, confidence = ranked[0]
            result["confidence"] = round(confidence, 3)
            result["processed"] = processed
            if confidence < self.threshold:
                result.update(status="suggest", suggestions=self.suggestions(ranked),
                              message="I'm not confident I understood that. Did you mean one of these?")
                return result

            template = self.templates[best_id]
            used = {k: v for k, v in params.items() if k in template.params}
            sql_params = {k: None for k in PARAM_KEYS}
            sql_params.update(used)
            sql_params["limit"] = int(used.get("limit", template.default_limit))
            data = run_readonly_query(self.db_path, template.sql, sql_params)
            ignored = sorted(set(params) - set(used))
            message = ""
            if ignored:
                message = "Note: this question type ignores " + ", ".join(
                    f"{k}={params[k]}" for k in ignored) + "."
            result.update(status="ok", template_id=best_id, title=template.title, params=used,
                          sql=template.sql, sql_params=sql_params, data=data, chart=template.chart,
                          message=message)
            return result
        except Exception as exc:  # never crash the app
            try:
                fallback = self.example_questions()[:3]
            except Exception:
                fallback = []
            result.update(status="error", suggestions=fallback,
                          message=f"Sorry, something went wrong answering that ({type(exc).__name__}: {exc}).")
            return result
