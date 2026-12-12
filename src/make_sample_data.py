"""Generate realistic, deliberately MESSY e-commerce data.

Why synthetic data?
  * It runs anywhere for free with no downloads.
  * We planted real churn drivers (bad reviews, slow delivery in some
    cities, discount dependence, paid-ads acquisition, low engagement),
    so we can check that the analysis and the model actually find them.

The data is messy on purpose: missing values, duplicate rows, outliers,
inconsistent text ("  mumbai", "MUMBAI"), returns with negative
quantities and unparseable dates. The pipeline has to clean all of it.

Run:  python -m src.make_sample_data            (writes data/raw/*.csv)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CHURN_WINDOW_DAYS, DEFAULT_N_CUSTOMERS, RANDOM_STATE, RAW_DIR

START = pd.Timestamp("2023-01-01")
END = pd.Timestamp("2024-12-31")

# city: (share of customers, extra delivery days -> slower cities churn more)
CITIES = {
    "Mumbai": (0.18, 0.0),
    "Delhi": (0.17, 0.5),
    "Bengaluru": (0.15, 0.0),
    "Hyderabad": (0.11, 0.5),
    "Chennai": (0.10, 1.0),
    "Kolkata": (0.08, 2.0),
    "Pune": (0.08, 0.5),
    "Ahmedabad": (0.06, 1.5),
    "Jaipur": (0.04, 3.0),
    "Lucknow": (0.03, 3.5),
}
# category: (popularity weight, typical unit price)
CATEGORIES = {
    "Electronics": (0.16, 9000.0),
    "Fashion": (0.22, 1400.0),
    "Home & Kitchen": (0.15, 1800.0),
    "Beauty": (0.12, 700.0),
    "Sports": (0.08, 2200.0),
    "Books": (0.09, 450.0),
    "Grocery": (0.12, 600.0),
    "Toys": (0.06, 1100.0),
}
# acquisition channel: (share, effect on churn log-odds)
CHANNELS = {
    "Organic": (0.35, -0.3),
    "Paid Ads": (0.30, 0.45),
    "Referral": (0.15, -0.6),
    "Social": (0.20, 0.2),
}
PAYMENT_METHODS = ["UPI", "Card", "Cash on Delivery", "Wallet"]
PAYMENT_WEIGHTS = [0.45, 0.25, 0.20, 0.10]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_intercept(core: np.ndarray, target: float) -> float:
    """Find the intercept that makes the average churn probability == target."""
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sigmoid(mid + core).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _norm(weights) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    return w / w.sum()


def generate_clean(n_customers: int = DEFAULT_N_CUSTOMERS, seed: int = RANDOM_STATE,
                   target_churn: float = 0.30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (customers, orders) before any mess is added."""
    rng = np.random.default_rng(seed)
    end_off = (END - START).days
    cutoff_off = end_off - CHURN_WINDOW_DAYS
    latest_signup = cutoff_off - 60

    city_names = list(CITIES)
    chan_names = list(CHANNELS)
    cat_names = list(CATEGORIES)
    cat_price = np.array([CATEGORIES[c][1] for c in cat_names])

    cities = rng.choice(city_names, size=n_customers, p=_norm([CITIES[c][0] for c in city_names]))
    channels = rng.choice(chan_names, size=n_customers, p=_norm([CHANNELS[c][0] for c in chan_names]))
    satisfaction = rng.normal(0, 1, n_customers)            # drives review scores
    discount_affinity = rng.beta(2, 5, n_customers)         # 0..1, how much they chase deals
    engagement = rng.lognormal(np.log(0.9), 0.55, n_customers)  # orders per 30 days
    city_delay = np.array([CITIES[c][1] for c in cities])
    channel_effect = np.array([CHANNELS[c][1] for c in channels])
    signup_off = rng.integers(0, latest_signup + 1, n_customers)

    # Planted churn drivers (log-odds). The intercept is calibrated so the
    # overall churn rate lands near target_churn (inside the 20-40% band).
    core = (
        -1.0 * satisfaction
        + 0.35 * city_delay
        + 2.5 * (discount_affinity - 0.29)
        + channel_effect
        - 0.7 * np.log(engagement)
    )
    churn_prob = _sigmoid(_calibrate_intercept(core, target_churn) + core)
    churned = rng.random(n_customers) < churn_prob

    cust_idx: list[np.ndarray] = []
    day_off: list[np.ndarray] = []
    for i in range(n_customers):
        start = int(signup_off[i])
        if churned[i]:
            first_possible = start + 14
            stop = first_possible + int(rng.integers(0, max(cutoff_off - first_possible, 0) + 1))
        else:
            stop = end_off
        pre_end = min(stop, cutoff_off)
        pre_days = max(pre_end - start, 1)
        n_pre = max(1, int(rng.poisson(engagement[i] * pre_days / 30)))
        days = np.minimum(start + rng.integers(0, pre_days + 1, n_pre), cutoff_off)
        parts = [days]
        if not churned[i]:
            # active customers buy at least once in the 90 days after the cutoff
            n_post = max(1, int(rng.poisson(engagement[i] * CHURN_WINDOW_DAYS / 30)))
            parts.append(cutoff_off + rng.integers(1, CHURN_WINDOW_DAYS + 1, n_post))
        all_days = np.concatenate(parts)
        day_off.append(all_days)
        cust_idx.append(np.full(len(all_days), i))

    cust = np.concatenate(cust_idx)
    days = np.concatenate(day_off)
    n_orders = len(cust)

    # Each customer prefers some categories over others.
    prefs = rng.dirichlet(_norm([CATEGORIES[c][0] for c in cat_names]) * 6, size=n_customers)
    cum = prefs[cust].cumsum(axis=1)
    cat_idx = np.minimum((rng.random(n_orders)[:, None] > cum).sum(axis=1), len(cat_names) - 1)

    quantity = rng.choice([1, 2, 3, 4], size=n_orders, p=[0.62, 0.24, 0.10, 0.04])
    unit_price = np.round(cat_price[cat_idx] * rng.lognormal(0, 0.45, n_orders), 2)
    disc_prob = np.clip(discount_affinity[cust] * 1.5, 0, 0.95)
    discount = np.where(rng.random(n_orders) < disc_prob,
                        rng.choice([5, 10, 15, 20, 25, 30, 40], size=n_orders), 0).astype(float)
    delivery = np.maximum(1, np.round(rng.normal(3.0 + city_delay[cust], 1.2))).astype(float)
    review = np.clip(np.round(3.9 + 0.8 * satisfaction[cust] - 0.3 * (delivery - 4)
                              + rng.normal(0, 0.7, n_orders)), 1, 5).astype(float)
    payment = rng.choice(PAYMENT_METHODS, size=n_orders, p=PAYMENT_WEIGHTS)
    amount = np.round(quantity * unit_price * (1 - discount / 100), 2)
    timestamps = (START + pd.to_timedelta(days, unit="D")
                  + pd.to_timedelta(rng.integers(0, 86400, n_orders), unit="s"))

    customer_ids = np.array([f"C{i + 1:05d}" for i in range(n_customers)])
    orders = pd.DataFrame({
        "customer_id": customer_ids[cust],
        "order_date": timestamps,
        "category": np.array(cat_names)[cat_idx],
        "quantity": quantity.astype("int64"),
        "unit_price": unit_price.astype(float),
        "discount_pct": discount,
        "amount": amount.astype(float),
        "delivery_days": delivery,
        "review_score": review,
        "payment_method": payment,
    }).sort_values("order_date").reset_index(drop=True)
    orders.insert(0, "order_id", [f"ORD{i + 1:07d}" for i in range(len(orders))])

    customers = pd.DataFrame({
        "customer_id": customer_ids,
        "signup_date": (START + pd.to_timedelta(signup_off, unit="D")).strftime("%Y-%m-%d"),
        "city": cities,
        "acquisition_channel": channels,
        "age": rng.integers(18, 66, n_customers),
    })
    return customers, orders


def make_messy(customers: pd.DataFrame, orders: pd.DataFrame,
               seed: int = RANDOM_STATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add the real-world mess the pipeline must handle."""
    rng = np.random.default_rng(seed + 1)
    orders = orders.copy().reset_index(drop=True)
    customers = customers.copy().reset_index(drop=True)
    orders["order_date"] = orders["order_date"].dt.strftime("%Y-%m-%d %H:%M:%S").astype(object)
    orders["category"] = orders["category"].astype(object)
    customers["city"] = customers["city"].astype(object)
    n = len(orders)

    def pick(frac: float, size: int = n) -> np.ndarray:
        return rng.choice(size, size=max(1, int(frac * size)), replace=False)

    # Missing values
    idx = pick(0.03)
    orders.loc[idx, ["unit_price", "amount"]] = np.nan
    orders.loc[pick(0.02), "category"] = np.nan
    orders.loc[pick(0.04), "discount_pct"] = np.nan
    orders.loc[pick(0.03), "review_score"] = np.nan
    orders.loc[pick(0.01), "delivery_days"] = np.nan
    # Inconsistent text
    idx = pick(0.05)
    orders.loc[idx, "category"] = [
        (f"  {c.lower()} " if k % 2 else c.upper()) if isinstance(c, str) else c
        for k, c in enumerate(orders.loc[idx, "category"])
    ]
    # Outliers (data-entry errors) and returns
    idx = pick(0.005)
    orders.loc[idx, "unit_price"] = orders.loc[idx, "unit_price"] * rng.uniform(20, 60, len(idx))
    orders["quantity"] = orders["quantity"].astype("int64")
    idx = pick(0.003)
    orders.loc[idx, "quantity"] = rng.integers(50, 121, len(idx)).astype("int64")
    idx = pick(0.002)
    orders.loc[idx, "quantity"] = -1
    ok = orders["unit_price"].notna()
    orders.loc[ok, "amount"] = np.round(
        orders.loc[ok, "quantity"] * orders.loc[ok, "unit_price"]
        * (1 - orders.loc[ok, "discount_pct"].fillna(0) / 100), 2)
    # Broken dates
    orders.loc[pick(0.002), "order_date"] = "not_a_date"
    # Exact duplicate rows (double-loaded records)
    orders = pd.concat([orders, orders.sample(frac=0.02, random_state=seed)], ignore_index=True)
    orders = orders.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    m = len(customers)
    customers.loc[pick(0.02, m), "city"] = np.nan
    idx = pick(0.08, m)
    customers.loc[idx, "city"] = [
        (f" {c.lower()}  " if k % 2 else c.upper()) if isinstance(c, str) else c
        for k, c in enumerate(customers.loc[idx, "city"])
    ]
    customers = pd.concat([customers, customers.sample(frac=0.01, random_state=seed)], ignore_index=True)
    return customers, orders


def generate(n_customers: int = DEFAULT_N_CUSTOMERS, seed: int = RANDOM_STATE,
             target_churn: float = 0.30) -> tuple[pd.DataFrame, pd.DataFrame]:
    customers, orders = generate_clean(n_customers, seed, target_churn)
    return make_messy(customers, orders, seed)


def save(customers: pd.DataFrame, orders: pd.DataFrame, out_dir: Path = RAW_DIR) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    customers.to_csv(out_dir / "customers.csv", index=False)
    orders.to_csv(out_dir / "orders.csv", index=False)
    (out_dir / "SYNTHETIC_DATA.txt").write_text(
        "customers.csv and orders.csv in this folder were generated by src/make_sample_data.py.\n"
        "Delete them (and this file) and drop in your own CSVs to analyse real data.\n",
        encoding="utf-8",
    )


def generate_and_save(out_dir: Path = RAW_DIR, n_customers: int = DEFAULT_N_CUSTOMERS,
                      seed: int = RANDOM_STATE) -> tuple[int, int]:
    customers, orders = generate(n_customers=n_customers, seed=seed)
    save(customers, orders, out_dir)
    return len(customers), len(orders)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate messy synthetic e-commerce data")
    parser.add_argument("--customers", type=int, default=DEFAULT_N_CUSTOMERS)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--out", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    n_c, n_o = generate_and_save(args.out, args.customers, args.seed)
    print(f"Wrote {n_c:,} customer rows and {n_o:,} order rows (messy on purpose) to {args.out}")


if __name__ == "__main__":
    main()
