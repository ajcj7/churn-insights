# Memo: Why customers leave and where revenue comes from

**To:** Leadership team  **From:** Data & Analytics  **Re:** 90-day churn analysis

> Figures come from the project's default synthetic dataset (2,500 customers, 33,071 clean orders,
> Jan 2023 to Dec 2024, churn cutoff 2 Oct 2024). They illustrate the method; rerun on real data
> before acting. Every number below is reproducible from `sql/kpis.sql`, `data/metrics.json`
> or the "Ask your data" tab.

## Bottom line
- **29.5% of customers who bought before 2 Oct 2024 did not buy again in the following 90 days.**
- Churn is **predictable**: the model ranks churners above loyal customers 94% of the time (AUC 0.94),
  and the riskiest 10% of customers churn **3.3x** more often than average.
- The **actionable** drivers are service quality (slow delivery, low ratings), how customers were
  acquired (paid ads), and reliance on discounts.
- Revenue is concentrated: **Champions are 25% of customers but 48% of lifetime value.**

## What we found
| Question | Answer |
|---|---|
| Where is churn worst? | Lucknow (43.9%), Jaipur (42.6%), Kolkata (41.1%). Best: Pune (23.1%), Bengaluru (25.3%). |
| Why there? | Same cities have the slowest delivery (6.6, 6.0, 4.9 days vs ~3 in Bengaluru/Mumbai) and the lowest reviews (3.2-3.6 stars vs ~4.0). |
| Does delivery speed matter overall? | Customers averaging 5-7 days churn 39.8%, vs 26.2% at 3-5 days. |
| Do reviews predict churn? | Churned customers averaged 3.45 stars; retained 4.06. Review score is the #2 model driver. |
| Which channel brings loyal customers? | Referral (23.8% churn) and Organic (24.0%); Paid Ads is worst (38.5%). |
| Do discounts buy loyalty? | No. Customers using a discount on 50%+ of orders churn 37.2% vs 17.2% for occasional users, and spend less per order. |
| Who are our most valuable customers? | Champions + Loyal = 47% of customers, 74% of lifetime value. |
| Which segment is slipping? | "At Risk" (bought often, now quiet): 13% of customers, 14% of value, 54.8% churned in the test window. |

## Recommendations
1. **Logistics SLA for Lucknow, Jaipur, Kolkata.** Target ≤4-day delivery. Expected impact: if their
   churn fell to the national average (~29%), roughly 45-50 more of their ~380 customers would be retained per 90-day window.
2. **Weekly retention list.** Use the "Top 20 at-risk customers" table / full CSV export. Prioritise
   high lifetime value. Offer service recovery (a call, free shipping), not just a coupon.
3. **Earlier win-back.** Trigger outreach when a previously frequent customer passes ~60 days without
   an order (the "At Risk" pattern), before they hit the 90-day churn line.
4. **Rebalance acquisition.** Move part of the paid-ads budget into a referral programme; measure
   90-day retention per channel, not just cost per acquisition.
5. **Replace blanket discounts with loyalty rewards** tied to the second and third purchase.
6. **Protect Champions** with priority support and early access; they carry half the value.

## How confident are we?
- The model was tested on 625 customers it never saw (precision 0.76, recall 0.82).
- Features only use information available at the cutoff date, so results are not inflated by leakage.
- **Caveats:** synthetic data with planted effects (real-data accuracy will be lower); the drivers
  are correlations, so recommendations 1, 4 and 5 should be piloted as A/B tests in one or two cities
  or campaigns before a full rollout.

## Next steps
1. Load real order data (the pipeline accepts Olist or any orders CSV) and rerun.
2. Pilot the delivery SLA in one high-churn city for one quarter with a matched control city.
3. Put the at-risk list into the CRM weekly and track the save rate.
