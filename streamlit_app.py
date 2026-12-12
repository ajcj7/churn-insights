"""Churn & Revenue Insights - Streamlit dashboard.

Run locally / in Colab:   streamlit run streamlit_app.py
On first launch it builds the data, database and model automatically.
"""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src import bootstrap
from src.ask_engine import AskEngine
from src.charts import make_chart
from src.config import DB_PATH, FEATURE_LABELS, METRICS_PATH
from src.kpis import load_kpi_queries
from src.sql_guard import run_readonly_query

st.set_page_config(page_title="Churn & Revenue Insights", page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner="First launch: generating data, building the database and training the "
                                "model. This takes about a minute and only happens once...")
def prepare_project() -> dict:
    """Runs once per server process (cache_resource): builds anything missing."""
    return bootstrap.ensure_artifacts(log=lambda msg: None)


@st.cache_data(show_spinner=False)
def kpi_queries() -> dict:
    return load_kpi_queries()


@st.cache_data(show_spinner=False)
def kpi_table(name: str, build_id: str) -> pd.DataFrame:
    """Run a named query from sql/kpis.sql (cached per database build)."""
    return run_readonly_query(DB_PATH, kpi_queries()[name]["sql"])


@st.cache_data(show_spinner=False)
def load_metrics(build_id: str) -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_engine(build_id: str) -> AskEngine:
    return AskEngine(DB_PATH)


def insight(name: str) -> None:
    text = kpi_queries().get(name, {}).get("insight")
    if text:
        st.caption(f"💡 {text}")


def money(x) -> str:
    try:
        return f"{float(x):,.0f}"
    except (TypeError, ValueError):
        return "-"


def set_question(text: str) -> None:
    st.session_state["question"] = text


# ----------------------------------------------------------------------------- setup
try:
    meta = prepare_project()
except Exception as exc:  # show a helpful message instead of a stack trace
    st.error(f"Setup failed: {exc}")
    st.info("If you put your own CSV files in data/raw/, check their column names (see README, "
            "'Use your own data'). To go back to the demo data, delete the CSVs in data/raw/ and reload.")
    st.stop()

build_id = str(meta.get("built_at", ""))

st.title("📊 Churn & Revenue Insights")
st.write("Why do customers leave, which segments drive revenue, and who should we call this week?")

with st.sidebar:
    st.header("About the data")
    st.markdown(
        f"**Source:** {meta.get('source')}  \n"
        f"**Period:** {meta.get('data_start')} → {meta.get('data_end')}  \n"
        f"**Orders:** {meta.get('n_orders', 0):,}  \n"
        f"**Churn cutoff:** {meta.get('cutoff_date')}")
    st.caption("Churn definition: a customer who bought on or before the cutoff date and made no "
               f"purchase in the {meta.get('churn_window_days', 90)} days after it. Model features use only "
               "data up to the cutoff, so nothing from the future leaks in.")
    with st.expander("Data cleaning report"):
        st.json(meta.get("cleaning", {}))
    if st.button("Rebuild data & model"):
        with st.spinner("Rebuilding..."):
            bootstrap.ensure_artifacts(force=True, log=lambda msg: None)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

tab_exec, tab_churn, tab_ask = st.tabs(["Executive summary", "Churn drivers", "Ask your data"])

# ----------------------------------------------------------------------------- tab 1
with tab_exec:
    head = kpi_table("headline", build_id).iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total revenue", money(head["total_revenue"]))
    c2.metric("Orders", f"{int(head['total_orders']):,}")
    c3.metric("Buying customers", f"{int(head['buying_customers']):,}")
    c4.metric("Avg order value", money(head["avg_order_value"]))
    c5.metric("90-day churn rate", f"{meta.get('churn_rate', 0):.1%}")

    st.subheader("Monthly revenue")
    monthly = kpi_table("monthly_revenue", build_id)
    fig = px.line(monthly, x="month", y=["revenue", "revenue_3m_avg"], markers=True,
                  labels={"value": "revenue", "variable": ""})
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig)
    insight("monthly_revenue")

    left, right = st.columns(2)
    with left:
        st.subheader("Category ranking (latest year)")
        cats = kpi_table("category_ranking", build_id)
        latest = cats[cats["year"] == cats["year"].max()]
        fig = px.bar(latest, x="revenue", y="category", orientation="h", text="revenue_share_pct",
                     labels={"revenue_share_pct": "share %"})
        fig.update_traces(texttemplate="%{text}%", marker_color="#2563eb")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                          yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig)
        insight("category_ranking")
    with right:
        st.subheader("Revenue by city")
        cities = kpi_table("city_revenue", build_id)
        fig = px.bar(cities.head(15), x="revenue", y="city", orientation="h", hover_data=["avg_order_value"])
        fig.update_traces(marker_color="#2563eb")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                          yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig)
        insight("city_revenue")

    st.subheader("RFM segments today")
    rfm = kpi_table("rfm_segments", build_id)
    long = rfm.melt(id_vars="segment", value_vars=["share_of_customers_pct", "share_of_value_pct"],
                    var_name="measure", value_name="percent")
    long["measure"] = long["measure"].map({"share_of_customers_pct": "% of customers",
                                           "share_of_value_pct": "% of lifetime value"})
    fig = px.bar(long, x="segment", y="percent", color="measure", barmode="group",
                 color_discrete_sequence=["#93c5fd", "#1d4ed8"])
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig)
    st.dataframe(rfm, hide_index=True)
    insight("rfm_segments")

    st.subheader("Cohort retention")
    cohorts = kpi_table("cohort_retention", build_id)
    if not cohorts.empty:
        pivot = cohorts.pivot_table(index="cohort_month", columns="month_number", values="retention_pct")
        fig = px.imshow(pivot, text_auto=".0f", aspect="auto", color_continuous_scale="Blues",
                        labels={"x": "Months since first order", "y": "First-order month", "color": "Retention %"})
        fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig)
    insight("cohort_retention")

# ----------------------------------------------------------------------------- tab 2
with tab_churn:
    metrics = load_metrics(build_id)
    best = metrics["best_model"]
    st.subheader("How good is the churn model?")
    rows = []
    for name, m in metrics["models"].items():
        rows.append({"model": name.replace("_", " ") + (" (selected)" if name == best else ""),
                     "ROC AUC": m["roc_auc"], "precision": m["precision"], "recall": m["recall"],
                     "F1": m["f1"], "top-10% lift": m["top_decile_lift"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    bm = metrics["models"][best]
    st.caption(
        f"Trained on {metrics['train_size']:,} customers, tested on {metrics['test_size']:,} unseen customers. "
        f"AUC {bm['roc_auc']:.2f} means: pick one churner and one loyal customer at random, and the model ranks "
        f"the churner as riskier {bm['roc_auc']:.0%} of the time. Recall {bm['recall']:.0%} = share of real "
        f"churners we catch; precision {bm['precision']:.0%} = share of flagged customers who really churn. "
        f"The riskiest 10% of customers churn {bm['top_decile_lift']:.1f}x more often than average.")

    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Confusion matrix (test set)**")
        fig = px.imshow(bm["confusion_matrix"], text_auto=True, color_continuous_scale="Blues",
                        x=["Predicted: stays", "Predicted: churns"], y=["Actually stayed", "Actually churned"])
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig)
    with right:
        st.markdown("**What drives churn? (permutation importance)**")
        imp = pd.DataFrame(metrics["feature_importance"])
        imp["driver"] = imp["feature"].map(FEATURE_LABELS).fillna(imp["feature"])
        fig = px.bar(imp.sort_values("importance_mean"), x="importance_mean", y="driver", orientation="h",
                     error_x="importance_std", labels={"importance_mean": "drop in AUC when shuffled", "driver": ""})
        fig.update_traces(marker_color="#2563eb")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig)

    st.markdown("**Churned vs. retained customers (averages at the cutoff date)**")
    compare = imp[["driver", "churned_mean", "active_mean"]].rename(
        columns={"churned_mean": "churned customers", "active_mean": "retained customers"})
    st.dataframe(compare, hide_index=True)

    st.subheader("Churn rate by city")
    by_city = kpi_table("churn_by_city", build_id)
    fig = px.bar(by_city, x="city", y="churn_rate_pct", hover_data=["avg_delivery_days", "avg_review_score"])
    fig.update_traces(marker_color="#dc2626")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)
    insight("churn_by_city")

    st.subheader("Top 20 at-risk customers")
    insight("at_risk_top20")
    at_risk = kpi_table("at_risk_top20", build_id)
    st.dataframe(at_risk, hide_index=True)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download top 20 (CSV)", at_risk.to_csv(index=False).encode("utf-8"),
                       file_name="top20_at_risk_customers.csv", mime="text/csv")
    d2.download_button("⬇️ Download all customer risk scores (CSV)",
                       kpi_table("all_scores", build_id).to_csv(index=False).encode("utf-8"),
                       file_name="all_customer_churn_scores.csv", mime="text/csv")

# ----------------------------------------------------------------------------- tab 3
with tab_ask:
    engine = get_engine(build_id)
    st.subheader("Ask your data in plain English")
    st.caption("Free and offline: your question is matched to one of ~27 safe SQL templates with TF-IDF "
               "similarity (no AI service, no API key). You always see the exact SQL that ran.")
    st.markdown("**Try an example:**")
    cols = st.columns(3)
    for i, example in enumerate(engine.example_questions()):
        cols[i % 3].button(example, key=f"example_{i}", on_click=set_question, args=(example,))
    if "question" not in st.session_state:
        st.session_state["question"] = ""
    question = st.text_input("Your question", key="question",
                             placeholder="e.g. top 5 customers in Mumbai, churn rate by city, revenue in 2024")

    if question.strip():
        res = engine.answer(question)
        if res["status"] == "ok":
            st.success(f"Answered with template **{res['title']}** (match confidence {res['confidence']:.0%})")
            filters = ", ".join(f"{k} = {v}" for k, v in res["params"].items())
            st.caption(f"Filters understood: {filters}" if filters else "No filters detected: showing all data.")
            if res["message"]:
                st.caption(res["message"])
            data = res["data"]
            if data.empty:
                st.info("The query ran but returned no rows for these filters.")
            else:
                if len(data) == 1:
                    numeric = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])][:4]
                    mcols = st.columns(max(1, len(numeric)))
                    for col, name in zip(mcols, numeric):
                        value = data[name].iloc[0]
                        col.metric(name.replace("_", " "), "-" if pd.isna(value) else f"{value:,.2f}".rstrip("0").rstrip("."))
                fig = make_chart(data, res["chart"])
                if fig is not None:
                    st.plotly_chart(fig)
                st.dataframe(data, hide_index=True)
                st.download_button("⬇️ Download this result (CSV)", data.to_csv(index=False).encode("utf-8"),
                                   file_name=f"{res['template_id']}.csv", mime="text/csv", key="dl_answer")
            st.markdown("**SQL used** (read-only, values passed as bound parameters):")
            st.code(res["sql"], language="sql")
            st.caption("Parameters: " + json.dumps({k: v for k, v in res["sql_params"].items() if v is not None}))
        else:
            (st.warning if res["status"] == "suggest" else st.error)(res["message"])
            for i, suggestion in enumerate(res["suggestions"]):
                st.button(suggestion, key=f"suggestion_{i}", on_click=set_question, args=(suggestion,))
        if res.get("alternatives"):
            with st.expander("How was this matched?"):
                st.write("Closest templates (TF-IDF cosine similarity, threshold "
                         f"{engine.threshold:.2f}):")
                st.dataframe(pd.DataFrame(res["alternatives"]), hide_index=True)
                if res.get("processed") is not None:
                    st.caption(f"Question after parameter extraction: `{res['processed']}`")
