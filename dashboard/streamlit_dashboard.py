"""
AI-Powered Market Intelligence & Sales Analytics System
Module 7: Streamlit Interactive Dashboard
Author: Senior Data Analyst

Run: streamlit run dashboard/streamlit_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# ─── PAGE CONFIG ────────────────────────────────────────────────
st.set_page_config(
    page_title="Market Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #F4F6F9; }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 4px solid #1A5276;
    }
    h1 { color: #1A5276; }
    .stSelectbox label { font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ─── LOAD DATA ───────────────────────────────────────────────────
@st.cache_data
def load_data():
    df  = pd.read_csv("data/clean_sales_data.csv", parse_dates=["Order Date"])
    rfm = pd.read_csv("data/rfm_segments.csv")
    fct = pd.read_csv("data/sales_forecast.csv", parse_dates=["Date"])
    return df, rfm, fct

df, rfm, fct = load_data()

# ─── SIDEBAR FILTERS ─────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/analytics.png", width=80)
st.sidebar.title("🎛️ Dashboard Controls")

years = ["All"] + sorted(df["Order Year"].unique().tolist())
sel_year = st.sidebar.selectbox("📅 Year", years)

regions = ["All"] + sorted(df["Region"].unique().tolist())
sel_region = st.sidebar.selectbox("🗺️ Region", regions)

categories = ["All"] + sorted(df["Category"].unique().tolist())
sel_category = st.sidebar.selectbox("📂 Category", categories)

segments = ["All"] + sorted(df["Segment"].unique().tolist())
sel_segment = st.sidebar.selectbox("👥 Customer Segment", segments)

st.sidebar.markdown("---")
st.sidebar.info("📌 **Project:** AI-Powered Market Intelligence\n\n"
                "🏢 **Type:** Consulting Portfolio Project\n\n"
                "📈 **Data:** 10,000+ retail transactions")

# Apply filters
fdf = df.copy()
if sel_year != "All":
    fdf = fdf[fdf["Order Year"] == int(sel_year)]
if sel_region != "All":
    fdf = fdf[fdf["Region"] == sel_region]
if sel_category != "All":
    fdf = fdf[fdf["Category"] == sel_category]
if sel_segment != "All":
    fdf = fdf[fdf["Segment"] == sel_segment]

# ─── HEADER ──────────────────────────────────────────────────────
st.title("📊 AI-Powered Market Intelligence & Sales Analytics")
st.markdown("**Enterprise Sales Intelligence Platform** — Real-time business insights for strategic decision-making")
st.markdown("---")

# ─── KPI ROW ─────────────────────────────────────────────────────
k1, k2, k3, k4, k5, k6 = st.columns(6)
total_rev   = fdf["Sales"].sum()
total_prof  = fdf["Profit"].sum()
avg_margin  = fdf["Profit Margin %"].mean()
n_orders    = fdf["Order ID"].nunique()
n_customers = fdf["Customer ID"].nunique()
avg_order   = total_rev / n_orders if n_orders > 0 else 0

k1.metric("💰 Revenue",       f"${total_rev/1e6:.2f}M")
k2.metric("📈 Profit",        f"${total_prof/1e6:.2f}M")
k3.metric("💹 Avg Margin",    f"{avg_margin:.1f}%")
k4.metric("🛒 Orders",        f"{n_orders:,}")
k5.metric("👥 Customers",     f"{n_customers:,}")
k6.metric("🎯 Avg Order Val", f"${avg_order:,.0f}")

st.markdown("---")

# ─── TAB LAYOUT ──────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Sales Overview", "🗺️ Regional Analysis",
    "📦 Product Analysis", "👥 Customer Segments", "🔮 Forecast"
])

# ════════════════════════════════════════════════════════════════
# TAB 1 — SALES OVERVIEW
# ════════════════════════════════════════════════════════════════
with tab1:
    c1, c2 = st.columns(2)

    # Monthly trend
    monthly = (fdf.groupby(pd.Grouper(key="Order Date", freq="ME"))
                  .agg(Sales=("Sales","sum"), Profit=("Profit","sum"))
                  .reset_index())
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=monthly["Order Date"], y=monthly["Sales"]/1e3,
                              mode="lines+markers", name="Sales ($K)",
                              line=dict(color="#1A5276", width=2.5)))
    fig1.add_trace(go.Scatter(x=monthly["Order Date"], y=monthly["Profit"]/1e3,
                              mode="lines", name="Profit ($K)",
                              line=dict(color="#117A65", width=1.5, dash="dash")))
    fig1.update_layout(title="Monthly Sales & Profit Trend", height=350,
                       yaxis_title="$ Thousands")
    c1.plotly_chart(fig1, use_container_width=True)

    # Quarterly
    q_data = fdf.groupby("Order Quarter")["Sales"].sum().reset_index()
    fig2 = px.bar(q_data, x="Order Quarter", y="Sales",
                  color="Sales", color_continuous_scale="Blues",
                  title="Revenue by Quarter")
    fig2.update_layout(height=350)
    c2.plotly_chart(fig2, use_container_width=True)

    # Ship mode distribution
    c3, c4 = st.columns(2)
    ship = fdf.groupby("Ship Mode")["Sales"].sum().reset_index()
    fig3 = px.pie(ship, names="Ship Mode", values="Sales",
                  title="Revenue by Shipping Mode", hole=0.4)
    c3.plotly_chart(fig3, use_container_width=True)

    # Discount vs Margin scatter
    sample = fdf.sample(min(1000, len(fdf)), random_state=42)
    fig4 = px.scatter(sample, x="Discount", y="Profit Margin %",
                      color="Category", title="Discount vs Profit Margin",
                      opacity=0.5, size_max=8)
    fig4.update_layout(height=350)
    c4.plotly_chart(fig4, use_container_width=True)

# ════════════════════════════════════════════════════════════════
# TAB 2 — REGIONAL ANALYSIS
# ════════════════════════════════════════════════════════════════
with tab2:
    reg = fdf.groupby("Region").agg(
        Sales=("Sales","sum"), Profit=("Profit","sum"),
        Orders=("Order ID","count"), Margin=("Profit Margin %","mean")
    ).reset_index()

    c1, c2 = st.columns(2)
    fig5 = px.bar(reg.sort_values("Sales"), x="Sales", y="Region",
                  orientation="h", title="Revenue by Region",
                  color="Sales", color_continuous_scale="Blues")
    c1.plotly_chart(fig5, use_container_width=True)

    fig6 = px.bar(reg.sort_values("Profit"), x="Profit", y="Region",
                  orientation="h", title="Profit by Region",
                  color="Profit", color_continuous_scale="Greens")
    c2.plotly_chart(fig6, use_container_width=True)

    state_data = fdf.groupby("State").agg(Sales=("Sales","sum")).reset_index()
    fig7 = px.choropleth(state_data, locations="State",
                         locationmode="USA-states", color="Sales",
                         scope="usa", color_continuous_scale="Blues",
                         title="Sales Heat Map by State (USA)")
    fig7.update_layout(height=450)
    st.plotly_chart(fig7, use_container_width=True)

# ════════════════════════════════════════════════════════════════
# TAB 3 — PRODUCT ANALYSIS
# ════════════════════════════════════════════════════════════════
with tab3:
    prod = fdf.groupby(["Category","Sub-Category"]).agg(
        Sales=("Sales","sum"), Profit=("Profit","sum"),
        Quantity=("Quantity","sum"), Margin=("Profit Margin %","mean")
    ).reset_index().sort_values("Sales", ascending=False)

    fig8 = px.treemap(prod, path=["Category","Sub-Category"], values="Sales",
                      color="Margin", color_continuous_scale="RdYlGn",
                      title="Product Revenue Treemap (Color = Profit Margin)")
    fig8.update_layout(height=450)
    st.plotly_chart(fig8, use_container_width=True)

    c1, c2 = st.columns(2)
    top10 = prod.head(10)
    fig9 = px.bar(top10, x="Sub-Category", y="Sales", color="Profit",
                  color_continuous_scale="RdYlGn",
                  title="Top 10 Sub-Categories by Sales")
    fig9.update_layout(height=350)
    c1.plotly_chart(fig9, use_container_width=True)

    fig10 = px.scatter(prod, x="Sales", y="Profit", color="Category",
                       size="Quantity", text="Sub-Category",
                       title="Sales vs Profit Bubble Chart")
    fig10.update_layout(height=350)
    c2.plotly_chart(fig10, use_container_width=True)

# ════════════════════════════════════════════════════════════════
# TAB 4 — CUSTOMER SEGMENTS
# ════════════════════════════════════════════════════════════════
with tab4:
    seg_sum = rfm.groupby("Segment").agg(
        Count=("Customer ID","count"),
        Avg_Recency=("Recency","mean"),
        Avg_Frequency=("Frequency","mean"),
        Total_Revenue=("Monetary","sum")
    ).reset_index()

    c1, c2 = st.columns(2)
    fig11 = px.bar(seg_sum, x="Segment", y="Count", color="Segment",
                   title="Customer Count by RFM Segment")
    c1.plotly_chart(fig11, use_container_width=True)

    fig12 = px.pie(seg_sum, names="Segment", values="Total_Revenue",
                   title="Revenue Distribution by Segment", hole=0.35)
    c2.plotly_chart(fig12, use_container_width=True)

    fig13 = px.scatter(rfm, x="Recency", y="Frequency", color="Segment",
                       size="Monetary", hover_data=["Customer ID"],
                       title="RFM Scatter — Recency vs Frequency (Size = Revenue)",
                       opacity=0.65)
    fig13.update_layout(height=450)
    st.plotly_chart(fig13, use_container_width=True)

    st.dataframe(seg_sum.round(2), use_container_width=True)

# ════════════════════════════════════════════════════════════════
# TAB 5 — FORECAST
# ════════════════════════════════════════════════════════════════
with tab5:
    monthly_hist = (df.groupby(pd.Grouper(key="Order Date", freq="ME"))
                      .agg(Sales=("Sales","sum")).reset_index()
                      .rename(columns={"Order Date":"Date"}))

    fig14 = go.Figure()
    fig14.add_trace(go.Scatter(
        x=monthly_hist["Date"], y=monthly_hist["Sales"]/1e3,
        name="Historical Sales", mode="lines",
        line=dict(color="#1A5276", width=2)))
    fig14.add_trace(go.Scatter(
        x=fct["Date"], y=fct["Forecast"]/1e3,
        name="Forecast", mode="lines+markers",
        line=dict(color="#E74C3C", width=2.5, dash="dash")))
    fig14.add_trace(go.Scatter(
        x=pd.concat([fct["Date"], fct["Date"][::-1]]),
        y=pd.concat([fct["Forecast_Upper"]/1e3, fct["Forecast_Lower"][::-1]/1e3]),
        fill="toself", fillcolor="rgba(231,76,60,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% Confidence Interval"))

    fig14.update_layout(
        title="Sales Forecast — Next 6 Months with Confidence Interval",
        yaxis_title="Sales ($ Thousands)", height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig14, use_container_width=True)

    total_fcst = fct["Forecast"].sum()
    st.success(f"📈 **Total Forecasted Revenue (Next 6 Months): ${total_fcst:,.0f}**")
    st.dataframe(fct.round(0), use_container_width=True)

st.markdown("---")
st.caption("© 2025 AI-Powered Market Intelligence System | Built with Python + Streamlit + Plotly")
