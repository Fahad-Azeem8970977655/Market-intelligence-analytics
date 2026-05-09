"""
AI-Powered Market Intelligence & Sales Analytics System
Module 3: Exploratory Data Analysis (EDA)
Author: Senior Data Analyst
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import os, warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

PALETTE = ["#1A5276", "#2E86C1", "#AED6F1", "#117A65", "#1E8449",
           "#A9DFBF", "#7D6608", "#D4AC0D", "#FAD7A0", "#922B21"]
sns.set_theme(style="whitegrid", palette=PALETTE)

print("=" * 65)
print("  MODULE 3 — EXPLORATORY DATA ANALYSIS")
print("=" * 65)

df = pd.read_csv("data/clean_sales_data.csv", parse_dates=["Order Date", "Ship Date"])

# ─── 1. TOP SELLING PRODUCTS ────────────────────────────────────
print("\n📦 Top 10 Products by Sales Revenue")
top_products = (df.groupby("Sub-Category")
                  .agg(Total_Sales=("Sales","sum"), Total_Profit=("Profit","sum"),
                       Orders=("Order ID","count"), Margin=("Profit Margin %","mean"))
                  .sort_values("Total_Sales", ascending=False)
                  .head(10).reset_index())
print(top_products.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Top Products — Sales & Profit Analysis", fontsize=15, fontweight="bold")

axes[0].barh(top_products["Sub-Category"][::-1],
             top_products["Total_Sales"][::-1] / 1e6, color=PALETTE[0])
axes[0].set_xlabel("Revenue ($ Millions)")
axes[0].set_title("Top 10 Sub-Categories by Revenue")

axes[1].barh(top_products["Sub-Category"][::-1],
             top_products["Total_Profit"][::-1] / 1e6,
             color=[PALETTE[3] if v > 0 else "#E74C3C"
                    for v in top_products["Total_Profit"][::-1]])
axes[1].set_xlabel("Profit ($ Millions)")
axes[1].set_title("Top 10 Sub-Categories by Profit")

plt.tight_layout()
plt.savefig("outputs/eda_top_products.png", dpi=150)
plt.close()
print("  📊 Chart saved → outputs/eda_top_products.png")

# ─── 2. REGION-WISE ANALYSIS ────────────────────────────────────
print("\n🗺️  Region-Wise Sales Analysis")
region_perf = (df.groupby("Region")
                 .agg(Sales=("Sales","sum"), Profit=("Profit","sum"),
                      Orders=("Order ID","count"),
                      Customers=("Customer ID","nunique"),
                      Margin=("Profit Margin %","mean"))
                 .reset_index().sort_values("Sales", ascending=False))
print(region_perf.to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Region-Wise Performance Dashboard", fontsize=15, fontweight="bold")

# Sales by region
axes[0,0].bar(region_perf["Region"], region_perf["Sales"]/1e6, color=PALETTE[:4])
axes[0,0].set_title("Total Sales by Region ($ M)")
axes[0,0].set_ylabel("Revenue ($ Millions)")

# Profit by region
colors = [PALETTE[3] if v > 0 else "#E74C3C" for v in region_perf["Profit"]]
axes[0,1].bar(region_perf["Region"], region_perf["Profit"]/1e6, color=colors)
axes[0,1].set_title("Total Profit by Region ($ M)")
axes[0,1].set_ylabel("Profit ($ Millions)")

# Orders per region
axes[1,0].bar(region_perf["Region"], region_perf["Orders"], color=PALETTE[4:8])
axes[1,0].set_title("Number of Orders by Region")
axes[1,0].set_ylabel("Orders")

# Avg margin by region
axes[1,1].bar(region_perf["Region"], region_perf["Margin"], color=PALETTE[1:5])
axes[1,1].set_title("Average Profit Margin % by Region")
axes[1,1].set_ylabel("Margin %")
axes[1,1].yaxis.set_major_formatter(mtick.PercentFormatter())

plt.tight_layout()
plt.savefig("outputs/eda_region_analysis.png", dpi=150)
plt.close()
print("  📊 Chart saved → outputs/eda_region_analysis.png")

# ─── 3. CATEGORY PERFORMANCE ────────────────────────────────────
print("\n📂 Category Performance")
cat_perf = (df.groupby(["Category","Sub-Category"])
              .agg(Sales=("Sales","sum"), Profit=("Profit","sum"),
                   Quantity=("Quantity","sum"))
              .reset_index())

fig, axes = plt.subplots(1, 3, figsize=(18, 7))
fig.suptitle("Category & Sub-Category Performance", fontsize=15, fontweight="bold")
for ax, cat in zip(axes, ["Technology", "Furniture", "Office Supplies"]):
    sub = cat_perf[cat_perf["Category"] == cat].sort_values("Sales", ascending=True)
    bars = ax.barh(sub["Sub-Category"], sub["Sales"]/1e3,
                   color=[PALETTE[3] if p > 0 else "#E74C3C" for p in sub["Profit"]])
    ax.set_title(cat)
    ax.set_xlabel("Sales ($ Thousands)")
    ax.set_xlim(0, sub["Sales"].max() / 1e3 * 1.2)

plt.tight_layout()
plt.savefig("outputs/eda_category_performance.png", dpi=150)
plt.close()
print("  📊 Chart saved → outputs/eda_category_performance.png")

# ─── 4. MONTHLY / SEASONAL TRENDS ───────────────────────────────
print("\n📅 Monthly & Seasonal Trends")
monthly = (df.groupby(["Order Year","Order Month"])
             .agg(Sales=("Sales","sum"), Profit=("Profit","sum"),
                  Orders=("Order ID","count"))
             .reset_index())
monthly["Date"] = pd.to_datetime(monthly[["Order Year","Order Month"]].assign(day=1)
                                 .rename(columns={"Order Year":"year","Order Month":"month"}))
monthly = monthly.sort_values("Date")

fig, axes = plt.subplots(3, 1, figsize=(16, 12))
fig.suptitle("Monthly Sales & Seasonal Trends (2021–2024)", fontsize=15, fontweight="bold")

for yr, grp in monthly.groupby("Order Year"):
    axes[0].plot(grp["Order Month"], grp["Sales"]/1e3, marker="o", label=str(yr), linewidth=2)
axes[0].set_title("Monthly Sales by Year ($ Thousands)")
axes[0].set_xlabel("Month")
axes[0].set_xticks(range(1,13))
axes[0].set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
axes[0].legend()

seasonal = df.groupby("Order Quarter")["Sales"].sum()
axes[1].bar(["Q1","Q2","Q3","Q4"], seasonal/1e6, color=PALETTE[:4])
axes[1].set_title("Quarterly Revenue (All Years Combined, $ Millions)")
axes[1].set_ylabel("Revenue ($ M)")

monthly_avg = df.groupby("Order Month")["Sales"].mean()
axes[2].bar(range(1,13), monthly_avg,
            color=[PALETTE[2] if m < 10 else PALETTE[0] for m in range(1,13)])
axes[2].set_title("Average Daily Sales by Month (Seasonality Pattern)")
axes[2].set_xticks(range(1,13))
axes[2].set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
axes[2].set_ylabel("Avg Sales ($)")

plt.tight_layout()
plt.savefig("outputs/eda_seasonal_trends.png", dpi=150)
plt.close()
print("  📊 Chart saved → outputs/eda_seasonal_trends.png")

# ─── 5. CUSTOMER ANALYSIS ───────────────────────────────────────
print("\n👥 Customer Segment Analysis")
cust_seg = (df.groupby("Segment")
              .agg(Sales=("Sales","sum"), Profit=("Profit","sum"),
                   Customers=("Customer ID","nunique"),
                   Orders=("Order ID","count"))
              .reset_index())
cust_seg["Avg Order Value"] = cust_seg["Sales"] / cust_seg["Orders"]
print(cust_seg.to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Customer Segment Deep-Dive", fontsize=15, fontweight="bold")

axes[0,0].pie(cust_seg["Sales"], labels=cust_seg["Segment"],
              autopct="%1.1f%%", colors=PALETTE[:3], startangle=90)
axes[0,0].set_title("Revenue Share by Segment")

axes[0,1].bar(cust_seg["Segment"], cust_seg["Avg Order Value"], color=PALETTE[3:6])
axes[0,1].set_title("Average Order Value by Segment")
axes[0,1].set_ylabel("Avg Order Value ($)")

axes[1,0].bar(cust_seg["Segment"], cust_seg["Profit"]/1e6, color=PALETTE[0:3])
axes[1,0].set_title("Total Profit by Segment ($ M)")
axes[1,0].set_ylabel("Profit ($ Millions)")

discount_seg = df.groupby("Segment")["Discount"].mean() * 100
axes[1,1].bar(discount_seg.index, discount_seg.values, color=PALETTE[6:9])
axes[1,1].set_title("Average Discount % by Segment")
axes[1,1].set_ylabel("Avg Discount %")
axes[1,1].yaxis.set_major_formatter(mtick.PercentFormatter())

plt.tight_layout()
plt.savefig("outputs/eda_customer_analysis.png", dpi=150)
plt.close()
print("  📊 Chart saved → outputs/eda_customer_analysis.png")

# ─── 6. CORRELATION HEATMAP ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
corr_cols = ["Sales","Profit","Quantity","Discount","Unit Price",
             "Profit Margin %","Revenue per Unit","Ship Days"]
corr = df[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            ax=ax, linewidths=0.5)
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/eda_correlation_heatmap.png", dpi=150)
plt.close()
print("\n  📊 Correlation heatmap saved → outputs/eda_correlation_heatmap.png")

print("\n" + "=" * 65)
print("  MODULE 3 COMPLETE — All EDA charts saved to /outputs/")
print("=" * 65)
