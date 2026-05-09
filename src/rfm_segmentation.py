"""
AI-Powered Market Intelligence & Sales Analytics System
Module 4: RFM Customer Segmentation
Author: Senior Data Analyst
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os, warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

print("=" * 65)
print("  MODULE 4 — RFM CUSTOMER SEGMENTATION")
print("=" * 65)

df = pd.read_csv("data/clean_sales_data.csv", parse_dates=["Order Date"])
ANALYSIS_DATE = df["Order Date"].max() + pd.Timedelta(days=1)
print(f"\n  Analysis snapshot date: {ANALYSIS_DATE.date()}")

# ─────────────────────────────────────────────────────────────────
# STEP 1 — COMPUTE RFM METRICS
# ─────────────────────────────────────────────────────────────────
print("\n📐 Computing RFM Metrics...")
rfm = (df.groupby("Customer ID").agg(
    Last_Order=("Order Date", "max"),
    Frequency=("Order ID", "count"),
    Monetary=("Sales", "sum")
).reset_index())

rfm["Recency"] = (ANALYSIS_DATE - rfm["Last_Order"]).dt.days
rfm.drop(columns=["Last_Order"], inplace=True)
rfm["Monetary"] = rfm["Monetary"].round(2)

print(f"\n  RFM Summary (n={len(rfm):,} customers):")
print(rfm[["Recency","Frequency","Monetary"]].describe().round(2))

# ─────────────────────────────────────────────────────────────────
# STEP 2 — RFM SCORING (1–5 scale)
# ─────────────────────────────────────────────────────────────────
print("\n🔢 Applying RFM Scores (quintile method)...")

# Recency: lower = better → reverse scoring
rfm["R_Score"] = pd.qcut(rfm["Recency"], q=5, labels=[5,4,3,2,1]).astype(int)
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), q=5,
                          labels=[1,2,3,4,5]).astype(int)
rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), q=5,
                          labels=[1,2,3,4,5]).astype(int)

rfm["RFM_Score"]  = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
rfm["RFM_String"] = (rfm["R_Score"].astype(str)
                     + rfm["F_Score"].astype(str)
                     + rfm["M_Score"].astype(str))

print(f"\n  Score distribution (RFM_Score 3–15):\n{rfm['RFM_Score'].value_counts().sort_index()}")

# ─────────────────────────────────────────────────────────────────
# STEP 3 — CUSTOMER SEGMENTATION
# ─────────────────────────────────────────────────────────────────
def assign_segment(row):
    r, f, m = row["R_Score"], row["F_Score"], row["M_Score"]
    score   = row["RFM_Score"]
    if r >= 4 and f >= 4 and m >= 4:
        return "VIP"
    elif r >= 3 and f >= 3 and score >= 10:
        return "Loyal"
    elif r >= 4 and f <= 2:
        return "New"
    elif r <= 2 and f >= 3:
        return "At-Risk"
    elif r <= 2 and f <= 2:
        return "Lost"
    elif r >= 3 and m >= 4:
        return "High-Value Prospect"
    else:
        return "Regular"

rfm["Segment"] = rfm.apply(assign_segment, axis=1)

seg_summary = (rfm.groupby("Segment")
                  .agg(Count=("Customer ID","count"),
                       Avg_Recency=("Recency","mean"),
                       Avg_Frequency=("Frequency","mean"),
                       Avg_Monetary=("Monetary","mean"),
                       Total_Revenue=("Monetary","sum"))
                  .reset_index()
                  .sort_values("Total_Revenue", ascending=False))

seg_summary["Revenue_Share %"] = (seg_summary["Total_Revenue"]
                                   / seg_summary["Total_Revenue"].sum() * 100).round(1)
print(f"\n📊 Customer Segment Summary:\n{seg_summary.to_string(index=False)}")

# ─────────────────────────────────────────────────────────────────
# STEP 4 — VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────
SEGMENT_COLORS = {
    "VIP": "#1A5276", "Loyal": "#117A65", "New": "#2E86C1",
    "At-Risk": "#922B21", "Lost": "#E74C3C",
    "High-Value Prospect": "#D4AC0D", "Regular": "#7F8C8D"
}
seg_summary["Color"] = seg_summary["Segment"].map(SEGMENT_COLORS)

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("RFM Customer Segmentation Analysis", fontsize=16, fontweight="bold")

# 1. Segment distribution (count)
axes[0,0].bar(seg_summary["Segment"], seg_summary["Count"],
              color=seg_summary["Color"])
axes[0,0].set_title("Customer Count by Segment")
axes[0,0].set_ylabel("# Customers")
axes[0,0].tick_params(axis="x", rotation=30)

# 2. Revenue by segment
axes[0,1].bar(seg_summary["Segment"], seg_summary["Total_Revenue"]/1e6,
              color=seg_summary["Color"])
axes[0,1].set_title("Total Revenue by Segment ($ M)")
axes[0,1].set_ylabel("Revenue ($ M)")
axes[0,1].tick_params(axis="x", rotation=30)

# 3. Avg Monetary value
axes[0,2].bar(seg_summary["Segment"], seg_summary["Avg_Monetary"],
              color=seg_summary["Color"])
axes[0,2].set_title("Avg Customer Value by Segment ($)")
axes[0,2].set_ylabel("Avg Spend ($)")
axes[0,2].tick_params(axis="x", rotation=30)

# 4. RFM Score distribution
axes[1,0].hist(rfm["RFM_Score"], bins=13, range=(3,15), color="#2E86C1",
               edgecolor="white", linewidth=0.8)
axes[1,0].set_title("RFM Score Distribution")
axes[1,0].set_xlabel("RFM Score")
axes[1,0].set_ylabel("Customers")

# 5. Recency vs Frequency scatter
seg_list = seg_summary["Segment"].tolist()
for seg in seg_list:
    sub = rfm[rfm["Segment"] == seg]
    axes[1,1].scatter(sub["Recency"], sub["Frequency"],
                      label=seg, color=SEGMENT_COLORS.get(seg,"gray"),
                      alpha=0.55, s=20)
axes[1,1].set_title("Recency vs Frequency (Scatter)")
axes[1,1].set_xlabel("Recency (days)")
axes[1,1].set_ylabel("Frequency (orders)")
axes[1,1].legend(fontsize=7, loc="upper right")

# 6. Revenue share pie
axes[1,2].pie(seg_summary["Total_Revenue"], labels=seg_summary["Segment"],
              autopct="%1.1f%%", colors=seg_summary["Color"], startangle=140,
              textprops={"fontsize": 8})
axes[1,2].set_title("Revenue Share by Segment")

plt.tight_layout()
plt.savefig("outputs/rfm_segmentation.png", dpi=150)
plt.close()
print("\n  📊 Chart saved → outputs/rfm_segmentation.png")

# ─── SEGMENT STRATEGY TABLE ─────────────────────────────────────
strategies = {
    "VIP":                  "Exclusive loyalty rewards, early access, personal account mgr.",
    "Loyal":                "Upsell premium tiers, referral incentives, anniversary offers.",
    "New":                  "Welcome series, onboarding guides, first repeat-purchase coupon.",
    "High-Value Prospect":  "Targeted campaigns on high-margin products, bundle deals.",
    "At-Risk":              "Win-back email campaigns, personalised discount (10–15%).",
    "Lost":                 "Deep discount re-engagement (20%+) or sunset gracefully.",
    "Regular":              "Nurture with content marketing, seasonal promotions.",
}
print("\n📋 Recommended CRM Strategies:")
for seg, strat in strategies.items():
    print(f"  [{seg:22s}] {strat}")

# ─── SAVE OUTPUTS ───────────────────────────────────────────────
rfm.to_csv("data/rfm_segments.csv", index=False)
seg_summary.to_csv("data/rfm_segment_summary.csv", index=False)
print(f"\n✅ RFM data saved → data/rfm_segments.csv")
print("=" * 65)
print("  MODULE 4 COMPLETE")
print("=" * 65)
