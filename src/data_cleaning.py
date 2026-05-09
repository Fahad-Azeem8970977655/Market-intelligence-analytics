"""
AI-Powered Market Intelligence & Sales Analytics System
Module 2: Data Cleaning & Feature Engineering
Author: Senior Data Analyst
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os, warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# STEP 1 – LOAD RAW DATA
# ─────────────────────────────────────────────────────────────────
print("=" * 65)
print("  MODULE 2 — DATA CLEANING & FEATURE ENGINEERING")
print("=" * 65)

df = pd.read_csv("data/raw_sales_data.csv", parse_dates=["Order Date", "Ship Date"])

print(f"\n📂 Raw dataset shape : {df.shape}")
print(f"📋 Columns          : {list(df.columns)}")
print(f"\n🔍 Data types:\n{df.dtypes}")
print(f"\n❓ Missing values:\n{df.isnull().sum()}")
print(f"\n📊 Basic stats:\n{df[['Sales','Profit','Quantity','Discount']].describe().round(2)}")

# ─────────────────────────────────────────────────────────────────
# STEP 2 – HANDLE MISSING VALUES
# ─────────────────────────────────────────────────────────────────
print("\n" + "─" * 55)
print("STEP 2 — Handling Missing Values")
print("─" * 55)

# Postal Code: fill with "UNKNOWN" (categorical)
df["Postal Code"] = df["Postal Code"].fillna("UNKNOWN")

# Ship Date: fill with Order Date + median shipping days per mode
median_ship_days = (
    df.dropna(subset=["Ship Date"])
      .assign(ship_days=lambda x: (x["Ship Date"] - x["Order Date"]).dt.days)
      .groupby("Ship Mode")["ship_days"]
      .median()
      .round()
      .astype(int)
)
print(f"\nMedian ship days by mode:\n{median_ship_days}")

def fill_ship_date(row):
    if pd.isnull(row["Ship Date"]):
        delta = median_ship_days.get(row["Ship Mode"], 3)
        return row["Order Date"] + pd.Timedelta(days=int(delta))
    return row["Ship Date"]

df["Ship Date"] = df.apply(fill_ship_date, axis=1)

print(f"\n✅ Missing values after cleaning:\n{df.isnull().sum()}")

# ─────────────────────────────────────────────────────────────────
# STEP 3 – REMOVE DUPLICATES
# ─────────────────────────────────────────────────────────────────
print("\n" + "─" * 55)
print("STEP 3 — Removing Duplicates")
print("─" * 55)

before = len(df)
df = df.drop_duplicates(subset=["Order ID", "Product ID", "Order Date", "Customer ID"])
after = len(df)
print(f"Rows before: {before:,}  |  Rows after: {after:,}  |  Removed: {before - after:,}")

# ─────────────────────────────────────────────────────────────────
# STEP 4 – OUTLIER DETECTION (IQR METHOD)
# ─────────────────────────────────────────────────────────────────
print("\n" + "─" * 55)
print("STEP 4 — Outlier Detection (IQR Method)")
print("─" * 55)

def detect_outliers_iqr(series, label):
    Q1   = series.quantile(0.25)
    Q3   = series.quantile(0.75)
    IQR  = Q3 - Q1
    lo   = Q1 - 1.5 * IQR
    hi   = Q3 + 1.5 * IQR
    mask = (series < lo) | (series > hi)
    print(f"  {label:12s} | Q1={Q1:>10.2f} | Q3={Q3:>10.2f} | IQR={IQR:>10.2f} "
          f"| Bounds=[{lo:.2f}, {hi:.2f}] | Outliers={mask.sum():,}")
    return mask, lo, hi

for col in ["Sales", "Profit", "Quantity"]:
    mask, lo, hi = detect_outliers_iqr(df[col], col)

# Cap extreme outliers (winsorize) instead of dropping — preserves data
for col in ["Sales", "Profit"]:
    Q1  = df[col].quantile(0.01)
    Q99 = df[col].quantile(0.99)
    df[col] = df[col].clip(lower=Q1, upper=Q99)
    print(f"  ✂️  Winsorized {col} to [{Q1:.2f}, {Q99:.2f}]")

# Boxplot
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Outlier Detection — Box Plots (After Winsorization)", fontsize=14, fontweight="bold")
for ax, col in zip(axes, ["Sales", "Profit", "Quantity"]):
    ax.boxplot(df[col].dropna(), patch_artist=True,
               boxprops=dict(facecolor="#4A90D9", alpha=0.7))
    ax.set_title(col)
    ax.set_ylabel("Value")
plt.tight_layout()
plt.savefig("outputs/outlier_boxplots.png", dpi=150)
plt.close()
print("\n  📊 Boxplot saved → outputs/outlier_boxplots.png")

# ─────────────────────────────────────────────────────────────────
# STEP 5 – FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────
print("\n" + "─" * 55)
print("STEP 5 — Feature Engineering")
print("─" * 55)

# Time-based features
df["Order Year"]    = df["Order Date"].dt.year
df["Order Month"]   = df["Order Date"].dt.month
df["Order Quarter"] = df["Order Date"].dt.quarter
df["Order Week"]    = df["Order Date"].dt.isocalendar().week.astype(int)
df["Order DayOfWeek"] = df["Order Date"].dt.dayofweek          # 0=Mon
df["Ship Days"]     = (df["Ship Date"] - df["Order Date"]).dt.days

# Financial KPIs
df["Profit Margin %"]   = (df["Profit"] / df["Sales"] * 100).round(2)
df["Revenue per Unit"]  = (df["Sales"] / df["Quantity"]).round(2)
df["Discount Amount"]   = (df["Unit Price"] * df["Quantity"] * df["Discount"]).round(2)
df["Is Profitable"]     = (df["Profit"] > 0).astype(int)
df["Profit per Unit"]   = (df["Profit"] / df["Quantity"]).round(2)

# Customer value tier (based on single-order value)
df["Order Value Tier"] = pd.cut(
    df["Sales"],
    bins=[0, 100, 500, 1500, float("inf")],
    labels=["Low", "Medium", "High", "Premium"]
)

# Shipping efficiency flag
df["Late Shipment"] = (df["Ship Days"] > df["Ship Mode"].map(
    {"Standard Class": 5, "Second Class": 3, "First Class": 2, "Same Day": 1}
)).astype(int)

print(f"  ✅ New features added: {['Order Year','Order Month','Order Quarter','Ship Days',\
'Profit Margin %','Revenue per Unit','Discount Amount','Is Profitable',\
'Order Value Tier','Late Shipment']}")
print(f"\n  Sample engineered data:\n{df[['Sales','Profit','Profit Margin %','Revenue per Unit','Order Value Tier']].head(5).to_string()}")

# ─────────────────────────────────────────────────────────────────
# SAVE CLEAN DATA
# ─────────────────────────────────────────────────────────────────
df.to_csv("data/clean_sales_data.csv", index=False)
print(f"\n✅ Clean dataset saved → data/clean_sales_data.csv  |  Shape: {df.shape}")
print("=" * 65)
