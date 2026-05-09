"""
AI-Powered Market Intelligence & Sales Analytics System
Module 5: Sales Forecasting
Author: Senior Data Analyst
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import warnings, os
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

print("=" * 65)
print("  MODULE 5 — SALES FORECASTING")
print("=" * 65)

df = pd.read_csv("data/clean_sales_data.csv", parse_dates=["Order Date"])

# ─────────────────────────────────────────────────────────────────
# BUILD MONTHLY TIME SERIES
# ─────────────────────────────────────────────────────────────────
monthly = (df.groupby(pd.Grouper(key="Order Date", freq="ME"))
             .agg(Sales=("Sales","sum"),
                  Orders=("Order ID","count"),
                  Profit=("Profit","sum"))
             .reset_index())
monthly.rename(columns={"Order Date":"Date"}, inplace=True)
monthly["Month_Num"] = range(1, len(monthly) + 1)
monthly["Month"]     = monthly["Date"].dt.month
monthly["Year"]      = monthly["Date"].dt.year
monthly["Quarter"]   = monthly["Date"].dt.quarter

# Fourier terms to capture seasonality
for k in [1, 2]:
    monthly[f"sin_{k}"] = np.sin(2 * np.pi * k * monthly["Month"] / 12)
    monthly[f"cos_{k}"] = np.cos(2 * np.pi * k * monthly["Month"] / 12)

print(f"\n📅 Monthly time series: {len(monthly)} periods "
      f"({monthly['Date'].min().date()} → {monthly['Date'].max().date()})")
print(monthly[["Date","Sales","Orders","Profit"]].tail(6).to_string(index=False))

# ─────────────────────────────────────────────────────────────────
# MODEL 1 — POLYNOMIAL REGRESSION WITH SEASONALITY
# ─────────────────────────────────────────────────────────────────
print("\n🤖 Training Polynomial Regression + Fourier Seasonality Model...")

FEATURES = ["Month_Num","sin_1","cos_1","sin_2","cos_2"]
X = monthly[FEATURES].values
y = monthly["Sales"].values

# Train/test split (last 6 months as hold-out)
split    = len(monthly) - 6
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

poly   = PolynomialFeatures(degree=2, include_bias=False)
X_tr_p = poly.fit_transform(X_train)
X_te_p = poly.transform(X_test)

model  = LinearRegression()
model.fit(X_tr_p, y_train)

y_pred_train = model.predict(X_tr_p)
y_pred_test  = model.predict(X_te_p)

def eval_metrics(y_true, y_pred, label):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    print(f"\n  📏 {label}:")
    print(f"     MAE  = ${mae:>12,.0f}")
    print(f"     RMSE = ${rmse:>12,.0f}")
    print(f"     R²   = {r2:>12.4f}")
    print(f"     MAPE = {mape:>11.2f}%")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}

train_metrics = eval_metrics(y_train, y_pred_train, "Training Set")
test_metrics  = eval_metrics(y_test,  y_pred_test,  "Hold-Out Test Set (last 6 mo)")

# ─────────────────────────────────────────────────────────────────
# MODEL 2 — MOVING AVERAGE (BENCHMARK)
# ─────────────────────────────────────────────────────────────────
print("\n📊 Moving Average Benchmark (3-month rolling)...")
monthly["MA_3"]  = monthly["Sales"].rolling(3).mean()
monthly["MA_6"]  = monthly["Sales"].rolling(6).mean()
monthly["MA_12"] = monthly["Sales"].rolling(12).mean()

# ─────────────────────────────────────────────────────────────────
# FORECAST NEXT 6 MONTHS
# ─────────────────────────────────────────────────────────────────
print("\n🔮 Forecasting Next 6 Months...")
last_date   = monthly["Date"].max()
future_dates = pd.date_range(start=last_date + pd.offsets.MonthEnd(1),
                              periods=6, freq="ME")
future_nums  = np.arange(len(monthly) + 1, len(monthly) + 7)
future_months = future_dates.month.values

future_df = pd.DataFrame({
    "Date":      future_dates,
    "Month_Num": future_nums,
    "Month":     future_months
})
for k in [1, 2]:
    future_df[f"sin_{k}"] = np.sin(2 * np.pi * k * future_df["Month"] / 12)
    future_df[f"cos_{k}"] = np.cos(2 * np.pi * k * future_df["Month"] / 12)

X_future   = future_df[FEATURES].values
X_future_p = poly.transform(X_future)
forecast   = model.predict(X_future_p)

# Add confidence interval (±1.5 * RMSE)
rmse       = np.sqrt(mean_squared_error(y_test, y_pred_test))
future_df["Forecast"]       = forecast
future_df["Forecast_Lower"] = forecast - 1.5 * rmse
future_df["Forecast_Upper"] = forecast + 1.5 * rmse

print(f"\n  {'Date':<12} {'Forecast ($)':>14} {'Lower ($)':>14} {'Upper ($)':>14}")
print("  " + "─" * 56)
for _, row in future_df.iterrows():
    print(f"  {str(row['Date'].date()):<12} "
          f"${row['Forecast']:>13,.0f}  "
          f"${row['Forecast_Lower']:>13,.0f}  "
          f"${row['Forecast_Upper']:>13,.0f}")

total_6mo = forecast.sum()
print(f"\n  📈 Total forecasted revenue (next 6 months): ${total_6mo:,.0f}")

# ─────────────────────────────────────────────────────────────────
# VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(16, 15))
fig.suptitle("Sales Forecasting — Polynomial Regression + Seasonality", fontsize=15, fontweight="bold")

# 1. Actual vs Fitted + Forecast
axes[0].plot(monthly["Date"], monthly["Sales"]/1e3, label="Actual Sales",
             color="#1A5276", linewidth=2)
axes[0].plot(monthly["Date"][:split], y_pred_train/1e3, label="Model Fit (Train)",
             color="#117A65", linewidth=1.5, linestyle="--")
axes[0].plot(monthly["Date"][split:], y_pred_test/1e3, label="Model Fit (Test)",
             color="#D4AC0D", linewidth=1.5, linestyle="--")
axes[0].plot(future_df["Date"], future_df["Forecast"]/1e3, label="Forecast (Next 6M)",
             color="#E74C3C", linewidth=2, linestyle="-", marker="o")
axes[0].fill_between(future_df["Date"],
                     future_df["Forecast_Lower"]/1e3,
                     future_df["Forecast_Upper"]/1e3,
                     alpha=0.25, color="#E74C3C", label="95% CI")
axes[0].axvline(monthly["Date"].iloc[split], color="gray", linestyle=":", linewidth=1)
axes[0].set_title("Actual vs Fitted vs Forecast ($ Thousands)")
axes[0].set_ylabel("Sales ($ K)")
axes[0].legend()
axes[0].grid(alpha=0.3)

# 2. Moving averages
axes[1].plot(monthly["Date"], monthly["Sales"]/1e3, label="Actual", color="#1A5276", alpha=0.5)
axes[1].plot(monthly["Date"], monthly["MA_3"]/1e3, label="3-MA", color="#E74C3C", linewidth=1.5)
axes[1].plot(monthly["Date"], monthly["MA_6"]/1e3, label="6-MA", color="#D4AC0D", linewidth=1.5)
axes[1].plot(monthly["Date"], monthly["MA_12"]/1e3, label="12-MA", color="#117A65", linewidth=2)
axes[1].set_title("Moving Average Smoothing (3/6/12 Months)")
axes[1].set_ylabel("Sales ($ K)")
axes[1].legend()
axes[1].grid(alpha=0.3)

# 3. Forecast bar chart
bar_colors = ["#1A5276"] * len(monthly) + ["#E74C3C"] * len(future_df)
all_dates  = list(monthly["Date"]) + list(future_df["Date"])
all_vals   = list(monthly["Sales"]/1e3) + list(future_df["Forecast"]/1e3)
axes[2].bar(range(len(all_dates)), all_vals, color=bar_colors, alpha=0.85)
axes[2].set_xticks(range(0, len(all_dates), 3))
axes[2].set_xticklabels(
    [str(d.date())[:7] for d in all_dates[::3]], rotation=45, ha="right", fontsize=8)
axes[2].set_title("Monthly Sales + 6-Month Forecast (Bar Chart)")
axes[2].set_ylabel("Sales ($ K)")

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#1A5276", label="Historical"),
                   Patch(facecolor="#E74C3C", label="Forecast")]
axes[2].legend(handles=legend_elements)

plt.tight_layout()
plt.savefig("outputs/sales_forecast.png", dpi=150)
plt.close()
print("\n  📊 Forecast chart saved → outputs/sales_forecast.png")

# ─── SAVE FORECAST ───────────────────────────────────────────────
future_df[["Date","Forecast","Forecast_Lower","Forecast_Upper"]].to_csv(
    "data/sales_forecast.csv", index=False)
print(f"  ✅ Forecast data saved → data/sales_forecast.csv")
print("=" * 65)
print("  MODULE 5 COMPLETE")
print("=" * 65)
