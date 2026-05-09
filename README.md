# 📊 AI-Powered Market Intelligence & Sales Analytics System

> **Professional Portfolio Project** | End-to-End Data Analysis & Business Intelligence

---

## 🎯 Project Overview

A full-stack data analytics solution simulating a senior consulting engagement for a retail/e-commerce client. This project demonstrates real-world data science skills across the entire analytics lifecycle — from raw data ingestion to executive-level business recommendations.

---

## 🗂️ Project Structure

```
market_intelligence/
│
├── data/                          # Data storage
│   ├── raw_sales_data.csv         # Generated raw dataset (10K+ rows)
│   ├── clean_sales_data.csv       # Cleaned + feature-engineered data
│   ├── rfm_segments.csv           # Customer RFM scores & segments
│   └── sales_forecast.csv         # 6-month revenue forecast
│
├── src/                           # Python analysis modules
│   ├── generate_dataset.py        # Synthetic dataset generator
│   ├── data_cleaning.py           # Data cleaning & feature engineering
│   ├── eda_analysis.py            # Exploratory data analysis
│   ├── rfm_segmentation.py        # RFM customer segmentation
│   ├── sales_forecasting.py       # Sales forecasting model
│   └── business_insights.py       # BI insights report generator
│
├── dashboard/
│   └── streamlit_dashboard.py     # Interactive Streamlit dashboard
│
├── outputs/                       # Generated charts & visualizations
│   ├── outlier_boxplots.png
│   ├── eda_top_products.png
│   ├── eda_region_analysis.png
│   ├── eda_category_performance.png
│   ├── eda_seasonal_trends.png
│   ├── eda_customer_analysis.png
│   ├── eda_correlation_heatmap.png
│   ├── rfm_segmentation.png
│   ├── sales_forecast.png
│   └── executive_kpi_dashboard.png
│
├── reports/
│   └── business_insights_report.txt  # Full consulting report
│
├── run_pipeline.py                # Master pipeline runner
├── requirements.txt               # Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
```bash
python run_pipeline.py
```

### 3. Launch the Dashboard
```bash
streamlit run dashboard/streamlit_dashboard.py
```

---

## 📋 Modules Breakdown

| Module | Description | Key Techniques |
|--------|-------------|----------------|
| 1. Dataset Generation | Synthetic retail data (10K rows) | Seasonality, Pareto distribution |
| 2. Data Cleaning | Missing values, duplicates, outliers | IQR, Winsorizing, Feature Engineering |
| 3. EDA | Product, region, customer, trend analysis | Seaborn, Matplotlib, Statistical Analysis |
| 4. RFM Segmentation | 7-tier customer segmentation | Quintile scoring, Behavioral clustering |
| 5. Sales Forecasting | 6-month revenue forecast | Polynomial Regression + Fourier Seasonality |
| 6. Business Insights | Executive consulting report | KPI analysis, Strategy recommendations |
| 7. Dashboard | Interactive BI dashboard | Streamlit, Plotly |

---

## 📊 Dataset Schema

| Column | Type | Description |
|--------|------|-------------|
| Order ID | String | Unique order identifier |
| Order Date | Date | Purchase date |
| Ship Date | Date | Shipment date |
| Ship Mode | Category | Shipping tier |
| Customer ID | String | Unique customer identifier |
| Segment | Category | Consumer / Corporate / Home Office |
| Region | Category | East / West / Central / South |
| Category | Category | Technology / Furniture / Office Supplies |
| Sub-Category | Category | Product sub-type |
| Unit Price | Float | Price per unit ($) |
| Quantity | Integer | Units ordered |
| Discount | Float | Discount rate (0–0.45) |
| Sales | Float | Net revenue ($) |
| Cost | Float | Cost of goods sold ($) |
| Profit | Float | Net profit ($) |
| Profit Margin % | Float | Profit/Sales × 100 |

---

## 🔑 Key Business Insights

- **VIP customers** drive ~40%+ of revenue from <15% of customers
- **Q4 seasonality** drives 35%+ of annual revenue
- **Discounts >20%** consistently destroy margin
- **Central & South regions** are growth opportunity zones
- **6-month revenue forecast**: $2M+ with model R² > 0.85

---

## 🛠️ Tech Stack

- **Python 3.9+** — Core language
- **Pandas & NumPy** — Data manipulation
- **Matplotlib & Seaborn** — Static visualizations
- **Plotly** — Interactive charts
- **Scikit-learn** — Machine learning / forecasting
- **Streamlit** — Dashboard framework

---

## 📄 Resume Bullet Points

```
• Built end-to-end retail analytics pipeline processing 10,000+ transactions,
  delivering $2M+ revenue forecast with 85%+ model accuracy (R²)

• Implemented RFM customer segmentation identifying 7 behavioral tiers,
  enabling targeted CRM campaigns with estimated 15–25% churn recovery

• Engineered 15+ features from raw transactional data including profit margin,
  seasonality indices, and shipping efficiency KPIs

• Developed interactive Streamlit/Plotly BI dashboard with real-time filtering
  across 4 dimensions (year, region, category, segment)

• Delivered executive consulting report with pricing strategy recommendations
  projected to improve average profit margin by 3–5 percentage points
```

---

## 👨‍💼 About This Project

Built as a **senior-level portfolio project** simulating a real consulting engagement. Suitable for Data Analyst, Business Intelligence Analyst, and Data Scientist interview portfolios.

---

*© 2025 AI-Powered Market Intelligence System*
