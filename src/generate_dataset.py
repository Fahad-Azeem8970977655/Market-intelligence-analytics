"""
AI-Powered Market Intelligence & Sales Analytics System
Dataset Generator - Simulates a realistic Superstore/E-Commerce Dataset
Author: Senior Data Analyst
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
N_ROWS = 10_000
START_DATE = datetime(2021, 1, 1)
END_DATE   = datetime(2024, 12, 31)

REGIONS     = ["East", "West", "Central", "South"]
STATES = {
    "East":    ["New York", "Pennsylvania", "New Jersey", "Massachusetts", "Connecticut"],
    "West":    ["California", "Washington", "Oregon", "Nevada", "Arizona"],
    "Central": ["Illinois", "Ohio", "Michigan", "Indiana", "Missouri"],
    "South":   ["Texas", "Florida", "Georgia", "North Carolina", "Virginia"],
}
SEGMENTS    = ["Consumer", "Corporate", "Home Office"]
SHIP_MODES  = ["Standard Class", "Second Class", "First Class", "Same Day"]
CATEGORIES  = {
    "Technology":       ["Laptops", "Smartphones", "Tablets", "Printers", "Monitors",
                         "Keyboards", "Webcams", "Headphones", "Smart Watches", "Routers"],
    "Furniture":        ["Chairs", "Desks", "Bookcases", "Tables", "Sofas",
                         "Filing Cabinets", "Shelving Units", "Lamps", "Rugs", "Mirrors"],
    "Office Supplies":  ["Binders", "Paper", "Pens", "Staplers", "Folders",
                         "Envelopes", "Labels", "Scissors", "Tape", "Markers"],
}

PRICE_RANGE = {
    "Laptops": (600, 2500), "Smartphones": (400, 1800), "Tablets": (250, 1200),
    "Printers": (100, 800), "Monitors": (150, 1200), "Keyboards": (20, 200),
    "Webcams": (30, 300), "Headphones": (50, 500), "Smart Watches": (150, 800),
    "Routers": (40, 400), "Chairs": (80, 1500), "Desks": (100, 2000),
    "Bookcases": (60, 600), "Tables": (100, 1800), "Sofas": (300, 3000),
    "Filing Cabinets": (80, 500), "Shelving Units": (40, 400), "Lamps": (20, 300),
    "Rugs": (30, 800), "Mirrors": (25, 500), "Binders": (5, 50), "Paper": (8, 80),
    "Pens": (3, 30), "Staplers": (10, 60), "Folders": (4, 40), "Envelopes": (5, 45),
    "Labels": (4, 35), "Scissors": (6, 40), "Tape": (3, 25), "Markers": (4, 35),
}

DISCOUNT_BY_CATEGORY = {
    "Technology": (0, 0.25), "Furniture": (0, 0.35), "Office Supplies": (0, 0.45)
}

def random_date(start, end):
    return start + timedelta(days=random.randint(0, (end - start).days))

def apply_seasonality(date, base_sales):
    month = date.month
    # Q4 peak, summer mid, Q1 low
    factors = {1:0.75, 2:0.78, 3:0.85, 4:0.90, 5:0.95, 6:1.00,
               7:1.05, 8:1.10, 9:1.15, 10:1.20, 11:1.45, 12:1.50}
    return base_sales * factors[month]

print("🔄 Generating synthetic retail dataset...")

rows = []
customer_ids = [f"CUST-{str(i).zfill(5)}" for i in range(1, 1501)]
customer_names = [f"Customer_{i}" for i in range(1, 1501)]
customer_map   = dict(zip(customer_ids, customer_names))

order_counter = 1
for _ in range(N_ROWS):
    order_id    = f"ORD-{str(order_counter).zfill(6)}"
    order_date  = random_date(START_DATE, END_DATE)
    ship_days   = {"Standard Class":5,"Second Class":3,"First Class":2,"Same Day":0}
    ship_mode   = random.choice(SHIP_MODES)
    ship_date   = order_date + timedelta(days=ship_days[ship_mode] + random.randint(0,2))

    customer_id   = random.choice(customer_ids)
    customer_name = customer_map[customer_id]
    segment       = random.choices(SEGMENTS, weights=[55, 30, 15])[0]
    region        = random.choices(REGIONS, weights=[30, 28, 22, 20])[0]
    state         = random.choice(STATES[region])
    city          = f"{state}_City_{random.randint(1,5)}"
    postal_code   = str(random.randint(10000, 99999))

    category    = random.choices(list(CATEGORIES.keys()), weights=[35, 30, 35])[0]
    sub_cat     = random.choice(CATEGORIES[category])
    product_id  = f"PROD-{sub_cat[:3].upper()}-{random.randint(100,999)}"
    product_name= f"{sub_cat} Model {random.choice(['Pro','Plus','Elite','Basic','Ultra'])}"

    lo, hi      = PRICE_RANGE[sub_cat]
    unit_price  = round(random.uniform(lo, hi), 2)
    quantity    = random.choices([1,2,3,4,5,6,7,8,9,10], weights=[30,25,18,10,6,4,3,2,1,1])[0]

    d_lo, d_hi  = DISCOUNT_BY_CATEGORY[category]
    discount    = round(random.choices(
        [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45],
        weights=[40, 15, 15, 10, 8, 5, 3, 2, 1, 1]
    )[0], 2)
    discount    = min(discount, d_hi)

    base_sales  = unit_price * quantity * (1 - discount)
    sales       = round(apply_seasonality(order_date, base_sales), 2)

    cost_pct    = {"Technology": 0.65, "Furniture": 0.55, "Office Supplies": 0.40}[category]
    cost        = round(sales * cost_pct * random.uniform(0.9, 1.1), 2)
    profit      = round(sales - cost, 2)

    # Inject ~3% missing values
    if random.random() < 0.03:
        postal_code = np.nan
    if random.random() < 0.02:
        ship_date = pd.NaT

    rows.append({
        "Order ID": order_id, "Order Date": order_date, "Ship Date": ship_date,
        "Ship Mode": ship_mode, "Customer ID": customer_id, "Customer Name": customer_name,
        "Segment": segment, "City": city, "State": state, "Postal Code": postal_code,
        "Region": region, "Product ID": product_id, "Category": category,
        "Sub-Category": sub_cat, "Product Name": product_name,
        "Unit Price": unit_price, "Quantity": quantity, "Discount": discount,
        "Sales": sales, "Cost": cost, "Profit": profit,
    })
    order_counter += 1

df = pd.DataFrame(rows)

# Inject duplicate rows (~1%)
dup_rows = df.sample(frac=0.01, random_state=42)
df = pd.concat([df, dup_rows], ignore_index=True)

os.makedirs("data", exist_ok=True)
df.to_csv("data/raw_sales_data.csv", index=False)
print(f"✅ Dataset saved: data/raw_sales_data.csv  |  Shape: {df.shape}")
print(df.head(3).to_string())
