"""
AI-Powered Market Intelligence & Sales Analytics System
Master Pipeline Runner — Executes all modules in sequence
Author: Senior Data Analyst
"""

import subprocess
import sys
import os
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║   AI-POWERED MARKET INTELLIGENCE & SALES ANALYTICS SYSTEM      ║
║   End-to-End Data Analysis Pipeline                             ║
║   Version 1.0  |  Senior Data Analyst Portfolio Project         ║
╚══════════════════════════════════════════════════════════════════╝
"""
print(BANNER)

STEPS = [
    ("Module 1 — Dataset Generation",        "src/generate_dataset.py"),
    ("Module 2 — Data Cleaning & Features",   "src/data_cleaning.py"),
    ("Module 3 — Exploratory Data Analysis",  "src/eda_analysis.py"),
    ("Module 4 — RFM Customer Segmentation",  "src/rfm_segmentation.py"),
    ("Module 5 — Sales Forecasting",          "src/sales_forecasting.py"),
    ("Module 6 — Business Intelligence",      "src/business_insights.py"),
]

total_start = time.time()
results = []

for i, (label, script) in enumerate(STEPS, 1):
    print(f"\n{'='*65}")
    print(f"  RUNNING {i}/{len(STEPS)}: {label}")
    print(f"{'='*65}")
    t0 = time.time()
    result = subprocess.run([sys.executable, script], capture_output=False, text=True)
    elapsed = time.time() - t0
    status = "✅ SUCCESS" if result.returncode == 0 else "❌ FAILED"
    results.append((label, status, elapsed))
    print(f"\n  {status}  ({elapsed:.1f}s)")

print(f"\n\n{'='*65}")
print("  PIPELINE EXECUTION SUMMARY")
print(f"{'='*65}")
for label, status, t in results:
    print(f"  {status}  {label:<45}  {t:.1f}s")

total_elapsed = time.time() - total_start
print(f"\n  Total runtime: {total_elapsed:.1f}s")
print(f"\n  📁 Output files generated:")
for root, dirs, files in os.walk("outputs"):
    for f in files:
        print(f"     outputs/{f}")
for root, dirs, files in os.walk("data"):
    for f in files:
        if "clean" in f or "rfm" in f or "forecast" in f:
            print(f"     data/{f}")
for root, dirs, files in os.walk("reports"):
    for f in files:
        print(f"     reports/{f}")

print(f"""
{'='*65}
  NEXT STEPS:
  ─────────────────────────────────────────────────────────
  Launch interactive dashboard:
    streamlit run dashboard/streamlit_dashboard.py

  View generated charts in:
    outputs/

  Read the business report:
    reports/business_insights_report.txt
{'='*65}
""")
