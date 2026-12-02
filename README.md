# GDF — Grocery Demand Forecasting and Perishable Inventory Risk Analysis

## Project Team

- Daniel Pardej
- Grzegorz Rdzanek
- Krystian Selder
- Jakub Szymczak
- Maurycy Wójtowski

## Overview

This project develops a data analysis and forecasting system that predicts grocery product demand up to **28 days ahead** using historical daily sales, pricing, and calendar event records from the **Walmart M5 Forecasting – Accuracy** dataset.

Beyond demand forecasting and holiday/seasonal spike analysis, the system combines predicted demand with assumed category-level shelf-life limits, fixed supplier lead times, and **FIFO/FEFO** issuing rules to evaluate:

- **Expiration (spoilage) risk** caused by overordering,
- **Stockout (lost-sales) risk** caused by underordering,
- **Order-quantity stability** to avoid excessive replenishment swings.

> **Implementation note:** Per course guidelines, the core logic relies primarily on custom Python code and standard libraries. Every imported module, function, or class must be clearly understood and documented.

---

## Repository Structure

```text
.
├── data/
│   ├── raw/              # Full Walmart M5 CSV files (local only, git-ignored)
│   ├── processed/        # Filtered/cleaned intermediate datasets (git-ignored)
│   └── sample/           # Lightweight sample CSVs for quick local testing
├── src/
│   ├── __init__.py
│   ├── data_loader.py    # CSV parsing and dataset filtering
│   ├── eda.py            # Completeness checks, anomalies, baseline statistics
│   ├── forecasting.py    # 28-day demand forecasting and holiday/seasonal modeling
│   ├── inventory.py      # FIFO/FEFO simulation, lead times, spoilage & lost-sales risk
│   └── visualization.py  # Charts and visual diagnostics for the report
├── tests/                # Unit tests (unittest)
├── docs/                 # Project description, report drafts, exported figures
├── main.py               # Main entry point for running the pipeline
├── .gitignore
└── README.md
```
