# QuickCart-Stockout-Risk-MP7

Supervised 3-class classification pipeline built in Google Colab (`pandas`, `scikit-learn`, `matplotlib`) to predict daily stockout risk (**Safe**, **At-Risk**, **Imminent**) across QuickCart dark stores during Diwali week.

**Author:** Supriya S (`EC26B1048`) — B.Tech ECE (Semester 1), NIT Puducherry  
**Program:** UNLOX Academy — Data Science & Data Analytics (Minor Project 7)

## Problem & Operational Goal
QuickCart runs 12 dark stores across 6 Indian metros with 60 SKUs across 8 categories and 15 suppliers. Daily replenishment decisions prioritize **Recall on `Imminent`** so urgent stockouts are caught before delivery lead times run out, while keeping false-alarm fatigue low.

## Dataset & Sanity Checks
Loaded 5 relational tables from `Colab Notebooks/Minor project 7` and joined onto `fact_inventory_daily.csv` (21,600 rows spanning `2026-10-01` to `2026-10-30`):
* **Dimensions:** `dim_stores` (12), `dim_skus` (60), `dim_suppliers` (15), `dim_events` (30), `fact_inventory_daily` (21,600)
* **Class Split:** Safe `65.42%` (14,131), At-Risk `24.01%` (5,186), Imminent `10.57%` (2,283)
* **Expected Missingness:** `lead_time_days_actual` missing on `19,899 / 21,600` rows (92.1%)
* **Data-Quality Quirks Fixed:** Standardized `city_display` casing (`ST03` `BENGALURU`, `ST09` `hyderabad`) with `.str.title()`; parsed literal `'N/A'` values in `dim_suppliers.reliability_score` (`SUP06`, `SUP14`, `SUP15`) via `na_values` and imputed with training category medians
* **Signal Spikes:** Festival-week `Imminent` rate `23.31%` vs. `9.51%` non-festival; low-reliability suppliers (`< 0.75`) at `15.83%`; perishables at `12.77%` vs. `9.30%`

## Feature Engineering & Leak-Safe Split
* **Engineered Features:** `reorder_gap`, `days_of_cover_ratio`, panel-safe 3-day prior reorder history (`groupby(['store_id', 'sku_id'])` + `shift(1)` rolling sum), calendar/Diwali features (`days_since_festival_start`, multipliers), and binary flags
* **Leakage Guards:** Excluded `stockout_risk` and post-outcome `lead_time_days_actual`; computed category-median imputation on the training window only
* **Time-Based Split:** Train `2026-10-01`–`2026-10-23` (16,560 rows, `9.11%` Imminent) | Test `2026-10-24`–`2026-10-30` (5,040 rows, `15.38%` Imminent)

## Model Results (Oct 24–30 Holdout, 5,040 Rows)

| Model | Accuracy | Imminent Precision | Imminent Recall | Imminent F1 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Majority Class) | 62.28% | 0.00 | 0.00% | 0.00 |
| Logistic Regression | 90.50% | 0.66 | 91.10% | 0.77 |
| Random Forest | 93.10% | 0.91 | 62.97% | 0.74 |
| Gradient Boosting | 94.78% | 0.90 | 74.32% | 0.82 |

**Recommendation:** **Gradient Boosting** balances `94.78%` accuracy, `0.82` Imminent F1, and `0.90` precision (576/775 Imminent caught; 0 Imminent misclassified as Safe). **Logistic Regression** remains <img width="603" height="490" alt="Quickcart_Heatmap" src="https://github.com/user-attachments/assets/a9535fe1-2dbd-413c-bcff-237f52ab1c89" />
a high-recall safety net (`91.10%`) if minimizing missed stockouts outweighs `At-Risk` alert noise.

## Confusion Matrix & Repo Contents
* `quickcart_gb_confusion_matrix.png` — Gradient Boosting confusion matrix on the Oct 24–30 test set (Safe: 3,136/3,139; At-Risk: 1,065/1,126; Imminent: 576/775)
* Notebook (`.ipynb`) containing data loading, sanity checks, feature engineering, model comparison, and visualization cells
