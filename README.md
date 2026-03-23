# Delhi Air Quality Analysis and Forecasting

This repository contains my submission for the Novintix AI/ML assignment using the **Delhi** city-level AQI dataset from UrbanEmissions. The project covers:

- Exploratory data analysis on AQI trends and pollutant patterns
- Supervised learning for next-day AQI forecasting
- Unsupervised learning for pollution clustering
- A simple AI-style seasonal pollution insight generator

## Dataset

- Source: https://urbanemissions.info/india-air-quality/india-ncap-aqi-indian-cities-2015-2023/
- Selected city: **Delhi**
- File used: `data/raw/Delhi_AQIBulletins.csv`
- Available date range in this file: **2015-05-01 to 2023-12-31**
- Rows: **3,143**

I chose Delhi because it has a long history, strong seasonal variation, and enough signal to demonstrate all four tasks clearly.

## Problem Breakdown

### Task 1: EDA

Implemented:

- Time-series trend plot for `Index Value`
- Missing-date detection using a complete daily calendar
- Abnormal-reading detection using large day-to-day AQI jumps
- Prominent pollutant distribution visualization over time

Key findings:

- Missing dates in the daily record: **24**
- Missing `No. Stations` values: **13**
- Abnormal day-to-day AQI jumps detected: **61**
- Most frequent prominent pollutants:
  - `PM2.5`: 2,537 mentions
  - `PM10`: 2,137 mentions
  - `O3`: 502 mentions
  - `CO`: 296 mentions

### Task 2: Supervised Learning

Approach:

- Converted the AQI series into a daily time series
- Reindexed missing dates and filled them with time interpolation only for forecasting
- Built a **7-day windowed supervised dataset**
- Used a chronological split:
  - Train: data before **2023-01-01**
  - Test: data from **2023-01-01** onward
- Compared:
  - Naive lag-1 baseline
  - Linear Regression
  - Gradient Boosting Regressor

Model comparison:

| Model | MAE | RMSE | MAPE | R2 |
| --- | ---: | ---: | ---: | ---: |
| Gradient Boosting Regressor | 30.67 | 41.32 | 18.76% | 0.846 |
| Linear Regression | 31.26 | 42.04 | 18.83% | 0.841 |
| Naive Baseline (lag_1) | 32.64 | 45.25 | 18.95% | 0.815 |

Selected best model: **Gradient Boosting Regressor**

### Task 3: Unsupervised Learning

Approach:

- Built a **KMeans clustering model with 3 clusters**
- Used `Index Value` as the primary feature
- Ordered clusters by centroid and mapped them to:
  - Low Pollution
  - Medium Pollution
  - High Pollution

Cluster interpretation:

| Cluster | AQI range | Mean AQI | Days | Share |
| --- | --- | ---: | ---: | ---: |
| Low Pollution | 41 to 171 | 111.4 | 1,220 | 38.8% |
| Medium Pollution | 172 to 294 | 232.0 | 1,122 | 35.7% |
| High Pollution | 295 to 497 | 357.4 | 801 | 25.5% |

### Task 4: Seasonal Pollution Pattern Detector

Approach:

- Computed monthly average AQI values
- Categorized monthly averages into:
  - Clean: AQI <= 100
  - Moderate: 100 < AQI <= 200
  - High Pollution: AQI > 200
- Marked months as **consistently high** when:
  - High-pollution frequency across years >= 60%
  - Average monthly AQI > 200

Key seasonal findings:

- Highest average month: **November (348.7)**
- Cleanest average month: **August (103.6)**, though it is still in the moderate band
- Consistently high-pollution months:
  - January
  - February
  - April
  - May
  - October
  - November
  - December

Automated seasonal insight:

> Delhi shows a strong seasonal pollution cycle. November has the highest average AQI (348.7), while August is the cleanest month on average (103.6). Consistently high-pollution months are: January, February, April, May, October, November, December. Overall, pollution worsens after the monsoon and peaks in late autumn to winter.

## Repository Structure

```text
.
├── data/
│   └── raw/
│       └── Delhi_AQIBulletins.csv
├── outputs/
│   ├── figures/
│   ├── tables/
│   ├── results.json
│   ├── seasonal_insight.txt
│   └── summary.md
├── src/
│   └── air_quality_assignment.py
├── run_analysis.py
├── requirements.txt
└── README.md
```

## How to Run

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate it

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the full pipeline

```bash
python run_analysis.py
```

This generates all plots, tables, and summary files under `outputs/`.

## Main Output Files

Figures:

- `outputs/figures/eda_index_trend_missing_abnormal.png`
- `outputs/figures/eda_pollutant_distribution_over_time.png`
- `outputs/figures/forecast_actual_vs_predicted.png`
- `outputs/figures/cluster_distribution.png`
- `outputs/figures/seasonal_monthly_average_pattern.png`

Tables:

- `outputs/tables/missing_dates.csv`
- `outputs/tables/abnormal_jumps.csv`
- `outputs/tables/forecast_metrics.csv`
- `outputs/tables/forecast_best_model_predictions.csv`
- `outputs/tables/cluster_ranges.csv`
- `outputs/tables/monthly_summary.csv`

## Notes and Assumptions

- The raw Delhi file already contains one row per available day.
- Missing dates were preserved for EDA reporting and filled only for forecasting so the model could use a continuous daily series.
- Clustering used only `Index Value`, as requested.
- The code is structured so another city can be analyzed by supplying a different CSV with the same schema:

```bash
python run_analysis.py --csv-path data/raw/AnotherCity_AQIBulletins.csv
```

## Visual Outputs

### EDA Trend

![EDA Trend](outputs/figures/eda_index_trend_missing_abnormal.png)

### Forecasting

![Forecasting](outputs/figures/forecast_actual_vs_predicted.png)

### Clustering

![Clustering](outputs/figures/cluster_distribution.png)

### Seasonal Pattern

![Seasonal Pattern](outputs/figures/seasonal_monthly_average_pattern.png)
