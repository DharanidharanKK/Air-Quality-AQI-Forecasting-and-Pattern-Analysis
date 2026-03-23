# Delhi Air Quality Assignment Summary

## Dataset
- Records: 3,143
- Date range: 2015-05-01 to 2023-12-31
- Missing dates in the daily timeline: 24
- Missing `No. Stations` values: 13

## EDA
- Abnormal day-to-day jumps detected: 61
- Jump threshold used: 135.90
- Most frequent prominent pollutants:
  - PM2.5: 2537 day-level mentions
  - PM10: 2137 day-level mentions
  - O3: 502 day-level mentions
  - CO: 296 day-level mentions
  - NO2: 163 day-level mentions

## Forecasting
- Window size: 7 days
- Train rows: 2795
- Test rows: 365
- Best model: Gradient Boosting Regressor
- MAE: 30.67
- RMSE: 41.32
- MAPE: 18.76%
- R2: 0.846

## Clustering
- Low Pollution: 41.0 to 171.0 (mean 111.4, 1220 days)
- Medium Pollution: 172.0 to 294.0 (mean 232.0, 1122 days)
- High Pollution: 295.0 to 497.0 (mean 357.4, 801 days)

## Seasonal Insight
- Delhi shows a strong seasonal pollution cycle. November has the highest average AQI (348.7), while August is the cleanest month on average (103.6). Consistently high-pollution months are: January, February, April, May, October, November, December. Overall, pollution worsens after the monsoon and peaks in late autumn to winter.
