# Daily City AQI: exploratory data analysis

## Dataset shape and coverage

- Rows and columns: **29,531 × 17**.
- Cities: **26**.
- Date range: **2015-01-01 to 2020-07-01**.
- Duplicate city-date keys: **0**.
- Rows with AQI: **24,850 (84.1%)**.
- Rows that have an exact next-calendar-day AQI pair: **24,343 (98.0% of AQI rows)**.
- City record gaps: median **1 days**, 90th percentile **1 days**.

## Missing values

| Field | Missing |
|---|---:|
| Xylene | 61.3% |
| PM10 | 37.7% |
| NH3 | 35.0% |
| Toluene | 27.2% |
| Benzene | 19.0% |
| AQI_Bucket | 15.9% |
| AQI | 15.9% |
| PM2.5 | 15.6% |
| NOx | 14.2% |
| O3 | 13.6% |
| SO2 | 13.1% |
| NO2 | 12.1% |
| NO | 12.1% |
| CO | 7.0% |
| City | 0.0% |
| Date | 0.0% |
| Timestamp | 0.0% |

## AQI distribution and category counts

- Mean **166.5**, median **118.0**, standard deviation **140.7**.
- Range **13–2049**; the high maximum indicates a long right tail/outlier exposure.

| AQI bucket | Rows |
|---|---:|
| Moderate | 8,829 |
| Satisfactory | 8,224 |
| nan | 4,681 |
| Poor | 2,781 |
| Very Poor | 2,337 |
| Good | 1,341 |
| Severe | 1,338 |

## AQI by year

| Year | Rows | Mean | Median | Maximum |
|---:|---:|---:|---:|---:|
| 2015 | 1,827 | 212.5 | 175.0 | 1247 |
| 2016 | 2,573 | 197.2 | 149.0 | 1842 |
| 2017 | 3,234 | 181.5 | 129.0 | 1747 |
| 2018 | 5,724 | 182.7 | 124.0 | 2049 |
| 2019 | 7,071 | 156.5 | 109.0 | 1719 |
| 2020 | 4,421 | 113.5 | 93.0 | 1291 |

## Pollutant relationship with AQI

Pearson correlation is descriptive, not causal; AQI is itself calculated from pollutant concentrations.

| Pollutant | Correlation |
|---|---:|
| PM10 | 0.803 |
| CO | 0.683 |
| PM2.5 | 0.659 |
| NO2 | 0.537 |
| SO2 | 0.491 |
| NOx | 0.486 |
| NO | 0.452 |
| Toluene | 0.280 |
| NH3 | 0.252 |
| O3 | 0.199 |
| Xylene | 0.166 |
| Benzene | 0.044 |

## Forecasting implications

1. A random train/test split would mix future and past observations. Forecast evaluation must hold out the latest dates.
2. A row shift does **not** mean one day for this dataset: city dates are often missing. The supervised target now joins on exactly `Timestamp + 1 day`, so training and evaluation represent the requested task.
3. Pollutants have substantial missingness (notably Xylene, PM10, and NH3). Use training-only imputers and avoid deleting most rows just to require every pollutant.
4. AQI is skewed and has extreme values; report MAE/RMSE alongside R² and compare with persistence. A single R² is not enough to judge practical error.
5. The bundled dataset ends in 2020. A model trained on it can demonstrate historical forecasting, but cannot provide a current real-world forecast until recent daily city records are added.

### Exact next-day pair counts by city

| City | Exact adjacent-day targets |
|---|---:|
| Delhi | 1,993 |
| Bengaluru | 1,901 |
| Lucknow | 1,879 |
| Chennai | 1,872 |
| Hyderabad | 1,867 |
| Patna | 1,409 |
| Gurugram | 1,401 |
| Ahmedabad | 1,298 |
| Visakhapatnam | 1,124 |
| Amritsar | 1,095 |
| Jaipur | 1,085 |
| Thiruvananthapuram | 1,040 |
| Amaravati | 798 |
| Mumbai | 769 |
| Kolkata | 752 |
| Jorapokhar | 735 |
| Brajrajnagar | 672 |
| Talcher | 659 |
| Guwahati | 490 |
| Coimbatore | 324 |
| Chandigarh | 294 |
| Bhopal | 276 |
| Shillong | 198 |
| Kochi | 155 |
| Ernakulam | 148 |
| Aizawl | 109 |
