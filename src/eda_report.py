"""Create a reproducible EDA report for the bundled daily city AQI data."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import POLLUTANT_COLS, load_air_quality


def create_report(output_dir: str | Path = "results") -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_air_quality(granularity="daily", scope="city")
    pollutants = [c for c in POLLUTANT_COLS if c in df.columns]
    dates = pd.to_datetime(df["Timestamp"])
    dup_keys = int(df.duplicated(["City", "Timestamp"]).sum())
    missing = (df.isna().mean() * 100).sort_values(ascending=False)
    aqi = pd.to_numeric(df["AQI"], errors="coerce")

    complete = df.dropna(subset=["AQI"]).copy()
    complete["Timestamp"] = pd.to_datetime(complete["Timestamp"])
    complete = complete.sort_values(["City", "Timestamp"])
    next_date = complete.groupby("City")["Timestamp"].shift(-1)
    exact_next = (next_date - complete["Timestamp"]).eq(pd.Timedelta(days=1))
    paired = complete.loc[exact_next, ["City", "Timestamp", "AQI"]].copy()
    paired["next_day_AQI"] = complete.groupby("City")["AQI"].shift(-1).loc[exact_next].values

    year_stats = complete.assign(Year=complete["Timestamp"].dt.year).groupby("Year")["AQI"].agg(["count", "mean", "median", "max"])
    correlations = df[pollutants + ["AQI"]].apply(pd.to_numeric, errors="coerce").corr()["AQI"].drop("AQI").dropna().sort_values(key=lambda s: s.abs(), ascending=False)
    bucket_counts = df["AQI_Bucket"].value_counts(dropna=False)
    gap_days = complete.groupby("City")["Timestamp"].diff().dt.days
    lines = [
        "# Daily City AQI: exploratory data analysis", "",
        "## Dataset shape and coverage", "",
        f"- Rows and columns: **{df.shape[0]:,} × {df.shape[1]}**.",
        f"- Cities: **{df['City'].nunique()}**.",
        f"- Date range: **{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}**.",
        f"- Duplicate city-date keys: **{dup_keys}**.",
        f"- Rows with AQI: **{aqi.notna().sum():,} ({aqi.notna().mean():.1%})**.",
        f"- Rows that have an exact next-calendar-day AQI pair: **{int(exact_next.sum()):,} ({exact_next.mean():.1%} of AQI rows)**.",
        f"- City record gaps: median **{gap_days.median():.0f} days**, 90th percentile **{gap_days.quantile(.9):.0f} days**.",
        "",
        "## Missing values", "",
        "| Field | Missing |", "|---|---:|",
    ]
    lines += [f"| {col} | {pct:.1f}% |" for col, pct in missing.items()]
    lines += ["", "## AQI distribution and category counts", "",
              f"- Mean **{aqi.mean():.1f}**, median **{aqi.median():.1f}**, standard deviation **{aqi.std():.1f}**.",
              f"- Range **{aqi.min():.0f}–{aqi.max():.0f}**; the high maximum indicates a long right tail/outlier exposure.",
              "", "| AQI bucket | Rows |", "|---|---:|"]
    lines += [f"| {str(bucket)} | {int(count):,} |" for bucket, count in bucket_counts.items()]
    lines += ["", "## AQI by year", "", "| Year | Rows | Mean | Median | Maximum |", "|---:|---:|---:|---:|---:|"]
    lines += [f"| {int(year)} | {int(r['count']):,} | {r['mean']:.1f} | {r['median']:.1f} | {r['max']:.0f} |" for year, r in year_stats.iterrows()]
    lines += ["", "## Pollutant relationship with AQI", "", "Pearson correlation is descriptive, not causal; AQI is itself calculated from pollutant concentrations.", "", "| Pollutant | Correlation |", "|---|---:|"]
    lines += [f"| {name} | {value:.3f} |" for name, value in correlations.items()]
    lines += ["", "## Forecasting implications", "",
              "1. A random train/test split would mix future and past observations. Forecast evaluation must hold out the latest dates.",
              "2. A row shift does **not** mean one day for this dataset: city dates are often missing. The supervised target now joins on exactly `Timestamp + 1 day`, so training and evaluation represent the requested task.",
              "3. Pollutants have substantial missingness (notably Xylene, PM10, and NH3). Use training-only imputers and avoid deleting most rows just to require every pollutant.",
              "4. AQI is skewed and has extreme values; report MAE/RMSE alongside R² and compare with persistence. A single R² is not enough to judge practical error.",
              "5. The bundled dataset ends in 2020. A model trained on it can demonstrate historical forecasting, but cannot provide a current real-world forecast until recent daily city records are added.",
              "", "### Exact next-day pair counts by city", "", "| City | Exact adjacent-day targets |", "|---|---:|"]
    exact_by_city = complete.assign(exact_next=exact_next.values).groupby("City")["exact_next"].sum().sort_values(ascending=False)
    lines += [f"| {city} | {int(n):,} |" for city, n in exact_by_city.items()]
    path = out_dir / "aqi_eda_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        aqi.dropna().clip(upper=aqi.quantile(.99)).hist(bins=45, ax=axes[0, 0], color="#2878b5")
        axes[0, 0].set(title="AQI distribution (clipped at 99th percentile)", xlabel="AQI", ylabel="Rows")
        missing.sort_values().plot.barh(ax=axes[0, 1], color="#e07a5f")
        axes[0, 1].set(title="Missing values by field", xlabel="Percent missing")
        year_stats["mean"].plot(ax=axes[1, 0], marker="o", color="#3d9970")
        axes[1, 0].set(title="Mean AQI by year", xlabel="Year", ylabel="Mean AQI")
        correlations.sort_values().plot.barh(ax=axes[1, 1], color="#8064a2")
        axes[1, 1].set(title="Pollutant correlation with AQI", xlabel="Pearson correlation")
        fig.tight_layout()
        fig.savefig(out_dir / "aqi_eda.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    return path


if __name__ == "__main__":
    print(create_report())
