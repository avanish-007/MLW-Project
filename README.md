# AeroSense-AI

Air-quality monitoring and forecasting dashboard built with Streamlit.

## Run locally (Windows)

Open a terminal in the project root (`d:\MLW-Project-main`) and run:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit opens the app at `http://localhost:8501`. Keep the terminal open while
using the app; press Ctrl+C there to stop it. Run the command from the project
root so the `dataset/` and `pages/` directories are found.

The dashboard uses the CSV files in `dataset/` by default. To use a different
folder, set `AEROSENSE_DATA_DIR` to the directory containing the CSV files.

## Next-day forecast

The **AQI Forecasting** page needs only a city selection. It loads that city's
available history and predicts the next calendar day's AQI and CPCB category.
You can optionally upload a daily history CSV with `City`, `Date` (or
`Timestamp`), and `AQI`; pollutant columns are used when present. No daily
pollutant values need to be typed into the app.

The included `city_day.csv` ends on 2020-07-01, so its default forecast is a
historical demonstration. Upload recent observations before using the result as
a current forecast. Retrain after updating the data:

```powershell
.\.venv\Scripts\python.exe -m src.train_model --granularity daily --scope city --no-tune
.\.venv\Scripts\python.exe -m src.eda_report
```

The training target matches the exact next calendar day; records with missing
next-day AQI are excluded. Evaluation uses chronological train/validation/test
periods. See `results/aqi_eda_report.md`,
`results/next_day_model_comparison.csv`, and
`results/next_day_per_city_metrics.csv` for EDA and holdout results.

## Notes

- `app.py` is the project-root Streamlit entry point. Keeping it beside `pages/`
	lets Streamlit discover the multipage navigation.
- The application has a Python dependency list in `requirements.txt`.
- The XGBoost and LightGBM training integrations are optional; the core app and
	baseline model pipeline do not require them.
