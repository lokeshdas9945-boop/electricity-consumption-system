# Smart Electricity Consumption Dashboard

A Streamlit dashboard for analysing and forecasting household electricity consumption.

## Requirements

- Python 3.10 or later
- The dataset file at `dataset/household_power_consumption_2020_2022.csv`

## Setup

1. **Create and activate a virtual environment** (recommended):

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

## Run

```bash
streamlit run app.py
```

The app opens automatically in your browser at `http://localhost:8501`.

## Project Structure

```
smart elec consumption system/
│
├── dataset/
│   └── household_power_consumption_2020_2022.csv
│
├── app.py               # Streamlit application entry point
├── requirements.txt     # Python dependencies
├── plan.md              # Project plan and specification
└── README.md            # This file
```

## Dashboard Sections

| # | Section | Description |
|---|---------|-------------|
| 1 | Overview | KPI cards and overall consumption trend |
| 2 | Consumption Trend Analysis | Hourly, daily and monthly patterns |
| 3 | Sub-meter Analysis | Comparison of Sub-meter 1, 2 and 3 |
| 4 | Electrical Measurements | Voltage, reactive power and current intensity |
| 5 | Data Explorer | Filtered record table and CSV download |
| 6 | Forecasting | 24-hour forecast with MAE / RMSE evaluation |

A single global date-range filter at the top of the sidebar controls Sections 1–5.
Section 6 (Forecasting) uses the full dataset to ensure sufficient training data.

## Dataset

- **File:** `dataset/household_power_consumption_2020_2022.csv`
- **Records:** ~3,996 hourly observations
- **Period:** 2020–2022 (irregularly sampled — not every hour is present)
- **Primary measure:** `hourly_consumption_kwh`
