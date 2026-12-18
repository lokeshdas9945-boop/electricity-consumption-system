# Project Plan — Smart Electricity Consumption Dashboard

## 1. Project Overview

**Project name:** Smart Electricity Consumption Dashboard

**Goal:** Build a working Streamlit application that analyses household electricity consumption, visualizes electrical measurements, allows users to explore and download records, and evaluates a machine-learning model for forecasting the next 24 hours.

**Dataset:** `dataset/household_power_consumption_2020_2022.csv`

The dataset is expected to contain 3,995 records and these 10 columns:

- `datetime`
- `hourly_consumption_kwh`
- `Global_active_power`
- `Global_reactive_power`
- `Voltage`
- `Global_intensity`
- `Sub_metering_1`
- `Sub_metering_2`
- `Sub_metering_3`
- `valid_minutes`

The dataset contains gaps between timestamps. Treat it as irregularly sampled data rather than assuming every hour is present.

## 2. Technology Stack

- **Python** — application logic
- **Streamlit** — dashboard interface and navigation
- **Pandas / NumPy** — data loading, cleaning and aggregation
- **Plotly** — interactive charts
- **Scikit-learn** — machine-learning models and evaluation

## 3. Proposed Project Structure

```text
Smart_Electricity_Consumption/
│
├── dataset/
│   └── household_power_consumption_2020_2022.csv
│
├── app.py
├── requirements.txt
├── plan.md
├── README.md
└── .gitignore
```

Keep the project structure simple. Add another Python file only if it clearly improves maintainability and explain its purpose before adding it.

## 4. Functional Scope — Six Dashboard Sections

### Section 1: Overview
- Show exactly four KPI cards: Total, Average, Maximum and Minimum Consumption.
- Show one overall electricity consumption trend chart.
- Recalculate metrics using the global date selection.
- Use `hourly_consumption_kwh` as the primary consumption measure.
- Do not count `Global_active_power` again because it duplicates the primary consumption values in this dataset.

### Section 2: Consumption Trend Analysis
- Hourly pattern: average consumption by hour of day and the highest-average hour.
- Daily trend: daily recorded consumption as a time-series line chart.
- Monthly comparison: compare recorded consumption across months.
- Make incomplete days and missing intervals clear where they affect interpretation.

### Section 3: Sub-meter Analysis
- Daily comparison of Sub-meter 1, 2 and 3.
- Monthly comparison of the three sub-meter groups.
- Identify the group with the highest total recorded reading in the selected period.
- Verify the units before presenting totals. Do not label sub-meter values as kWh unless the dataset documentation confirms that unit.
- Do not infer separate appliance-level consumption.

### Section 4: Electrical Measurements Analysis
Show exactly three time-series charts:
- Voltage (`Voltage`), in volts (V).
- Reactive power (`Global_reactive_power`), with its verified unit.
- Current intensity (`Global_intensity`), in amperes (A).

### Section 5: Data Explorer
- Show actual records and all original columns, filtered by the global date range.
- Allow users to download the currently filtered records as CSV.
- Preserve original column names and recorded values.
- Do not add a second date filter.

### Section 6: Electricity Consumption Forecasting
- Produce a genuine next-24-hour forecast when the available history supports it.
- Show historical actual-versus-predicted results on a chronological holdout test set.
- Show a 24-row prediction table with date, time and predicted consumption in kWh.
- Report MAE and RMSE, with short plain-language explanations.
- Compare the selected model against a simple baseline.
- Keep forecasting data selection independent of a short dashboard analysis date range.

## 5. Data Preparation and Quality Rules

1. Load the CSV without modifying the source file.
2. Parse `datetime` into a datetime type and sort records chronologically.
3. Validate the expected columns and report unexpected or missing columns.
4. Check missing values, duplicate timestamps, invalid values and timestamp gaps.
5. Confirm whether `hourly_consumption_kwh` and `Global_active_power` are identical before treating them as duplicates.
6. Preserve original values for the Data Explorer download.
7. Do not invent, interpolate or silently fill missing consumption readings.
8. Distinguish recorded totals from estimates of complete-day or complete-month consumption.
9. Verify measurement units from reliable dataset metadata/documentation before displaying sub-meter totals or reactive-power units.
10. Treat `valid_minutes` as a data-quality field, not a dashboard KPI.

## 6. Forecasting Plan and Validation

Forecasting must respect the irregular timestamps.

1. Inspect the time differences between consecutive records.
2. Identify continuous hourly runs and gaps.
3. Do not create false consecutive-hour training examples across timestamp gaps.
4. Build time-based and lag features only when the required preceding observations are genuinely available.
5. Use chronological training and testing; never randomly split the time series.
6. Ensure every feature is available at the forecast origin and prevent target leakage.
7. Compare a simple baseline (for example, a suitable recent-value or seasonal-naive baseline where the data supports it) with one or more suitable Scikit-learn regressors.
8. Select a model based on holdout performance, not popularity.
9. Calculate MAE and RMSE on unseen historical test data.
10. Implement recursive 24-step forecasting correctly if later forecast steps depend on earlier predictions.
11. Do not use future actual consumption as an input to future predictions.
12. If there is insufficient continuous history for defensible training or forecasting, show a clear warning and do not present fabricated or unreliable predictions.

## 7. User Interface Requirements

- Use a clean, professional, responsive Streamlit layout.
- Provide sidebar navigation for exactly the six sections.
- Place one global date-range filter near the top of the dashboard.
- Apply the global date range to Sections 1–5.
- Keep the forecasting training/evaluation process independent of a short selected analysis period.
- Use consistent colours, readable typography, clear chart titles, axis labels, units and legends.
- Keep the interface suitable for a college project demonstration and understandable to a non-technical examiner.

## 8. Development Milestones

### Milestone 1 — Inspect the project and dataset
- Inspect existing project files before changing them.
- Confirm the CSV path, schema, record count and date range.
- Produce a concise data-quality summary, including timestamp gaps.
- Confirm measurement units where possible.

### Milestone 2 — Set up the application
- Create or update `requirements.txt`.
- Create the Streamlit entry point (`app.py`).
- Implement safe dataset loading and validation.
- Add reusable data-processing functions.

### Milestone 3 — Build dashboard filtering and layout
- Add sidebar navigation for the six required sections.
- Implement the single global date-range filter.
- Confirm consistent filtering for Sections 1–5.

### Milestone 4 — Implement analysis sections
- Build Overview.
- Build Consumption Trend Analysis.
- Build Sub-meter Analysis.
- Build Electrical Measurements Analysis.
- Build Data Explorer and filtered CSV download.

### Milestone 5 — Implement and evaluate forecasting
- Analyse continuous hourly sequences and gaps.
- Build leakage-safe chronological training and testing.
- Compare a baseline with suitable regression models.
- Display historical test predictions, MAE and RMSE.
- Generate the next 24-hour forecast only when the data supports it.

### Milestone 6 — Test and document
- Test all six sections and the global filter.
- Verify chart calculations and units.
- Verify CSV download contents.
- Verify forecasting logic and evaluation.
- Run the application and fix runtime errors.
- Complete `README.md` with setup and run instructions.

## 9. Acceptance Criteria

The project is ready for demonstration when:

- The app loads the supplied CSV file successfully.
- All six required sections are present, with no extra main sections.
- Sections 1–5 respond to the one global date-range filter.
- KPI calculations and charts use actual dataset records.
- Duplicate consumption columns are not double-counted.
- Sub-meter units are not misrepresented.
- Data Explorer displays actual records and downloads filtered CSV correctly.
- Forecast evaluation uses a chronological unseen test set and reports MAE/RMSE.
- Future predictions are genuine and use no future actual values.
- Data gaps are handled explicitly; unsupported forecasts produce a warning.
- The app runs without unresolved errors.

## 10. Explicitly Out of Scope

Do not implement:
- Correlation analysis or a correlation heatmap.
- A separate statistical-analysis or outlier-analysis section.
- Household or household-member comparisons.
- Temperature analysis.
- Individual appliance consumption detection.
- Electricity bill calculation.
- Live electricity monitoring.
- Extra dashboard sections or separate date filters.
- Synthetic or fabricated dataset records.
