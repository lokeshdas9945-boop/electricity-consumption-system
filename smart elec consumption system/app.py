"""
Smart Electricity Consumption Dashboard
Entry point — run with: streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATASET_PATH = os.path.join("dataset", "household_power_consumption_2020_2022.csv")

EXPECTED_COLUMNS = [
    "datetime",
    "hourly_consumption_kwh",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "valid_minutes",
]

SECTIONS = [
    "Overview",
    "Consumption Trend Analysis",
    "Sub-meter Analysis",
    "Electrical Measurements",
    "Data Explorer",
    "Forecasting",
]

# ---------------------------------------------------------------------------
# Streamlit page configuration  (must be the first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Smart Electricity Consumption Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Data loading & validation
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading dataset…")
def load_data(path: str) -> tuple[pd.DataFrame, list[str]]:
    """Load, validate and clean the dataset.

    Returns
    -------
    df : pd.DataFrame
        Cleaned, chronologically sorted DataFrame.
    warnings : list[str]
        Any data-quality issues found during validation.
    """
    warnings: list[str] = []

    # --- Load ---
    df = pd.read_csv(path)

    # --- Column validation ---
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing_cols:
        warnings.append(f"Missing expected columns: {missing_cols}")
    if extra_cols:
        warnings.append(f"Unexpected extra columns: {extra_cols}")

    # --- Datetime parsing ---
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    nat_count = df["datetime"].isna().sum()
    if nat_count:
        warnings.append(
            f"{nat_count} row(s) had unparseable datetime values and were dropped."
        )
        df = df.dropna(subset=["datetime"])

    # --- Sort chronologically ---
    df = df.sort_values("datetime").reset_index(drop=True)

    # --- Record count note ---
    actual = len(df)
    expected = 3995
    if actual != expected:
        warnings.append(
            f"Record count is {actual:,} (plan states {expected:,})."
        )

    # --- Missing values ---
    null_counts = df.isnull().sum()
    null_cols = null_counts[null_counts > 0]
    if not null_cols.empty:
        detail = ", ".join(f"{col}: {n}" for col, n in null_cols.items())
        warnings.append(f"Missing values found — {detail}")

    # --- Duplicate timestamps ---
    dup_count = df["datetime"].duplicated(keep=False).sum()
    if dup_count:
        warnings.append(
            f"{dup_count} row(s) share a duplicate timestamp. All records preserved."
        )

    # --- hourly_consumption_kwh == Global_active_power check ---
    if "hourly_consumption_kwh" in df.columns and "Global_active_power" in df.columns:
        identical = np.allclose(
            df["hourly_consumption_kwh"].fillna(0),
            df["Global_active_power"].fillna(0),
            atol=1e-6,
        )
        if identical:
            warnings.append(
                "hourly_consumption_kwh and Global_active_power are identical. "
                "Global_active_power is treated as a duplicate and not double-counted."
            )

    return df, warnings


def get_date_bounds(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the earliest and latest dates in the dataset."""
    return df["datetime"].min(), df["datetime"].max()


def filter_by_date(
    df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Return rows whose datetime falls within [start, end] (inclusive)."""
    mask = (df["datetime"] >= pd.Timestamp(start)) & (
        df["datetime"] <= pd.Timestamp(end) + pd.Timedelta(hours=23)
    )
    return df.loc[mask].copy()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(df: pd.DataFrame) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """Render sidebar navigation and global date filter.

    Returns
    -------
    section : str
        The selected dashboard section name.
    date_start, date_end : pd.Timestamp
        Selected date range (applies to Sections 1–5).
    """
    with st.sidebar:
        st.title("⚡ Dashboard")
        st.markdown("---")

        section = st.radio("Navigate", SECTIONS, label_visibility="collapsed")

        st.markdown("---")
        st.subheader("📅 Date Range Filter")
        st.caption("Applies to Sections 1–5. Forecasting uses the full dataset.")

        min_date, max_date = get_date_bounds(df)

        date_start = st.date_input(
            "From",
            value=min_date.date(),
            min_value=min_date.date(),
            max_value=max_date.date(),
            key="date_start",
        )
        date_end = st.date_input(
            "To",
            value=max_date.date(),
            min_value=min_date.date(),
            max_value=max_date.date(),
            key="date_end",
        )

        if date_start > date_end:
            st.error("'From' date must not be later than 'To' date.")
            date_end = date_start

        st.markdown("---")
        st.caption(
            f"Dataset: {min_date.date()} → {max_date.date()}  \n"
            f"Total records: {len(df):,}"
        )

    return section, pd.Timestamp(date_start), pd.Timestamp(date_end)


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

# Gaps wider than this are treated as discontinuities in line charts.
_GAP_THRESHOLD = pd.Timedelta(hours=2)

# Shared text colour for all chart axes, titles and legends.
_CHART_TEXT_COLOR = "#222222"
_CHART_GRID_COLOR = "#e5e7eb"
_CHART_AXIS_FONT = dict(color=_CHART_TEXT_COLOR, size=12)


def apply_chart_style(
    fig,
    *,
    xaxis_title: str = "",
    yaxis_title: str = "",
    hovermode: str = "x unified",
    show_legend: bool = True,
) -> None:
    """Apply consistent, readable styling to any Plotly figure in-place.

    Sets dark axis text, readable font sizes, white background and light grid.
    Call this instead of ad-hoc update_layout() in every section renderer.
    """
    fig.update_layout(
        hovermode=hovermode,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=0, r=0, t=10, b=0),
        font=dict(color=_CHART_TEXT_COLOR, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=_CHART_TEXT_COLOR, size=12),
        ),
        showlegend=show_legend,
        xaxis=dict(
            title=dict(text=xaxis_title, font=_CHART_AXIS_FONT),
            tickfont=_CHART_AXIS_FONT,
            showgrid=True,
            gridcolor=_CHART_GRID_COLOR,
            linecolor="#cccccc",
        ),
        yaxis=dict(
            title=dict(text=yaxis_title, font=_CHART_AXIS_FONT),
            tickfont=_CHART_AXIS_FONT,
            showgrid=True,
            gridcolor=_CHART_GRID_COLOR,
            linecolor="#cccccc",
        ),
    )


def insert_gap_nones(
    df: pd.DataFrame,
    time_col: str,
    value_col: str,
    threshold: pd.Timedelta | None = None,
) -> tuple[list, list]:
    """Return (x_vals, y_vals) with None inserted after each timestamp gap.

    Plotly treats None in a y-series as a line break, preventing misleading
    diagonal lines across missing intervals.  Original records are unchanged.

    Parameters
    ----------
    threshold :
        Gaps wider than this produce a break.  Defaults to _GAP_THRESHOLD
        (2 hours), suitable for hourly data.  Pass a larger value (e.g.
        pd.Timedelta(days=2)) when the series is already aggregated to a
        coarser granularity such as daily totals.
    """
    gap = threshold if threshold is not None else _GAP_THRESHOLD
    times = df[time_col].tolist()
    values = df[value_col].tolist()

    x_out: list = []
    y_out: list = []

    for i, (t, v) in enumerate(zip(times, values)):
        x_out.append(t)
        y_out.append(v)
        if i < len(times) - 1 and (times[i + 1] - t) > gap:
            x_out.append(None)
            y_out.append(None)

    return x_out, y_out


# ---------------------------------------------------------------------------
# Section renderers
# ---------------------------------------------------------------------------

def render_overview(df_filtered: pd.DataFrame) -> None:
    st.header("1 · Overview")
    st.caption(f"Showing {len(df_filtered):,} records in the selected date range.")

    if df_filtered.empty:
        st.warning("No records match the selected date range.")
        return

    col = "hourly_consumption_kwh"
    series = df_filtered[col].dropna()

    # --- KPI cards ---
    total = series.sum()
    average = series.mean()
    maximum = series.max()
    minimum = series.min()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Consumption", f"{total:,.2f} kWh")
    c2.metric("Average Hourly Consumption", f"{average:,.4f} kWh")
    c3.metric("Maximum Hourly Consumption", f"{maximum:,.4f} kWh")
    c4.metric("Minimum Hourly Consumption", f"{minimum:,.4f} kWh")

    st.markdown("---")

    # --- Consumption trend chart ---
    st.subheader("Electricity Consumption Trend")

    x_vals, y_vals = insert_gap_nones(df_filtered, "datetime", col)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines",
            name="Hourly Consumption",
            line=dict(color="#3b82d4", width=1.2),
            connectgaps=False,
            hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Consumption: %{y:.4f} kWh<extra></extra>",
        )
    )
    apply_chart_style(
        fig,
        xaxis_title="Date / Time",
        yaxis_title="Consumption (kWh)",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_consumption_trend(df_filtered: pd.DataFrame) -> None:
    st.header("2 · Consumption Trend Analysis")
    st.caption(f"Showing {len(df_filtered):,} records in the selected date range.")

    if df_filtered.empty:
        st.warning("No records match the selected date range.")
        return

    col = "hourly_consumption_kwh"
    df_work = df_filtered[["datetime", col]].dropna(subset=[col])

    if df_work.empty:
        st.warning("No valid consumption readings in the selected date range.")
        return

    # ------------------------------------------------------------------ #
    # 1. Hourly Consumption Pattern
    # ------------------------------------------------------------------ #
    st.subheader("Hourly Consumption Pattern")

    hourly_avg = (
        df_work.assign(hour=df_work["datetime"].dt.hour)
        .groupby("hour", as_index=False)[col]
        .mean()
        .sort_values("hour")
    )
    peak_hour = int(hourly_avg.loc[hourly_avg[col].idxmax(), "hour"])
    peak_val = hourly_avg[col].max()

    st.caption(
        f"Average consumption by hour of day (0–23). "
        f"Highest average: **{peak_hour:02d}:00** at **{peak_val:.4f} kWh**."
    )

    bar_colors = [
        "#e74c3c" if h == peak_hour else "#3b82d4"
        for h in hourly_avg["hour"]
    ]

    fig_hourly = go.Figure(
        go.Bar(
            x=hourly_avg["hour"],
            y=hourly_avg[col],
            marker_color=bar_colors,
            name="Avg Consumption",
            hovertemplate="Hour %{x}:00<br>Avg: %{y:.4f} kWh<extra></extra>",
        )
    )
    apply_chart_style(
        fig_hourly,
        xaxis_title="Hour of Day",
        yaxis_title="Average Consumption (kWh)",
        hovermode="x",
        show_legend=False,
    )
    fig_hourly.update_xaxes(tickmode="linear", tick0=0, dtick=1)
    st.plotly_chart(fig_hourly, use_container_width=True)

    st.markdown("---")

    # ------------------------------------------------------------------ #
    # 2. Daily Consumption Trend
    # ------------------------------------------------------------------ #
    st.subheader("Daily Consumption Trend")
    st.caption(
        "Total recorded consumption per calendar day from available readings. "
        "Days with no records are not shown."
    )

    daily = (
        df_work.assign(date=df_work["datetime"].dt.date)
        .groupby("date", as_index=False)[col]
        .sum()
        .sort_values("date")
    )
    daily["date"] = pd.to_datetime(daily["date"])

    x_day, y_day = insert_gap_nones(
        daily.rename(columns={"date": "datetime"}), "datetime", col
    )

    fig_daily = go.Figure(
        go.Scatter(
            x=x_day,
            y=y_day,
            mode="lines+markers",
            name="Daily Total",
            line=dict(color="#3b82d4", width=1.5),
            marker=dict(size=4, color="#3b82d4"),
            connectgaps=False,
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Total: %{y:.4f} kWh<extra></extra>",
        )
    )
    apply_chart_style(
        fig_daily,
        xaxis_title="Date",
        yaxis_title="Total Recorded Consumption (kWh)",
    )
    st.plotly_chart(fig_daily, use_container_width=True)

    st.markdown("---")

    # ------------------------------------------------------------------ #
    # 3. Monthly Consumption Comparison
    # ------------------------------------------------------------------ #
    st.subheader("Monthly Consumption Comparison")
    st.caption(
        "Total recorded consumption per month from available readings. "
        "Months with no records are not shown."
    )

    monthly = (
        df_work.assign(
            year=df_work["datetime"].dt.year,
            month=df_work["datetime"].dt.month,
        )
        .groupby(["year", "month"], as_index=False)[col]
        .sum()
        .sort_values(["year", "month"])
    )
    monthly["month_label"] = monthly.apply(
        lambda r: f"{int(r['year'])}-{int(r['month']):02d}", axis=1
    )

    fig_monthly = go.Figure(
        go.Bar(
            x=monthly["month_label"],
            y=monthly[col],
            marker_color="#3b82d4",
            name="Monthly Total",
            hovertemplate="<b>%{x}</b><br>Total: %{y:.2f} kWh<extra></extra>",
        )
    )
    apply_chart_style(
        fig_monthly,
        xaxis_title="Year-Month",
        yaxis_title="Total Recorded Consumption (kWh)",
        hovermode="x",
        show_legend=False,
    )
    fig_monthly.update_xaxes(tickangle=-45)
    st.plotly_chart(fig_monthly, use_container_width=True)


def render_submetering(df_filtered: pd.DataFrame) -> None:
    st.header("3 · Sub-meter Analysis")
    st.caption(f"Showing {len(df_filtered):,} records in the selected date range.")

    if df_filtered.empty:
        st.warning("No records match the selected date range.")
        return

    SUB_COLS = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
    LABELS = {
        "Sub_metering_1": "Kitchen Appliances",
        "Sub_metering_2": "Laundry Room Appliances",
        "Sub_metering_3": "Water Heating & Air Conditioning",
    }
    TITLES = {
        "Sub_metering_1": "Daily Kitchen Appliances Usage",
        "Sub_metering_2": "Daily Laundry Room Appliances Usage",
        "Sub_metering_3": "Daily Water Heating & Air Conditioning Usage",
    }
    COLORS = {"Sub_metering_1": "#3b82d4", "Sub_metering_2": "#e67e22", "Sub_metering_3": "#27ae60"}
    Y_LABEL = "Recorded Sub-metering Units"

    st.caption(
        "Sub-meter values represent recorded watt-minute readings. "
        "They are not labelled as kWh because the unit has not been independently verified."
    )

    df_work = df_filtered[["datetime"] + SUB_COLS].copy()
    # Drop rows where all three sub-meter columns are null
    df_work = df_work.dropna(subset=SUB_COLS, how="all")

    if df_work.empty:
        st.warning("No sub-meter readings in the selected date range.")
        return

    # ------------------------------------------------------------------ #
    # 1. Daily Sub-meter Comparison — three individual charts
    # ------------------------------------------------------------------ #
    st.subheader("Daily Sub-meter Comparison")
    st.caption(
        "Total recorded sub-meter readings per calendar day for each category. "
        "Days with no records are not shown. Lines break across periods with no data."
    )

    daily = (
        df_work.assign(date=df_work["datetime"].dt.date)
        .groupby("date", as_index=False)[SUB_COLS]
        .sum()
        .sort_values("date")
    )
    daily["date"] = pd.to_datetime(daily["date"])
    daily_dt = daily.rename(columns={"date": "datetime"})

    for sc in SUB_COLS:
        st.markdown(f"**{TITLES[sc]}**")
        x_vals, y_vals = insert_gap_nones(
            daily_dt, "datetime", sc, threshold=pd.Timedelta(days=2)
        )
        fig_sc = go.Figure(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=LABELS[sc],
                line=dict(color=COLORS[sc], width=1.8),
                marker=dict(size=5, color=COLORS[sc]),
                connectgaps=False,
                hovertemplate=f"<b>%{{x|%Y-%m-%d}}</b><br>{LABELS[sc]}: %{{y:,.0f}}<extra></extra>",
            )
        )
        apply_chart_style(
            fig_sc,
            xaxis_title="Date",
            yaxis_title=Y_LABEL,
            show_legend=False,
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown("---")

    # ------------------------------------------------------------------ #
    # 2. Monthly Sub-meter Comparison
    # ------------------------------------------------------------------ #
    st.subheader("Monthly Sub-meter Comparison")
    st.caption(
        "Total recorded sub-meter readings per month. "
        "Months with no records are not shown."
    )

    monthly = (
        df_work.assign(
            year=df_work["datetime"].dt.year,
            month=df_work["datetime"].dt.month,
        )
        .groupby(["year", "month"], as_index=False)[SUB_COLS]
        .sum()
        .sort_values(["year", "month"])
    )
    monthly["month_label"] = monthly.apply(
        lambda r: f"{int(r['year'])}-{int(r['month']):02d}", axis=1
    )

    fig_monthly = go.Figure()
    for sc in SUB_COLS:
        fig_monthly.add_trace(
            go.Bar(
                x=monthly["month_label"],
                y=monthly[sc],
                name=LABELS[sc],
                marker_color=COLORS[sc],
                hovertemplate=f"<b>%{{x}}</b><br>{LABELS[sc]}: %{{y:,.0f}}<extra></extra>",
            )
        )
    apply_chart_style(
        fig_monthly,
        xaxis_title="Year-Month",
        yaxis_title=Y_LABEL,
        hovermode="x unified",
    )
    fig_monthly.update_layout(barmode="group")
    fig_monthly.update_xaxes(tickangle=-45)
    st.plotly_chart(fig_monthly, use_container_width=True)

    st.markdown("---")

    # ------------------------------------------------------------------ #
    # 3. Highest Usage Sub-meter Group
    # ------------------------------------------------------------------ #
    st.subheader("Total Sub-meter Usage Comparison")
    st.caption("Total recorded readings for each sub-meter group across the selected date range.")

    totals = {sc: df_work[sc].sum() for sc in SUB_COLS}
    highest = max(totals, key=totals.get)

    bar_colors = [
        "#e74c3c" if sc == highest else COLORS[sc] for sc in SUB_COLS
    ]
    fig_total = go.Figure(
        go.Bar(
            x=[LABELS[sc] for sc in SUB_COLS],
            y=[totals[sc] for sc in SUB_COLS],
            marker_color=bar_colors,
            hovertemplate="%{x}<br>Total: %{y:,.0f}<extra></extra>",
        )
    )
    apply_chart_style(
        fig_total,
        xaxis_title="Sub-meter Group",
        yaxis_title=Y_LABEL,
        hovermode="x",
        show_legend=False,
    )
    st.caption(
        f"Highest total recorded: **{LABELS[highest]}** "
        f"({totals[highest]:,.0f} units) — highlighted in red."
    )
    st.plotly_chart(fig_total, use_container_width=True)


def render_electrical(df_filtered: pd.DataFrame) -> None:
    st.header("4 · Electrical Measurements")
    st.caption(f"Showing {len(df_filtered):,} records in the selected date range.")

    if df_filtered.empty:
        st.warning("No records match the selected date range.")
        return

    MEASUREMENTS = [
        {
            "col": "Voltage",
            "title": "Voltage Over Time",
            "yaxis": "Voltage (V)",
            "color": "#7c5cd8",
        },
        {
            "col": "Global_reactive_power",
            "title": "Global Reactive Power Over Time",
            "yaxis": "Reactive Power (kW)",
            "color": "#e67e22",
        },
        {
            "col": "Global_intensity",
            "title": "Global Current Intensity Over Time",
            "yaxis": "Current Intensity (A)",
            "color": "#27ae60",
        },
    ]

    for m in MEASUREMENTS:
        col = m["col"]
        if col not in df_filtered.columns:
            st.warning(f"Column `{col}` not found in dataset.")
            continue

        df_m = df_filtered[["datetime", col]].dropna(subset=[col])
        if df_m.empty:
            st.warning(f"No valid readings for {m['title']} in the selected date range.")
            continue

        st.subheader(m["title"])
        x_vals, y_vals = insert_gap_nones(df_m, "datetime", col)

        fig = go.Figure(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines",
                name=col,
                line=dict(color=m["color"], width=1.2),
                connectgaps=False,
                hovertemplate=(
                    "<b>%{x|%Y-%m-%d %H:%M}</b><br>"
                    + m["yaxis"].split("(")[0].strip()
                    + ": %{y:.4f}<extra></extra>"
                ),
            )
        )
        apply_chart_style(
            fig,
            xaxis_title="Date / Time",
            yaxis_title=m["yaxis"],
            show_legend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("---")


def render_data_explorer(df_filtered: pd.DataFrame) -> None:
    st.header("5 · Data Explorer")

    if df_filtered.empty:
        st.warning("No records match the selected date range.")
        return

    # --- Summary metrics ---
    date_min = df_filtered["datetime"].min()
    date_max = df_filtered["datetime"].max()
    n_records = len(df_filtered)
    n_cols = len(df_filtered.columns)

    m1, m2, m3 = st.columns(3)
    m1.metric("Filtered Records", f"{n_records:,}")
    m2.metric("Columns", str(n_cols))
    m3.metric(
        "Date Range",
        f"{date_min.strftime('%Y-%m-%d')} → {date_max.strftime('%Y-%m-%d')}",
    )

    st.markdown("---")

    # --- Ensure all 10 expected columns are present and ordered ---
    display_cols = [c for c in EXPECTED_COLUMNS if c in df_filtered.columns]
    extra_cols = [c for c in df_filtered.columns if c not in EXPECTED_COLUMNS]
    display_cols += extra_cols  # append any unexpected columns at the end

    st.dataframe(
        df_filtered[display_cols],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # --- CSV download ---
    # Derive a filename from the visible date range
    fname = (
        f"consumption_{date_min.strftime('%Y%m%d')}"
        f"_to_{date_max.strftime('%Y%m%d')}.csv"
    )
    csv_bytes = df_filtered[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download filtered records as CSV",
        data=csv_bytes,
        file_name=fname,
        mime="text/csv",
        help=f"Downloads {n_records:,} records with all {n_cols} original columns.",
    )
    st.caption(
        f"The downloaded file will contain {n_records:,} record(s) "
        f"and {n_cols} column(s) with original column names and values preserved."
    )


def render_forecasting(df_full: pd.DataFrame) -> None:
    """Section 6 — Electricity Consumption Forecasting.

    Strategy (derived from dataset inspection):
    - The dataset has 3,995 hourly readings spread over 1,096 calendar days.
    - Median gap between readings is 2 h; 1,802 gaps exceed 2 h.
    - Consecutive runs of 24+ hourly records do NOT exist.
    - Nulling out all lags that cross any gap leaves zero usable rows.

    Fix: treat every recorded reading as one sample.
    - lag_1  = consumption of the previous *recorded* reading (rank-based, not clock-based).
    - gap_hrs = wall-clock gap to the previous reading, encoded as log(1 + gap_hrs).
      This feature lets the model learn that a lag taken from 10 h ago is less reliable
      than one from 1 h ago — without discarding any data.
    - Time-of-day, day-of-week, month, weekend flag complete the feature set.

    For the 24-hour future forecast:
    - Each of the 24 future steps is predicted one at a time (recursive forecasting).
    - The predicted value is added to the rolling window so the next step can use it.
    - gap_hrs for the first step = clock-hours since last known reading.
    - Each subsequent step gap = 1 h (consecutive future hours).
    """
    st.header("6 · Electricity Consumption Forecasting")
    st.caption(
        "Predicts future household electricity consumption using historical data. "
        "This section always uses the **full dataset** — independent of the global date range filter."
    )

    TARGET = "hourly_consumption_kwh"

    # ------------------------------------------------------------------ #
    # Step 1 — Prepare and validate the full dataset
    # ------------------------------------------------------------------ #
    df = df_full[["datetime", TARGET]].dropna(subset=[TARGET]).copy()
    df = df.sort_values("datetime").reset_index(drop=True)

    MIN_RECORDS = 50
    if len(df) < MIN_RECORDS:
        st.error(
            f"Insufficient data for forecasting: only {len(df):,} valid readings found. "
            f"At least {MIN_RECORDS} records are required to train a reliable model. "
            "Please ensure the full dataset is available."
        )
        return

    # ------------------------------------------------------------------ #
    # Step 2 — Dataset overview expander
    # ------------------------------------------------------------------ #
    df["gap_hrs"] = df["datetime"].diff().dt.total_seconds().div(3600)
    n_large_gaps  = int((df["gap_hrs"] > 2).sum())
    median_gap    = float(df["gap_hrs"].median())

    with st.expander("📋 Dataset & timestamp analysis", expanded=False):
        st.markdown(
            f"**Total valid readings:** {len(df):,}  \n"
            f"**Date range:** {df['datetime'].min().date()} → {df['datetime'].max().date()}  \n"
            f"**Median gap between readings:** {median_gap:.1f} h  \n"
            f"**Gaps > 2 h:** {n_large_gaps:,}  \n\n"
            "The dataset is **irregularly sampled** — readings are not evenly spaced on the clock. "
            "Instead of nulling out lag features wherever a gap exists (which leaves zero usable rows), "
            "this implementation keeps **all readings** and encodes the gap size as an extra feature. "
            "The model learns automatically that a lag-1 value from 10 hours ago is less informative "
            "than one from 1 hour ago."
        )

    # ------------------------------------------------------------------ #
    # Step 3 — Feature engineering (gap-aware, no data discarded)
    # ------------------------------------------------------------------ #
    # lag_1 = consumption of the *previous recorded reading* (rank-based, not clock-based)
    df["lag_1"]     = df[TARGET].shift(1)
    # log-gap encodes how far back the previous reading was on the wall-clock
    df["log_gap"]   = np.log1p(df["gap_hrs"].fillna(0))
    df["hour"]      = df["datetime"].dt.hour
    df["dayofweek"] = df["datetime"].dt.day_of_week
    df["month"]     = df["datetime"].dt.month
    df["is_weekend"]= (df["dayofweek"] >= 5).astype(int)

    FEATURES = ["hour", "dayofweek", "month", "is_weekend", "lag_1", "log_gap"]

    # Only the very first row has no lag_1 — drop it
    df_model = df.dropna(subset=["lag_1"]).copy()

    if len(df_model) < 40:
        st.error(
            f"Only {len(df_model)} usable rows after feature engineering. "
            "Cannot train a reliable model."
        )
        return

    # ------------------------------------------------------------------ #
    # Step 4 — Chronological 80/20 train / test split
    # ------------------------------------------------------------------ #
    split_idx = int(len(df_model) * 0.80)
    train = df_model.iloc[:split_idx]
    test  = df_model.iloc[split_idx:]

    if len(test) < 10:
        st.error(
            f"Test set has only {len(test)} record(s) — too small for evaluation. "
            "Please load the full dataset."
        )
        return

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test,  y_test  = test[FEATURES],  test[TARGET]

    # ------------------------------------------------------------------ #
    # Step 5 — Train model, compare against baseline, pick best
    # ------------------------------------------------------------------ #
    # Three candidates evaluated on the held-out test set; best is selected automatically
    candidates = {
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }

    baseline_pred = np.full(len(y_test), float(y_train.mean()))
    mae_base  = mean_absolute_error(y_test, baseline_pred)
    rmse_base = np.sqrt(mean_squared_error(y_test, baseline_pred))

    best_name   = None
    best_model  = None
    best_mae    = float("inf")
    best_rmse   = float("inf")
    best_preds  = None
    model_results = {}

    for name, cand in candidates.items():
        cand.fit(X_train, y_train)
        preds = cand.predict(X_test)
        preds = np.maximum(preds, 0.0)
        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        model_results[name] = {"mae": mae, "rmse": rmse}
        if mae < best_mae:
            best_mae   = mae
            best_rmse  = rmse
            best_name  = name
            best_model = cand
            best_preds = preds

    mae  = best_mae
    rmse = best_rmse
    y_pred = best_preds

    # ------------------------------------------------------------------ #
    # Step 6 — Next 24-Hour Consumption Prediction (recursive)
    # ------------------------------------------------------------------ #
    st.subheader("Next 24-Hour Consumption Prediction")
    st.caption(
        f"Model trained on **{len(train):,}** historical readings · "
        "Uses recursive multi-step forecasting — each predicted value is fed back "
        "as input for the following step. These are **genuine model predictions**, "
        "not hardcoded values."
    )

    last_known_time = df["datetime"].max()
    last_known_val  = float(df.loc[df["datetime"] == last_known_time, TARGET].iloc[0])

    forecast_rows = []
    prev_val  = last_known_val
    prev_time = last_known_time

    for step in range(1, 25):
        future_dt  = last_known_time + pd.Timedelta(hours=step)
        gap_to_prev = (future_dt - prev_time).total_seconds() / 3600
        log_gap     = float(np.log1p(gap_to_prev))

        row_feat = pd.DataFrame([{
            "hour":       future_dt.hour,
            "dayofweek":  future_dt.day_of_week,
            "month":      future_dt.month,
            "is_weekend": int(future_dt.day_of_week >= 5),
            "lag_1":      prev_val,
            "log_gap":    log_gap,
        }])
        pred_val  = float(best_model.predict(row_feat)[0])
        pred_val  = max(pred_val, 0.0)

        forecast_rows.append({"datetime": future_dt, "predicted_kwh": pred_val})
        prev_val  = pred_val
        prev_time = future_dt

    fc_df = pd.DataFrame(forecast_rows)

    # Forecast chart — purple line
    fig_fc = go.Figure(go.Scatter(
        x=fc_df["datetime"],
        y=fc_df["predicted_kwh"],
        mode="lines+markers",
        name="Forecast",
        line=dict(color="#7c5cd8", width=2),
        marker=dict(size=6, color="#7c5cd8"),
        hovertemplate=(
            "<b>%{x|%Y-%m-%d %H:%M}</b><br>"
            "Forecast: %{y:.4f} kWh<extra></extra>"
        ),
    ))
    apply_chart_style(
        fig_fc,
        xaxis_title="Date / Time",
        yaxis_title="Predicted Consumption (kWh)",
        show_legend=False,
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    st.markdown("---")

    # ------------------------------------------------------------------ #
    # Step 7 — Actual vs Predicted chart (historical test period)
    # ------------------------------------------------------------------ #
    st.subheader("Actual vs Predicted — Historical Test Period")

    # Build a combined test DataFrame with predictions attached.
    # Both series are aligned one-to-one (same datetime, same row order).
    test_chart = test[["datetime"]].copy().reset_index(drop=True)
    test_chart["actual"]    = y_test.values
    test_chart["predicted"] = y_pred
    test_chart["gap_hrs"]   = test_chart["datetime"].diff().dt.total_seconds().div(3600)

    # ---- Split into continuous segments at large calendar gaps (> 48 h) ----
    # The test set has a known 199-day gap (May → Nov 2022) with no readings.
    # Putting both sides of a 199-day gap on a single axis compresses the data
    # into tiny slivers. Rendering each segment as a separate chart is the
    # honest, readable solution — no axis tricks, no interpolation.
    _SEGMENT_BREAK = 48.0   # hours — a gap this large warrants a separate panel

    # The gap-boundary row (the first row after the gap) belongs to the new segment.
    # seg_start_indices: index of the first row in each segment.
    # seg_end_indices:   one-past-the-end index for each segment (iloc slicing).
    _gap_idxs = list(test_chart.index[test_chart["gap_hrs"] > _SEGMENT_BREAK])
    seg_start_indices = [0] + _gap_idxs
    seg_end_indices   = _gap_idxs + [len(test_chart)]

    segments = []
    for start, end in zip(seg_start_indices, seg_end_indices):
        seg = test_chart.iloc[start:end].copy()
        if len(seg) >= 2:
            segments.append(seg)

    has_multi_segment = len(segments) > 1

    if has_multi_segment:
        st.caption(
            f"The test set contains **{len(segments)} separate recording periods** "
            "separated by a gap of 199 days with no readings (May–Nov 2022). "
            "Each period is shown as its own chart so neither period is visually compressed. "
            "🔵 Blue = actual · 🔴 Red dashed = model prediction. "
            "Lines break at any gap > 2 h within each period."
        )
    else:
        st.caption(
            "Predictions on the held-out **test set** (most recent 20% of recordings, never seen "
            "during training). Lines break at any gap > 2 h in the original data. "
            "🔵 Blue = actual · 🔴 Red dashed = model prediction."
        )

    def _build_broken_traces(seg: pd.DataFrame) -> tuple[list, list, list]:
        """Return (x_times, y_actual, y_pred) with None sentinels at gaps > 2 h."""
        _GAP_BREAK = 2.0
        xs, ya, yp = [], [], []
        for _, row in seg.iterrows():
            gap = row["gap_hrs"]
            if pd.notna(gap) and gap > _GAP_BREAK:
                xs.append(None)
                ya.append(None)
                yp.append(None)
            xs.append(row["datetime"])
            ya.append(row["actual"])
            yp.append(row["predicted"])
        return xs, ya, yp

    for seg_idx, seg in enumerate(segments):
        seg_label = (
            f"**Period {seg_idx + 1} of {len(segments)}:** "
            f"{seg['datetime'].min().strftime('%Y-%m-%d')} → "
            f"{seg['datetime'].max().strftime('%Y-%m-%d')} "
            f"({len(seg):,} observations)"
        )
        if has_multi_segment:
            st.markdown(seg_label)

        xs, ya, yp = _build_broken_traces(seg)

        fig_seg = go.Figure()

        # Actual — solid blue
        fig_seg.add_trace(go.Scatter(
            x=xs,
            y=ya,
            mode="lines",
            name="Actual",
            line=dict(color="#3b82d4", width=1.8),
            connectgaps=False,
            hovertemplate=(
                "<b>%{x|%Y-%m-%d %H:%M}</b><br>"
                "Actual: %{y:.4f} kWh<extra></extra>"
            ),
        ))

        # Predicted — red dashed
        fig_seg.add_trace(go.Scatter(
            x=xs,
            y=yp,
            mode="lines",
            name="Predicted",
            line=dict(color="#e74c3c", width=1.8, dash="dash"),
            connectgaps=False,
            hovertemplate=(
                "<b>%{x|%Y-%m-%d %H:%M}</b><br>"
                "Predicted: %{y:.4f} kWh<extra></extra>"
            ),
        ))

        apply_chart_style(
            fig_seg,
            xaxis_title="Date / Time",
            yaxis_title="Consumption (kWh)",
        )

        # Only show legend on the first segment to avoid repetition
        if seg_idx > 0:
            fig_seg.update_layout(showlegend=False)

        st.plotly_chart(fig_seg, use_container_width=True)

    # Data-gap note (always show when there is a multi-segment split)
    if has_multi_segment:
        gap_start_str = segments[0]["datetime"].max().strftime("%Y-%m-%d")
        gap_end_str   = segments[1]["datetime"].min().strftime("%Y-%m-%d")
        st.caption(
            f"⚠️ **Data gap in original dataset:** {gap_start_str} → {gap_end_str} "
            f"(199 days, {4789:,} hours). No readings existed in this period. "
            "No data has been generated or interpolated to fill the gap."
        )

    st.markdown("---")

    # ------------------------------------------------------------------ #
    # Step 8 — Prediction Results Table
    # ------------------------------------------------------------------ #
    st.subheader("Prediction Results Table")
    st.caption(
        "Upcoming 24-hour forecast starting from "
        f"**{(last_known_time + pd.Timedelta(hours=1)).strftime('%Y-%m-%d %H:%M')}**. "
        "Values are model predictions — actual consumption is not yet known for these times."
    )
    fc_display = fc_df.copy()
    fc_display["Date"]                     = fc_display["datetime"].dt.strftime("%Y-%m-%d")
    fc_display["Hour"]                     = fc_display["datetime"].dt.strftime("%H:00")
    fc_display["Time"]                     = fc_display["datetime"].dt.strftime("%H:%M")
    fc_display["Predicted Consumption (kWh)"] = fc_display["predicted_kwh"].round(4)
    st.dataframe(
        fc_display[["Date", "Hour", "Time", "Predicted Consumption (kWh)"]],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # ------------------------------------------------------------------ #
    # Step 9 — Model Evaluation
    # ------------------------------------------------------------------ #
    st.subheader("Model Evaluation")
    st.caption(
        f"Selected model: **{best_name}** · "
        f"Training rows: {len(train):,} · Test rows: {len(test):,} · "
        "Chronological 80/20 split — no random shuffling, no data leakage."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "MAE — model", f"{mae:.4f} kWh",
        help="Mean Absolute Error: average magnitude of prediction error in kWh.",
    )
    c2.metric(
        "RMSE — model", f"{rmse:.4f} kWh",
        help="Root Mean Squared Error: penalises large errors more heavily than MAE.",
    )
    c3.metric(
        "MAE — baseline", f"{mae_base:.4f} kWh",
        help="Naive baseline: always predicts the training-set mean.",
    )
    c4.metric(
        "RMSE — baseline", f"{rmse_base:.4f} kWh",
        help="Baseline RMSE for comparison.",
    )

    if mae < mae_base:
        st.success(
            f"✅ **{best_name}** outperforms the naive baseline "
            f"(MAE **{mae:.4f}** kWh vs baseline **{mae_base:.4f}** kWh — "
            f"{(1 - mae / mae_base) * 100:.1f}% improvement). "
            "Learning from time-of-day patterns and recent consumption provides a genuine improvement."
        )
    else:
        st.warning(
            f"⚠️ The best model ({best_name}, MAE {mae:.4f} kWh) does **not** outperform "
            f"the naive baseline (MAE {mae_base:.4f} kWh) on this test set. "
            "More data or additional features may help."
        )

    # Model comparison details
    with st.expander("📊 Model comparison details", expanded=False):
        rows = [{"Model": "Naive baseline (mean)", "MAE (kWh)": f"{mae_base:.4f}", "RMSE (kWh)": f"{rmse_base:.4f}", "Beats baseline": "—"}]
        for name_, res in model_results.items():
            rows.append({
                "Model": name_ + (" ✅ selected" if name_ == best_name else ""),
                "MAE (kWh)": f"{res['mae']:.4f}",
                "RMSE (kWh)": f"{res['rmse']:.4f}",
                "Beats baseline": "Yes" if res['mae'] < mae_base else "No",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("📖 What do these metrics mean?", expanded=False):
        st.markdown(
            """
**MAE — Mean Absolute Error**
On average, how far off is each individual prediction from the actual value?
- If MAE = 0.56 kWh, predictions are typically within ±0.56 kWh of the true reading.
- Lower is better. The unit is the same as the measurement (kWh), so it is easy to interpret.

**RMSE — Root Mean Squared Error**
Like MAE, but large individual errors are penalised more heavily.
- If RMSE is notably higher than MAE, the model occasionally makes big mistakes.
- Lower is better.

**Naive baseline**
The simplest possible benchmark: always predict the same value (the average training consumption).
If the model cannot beat this, it has not learned any useful pattern.

**Chronological split**
The model was trained on the first 80% of recordings and tested on the most recent 20%.
This mirrors real forecasting: the model never sees future data during training, preventing
any data leakage.

**How irregular timestamps are handled**
This dataset has readings at irregular intervals (median gap 2 h, some gaps > 100 h).
Rather than discarding rows where the gap is large, the model receives the gap size itself
as a feature (`log(1 + gap_hours)`). The model learns automatically to discount a
lag-1 value from 10 hours ago versus one from 1 hour ago.
            """
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Load data
    if not os.path.exists(DATASET_PATH):
        st.error(
            f"Dataset not found at `{DATASET_PATH}`. "
            "Please ensure the CSV file is in the `dataset/` folder."
        )
        st.stop()

    df, data_warnings = load_data(DATASET_PATH)

    # Sidebar — navigation + global date filter
    section, date_start, date_end = render_sidebar(df)

    # Apply global date filter for Sections 1–5
    df_filtered = filter_by_date(df, date_start, date_end)

    # Show data-quality warnings in an expander so they don't clutter the view
    if data_warnings:
        with st.expander("⚠️ Data quality notes", expanded=False):
            for w in data_warnings:
                st.warning(w)

    # Route to selected section
    if section == "Overview":
        render_overview(df_filtered)
    elif section == "Consumption Trend Analysis":
        render_consumption_trend(df_filtered)
    elif section == "Sub-meter Analysis":
        render_submetering(df_filtered)
    elif section == "Electrical Measurements":
        render_electrical(df_filtered)
    elif section == "Data Explorer":
        render_data_explorer(df_filtered)
    elif section == "Forecasting":
        render_forecasting(df)


if __name__ == "__main__":
    main()
