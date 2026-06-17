import inspect

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import currency as currency_analysis


COUNTRY_PREMIUM_DATASET = "AUTO_TREND_COUNTRY_PREMIUM_BY_PERIOD"
COUNTRY_LR_DATASET = "COUNTRY_PREMIUM_LR_ANALYSIS"
RISK_COUNTRY_DATASET = "RISK_COUNTRY_PREMIUM_LR_ANALYSIS"

COUNTRY_COLUMN = "COUNTRY"
RISK_COUNTRY_COLUMN = "RISK_COUNTRY"
RESERVING_SEGMENT_COLUMN = "RESERVING_SEGMENT"
PERIOD_COLUMN = "ACCOUNTING_PERIOD"
PERIOD_STR_COLUMN = "ACCOUNTING_PERIOD_STR"
PERIOD_DATE_COLUMN = "ACCOUNTING_PERIOD_DATE"
PERIOD_LABEL_COLUMN = "ACCOUNTING_PERIOD_LABEL"
PREMIUM_COLUMN = "GROSS_WRITTEN_PREMIUM"
LR_PREMIUM_COLUMN = "TOTAL_PREMIUM"
POLICY_COUNT_COLUMN = "POLICY_COUNT"
ROW_COUNT_COLUMN = "ROW_COUNT"

ULR_COLUMNS = [
    "WEIGHTED_GW_ULR",
    "WEIGHTED_GE_ULR",
    "WEIGHTED_NW_ULR",
    "WEIGHTED_NE_ULR",
]

ULR_LABELS = {
    "WEIGHTED_GW_ULR": "Gross Written ULR",
    "WEIGHTED_GE_ULR": "Gross Earned ULR",
    "WEIGHTED_NW_ULR": "Net Written ULR",
    "WEIGHTED_NE_ULR": "Net Earned ULR",
}

ULR_SHORT_LABELS = {
    "WEIGHTED_GW_ULR": "GW",
    "WEIGHTED_GE_ULR": "GE",
    "WEIGHTED_NW_ULR": "NW",
    "WEIGHTED_NE_ULR": "NE",
}

RISK_ULR_LABELS = {
    "WEIGHTED_GW_ULR": "Weighted Gross Written ULR",
    "WEIGHTED_GE_ULR": "Weighted Gross Earned ULR",
    "WEIGHTED_NW_ULR": "Weighted Net Written ULR",
    "WEIGHTED_NE_ULR": "Weighted Net Earned ULR",
}

INSIGHT_MATERIALITY_SHARE = 0.01
INSIGHT_HIGH_ULR = 0.75
INSIGHT_LOW_ULR = 0.55
INSIGHT_VERY_HIGH_ULR = 1.00
INSIGHT_NEAR_HIGH_ULR = 0.70
INSIGHT_STABLE_TREND = 0.02

NULL_ULR_COUNT_COLUMNS = [
    "NULL_GW_ULR_ROW_COUNT",
    "NULL_GE_ULR_ROW_COUNT",
    "NULL_NW_ULR_ROW_COUNT",
    "NULL_NE_ULR_ROW_COUNT",
]


def load_dataiku_dataset(dataset_name):
    """Read a Dataiku dataset and standardise column names."""
    try:
        import dataiku

        ds = dataiku.Dataset(dataset_name)
        df = ds.get_dataframe()
        df.columns = [str(col).upper().strip() for col in df.columns]
        return df
    except Exception as exc:
        st.error(f"Unable to load Dataiku dataset '{dataset_name}': {exc}")
        return pd.DataFrame()


def clean_accounting_period(df):
    """Create period string, datetime, and display label columns."""
    if df.empty:
        return df.copy()

    if PERIOD_COLUMN not in df.columns:
        st.error(f"Missing required column: {PERIOD_COLUMN}")
        return df.copy()

    cleaned = df.copy()
    period = (
        cleaned[PERIOD_COLUMN]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    period = period.str.extract(r"(\d{6})", expand=False).fillna(period)

    cleaned[PERIOD_STR_COLUMN] = period
    cleaned[PERIOD_DATE_COLUMN] = pd.to_datetime(period, format="%Y%m", errors="coerce")
    cleaned[PERIOD_LABEL_COLUMN] = cleaned[PERIOD_DATE_COLUMN].dt.strftime("%b %Y")

    missing_label = cleaned[PERIOD_LABEL_COLUMN].isna()
    cleaned.loc[missing_label, PERIOD_LABEL_COLUMN] = cleaned.loc[
        missing_label, PERIOD_STR_COLUMN
    ]
    return cleaned


def prepare_country_premium_data(df):
    """Clean premium data using the final Country EDA notebook chart logic."""
    if df.empty:
        return df.copy()

    cleaned = _standardise_country_column(df)
    if cleaned.empty:
        return cleaned

    missing = _missing_columns(
        cleaned, [COUNTRY_COLUMN, PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PREMIUM_COLUMN]
    )
    if missing:
        st.error(
            "Premium dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    cleaned[COUNTRY_COLUMN] = cleaned[COUNTRY_COLUMN].astype("string").str.strip()
    cleaned.loc[is_unknown_country(cleaned[COUNTRY_COLUMN]), COUNTRY_COLUMN] = "Unknown"

    if RESERVING_SEGMENT_COLUMN in cleaned.columns:
        cleaned[RESERVING_SEGMENT_COLUMN] = (
            cleaned[RESERVING_SEGMENT_COLUMN].astype("string").str.strip()
        )
        cleaned.loc[
            is_unknown_value(cleaned[RESERVING_SEGMENT_COLUMN]),
            RESERVING_SEGMENT_COLUMN,
        ] = "Unknown"

    if "CURRENCY" in cleaned.columns:
        cleaned["CURRENCY"] = cleaned["CURRENCY"].astype("string").str.strip().str.upper()
        cleaned = cleaned[cleaned["CURRENCY"] == "USD"].copy()

    cleaned[PREMIUM_COLUMN] = pd.to_numeric(cleaned[PREMIUM_COLUMN], errors="coerce")
    for count_column in [POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        if count_column in cleaned.columns:
            cleaned[count_column] = pd.to_numeric(
                cleaned[count_column], errors="coerce"
            ).fillna(0)
        else:
            cleaned[count_column] = 0

    cleaned = cleaned.dropna(
        subset=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PREMIUM_COLUMN]
    )
    cleaned = cleaned[cleaned[PREMIUM_COLUMN] > 0].copy()
    return cleaned


def prepare_country_lr_data(df):
    """Clean loss-ratio data and normalise premium fields for bubble sizing."""
    if df.empty:
        return df.copy()

    cleaned = _standardise_country_column(df)
    if cleaned.empty:
        return cleaned

    if LR_PREMIUM_COLUMN not in cleaned.columns and PREMIUM_COLUMN in cleaned.columns:
        cleaned[LR_PREMIUM_COLUMN] = cleaned[PREMIUM_COLUMN]

    missing = _missing_columns(cleaned, [COUNTRY_COLUMN, PERIOD_STR_COLUMN, LR_PREMIUM_COLUMN])
    if missing:
        st.error(
            "Country loss ratio dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    available_ulrs = [col for col in ULR_COLUMNS if col in cleaned.columns]
    if not available_ulrs:
        st.error(
            "Country loss ratio dataset does not contain any expected weighted ULR columns."
        )
        return pd.DataFrame()

    cleaned[COUNTRY_COLUMN] = cleaned[COUNTRY_COLUMN].astype("string").str.strip()
    cleaned.loc[is_unknown_country(cleaned[COUNTRY_COLUMN]), COUNTRY_COLUMN] = "Unknown"
    if RESERVING_SEGMENT_COLUMN in cleaned.columns:
        cleaned[RESERVING_SEGMENT_COLUMN] = (
            cleaned[RESERVING_SEGMENT_COLUMN].astype("string").str.strip()
        )
        cleaned.loc[
            is_unknown_value(cleaned[RESERVING_SEGMENT_COLUMN]),
            RESERVING_SEGMENT_COLUMN,
        ] = "Unknown"

    cleaned[LR_PREMIUM_COLUMN] = pd.to_numeric(cleaned[LR_PREMIUM_COLUMN], errors="coerce")
    if PREMIUM_COLUMN in cleaned.columns:
        cleaned[PREMIUM_COLUMN] = pd.to_numeric(cleaned[PREMIUM_COLUMN], errors="coerce")

    for col in available_ulrs:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna(subset=[PERIOD_STR_COLUMN, LR_PREMIUM_COLUMN])
    cleaned = cleaned[cleaned[LR_PREMIUM_COLUMN] > 0].copy()
    return cleaned


def prepare_risk_country_data(df):
    """Clean risk-country premium and loss-ratio data for the map."""
    if df.empty:
        return df.copy()

    cleaned = df.copy()
    if RISK_COUNTRY_COLUMN not in cleaned.columns:
        st.error(f"Risk country dataset is missing required column: {RISK_COUNTRY_COLUMN}")
        return pd.DataFrame()

    if LR_PREMIUM_COLUMN not in cleaned.columns and PREMIUM_COLUMN in cleaned.columns:
        cleaned[LR_PREMIUM_COLUMN] = cleaned[PREMIUM_COLUMN]

    missing = _missing_columns(
        cleaned,
        [PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, RISK_COUNTRY_COLUMN, LR_PREMIUM_COLUMN],
    )
    if missing:
        st.error(
            "Risk country dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    cleaned[RISK_COUNTRY_COLUMN] = (
        cleaned[RISK_COUNTRY_COLUMN].astype("string").str.strip()
    )
    cleaned[LR_PREMIUM_COLUMN] = pd.to_numeric(
        cleaned[LR_PREMIUM_COLUMN], errors="coerce"
    )

    for count_column in [POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        if count_column in cleaned.columns:
            cleaned[count_column] = pd.to_numeric(
                cleaned[count_column], errors="coerce"
            ).fillna(0)
        else:
            cleaned[count_column] = 0

    for col in ULR_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna(
        subset=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            RISK_COUNTRY_COLUMN,
            LR_PREMIUM_COLUMN,
        ]
    )
    cleaned = cleaned[
        (cleaned[RISK_COUNTRY_COLUMN] != "")
        & (cleaned[LR_PREMIUM_COLUMN] > 0)
    ].copy()
    return cleaned


def create_kpis(premium_df, lr_df, selected_period=None):
    """Render KPI cards for the selected or latest accounting period."""
    period = selected_period or _latest_period(premium_df)
    premium_period_df = _filter_period(premium_df, period)
    lr_period_df = _filter_period(lr_df, period)
    known_premium_period_df = _known_country_df(premium_period_df)
    known_lr_period_df = _known_country_df(lr_period_df)

    total_gwp = premium_period_df[PREMIUM_COLUMN].sum() if not premium_period_df.empty else 0
    country_count = (
        known_premium_period_df[COUNTRY_COLUMN].nunique()
        if not known_premium_period_df.empty
        else 0
    )
    top_country = "N/A"
    if not known_premium_period_df.empty:
        top_rows = known_premium_period_df.groupby(COUNTRY_COLUMN, as_index=False)[
            PREMIUM_COLUMN
        ].sum()
        top_country = top_rows.sort_values(PREMIUM_COLUMN, ascending=False).iloc[0][
            COUNTRY_COLUMN
        ]

    highest_ulr_country = "N/A"
    highest_ulr_value = None
    if (
        not known_lr_period_df.empty
        and "WEIGHTED_GW_ULR" in known_lr_period_df.columns
        and LR_PREMIUM_COLUMN in known_lr_period_df.columns
    ):
        ulr_rows = known_lr_period_df[
            (known_lr_period_df[LR_PREMIUM_COLUMN] > 0)
            & known_lr_period_df["WEIGHTED_GW_ULR"].notna()
        ].copy()
        if not ulr_rows.empty:
            ulr_rows["WEIGHTED_GW_ULR_NORMALISED"] = _normalise_ulr_series(
                ulr_rows["WEIGHTED_GW_ULR"]
            )
            highest_row = ulr_rows.sort_values(
                "WEIGHTED_GW_ULR_NORMALISED", ascending=False
            ).iloc[0]
            highest_ulr_country = highest_row[COUNTRY_COLUMN]
            highest_ulr_value = highest_row["WEIGHTED_GW_ULR_NORMALISED"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Gross Written Premium", format_premium(total_gwp))
    col2.metric("Number of Countries", f"{country_count:,}")
    col3.metric("Top Country by Premium", top_country)
    col4.metric(
        "Highest Weighted GW ULR Country",
        highest_ulr_country,
        delta=format_ulr(highest_ulr_value) if highest_ulr_value is not None else None,
    )


def create_combined_kpis(
    country_premium_df,
    country_lr_df,
    currency_premium_df,
    currency_lr_df,
    selected_period=None,
):
    """Render KPI cards for the combined Country and Currency page."""
    country_period = _period_for_df(country_premium_df, selected_period)
    currency_period = _period_for_df(currency_premium_df, selected_period)
    country_premium_period_df = _filter_period(country_premium_df, country_period)
    country_lr_period_df = _filter_period(
        country_lr_df, _period_for_df(country_lr_df, selected_period)
    )
    currency_premium_period_df = _filter_period(currency_premium_df, currency_period)
    currency_lr_period_df = _filter_period(
        currency_lr_df, _period_for_df(currency_lr_df, selected_period)
    )

    known_country_premium_df = _known_country_df(country_premium_period_df)
    known_country_lr_df = _known_country_df(country_lr_period_df)
    known_currency_premium_df = _known_currency_df(currency_premium_period_df)
    known_currency_lr_df = _known_currency_df(currency_lr_period_df)

    total_gwp = (
        country_premium_period_df[PREMIUM_COLUMN].sum()
        if not country_premium_period_df.empty
        else currency_premium_period_df.get(
            currency_analysis.PREMIUM_COLUMN, pd.Series(dtype=float)
        ).sum()
    )
    country_count = (
        known_country_premium_df[COUNTRY_COLUMN].nunique()
        if not known_country_premium_df.empty
        else 0
    )
    top_country = _top_item_by_premium(
        known_country_premium_df, COUNTRY_COLUMN, PREMIUM_COLUMN
    )
    top_currency = _top_item_by_premium(
        known_currency_premium_df,
        currency_analysis.CURRENCY_COLUMN,
        currency_analysis.PREMIUM_COLUMN,
    )
    highest_ulr_country, highest_ulr_country_value = _highest_weighted_gw_ulr_item(
        known_country_lr_df, COUNTRY_COLUMN, LR_PREMIUM_COLUMN
    )
    highest_ulr_currency, highest_ulr_currency_value = _highest_weighted_gw_ulr_item(
        known_currency_lr_df,
        currency_analysis.CURRENCY_COLUMN,
        currency_analysis.LR_PREMIUM_COLUMN,
    )

    row1 = st.columns(3)
    row1[0].metric("Total Gross Written Premium", format_premium(total_gwp))
    row1[1].metric("Number of Countries", f"{country_count:,}")
    row1[2].metric("Top Country by Premium", top_country)

    row2 = st.columns(3)
    row2[0].metric("Top Currency by Premium", top_currency)
    row2[1].metric(
        "Highest Weighted GW ULR Country",
        highest_ulr_country,
        delta=(
            format_ulr(highest_ulr_country_value)
            if highest_ulr_country_value is not None
            else None
        ),
    )
    row2[2].metric(
        "Highest Weighted GW ULR Currency",
        highest_ulr_currency,
        delta=(
            format_ulr(highest_ulr_currency_value)
            if highest_ulr_currency_value is not None
            else None
        ),
    )


def plot_country_ranking_bar_race(premium_df, top_n, initial_period=None):
    """Create the smooth animated bar race from the final Country EDA bar cell."""
    if premium_df.empty:
        return None

    top_countries = _top_countries(premium_df, PREMIUM_COLUMN, top_n)
    df = premium_df[premium_df[COUNTRY_COLUMN].isin(top_countries)].copy()
    df_period = _aggregate_country_period_metrics(df)
    if df_period.empty:
        st.warning("No premium ranking data is available for the selected filters.")
        return None

    periods = _period_lookup_frame(df_period)
    countries = top_countries
    full_grid = (
        periods.assign(KEY=1)
        .merge(pd.DataFrame({COUNTRY_COLUMN: countries, "KEY": 1}), on="KEY")
        .drop(columns="KEY")
    )

    df_full = full_grid.merge(
        df_period,
        on=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN, COUNTRY_COLUMN],
        how="left",
    )
    for col in [PREMIUM_COLUMN, POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        df_full[col] = df_full[col].fillna(0)

    df_full["RANK"] = df_full.groupby(PERIOD_STR_COLUMN)[PREMIUM_COLUMN].rank(
        method="first", ascending=False
    )
    df_full["Y_POS"] = top_n + 1 - df_full["RANK"]

    top_once = df_full[df_full["RANK"] <= top_n][COUNTRY_COLUMN].drop_duplicates()
    df_full = df_full[df_full[COUNTRY_COLUMN].isin(top_once)].copy()

    period_list = periods[PERIOD_STR_COLUMN].tolist()
    if not period_list:
        return None

    date_lookup = dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))
    frames_data = _build_interpolated_bar_frames(
        df_full, period_list, date_lookup, steps_between_periods=12
    )
    race_df = pd.concat(frames_data, ignore_index=True)
    race_df = race_df[
        (race_df["Y_POS"] > 0) & (race_df[PREMIUM_COLUMN] > 0)
    ].copy()
    if race_df.empty:
        st.warning("No positive premium values are available for the ranking chart.")
        return None

    country_colors = _country_color_map(countries)
    max_x = race_df[PREMIUM_COLUMN].max() * 1.25
    tick_vals = _premium_tick_values(max_x)
    tick_text = ["0" if v == 0 else format_premium(v) for v in tick_vals]
    frame_ids = race_df["FRAME_ID"].drop_duplicates().tolist()
    period_frame_map = {period: f"{period}_00" for period in period_list}

    initial_frame = period_frame_map.get(initial_period, frame_ids[0])
    initial_df = race_df[race_df["FRAME_ID"] == initial_frame].sort_values("Y_POS")
    fig = go.Figure()
    fig.add_trace(_bar_race_trace(initial_df, country_colors))

    frames = []
    for frame_id in frame_ids:
        temp = race_df[race_df["FRAME_ID"] == frame_id].sort_values("Y_POS")
        period_label = temp[PERIOD_LABEL_COLUMN].iloc[0]
        frames.append(
            go.Frame(
                name=frame_id,
                data=[_bar_race_trace(temp, country_colors)],
                layout=go.Layout(
                    annotations=[_period_watermark(period_label, x=0.84, y=0.13, size=72)],
                    title_text=(
                        "Country Gross Written Premium Ranking Over Time"
                        f" - {period_label}"
                    ),
                ),
            )
        )
    fig.frames = frames

    slider_steps = []
    for period in period_list:
        label = pd.to_datetime(date_lookup[period]).strftime("%b %Y")
        slider_steps.append(
            {
                "label": label,
                "method": "animate",
                "args": [
                    [period_frame_map[period]],
                    {
                        "frame": {"duration": 0, "redraw": True},
                        "mode": "immediate",
                        "transition": {"duration": 0},
                    },
                ],
            }
        )

    initial_period_label = initial_df[PERIOD_LABEL_COLUMN].iloc[0]
    fig.update_layout(
        title=f"Country Gross Written Premium Ranking Over Time - {initial_period_label}",
        template="plotly_white",
        autosize=True,
        height=900,
        font=dict(color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=80, r=80, t=95, b=125),
        xaxis=dict(
            title=dict(text="Gross Written Premium USD", font=dict(size=16, color="#111827")),
            range=[0, max_x],
            tickvals=tick_vals,
            ticktext=tick_text,
            showgrid=True,
            gridcolor="#e5e7eb",
            gridwidth=1,
            zeroline=False,
            domain=[0.04, 0.98],
            tickfont=dict(size=14, color="#111827"),
            ticks="outside",
            ticklen=8,
            tickwidth=1,
            tickcolor="#6b7280",
        ),
        yaxis=dict(
            title="",
            range=[0.3, top_n + 0.8],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
        ),
        annotations=[_period_watermark(initial_period_label, x=0.84, y=0.13, size=72)],
        updatemenus=[_animation_buttons(frame_ids, y=-0.11, frame_duration=150)],
        sliders=[_period_slider(slider_steps, _active_period_index(period_list, initial_period))],
        showlegend=False,
    )
    return fig


def plot_country_premium_trend(premium_df, top_n, initial_period=None):
    """Create the animated log-scale line chart from the final Country EDA line cell."""
    if premium_df.empty:
        return None

    countries = _top_countries(premium_df, PREMIUM_COLUMN, top_n)
    df = premium_df[premium_df[COUNTRY_COLUMN].isin(countries)].copy()
    df_period = _aggregate_country_period_metrics(df)
    df_period = df_period.sort_values([PERIOD_DATE_COLUMN, COUNTRY_COLUMN])
    if df_period.empty:
        st.warning("No premium trend data is available for the selected countries.")
        return None

    periods = _period_lookup_frame(df_period)
    period_list = periods[PERIOD_STR_COLUMN].tolist()
    if not period_list:
        return None

    date_lookup = dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))
    country_colors = _country_color_map(countries)
    initial_period = initial_period if initial_period in period_list else period_list[0]
    initial_date = date_lookup[initial_period]
    initial_label = pd.to_datetime(initial_date).strftime("%b %Y")
    initial_df = df_period[df_period[PERIOD_DATE_COLUMN] <= initial_date].copy()

    fig = go.Figure()
    for country in countries:
        temp = initial_df[initial_df[COUNTRY_COLUMN] == country].copy()
        fig.add_trace(_premium_line_trace(temp, country, country_colors))

    frames = []
    for period in period_list:
        current_date = date_lookup[period]
        period_label = pd.to_datetime(current_date).strftime("%b %Y")
        frame_traces = []
        for country in countries:
            temp = df_period[
                (df_period[COUNTRY_COLUMN] == country)
                & (df_period[PERIOD_DATE_COLUMN] <= current_date)
            ].copy()
            frame_traces.append(_premium_line_trace(temp, country, country_colors))

        frames.append(
            go.Frame(
                name=period,
                data=frame_traces,
                layout=go.Layout(
                    title_text=(
                        f"Top {len(countries)} Country Gross Written Premium Trend"
                        f" - {period_label}"
                    ),
                    annotations=[_period_watermark(period_label, x=0.82, y=0.15, size=70)],
                ),
            )
        )
    fig.frames = frames

    slider_steps = []
    for period in period_list:
        label = pd.to_datetime(date_lookup[period]).strftime("%b %Y")
        slider_steps.append(
            {
                "label": label,
                "method": "animate",
                "args": [
                    [period],
                    {
                        "frame": {"duration": 500, "redraw": True},
                        "mode": "immediate",
                        "transition": {"duration": 500},
                    },
                ],
            }
        )

    min_y = df_period[PREMIUM_COLUMN].min()
    max_y = df_period[PREMIUM_COLUMN].max()
    y_tick_vals = [
        1_000_000,
        5_000_000,
        10_000_000,
        25_000_000,
        50_000_000,
        100_000_000,
        250_000_000,
        500_000_000,
        1_000_000_000,
        2_000_000_000,
        3_000_000_000,
        4_000_000_000,
        5_000_000_000,
    ]
    y_tick_vals = [v for v in y_tick_vals if min_y * 0.5 <= v <= max_y * 1.3]
    if not y_tick_vals:
        y_tick_vals = _premium_tick_values(max_y * 1.25)[1:]
    y_tick_text = [format_premium(v) for v in y_tick_vals]

    fig.update_layout(
        title=f"Top {len(countries)} Country Gross Written Premium Trend - {initial_label}",
        template="plotly_white",
        autosize=True,
        height=850,
        font=dict(color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=110, r=220, t=95, b=130),
        xaxis=dict(
            title=dict(text="Accounting Period", font=dict(size=16, color="#111827")),
            range=[df_period[PERIOD_DATE_COLUMN].min(), df_period[PERIOD_DATE_COLUMN].max()],
            tickmode="array",
            tickvals=periods[PERIOD_DATE_COLUMN],
            ticktext=[
                pd.to_datetime(date_value).strftime("%b %Y")
                for date_value in periods[PERIOD_DATE_COLUMN]
            ],
            tickangle=0,
            showgrid=True,
            gridcolor="#e5e7eb",
            gridwidth=1,
            tickfont=dict(size=13, color="#111827"),
        ),
        yaxis=dict(
            title=dict(text="Gross Written Premium USD", font=dict(size=16, color="#111827")),
            type="log",
            range=[np.log10(max(min_y * 0.8, 1)), np.log10(max_y * 1.25)],
            tickmode="array",
            tickvals=y_tick_vals,
            ticktext=y_tick_text,
            showgrid=True,
            gridcolor="#e5e7eb",
            gridwidth=1,
            tickfont=dict(size=14, color="#111827"),
        ),
        annotations=[_period_watermark(initial_label, x=0.82, y=0.15, size=70)],
        legend=dict(
            title=dict(text="Assured Country", font=dict(size=14, color="#111827")),
            x=1.02,
            y=1,
            font=dict(size=13, color="#111827"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#e5e7eb",
            borderwidth=1,
        ),
        updatemenus=[_animation_buttons(period_list, y=-0.13, frame_duration=700)],
        sliders=[_period_slider(slider_steps, _active_period_index(period_list, initial_period))],
    )
    return fig


def plot_risk_country_map(risk_df, selected_ulr_column, initial_period=None):
    """Create the animated risk-country ULR choropleth from the first risk notebook cell."""
    if risk_df.empty:
        return None

    if selected_ulr_column not in risk_df.columns:
        st.warning("Selected ULR column is not available in the risk country dataset.")
        return None

    chart_df = risk_df.dropna(
        subset=[
            PERIOD_STR_COLUMN,
            RISK_COUNTRY_COLUMN,
            LR_PREMIUM_COLUMN,
            selected_ulr_column,
        ]
    ).copy()
    if chart_df.empty:
        st.warning("No risk country data is available for the selected ULR.")
        return None

    lr_label = RISK_ULR_LABELS.get(selected_ulr_column, selected_ulr_column)
    chart_df["LR_PERCENT"] = chart_df[selected_ulr_column] * 100
    color_min = 0
    color_max = max(float(chart_df["LR_PERCENT"].max()), 120)
    if color_max <= color_min:
        color_max = color_min + 1

    def stop(value):
        return min(max((value - color_min) / (color_max - color_min), 0), 1)

    custom_lr_scale = [
        [0.00, "#006837"],
        [stop(30), "#31a354"],
        [stop(40), "#addd8e"],
        [stop(50), "#ffffbf"],
        [stop(55), "#fed976"],
        [stop(60), "#fee08b"],
        [stop(70), "#fdae61"],
        [stop(80), "#fdae61"],
        [stop(90), "#f46d43"],
        [stop(100), "#d73027"],
        [1.00, "#7f0000"],
    ]
    chart_df["TOTAL_PREMIUM_M"] = chart_df[LR_PREMIUM_COLUMN]
    chart_df, period_order = _add_ordered_animation_period(chart_df)
    chart_df = chart_df.sort_values(
        ["ANIMATION_PERIOD", RISK_COUNTRY_COLUMN],
        kind="mergesort",
    )

    fig = px.choropleth(
        chart_df,
        locations=RISK_COUNTRY_COLUMN,
        locationmode="country names",
        color="LR_PERCENT",
        animation_frame="ANIMATION_PERIOD",
        animation_group=RISK_COUNTRY_COLUMN,
        hover_name=RISK_COUNTRY_COLUMN,
        hover_data={
            "TOTAL_PREMIUM_M": ":.2f",
            "LR_PERCENT": ":.2f",
            POLICY_COUNT_COLUMN: True,
            ROW_COUNT_COLUMN: True,
            PERIOD_LABEL_COLUMN: True,
            RISK_COUNTRY_COLUMN: False,
            "ANIMATION_PERIOD": False,
        },
        category_orders={"ANIMATION_PERIOD": period_order},
        color_continuous_scale=custom_lr_scale,
        range_color=(color_min, color_max),
        title=f"Risk Country Map by {lr_label} and Written Premium Over Time",
    )
    trace_colorbar = dict(
        title=dict(text=f"{lr_label} (%)", font=dict(size=14, color="#111827")),
        ticksuffix="%",
        tickfont=dict(size=13, color="#111827"),
    )
    for trace in fig.data:
        trace.update(
            coloraxis=None,
            colorscale=custom_lr_scale,
            zmin=color_min,
            zmax=color_max,
            colorbar=trace_colorbar,
        )
    for frame in fig.frames:
        for trace in frame.data:
            trace.update(
                coloraxis=None,
                colorscale=custom_lr_scale,
                zmin=color_min,
                zmax=color_max,
                colorbar=trace_colorbar,
            )
    fig.update_layout(
        template="plotly_white",
        height=800,
        font=dict(size=14, color="#111827"),
        paper_bgcolor="white",
        plot_bgcolor="#ffffff",
        title=dict(
            text=f"Risk Country Map by {lr_label} and Written Premium Over Time",
            x=0.5,
            xanchor="center",
            font=dict(size=24, color="#111827"),
        ),
        geo=dict(
            showframe=False,
            showcoastlines=True,
            coastlinecolor="#6b7280",
            projection_type="natural earth",
            bgcolor="#ffffff",
            landcolor="#f3f4f6",
            countrycolor="#d1d5db",
        ),
        coloraxis_colorbar=dict(
            title=dict(text=f"{lr_label} (%)", font=dict(size=14, color="#111827")),
            ticksuffix="%",
            tickfont=dict(size=13, color="#111827"),
        ),
        margin=dict(l=20, r=20, t=80, b=20),
    )
    _set_initial_animation_frame(
        fig,
        period_order,
        _period_label_for_period(chart_df, initial_period),
    )
    return fig


def plot_country_lr_faceted_bubble(
    lr_df,
    top_n,
    selected_ulr_types=None,
    selected_period=None,
    initial_period=None,
    extra_countries=None,
):
    """Create one combined faceted bubble chart for all weighted ULR types."""
    if lr_df.empty:
        return None

    available_ulrs = [col for col in ULR_COLUMNS if col in lr_df.columns]
    if not available_ulrs:
        st.warning("No weighted ULR columns are available for the bubble chart.")
        return None

    selected_labels = selected_ulr_types or [ULR_LABELS[col] for col in available_ulrs]
    selected_ulr_columns = [
        col for col in available_ulrs if ULR_LABELS.get(col, col) in selected_labels
    ]
    if not selected_ulr_columns:
        st.warning("Select at least one ULR type to display.")
        return None

    top_countries = _top_countries(lr_df, LR_PREMIUM_COLUMN, top_n)
    selected_countries = _ordered_unique([*top_countries, *(extra_countries or [])])
    y_axis_country_order = list(reversed(selected_countries))
    chart_df = lr_df[lr_df[COUNTRY_COLUMN].isin(selected_countries)].copy()
    if selected_period:
        chart_df = chart_df[chart_df[PERIOD_STR_COLUMN] == selected_period].copy()

    long_df = chart_df.melt(
        id_vars=[
            COUNTRY_COLUMN,
            PERIOD_COLUMN,
            PERIOD_STR_COLUMN,
            PERIOD_LABEL_COLUMN,
            PERIOD_DATE_COLUMN,
            LR_PREMIUM_COLUMN,
        ],
        value_vars=selected_ulr_columns,
        var_name="ULR_TYPE",
        value_name="WEIGHTED_ULR",
    )
    long_df["ULR_TYPE"] = long_df["ULR_TYPE"].map(ULR_LABELS).fillna(long_df["ULR_TYPE"])
    long_df = long_df.dropna(subset=["WEIGHTED_ULR"])
    if long_df.empty:
        st.warning("No loss ratio data is available for the selected filters.")
        return None

    long_df["WEIGHTED_ULR"] = _normalise_ulr_series(long_df["WEIGHTED_ULR"])
    long_df["ULR_DISPLAY"] = long_df["WEIGHTED_ULR"].map(format_ulr)
    long_df["PREMIUM_DISPLAY"] = long_df[LR_PREMIUM_COLUMN].map(format_premium)
    x_axis_range = _padded_numeric_range(long_df["WEIGHTED_ULR"])
    facet_count = len(selected_ulr_columns)
    facet_rows = int(np.ceil(facet_count / 2))
    chart_height = _lr_bubble_chart_height(len(selected_countries), facet_rows)

    long_df, period_order = _add_ordered_animation_period(long_df)
    animation_frame = None if selected_period else "ANIMATION_PERIOD"
    fig = px.scatter(
        long_df,
        x="WEIGHTED_ULR",
        y=COUNTRY_COLUMN,
        size=LR_PREMIUM_COLUMN,
        color=LR_PREMIUM_COLUMN,
        facet_col="ULR_TYPE",
        facet_col_wrap=2,
        animation_frame=animation_frame,
        size_max=55,
        color_continuous_scale="Viridis",
        hover_data={
            COUNTRY_COLUMN: True,
            PERIOD_LABEL_COLUMN: True,
            "ULR_TYPE": True,
            "ULR_DISPLAY": True,
            "PREMIUM_DISPLAY": True,
            "WEIGHTED_ULR": False,
            LR_PREMIUM_COLUMN: False,
            "ANIMATION_PERIOD": False,
        },
        category_orders={
            "ANIMATION_PERIOD": period_order,
            COUNTRY_COLUMN: y_axis_country_order,
        },
        range_x=x_axis_range,
        title="Country Premium Analysis by All Four Weighted Loss Ratios Over Time",
    )
    fig.update_layout(
        template="plotly_white",
        height=chart_height,
        xaxis_title="Weighted ULR",
        yaxis_title="Country",
        coloraxis_colorbar_title="Premium",
        font=dict(size=14, color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=20, r=20, t=90, b=40),
    )
    fig.for_each_xaxis(
        lambda axis: axis.update(
            tickformat=".0%",
            title_font=dict(size=16, color="#111827"),
            tickfont=dict(size=13, color="#111827"),
            gridcolor="#e5e7eb",
            zerolinecolor="#d1d5db",
        )
    )
    fig.for_each_yaxis(
        lambda axis: axis.update(
            title_font=dict(size=16, color="#111827"),
            tickfont=dict(size=13, color="#111827"),
            gridcolor="#e5e7eb",
            zerolinecolor="#d1d5db",
            categoryorder="array",
            categoryarray=y_axis_country_order,
            range=[-0.5, len(y_axis_country_order) - 0.5],
        )
    )
    fig.for_each_annotation(
        lambda annotation: annotation.update(
            text=annotation.text.split("=")[-1],
            font=dict(size=14, color="#111827"),
        )
    )
    fig.update_coloraxes(
        colorbar=dict(
            title=dict(text="Premium", font=dict(size=14, color="#111827")),
            tickfont=dict(size=13, color="#111827"),
        )
    )
    if animation_frame:
        _set_initial_animation_frame(
            fig,
            period_order,
            _period_label_for_period(long_df, initial_period),
        )
    return fig


def render_country_page():
    _apply_page_style()

    st.title("Country & Currency Analysis")
    st.caption(
        "Monitor country and currency premium movement and weighted loss ratio behaviour over accounting periods."
    )

    premium_df = prepare_country_premium_data(
        clean_accounting_period(load_dataiku_dataset(COUNTRY_PREMIUM_DATASET))
    )
    lr_df = prepare_country_lr_data(
        clean_accounting_period(load_dataiku_dataset(COUNTRY_LR_DATASET))
    )
    risk_df = prepare_risk_country_data(
        clean_accounting_period(load_dataiku_dataset(RISK_COUNTRY_DATASET))
    )
    currency_premium_df = currency_analysis.prepare_currency_premium_data(
        currency_analysis.load_dataiku_dataset(
            currency_analysis.CURRENCY_PREMIUM_DATASET,
            columns=tuple(currency_analysis.PREMIUM_DATASET_COLUMNS),
        )
    )
    currency_lr_df = currency_analysis.prepare_currency_lr_data(
        currency_analysis.load_dataiku_dataset(
            currency_analysis.CURRENCY_LR_DATASET,
            columns=tuple(currency_analysis.LR_DATASET_COLUMNS),
        )
    )

    if (
        premium_df.empty
        and lr_df.empty
        and risk_df.empty
        and currency_premium_df.empty
        and currency_lr_df.empty
    ):
        st.stop()

    st.sidebar.header("Country & Currency Filters")

    reserving_segment_options = _combined_reserving_segment_options(
        premium_df,
        lr_df,
        currency_premium_df,
        currency_lr_df,
    )
    selected_reserving_segment = None
    if reserving_segment_options:
        reserving_segment_search = st.sidebar.text_input(
            "Search reserving segment",
            value="",
            placeholder="Type to search segments...",
            key="country_reserving_segment_search",
        )
        filtered_reserving_segment_options = _filter_options_by_search(
            reserving_segment_options, reserving_segment_search
        )
        if (
            reserving_segment_search.strip()
            and not filtered_reserving_segment_options
        ):
            st.sidebar.caption("No reserving segments match that search.")
        selectable_reserving_segments = [
            "All reserving segments",
            *filtered_reserving_segment_options,
        ]
        selected_reserving_segment = st.sidebar.selectbox(
            "Reserving segment",
            options=selectable_reserving_segments,
            index=0,
            key="country_reserving_segment",
        )
        if selected_reserving_segment == "All reserving segments":
            selected_reserving_segment = None

    filtered_premium_df = _filter_reserving_segment(
        premium_df, selected_reserving_segment
    )
    filtered_lr_df = _filter_reserving_segment(lr_df, selected_reserving_segment)
    filtered_currency_premium_df = _filter_reserving_segment(
        currency_premium_df, selected_reserving_segment
    )
    filtered_currency_lr_df = _filter_reserving_segment(
        currency_lr_df, selected_reserving_segment
    )
    filtered_risk_df = _filter_reserving_segment(risk_df, selected_reserving_segment)
    aggregated_lr_df = _aggregate_country_lr_period_metrics(filtered_lr_df)
    aggregated_currency_premium_df = currency_analysis._aggregate_currency_period_metrics(
        filtered_currency_premium_df
    )
    aggregated_currency_lr_df = currency_analysis._aggregate_currency_lr_period_metrics(
        filtered_currency_lr_df
    )
    known_premium_df = _known_country_df(filtered_premium_df)
    known_lr_df = _known_country_df(aggregated_lr_df)
    known_currency_premium_df = _known_currency_df(aggregated_currency_premium_df)
    known_currency_lr_df = _known_currency_df(aggregated_currency_lr_df)

    if selected_reserving_segment:
        period_options = _period_options(
            filtered_premium_df,
            aggregated_lr_df,
            aggregated_currency_premium_df,
            aggregated_currency_lr_df,
            filtered_risk_df,
        )
    else:
        period_options = _period_options(
            filtered_premium_df,
            aggregated_lr_df,
            aggregated_currency_premium_df,
            aggregated_currency_lr_df,
            filtered_risk_df,
        )
    latest_period = period_options[-1][0] if period_options else None
    period_labels = {period: label for period, label in period_options}

    top_n = st.sidebar.slider("Top N countries", min_value=5, max_value=25, value=10)
    top_n_currencies = st.sidebar.slider(
        "Top N currencies", min_value=3, max_value=25, value=10
    )

    selected_period = latest_period
    if period_options:
        selected_period = st.sidebar.selectbox(
            "Accounting period",
            options=[period for period, _ in period_options],
            index=len(period_options) - 1,
            format_func=lambda period: period_labels.get(period, period),
        )

    available_ulr_labels = _available_ulr_labels(lr_df, currency_lr_df)
    selected_ulr_types = st.sidebar.multiselect(
        "ULR types for bubble chart",
        options=available_ulr_labels,
        default=available_ulr_labels,
    )

    available_risk_ulrs = [col for col in ULR_COLUMNS if col in risk_df.columns]
    selected_risk_ulr = None
    if available_risk_ulrs:
        selected_risk_ulr = st.sidebar.selectbox(
            "Risk country map ULR",
            options=available_risk_ulrs,
            index=0,
            format_func=lambda col: RISK_ULR_LABELS.get(col, col),
        )

    with st.container():
        st.subheader("Key Metrics")
        create_combined_kpis(
            filtered_premium_df,
            aggregated_lr_df,
            aggregated_currency_premium_df,
            aggregated_currency_lr_df,
            selected_period,
        )

    with st.container():
        st.subheader("Premium Ranking and Trend Over Time")
        country_col, currency_col = st.columns([1, 1])

        country_chart_period = _period_for_df(known_premium_df, selected_period)
        currency_chart_period = _period_for_df(
            known_currency_premium_df, selected_period
        )
        currency_color_map = _embedded_currency_color_map(
            known_premium_df,
            known_currency_premium_df,
            top_n,
            top_n_currencies,
        )

        with country_col:
            st.markdown("#### Country")
            ranking_fig = plot_country_ranking_bar_race(
                known_premium_df, top_n, initial_period=country_chart_period
            )
            ranking_fig = _configure_side_by_side_chart(
                ranking_fig, height=820, extend_numeric_xaxis=True
            )
            if ranking_fig:
                st.plotly_chart(ranking_fig, use_container_width=True)
            st.write("")

            trend_fig = plot_country_premium_trend(
                known_premium_df, top_n, initial_period=country_chart_period
            )
            trend_fig = _configure_side_by_side_chart(
                trend_fig, height=800, include_legend=True
            )
            if trend_fig:
                st.plotly_chart(trend_fig, use_container_width=True)
            st.caption(
                "Shows which countries dominate premium and how premium changes across accounting periods."
            )

        with currency_col:
            st.markdown("#### Currency")
            currency_ranking_fig = _plot_currency_ranking_bar(
                known_currency_premium_df,
                top_n_currencies,
                currency_chart_period,
            )
            currency_ranking_fig = _set_currency_initial_period(
                currency_ranking_fig, currency_chart_period
            )
            _apply_currency_color_map(currency_ranking_fig, currency_color_map)
            currency_ranking_fig = _configure_side_by_side_chart(
                currency_ranking_fig, height=820, extend_numeric_xaxis=True
            )
            if currency_ranking_fig:
                st.plotly_chart(currency_ranking_fig, use_container_width=True)
            st.write("")

            currency_trend_fig = _plot_currency_premium_trend(
                known_currency_premium_df,
                top_n_currencies,
                currency_chart_period,
            )
            currency_trend_fig = _set_currency_initial_period(
                currency_trend_fig, currency_chart_period
            )
            _apply_currency_color_map(currency_trend_fig, currency_color_map)
            currency_trend_fig = _configure_side_by_side_chart(
                currency_trend_fig, height=800, include_legend=True
            )
            if currency_trend_fig:
                st.plotly_chart(currency_trend_fig, use_container_width=True)
            st.caption(
                "Shows which currencies dominate premium and how premium changes across accounting periods."
            )
        st.write("")
        st.write("")

    with st.container():
        st.subheader("Country Loss Ratio Diagnostic")
        with st.expander("Bubble chart controls", expanded=False):
            use_single_period = st.checkbox(
                "Show selected accounting period only",
                value=False,
                help="Use this if the animated chart is heavy for the current dataset.",
            )
            extra_lr_countries = st.multiselect(
                "Add countries to ULR chart",
                options=_country_options(known_lr_df),
                default=[],
                help="Use this to include countries outside the current Top N ranking.",
            )
        lr_period = selected_period if use_single_period else None
        lr_fig = plot_country_lr_faceted_bubble(
            known_lr_df,
            top_n,
            selected_ulr_types=selected_ulr_types,
            selected_period=lr_period,
            initial_period=selected_period,
            extra_countries=extra_lr_countries,
        )
        if lr_fig:
            st.plotly_chart(lr_fig, use_container_width=True)
        st.caption(
            "Shows whether high-premium countries also have high or low weighted loss ratios."
        )

    with st.container():
        st.subheader("Currency Loss Ratio Diagnostic")
        currency_lr_fig = currency_analysis.plot_currency_lr_faceted_bubble(
            known_currency_lr_df, top_n_currencies, selected_ulr_types
        )
        if currency_lr_fig:
            st.plotly_chart(currency_lr_fig, use_container_width=True)
        st.caption(
            "Shows whether high-premium currencies also have high or low weighted loss ratios."
        )

    with st.container():
        st.subheader("Risk Country Map")
        risk_fig = plot_risk_country_map(
            filtered_risk_df, selected_risk_ulr, initial_period=selected_period
        )
        if risk_fig:
            st.plotly_chart(risk_fig, use_container_width=True)
        st.caption("Shows risk-country loss ratio movement over accounting periods.")

    with st.container():
        st.subheader("Country Insights")
        st.info(
            _country_insight_text(
                filtered_premium_df,
                aggregated_lr_df,
                selected_period,
                selected_reserving_segment,
                segment_lr_df=filtered_lr_df,
            )
        )
        country_manual_notes = st.text_area(
            "Add country notes",
            value="",
            placeholder="Add any manual notes, stakeholder comments, or investigation points here...",
            height=120,
            key="country_manual_notes",
        )
        if country_manual_notes.strip():
            st.info(country_manual_notes)

    with st.container():
        st.subheader("Currency Insights")
        st.info(
            currency_analysis._currency_insight_text(
                aggregated_currency_premium_df,
                aggregated_currency_lr_df,
                selected_period,
                selected_reserving_segment,
            )
        )
        currency_manual_notes = st.text_area(
            "Add currency notes",
            value="",
            placeholder="Add any manual notes, stakeholder comments, or investigation points here...",
            height=120,
            key="currency_manual_notes",
        )
        if currency_manual_notes.strip():
            st.info(currency_manual_notes)


def format_premium(value):
    if pd.isna(value):
        return "N/A"
    value = float(value)
    abs_value = abs(value)
    if abs_value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}bn"
    if abs_value >= 1_000_000:
        return f"${value / 1_000_000:.1f}m"
    return f"${value:,.0f}"


def format_ulr(value):
    if value is None or pd.isna(value):
        return "N/A"
    value = _normalise_ulr_value(value)
    percent = value * 100
    return f"{percent:.1f}%"


def _apply_page_style():
    st.markdown(
        """
        <style>
        .stApp {
            background: #ffffff;
            color: #111827;
        }
        .stApp header {
            background: #ffffff;
        }
        section[data-testid="stSidebar"] {
            background: #f8fafc;
            border-right: 1px solid #e5e7eb;
        }
        h1, h2, h3, h4, h5, h6, p, span, label, div {
            color: #111827;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p {
            color: #111827 !important;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
        section[data-testid="stSidebar"] div[data-baseweb="input"] > div {
            background: #ffffff;
            color: #111827;
            border-color: #d1d5db;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] span {
            color: inherit;
        }
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="menu"],
        div[data-baseweb="menu"] > div,
        ul[role="listbox"],
        div[role="listbox"] {
            background: #ffffff !important;
            color: #111827 !important;
            border: 1px solid #d1d5db !important;
        }
        div[data-baseweb="popover"] *,
        div[data-baseweb="menu"] *,
        ul[role="listbox"] * {
            color: #111827 !important;
        }
        ul[role="listbox"] li,
        div[role="option"],
        li[role="option"] {
            background: #ffffff !important;
            color: #111827 !important;
        }
        ul[role="listbox"] li:hover,
        div[role="option"]:hover,
        li[role="option"]:hover {
            background: #e5e7eb !important;
            color: #111827 !important;
        }
        div[data-baseweb="select"] svg,
        div[data-baseweb="popover"] svg {
            fill: #111827 !important;
            color: #111827 !important;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 6px;
            padding: 14px 16px;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] div {
            color: #111827 !important;
        }
        div[data-testid="stCaptionContainer"] {
            color: #374151;
        }
        div[data-testid="stExpander"] {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 6px;
        }
        .stAlert {
            background: #eff6ff;
            color: #111827;
            border: 1px solid #bfdbfe;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _standardise_country_column(df):
    cleaned = df.copy()
    if "ASSURED_COUNTRY" in cleaned.columns:
        cleaned[COUNTRY_COLUMN] = cleaned["ASSURED_COUNTRY"]
    elif COUNTRY_COLUMN in cleaned.columns:
        cleaned[COUNTRY_COLUMN] = cleaned[COUNTRY_COLUMN]
    else:
        st.error("Missing required country column: ASSURED_COUNTRY or COUNTRY")
        return pd.DataFrame()
    return cleaned


def is_unknown_country(series):
    return is_unknown_value(series)


def is_unknown_value(series):
    return (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .isin(
            ["UNKNOWN", "UNK", "NONE", "NULL", "N/A", "NA", "", "NAN", "<NA>", "MISSING"]
        )
    )


def _known_country_df(df):
    if df.empty or COUNTRY_COLUMN not in df.columns:
        return df.copy()
    return df[~is_unknown_country(df[COUNTRY_COLUMN])].copy()


def _known_currency_df(df):
    if df.empty or currency_analysis.CURRENCY_COLUMN not in df.columns:
        return df.copy()
    currency_values = df[currency_analysis.CURRENCY_COLUMN].astype("string")
    unknown = currency_values.fillna("").str.strip().str.upper().isin(
        ["UNKNOWN", "UNK", "NONE", "NULL", "N/A", "NA", "", "NAN", "<NA>", "MISSING"]
    )
    return df[~unknown].copy()


def _combined_reserving_segment_options(*dfs):
    options = []
    for df in dfs:
        options.extend(_reserving_segment_options(df))
    return sorted(set(options))


def _filter_options_by_search(options, search_text):
    query = search_text.strip().casefold()
    if not query:
        return options
    return [option for option in options if query in str(option).casefold()]


def _reserving_segment_options(df):
    if df.empty or RESERVING_SEGMENT_COLUMN not in df.columns:
        return []
    segments = (
        df[RESERVING_SEGMENT_COLUMN]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    return segments


def _filter_reserving_segment(df, reserving_segment):
    if (
        df.empty
        or not reserving_segment
        or RESERVING_SEGMENT_COLUMN not in df.columns
    ):
        return df.copy()
    return df[df[RESERVING_SEGMENT_COLUMN] == reserving_segment].copy()


def _top_item_by_premium(df, item_column, premium_column):
    if df.empty or item_column not in df.columns or premium_column not in df.columns:
        return "N/A"
    totals = (
        df.groupby(item_column, as_index=False)[premium_column]
        .sum()
        .sort_values(premium_column, ascending=False)
    )
    return totals.iloc[0][item_column] if not totals.empty else "N/A"


def _highest_weighted_gw_ulr_item(df, item_column, premium_column):
    if (
        df.empty
        or item_column not in df.columns
        or premium_column not in df.columns
        or "WEIGHTED_GW_ULR" not in df.columns
    ):
        return "N/A", None

    ulr_rows = df[
        (pd.to_numeric(df[premium_column], errors="coerce") > 0)
        & df["WEIGHTED_GW_ULR"].notna()
    ].copy()
    if ulr_rows.empty:
        return "N/A", None

    ulr_rows["WEIGHTED_GW_ULR_NORMALISED"] = _normalise_ulr_series(
        ulr_rows["WEIGHTED_GW_ULR"]
    )
    highest_row = ulr_rows.sort_values(
        "WEIGHTED_GW_ULR_NORMALISED", ascending=False
    ).iloc[0]
    return highest_row[item_column], highest_row["WEIGHTED_GW_ULR_NORMALISED"]


def _available_ulr_labels(*dfs):
    available_columns = []
    for df in dfs:
        if df.empty:
            continue
        available_columns.extend([col for col in ULR_COLUMNS if col in df.columns])
    return [ULR_LABELS[col] for col in ULR_COLUMNS if col in set(available_columns)]


def _period_for_df(df, selected_period):
    if (
        not df.empty
        and selected_period
        and PERIOD_STR_COLUMN in df.columns
        and selected_period in set(df[PERIOD_STR_COLUMN].dropna())
    ):
        return selected_period
    return _latest_period(df)


def _embedded_currency_color_map(country_df, currency_df, top_n_countries, top_n_currencies):
    countries = _top_countries(country_df, PREMIUM_COLUMN, top_n_countries)
    currencies = _top_values(
        currency_df,
        currency_analysis.CURRENCY_COLUMN,
        currency_analysis.PREMIUM_COLUMN,
        top_n_currencies,
    )
    currency_colors = _default_currency_color_map(currencies)
    country_colors = _country_color_map(countries)

    for country in countries:
        currency_code = _currency_for_country(country)
        if currency_code in currency_colors:
            currency_colors[currency_code] = country_colors[country]
    return currency_colors


def _currency_for_country(country):
    if pd.isna(country):
        return None

    normalised = (
        str(country)
        .strip()
        .upper()
        .replace("&", "AND")
        .replace(".", "")
    )
    normalised = " ".join(normalised.split())

    direct_map = {
        "UNITED STATES OF AMERICA": "USD",
        "UNITED STATES": "USD",
        "USA": "USD",
        "US": "USD",
        "UNITED KINGDOM": "GBP",
        "UK": "GBP",
        "GREAT BRITAIN": "GBP",
        "CANADA": "CAD",
        "AUSTRALIA": "AUD",
        "JAPAN": "JPY",
        "SWITZERLAND": "CHF",
        "NEW ZEALAND": "NZD",
        "DENMARK": "DKK",
        "SOUTH AFRICA": "ZAR",
    }
    if normalised in direct_map:
        return direct_map[normalised]

    eurozone_countries = {
        "FRANCE",
        "GERMANY",
        "NETHERLANDS",
        "BELGIUM",
        "IRELAND",
        "SPAIN",
        "ITALY",
        "PORTUGAL",
    }
    if normalised in eurozone_countries:
        return "EUR"
    return None


def _top_values(df, item_column, premium_column, top_n):
    if df.empty or item_column not in df.columns or premium_column not in df.columns:
        return []
    return (
        df.groupby(item_column, as_index=False)[premium_column]
        .sum()
        .sort_values(premium_column, ascending=False)
        .head(top_n)[item_column]
        .tolist()
    )


def _default_currency_color_map(currencies):
    palette = (
        px.colors.qualitative.Bold
        + px.colors.qualitative.Set3
        + px.colors.qualitative.Pastel
        + px.colors.qualitative.Safe
    )
    return {currency: palette[i % len(palette)] for i, currency in enumerate(currencies)}


def _plot_currency_ranking_bar(premium_df, top_n, selected_period):
    kwargs = _supported_period_kwargs(
        currency_analysis.plot_currency_ranking_bar,
        selected_period,
        preferred_names=("initial_period", "selected_period"),
    )
    return currency_analysis.plot_currency_ranking_bar(premium_df, top_n, **kwargs)


def _plot_currency_premium_trend(premium_df, top_n, selected_period):
    kwargs = _supported_period_kwargs(
        currency_analysis.plot_currency_premium_trend,
        selected_period,
        preferred_names=("selected_period", "initial_period"),
    )
    return currency_analysis.plot_currency_premium_trend(premium_df, top_n, **kwargs)


def _supported_period_kwargs(func, selected_period, preferred_names):
    if not selected_period:
        return {}

    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return {}

    for name in preferred_names:
        if name in parameters:
            return {name: selected_period}
    return {}


def _set_currency_initial_period(fig, selected_period):
    if not fig or not selected_period or not getattr(fig, "frames", None):
        return fig

    frame_names = [frame.name for frame in fig.frames]
    initial_frame_name = selected_period
    if initial_frame_name not in frame_names:
        period_frame_name = f"{selected_period}_00"
        if period_frame_name in frame_names:
            initial_frame_name = period_frame_name
        else:
            matches = [name for name in frame_names if str(name).startswith(selected_period)]
            if not matches:
                return fig
            initial_frame_name = matches[0]

    initial_frame = fig.frames[frame_names.index(initial_frame_name)]
    for trace_index, trace in enumerate(initial_frame.data):
        if trace_index < len(fig.data):
            fig.data[trace_index].update(trace)
            fig.data[trace_index].visible = True
        else:
            fig.add_trace(trace)
    for trace in fig.data[len(initial_frame.data):]:
        trace.visible = False
    if initial_frame.layout:
        fig.update_layout(initial_frame.layout)

    active_index = 0
    for index, name in enumerate(frame_names):
        if name == initial_frame_name or str(name).startswith(selected_period):
            active_index = index
            break

    for slider in fig.layout.sliders:
        if slider.steps:
            step_labels = [str(step.label) for step in slider.steps]
            period_label = _period_label_for_frame(fig, initial_frame_name)
            for index, label in enumerate(step_labels):
                if label == period_label or label == selected_period:
                    active_index = index
                    break
        slider.active = active_index
    return fig


def _period_label_for_frame(fig, frame_name):
    for frame in fig.frames:
        if frame.name != frame_name:
            continue
        for trace in frame.data:
            customdata = getattr(trace, "customdata", None)
            if customdata is not None and len(customdata):
                try:
                    return str(customdata[0][-1])
                except (IndexError, TypeError):
                    return str(frame_name)
    return str(frame_name)


def _apply_currency_color_map(fig, currency_color_map):
    if not fig or not currency_color_map:
        return fig

    for trace in fig.data:
        _apply_currency_trace_colors(trace, currency_color_map)
    for frame in getattr(fig, "frames", []) or []:
        for trace in frame.data:
            _apply_currency_trace_colors(trace, currency_color_map)
    return fig


def _apply_currency_trace_colors(trace, currency_color_map):
    trace_name = getattr(trace, "name", None)
    if trace_name in currency_color_map:
        trace.update(
            line=dict(color=currency_color_map[trace_name]),
            marker=dict(color=currency_color_map[trace_name]),
        )
        return

    customdata = getattr(trace, "customdata", None)
    if customdata is None:
        return

    currencies = []
    for row in customdata:
        try:
            currencies.append(row[0])
        except (IndexError, TypeError):
            currencies.append(None)
    colors = [currency_color_map.get(currency) for currency in currencies]
    if any(colors):
        trace.update(
            marker=dict(
                color=[
                    color if color is not None else "#9ca3af"
                    for color in colors
                ],
                line=dict(color="rgba(255,255,255,0.9)", width=1),
            )
        )


def _configure_side_by_side_chart(
    fig, height, include_legend=False, extend_numeric_xaxis=False
):
    if not fig:
        return fig

    margin = dict(l=70, r=50, t=100, b=145)
    fig.update_layout(height=height, margin=margin, autosize=True)
    for annotation in fig.layout.annotations:
        if annotation.font and annotation.font.size and annotation.font.size > 54:
            annotation.font.size = 54

    if extend_numeric_xaxis and fig.layout.xaxis and fig.layout.xaxis.range:
        x_range = list(fig.layout.xaxis.range)
        if (
            len(x_range) == 2
            and all(pd.notna(value) for value in x_range)
            and all(
                isinstance(value, (int, float, np.integer, np.floating))
                for value in x_range
            )
        ):
            fig.update_xaxes(range=[x_range[0], x_range[1] * 1.12])

    if include_legend:
        fig.update_layout(
            margin=dict(l=70, r=45, t=155, b=115),
            legend_title_text="",
            legend=dict(
                orientation="h",
                x=0,
                y=1.16,
                xanchor="left",
                yanchor="bottom",
                font=dict(size=11, color="#111827"),
                bgcolor="rgba(255,255,255,0.86)",
                bordercolor="#e5e7eb",
                borderwidth=1,
            ),
        )
    for trace in fig.data:
        if getattr(trace, "textfont", None):
            trace.textfont.size = min(getattr(trace.textfont, "size", 13) or 13, 12)
    return fig


def _missing_columns(df, required_columns):
    return [col for col in required_columns if col not in df.columns]


def _top_countries(df, premium_column, top_n):
    if df.empty or premium_column not in df.columns or COUNTRY_COLUMN not in df.columns:
        return []
    return (
        df.groupby(COUNTRY_COLUMN, as_index=False)[premium_column]
        .sum()
        .sort_values(premium_column, ascending=False)
        .head(top_n)[COUNTRY_COLUMN]
        .tolist()
    )


def _country_options(df):
    if df.empty or COUNTRY_COLUMN not in df.columns:
        return []
    return (
        df[COUNTRY_COLUMN]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )


def _ordered_unique(items):
    seen = set()
    result = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def _lr_bubble_chart_height(country_count, facet_rows):
    row_height = max(300, country_count * 42 + 120)
    return min(max(facet_rows * row_height + 180, 650), 1600)


def _aggregate_country_period_metrics(df):
    if df.empty:
        return df.copy()

    group_columns = [
        COUNTRY_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
    ]
    agg_spec = {
        PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum"),
        POLICY_COUNT_COLUMN: (POLICY_COUNT_COLUMN, "sum"),
        ROW_COUNT_COLUMN: (ROW_COUNT_COLUMN, "sum"),
    }
    return (
        df.groupby(group_columns, dropna=False, as_index=False)
        .agg(**agg_spec)
        .copy()
    )


def _aggregate_country_lr_period_metrics(df):
    if df.empty:
        return df.copy()

    group_columns = [
        COUNTRY_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
    ]
    if PERIOD_COLUMN in df.columns:
        group_columns.insert(1, PERIOD_COLUMN)

    available_ulrs = [col for col in ULR_COLUMNS if col in df.columns]
    if not available_ulrs or LR_PREMIUM_COLUMN not in df.columns:
        return df.copy()

    rows = []
    for group_key, group in df.groupby(group_columns, dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        row = dict(zip(group_columns, group_key))
        premium = pd.to_numeric(group[LR_PREMIUM_COLUMN], errors="coerce").fillna(0)
        row[LR_PREMIUM_COLUMN] = premium.sum()

        if ROW_COUNT_COLUMN in group.columns:
            row[ROW_COUNT_COLUMN] = pd.to_numeric(
                group[ROW_COUNT_COLUMN], errors="coerce"
            ).fillna(0).sum()

        for col in available_ulrs:
            ulr = pd.to_numeric(group[col], errors="coerce")
            weights = premium.where(ulr.notna(), 0)
            denominator = weights.sum()
            row[col] = (
                (ulr.fillna(0) * weights).sum() / denominator
                if denominator
                else np.nan
            )

        for col in [
            "NULL_GW_ULR_ROW_COUNT",
            "NULL_GE_ULR_ROW_COUNT",
            "NULL_NW_ULR_ROW_COUNT",
            "NULL_NE_ULR_ROW_COUNT",
        ]:
            if col in group.columns:
                row[col] = pd.to_numeric(group[col], errors="coerce").fillna(0).sum()

        rows.append(row)

    return pd.DataFrame(rows)


def _period_lookup_frame(df):
    return (
        df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .drop_duplicates()
        .sort_values(PERIOD_DATE_COLUMN)
    )


def _add_ordered_animation_period(df):
    ordered_periods = (
        df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .drop_duplicates()
        .sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    )
    period_order = ordered_periods[PERIOD_LABEL_COLUMN].tolist()
    cleaned = df.copy()
    cleaned["ANIMATION_PERIOD"] = pd.Categorical(
        cleaned[PERIOD_LABEL_COLUMN],
        categories=period_order,
        ordered=True,
    )
    cleaned = cleaned.sort_values(["ANIMATION_PERIOD", PERIOD_DATE_COLUMN])
    return cleaned, period_order


def _build_interpolated_bar_frames(
    df_full, period_list, date_lookup, steps_between_periods
):
    frames_data = []

    for i in range(len(period_list) - 1):
        p1 = period_list[i]
        p2 = period_list[i + 1]

        d1 = df_full[df_full[PERIOD_STR_COLUMN] == p1].set_index(COUNTRY_COLUMN)
        d2 = df_full[df_full[PERIOD_STR_COLUMN] == p2].set_index(COUNTRY_COLUMN)
        all_countries = sorted(set(d1.index).union(set(d2.index)))

        d1 = d1.reindex(all_countries).fillna(0)
        d2 = d2.reindex(all_countries).fillna(0)

        for step in range(steps_between_periods):
            t = step / steps_between_periods
            temp = pd.DataFrame(
                {
                    COUNTRY_COLUMN: all_countries,
                    PREMIUM_COLUMN: (
                        d1[PREMIUM_COLUMN].values * (1 - t)
                        + d2[PREMIUM_COLUMN].values * t
                    ),
                    "Y_POS": d1["Y_POS"].values * (1 - t) + d2["Y_POS"].values * t,
                    POLICY_COUNT_COLUMN: (
                        d1[POLICY_COUNT_COLUMN].values * (1 - t)
                        + d2[POLICY_COUNT_COLUMN].values * t
                    ),
                    ROW_COUNT_COLUMN: (
                        d1[ROW_COUNT_COLUMN].values * (1 - t)
                        + d2[ROW_COUNT_COLUMN].values * t
                    ),
                }
            )
            temp["FRAME_ID"] = f"{p1}_{step:02d}"
            temp[PERIOD_LABEL_COLUMN] = pd.to_datetime(date_lookup[p1]).strftime("%b %Y")
            frames_data.append(temp)

    last_period = period_list[-1]
    last_temp = df_full[df_full[PERIOD_STR_COLUMN] == last_period].copy()
    last_temp["FRAME_ID"] = f"{last_period}_00"
    last_temp[PERIOD_LABEL_COLUMN] = pd.to_datetime(date_lookup[last_period]).strftime(
        "%b %Y"
    )
    frames_data.append(
        last_temp[
            [
                COUNTRY_COLUMN,
                PREMIUM_COLUMN,
                "Y_POS",
                POLICY_COUNT_COLUMN,
                ROW_COUNT_COLUMN,
                "FRAME_ID",
                PERIOD_LABEL_COLUMN,
            ]
        ]
    )

    return frames_data


def _country_color_map(countries):
    palette = (
        px.colors.qualitative.Bold
        + px.colors.qualitative.Set3
        + px.colors.qualitative.Pastel
        + px.colors.qualitative.Safe
    )
    return {country: palette[i % len(palette)] for i, country in enumerate(countries)}


def _premium_tick_values(max_x):
    if max_x <= 500_000_000:
        tick_step = 50_000_000
    elif max_x <= 1_000_000_000:
        tick_step = 100_000_000
    elif max_x <= 5_000_000_000:
        tick_step = 250_000_000
    else:
        tick_step = 500_000_000
    return np.arange(0, max_x + tick_step, tick_step)


def _bar_race_trace(df, country_colors):
    return go.Bar(
        x=df[PREMIUM_COLUMN],
        y=df["Y_POS"],
        orientation="h",
        marker=dict(
            color=[country_colors[country] for country in df[COUNTRY_COLUMN]],
            line=dict(color="rgba(255,255,255,0.9)", width=1),
        ),
        width=0.78,
        text=[
            f"<b>{country}</b>  {format_premium(value)}"
            for country, value in zip(df[COUNTRY_COLUMN], df[PREMIUM_COLUMN])
        ],
        textposition="outside",
        textfont=dict(size=13, color="#12304f"),
        cliponaxis=False,
        customdata=np.stack(
            [
                df[COUNTRY_COLUMN],
                df[POLICY_COUNT_COLUMN],
                df[ROW_COUNT_COLUMN],
                df[PERIOD_LABEL_COLUMN],
            ],
            axis=-1,
        ),
        hovertemplate=(
            "Country: %{customdata[0]}<br>"
            "Period: %{customdata[3]}<br>"
            "Gross Written Premium USD: $%{x:,.0f}<br>"
            "Policy Count: %{customdata[1]:,.0f}<br>"
            "Row Count: %{customdata[2]:,.0f}"
            "<extra></extra>"
        ),
    )


def _premium_line_trace(df, country, country_colors):
    return go.Scatter(
        x=df[PERIOD_DATE_COLUMN],
        y=df[PREMIUM_COLUMN],
        mode="lines+markers",
        name=country,
        line=dict(color=country_colors[country], width=3),
        marker=dict(size=8, color=country_colors[country]),
        customdata=df[
            [
                PERIOD_STR_COLUMN,
                PREMIUM_COLUMN,
                POLICY_COUNT_COLUMN,
                ROW_COUNT_COLUMN,
            ]
        ],
        hovertemplate=(
            "<b>%{fullData.name}</b><br>"
            "Accounting Period: %{customdata[0]}<br>"
            "Gross Written Premium USD: $%{customdata[1]:,.0f}<br>"
            "Policy Count: %{customdata[2]:,.0f}<br>"
            "Row Count: %{customdata[3]:,.0f}"
            "<extra></extra>"
        ),
    )


def _period_watermark(label, x, y, size):
    return dict(
        text=label,
        x=x,
        y=y,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=size, color="rgba(120,120,120,0.20)"),
    )


def _animation_buttons(frame_ids, y, frame_duration):
    return {
        "type": "buttons",
        "showactive": False,
        "x": 0.02,
        "y": y,
        "buttons": [
            {
                "label": "Play",
                "method": "animate",
                "args": [
                    frame_ids,
                    {
                        "frame": {"duration": frame_duration, "redraw": True},
                        "transition": {"duration": frame_duration, "easing": "linear"},
                        "fromcurrent": True,
                        "mode": "immediate",
                    },
                ],
            },
            {
                "label": "Pause",
                "method": "animate",
                "args": [
                    [None],
                    {
                        "frame": {"duration": 0, "redraw": False},
                        "mode": "immediate",
                        "transition": {"duration": 0},
                    },
                ],
            },
        ],
    }


def _period_slider(slider_steps, active=0):
    return {
        "active": active,
        "currentvalue": {
            "prefix": "Accounting Period: ",
            "font": {"size": 15, "color": "#1f2937"},
        },
        "pad": {"t": 60},
        "x": 0.08,
        "len": 0.86,
        "font": {"size": 12, "color": "#111827"},
        "steps": slider_steps,
    }


def _active_period_index(period_list, selected_period):
    if selected_period in period_list:
        return period_list.index(selected_period)
    return 0


def _period_label_for_period(df, period):
    if df.empty or not period or PERIOD_STR_COLUMN not in df.columns:
        return None
    period_rows = df[df[PERIOD_STR_COLUMN] == period]
    if period_rows.empty or PERIOD_LABEL_COLUMN not in period_rows.columns:
        return None
    return period_rows[PERIOD_LABEL_COLUMN].iloc[0]


def _set_initial_animation_frame(fig, frame_order, initial_frame_name):
    if not initial_frame_name or not getattr(fig, "frames", None):
        return

    frame_names = [frame.name for frame in fig.frames]
    if initial_frame_name not in frame_names:
        return

    initial_frame = fig.frames[frame_names.index(initial_frame_name)]
    for trace_index, trace in enumerate(initial_frame.data):
        if trace_index < len(fig.data):
            fig.data[trace_index].update(trace)
            fig.data[trace_index].visible = True
        else:
            fig.add_trace(trace)
    for trace in fig.data[len(initial_frame.data):]:
        trace.visible = False
    if initial_frame.layout:
        fig.update_layout(initial_frame.layout)

    for slider in fig.layout.sliders:
        slider.active = _active_period_index(frame_order, initial_frame_name)


def _normalise_ulr_value(value):
    value = float(value)
    return value / 100 if abs(value) > 3 else value


def _normalise_ulr_series(series):
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.where(numeric.abs() <= 3, numeric / 100)


def _padded_numeric_range(series, padding_ratio=0.12, min_padding=0.05):
    numeric = (
        pd.to_numeric(series, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if numeric.empty:
        return None

    min_value = numeric.min()
    max_value = numeric.max()
    span = max_value - min_value
    padding = max(span * padding_ratio, min_padding)
    if span == 0:
        padding = max(abs(min_value) * padding_ratio, min_padding)

    return [min_value - padding, max_value + padding]


def _latest_period(df):
    if df.empty or PERIOD_STR_COLUMN not in df.columns:
        return None
    period_df = df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN]].dropna(subset=[PERIOD_STR_COLUMN])
    if period_df.empty:
        return None
    period_df = period_df.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    return period_df.iloc[-1][PERIOD_STR_COLUMN]


def _filter_period(df, period):
    if df.empty or not period or PERIOD_STR_COLUMN not in df.columns:
        return df.iloc[0:0].copy() if not df.empty else df.copy()
    return df[df[PERIOD_STR_COLUMN] == period].copy()


def _period_options(*dfs):
    period_frames = []
    for df in dfs:
        if not df.empty and PERIOD_STR_COLUMN in df.columns:
            period_frames.append(df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]])
    if not period_frames:
        return []

    periods = pd.concat(period_frames, ignore_index=True).dropna(subset=[PERIOD_STR_COLUMN])
    periods = periods.drop_duplicates(subset=[PERIOD_STR_COLUMN])
    periods = periods.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    return list(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_LABEL_COLUMN]))


def _insight_bullets(items):
    escaped_items = [item.replace("$", "\\$") for item in items]
    return "\n\n".join(f"- {item}" for item in escaped_items)


def _insight_markdown(text):
    return text.replace("$", "\\$")


def _format_share(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.1%}"


def _format_average_ulr(row):
    available = [
        row[col]
        for col in ULR_COLUMNS
        if col in row.index and pd.notna(row[col])
    ]
    if not available:
        return "N/A"
    return format_ulr(np.mean(available))


def _normalised_ulr_frame(df):
    output = df.copy()
    for col in ULR_COLUMNS:
        if col in output.columns:
            output[col] = _normalise_ulr_series(output[col])
    return output


def _weighted_average(group, value_column, weight_column):
    values = pd.to_numeric(group[value_column], errors="coerce")
    weights = pd.to_numeric(group[weight_column], errors="coerce")
    valid = values.notna() & weights.notna() & (weights > 0)
    denominator = weights[valid].sum()
    if denominator == 0:
        return np.nan
    return (values[valid] * weights[valid]).sum() / denominator


def _known_country_premium_totals(period_premium_df):
    known = _known_country_df(period_premium_df)
    if known.empty:
        return pd.DataFrame(columns=[COUNTRY_COLUMN, PREMIUM_COLUMN, "PREMIUM_SHARE"])

    totals = (
        known.groupby(COUNTRY_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)
    )
    known_premium = totals[PREMIUM_COLUMN].sum()
    totals["PREMIUM_SHARE"] = (
        totals[PREMIUM_COLUMN] / known_premium if known_premium > 0 else np.nan
    )
    return totals


def _country_lr_summary(period_lr_df, premium_totals):
    known_lr = _normalised_ulr_frame(_known_country_df(period_lr_df))
    if known_lr.empty or LR_PREMIUM_COLUMN not in known_lr.columns:
        return pd.DataFrame()

    available_ulrs = [col for col in ULR_COLUMNS if col in known_lr.columns]
    available_null_counts = [
        col for col in NULL_ULR_COUNT_COLUMNS if col in known_lr.columns
    ]
    rows = []
    for country, group in known_lr.groupby(COUNTRY_COLUMN, dropna=False):
        row = {COUNTRY_COLUMN: country}
        row[LR_PREMIUM_COLUMN] = pd.to_numeric(
            group[LR_PREMIUM_COLUMN], errors="coerce"
        ).fillna(0).sum()
        for col in available_ulrs:
            row[col] = _weighted_average(group, col, LR_PREMIUM_COLUMN)
        for col in available_null_counts:
            row[col] = pd.to_numeric(group[col], errors="coerce").fillna(0).sum()
        rows.append(row)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    if not premium_totals.empty:
        summary = summary.merge(
            premium_totals[[COUNTRY_COLUMN, PREMIUM_COLUMN, "PREMIUM_SHARE"]],
            on=COUNTRY_COLUMN,
            how="left",
        )
    else:
        summary[PREMIUM_COLUMN] = np.nan
        summary["PREMIUM_SHARE"] = np.nan

    known_lr_premium = summary[LR_PREMIUM_COLUMN].sum()
    summary["DISPLAY_PREMIUM"] = summary[PREMIUM_COLUMN].fillna(summary[LR_PREMIUM_COLUMN])
    fallback_share = (
        summary["DISPLAY_PREMIUM"] / known_lr_premium if known_lr_premium > 0 else np.nan
    )
    summary["DISPLAY_SHARE"] = summary["PREMIUM_SHARE"].fillna(fallback_share)
    summary["AVERAGE_ULR"] = summary[available_ulrs].mean(axis=1, skipna=True)
    summary["MAX_ULR"] = summary[available_ulrs].max(axis=1, skipna=True)
    summary["HIGH_ULR_COUNT"] = (summary[available_ulrs] >= INSIGHT_HIGH_ULR).sum(axis=1)
    summary["ALL_LOW_ULR"] = summary[available_ulrs].apply(
        lambda row: row.dropna().le(INSIGHT_LOW_ULR).all() and row.notna().any(),
        axis=1,
    )
    if available_null_counts:
        summary["NULL_ULR_ROW_COUNT_TOTAL"] = summary[available_null_counts].sum(axis=1)
    else:
        summary["NULL_ULR_ROW_COUNT_TOTAL"] = 0
    return summary


def _ulr_text(row):
    parts = []
    for col in ULR_COLUMNS:
        if col in row.index:
            parts.append(f"{ULR_SHORT_LABELS[col]}: {format_ulr(row[col])}")
    return ", ".join(parts) if parts else "ULRs not available"


def _country_detail(country, country_summary):
    rows = country_summary[country_summary[COUNTRY_COLUMN] == country]
    if rows.empty:
        return f"**{country}**: ULR detail not available."

    row = rows.iloc[0]
    return (
        f"**{country}**: premium {format_premium(row['DISPLAY_PREMIUM'])} "
        f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}."
    )


def _high_ulr_concern(row):
    high_labels = [
        ULR_SHORT_LABELS[col]
        for col in ULR_COLUMNS
        if col in row.index and pd.notna(row[col]) and row[col] >= INSIGHT_HIGH_ULR
    ]
    near_labels = [
        ULR_SHORT_LABELS[col]
        for col in ULR_COLUMNS
        if (
            col in row.index
            and pd.notna(row[col])
            and INSIGHT_NEAR_HIGH_ULR <= row[col] < INSIGHT_HIGH_ULR
        )
    ]
    if high_labels:
        return f"Concern: high ULR in {', '.join(high_labels)}."
    if near_labels:
        return f"Concern: {', '.join(near_labels)} close to the high threshold."
    return "Concern: monitor, but no ULR is above the high threshold."


def _material_watchlist(country_summary, limit=4):
    if country_summary.empty:
        return pd.DataFrame()
    watchlist = country_summary[
        (country_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (country_summary["MAX_ULR"] >= INSIGHT_HIGH_ULR)
    ].copy()
    return watchlist.sort_values(
        ["HIGH_ULR_COUNT", "MAX_ULR", "DISPLAY_PREMIUM"],
        ascending=[False, False, False],
    ).head(limit)


def _good_performers(country_summary):
    if country_summary.empty:
        return pd.DataFrame()
    good = country_summary[
        (country_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (
            country_summary["ALL_LOW_ULR"]
            | (
                (country_summary["AVERAGE_ULR"] <= 0.60)
                & (country_summary["MAX_ULR"] < INSIGHT_HIGH_ULR)
            )
        )
    ].copy()
    return good.sort_values(["AVERAGE_ULR", "DISPLAY_PREMIUM"], ascending=[True, False])


def _low_premium_outliers(country_summary, limit=4):
    if country_summary.empty:
        return pd.DataFrame()
    outliers = country_summary[
        (country_summary["DISPLAY_SHARE"] < INSIGHT_MATERIALITY_SHARE)
        & (country_summary["MAX_ULR"] >= INSIGHT_VERY_HIGH_ULR)
    ].copy()
    return outliers.sort_values("MAX_ULR", ascending=False).head(limit)


def _trend_watchlist(lr_df, selected_period, country_summary, limit=2):
    trend_source = _normalised_ulr_frame(_known_country_df(lr_df))
    available_ulrs = [col for col in ULR_COLUMNS if col in trend_source.columns]
    if trend_source.empty or not available_ulrs or PERIOD_DATE_COLUMN not in trend_source.columns:
        return pd.DataFrame()

    selected_date = None
    if selected_period and PERIOD_STR_COLUMN in trend_source.columns:
        selected_dates = trend_source.loc[
            trend_source[PERIOD_STR_COLUMN] == selected_period, PERIOD_DATE_COLUMN
        ].dropna()
        if not selected_dates.empty:
            selected_date = selected_dates.max()
    if selected_date is not None:
        trend_source = trend_source[trend_source[PERIOD_DATE_COLUMN] <= selected_date].copy()

    trend_source["AVERAGE_ULR"] = trend_source[available_ulrs].mean(axis=1, skipna=True)
    rows = []
    for country, group in trend_source.groupby(COUNTRY_COLUMN, dropna=False):
        ordered = group.sort_values(PERIOD_DATE_COLUMN)
        valid = ordered[ordered["AVERAGE_ULR"].notna()]
        if len(valid) < 2:
            continue
        first = valid.iloc[0]
        latest = valid.iloc[-1]
        change = latest["AVERAGE_ULR"] - first["AVERAGE_ULR"]
        if change <= INSIGHT_STABLE_TREND:
            continue
        summary_rows = country_summary[country_summary[COUNTRY_COLUMN] == country]
        if summary_rows.empty:
            continue
        summary = summary_rows.iloc[0]
        rows.append(
            {
                COUNTRY_COLUMN: country,
                "CHANGE": change,
                "DISPLAY_PREMIUM": summary["DISPLAY_PREMIUM"],
                "DISPLAY_SHARE": summary["DISPLAY_SHARE"],
                "AVERAGE_ULR": summary["AVERAGE_ULR"],
                **{col: summary[col] for col in available_ulrs if col in summary.index},
            }
        )

    if not rows:
        return pd.DataFrame()

    trends = pd.DataFrame(rows)
    trends = trends[trends["DISPLAY_SHARE"] < INSIGHT_MATERIALITY_SHARE].copy()
    return trends.sort_values(["CHANGE", "AVERAGE_ULR"], ascending=[False, False]).head(limit)


def _missing_ulr_watchlist(country_summary, limit=10):
    if country_summary.empty or "NULL_ULR_ROW_COUNT_TOTAL" not in country_summary.columns:
        return pd.DataFrame()
    missing = country_summary[country_summary["NULL_ULR_ROW_COUNT_TOTAL"] > 0].copy()
    return missing.sort_values(
        ["NULL_ULR_ROW_COUNT_TOTAL", "DISPLAY_PREMIUM"],
        ascending=[False, False],
    ).head(limit)


def _missing_ulr_lines(country_summary):
    missing = _missing_ulr_watchlist(country_summary)
    if missing.empty:
        return ["- No country has missing ULR rows for the selected period."]

    country_names = ", ".join(missing[COUNTRY_COLUMN].tolist())
    total_missing = missing["NULL_ULR_ROW_COUNT_TOTAL"].sum()
    return [
        f"- Countries affected by missing ULR data: {country_names}.",
        f"- Missing ULR count across those countries is {total_missing:,.0f}, summed across GW, GE, NW, and NE null counts. A source row can be counted more than once if more than one ULR field is missing.",
        "- Treat these as data-quality review items before final underwriting conclusions.",
    ]


def _segment_driver_summary(segment_lr_df, selected_period, watchlist_countries, limit=3):
    if (
        segment_lr_df is None
        or segment_lr_df.empty
        or RESERVING_SEGMENT_COLUMN not in segment_lr_df.columns
        or LR_PREMIUM_COLUMN not in segment_lr_df.columns
    ):
        return pd.DataFrame()

    segment_period = _filter_period(segment_lr_df, selected_period)
    segment_period = _normalised_ulr_frame(_known_country_df(segment_period))
    if segment_period.empty:
        return pd.DataFrame()
    if watchlist_countries:
        segment_period = segment_period[
            segment_period[COUNTRY_COLUMN].isin(watchlist_countries)
        ].copy()

    available_ulrs = [col for col in ULR_COLUMNS if col in segment_period.columns]
    if not available_ulrs:
        return pd.DataFrame()

    rows = []
    group_cols = [COUNTRY_COLUMN, RESERVING_SEGMENT_COLUMN]
    for keys, group in segment_period.groupby(group_cols, dropna=False):
        country, segment = keys
        premium = pd.to_numeric(group[LR_PREMIUM_COLUMN], errors="coerce").fillna(0).sum()
        row = {
            COUNTRY_COLUMN: country,
            RESERVING_SEGMENT_COLUMN: segment,
            LR_PREMIUM_COLUMN: premium,
        }
        for col in available_ulrs:
            row[col] = _weighted_average(group, col, LR_PREMIUM_COLUMN)
        rows.append(row)

    segments = pd.DataFrame(rows)
    if segments.empty:
        return segments
    segments["COUNTRY_PREMIUM"] = segments.groupby(COUNTRY_COLUMN)[LR_PREMIUM_COLUMN].transform("sum")
    segments["SEGMENT_SHARE"] = np.where(
        segments["COUNTRY_PREMIUM"] > 0,
        segments[LR_PREMIUM_COLUMN] / segments["COUNTRY_PREMIUM"],
        np.nan,
    )
    segments["MAX_ULR"] = segments[available_ulrs].max(axis=1, skipna=True)
    segments["DRIVER_SCORE"] = segments["SEGMENT_SHARE"].fillna(0) * segments["MAX_ULR"].fillna(0)
    segments = segments.sort_values(
        [COUNTRY_COLUMN, "DRIVER_SCORE", "MAX_ULR"],
        ascending=[True, False, False],
    )
    return segments.groupby(COUNTRY_COLUMN, as_index=False).head(1).head(limit)


def _country_insight_text(
    premium_df,
    lr_df,
    selected_period,
    selected_reserving_segment=None,
    segment_lr_df=None,
):
    period = selected_period or _latest_period(premium_df)
    period_premium_df = _filter_period(premium_df, period)
    period_lr_df = _filter_period(lr_df, period)

    if period_premium_df.empty:
        return "Country insights are not available for the selected accounting period."

    period_display = (
        period_premium_df[PERIOD_LABEL_COLUMN].iloc[0]
        if PERIOD_LABEL_COLUMN in period_premium_df.columns
        else period
    )

    total_premium = period_premium_df[PREMIUM_COLUMN].sum()
    premium_totals = _known_country_premium_totals(period_premium_df)
    known_premium = premium_totals[PREMIUM_COLUMN].sum() if not premium_totals.empty else 0
    unknown_premium = total_premium - known_premium
    unknown_share = unknown_premium / total_premium if total_premium > 0 else 0
    country_summary = _country_lr_summary(period_lr_df, premium_totals)

    top_two = premium_totals.head(2)
    top_two_share = top_two["PREMIUM_SHARE"].sum() if not top_two.empty else 0
    top_five_share = premium_totals.head(5)["PREMIUM_SHARE"].sum() if not premium_totals.empty else 0
    segment_text = selected_reserving_segment or "All reserving segments"

    if len(top_two) >= 2:
        first = top_two.iloc[0]
        second = top_two.iloc[1]
        concentration_lines = [
            f"- Known-country premium for {period_display}: {format_premium(known_premium)}.",
            f"- {first[COUNTRY_COLUMN]} is largest: {format_premium(first[PREMIUM_COLUMN])}, {_format_share(first['PREMIUM_SHARE'])} of known-country premium.",
            f"- {second[COUNTRY_COLUMN]} is second: {format_premium(second[PREMIUM_COLUMN])}, {_format_share(second['PREMIUM_SHARE'])}.",
            f"- Together, {first[COUNTRY_COLUMN]} + {second[COUNTRY_COLUMN]} make up {_format_share(top_two_share)} of known-country premium.",
            "- This means the portfolio is highly influenced by the largest countries.",
        ]
    else:
        concentration_lines = [
            f"- Known-country premium for {period_display}: {format_premium(known_premium)}.",
            "- Country concentration cannot be calculated for this period.",
        ]

    largest_country_lines = []
    for country in top_two[COUNTRY_COLUMN].tolist():
        largest_country_lines.append(f"- {_country_detail(country, country_summary)}")
    if largest_country_lines:
        largest_country_lines.append(
            "- These are important because of size, but the main review list is driven by material premium plus elevated ULR."
        )
    else:
        largest_country_lines.append("- Largest-country ULR detail is not available.")

    watchlist = _material_watchlist(country_summary)
    if not watchlist.empty:
        watchlist_lines = [
            "- These countries have enough premium to matter and at least one high ULR measure."
        ]
        for _, row in watchlist.iterrows():
            watchlist_lines.append(
                f"- **{row[COUNTRY_COLUMN]}**: premium {format_premium(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}. "
                f"{_high_ulr_concern(row)}"
            )
        watchlist_names = ", ".join(watchlist[COUNTRY_COLUMN].tolist())
        watchlist_lines.append(
            f"- Conclusion: {watchlist_names} are the most useful country-level review list."
        )
    else:
        watchlist_lines = ["- No material country has a high ULR for this period."]

    good = _good_performers(country_summary)
    if not good.empty:
        strongest = good.iloc[0]
        strongest_lines = [
            f"- **{strongest[COUNTRY_COLUMN]}** is the clearest high-premium + low-ULR country: "
            f"premium {format_premium(strongest['DISPLAY_PREMIUM'])}, "
            f"{_format_share(strongest['DISPLAY_SHARE'])} share; {_ulr_text(strongest)}. "
            f"Average ULR: {_format_average_ulr(strongest)}."
        ]
        other_good = good.iloc[1:3]
        other_good_lines = [
            f"- **{row[COUNTRY_COLUMN]}**: premium {format_premium(row['DISPLAY_PREMIUM'])} "
            f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}."
            for _, row in other_good.iterrows()
        ]
        if not other_good_lines:
            other_good_lines = ["- No other material good-performing countries are available."]
    else:
        strongest_lines = ["- No material country is clearly low across the available ULR views."]
        other_good_lines = ["- No other material good-performing countries are available."]

    outliers = _low_premium_outliers(country_summary)
    if not outliers.empty:
        outlier_lines = [
            "- These countries show very high ULR, but premium is tiny, so monitor rather than prioritise above material countries."
        ]
        for _, row in outliers.iterrows():
            outlier_lines.append(
                f"- **{row[COUNTRY_COLUMN]}**: premium {format_premium(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}."
            )
    else:
        outlier_lines = ["- No low-premium country has very high ULR for this period."]

    watchlist_countries = watchlist[COUNTRY_COLUMN].tolist() if not watchlist.empty else []
    segment_drivers = _segment_driver_summary(
        segment_lr_df, period, watchlist_countries
    )
    if not segment_drivers.empty:
        segment_lines = [
            "- The issue is not always the whole country; the driver is often a specific reserving segment."
        ]
        for _, row in segment_drivers.iterrows():
            segment_lines.append(
                f"- **{row[COUNTRY_COLUMN]} - {row[RESERVING_SEGMENT_COLUMN]}**: "
                f"segment premium {format_premium(row[LR_PREMIUM_COLUMN])}, "
                f"{_format_share(row['SEGMENT_SHARE'])} of country premium; "
                f"{_ulr_text(row)}."
            )
    else:
        segment_lines = ["- Segment driver detail is not available for the current filters."]

    trends = _trend_watchlist(lr_df, period, country_summary)
    if not trends.empty:
        trend_lines = [
            "- These countries are worsening, but current premium share is still small."
        ]
        for _, row in trends.iterrows():
            trend_lines.append(
                f"- **{row[COUNTRY_COLUMN]}**: premium {format_premium(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}. "
                f"Average ULR: {_format_average_ulr(row)}."
            )
    else:
        trend_lines = ["- No small-country worsening trend stands out for this period."]

    missing_ulr_lines = _missing_ulr_lines(country_summary)

    sections = [
        "### Country Insights - Clean Business Takeaways",
        f"**Period:** {period_display}  \n**Reserving segment:** {segment_text}",
        "**1. Premium is concentrated in the largest countries**",
        *concentration_lines,
        (
            f"- Total portfolio premium is {format_premium(total_premium)} including missing-country records; "
            f"unknown-country premium is {format_premium(unknown_premium)} ({_format_share(unknown_share)} of total)."
        ),
        f"- Top five known-country share is {_format_share(top_five_share)}.",
        "**2. Largest countries are large, but not necessarily the main ULR concern**",
        *largest_country_lines,
        "**3. Main material watchlist countries**",
        *watchlist_lines,
        "**4. Strongest performer**",
        *strongest_lines,
        "**5. Other good-performing material countries**",
        *other_good_lines,
        "**6. High ULR outliers are mostly low-premium countries**",
        *outlier_lines,
        "**7. Segment drilldown shows where action is needed**",
        *segment_lines,
        "**8. Trend watchlist countries are mostly small**",
        *trend_lines,
        "**9. Countries affected by missing ULR data**",
        *missing_ulr_lines,
    ]
    return _insight_markdown("\n\n".join(sections))
