import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


CURRENCY_PREMIUM_DATASET = "CURRENCY_PREMIUM_BY_PERIOD"
CURRENCY_LR_DATASET = "CURRENCY_PREMIUM_LR_ANALYSIS"

CURRENCY_COLUMN = "CURRENCY"
RESERVING_SEGMENT_COLUMN = "RESERVING_SEGMENT"
PERIOD_COLUMN = "ACCOUNTING_PERIOD"
PERIOD_STR_COLUMN = "ACCOUNTING_PERIOD_STR"
PERIOD_DATE_COLUMN = "ACCOUNTING_PERIOD_DATE"
PERIOD_LABEL_COLUMN = "ACCOUNTING_PERIOD_LABEL"
PREMIUM_COLUMN = "PREMIUM_USD"
LR_PREMIUM_COLUMN = "TOTAL_PREMIUM"
POLICY_COUNT_COLUMN = "POLICY_COUNT"
ROW_COUNT_COLUMN = "ROW_COUNT"
POLICY_REF_COLUMN = "POLICY_REF"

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

INSIGHT_MATERIALITY_SHARE = 0.01
INSIGHT_HIGH_ULR = 0.70
INSIGHT_MONITOR_ULR = 0.60
INSIGHT_LOW_ULR = 0.60
INSIGHT_LOW_PREMIUM_SHARE = 0.005
INSIGHT_TREND_CHANGE = 0.05

PREMIUM_DATASET_COLUMNS = [
    PERIOD_COLUMN,
    CURRENCY_COLUMN,
    RESERVING_SEGMENT_COLUMN,
    PREMIUM_COLUMN,
    "GROSS_WRITTEN_PREMIUM_ITD_BC",
    "GROSS_WRITTEN_PREMIUM",
    "TOTAL_PREMIUM",
    POLICY_COUNT_COLUMN,
    ROW_COUNT_COLUMN,
    POLICY_REF_COLUMN,
]

LR_DATASET_COLUMNS = [
    PERIOD_COLUMN,
    CURRENCY_COLUMN,
    RESERVING_SEGMENT_COLUMN,
    LR_PREMIUM_COLUMN,
    "GROSS_WRITTEN_PREMIUM",
    "GROSS_WRITTEN_PREMIUM_ITD_BC",
    POLICY_COUNT_COLUMN,
    ROW_COUNT_COLUMN,
    POLICY_REF_COLUMN,
] + ULR_COLUMNS


def _cache_data_decorator(func):
    cache_data = getattr(st, "cache_data", None)
    if cache_data is None:
        return func
    return cache_data(show_spinner=False, ttl=3600)(func)


@_cache_data_decorator
def load_dataiku_dataset(dataset_name, columns=None):
    """Read a Dataiku dataset and standardise column names."""
    try:
        import dataiku

        ds = dataiku.Dataset(dataset_name)
        selected_columns = _available_dataset_columns(ds, columns)
        if selected_columns:
            try:
                df = ds.get_dataframe(columns=selected_columns)
            except TypeError:
                df = ds.get_dataframe()
        else:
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

    cleaned = _uppercase_columns(df)
    if PERIOD_COLUMN not in cleaned.columns:
        st.error(f"Missing required column: {PERIOD_COLUMN}")
        return cleaned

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


def clean_currency(value):
    """Clean currency codes while preserving meaningful values."""
    if pd.isna(value):
        return "Unknown"

    text = str(value).strip()
    if text == "" or text.upper() in {"NAN", "NONE", "NULL", "MISSING"}:
        return "Unknown"
    return text.upper()


def get_premium_column(df):
    """Return the best available premium column for currency premium analysis."""
    for col in [
        "PREMIUM_USD",
        "GROSS_WRITTEN_PREMIUM_ITD_BC",
        "GROSS_WRITTEN_PREMIUM",
        "TOTAL_PREMIUM",
    ]:
        if col in df.columns:
            return col

    st.error(
        "Currency premium dataset is missing a premium column. Expected one of: "
        "PREMIUM_USD, GROSS_WRITTEN_PREMIUM_ITD_BC, GROSS_WRITTEN_PREMIUM, "
        "TOTAL_PREMIUM."
    )
    return None


def prepare_currency_premium_data(df):
    """Clean and aggregate currency premium data for ranking and trend charts."""
    if df.empty:
        return df.copy()

    cleaned = clean_accounting_period(_uppercase_columns(df))
    premium_source = get_premium_column(cleaned)
    if not premium_source:
        return pd.DataFrame()

    missing = _missing_columns(
        cleaned,
        [CURRENCY_COLUMN, PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, premium_source],
    )
    if missing:
        st.error(
            "Currency premium dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    cleaned[CURRENCY_COLUMN] = cleaned[CURRENCY_COLUMN].apply(clean_currency)
    _normalise_reserving_segment_column(cleaned)
    cleaned[PREMIUM_COLUMN] = pd.to_numeric(cleaned[premium_source], errors="coerce")
    cleaned = cleaned.dropna(
        subset=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, CURRENCY_COLUMN, PREMIUM_COLUMN]
    )
    cleaned = cleaned[
        (cleaned[CURRENCY_COLUMN].astype("string").str.strip() != "")
        & (cleaned[PREMIUM_COLUMN] > 0)
    ].copy()
    if cleaned.empty:
        return cleaned

    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        CURRENCY_COLUMN,
    ]
    if RESERVING_SEGMENT_COLUMN in cleaned.columns:
        group_columns.append(RESERVING_SEGMENT_COLUMN)
    agg_spec = {PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum")}

    if POLICY_COUNT_COLUMN in cleaned.columns:
        cleaned[POLICY_COUNT_COLUMN] = pd.to_numeric(
            cleaned[POLICY_COUNT_COLUMN], errors="coerce"
        ).fillna(0)
        agg_spec[POLICY_COUNT_COLUMN] = (POLICY_COUNT_COLUMN, "sum")
    elif POLICY_REF_COLUMN in cleaned.columns:
        agg_spec[POLICY_COUNT_COLUMN] = (POLICY_REF_COLUMN, "nunique")
    else:
        cleaned[POLICY_COUNT_COLUMN] = 0
        agg_spec[POLICY_COUNT_COLUMN] = (POLICY_COUNT_COLUMN, "sum")

    if ROW_COUNT_COLUMN in cleaned.columns:
        cleaned[ROW_COUNT_COLUMN] = pd.to_numeric(
            cleaned[ROW_COUNT_COLUMN], errors="coerce"
        ).fillna(0)
        agg_spec[ROW_COUNT_COLUMN] = (ROW_COUNT_COLUMN, "sum")
    else:
        cleaned[ROW_COUNT_COLUMN] = 1
        agg_spec[ROW_COUNT_COLUMN] = (ROW_COUNT_COLUMN, "sum")

    return (
        cleaned.groupby(group_columns, dropna=False, as_index=False)
        .agg(**agg_spec)
        .sort_values([PERIOD_DATE_COLUMN, PREMIUM_COLUMN], ascending=[True, False])
    )


def prepare_currency_lr_data(df):
    """Clean LR data and recalculate weighted ULRs after currency grouping."""
    if df.empty:
        return df.copy()

    cleaned = clean_accounting_period(_uppercase_columns(df))
    premium_source = _get_lr_premium_column(cleaned)
    if not premium_source:
        return pd.DataFrame()

    missing = _missing_columns(
        cleaned,
        [CURRENCY_COLUMN, PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, premium_source],
    )
    if missing:
        st.error(
            "Currency loss ratio dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    available_ulrs = [col for col in ULR_COLUMNS if col in cleaned.columns]
    if not available_ulrs:
        st.error(
            "Currency loss ratio dataset does not contain any expected weighted ULR columns."
        )
        return pd.DataFrame()

    cleaned[CURRENCY_COLUMN] = cleaned[CURRENCY_COLUMN].apply(clean_currency)
    _normalise_reserving_segment_column(cleaned)
    cleaned[LR_PREMIUM_COLUMN] = pd.to_numeric(cleaned[premium_source], errors="coerce")
    for col in available_ulrs:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna(
        subset=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, CURRENCY_COLUMN, LR_PREMIUM_COLUMN]
    )
    cleaned = cleaned[
        (cleaned[CURRENCY_COLUMN].astype("string").str.strip() != "")
        & (cleaned[LR_PREMIUM_COLUMN] > 0)
    ].copy()
    if cleaned.empty:
        return cleaned

    group_columns = [
        CURRENCY_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
    ]
    if RESERVING_SEGMENT_COLUMN in cleaned.columns:
        group_columns.append(RESERVING_SEGMENT_COLUMN)
    agg_spec = {LR_PREMIUM_COLUMN: (LR_PREMIUM_COLUMN, "sum")}

    if POLICY_COUNT_COLUMN in cleaned.columns:
        cleaned[POLICY_COUNT_COLUMN] = pd.to_numeric(
            cleaned[POLICY_COUNT_COLUMN], errors="coerce"
        ).fillna(0)
        agg_spec[POLICY_COUNT_COLUMN] = (POLICY_COUNT_COLUMN, "sum")
    elif POLICY_REF_COLUMN in cleaned.columns:
        agg_spec[POLICY_COUNT_COLUMN] = (POLICY_REF_COLUMN, "nunique")

    if ROW_COUNT_COLUMN in cleaned.columns:
        cleaned[ROW_COUNT_COLUMN] = pd.to_numeric(
            cleaned[ROW_COUNT_COLUMN], errors="coerce"
        ).fillna(0)
        agg_spec[ROW_COUNT_COLUMN] = (ROW_COUNT_COLUMN, "sum")

    grouped = (
        cleaned.groupby(group_columns, dropna=False, as_index=False)
        .agg(**agg_spec)
        .copy()
    )

    for col in available_ulrs:
        valid = cleaned[cleaned[col].notna() & (cleaned[LR_PREMIUM_COLUMN] > 0)].copy()
        if valid.empty:
            grouped[col] = np.nan
            continue

        valid[f"{col}_NUMERATOR"] = valid[LR_PREMIUM_COLUMN] * valid[col]
        ulr_grouped = (
            valid.groupby(group_columns, dropna=False, as_index=False)
            .agg(
                ULR_NUMERATOR=(f"{col}_NUMERATOR", "sum"),
                ULR_DENOMINATOR=(LR_PREMIUM_COLUMN, "sum"),
            )
            .copy()
        )
        ulr_grouped[col] = ulr_grouped["ULR_NUMERATOR"] / ulr_grouped["ULR_DENOMINATOR"]
        grouped = grouped.merge(
            ulr_grouped[group_columns + [col]],
            on=group_columns,
            how="left",
        )

    for col in ULR_COLUMNS:
        if col not in grouped.columns:
            grouped[col] = np.nan

    return grouped.sort_values(
        [PERIOD_DATE_COLUMN, LR_PREMIUM_COLUMN], ascending=[True, False]
    )


def create_currency_kpis(premium_df, lr_df, selected_period=None):
    """Render KPI cards for the selected or latest accounting period."""
    period = selected_period or _latest_period(premium_df)
    premium_period_df = _filter_period(premium_df, period)
    lr_period_df = _filter_period(lr_df, period)

    total_premium = (
        premium_period_df[PREMIUM_COLUMN].sum() if not premium_period_df.empty else 0
    )
    currency_count = (
        premium_period_df[CURRENCY_COLUMN].nunique()
        if not premium_period_df.empty
        else 0
    )

    top_currency = "N/A"
    if not premium_period_df.empty:
        top_row = (
            premium_period_df.groupby(CURRENCY_COLUMN, as_index=False)[PREMIUM_COLUMN]
            .sum()
            .sort_values(PREMIUM_COLUMN, ascending=False)
            .iloc[0]
        )
        top_currency = top_row[CURRENCY_COLUMN]

    highest_ulr_currency = "N/A"
    highest_ulr_value = None
    if (
        not lr_period_df.empty
        and "WEIGHTED_GW_ULR" in lr_period_df.columns
        and LR_PREMIUM_COLUMN in lr_period_df.columns
    ):
        ulr_rows = lr_period_df[
            (lr_period_df[LR_PREMIUM_COLUMN] > 0)
            & lr_period_df["WEIGHTED_GW_ULR"].notna()
        ].copy()
        if not ulr_rows.empty:
            ulr_rows["WEIGHTED_GW_ULR_NORMALISED"] = _normalise_ulr_series(
                ulr_rows["WEIGHTED_GW_ULR"]
            )
            highest_row = ulr_rows.sort_values(
                "WEIGHTED_GW_ULR_NORMALISED", ascending=False
            ).iloc[0]
            highest_ulr_currency = highest_row[CURRENCY_COLUMN]
            highest_ulr_value = highest_row["WEIGHTED_GW_ULR_NORMALISED"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Premium", format_currency(total_premium))
    col2.metric("Number of Currencies", f"{currency_count:,}")
    col3.metric("Top Currency by Premium", top_currency)
    col4.metric(
        "Highest Weighted GW ULR Currency",
        highest_ulr_currency,
        delta=format_ulr(highest_ulr_value) if highest_ulr_value is not None else None,
    )


def plot_currency_ranking_bar(premium_df, top_n, initial_period=None):
    """Create an animated horizontal premium ranking chart by accounting period."""
    if premium_df.empty:
        return None

    currencies = _top_currencies(premium_df, PREMIUM_COLUMN, top_n)
    if not currencies:
        st.warning("No currency premium ranking data is available.")
        return None

    df = premium_df[premium_df[CURRENCY_COLUMN].isin(currencies)].copy()
    df_period = _aggregate_currency_period_metrics(df)
    if df_period.empty:
        st.warning("No currency premium ranking data is available.")
        return None

    periods = _period_lookup_frame(df_period)
    display_n = len(currencies)
    full_grid = (
        periods.assign(KEY=1)
        .merge(pd.DataFrame({CURRENCY_COLUMN: currencies, "KEY": 1}), on="KEY")
        .drop(columns="KEY")
    )

    df_full = full_grid.merge(
        df_period,
        on=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PERIOD_LABEL_COLUMN,
            CURRENCY_COLUMN,
        ],
        how="left",
    )
    for col in [PREMIUM_COLUMN, POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        df_full[col] = df_full[col].fillna(0)

    df_full["RANK"] = df_full.groupby(PERIOD_STR_COLUMN)[PREMIUM_COLUMN].rank(
        method="first", ascending=False
    )
    df_full["Y_POS"] = display_n + 1 - df_full["RANK"]
    df_full = df_full[df_full["RANK"] <= display_n].copy()

    period_list = periods[PERIOD_STR_COLUMN].tolist()
    if not period_list:
        return None

    date_lookup = dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))
    frames_data = _build_interpolated_currency_bar_frames(
        df_full,
        period_list,
        date_lookup,
        currencies,
        steps_between_periods=12,
    )
    race_df = pd.concat(frames_data, ignore_index=True)
    race_df = race_df[
        (race_df["Y_POS"] > 0) & (race_df[PREMIUM_COLUMN] > 0)
    ].copy()
    if race_df.empty:
        st.warning("No currency premium ranking data is available.")
        return None

    currency_colors = _currency_color_map(currencies)
    max_x = max(race_df[PREMIUM_COLUMN].max() * 1.35, 1)
    tick_vals = _premium_tick_values(max_x)
    tick_text = ["0" if value == 0 else format_currency(value) for value in tick_vals]
    frame_ids = race_df["FRAME_ID"].drop_duplicates().tolist()
    period_frame_map = {period: f"{period}_00" for period in period_list}

    initial_frame = period_frame_map.get(initial_period, frame_ids[0])
    initial_df = race_df[race_df["FRAME_ID"] == initial_frame].sort_values("Y_POS")
    fig = go.Figure()
    fig.add_trace(_currency_bar_race_trace(initial_df, currency_colors))

    frames = []
    for frame_id in frame_ids:
        temp = race_df[race_df["FRAME_ID"] == frame_id].sort_values("Y_POS")
        period_label = temp[PERIOD_LABEL_COLUMN].iloc[0]
        frames.append(
            go.Frame(
                name=frame_id,
                data=[_currency_bar_race_trace(temp, currency_colors)],
                layout=go.Layout(
                    annotations=[_period_watermark(period_label, x=0.84, y=0.13, size=72)],
                    title_text=(
                        "Currency Premium Ranking Over Time"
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
        title=f"Currency Premium Ranking Over Time - {initial_period_label}",
        template="plotly_white",
        autosize=True,
        height=650,
        font=dict(color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=80, r=80, t=95, b=125),
        xaxis=dict(
            title=dict(text="Premium USD", font=dict(size=16, color="#111827")),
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
            range=[0.3, display_n + 0.8],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
        ),
        annotations=[_period_watermark(initial_period_label, x=0.84, y=0.13, size=72)],
        updatemenus=[_animation_buttons(frame_ids, y=-0.13, frame_duration=150)],
        sliders=[_period_slider(slider_steps, _active_period_index(period_list, initial_period))],
        showlegend=False,
    )
    return fig


def plot_currency_premium_trend(premium_df, top_n, selected_period=None):
    """Create the Top N currency premium trend chart."""
    if premium_df.empty:
        return None

    currencies = _top_currencies(premium_df, PREMIUM_COLUMN, top_n)
    trend_df = premium_df[premium_df[CURRENCY_COLUMN].isin(currencies)].copy()
    trend_df = trend_df.sort_values([PERIOD_DATE_COLUMN, CURRENCY_COLUMN])
    if trend_df.empty:
        st.warning("No premium trend data is available for the selected Top N currencies.")
        return None

    periods = _period_lookup_frame(trend_df)
    period_list = periods[PERIOD_STR_COLUMN].tolist()
    selected_period = selected_period if selected_period in period_list else None
    selected_date = None
    if selected_period:
        date_lookup = dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))
        selected_date = date_lookup[selected_period]
        visible_trend_df = trend_df[trend_df[PERIOD_DATE_COLUMN] <= selected_date].copy()
    else:
        visible_trend_df = trend_df
    min_y = max(trend_df[PREMIUM_COLUMN].min(), 1)
    max_y = max(trend_df[PREMIUM_COLUMN].max(), 1)
    y_tick_vals = [
        1_000,
        5_000,
        10_000,
        25_000,
        50_000,
        100_000,
        250_000,
        500_000,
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
        5_000_000_000,
        10_000_000_000,
        25_000_000_000,
        50_000_000_000,
        100_000_000_000,
        250_000_000_000,
        500_000_000_000,
    ]
    y_tick_vals = [
        value for value in y_tick_vals if min_y * 0.5 <= value <= max_y * 1.3
    ]
    if not y_tick_vals:
        y_tick_vals = _premium_tick_values(max_y * 1.25)[1:]

    currency_colors = _currency_color_map(currencies)
    fig = go.Figure()
    for currency in currencies:
        temp = visible_trend_df[visible_trend_df[CURRENCY_COLUMN] == currency].copy()
        fig.add_trace(_premium_line_trace(temp, currency, currency_colors))

    title_period = (
        f" - {pd.to_datetime(selected_date).strftime('%b %Y')}"
        if selected_date is not None
        else ""
    )
    fig.update_layout(
        title=f"Currency Premium Trend Over Time{title_period}",
        template="plotly_white",
        autosize=True,
        height=600,
        font=dict(color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=110, r=180, t=90, b=80),
        xaxis=dict(
            title=dict(text="Accounting Period", font=dict(size=16, color="#111827")),
            range=[trend_df[PERIOD_DATE_COLUMN].min(), trend_df[PERIOD_DATE_COLUMN].max()],
            tickmode="array",
            tickvals=periods[PERIOD_DATE_COLUMN],
            ticktext=[
                pd.to_datetime(date_value).strftime("%b %Y")
                for date_value in periods[PERIOD_DATE_COLUMN]
            ],
            showgrid=True,
            gridcolor="#e5e7eb",
            gridwidth=1,
            tickfont=dict(size=13, color="#111827"),
        ),
        yaxis=dict(
            title=dict(text="Premium USD", font=dict(size=16, color="#111827")),
            type="log",
            range=[np.log10(max(min_y * 0.8, 1)), np.log10(max_y * 1.25)],
            tickmode="array",
            tickvals=y_tick_vals,
            ticktext=[format_currency(value) for value in y_tick_vals],
            showgrid=True,
            gridcolor="#e5e7eb",
            gridwidth=1,
            tickfont=dict(size=14, color="#111827"),
        ),
        legend=dict(
            title=dict(text="Currency", font=dict(size=14, color="#111827")),
            x=1.02,
            y=1,
            font=dict(size=13, color="#111827"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#e5e7eb",
            borderwidth=1,
        ),
    )
    return fig


def plot_currency_lr_faceted_bubble(lr_df, top_n, selected_ulr_types):
    """Create one combined faceted bubble chart for selected weighted ULR types."""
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

    currencies = _top_currencies(lr_df, LR_PREMIUM_COLUMN, top_n)
    chart_df = lr_df[lr_df[CURRENCY_COLUMN].isin(currencies)].copy()
    if chart_df.empty:
        st.warning("No currency loss ratio data is available for the selected filters.")
        return None

    id_vars = [
        CURRENCY_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_LABEL_COLUMN,
        PERIOD_DATE_COLUMN,
        LR_PREMIUM_COLUMN,
    ]
    long_df = chart_df.melt(
        id_vars=id_vars,
        value_vars=selected_ulr_columns,
        var_name="ULR_TYPE",
        value_name="WEIGHTED_ULR",
    )
    long_df["ULR_TYPE"] = long_df["ULR_TYPE"].map(ULR_LABELS).fillna(long_df["ULR_TYPE"])
    long_df = long_df.dropna(subset=["WEIGHTED_ULR"])
    if long_df.empty:
        st.warning("No loss ratio data is available for the selected ULR filters.")
        return None

    long_df["WEIGHTED_ULR"] = _normalise_ulr_series(long_df["WEIGHTED_ULR"])
    long_df["ULR_DISPLAY"] = long_df["WEIGHTED_ULR"].map(format_ulr)
    long_df["PREMIUM_DISPLAY"] = long_df[LR_PREMIUM_COLUMN].map(format_currency)
    long_df, period_order = _add_ordered_animation_period(long_df)

    lr_type_order = [label for label in ULR_LABELS.values() if label in selected_labels]
    currency_order = (
        chart_df.groupby(CURRENCY_COLUMN)[LR_PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=False)
        .index
        .tolist()
    )

    fig = px.scatter(
        long_df,
        x="WEIGHTED_ULR",
        y=CURRENCY_COLUMN,
        size=LR_PREMIUM_COLUMN,
        color=LR_PREMIUM_COLUMN,
        facet_col="ULR_TYPE",
        facet_col_wrap=2,
        animation_frame=PERIOD_STR_COLUMN,
        animation_group=CURRENCY_COLUMN,
        size_max=52,
        color_continuous_scale="Viridis",
        hover_name=CURRENCY_COLUMN,
        hover_data={
            CURRENCY_COLUMN: True,
            PERIOD_LABEL_COLUMN: True,
            "ULR_TYPE": True,
            "ULR_DISPLAY": True,
            "PREMIUM_DISPLAY": True,
            "WEIGHTED_ULR": False,
            LR_PREMIUM_COLUMN: False,
            "ANIMATION_PERIOD": False,
        },
        category_orders={
            CURRENCY_COLUMN: currency_order,
            "ULR_TYPE": lr_type_order,
            PERIOD_STR_COLUMN: sorted(long_df[PERIOD_STR_COLUMN].unique()),
            "ANIMATION_PERIOD": period_order,
        },
        title="Currency Premium Analysis by All Four Weighted Loss Ratios Over Time",
    )
    fig.update_layout(
        template="plotly_white",
        height=850,
        xaxis_title="Weighted ULR",
        yaxis_title="Currency",
        coloraxis_colorbar_title="Premium",
        font=dict(size=14, color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=160, r=80, t=95, b=90),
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
            tickfont=dict(size=12, color="#111827"),
            gridcolor="#e5e7eb",
            zerolinecolor="#d1d5db",
            categoryorder="array",
            categoryarray=currency_order,
            automargin=True,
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
    if fig.layout.sliders:
        fig.layout.sliders[0].currentvalue = {
            "prefix": "Accounting Period: ",
            "font": {"size": 15, "color": "#1f2937"},
        }
        fig.layout.sliders[0].pad = {"t": 60}
    return fig


def render_currency_page():
    _apply_page_style()

    st.title("Currency Analysis")
    st.caption(
        "Monitor currency-level premium movement and weighted loss ratio behaviour over accounting periods."
    )

    st.sidebar.header("Currency Filters")
    top_n = st.sidebar.slider("Top N currencies", min_value=5, max_value=25, value=10)

    with st.spinner("Loading currency datasets..."):
        premium_df = prepare_currency_premium_data(
            load_dataiku_dataset(
                CURRENCY_PREMIUM_DATASET,
                columns=tuple(PREMIUM_DATASET_COLUMNS),
            )
        )
        lr_df = prepare_currency_lr_data(
            load_dataiku_dataset(CURRENCY_LR_DATASET, columns=tuple(LR_DATASET_COLUMNS))
        )

    if premium_df.empty and lr_df.empty:
        st.stop()

    reserving_segment_options = _reserving_segment_options(premium_df)
    if not reserving_segment_options:
        reserving_segment_options = _reserving_segment_options(lr_df)
    selected_reserving_segment = None
    if reserving_segment_options:
        selected_reserving_segment = st.sidebar.selectbox(
            "Reserving segment",
            options=["All reserving segments", *reserving_segment_options],
            index=0,
            key="currency_reserving_segment",
        )
        if selected_reserving_segment == "All reserving segments":
            selected_reserving_segment = None

    filtered_premium_df = _filter_reserving_segment(
        premium_df, selected_reserving_segment
    )
    filtered_lr_df = _filter_reserving_segment(lr_df, selected_reserving_segment)
    aggregated_premium_df = _aggregate_currency_period_metrics(filtered_premium_df)
    aggregated_lr_df = _aggregate_currency_lr_period_metrics(filtered_lr_df)

    period_options = _period_options(aggregated_premium_df, aggregated_lr_df)
    latest_period = period_options[-1][0] if period_options else None
    period_labels = {period: label for period, label in period_options}

    selected_period = latest_period
    if period_options:
        selected_period = st.sidebar.selectbox(
            "Accounting period",
            options=[period for period, _ in period_options],
            index=len(period_options) - 1,
            format_func=lambda period: period_labels.get(period, period),
        )

    available_ulr_labels = [
        ULR_LABELS[col] for col in ULR_COLUMNS if col in lr_df.columns
    ]
    selected_ulr_types = st.sidebar.multiselect(
        "ULR types for bubble chart",
        options=available_ulr_labels,
        default=available_ulr_labels,
    )

    with st.container():
        st.subheader("Currency Loss Ratio Diagnostic")
        lr_fig = plot_currency_lr_faceted_bubble(
            aggregated_lr_df, top_n, selected_ulr_types
        )
        if lr_fig:
            st.plotly_chart(lr_fig, use_container_width=True)
        st.caption(
            "Shows whether high-premium currencies also have high or low weighted loss ratios."
        )

    with st.container():
        st.subheader("Currency Insights")
        st.info(
            _currency_insight_text(
                aggregated_premium_df,
                aggregated_lr_df,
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


def format_currency(value):
    if pd.isna(value):
        return "N/A"
    value = float(value)
    abs_value = abs(value)
    if abs_value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}bn"
    if abs_value >= 1_000_000:
        return f"${value / 1_000_000:.0f}m"
    return f"${value:,.0f}"


def format_ulr(value):
    if value is None or pd.isna(value):
        return "N/A"
    value = _normalise_ulr_value(value)
    return f"{value * 100:.1f}%"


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


def _uppercase_columns(df):
    cleaned = df.copy()
    cleaned.columns = [str(col).upper().strip() for col in cleaned.columns]
    if "UNNAMED: 0" in cleaned.columns:
        cleaned = cleaned.drop(columns=["UNNAMED: 0"])
    return cleaned


def _available_dataset_columns(ds, requested_columns):
    if not requested_columns:
        return None

    requested = [str(col).upper().strip() for col in requested_columns]
    try:
        schema_columns = {
            str(col["name"]).upper().strip(): str(col["name"])
            for col in ds.read_schema()
            if "name" in col
        }
    except Exception:
        return requested

    selected = [schema_columns[col] for col in requested if col in schema_columns]
    return selected or None


def _get_lr_premium_column(df):
    for col in [
        "TOTAL_PREMIUM",
        "GROSS_WRITTEN_PREMIUM",
        "GROSS_WRITTEN_PREMIUM_ITD_BC",
    ]:
        if col in df.columns:
            return col

    st.error(
        "Currency loss ratio dataset is missing a premium column. Expected one of: "
        "TOTAL_PREMIUM, GROSS_WRITTEN_PREMIUM, GROSS_WRITTEN_PREMIUM_ITD_BC."
    )
    return None


def _missing_columns(df, required_columns):
    return [col for col in required_columns if col not in df.columns]


def _normalise_reserving_segment_column(df):
    if RESERVING_SEGMENT_COLUMN not in df.columns:
        return
    df[RESERVING_SEGMENT_COLUMN] = (
        df[RESERVING_SEGMENT_COLUMN].astype("string").str.strip()
    )
    missing_segment = (
        df[RESERVING_SEGMENT_COLUMN]
        .fillna("")
        .str.strip()
        .str.upper()
        .isin(["UNKNOWN", "UNK", "NONE", "NULL", "N/A", "NA", "", "NAN", "<NA>", "MISSING"])
    )
    df.loc[missing_segment, RESERVING_SEGMENT_COLUMN] = "Unknown"


def _top_currencies(df, premium_column, top_n):
    if df.empty or premium_column not in df.columns or CURRENCY_COLUMN not in df.columns:
        return []
    return (
        df.groupby(CURRENCY_COLUMN, as_index=False)[premium_column]
        .sum()
        .sort_values(premium_column, ascending=False)
        .head(top_n)[CURRENCY_COLUMN]
        .tolist()
    )


def _reserving_segment_options(df):
    if df.empty or RESERVING_SEGMENT_COLUMN not in df.columns:
        return []
    return (
        df[RESERVING_SEGMENT_COLUMN]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )


def _filter_reserving_segment(df, reserving_segment):
    if (
        df.empty
        or not reserving_segment
        or RESERVING_SEGMENT_COLUMN not in df.columns
    ):
        return df.copy()
    return df[df[RESERVING_SEGMENT_COLUMN] == reserving_segment].copy()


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


def _aggregate_currency_period_metrics(df):
    if df.empty:
        return df.copy()

    group_columns = [
        CURRENCY_COLUMN,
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
        .sort_values([PERIOD_DATE_COLUMN, PREMIUM_COLUMN], ascending=[True, False])
    )


def _aggregate_currency_lr_period_metrics(df):
    if df.empty:
        return df.copy()

    group_columns = [
        CURRENCY_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
    ]
    available_ulrs = [col for col in ULR_COLUMNS if col in df.columns]
    if not available_ulrs or LR_PREMIUM_COLUMN not in df.columns:
        return df.copy()

    work_df = df.copy()
    work_df[LR_PREMIUM_COLUMN] = pd.to_numeric(
        work_df[LR_PREMIUM_COLUMN], errors="coerce"
    ).fillna(0)
    for count_column in [POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        if count_column in work_df.columns:
            work_df[count_column] = pd.to_numeric(
                work_df[count_column], errors="coerce"
            ).fillna(0)

    aggregations = {LR_PREMIUM_COLUMN: (LR_PREMIUM_COLUMN, "sum")}
    for count_column in [POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        if count_column in work_df.columns:
            aggregations[count_column] = (count_column, "sum")

    grouped = work_df.groupby(group_columns, dropna=False, as_index=False).agg(
        **aggregations
    )

    for col in available_ulrs:
        numeric_ulr = pd.to_numeric(work_df[col], errors="coerce")
        valid = work_df[numeric_ulr.notna() & (work_df[LR_PREMIUM_COLUMN] > 0)].copy()
        if valid.empty:
            grouped[col] = np.nan
            continue

        valid[col] = numeric_ulr.loc[valid.index]
        valid[f"{col}_NUMERATOR"] = valid[LR_PREMIUM_COLUMN] * valid[col]
        ulr_grouped = (
            valid.groupby(group_columns, dropna=False, as_index=False)
            .agg(
                ULR_NUMERATOR=(f"{col}_NUMERATOR", "sum"),
                ULR_DENOMINATOR=(LR_PREMIUM_COLUMN, "sum"),
            )
        )
        ulr_grouped[col] = ulr_grouped["ULR_NUMERATOR"] / ulr_grouped["ULR_DENOMINATOR"]
        grouped = grouped.merge(
            ulr_grouped[group_columns + [col]],
            on=group_columns,
            how="left",
        )

    for col in ULR_COLUMNS:
        if col not in grouped.columns:
            grouped[col] = np.nan

    return grouped.sort_values(
        [PERIOD_DATE_COLUMN, LR_PREMIUM_COLUMN], ascending=[True, False]
    )


def _build_interpolated_currency_bar_frames(
    df_full, period_list, date_lookup, currencies, steps_between_periods
):
    frames_data = []

    for i in range(len(period_list) - 1):
        p1 = period_list[i]
        p2 = period_list[i + 1]

        d1 = df_full[df_full[PERIOD_STR_COLUMN] == p1].set_index(CURRENCY_COLUMN)
        d2 = df_full[df_full[PERIOD_STR_COLUMN] == p2].set_index(CURRENCY_COLUMN)
        d1 = d1.reindex(currencies).fillna(0)
        d2 = d2.reindex(currencies).fillna(0)

        for step in range(steps_between_periods):
            t = step / steps_between_periods
            temp = pd.DataFrame(
                {
                    CURRENCY_COLUMN: currencies,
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
    last_temp = (
        last_temp.set_index(CURRENCY_COLUMN)
        .reindex(currencies)
        .fillna(0)
        .reset_index()
    )
    last_temp["FRAME_ID"] = f"{last_period}_00"
    last_temp[PERIOD_LABEL_COLUMN] = pd.to_datetime(date_lookup[last_period]).strftime(
        "%b %Y"
    )
    frames_data.append(
        last_temp[
            [
                CURRENCY_COLUMN,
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


def _currency_color_map(currencies):
    palette = (
        px.colors.qualitative.Bold
        + px.colors.qualitative.Set3
        + px.colors.qualitative.Pastel
        + px.colors.qualitative.Safe
    )
    return {currency: palette[i % len(palette)] for i, currency in enumerate(currencies)}


def _currency_bar_race_trace(df, currency_colors):
    return go.Bar(
        x=df[PREMIUM_COLUMN],
        y=df["Y_POS"],
        orientation="h",
        marker=dict(
            color=[currency_colors[currency] for currency in df[CURRENCY_COLUMN]],
            line=dict(color="rgba(255,255,255,0.9)", width=1),
        ),
        width=0.78,
        text=[
            f"<b>{currency}</b>  {format_currency(value)}"
            for currency, value in zip(df[CURRENCY_COLUMN], df[PREMIUM_COLUMN])
        ],
        textposition="outside",
        textfont=dict(size=13, color="#12304f"),
        cliponaxis=False,
        customdata=np.stack(
            [
                df[CURRENCY_COLUMN],
                df[POLICY_COUNT_COLUMN],
                df[ROW_COUNT_COLUMN],
                df[PERIOD_LABEL_COLUMN],
            ],
            axis=-1,
        ),
        hovertemplate=(
            "Currency: %{customdata[0]}<br>"
            "Period: %{customdata[3]}<br>"
            "Premium USD: $%{x:,.0f}<br>"
            "Policy Count: %{customdata[1]:,.0f}<br>"
            "Row Count: %{customdata[2]:,.0f}"
            "<extra></extra>"
        ),
    )


def _premium_line_trace(df, currency, currency_colors):
    return go.Scatter(
        x=df[PERIOD_DATE_COLUMN],
        y=df[PREMIUM_COLUMN],
        mode="lines+markers",
        name=currency,
        line=dict(color=currency_colors[currency], width=3),
        marker=dict(size=8, color=currency_colors[currency]),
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
            "Premium USD: $%{customdata[1]:,.0f}<br>"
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


def _premium_tick_values(max_x):
    if not np.isfinite(max_x) or max_x <= 0:
        return np.array([0, 1])

    target_tick_count = 7
    raw_step = max_x / target_tick_count
    magnitude = 10 ** np.floor(np.log10(raw_step))
    step_options = np.array([1, 2, 2.5, 5, 10]) * magnitude
    tick_step = step_options[step_options >= raw_step][0]
    tick_max = np.ceil(max_x / tick_step) * tick_step
    return np.arange(0, tick_max + tick_step, tick_step)


def _normalise_ulr_value(value):
    value = float(value)
    return value / 100 if abs(value) > 3 else value


def _normalise_ulr_series(series):
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.where(numeric.abs() <= 3, numeric / 100)


def _latest_period(df):
    if df.empty or PERIOD_STR_COLUMN not in df.columns:
        return None
    period_df = df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN]].dropna(
        subset=[PERIOD_STR_COLUMN]
    )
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
            period_frames.append(
                df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
            )
    if not period_frames:
        return []

    periods = pd.concat(period_frames, ignore_index=True).dropna(subset=[PERIOD_STR_COLUMN])
    periods = periods.drop_duplicates(subset=[PERIOD_STR_COLUMN])
    periods = periods.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    return list(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_LABEL_COLUMN]))


def _insight_markdown(text):
    return text.replace("$", "\\$")


def _format_share(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.1%}"


def _format_signed_currency(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{format_currency(value)}"


def _format_signed_points(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{value * 100:.1f} pts"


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


def _ulr_text(row):
    parts = []
    for col in ULR_COLUMNS:
        if col in row.index and pd.notna(row[col]):
            parts.append(f"{ULR_SHORT_LABELS[col]}: {format_ulr(row[col])}")
    return ", ".join(parts) if parts else "ULRs not available"


def _ulr_change_text(row):
    parts = []
    for col in ULR_COLUMNS:
        change_col = f"{col}_CHANGE"
        if change_col in row.index and pd.notna(row[change_col]):
            parts.append(
                f"{ULR_SHORT_LABELS[col]} {_format_signed_points(row[change_col])}"
            )
    return ", ".join(parts) if parts else "ULR movement not available"


def _max_ulr_label(row):
    available = {
        col: row[col]
        for col in ULR_COLUMNS
        if col in row.index and pd.notna(row[col])
    }
    if not available:
        return "ULR"
    highest_col = max(available, key=available.get)
    return ULR_LABELS.get(highest_col, highest_col)


def _currency_premium_totals(period_premium_df):
    if period_premium_df.empty:
        return pd.DataFrame(columns=[CURRENCY_COLUMN, PREMIUM_COLUMN, "PREMIUM_SHARE"])

    totals = (
        period_premium_df.groupby(CURRENCY_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)
    )
    total_premium = totals[PREMIUM_COLUMN].sum()
    totals["PREMIUM_SHARE"] = (
        totals[PREMIUM_COLUMN] / total_premium if total_premium > 0 else np.nan
    )
    return totals


def _currency_lr_summary(period_lr_df, premium_totals):
    currency_lr = _normalised_ulr_frame(period_lr_df)
    if (
        currency_lr.empty
        or CURRENCY_COLUMN not in currency_lr.columns
        or LR_PREMIUM_COLUMN not in currency_lr.columns
    ):
        return pd.DataFrame()

    available_ulrs = [col for col in ULR_COLUMNS if col in currency_lr.columns]
    if not available_ulrs:
        return pd.DataFrame()

    rows = []
    for currency, group in currency_lr.groupby(CURRENCY_COLUMN, dropna=False):
        row = {CURRENCY_COLUMN: currency}
        row[LR_PREMIUM_COLUMN] = pd.to_numeric(
            group[LR_PREMIUM_COLUMN], errors="coerce"
        ).fillna(0).sum()
        for col in available_ulrs:
            row[col] = _weighted_average(group, col, LR_PREMIUM_COLUMN)
        rows.append(row)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    if not premium_totals.empty:
        summary = summary.merge(
            premium_totals[[CURRENCY_COLUMN, PREMIUM_COLUMN, "PREMIUM_SHARE"]],
            on=CURRENCY_COLUMN,
            how="left",
        )
    else:
        summary[PREMIUM_COLUMN] = np.nan
        summary["PREMIUM_SHARE"] = np.nan

    lr_total = summary[LR_PREMIUM_COLUMN].sum()
    summary["DISPLAY_PREMIUM"] = summary[PREMIUM_COLUMN].fillna(
        summary[LR_PREMIUM_COLUMN]
    )
    fallback_share = (
        summary["DISPLAY_PREMIUM"] / lr_total if lr_total > 0 else np.nan
    )
    summary["DISPLAY_SHARE"] = summary["PREMIUM_SHARE"].fillna(fallback_share)
    summary["AVERAGE_ULR"] = summary[available_ulrs].mean(axis=1, skipna=True)
    summary["MAX_ULR"] = summary[available_ulrs].max(axis=1, skipna=True)
    summary["ALL_LOW_ULR"] = summary[available_ulrs].apply(
        lambda row: row.dropna().lt(INSIGHT_LOW_ULR).all() and row.notna().any(),
        axis=1,
    )
    return summary


def _currency_detail(currency, currency_summary):
    rows = currency_summary[currency_summary[CURRENCY_COLUMN] == currency]
    if rows.empty:
        return f"**{currency}**: ULR detail not available."

    row = rows.iloc[0]
    return (
        f"**{currency}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
        f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}."
    )


def _material_high_ulr_currencies(currency_summary, limit=4):
    if currency_summary.empty:
        return pd.DataFrame()
    high = currency_summary[
        (currency_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (currency_summary["MAX_ULR"] >= INSIGHT_HIGH_ULR)
    ].copy()
    return high.sort_values(
        ["MAX_ULR", "DISPLAY_PREMIUM"], ascending=[False, False]
    ).head(limit)


def _strong_currency_performers(currency_summary, limit=6):
    if currency_summary.empty:
        return pd.DataFrame()
    strong = currency_summary[
        (currency_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & currency_summary["ALL_LOW_ULR"]
    ].copy()
    return strong.sort_values(
        ["AVERAGE_ULR", "DISPLAY_PREMIUM"], ascending=[True, False]
    ).head(limit)


def _monitor_currencies(currency_summary, limit=4):
    if currency_summary.empty:
        return pd.DataFrame()
    monitor = currency_summary[
        (currency_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (currency_summary["MAX_ULR"] >= INSIGHT_MONITOR_ULR)
        & (currency_summary["MAX_ULR"] < INSIGHT_HIGH_ULR)
    ].copy()
    return monitor.sort_values(
        ["MAX_ULR", "DISPLAY_PREMIUM"], ascending=[False, False]
    ).head(limit)


def _low_premium_high_ulr_currencies(currency_summary, limit=4):
    if currency_summary.empty:
        return pd.DataFrame()
    outliers = currency_summary[
        (currency_summary["DISPLAY_SHARE"] < INSIGHT_LOW_PREMIUM_SHARE)
        & (currency_summary["MAX_ULR"] >= INSIGHT_HIGH_ULR)
    ].copy()
    return outliers.sort_values(
        ["MAX_ULR", "DISPLAY_PREMIUM"], ascending=[False, False]
    ).head(limit)


def _currency_growth_summary(lr_df, selected_period, currency_summary):
    trend_source = _normalised_ulr_frame(lr_df)
    available_ulrs = [col for col in ULR_COLUMNS if col in trend_source.columns]
    if (
        trend_source.empty
        or not selected_period
        or not available_ulrs
        or CURRENCY_COLUMN not in trend_source.columns
        or PERIOD_STR_COLUMN not in trend_source.columns
        or PERIOD_DATE_COLUMN not in trend_source.columns
        or LR_PREMIUM_COLUMN not in trend_source.columns
    ):
        return pd.DataFrame()

    selected_dates = trend_source.loc[
        trend_source[PERIOD_STR_COLUMN] == selected_period, PERIOD_DATE_COLUMN
    ].dropna()
    if not selected_dates.empty:
        trend_source = trend_source[
            trend_source[PERIOD_DATE_COLUMN] <= selected_dates.max()
        ].copy()

    rows = []
    for currency, group in trend_source.groupby(CURRENCY_COLUMN, dropna=False):
        ordered = group.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
        selected_rows = ordered[ordered[PERIOD_STR_COLUMN] == selected_period]
        if selected_rows.empty:
            continue
        first = ordered.iloc[0]
        selected = selected_rows.iloc[-1]
        first_premium = first[LR_PREMIUM_COLUMN]
        selected_premium = selected[LR_PREMIUM_COLUMN]
        selected_ulrs = [
            selected[col] for col in available_ulrs if pd.notna(selected[col])
        ]
        if not selected_ulrs:
            continue

        summary_rows = currency_summary[currency_summary[CURRENCY_COLUMN] == currency]
        if summary_rows.empty:
            display_premium = selected_premium
            display_share = np.nan
            summary_ulrs = {}
        else:
            summary = summary_rows.iloc[0]
            display_premium = summary["DISPLAY_PREMIUM"]
            display_share = summary["DISPLAY_SHARE"]
            summary_ulrs = {
                col: summary[col]
                for col in available_ulrs
                if col in summary.index and pd.notna(summary[col])
            }

        movements = [
            selected[col] - first[col]
            for col in available_ulrs
            if pd.notna(first[col]) and pd.notna(selected[col])
        ]
        ulr_changes = {
            f"{col}_CHANGE": selected[col] - first[col]
            for col in available_ulrs
            if pd.notna(first[col]) and pd.notna(selected[col])
        }
        rows.append(
            {
                CURRENCY_COLUMN: currency,
                "FIRST_PERIOD": first[PERIOD_STR_COLUMN],
                "SELECTED_PERIOD": selected[PERIOD_STR_COLUMN],
                "PREMIUM_CHANGE": selected_premium - first_premium,
                "PREMIUM_GROWTH": (
                    (selected_premium - first_premium) / first_premium
                    if first_premium > 0
                    else np.nan
                ),
                "MAX_SELECTED_ULR": max(selected_ulrs),
                "MAX_ULR_DETERIORATION": max(movements) if movements else np.nan,
                "DISPLAY_PREMIUM": display_premium,
                "DISPLAY_SHARE": display_share,
                **summary_ulrs,
                **ulr_changes,
            }
        )

    return pd.DataFrame(rows)


def _largest_growth_currencies(growth_summary, limit=6):
    if growth_summary.empty:
        return pd.DataFrame()
    growers = growth_summary[growth_summary["PREMIUM_CHANGE"] > 0].copy()
    return growers.sort_values("PREMIUM_CHANGE", ascending=False).head(limit)


def _growth_watchlist_currencies(growth_summary, limit=4):
    if growth_summary.empty:
        return pd.DataFrame()
    watchlist = growth_summary[
        (growth_summary["PREMIUM_CHANGE"] > 0)
        & (growth_summary["MAX_ULR_DETERIORATION"] >= INSIGHT_TREND_CHANGE)
    ].copy()
    return watchlist.sort_values(
        ["MAX_SELECTED_ULR", "MAX_ULR_DETERIORATION", "PREMIUM_CHANGE"],
        ascending=[False, False, False],
    ).head(limit)


def _currency_data_quality_lines(period_premium_df):
    if period_premium_df.empty or CURRENCY_COLUMN not in period_premium_df.columns:
        return ["- Currency data-quality checks are not available for this period."]

    currencies = period_premium_df[CURRENCY_COLUMN].astype("string").str.strip()
    unknown_count = currencies.eq("Unknown").sum()
    blank_count = currencies.eq("").sum()
    suspicious = currencies[
        currencies.notna()
        & ~currencies.eq("Unknown")
        & ~currencies.str.match(r"^[A-Z]{3}$", na=False)
    ].drop_duplicates()

    lines = []
    if unknown_count == 0 and blank_count == 0 and suspicious.empty:
        lines.append("- Currency labels look clean: no unknown, blank, or suspicious labels found.")
    else:
        lines.append(
            f"- Currency data-quality checks: {unknown_count:,} unknown rows, {blank_count:,} blank rows."
        )
        if not suspicious.empty:
            lines.append(f"- Suspicious currency labels: {', '.join(suspicious.head(5).tolist())}.")
    lines.append("- Currency is suitable for stakeholder reporting when these checks stay clean.")
    return lines


def _currency_insight_text(
    premium_df, lr_df, selected_period, selected_reserving_segment=None
):
    period = selected_period or _latest_period(premium_df)
    period_premium_df = _filter_period(premium_df, period)
    period_lr_df = _filter_period(lr_df, period)

    if period_premium_df.empty:
        return "Currency insights are not available for the selected accounting period."

    period_display = (
        period_premium_df[PERIOD_LABEL_COLUMN].iloc[0]
        if PERIOD_LABEL_COLUMN in period_premium_df.columns
        else period
    )

    currency_totals = _currency_premium_totals(period_premium_df)
    currency_summary = _currency_lr_summary(period_lr_df, currency_totals)
    total_premium = (
        currency_totals[PREMIUM_COLUMN].sum() if not currency_totals.empty else 0
    )
    top_three_share = (
        currency_totals.head(3)["PREMIUM_SHARE"].sum()
        if not currency_totals.empty
        else 0
    )

    if currency_totals.empty:
        concentration_lines = [
            "- Currency premium concentration cannot be calculated for this period."
        ]
        largest_lines = ["- Largest-currency ULR detail is not available."]
    else:
        top_row = currency_totals.iloc[0]
        top_three_names = currency_totals.head(3)[CURRENCY_COLUMN].tolist()
        concentration_lines = [
            f"- Total currency premium for {period_display}: {format_currency(total_premium)}.",
            f"- Largest currency: **{top_row[CURRENCY_COLUMN]}** with {format_currency(top_row[PREMIUM_COLUMN])}, {_format_share(top_row['PREMIUM_SHARE'])} of premium.",
            f"- Top 3 currencies ({', '.join(top_three_names)}) make up {_format_share(top_three_share)} of premium.",
            "- Portfolio movement is therefore highly influenced by the largest currencies, especially USD when it is the top currency.",
        ]

        largest_lines = [
            f"- {_currency_detail(currency, currency_summary)}"
            for currency in top_three_names
        ]
        largest_lines.append(
            "- These currencies matter because of size, but current ULRs drive whether they need action."
        )

    high = _material_high_ulr_currencies(currency_summary)
    if high.empty:
        high_lines = [
            "- No material currency has a ULR at or above the 70% high-ULR threshold.",
            "- Currency does not currently show a major high-premium plus high-ULR problem.",
        ]
    else:
        high_lines = [
            "- These currencies have material premium and at least one ULR above the high threshold."
        ]
        for _, row in high.iterrows():
            high_lines.append(
                f"- **{row[CURRENCY_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}. "
                f"Highest view: {_max_ulr_label(row)} at {format_ulr(row['MAX_ULR'])}."
            )

    strong = _strong_currency_performers(currency_summary)
    if strong.empty:
        strong_lines = [
            "- No material currency is below 60% across all available ULR views."
        ]
    else:
        strong_lines = [
            "- These material currencies have all available ULR views below 60%."
        ]
        for _, row in strong.iterrows():
            strong_lines.append(
                f"- **{row[CURRENCY_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}; "
                f"average ULR {format_ulr(row['AVERAGE_ULR'])}."
            )

    monitor = _monitor_currencies(currency_summary)
    if monitor.empty:
        monitor_lines = ["- No material currency sits in the 60%-70% monitor range."]
    else:
        monitor_lines = [
            "- These are not severe red flags, but they are the main material currencies to monitor."
        ]
        for _, row in monitor.iterrows():
            monitor_lines.append(
                f"- **{row[CURRENCY_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}. "
                f"Monitor: {_max_ulr_label(row)} is {format_ulr(row['MAX_ULR'])}."
            )

    outliers = _low_premium_high_ulr_currencies(currency_summary)
    if outliers.empty:
        outlier_lines = [
            "- No low-premium currency has a high current ULR profile."
        ]
    else:
        outlier_lines = [
            "- These currencies have high ULRs but small premium, so monitor rather than prioritise above larger currencies."
        ]
        for _, row in outliers.iterrows():
            outlier_lines.append(
                f"- **{row[CURRENCY_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}; "
                f"average ULR {format_ulr(row['AVERAGE_ULR'])}."
            )

    growth_summary = _currency_growth_summary(lr_df, period, currency_summary)
    largest_growth = _largest_growth_currencies(growth_summary)
    if largest_growth.empty:
        growth_lines = ["- Premium growth detail is not available for the selected period."]
    else:
        first_period = largest_growth["FIRST_PERIOD"].iloc[0]
        growth_lines = [f"- Largest growth is measured from {first_period} to {period}."]
        for _, row in largest_growth.iterrows():
            growth_lines.append(
                f"- **{row[CURRENCY_COLUMN]}**: premium change {_format_signed_currency(row['PREMIUM_CHANGE'])} "
                f"({_format_share(row['PREMIUM_GROWTH'])}); current premium {format_currency(row['DISPLAY_PREMIUM'])}; "
                f"current ULRs: {_ulr_text(row)}."
            )

    growth_watchlist = _growth_watchlist_currencies(growth_summary)
    if growth_watchlist.empty:
        trend_lines = [
            "- No currency has both premium growth and a 5+ point ULR deterioration."
        ]
    else:
        trend_lines = [
            "- These currencies grew in premium and had at least one ULR view worsen by 5+ points."
        ]
        for _, row in growth_watchlist.iterrows():
            trend_lines.append(
                f"- **{row[CURRENCY_COLUMN]}**: premium change {_format_signed_currency(row['PREMIUM_CHANGE'])}; "
                f"max ULR deterioration {_format_signed_points(row['MAX_ULR_DETERIORATION'])}; "
                f"current ULRs: {_ulr_text(row)}; movement: {_ulr_change_text(row)}."
            )

    data_quality_lines = _currency_data_quality_lines(period_premium_df)
    conclusion = (
        "Overall: currency is dominated by the largest premium currencies, with no material "
        "high-ULR red flag and a small monitoring list focused on material currencies near 60%+ "
        "or small currencies with high ULRs."
    )

    sections = [
        "### Currency Insights - Clean Business Takeaways",
        f"**Period:** {period_display}",
        f"**Reserving segment:** {selected_reserving_segment or 'All reserving segments'}",
        "GW = Gross Written, GE = Gross Earned, NW = Net Written, NE = Net Earned",
        "**1. Premium concentration**",
        *concentration_lines,
        "**2. Largest currencies and ULR context**",
        *largest_lines,
        "**3. Material high-ULR red flags**",
        *high_lines,
        "**4. Strong material currency performers**",
        *strong_lines,
        "**5. Main material currencies to monitor**",
        *monitor_lines,
        "**6. Low-premium high-ULR outliers**",
        *outlier_lines,
        "**7. Premium growth**",
        *growth_lines,
        "**8. Growth plus worsening ULR watchlist**",
        *trend_lines,
        "**9. Currency data quality**",
        *data_quality_lines,
        "**10. Final stakeholder message**",
        f"- {conclusion}",
    ]
    return _insight_markdown("\n\n".join(sections))
