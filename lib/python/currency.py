import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


CURRENCY_PREMIUM_DATASET = "CURRENCY_PREMIUM_BY_PERIOD"
CURRENCY_LR_DATASET = "CURRENCY_PREMIUM_LR_ANALYSIS"

CURRENCY_COLUMN = "CURRENCY"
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

PREMIUM_DATASET_COLUMNS = [
    PERIOD_COLUMN,
    CURRENCY_COLUMN,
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


def plot_currency_ranking_bar(premium_df, top_n):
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

    initial_frame = frame_ids[0]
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
        sliders=[_period_slider(slider_steps)],
        showlegend=False,
    )
    return fig


def plot_currency_premium_trend(premium_df, top_n):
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
        temp = trend_df[trend_df[CURRENCY_COLUMN] == currency].copy()
        fig.add_trace(_premium_line_trace(temp, currency, currency_colors))

    fig.update_layout(
        title="Currency Premium Trend Over Time",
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

    period_options = _period_options(premium_df, lr_df)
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
        st.subheader("Key Metrics")
        create_currency_kpis(premium_df, lr_df, selected_period)

    with st.container():
        st.subheader("Currency Premium Ranking Over Time")
        ranking_fig = plot_currency_ranking_bar(premium_df, top_n)
        if ranking_fig:
            st.plotly_chart(ranking_fig, use_container_width=True)
        st.caption("Shows which currencies dominate premium by accounting period.")

    with st.container():
        st.subheader("Currency Premium Trend Over Time")
        trend_fig = plot_currency_premium_trend(premium_df, top_n)
        if trend_fig:
            st.plotly_chart(trend_fig, use_container_width=True)
        st.caption(
            "Shows how premium changes across the top currencies over accounting periods."
        )

    with st.container():
        st.subheader("Currency Loss Ratio Diagnostic")
        lr_fig = plot_currency_lr_faceted_bubble(lr_df, top_n, selected_ulr_types)
        if lr_fig:
            st.plotly_chart(lr_fig, use_container_width=True)
        st.caption(
            "Shows whether high-premium currencies also have high or low weighted loss ratios."
        )

    with st.container():
        st.subheader("Currency Insights")
        st.info(_currency_insight_text(premium_df, lr_df, selected_period))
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


def _period_slider(slider_steps):
    return {
        "active": 0,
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


def _insight_bullets(items):
    escaped_items = [item.replace("$", "\\$") for item in items]
    return "\n\n".join(f"- {item}" for item in escaped_items)


def _currency_insight_text(premium_df, lr_df, selected_period):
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
    currency_totals = (
        period_premium_df.groupby(CURRENCY_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)
    )

    top_row = currency_totals.iloc[0]
    top_currency = top_row[CURRENCY_COLUMN]
    top_premium = top_row[PREMIUM_COLUMN]

    if len(currency_totals) > 1:
        second_row = currency_totals.iloc[1]
        second_currency_text = (
            f"Second-largest currency: {second_row[CURRENCY_COLUMN]} "
            f"with {format_currency(second_row[PREMIUM_COLUMN])}"
        )
    else:
        second_currency_text = "Second-largest currency: not available for this period"

    highest_ulr_text = "Highest weighted GW ULR: not available for the selected period"
    if not period_lr_df.empty and "WEIGHTED_GW_ULR" in period_lr_df.columns:
        ulr_rows = period_lr_df[
            (period_lr_df[LR_PREMIUM_COLUMN] > 0)
            & period_lr_df["WEIGHTED_GW_ULR"].notna()
        ].copy()
        if not ulr_rows.empty:
            ulr_rows["WEIGHTED_GW_ULR_NORMALISED"] = _normalise_ulr_series(
                ulr_rows["WEIGHTED_GW_ULR"]
            )
            highest = ulr_rows.sort_values(
                "WEIGHTED_GW_ULR_NORMALISED", ascending=False
            ).iloc[0]
            highest_ulr_text = (
                f"Highest weighted GW ULR: {highest[CURRENCY_COLUMN]} "
                f"at {format_ulr(highest['WEIGHTED_GW_ULR_NORMALISED'])}"
            )

    total_premium = currency_totals[PREMIUM_COLUMN].sum()
    top_five_share = (
        currency_totals.head(5)[PREMIUM_COLUMN].sum() / total_premium
        if total_premium > 0
        else 0
    )
    if top_five_share >= 0.70:
        concentration_interpretation = (
            "premium is highly concentrated across the largest currencies"
        )
    elif top_five_share >= 0.50:
        concentration_interpretation = (
            "premium is moderately concentrated across the largest currencies"
        )
    else:
        concentration_interpretation = (
            "premium is less concentrated across currencies"
        )

    return _insight_bullets(
        [
            f"Period: {period_display}",
            (
                f"Largest currency by premium: {top_currency} "
                f"with {format_currency(top_premium)}"
            ),
            second_currency_text,
            highest_ulr_text,
            (
                f"Top five currency share: {top_five_share:.1%} of premium, "
                f"suggesting {concentration_interpretation}"
            ),
            "Review high ULRs alongside premium size because smaller currencies can be more volatile",
        ]
    )
