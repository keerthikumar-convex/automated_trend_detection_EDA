import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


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

RISK_ULR_LABELS = {
    "WEIGHTED_GW_ULR": "Weighted Gross Written ULR",
    "WEIGHTED_GE_ULR": "Weighted Gross Earned ULR",
    "WEIGHTED_NW_ULR": "Weighted Net Written ULR",
    "WEIGHTED_NE_ULR": "Weighted Net Earned ULR",
}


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


def plot_country_ranking_bar_race(premium_df, top_n):
    """Create the smooth animated bar race from the final Country EDA bar cell."""
    if premium_df.empty:
        return None

    top_countries = (
        premium_df.groupby(COUNTRY_COLUMN)[PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    df = premium_df[premium_df[COUNTRY_COLUMN].isin(top_countries)].copy()
    df_period = _aggregate_country_period_metrics(df)
    if df_period.empty:
        st.warning("No premium ranking data is available for the selected filters.")
        return None

    periods = _period_lookup_frame(df_period)
    countries = sorted(top_countries)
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

    country_colors = _country_color_map(race_df[COUNTRY_COLUMN].unique())
    max_x = race_df[PREMIUM_COLUMN].max() * 1.25
    tick_vals = _premium_tick_values(max_x)
    tick_text = ["0" if v == 0 else format_premium(v) for v in tick_vals]
    frame_ids = race_df["FRAME_ID"].drop_duplicates().tolist()
    period_frame_map = {period: f"{period}_00" for period in period_list}

    initial_frame = frame_ids[0]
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
        sliders=[_period_slider(slider_steps)],
        showlegend=False,
    )
    return fig


def plot_country_premium_trend(premium_df, top_n):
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
    initial_period = period_list[0]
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
        sliders=[_period_slider(slider_steps)],
    )
    return fig


def plot_risk_country_map(risk_df, selected_ulr_column):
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
    chart_df["TOTAL_PREMIUM_M"] = chart_df[LR_PREMIUM_COLUMN]
    chart_df, period_order = _add_ordered_animation_period(chart_df)

    fig = px.choropleth(
        chart_df,
        locations=RISK_COUNTRY_COLUMN,
        locationmode="country names",
        color="LR_PERCENT",
        animation_frame="ANIMATION_PERIOD",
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
        color_continuous_scale="RdYlGn_r",
        title=f"Risk Country Map by {lr_label} and Written Premium Over Time",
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
    return fig


def plot_country_lr_faceted_bubble(
    lr_df,
    top_n,
    selected_ulr_types=None,
    selected_period=None,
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
    return fig


def render_country_page():
    _apply_page_style()

    st.title("Country Analysis")
    st.caption(
        "Monitor country-level premium movement and weighted loss ratio behaviour over accounting periods."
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

    if premium_df.empty and lr_df.empty and risk_df.empty:
        st.stop()

    st.sidebar.header("Country Filters")

    reserving_segment_options = _reserving_segment_options(premium_df)
    selected_reserving_segment = None
    if reserving_segment_options:
        selected_reserving_segment = st.sidebar.selectbox(
            "Reserving segment",
            options=["All reserving segments", *reserving_segment_options],
            index=0,
        )
        if selected_reserving_segment == "All reserving segments":
            selected_reserving_segment = None

    filtered_premium_df = _filter_reserving_segment(
        premium_df, selected_reserving_segment
    )
    filtered_lr_df = _filter_reserving_segment(lr_df, selected_reserving_segment)
    aggregated_lr_df = _aggregate_country_lr_period_metrics(filtered_lr_df)
    known_premium_df = _known_country_df(filtered_premium_df)
    known_lr_df = _known_country_df(aggregated_lr_df)

    if selected_reserving_segment:
        period_options = _period_options(filtered_premium_df, aggregated_lr_df)
    else:
        period_options = _period_options(filtered_premium_df, aggregated_lr_df, risk_df)
    latest_period = period_options[-1][0] if period_options else None
    period_labels = {period: label for period, label in period_options}

    top_n = st.sidebar.slider("Top N countries", min_value=5, max_value=25, value=10)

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
        create_kpis(filtered_premium_df, aggregated_lr_df, selected_period)

    with st.container():
        st.subheader("Premium Ranking Over Time")
        ranking_fig = plot_country_ranking_bar_race(known_premium_df, top_n)
        if ranking_fig:
            st.plotly_chart(ranking_fig, use_container_width=True)
        st.caption("Shows which countries dominate premium over time.")

    with st.container():
        st.subheader("Premium Trend Over Time")
        trend_fig = plot_country_premium_trend(known_premium_df, top_n)
        if trend_fig:
            st.plotly_chart(trend_fig, use_container_width=True)
        st.caption("Shows how premium changes across accounting periods for the selected Top N countries.")

    with st.container():
        st.subheader("Loss Ratio Diagnostic")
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
            extra_countries=extra_lr_countries,
        )
        if lr_fig:
            st.plotly_chart(lr_fig, use_container_width=True)
        st.caption(
            "Shows whether high-premium countries also have high or low weighted loss ratios."
        )

    with st.container():
        st.subheader("Risk Country Map")
        risk_fig = plot_risk_country_map(risk_df, selected_risk_ulr)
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


def _country_insight_text(
    premium_df, lr_df, selected_period, selected_reserving_segment=None
):
    period = selected_period or _latest_period(premium_df)
    period_premium_df = _filter_period(premium_df, period)
    period_lr_df = _filter_period(lr_df, period)
    known_premium_df = _known_country_df(period_premium_df)
    known_lr_df = _known_country_df(period_lr_df)

    if period_premium_df.empty:
        return "Country insights are not available for the selected accounting period."

    period_display = (
        period_premium_df[PERIOD_LABEL_COLUMN].iloc[0]
        if PERIOD_LABEL_COLUMN in period_premium_df.columns
        else period
    )

    total_premium = period_premium_df[PREMIUM_COLUMN].sum()
    known_premium = (
        known_premium_df[PREMIUM_COLUMN].sum() if not known_premium_df.empty else 0
    )
    unknown_premium = total_premium - known_premium
    unknown_share = unknown_premium / total_premium if total_premium > 0 else 0

    known_country_totals = pd.DataFrame(columns=[COUNTRY_COLUMN, PREMIUM_COLUMN])
    if not known_premium_df.empty:
        known_country_totals = (
            known_premium_df.groupby(COUNTRY_COLUMN, as_index=False)[PREMIUM_COLUMN]
            .sum()
            .sort_values(PREMIUM_COLUMN, ascending=False)
        )

    if known_country_totals.empty:
        top_known_country_text = "No known-country premium is available for this period."
        top_five_share = 0
    else:
        top_row = known_country_totals.iloc[0]
        top_known_country_text = (
            f"Top known country by premium: {top_row[COUNTRY_COLUMN]} "
            f"with {format_premium(top_row[PREMIUM_COLUMN])}"
        )
        top_five_share = (
            known_country_totals.head(5)[PREMIUM_COLUMN].sum() / known_premium
            if known_premium > 0
            else 0
        )

    highest_ulr_text = "Highest known-country weighted GW ULR: not available for the selected period"
    if not known_lr_df.empty and "WEIGHTED_GW_ULR" in known_lr_df.columns:
        ulr_rows = known_lr_df[
            (known_lr_df[LR_PREMIUM_COLUMN] > 0)
            & known_lr_df["WEIGHTED_GW_ULR"].notna()
        ].copy()
        if not ulr_rows.empty:
            ulr_rows["WEIGHTED_GW_ULR_NORMALISED"] = _normalise_ulr_series(
                ulr_rows["WEIGHTED_GW_ULR"]
            )
            highest = ulr_rows.sort_values(
                "WEIGHTED_GW_ULR_NORMALISED", ascending=False
            ).iloc[0]
            highest_ulr_text = (
                f"Highest known-country weighted GW ULR: {highest[COUNTRY_COLUMN]} "
                f"at {format_ulr(highest['WEIGHTED_GW_ULR_NORMALISED'])}"
            )

    if top_five_share >= 0.70:
        concentration_interpretation = (
            "premium is highly concentrated across the largest countries"
        )
    elif top_five_share >= 0.50:
        concentration_interpretation = (
            "premium is moderately concentrated across the largest countries"
        )
    else:
        concentration_interpretation = (
            "premium is relatively diversified across countries"
        )

    return _insight_bullets(
        [
            f"Period: {period_display}",
            (
                f"Reserving segment: {selected_reserving_segment}"
                if selected_reserving_segment
                else "Reserving segment: All reserving segments"
            ),
            (
                f"Total portfolio premium: {format_premium(total_premium)} "
                "including records where country is missing"
            ),
            f"Known-country premium: {format_premium(known_premium)}",
            (
                f"Unknown country premium: {format_premium(unknown_premium)} "
                f"({unknown_share:.1%} of total portfolio premium)"
            ),
            "Unknown is excluded from the charts so the country ranking remains interpretable",
            top_known_country_text,
            highest_ulr_text,
            (
                f"Top five known-country share: {top_five_share:.1%} of known-country "
                f"premium, suggesting {concentration_interpretation}"
            ),
            "Review high ULRs alongside premium size because smaller countries can be more volatile",
        ]
    )
