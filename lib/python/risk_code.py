import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from broker import standardise_broker_name


RISK_CODE_DATASET = "RISK_CODE_ULR_DIAGNOSTIC_SUMMARY"
PORTFOLIO_BASELINE_DATASET = "AUTO_TREND_BROKER_PREMIUM_BY_PERIOD"
BROKER_RISK_CODE_DATASET = "BROKER_RISK_CODE_ULR_DIAGNOSTIC_SUMMARY"
RESERVING_SEGMENT_RISK_CODE_DATASET = (
    "RESERVING_SEGMENT_RISK_CODE_ULR_DIAGNOSTIC_SUMMARY"
)

RISK_CODE_COLUMN = "FINAL_RISK_CODE"
BROKER_NAME_COLUMN = "BROKER_NAME"
BROKER_GROUP_COLUMN = "BROKER_GROUP"
RESERVING_SEGMENT_COLUMN = "RESERVING_SEGMENT"
PERIOD_COLUMN = "ACCOUNTING_PERIOD"
PERIOD_STR_COLUMN = "ACCOUNTING_PERIOD_STR"
PERIOD_DATE_COLUMN = "ACCOUNTING_PERIOD_DATE"
PERIOD_LABEL_COLUMN = "ACCOUNTING_PERIOD_LABEL"
PREMIUM_COLUMN = "WEIGHTED_GWP"
PREMIUM_BN_COLUMN = "WEIGHTED_GWP_BN"
PORTFOLIO_PREMIUM_COLUMN = "TOTAL_PORTFOLIO_GWP"
BROKER_BASELINE_PREMIUM_COLUMN = "GROSS_WRITTEN_PREMIUM"
POLICY_COUNT_COLUMN = "POLICY_COUNT"
ROW_COUNT_COLUMN = "ROW_COUNT"

PREMIUM_FALLBACK_COLUMNS = [
    "WEIGHTED_GWP",
    "GROSS_WRITTEN_PREMIUM_ITD_BC_WEIGHTED",
    "WEIGHTED_GROSS_WRITTEN_PREMIUM",
]

ULR_COLUMNS = [
    "GW_ULR_WEIGHTED",
    "GE_ULR_WEIGHTED",
    "NW_ULR_WEIGHTED",
    "NE_ULR_WEIGHTED",
]

ULR_ALIASES = {
    "GW_ULR_WEIGHTED": "WEIGHTED_GW_ULR",
    "GE_ULR_WEIGHTED": "WEIGHTED_GE_ULR",
    "NW_ULR_WEIGHTED": "WEIGHTED_NW_ULR",
    "NE_ULR_WEIGHTED": "WEIGHTED_NE_ULR",
}

ULR_LABELS = {
    "GW_ULR_WEIGHTED": "Gross Written ULR",
    "GE_ULR_WEIGHTED": "Gross Earned ULR",
    "NW_ULR_WEIGHTED": "Net Written ULR",
    "NE_ULR_WEIGHTED": "Net Earned ULR",
}

ULR_SHORT_LABELS = {
    "GW_ULR_WEIGHTED": "GW",
    "GE_ULR_WEIGHTED": "GE",
    "NW_ULR_WEIGHTED": "NW",
    "NE_ULR_WEIGHTED": "NE",
}

INSIGHT_MATERIALITY_SHARE = 0.01
INSIGHT_HIGH_ULR = 0.70
INSIGHT_MONITOR_ULR = 0.60
INSIGHT_LOW_ULR = 0.60
INSIGHT_LOW_PREMIUM_SHARE = 0.01
INSIGHT_TREND_CHANGE = 0.05
DEFAULT_ACCOUNTING_PERIOD = "202605"


def render_risk_code_page():
    _apply_page_style()

    st.title("Risk Code Analysis")
    st.caption(
        "Monitor risk-code-level premium concentration, weighted ULR behaviour, "
        "and broker drivers over accounting periods."
    )

    portfolio_baseline_df = prepare_portfolio_baseline_data(
        load_dataiku_dataset(PORTFOLIO_BASELINE_DATASET)
    )
    risk_raw_df = load_dataiku_dataset(RISK_CODE_DATASET)
    risk_df = prepare_risk_code_data(risk_raw_df)
    broker_df = prepare_broker_risk_code_data(
        load_dataiku_dataset(BROKER_RISK_CODE_DATASET)
    )
    segment_df = prepare_segment_risk_code_data(
        load_dataiku_dataset(RESERVING_SEGMENT_RISK_CODE_DATASET)
    )

    if portfolio_baseline_df.empty and risk_df.empty and broker_df.empty and segment_df.empty:
        st.error("No Risk Code Analysis datasets are available.")
        st.stop()

    st.sidebar.header("Risk Code Filters")
    reserving_segment_options = _reserving_segment_options(risk_df)
    if not reserving_segment_options:
        reserving_segment_options = _reserving_segment_options(segment_df)
    if not reserving_segment_options:
        reserving_segment_options = _reserving_segment_options(broker_df)
    selected_reserving_segment = None
    if reserving_segment_options:
        selected_reserving_segment = st.sidebar.selectbox(
            "Reserving segment",
            options=["All reserving segments", *reserving_segment_options],
            index=0,
            key="risk_code_reserving_segment",
            help="Open the dropdown and type to search the available reserving segments.",
        )
        if selected_reserving_segment == "All reserving segments":
            selected_reserving_segment = None

    filtered_portfolio_baseline_df = _filter_reserving_segment(
        portfolio_baseline_df, selected_reserving_segment
    )
    filtered_risk_df = _filter_reserving_segment(risk_df, selected_reserving_segment)
    filtered_broker_df = _filter_reserving_segment(broker_df, selected_reserving_segment)
    filtered_segment_df = _filter_reserving_segment(segment_df, selected_reserving_segment)

    aggregated_portfolio_baseline_df = _aggregate_portfolio_baseline_period_metrics(
        filtered_portfolio_baseline_df
    )
    aggregated_risk_df = _aggregate_risk_code_period_metrics(filtered_risk_df)
    aggregated_broker_df = _aggregate_broker_risk_code_period_metrics(filtered_broker_df)
    broker_matrix_df = _aggregate_broker_risk_code_period_metrics(filtered_broker_df)

    period_options = _period_options(
        aggregated_portfolio_baseline_df,
        aggregated_risk_df,
        broker_matrix_df,
        filtered_segment_df,
    )
    default_period = _default_accounting_period(period_options)
    period_labels = {period: label for period, label in period_options}

    top_n_risk_codes = st.sidebar.slider(
        "Top N risk codes", min_value=5, max_value=40, value=20
    )
    top_n_broker_groups = st.sidebar.slider(
        "Top N broker groups", min_value=3, max_value=20, value=7
    )

    selected_period = default_period
    if period_options:
        period_values = [period for period, _ in period_options]
        selected_period = st.sidebar.selectbox(
            "Accounting period",
            options=period_values,
            index=period_values.index(default_period),
            format_func=lambda period: period_labels.get(period, period),
            key="risk_code_accounting_period",
        )

    available_ulr_labels = [
        ULR_LABELS[col] for col in ULR_COLUMNS if col in aggregated_risk_df.columns
    ]
    selected_ulr_types = st.sidebar.multiselect(
        "ULR type",
        options=available_ulr_labels,
        default=available_ulr_labels,
    )

    with st.container():
        st.subheader("Key Metrics")
        create_risk_code_kpis(
            aggregated_portfolio_baseline_df,
            aggregated_risk_df,
            selected_period,
        )

    with st.container():
        st.subheader("Risk Code Weighted GWP Ranking Over Time")
        ranking_fig = plot_risk_code_ranking_bar_race(
            aggregated_risk_df, top_n_risk_codes, selected_period
        )
        if ranking_fig:
            st.plotly_chart(ranking_fig, use_container_width=True)
        st.caption("Shows which risk codes dominate cumulative weighted GWP over time.")

    with st.container():
        st.subheader("Risk Code Weighted GWP Trend Over Time")
        trend_fig = plot_risk_code_weighted_gwp_trend(
            aggregated_risk_df, top_n_risk_codes, selected_period
        )
        if trend_fig:
            st.plotly_chart(trend_fig, use_container_width=True)
        st.caption(
            "Shows how weighted GWP changes across accounting periods for the selected Top N risk codes."
        )

    with st.container():
        st.subheader("Risk Code ULR Diagnostic Bubble Chart")
        bubble_fig = plot_risk_code_ulr_faceted_bubble(
            aggregated_risk_df, top_n_risk_codes, selected_ulr_types, selected_period
        )
        if bubble_fig:
            st.plotly_chart(bubble_fig, use_container_width=True)
        st.caption(
            "Shows whether high-premium risk codes also have high or low weighted loss ratio assumptions."
        )

    with st.container():
        st.subheader("Broker Group x Risk Code Diagnostic Matrix")
        matrix_fig = plot_broker_risk_code_matrix(
            broker_matrix_df,
            top_n_broker_groups,
            top_n_risk_codes,
            selected_ulr_types,
            selected_period,
        )
        if matrix_fig:
            st.plotly_chart(matrix_fig, use_container_width=True)
        st.caption(
            "Shows which broker groups are driving the key risk codes and highlights high-ULR broker/risk-code combinations."
        )

    with st.container():
        st.subheader("Risk Code Insights")
        st.info(
            _risk_code_insight_text(
                aggregated_portfolio_baseline_df,
                aggregated_risk_df,
                aggregated_broker_df,
                filtered_segment_df,
                selected_period,
                selected_reserving_segment,
            )
        )
        risk_code_manual_notes = st.text_area(
            "Risk Code Notes",
            value="",
            placeholder="Add any manual notes, stakeholder comments, or investigation points here...",
            height=120,
            key="risk_code_manual_notes",
        )
        if risk_code_manual_notes.strip():
            st.info(risk_code_manual_notes)


def load_dataiku_dataset(dataset_name):
    """Read a Dataiku dataset and standardise column names."""
    try:
        import dataiku

        ds = dataiku.Dataset(dataset_name)
        df = ds.get_dataframe()
        df.columns = [str(col).upper().strip() for col in df.columns]
        return df
    except Exception as exc:
        st.warning(f"Unable to load Dataiku dataset '{dataset_name}': {exc}")
        return pd.DataFrame()


def prepare_risk_code_data(df):
    """Clean the risk-code diagnostic summary for KPIs and charts."""
    cleaned = _prepare_common_risk_code_data(df, require_risk_code=True)
    if cleaned.empty:
        return cleaned

    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        RISK_CODE_COLUMN,
    ]
    if RESERVING_SEGMENT_COLUMN in cleaned.columns:
        group_columns.append(RESERVING_SEGMENT_COLUMN)
    return _aggregate_weighted_metrics(cleaned, group_columns)


def prepare_portfolio_baseline_data(df):
    """Clean broker premium data for the full selected-period portfolio baseline."""
    if df.empty:
        return df.copy()

    cleaned = clean_accounting_period(_uppercase_columns(df))
    if BROKER_BASELINE_PREMIUM_COLUMN not in cleaned.columns:
        st.warning(
            "Full portfolio premium baseline is unavailable. "
            f"{PORTFOLIO_BASELINE_DATASET} is missing {BROKER_BASELINE_PREMIUM_COLUMN}."
        )
        return pd.DataFrame()

    missing = [
        col
        for col in [
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PERIOD_LABEL_COLUMN,
            BROKER_BASELINE_PREMIUM_COLUMN,
        ]
        if col not in cleaned.columns
    ]
    if missing:
        st.warning(
            "Full portfolio premium baseline is unavailable. Missing column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    cleaned[BROKER_BASELINE_PREMIUM_COLUMN] = pd.to_numeric(
        cleaned[BROKER_BASELINE_PREMIUM_COLUMN], errors="coerce"
    )
    cleaned = cleaned.dropna(
        subset=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            BROKER_BASELINE_PREMIUM_COLUMN,
        ]
    )
    cleaned = cleaned[cleaned[BROKER_BASELINE_PREMIUM_COLUMN] > 0].copy()
    if cleaned.empty:
        return cleaned

    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
    ]
    _normalise_reserving_segment_column(cleaned)
    if RESERVING_SEGMENT_COLUMN in cleaned.columns:
        group_columns.append(RESERVING_SEGMENT_COLUMN)
    return (
        cleaned.groupby(group_columns, dropna=False, as_index=False)
        .agg(
            **{
                PORTFOLIO_PREMIUM_COLUMN: (
                    BROKER_BASELINE_PREMIUM_COLUMN,
                    "sum",
                )
            }
        )
        .sort_values([PERIOD_DATE_COLUMN, PORTFOLIO_PREMIUM_COLUMN])
    )


def prepare_broker_risk_code_data(df):
    """Clean broker/risk-code diagnostics and regroup brokers using app rules."""
    cleaned = _prepare_common_risk_code_data(df, require_risk_code=True)
    if cleaned.empty:
        return cleaned

    if BROKER_GROUP_COLUMN not in cleaned.columns:
        if BROKER_NAME_COLUMN in cleaned.columns:
            cleaned[BROKER_NAME_COLUMN] = (
                cleaned[BROKER_NAME_COLUMN]
                .fillna("Unknown")
                .astype("string")
                .str.strip()
                .replace("", "Unknown")
            )
            cleaned[BROKER_GROUP_COLUMN] = cleaned[BROKER_NAME_COLUMN].apply(
                standardise_broker_name
            )
        else:
            st.warning(
                f"{BROKER_RISK_CODE_DATASET} is missing BROKER_NAME/BROKER_GROUP; broker matrix is unavailable."
            )
            return pd.DataFrame()
    else:
        cleaned[BROKER_GROUP_COLUMN] = (
            cleaned[BROKER_GROUP_COLUMN]
            .fillna("Unknown")
            .astype("string")
            .str.strip()
            .replace("", "Unknown")
        )

    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        BROKER_GROUP_COLUMN,
        RISK_CODE_COLUMN,
    ]
    if RESERVING_SEGMENT_COLUMN in cleaned.columns:
        group_columns.append(RESERVING_SEGMENT_COLUMN)
    grouped = _aggregate_weighted_metrics(cleaned, group_columns)
    if grouped.empty:
        return grouped

    if BROKER_NAME_COLUMN in cleaned.columns:
        name_counts = (
            cleaned.groupby(group_columns, dropna=False, as_index=False)[BROKER_NAME_COLUMN]
            .nunique()
            .rename(columns={BROKER_NAME_COLUMN: "RAW_BROKER_NAME_COUNT"})
        )
        grouped = grouped.merge(name_counts, on=group_columns, how="left")
    else:
        grouped["RAW_BROKER_NAME_COUNT"] = 0
    return grouped


def prepare_segment_risk_code_data(df):
    """Clean reserving-segment/risk-code diagnostics for insight drilldown."""
    cleaned = _prepare_common_risk_code_data(df, require_risk_code=True)
    if cleaned.empty:
        return cleaned

    if RESERVING_SEGMENT_COLUMN not in cleaned.columns:
        return pd.DataFrame()

    _normalise_reserving_segment_column(cleaned)
    cleaned = cleaned[~_invalid_dimension_mask(cleaned[RESERVING_SEGMENT_COLUMN])].copy()
    if cleaned.empty:
        return cleaned

    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
    ]
    return _aggregate_weighted_metrics(cleaned, group_columns)


def create_risk_code_kpis(portfolio_baseline_df, risk_df, selected_period=None):
    """Render selected-period KPI cards without summing cumulative periods."""
    period = (
        selected_period
        or _latest_period(risk_df)
        or _latest_period(portfolio_baseline_df)
    )
    reconciliation = _selected_period_reconciliation(
        portfolio_baseline_df, risk_df, period
    )
    period_df = _filter_period(risk_df, period)

    total_portfolio_gwp = reconciliation["total_portfolio_gwp"]
    mapped_gwp = reconciliation["mapped_gwp"]
    excluded_gwp = reconciliation["excluded_gwp"]
    mapping_coverage = reconciliation["mapping_coverage"]
    baseline_available = reconciliation["baseline_available"]
    reconciliation_mismatch = reconciliation["reconciliation_mismatch"]

    if not baseline_available:
        st.warning(
            "Full portfolio premium baseline is unavailable. "
            "Mapping coverage cannot be calculated."
        )
    elif reconciliation_mismatch:
        st.warning(
            "Mapped risk-code weighted GWP is higher than the broker premium baseline "
            "for the selected period. Review source dataset alignment before using "
            "the reconciliation gap."
        )

    risk_code_count = (
        period_df[RISK_CODE_COLUMN].nunique()
        if not period_df.empty and RISK_CODE_COLUMN in period_df.columns
        else 0
    )

    top_risk_code = "N/A"
    if not period_df.empty:
        top_risk_code = (
            period_df.groupby(RISK_CODE_COLUMN, as_index=False)[PREMIUM_COLUMN]
            .sum()
            .sort_values(PREMIUM_COLUMN, ascending=False)
            .iloc[0][RISK_CODE_COLUMN]
        )

    highest_ulr_risk_code = "N/A"
    highest_ulr_value = None
    material_df = _material_risk_code_df(period_df, mapped_gwp)
    if not material_df.empty and "GW_ULR_WEIGHTED" in material_df.columns:
        ulr_rows = material_df[material_df["GW_ULR_WEIGHTED"].notna()].copy()
        if not ulr_rows.empty:
            ulr_rows["NORMALISED_ULR"] = _normalise_ulr_series(
                ulr_rows["GW_ULR_WEIGHTED"]
            )
            highest = ulr_rows.sort_values("NORMALISED_ULR", ascending=False).iloc[0]
            highest_ulr_risk_code = highest[RISK_CODE_COLUMN]
            highest_ulr_value = highest["NORMALISED_ULR"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Portfolio GWP", format_currency(total_portfolio_gwp))
    col2.metric("Mapped Risk-Code Weighted GWP", format_currency(mapped_gwp))
    col3.metric("Unmapped / Excluded GWP", format_currency(excluded_gwp))
    col4.metric("Mapping Coverage", format_percent(mapping_coverage))

    col5, col6, col7 = st.columns(3)
    col5.metric("Top Risk Code by Weighted GWP", top_risk_code)
    col6.metric(
        "Highest Material Weighted GW ULR Risk Code",
        highest_ulr_risk_code,
        delta=format_ulr(highest_ulr_value) if highest_ulr_value is not None else None,
    )
    col7.metric("Number of Mapped Risk Codes", f"{risk_code_count:,}")


def plot_risk_code_ranking_bar_race(risk_df, top_n, selected_period=None):
    """Create an animated horizontal weighted GWP ranking chart."""
    if risk_df.empty:
        st.warning("No risk-code data is available for the ranking chart.")
        return None

    risk_codes = _top_risk_codes_for_period(risk_df, top_n, selected_period)
    if not risk_codes:
        st.warning("No valid risk codes are available for the ranking chart.")
        return None

    df = risk_df[risk_df[RISK_CODE_COLUMN].isin(risk_codes)].copy()
    periods = _period_lookup_frame(df)
    period_list = periods[PERIOD_STR_COLUMN].tolist()
    if not period_list:
        return None

    display_n = len(risk_codes)
    full_grid = (
        periods.assign(KEY=1)
        .merge(pd.DataFrame({RISK_CODE_COLUMN: risk_codes, "KEY": 1}), on="KEY")
        .drop(columns="KEY")
    )
    df_full = full_grid.merge(
        df,
        on=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PERIOD_LABEL_COLUMN,
            RISK_CODE_COLUMN,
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

    date_lookup = dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))
    frames_data = _build_interpolated_bar_frames(
        df_full, period_list, date_lookup, risk_codes, steps_between_periods=12
    )
    race_df = pd.concat(frames_data, ignore_index=True)
    race_df = race_df[
        (race_df["Y_POS"] > 0) & (race_df[PREMIUM_COLUMN] > 0)
    ].copy()
    if race_df.empty:
        st.warning("No positive weighted GWP values are available for the ranking chart.")
        return None

    risk_code_colors = _risk_code_color_map(risk_codes)
    max_x = max(race_df[PREMIUM_COLUMN].max() * 1.35, 1)
    tick_vals = _premium_tick_values(max_x)
    tick_text = ["0" if value == 0 else format_currency(value) for value in tick_vals]
    frame_ids = race_df["FRAME_ID"].drop_duplicates().tolist()
    period_frame_map = {period: f"{period}_00" for period in period_list}

    initial_period = _initial_animation_period(period_list, selected_period)
    initial_frame = period_frame_map.get(initial_period, frame_ids[0])
    active_period_index = period_list.index(initial_period)
    initial_df = race_df[race_df["FRAME_ID"] == initial_frame].sort_values("Y_POS")
    initial_label = initial_df[PERIOD_LABEL_COLUMN].iloc[0]

    fig = go.Figure()
    fig.add_trace(_bar_race_trace(initial_df, risk_code_colors))

    frames = []
    for frame_id in frame_ids:
        temp = race_df[race_df["FRAME_ID"] == frame_id].sort_values("Y_POS")
        period_label = temp[PERIOD_LABEL_COLUMN].iloc[0]
        frames.append(
            go.Frame(
                name=frame_id,
                data=[_bar_race_trace(temp, risk_code_colors)],
                layout=go.Layout(
                    annotations=[_period_watermark(period_label, x=0.84, y=0.13, size=72)],
                    title_text=(
                        "Risk Code Weighted GWP Ranking Over Time"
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

    fig.update_layout(
        title=f"Risk Code Weighted GWP Ranking Over Time - {initial_label}",
        template="plotly_white",
        autosize=True,
        height=820,
        title_font=dict(size=20, color="#000000"),
        font=dict(size=15, color="#000000"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=110, r=110, t=105, b=135),
        xaxis=dict(
            title=dict(text="Weighted GWP USD", font=dict(size=18, color="#000000")),
            range=[0, max_x],
            tickvals=tick_vals,
            ticktext=tick_text,
            showgrid=True,
            gridcolor="#e5e7eb",
            zeroline=False,
            domain=[0.04, 0.98],
            tickfont=dict(size=15, color="#000000"),
        ),
        yaxis=dict(
            title="",
            range=[0.3, display_n + 0.8],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
        ),
        annotations=[_period_watermark(initial_label, x=0.84, y=0.13, size=72)],
        updatemenus=[_animation_buttons(frame_ids, y=-0.13, frame_duration=150)],
        sliders=[_period_slider(slider_steps, active=active_period_index)],
        showlegend=False,
    )
    return fig


def plot_risk_code_weighted_gwp_trend(risk_df, top_n, selected_period=None):
    """Create the Top N risk-code weighted GWP trend chart."""
    if risk_df.empty:
        return None

    risk_codes = _top_risk_codes_for_period(risk_df, top_n, selected_period)
    trend_df = risk_df[risk_df[RISK_CODE_COLUMN].isin(risk_codes)].copy()
    trend_df = trend_df.sort_values([PERIOD_DATE_COLUMN, RISK_CODE_COLUMN])
    if trend_df.empty:
        st.warning("No weighted GWP trend data is available for the selected Top N risk codes.")
        return None

    periods = _period_lookup_frame(trend_df)
    min_y = max(trend_df[PREMIUM_COLUMN].min(), 1)
    max_y = max(trend_df[PREMIUM_COLUMN].max(), 1)
    y_tick_vals = _premium_tick_values(max_y * 1.25)
    y_tick_vals = [
        value for value in y_tick_vals if value > 0 and min_y * 0.5 <= value <= max_y * 1.3
    ]
    if not y_tick_vals:
        y_tick_vals = [max_y]

    risk_code_colors = _risk_code_color_map(risk_codes)
    fig = go.Figure()
    for risk_code in risk_codes:
        temp = trend_df[trend_df[RISK_CODE_COLUMN] == risk_code].copy()
        if temp.empty:
            continue
        fig.add_trace(_risk_code_weighted_gwp_line_trace(temp, risk_code, risk_code_colors))

    fig.update_layout(
        title="Risk Code Weighted GWP Trend Over Time",
        template="plotly_white",
        autosize=True,
        height=620,
        font=dict(color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=110, r=210, t=90, b=90),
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
            title=dict(text="Weighted GWP USD", font=dict(size=16, color="#111827")),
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
            title=dict(text="Risk Code", font=dict(size=14, color="#111827")),
            x=1.02,
            y=1,
            font=dict(size=12, color="#111827"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#e5e7eb",
            borderwidth=1,
        ),
    )
    return fig


def plot_risk_code_ulr_faceted_bubble(
    risk_df, top_n, selected_ulr_types, selected_period=None
):
    """Create one faceted bubble chart for selected weighted ULR types."""
    if risk_df.empty:
        st.warning("No risk-code data is available for the ULR diagnostic chart.")
        return None

    selected_ulr_columns = _selected_ulr_columns(risk_df, selected_ulr_types)
    if not selected_ulr_columns:
        st.warning("Select at least one ULR type to display.")
        return None

    top_risk_codes = _top_risk_codes_for_period(risk_df, top_n, selected_period)
    chart_df = risk_df[risk_df[RISK_CODE_COLUMN].isin(top_risk_codes)].copy()
    if chart_df.empty:
        st.warning("No risk-code ULR data is available for the selected filters.")
        return None

    long_df = _risk_code_ulr_long_df(chart_df, selected_ulr_columns)
    if long_df.empty:
        st.warning("No loss ratio data is available for the selected ULR filters.")
        return None

    risk_code_order = (
        _filter_period(risk_df, selected_period)
        .groupby(RISK_CODE_COLUMN)[PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index
        .tolist()
    )
    if not risk_code_order:
        risk_code_order = (
            chart_df.groupby(RISK_CODE_COLUMN)[PREMIUM_COLUMN]
            .sum()
            .sort_values(ascending=False)
            .index
            .tolist()
        )
    facet_rows = int(np.ceil(len(selected_ulr_columns) / 2))
    chart_height = _risk_code_ulr_chart_height(len(risk_code_order), facet_rows)

    x_min = max(0, long_df["WEIGHTED_ULR"].min() - 0.05)
    x_max = long_df["WEIGHTED_ULR"].max() + 0.05
    if not np.isfinite(x_max) or x_max <= x_min:
        x_max = x_min + 0.1

    period_values = sorted(long_df[PERIOD_STR_COLUMN].unique())
    initial_period = _initial_animation_period(period_values, selected_period)
    active_period_index = period_values.index(initial_period)

    fig = px.scatter(
        long_df,
        x="WEIGHTED_ULR",
        y=RISK_CODE_COLUMN,
        size=PREMIUM_COLUMN,
        color=PREMIUM_BN_COLUMN,
        facet_col="ULR_TYPE",
        facet_col_wrap=2,
        animation_frame=PERIOD_STR_COLUMN,
        animation_group=RISK_CODE_COLUMN,
        size_max=65,
        color_continuous_scale="Viridis",
        range_x=[x_min, x_max],
        hover_name=RISK_CODE_COLUMN,
        hover_data={
            PERIOD_LABEL_COLUMN: True,
            "ULR_TYPE": True,
            "ULR_DISPLAY": True,
            "WEIGHTED_GWP_LABEL": True,
            PREMIUM_COLUMN: False,
            PREMIUM_BN_COLUMN: False,
            "WEIGHTED_ULR": False,
            POLICY_COUNT_COLUMN: ":,.0f",
            ROW_COUNT_COLUMN: ":,.0f",
        },
        category_orders={
            RISK_CODE_COLUMN: risk_code_order,
            "ULR_TYPE": [ULR_LABELS[col] for col in selected_ulr_columns],
            PERIOD_STR_COLUMN: period_values,
        },
        title=f"Top {len(top_risk_codes)} Risk Code Premium Analysis by Weighted ULR Over Time",
    )
    fig = _figure_with_initial_animation_frame(fig, initial_period)
    _style_faceted_ulr_fig(
        fig,
        height=chart_height,
        y_title="Final Risk Code",
        colorbar_title="Weighted GWP ($bn)",
        y_category_order=risk_code_order,
    )
    if fig.layout.sliders:
        fig.layout.sliders[0].active = active_period_index
    return fig


def plot_broker_risk_code_matrix(
    broker_df,
    top_n_broker_groups,
    top_n_risk_codes,
    selected_ulr_types,
    selected_period=None,
):
    """Create the animated broker group x risk code ULR matrix."""
    if broker_df.empty:
        st.warning("No broker/risk-code data is available for the diagnostic matrix.")
        return None

    selected_ulr_columns = _selected_ulr_columns(broker_df, selected_ulr_types)
    if not selected_ulr_columns:
        st.warning("No selected weighted ULR column is available for the broker matrix.")
        return None
    ulr_column = selected_ulr_columns[0]
    ulr_label = ULR_LABELS.get(ulr_column, ulr_column)
    if len(selected_ulr_columns) > 1:
        st.caption(
            f"Broker matrix uses {ulr_label}. Change the ULR type selection to focus this matrix on another ULR."
        )

    latest_df = _filter_period(broker_df, selected_period)
    if latest_df.empty:
        latest_period = _latest_period(broker_df)
        latest_df = _filter_period(broker_df, latest_period)
    if latest_df.empty:
        return None

    top_brokers = (
        latest_df.groupby(BROKER_GROUP_COLUMN)[PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=False)
        .head(top_n_broker_groups)
        .index
        .tolist()
    )
    top_risk_codes = (
        latest_df.groupby(RISK_CODE_COLUMN)[PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=False)
        .head(top_n_risk_codes)
        .index
        .tolist()
    )
    df = broker_df[
        broker_df[BROKER_GROUP_COLUMN].isin(top_brokers)
        & broker_df[RISK_CODE_COLUMN].isin(top_risk_codes)
        & broker_df[ulr_column].notna()
    ].copy()
    if df.empty:
        st.warning("No broker/risk-code rows are available for the selected filters.")
        return None

    df["WEIGHTED_ULR"] = _normalise_ulr_series(df[ulr_column])
    df["WEIGHTED_ULR_PCT"] = df["WEIGHTED_ULR"] * 100
    df[PREMIUM_BN_COLUMN] = df[PREMIUM_COLUMN] / 1_000_000_000
    df["WEIGHTED_GWP_LABEL"] = df[PREMIUM_COLUMN].map(format_currency)
    df["BROKER_RISK_CODE_KEY"] = (
        df[BROKER_GROUP_COLUMN].astype(str) + " | " + df[RISK_CODE_COLUMN].astype(str)
    )

    broker_order = (
        latest_df[latest_df[BROKER_GROUP_COLUMN].isin(top_brokers)]
        .groupby(BROKER_GROUP_COLUMN)[PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=False)
        .index
        .tolist()
    )
    risk_code_order = (
        latest_df[latest_df[RISK_CODE_COLUMN].isin(top_risk_codes)]
        .groupby(RISK_CODE_COLUMN)[PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=True)
        .index
        .tolist()
    )

    hover_data = {
        RISK_CODE_COLUMN: True,
        PERIOD_LABEL_COLUMN: True,
        "WEIGHTED_GWP_LABEL": True,
        "WEIGHTED_ULR_PCT": ":.2f",
        POLICY_COUNT_COLUMN: ":,.0f",
        ROW_COUNT_COLUMN: ":,.0f",
        "BROKER_RISK_CODE_KEY": False,
        PREMIUM_COLUMN: False,
    }
    if "RAW_BROKER_NAME_COUNT" in df.columns:
        hover_data["RAW_BROKER_NAME_COUNT"] = ":,.0f"

    period_values = sorted(df[PERIOD_STR_COLUMN].unique())
    initial_period = _initial_animation_period(period_values, selected_period)
    active_period_index = period_values.index(initial_period)

    fig = px.scatter(
        df.sort_values([PERIOD_DATE_COLUMN, BROKER_GROUP_COLUMN, RISK_CODE_COLUMN]),
        x=BROKER_GROUP_COLUMN,
        y=RISK_CODE_COLUMN,
        animation_frame=PERIOD_STR_COLUMN,
        animation_group="BROKER_RISK_CODE_KEY",
        size=PREMIUM_COLUMN,
        color="WEIGHTED_ULR_PCT",
        color_continuous_scale="RdYlGn_r",
        size_max=55,
        hover_name=BROKER_GROUP_COLUMN,
        hover_data=hover_data,
        category_orders={
            BROKER_GROUP_COLUMN: broker_order,
            RISK_CODE_COLUMN: risk_code_order,
            PERIOD_STR_COLUMN: period_values,
        },
        title=f"Broker Group x Risk Code Diagnostic Matrix by {ulr_label} Over Time",
    )
    fig = _figure_with_initial_animation_frame(fig, initial_period)
    fig.update_layout(
        height=max(820, len(risk_code_order) * 46),
        template="plotly_white",
        title_font=dict(size=18, color="#000000"),
        xaxis_title="Broker Group",
        yaxis_title="Final Risk Code",
        font=dict(size=14, color="#000000"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=190, r=130, t=105, b=250),
    )
    fig.update_coloraxes(
        colorbar=dict(
            title=dict(text=f"{ulr_label} (%)", font=dict(size=14, color="#000000")),
            tickfont=dict(size=13, color="#000000"),
        )
    )
    fig.update_xaxes(
        categoryorder="array",
        categoryarray=broker_order,
        tickangle=45,
        automargin=True,
        showgrid=True,
        gridcolor="#e5e7eb",
        title_font=dict(size=15, color="#000000"),
        tickfont=dict(size=13, color="#000000"),
    )
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=risk_code_order,
        automargin=True,
        showgrid=True,
        gridcolor="#e5e7eb",
        title_font=dict(size=15, color="#000000"),
        tickfont=dict(size=13, color="#000000"),
    )
    if fig.layout.updatemenus:
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 900
        fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 400
    if fig.layout.sliders:
        fig.layout.sliders[0].active = active_period_index
        fig.layout.sliders[0].currentvalue = {
            "prefix": "Accounting Period: ",
            "font": {"size": 15, "color": "#000000"},
        }
        fig.layout.sliders[0].font = {"size": 12, "color": "#000000"}
        fig.layout.sliders[0].pad = {"t": 60}
    return fig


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


def format_percent(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.1f}%"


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
        div[data-baseweb="popover"] div,
        div[data-baseweb="popover"] ul,
        div[data-baseweb="menu"] div {
            background: #ffffff !important;
            color: #111827 !important;
        }
        div[data-baseweb="popover"] input,
        div[data-baseweb="select"] input {
            background: #ffffff !important;
            color: #111827 !important;
            caret-color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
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
        .stAlert {
            background: #eff6ff;
            color: #111827;
            border: 1px solid #bfdbfe;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _prepare_common_risk_code_data(df, require_risk_code):
    if df.empty:
        return df.copy()

    cleaned = _uppercase_columns(df)
    cleaned = _standardise_risk_code_column(cleaned)
    cleaned = clean_accounting_period(cleaned)

    premium_source = _premium_source_column(cleaned)
    if not premium_source:
        return pd.DataFrame()
    if premium_source != PREMIUM_COLUMN:
        cleaned[PREMIUM_COLUMN] = cleaned[premium_source]

    _standardise_ulr_columns(cleaned)
    numeric_cols = [PREMIUM_COLUMN, POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN] + ULR_COLUMNS
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for count_column in [POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        if count_column not in cleaned.columns:
            cleaned[count_column] = 0
        cleaned[count_column] = cleaned[count_column].fillna(0)

    required = [PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PREMIUM_COLUMN]
    if require_risk_code:
        required.append(RISK_CODE_COLUMN)
    missing = [col for col in required if col not in cleaned.columns]
    if missing:
        st.warning("Risk-code dataset is missing required column(s): " + ", ".join(missing))
        return pd.DataFrame()

    cleaned = cleaned.dropna(subset=required)
    if require_risk_code:
        cleaned[RISK_CODE_COLUMN] = (
            cleaned[RISK_CODE_COLUMN].astype("string").str.strip().str.upper()
        )
        cleaned = cleaned[~_invalid_dimension_mask(cleaned[RISK_CODE_COLUMN])].copy()

    cleaned = cleaned[cleaned[PREMIUM_COLUMN] > 0].copy()
    _normalise_reserving_segment_column(cleaned)
    return cleaned


def _uppercase_columns(df):
    cleaned = df.copy()
    cleaned.columns = [str(col).upper().strip() for col in cleaned.columns]
    if "UNNAMED: 0" in cleaned.columns:
        cleaned = cleaned.drop(columns=["UNNAMED: 0"])
    return cleaned


def _standardise_risk_code_column(df):
    cleaned = df.copy()
    if RISK_CODE_COLUMN in cleaned.columns:
        return cleaned
    for col in cleaned.columns:
        if col.upper() == "FINAL_RISK_CODE":
            cleaned = cleaned.rename(columns={col: RISK_CODE_COLUMN})
            return cleaned
    return cleaned


def _premium_source_column(df):
    for col in PREMIUM_FALLBACK_COLUMNS:
        if col in df.columns:
            return col
    st.warning(
        "Risk-code dataset is missing a weighted premium column. Expected one of: "
        + ", ".join(PREMIUM_FALLBACK_COLUMNS)
    )
    return None


def _standardise_ulr_columns(df):
    for target, alias in ULR_ALIASES.items():
        if target not in df.columns and alias in df.columns:
            df[target] = df[alias]


def clean_accounting_period(df):
    """Create period string, datetime, and display label columns."""
    if df.empty:
        return df.copy()

    cleaned = _uppercase_columns(df)
    if PERIOD_COLUMN not in cleaned.columns:
        st.warning(f"Missing required column: {PERIOD_COLUMN}")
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


def _aggregate_weighted_metrics(df, group_columns):
    if df.empty:
        return df.copy()

    grouped = (
        df.groupby(group_columns, dropna=False, as_index=False)
        .agg(
            **{
                PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum"),
                POLICY_COUNT_COLUMN: (POLICY_COUNT_COLUMN, "sum"),
                ROW_COUNT_COLUMN: (ROW_COUNT_COLUMN, "sum"),
            }
        )
        .copy()
    )

    for ulr_col in [col for col in ULR_COLUMNS if col in df.columns]:
        valid = df[df[ulr_col].notna() & (df[PREMIUM_COLUMN] > 0)].copy()
        if valid.empty:
            grouped[ulr_col] = np.nan
            continue
        valid["_ULR_X_GWP"] = valid[PREMIUM_COLUMN] * valid[ulr_col]
        ulr_grouped = (
            valid.groupby(group_columns, dropna=False, as_index=False)
            .agg(
                ULR_NUMERATOR=("_ULR_X_GWP", "sum"),
                ULR_DENOMINATOR=(PREMIUM_COLUMN, "sum"),
            )
            .copy()
        )
        ulr_grouped[ulr_col] = (
            ulr_grouped["ULR_NUMERATOR"]
            / ulr_grouped["ULR_DENOMINATOR"].replace({0: np.nan})
        )
        grouped = grouped.merge(
            ulr_grouped[group_columns + [ulr_col]],
            on=group_columns,
            how="left",
        )

    for col in ULR_COLUMNS:
        if col not in grouped.columns:
            grouped[col] = np.nan

    grouped[PREMIUM_BN_COLUMN] = grouped[PREMIUM_COLUMN] / 1_000_000_000
    grouped["WEIGHTED_GWP_LABEL"] = grouped[PREMIUM_COLUMN].map(format_currency)
    return grouped.sort_values([PERIOD_DATE_COLUMN, PREMIUM_COLUMN], ascending=[True, False])


def _risk_code_ulr_long_df(chart_df, selected_ulr_columns):
    long_df = chart_df.melt(
        id_vars=[
            RISK_CODE_COLUMN,
            PERIOD_STR_COLUMN,
            PERIOD_LABEL_COLUMN,
            PERIOD_DATE_COLUMN,
            PREMIUM_COLUMN,
            PREMIUM_BN_COLUMN,
            "WEIGHTED_GWP_LABEL",
            POLICY_COUNT_COLUMN,
            ROW_COUNT_COLUMN,
        ],
        value_vars=selected_ulr_columns,
        var_name="ULR_TYPE",
        value_name="WEIGHTED_ULR",
    )
    long_df["ULR_TYPE"] = long_df["ULR_TYPE"].map(ULR_LABELS).fillna(long_df["ULR_TYPE"])
    long_df = long_df.dropna(subset=["WEIGHTED_ULR"])
    if long_df.empty:
        return long_df
    long_df["WEIGHTED_ULR"] = _normalise_ulr_series(long_df["WEIGHTED_ULR"])
    long_df["ULR_DISPLAY"] = long_df["WEIGHTED_ULR"].map(format_ulr)
    return long_df.sort_values([PERIOD_DATE_COLUMN, RISK_CODE_COLUMN])


def _selected_ulr_columns(df, selected_ulr_types):
    available_ulrs = [col for col in ULR_COLUMNS if col in df.columns]
    selected_labels = selected_ulr_types or [ULR_LABELS[col] for col in available_ulrs]
    return [col for col in available_ulrs if ULR_LABELS.get(col, col) in selected_labels]


def _top_risk_codes_for_period(df, top_n, selected_period=None):
    if df.empty:
        return []
    period = selected_period or _latest_period(df)
    period_df = _filter_period(df, period)
    if period_df.empty:
        period_df = df.copy()
    return (
        period_df.groupby(RISK_CODE_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)
        .head(top_n)[RISK_CODE_COLUMN]
        .tolist()
    )


def _risk_code_ulr_chart_height(risk_code_count, facet_rows):
    row_height = max(360, risk_code_count * 34 + 130)
    return min(max(facet_rows * row_height + 160, 760), 2200)


def _period_lookup_frame(df):
    if df.empty:
        return pd.DataFrame(columns=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN])
    return (
        df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .drop_duplicates()
        .sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    )


def _build_interpolated_bar_frames(
    df_full, period_list, date_lookup, risk_codes, steps_between_periods
):
    frames_data = []
    for i in range(len(period_list) - 1):
        p1 = period_list[i]
        p2 = period_list[i + 1]
        d1 = df_full[df_full[PERIOD_STR_COLUMN] == p1].set_index(RISK_CODE_COLUMN)
        d2 = df_full[df_full[PERIOD_STR_COLUMN] == p2].set_index(RISK_CODE_COLUMN)
        d1 = d1.reindex(risk_codes).fillna(0)
        d2 = d2.reindex(risk_codes).fillna(0)

        for step in range(steps_between_periods):
            t = step / steps_between_periods
            temp = pd.DataFrame(
                {
                    RISK_CODE_COLUMN: risk_codes,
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
        last_temp.set_index(RISK_CODE_COLUMN)
        .reindex(risk_codes)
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
                RISK_CODE_COLUMN,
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


def _bar_race_trace(df, risk_code_colors):
    return go.Bar(
        x=df[PREMIUM_COLUMN],
        y=df["Y_POS"],
        orientation="h",
        marker=dict(
            color=[risk_code_colors[risk_code] for risk_code in df[RISK_CODE_COLUMN]],
            line=dict(color="rgba(255,255,255,0.9)", width=1),
        ),
        width=0.84,
        text=[
            f"<b>{risk_code}</b>  {format_currency(value)}"
            for risk_code, value in zip(df[RISK_CODE_COLUMN], df[PREMIUM_COLUMN])
        ],
        textposition="outside",
        textfont=dict(size=16, color="#000000"),
        cliponaxis=False,
        customdata=np.stack(
            [
                df[RISK_CODE_COLUMN],
                df[POLICY_COUNT_COLUMN],
                df[ROW_COUNT_COLUMN],
                df[PERIOD_LABEL_COLUMN],
            ],
            axis=-1,
        ),
        hovertemplate=(
            "Risk Code: %{customdata[0]}<br>"
            "Period: %{customdata[3]}<br>"
            "Weighted GWP USD: $%{x:,.0f}<br>"
            "Policy Count: %{customdata[1]:,.0f}<br>"
            "Row Count: %{customdata[2]:,.0f}"
            "<extra></extra>"
        ),
    )


def _risk_code_weighted_gwp_line_trace(df, risk_code, risk_code_colors):
    return go.Scatter(
        x=df[PERIOD_DATE_COLUMN],
        y=df[PREMIUM_COLUMN],
        mode="lines+markers",
        name=risk_code,
        line=dict(color=risk_code_colors[risk_code], width=3),
        marker=dict(size=8, color=risk_code_colors[risk_code]),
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
            "Weighted GWP USD: $%{customdata[1]:,.0f}<br>"
            "Policy Count: %{customdata[2]:,.0f}<br>"
            "Row Count: %{customdata[3]:,.0f}"
            "<extra></extra>"
        ),
    )


def _style_faceted_ulr_fig(
    fig, height, y_title, colorbar_title, y_category_order=None
):
    fig.update_layout(
        template="plotly_white",
        height=height,
        xaxis_title="Weighted ULR",
        yaxis_title=y_title,
        title_font=dict(size=18, color="#000000"),
        font=dict(size=14, color="#000000"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=220, r=90, t=95, b=90),
    )
    fig.update_coloraxes(
        colorbar=dict(
            title=dict(text=colorbar_title, font=dict(size=14, color="#000000")),
            tickfont=dict(size=13, color="#000000"),
        )
    )
    fig.for_each_xaxis(
        lambda axis: axis.update(
            tickformat=".0%",
            title_font=dict(size=15, color="#000000"),
            tickfont=dict(size=13, color="#000000"),
            gridcolor="#e5e7eb",
            zerolinecolor="#d1d5db",
        )
    )
    y_axis_updates = dict(
        title_font=dict(size=15, color="#000000"),
        tickfont=dict(size=13, color="#000000"),
        gridcolor="#e5e7eb",
        zerolinecolor="#d1d5db",
        automargin=True,
    )
    if y_category_order:
        y_axis_updates.update(
            categoryorder="array",
            categoryarray=y_category_order,
            tickmode="array",
            tickvals=y_category_order,
            ticktext=y_category_order,
            range=[-0.5, len(y_category_order) - 0.5],
        )

    fig.for_each_yaxis(lambda axis: axis.update(**y_axis_updates))
    fig.for_each_annotation(
        lambda annotation: annotation.update(
            text=annotation.text.split("=")[-1],
            font=dict(size=14, color="#000000"),
        )
    )
    if fig.layout.sliders:
        fig.layout.sliders[0].currentvalue = {
            "prefix": "Accounting Period: ",
            "font": {"size": 15, "color": "#000000"},
        }
        fig.layout.sliders[0].font = {"size": 12, "color": "#000000"}
        fig.layout.sliders[0].pad = {"t": 60}
    if fig.layout.updatemenus:
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 900
        fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 400


def _risk_code_color_map(risk_codes):
    palette = (
        px.colors.qualitative.Bold
        + px.colors.qualitative.Set3
        + px.colors.qualitative.Pastel
        + px.colors.qualitative.Safe
    )
    return {risk_code: palette[i % len(palette)] for i, risk_code in enumerate(risk_codes)}


def _premium_tick_values(max_x):
    if max_x <= 10_000_000:
        tick_step = 1_000_000
    elif max_x <= 50_000_000:
        tick_step = 5_000_000
    elif max_x <= 100_000_000:
        tick_step = 10_000_000
    elif max_x <= 500_000_000:
        tick_step = 50_000_000
    elif max_x <= 1_000_000_000:
        tick_step = 100_000_000
    elif max_x <= 5_000_000_000:
        tick_step = 250_000_000
    else:
        tick_step = 500_000_000
    return np.arange(0, max_x + tick_step, tick_step)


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
            "font": {"size": 15, "color": "#000000"},
        },
        "pad": {"t": 60},
        "x": 0.08,
        "len": 0.86,
        "font": {"size": 12, "color": "#000000"},
        "steps": slider_steps,
    }


def _normalise_ulr_value(value):
    value = float(value)
    return value / 100 if abs(value) > 3 else value


def _normalise_ulr_series(series):
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.where(numeric.abs() <= 3, numeric / 100)


def _invalid_dimension_mask(series):
    values = series.astype("string").str.strip().str.upper()
    return values.isna() | values.isin(["", "NAN", "NONE", "NULL", "UNKNOWN", "UNMAPPED"])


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


def _default_accounting_period(period_options):
    if not period_options:
        return None

    period_values = [period for period, _ in period_options]
    if DEFAULT_ACCOUNTING_PERIOD in period_values:
        return DEFAULT_ACCOUNTING_PERIOD
    return period_values[-1]


def _initial_animation_period(period_list, selected_period=None):
    if not period_list:
        return None
    if selected_period in period_list:
        return selected_period
    return period_list[-1]


def _figure_with_initial_animation_frame(fig, initial_frame_name):
    if not initial_frame_name or not fig.frames:
        return fig

    for frame in fig.frames:
        if frame.name == initial_frame_name:
            return go.Figure(data=frame.data, layout=fig.layout, frames=fig.frames)
    return fig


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


def _aggregate_portfolio_baseline_period_metrics(df):
    if df.empty:
        return df.copy()
    if PORTFOLIO_PREMIUM_COLUMN not in df.columns:
        return df.copy()
    group_columns = [PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]
    return (
        df.groupby(group_columns, dropna=False, as_index=False)
        .agg(**{PORTFOLIO_PREMIUM_COLUMN: (PORTFOLIO_PREMIUM_COLUMN, "sum")})
        .sort_values([PERIOD_DATE_COLUMN, PORTFOLIO_PREMIUM_COLUMN])
    )


def _aggregate_risk_code_period_metrics(df):
    if df.empty:
        return df.copy()
    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        RISK_CODE_COLUMN,
    ]
    return _aggregate_weighted_metrics(df, group_columns)


def _aggregate_broker_risk_code_period_metrics(df):
    if df.empty:
        return df.copy()
    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        BROKER_GROUP_COLUMN,
        RISK_CODE_COLUMN,
    ]
    return _aggregate_weighted_metrics(df, group_columns)


def _material_risk_code_df(period_df, total_gwp):
    if period_df.empty or total_gwp <= 0:
        return period_df.iloc[0:0].copy()
    return period_df[period_df[PREMIUM_COLUMN] >= total_gwp * 0.01].copy()


def _selected_period_reconciliation(portfolio_baseline_df, risk_df, period):
    period_baseline_df = _filter_period(portfolio_baseline_df, period)
    period_risk_df = _filter_period(risk_df, period)

    baseline_available = (
        not period_baseline_df.empty
        and PORTFOLIO_PREMIUM_COLUMN in period_baseline_df.columns
    )
    total_portfolio_gwp = (
        period_baseline_df[PORTFOLIO_PREMIUM_COLUMN].sum()
        if baseline_available
        else np.nan
    )
    mapped_gwp = (
        period_risk_df[PREMIUM_COLUMN].sum()
        if not period_risk_df.empty and PREMIUM_COLUMN in period_risk_df.columns
        else 0
    )

    if baseline_available and total_portfolio_gwp > 0:
        raw_gap = total_portfolio_gwp - mapped_gwp
        excluded_gwp = max(raw_gap, 0)
        mapping_coverage = mapped_gwp / total_portfolio_gwp
        reconciliation_mismatch = raw_gap < 0
    else:
        excluded_gwp = np.nan
        mapping_coverage = np.nan
        reconciliation_mismatch = False

    return {
        "baseline_available": baseline_available,
        "total_portfolio_gwp": total_portfolio_gwp,
        "mapped_gwp": mapped_gwp,
        "excluded_gwp": excluded_gwp,
        "mapping_coverage": mapping_coverage,
        "reconciliation_mismatch": reconciliation_mismatch,
    }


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


def _risk_code_premium_totals(period_risk_df):
    if period_risk_df.empty:
        return pd.DataFrame(columns=[RISK_CODE_COLUMN, PREMIUM_COLUMN, "PREMIUM_SHARE"])

    totals = (
        period_risk_df.groupby(RISK_CODE_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)
    )
    mapped_gwp = totals[PREMIUM_COLUMN].sum()
    totals["PREMIUM_SHARE"] = (
        totals[PREMIUM_COLUMN] / mapped_gwp if mapped_gwp > 0 else np.nan
    )
    return totals


def _risk_code_summary(period_risk_df, risk_totals):
    risk_source = _normalised_ulr_frame(period_risk_df)
    if (
        risk_source.empty
        or RISK_CODE_COLUMN not in risk_source.columns
        or PREMIUM_COLUMN not in risk_source.columns
    ):
        return pd.DataFrame()

    available_ulrs = [col for col in ULR_COLUMNS if col in risk_source.columns]
    if not available_ulrs:
        return pd.DataFrame()

    rows = []
    for risk_code, group in risk_source.groupby(RISK_CODE_COLUMN, dropna=False):
        row = {RISK_CODE_COLUMN: risk_code}
        row[PREMIUM_COLUMN] = pd.to_numeric(
            group[PREMIUM_COLUMN], errors="coerce"
        ).fillna(0).sum()
        for col in available_ulrs:
            row[col] = _weighted_average(group, col, PREMIUM_COLUMN)
        rows.append(row)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    if not risk_totals.empty:
        summary = summary.merge(
            risk_totals[[RISK_CODE_COLUMN, "PREMIUM_SHARE"]],
            on=RISK_CODE_COLUMN,
            how="left",
        )
    else:
        summary["PREMIUM_SHARE"] = np.nan

    summary["AVERAGE_ULR"] = summary[available_ulrs].mean(axis=1, skipna=True)
    summary["MAX_ULR"] = summary[available_ulrs].max(axis=1, skipna=True)
    summary["ALL_LOW_ULR"] = summary[available_ulrs].apply(
        lambda row: row.dropna().lt(INSIGHT_LOW_ULR).all() and row.notna().any(),
        axis=1,
    )
    return summary.sort_values(PREMIUM_COLUMN, ascending=False)


def _risk_code_detail(risk_code, risk_summary):
    rows = risk_summary[risk_summary[RISK_CODE_COLUMN] == risk_code]
    if rows.empty:
        return f"**{risk_code}**: ULR detail not available."

    row = rows.iloc[0]
    return (
        f"**{risk_code}**: premium {format_currency(row[PREMIUM_COLUMN])} "
        f"({_format_share(row['PREMIUM_SHARE'])} share); {_ulr_text(row)}."
    )


def _material_high_ulr_risk_codes(risk_summary, limit=8):
    if risk_summary.empty:
        return pd.DataFrame()
    high = risk_summary[
        (risk_summary["PREMIUM_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (risk_summary["MAX_ULR"] >= INSIGHT_HIGH_ULR)
    ].copy()
    return high.sort_values(
        ["MAX_ULR", PREMIUM_COLUMN], ascending=[False, False]
    ).head(limit)


def _monitor_risk_codes(risk_summary, limit=5):
    if risk_summary.empty:
        return pd.DataFrame()
    monitor = risk_summary[
        (risk_summary["PREMIUM_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (risk_summary["MAX_ULR"] >= INSIGHT_MONITOR_ULR)
        & (risk_summary["MAX_ULR"] < INSIGHT_HIGH_ULR)
    ].copy()
    return monitor.sort_values(
        ["MAX_ULR", PREMIUM_COLUMN], ascending=[False, False]
    ).head(limit)


def _strong_risk_code_performers(risk_summary, limit=6):
    if risk_summary.empty:
        return pd.DataFrame()
    strong = risk_summary[
        (risk_summary["PREMIUM_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & risk_summary["ALL_LOW_ULR"]
    ].copy()
    return strong.sort_values(
        ["AVERAGE_ULR", PREMIUM_COLUMN], ascending=[True, False]
    ).head(limit)


def _low_premium_high_ulr_risk_codes(risk_summary, limit=5):
    if risk_summary.empty:
        return pd.DataFrame()
    outliers = risk_summary[
        (risk_summary["PREMIUM_SHARE"] < INSIGHT_LOW_PREMIUM_SHARE)
        & (risk_summary["MAX_ULR"] >= INSIGHT_HIGH_ULR)
    ].copy()
    return outliers.sort_values(
        ["MAX_ULR", PREMIUM_COLUMN], ascending=[False, False]
    ).head(limit)


def _risk_code_growth_summary(risk_df, selected_period, risk_summary):
    trend_source = _normalised_ulr_frame(risk_df)
    available_ulrs = [col for col in ULR_COLUMNS if col in trend_source.columns]
    if (
        trend_source.empty
        or not selected_period
        or not available_ulrs
        or RISK_CODE_COLUMN not in trend_source.columns
        or PERIOD_STR_COLUMN not in trend_source.columns
        or PERIOD_DATE_COLUMN not in trend_source.columns
        or PREMIUM_COLUMN not in trend_source.columns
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
    for risk_code, group in trend_source.groupby(RISK_CODE_COLUMN, dropna=False):
        ordered = group.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
        selected_rows = ordered[ordered[PERIOD_STR_COLUMN] == selected_period]
        if selected_rows.empty:
            continue
        first = ordered.iloc[0]
        selected = selected_rows.iloc[-1]
        first_premium = first[PREMIUM_COLUMN]
        selected_premium = selected[PREMIUM_COLUMN]
        selected_ulrs = [
            selected[col] for col in available_ulrs if pd.notna(selected[col])
        ]
        if not selected_ulrs:
            continue

        summary_rows = risk_summary[risk_summary[RISK_CODE_COLUMN] == risk_code]
        if summary_rows.empty:
            share = np.nan
            summary_ulrs = {}
        else:
            summary = summary_rows.iloc[0]
            share = summary["PREMIUM_SHARE"]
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
                RISK_CODE_COLUMN: risk_code,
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
                PREMIUM_COLUMN: selected_premium,
                "PREMIUM_SHARE": share,
                **summary_ulrs,
                **ulr_changes,
            }
        )

    return pd.DataFrame(rows)


def _largest_growth_risk_codes(growth_summary, limit=5):
    if growth_summary.empty:
        return pd.DataFrame()
    growers = growth_summary[growth_summary["PREMIUM_CHANGE"] > 0].copy()
    return growers.sort_values("PREMIUM_CHANGE", ascending=False).head(limit)


def _growth_watchlist_risk_codes(growth_summary, limit=5):
    if growth_summary.empty:
        return pd.DataFrame()
    watchlist = growth_summary[
        (growth_summary["PREMIUM_CHANGE"] > 0)
        & (growth_summary["MAX_ULR_DETERIORATION"] >= INSIGHT_TREND_CHANGE)
        & (growth_summary["MAX_SELECTED_ULR"] >= INSIGHT_MONITOR_ULR)
    ].copy()
    return watchlist.sort_values(
        ["MAX_SELECTED_ULR", "MAX_ULR_DETERIORATION", "PREMIUM_CHANGE"],
        ascending=[False, False, False],
    ).head(limit)


def _broker_driver_lines(broker_df, period):
    period_broker_df = _normalised_ulr_frame(_filter_period(broker_df, period))
    if period_broker_df.empty:
        return [
            "- Broker/risk-code drilldown is not available for the selected period."
        ]

    lines = []
    largest = period_broker_df.sort_values(PREMIUM_COLUMN, ascending=False).iloc[0]
    lines.append(
        f"- Largest broker/risk-code pocket: **{largest[BROKER_GROUP_COLUMN]} / {largest[RISK_CODE_COLUMN]}** "
        f"with {format_currency(largest[PREMIUM_COLUMN])}; {_ulr_text(largest)}."
    )

    total_gwp = period_broker_df[PREMIUM_COLUMN].sum()
    material = period_broker_df[
        period_broker_df[PREMIUM_COLUMN] >= total_gwp * INSIGHT_MATERIALITY_SHARE
    ].copy()
    if not material.empty:
        material["MAX_ULR"] = material[
            [col for col in ULR_COLUMNS if col in material.columns]
        ].max(axis=1, skipna=True)
        highest = material.sort_values(
            ["MAX_ULR", PREMIUM_COLUMN], ascending=[False, False]
        ).iloc[0]
        lines.append(
            f"- Highest material broker/risk-code ULR pocket: **{highest[BROKER_GROUP_COLUMN]} / {highest[RISK_CODE_COLUMN]}** "
            f"with {format_currency(highest[PREMIUM_COLUMN])}; max ULR {format_ulr(highest['MAX_ULR'])}."
        )
    lines.append(
        "- Use this drilldown to explain broker mix; risk-code action should still focus on material high-ULR codes and segment pockets."
    )
    return lines


def _segment_driver_lines(segment_df, period, watchlist_codes, mapped_gwp):
    period_segment_df = _normalised_ulr_frame(_filter_period(segment_df, period))
    if period_segment_df.empty:
        return [
            "- Segment/risk-code drilldown is not available in this page for the selected period."
        ]

    available_ulrs = [col for col in ULR_COLUMNS if col in period_segment_df.columns]
    if not available_ulrs or not watchlist_codes:
        return ["- Segment/risk-code driver detail is not available for the current watchlist."]

    rows = []
    for risk_code in watchlist_codes:
        code_rows = period_segment_df[
            period_segment_df[RISK_CODE_COLUMN] == risk_code
        ].copy()
        if code_rows.empty:
            continue
        code_rows["MAX_ULR"] = code_rows[available_ulrs].max(axis=1, skipna=True)
        high_rows = code_rows[code_rows["MAX_ULR"] >= INSIGHT_HIGH_ULR].copy()
        source = high_rows if not high_rows.empty else code_rows
        row = source.sort_values(PREMIUM_COLUMN, ascending=False).iloc[0]
        rows.append(row)

    if not rows:
        return ["- No segment/risk-code driver rows match the current material watchlist."]

    lines = [
        "- The strongest action is usually at segment/risk-code level, not the whole risk code."
    ]
    for row in rows[:6]:
        share = row[PREMIUM_COLUMN] / mapped_gwp if mapped_gwp > 0 else np.nan
        lines.append(
            f"- **{row[RISK_CODE_COLUMN]} - {row[RESERVING_SEGMENT_COLUMN]}**: "
            f"premium {format_currency(row[PREMIUM_COLUMN])} ({_format_share(share)} of mapped GWP); "
            f"{_ulr_text(row)}."
        )
    return lines


def _risk_code_insight_text(
    portfolio_baseline_df,
    risk_df,
    broker_df,
    segment_df,
    selected_period,
    selected_reserving_segment=None,
):
    period = (
        selected_period
        or _latest_period(risk_df)
        or _latest_period(portfolio_baseline_df)
    )
    reconciliation = _selected_period_reconciliation(
        portfolio_baseline_df, risk_df, period
    )
    period_risk_df = _filter_period(risk_df, period)
    if period_risk_df.empty:
        if reconciliation["baseline_available"]:
            return _insight_markdown(
                "\n\n".join(
                    [
                        "### Risk Code Insights - Clean Business Takeaways",
                        f"**Period:** {period}",
                        f"**Reserving segment:** {selected_reserving_segment or 'All reserving segments'}",
                        f"- Total portfolio GWP is {format_currency(reconciliation['total_portfolio_gwp'])}.",
                        "- Mapped risk-code weighted GWP is not available for the selected accounting period.",
                        "- Risk-code charts use mapped weighted premium only, so they cannot be populated until mapped risk-code data is available.",
                    ]
                )
            )
        return "Risk code insights are not available for the selected accounting period."

    period_display = (
        period_risk_df[PERIOD_LABEL_COLUMN].iloc[0]
        if PERIOD_LABEL_COLUMN in period_risk_df.columns
        else period
    )
    risk_totals = _risk_code_premium_totals(period_risk_df)
    risk_summary = _risk_code_summary(period_risk_df, risk_totals)
    mapped_gwp = reconciliation["mapped_gwp"]
    total_portfolio_gwp = reconciliation["total_portfolio_gwp"]
    excluded_gwp = reconciliation["excluded_gwp"]
    mapping_coverage = reconciliation["mapping_coverage"]
    excluded_share = (
        excluded_gwp / total_portfolio_gwp
        if reconciliation["baseline_available"] and total_portfolio_gwp > 0
        else np.nan
    )
    risk_code_count = risk_totals[RISK_CODE_COLUMN].nunique() if not risk_totals.empty else 0
    top_three_share = (
        risk_totals.head(3)["PREMIUM_SHARE"].sum() if not risk_totals.empty else 0
    )
    top_five_share = (
        risk_totals.head(5)["PREMIUM_SHARE"].sum() if not risk_totals.empty else 0
    )
    top_ten_share = (
        risk_totals.head(10)["PREMIUM_SHARE"].sum() if not risk_totals.empty else 0
    )

    coverage_lines = [
        f"- Total portfolio GWP: {format_currency(total_portfolio_gwp)}.",
        f"- Mapped risk-code weighted GWP: {format_currency(mapped_gwp)}.",
        f"- Unmapped / excluded premium: {format_currency(excluded_gwp)} ({format_percent(excluded_share)} of portfolio premium).",
        f"- Mapping coverage: {format_percent(mapping_coverage)} across {risk_code_count:,} mapped risk codes.",
        "- Use this as a mapped weighted-premium view, not a perfect full-portfolio view.",
    ]
    if not reconciliation["baseline_available"]:
        coverage_lines.append(
            "- Full portfolio premium baseline is unavailable, so mapping coverage cannot be calculated."
        )
    elif reconciliation["reconciliation_mismatch"]:
        coverage_lines.append(
            "- Mapped weighted GWP is higher than the broker premium baseline; review source alignment or mapping duplication."
        )

    if risk_totals.empty:
        concentration_lines = ["- Risk-code premium concentration cannot be calculated."]
        largest_lines = ["- Largest risk-code ULR context is not available."]
    else:
        top_row = risk_totals.iloc[0]
        top_three_names = risk_totals.head(3)[RISK_CODE_COLUMN].tolist()
        concentration_lines = [
            f"- Largest risk code: **{top_row[RISK_CODE_COLUMN]}** with {format_currency(top_row[PREMIUM_COLUMN])}, {_format_share(top_row['PREMIUM_SHARE'])} of mapped weighted GWP.",
            f"- Top 3 share: {_format_share(top_three_share)}; top 5 share: {_format_share(top_five_share)}; top 10 share: {_format_share(top_ten_share)}.",
            "- Risk-code premium is more distributed than broker, placing basis, or currency; no single risk code dominates by itself.",
        ]
        largest_lines = [
            f"- {_risk_code_detail(code, risk_summary)}" for code in top_three_names
        ]
        largest_lines.append(
            "- These are important by size, but high-ULR watchlist codes drive the main review action."
        )

    monitor = _monitor_risk_codes(risk_summary)
    if monitor.empty:
        monitor_lines = ["- No material risk code sits in the 60%-70% monitor range."]
    else:
        monitor_lines = [
            "- These risk codes are large enough to matter and sit in the monitoring range, but are not severe red flags."
        ]
        for _, row in monitor.iterrows():
            monitor_lines.append(
                f"- **{row[RISK_CODE_COLUMN]}**: premium {format_currency(row[PREMIUM_COLUMN])} "
                f"({_format_share(row['PREMIUM_SHARE'])} share); {_ulr_text(row)}. "
                f"Monitor: {_max_ulr_label(row)} is {format_ulr(row['MAX_ULR'])}."
            )

    high = _material_high_ulr_risk_codes(risk_summary)
    if high.empty:
        high_lines = [
            "- No material risk code has a ULR at or above the 70% high-ULR threshold."
        ]
        high_codes = []
    else:
        high_codes = high[RISK_CODE_COLUMN].tolist()
        high_lines = [
            "- These risk codes have enough premium to matter and at least one ULR above 70%."
        ]
        for _, row in high.iterrows():
            high_lines.append(
                f"- **{row[RISK_CODE_COLUMN]}**: premium {format_currency(row[PREMIUM_COLUMN])} "
                f"({_format_share(row['PREMIUM_SHARE'])} share); {_ulr_text(row)}. "
                f"Highest view: {_max_ulr_label(row)} at {format_ulr(row['MAX_ULR'])}."
            )
        high_lines.append(
            f"- Conclusion: {', '.join(high_codes)} are the main material risk-code review list."
        )

    strong = _strong_risk_code_performers(risk_summary)
    if strong.empty:
        strong_lines = [
            "- No material risk code is below 60% across all available ULR views."
        ]
    else:
        strong_lines = [
            "- These material risk codes have all available ULR views below 60%."
        ]
        for _, row in strong.iterrows():
            strong_lines.append(
                f"- **{row[RISK_CODE_COLUMN]}**: premium {format_currency(row[PREMIUM_COLUMN])} "
                f"({_format_share(row['PREMIUM_SHARE'])} share); {_ulr_text(row)}; "
                f"average ULR {format_ulr(row['AVERAGE_ULR'])}."
            )

    outliers = _low_premium_high_ulr_risk_codes(risk_summary)
    if outliers.empty:
        outlier_lines = ["- No low-premium high-ULR risk-code outlier stands out."]
    else:
        outlier_lines = [
            "- These risk codes look poor on ULR, but premium share is below 1%, so they are secondary to the material watchlist."
        ]
        for _, row in outliers.iterrows():
            outlier_lines.append(
                f"- **{row[RISK_CODE_COLUMN]}**: premium {format_currency(row[PREMIUM_COLUMN])} "
                f"({_format_share(row['PREMIUM_SHARE'])} share); {_ulr_text(row)}."
            )

    growth_summary = _risk_code_growth_summary(risk_df, period, risk_summary)
    largest_growth = _largest_growth_risk_codes(growth_summary)
    if largest_growth.empty:
        growth_lines = ["- Premium growth detail is not available for the selected period."]
    else:
        first_period = largest_growth["FIRST_PERIOD"].iloc[0]
        growth_lines = [
            f"- Largest growth is measured from {first_period} to {period}."
        ]
        for _, row in largest_growth.iterrows():
            status = "high ULR" if row["MAX_SELECTED_ULR"] >= INSIGHT_HIGH_ULR else (
                "monitor" if row["MAX_SELECTED_ULR"] >= INSIGHT_MONITOR_ULR else "controlled"
            )
            growth_lines.append(
                f"- **{row[RISK_CODE_COLUMN]}**: premium change {_format_signed_currency(row['PREMIUM_CHANGE'])} "
                f"({_format_share(row['PREMIUM_GROWTH'])}); current premium {format_currency(row[PREMIUM_COLUMN])}; "
                f"status: {status}; current ULRs: {_ulr_text(row)}."
            )

    growth_watchlist = _growth_watchlist_risk_codes(growth_summary)
    if growth_watchlist.empty:
        trend_lines = [
            "- No material growth-plus-worsening-ULR risk-code item stands out for this period."
        ]
    else:
        trend_lines = [
            "- These risk codes grew in premium and had at least one ULR view worsen by 5+ points."
        ]
        for _, row in growth_watchlist.iterrows():
            trend_lines.append(
                f"- **{row[RISK_CODE_COLUMN]}**: premium change {_format_signed_currency(row['PREMIUM_CHANGE'])}; "
                f"max ULR deterioration {_format_signed_points(row['MAX_ULR_DETERIORATION'])}; "
                f"current ULRs: {_ulr_text(row)}; movement: {_ulr_change_text(row)}."
            )

    broker_lines = _broker_driver_lines(broker_df, period)
    segment_lines = _segment_driver_lines(segment_df, period, high_codes, mapped_gwp)
    conclusion = (
        "Overall: Risk Code Analysis has strong mapped-premium coverage and a distributed "
        "premium base. The main actions are the material high-ULR risk codes and their "
        "specific segment/risk-code pockets."
    )

    sections = [
        "### Risk Code Insights - Clean Business Takeaways",
        f"**Period:** {period_display}",
        f"**Reserving segment:** {selected_reserving_segment or 'All reserving segments'}",
        "GW = Gross Written, GE = Gross Earned, NW = Net Written, NE = Net Earned",
        "**1. Risk-code mapping coverage**",
        *coverage_lines,
        "**2. Premium is spread across many risk codes**",
        *concentration_lines,
        "**3. Largest risk codes are mostly controlled**",
        *largest_lines,
        "**4. Large risk codes to monitor**",
        *monitor_lines,
        "**5. Main material high-ULR risk-code watchlist**",
        *high_lines,
        "**6. Strong-performing material risk codes**",
        *strong_lines,
        "**7. Low-premium high-ULR outliers**",
        *outlier_lines,
        "**8. Premium growth**",
        *growth_lines,
        "**9. Growth plus worsening ULR watchlist**",
        *trend_lines,
        "**10. Broker drilldown context**",
        *broker_lines,
        "**11. Segment drilldown shows where action is needed**",
        *segment_lines,
        "**12. Final stakeholder message**",
        f"- {conclusion}",
    ]
    return _insight_markdown("\n\n".join(sections))
