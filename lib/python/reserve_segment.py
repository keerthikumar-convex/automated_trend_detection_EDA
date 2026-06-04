import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


RESERVING_SEGMENT_PREMIUM_DATASET = "RESERVING_SEGMENT_PREMIUM_BY_PERIOD"
RESERVING_SEGMENT_RISK_CODE_DATASET = (
    "RESERVING_SEGMENT_RISK_CODE_ULR_DIAGNOSTIC_SUMMARY"
)

RESERVING_SEGMENT_COLUMN = "RESERVING_SEGMENT"
RISK_CODE_COLUMN = "FINAL_RISK_CODE"
PERIOD_COLUMN = "ACCOUNTING_PERIOD"
PERIOD_STR_COLUMN = "ACCOUNTING_PERIOD_STR"
PERIOD_DATE_COLUMN = "ACCOUNTING_PERIOD_DATE"
PERIOD_LABEL_COLUMN = "ACCOUNTING_PERIOD_LABEL"
PREMIUM_COLUMN = "WEIGHTED_GWP"
PREMIUM_BN_COLUMN = "WEIGHTED_GWP_BN"
POLICY_COUNT_COLUMN = "POLICY_COUNT"
ROW_COUNT_COLUMN = "ROW_COUNT"
BROKER_COUNT_COLUMN = "BROKER_COUNT"

PREMIUM_FALLBACK_COLUMNS = [
    "WEIGHTED_GWP",
    "WEIGHTED_GROSS_WRITTEN_PREMIUM",
    "GROSS_WRITTEN_PREMIUM_ITD_BC_WEIGHTED",
    "WEIGHTED_GROSS_WRITTEN_PREMIUM_ITD_BC",
]

COUNT_COLUMNS = [
    POLICY_COUNT_COLUMN,
    ROW_COUNT_COLUMN,
    BROKER_COUNT_COLUMN,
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


def render_reserve_segment_page():
    _apply_page_style()

    st.title("Reserving Segment Analysis")
    st.caption(
        "Monitor reserving-segment premium concentration, risk-code mix, "
        "and weighted ULR hotspots over accounting periods."
    )

    with st.spinner("Loading reserving segment datasets..."):
        premium_df = prepare_reserving_segment_premium_data(
            load_dataiku_dataset(RESERVING_SEGMENT_PREMIUM_DATASET)
        )
        segment_risk_code_df = prepare_reserving_segment_risk_code_data(
            load_dataiku_dataset(RESERVING_SEGMENT_RISK_CODE_DATASET)
        )

    if premium_df.empty and segment_risk_code_df.empty:
        st.error("No Reserving Segment Analysis datasets are available.")
        st.stop()

    period_options = _period_options(premium_df, segment_risk_code_df)
    latest_period = period_options[-1][0] if period_options else None
    period_labels = {period: label for period, label in period_options}

    st.sidebar.header("Reserving Segment Filters")
    top_n_segments = st.sidebar.slider(
        "Top N reserving segments", min_value=5, max_value=40, value=20
    )
    top_n_matrix_segments = st.sidebar.slider(
        "Top N matrix segments", min_value=3, max_value=20, value=10
    )
    top_n_risk_codes = st.sidebar.slider(
        "Top N risk codes", min_value=5, max_value=40, value=20
    )
    group_other_risk_codes = st.sidebar.checkbox(
        "Group smaller risk codes as Other", value=True
    )

    selected_period = latest_period
    if period_options:
        selected_period = st.sidebar.selectbox(
            "Accounting period",
            options=[period for period, _ in period_options],
            index=len(period_options) - 1,
            format_func=lambda period: period_labels.get(period, period),
        )

    available_ulr_labels = [
        ULR_LABELS[col]
        for col in ULR_COLUMNS
        if col in segment_risk_code_df.columns
        and segment_risk_code_df[col].notna().any()
    ]
    selected_ulr_labels = []
    if available_ulr_labels:
        selected_ulr_labels = st.sidebar.multiselect(
            "Matrix ULR types",
            options=available_ulr_labels,
            default=available_ulr_labels,
        )

    with st.container():
        st.subheader("Key Metrics")
        create_reserving_segment_kpis(
            premium_df,
            segment_risk_code_df,
            selected_period,
        )

    with st.container():
        st.subheader("Reserving Segment Weighted GWP Ranking Over Time")
        ranking_fig = plot_reserving_segment_ranking_bar_race(
            premium_df, top_n_segments, selected_period
        )
        if ranking_fig:
            st.plotly_chart(ranking_fig, use_container_width=True)
        st.caption(
            "Shows which reserving segments dominate cumulative weighted GWP over time."
        )

    with st.container():
        st.subheader("Reserving Segment x Risk Code Diagnostic Matrix")
        matrix_fig = plot_segment_risk_code_matrix(
            segment_risk_code_df,
            top_n_matrix_segments,
            top_n_risk_codes,
            selected_ulr_labels,
            selected_period,
        )
        if matrix_fig:
            st.plotly_chart(matrix_fig, use_container_width=True)
        st.caption(
            "Shows which risk codes sit inside the key reserving segments and highlights high-ULR combinations."
        )

    with st.container():
        st.subheader("Reserving Segment Premium Split by Risk Code")
        split_fig = plot_reserving_segment_risk_code_split(
            segment_risk_code_df,
            top_n_matrix_segments,
            top_n_risk_codes,
            selected_period,
            group_other_risk_codes,
        )
        if split_fig:
            st.plotly_chart(split_fig, use_container_width=True)
        st.caption(
            "Shows whether each key reserving segment is concentrated in a few risk codes or spread across many."
        )

    with st.container():
        st.subheader("Reserving Segment Insights")
        st.info(
            _reserving_segment_insight_text(
                premium_df,
                segment_risk_code_df,
                selected_period,
            )
        )
        manual_notes = st.text_area(
            "Reserving Segment Notes",
            value="",
            placeholder="Add any manual notes, stakeholder comments, or investigation points here...",
            height=120,
            key="reserve_segment_manual_notes",
        )
        if manual_notes.strip():
            st.info(manual_notes)


def load_dataiku_dataset(dataset_name):
    """Read a Dataiku dataset and standardise column names."""
    try:
        import dataiku

        ds = dataiku.Dataset(dataset_name)
        df = ds.get_dataframe()
        return _uppercase_columns(df)
    except Exception as exc:
        st.warning(f"Unable to load Dataiku dataset '{dataset_name}': {exc}")
        return pd.DataFrame()


def prepare_reserving_segment_premium_data(df):
    """Clean segment-level premium data for ranking, KPIs, and insights."""
    cleaned = _prepare_common_segment_data(
        df,
        require_risk_code=False,
        filter_usd=True,
    )
    if cleaned.empty:
        return cleaned

    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        RESERVING_SEGMENT_COLUMN,
    ]
    return _aggregate_weighted_metrics(cleaned, group_columns)


def prepare_reserving_segment_risk_code_data(df):
    """Clean segment/risk-code diagnostics for matrix, split chart, and insights."""
    cleaned = _prepare_common_segment_data(
        df,
        require_risk_code=True,
        filter_usd=False,
    )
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


def create_reserving_segment_kpis(
    premium_df, segment_risk_code_df, selected_period=None
):
    """Render selected-period KPI cards without summing cumulative periods."""
    period = (
        selected_period
        or _latest_period(premium_df)
        or _latest_period(segment_risk_code_df)
    )
    period_premium_df = _filter_period(premium_df, period)
    period_risk_df = _filter_period(segment_risk_code_df, period)

    premium_total = _premium_total(period_premium_df)
    mapped_total = _premium_total(period_risk_df)
    display_total = premium_total if premium_total > 0 else mapped_total
    top_segment_df = (
        period_premium_df if not period_premium_df.empty else period_risk_df
    )

    if period_premium_df.empty:
        st.warning(
            "Segment premium dataset is unavailable for the selected period. "
            "KPI totals use mapped segment/risk-code weighted GWP where possible."
        )
    elif mapped_total > premium_total * 1.05 and premium_total > 0:
        st.warning(
            "Mapped segment/risk-code weighted GWP is materially higher than the "
            "segment premium dataset for the selected period. Review source dataset alignment."
        )

    top_segment = "N/A"
    top_segment_gwp = 0
    if not top_segment_df.empty:
        top_segment_row = (
            top_segment_df.groupby(RESERVING_SEGMENT_COLUMN, as_index=False)[
                PREMIUM_COLUMN
            ]
            .sum()
            .sort_values(PREMIUM_COLUMN, ascending=False)
            .iloc[0]
        )
        top_segment = top_segment_row[RESERVING_SEGMENT_COLUMN]
        top_segment_gwp = top_segment_row[PREMIUM_COLUMN]

    top_segment_share = (
        top_segment_gwp / display_total if display_total and display_total > 0 else np.nan
    )
    segment_count = (
        top_segment_df[RESERVING_SEGMENT_COLUMN].nunique()
        if not top_segment_df.empty
        else 0
    )
    risk_code_count = (
        period_risk_df[RISK_CODE_COLUMN].nunique()
        if not period_risk_df.empty and RISK_CODE_COLUMN in period_risk_df.columns
        else 0
    )

    highest_ulr_combo = "N/A"
    highest_ulr_value = None
    material_df = _material_segment_risk_code_df(period_risk_df, mapped_total)
    if not material_df.empty and "GW_ULR_WEIGHTED" in material_df.columns:
        ulr_rows = material_df[material_df["GW_ULR_WEIGHTED"].notna()].copy()
        if not ulr_rows.empty:
            ulr_rows["NORMALISED_ULR"] = _normalise_ulr_series(
                ulr_rows["GW_ULR_WEIGHTED"]
            )
            highest = ulr_rows.sort_values("NORMALISED_ULR", ascending=False).iloc[0]
            highest_ulr_combo = (
                f"{highest[RESERVING_SEGMENT_COLUMN]} / {highest[RISK_CODE_COLUMN]}"
            )
            highest_ulr_value = highest["NORMALISED_ULR"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Segment Weighted GWP", format_currency(display_total))
    col2.metric("Mapped Segment/Risk-Code GWP", format_currency(mapped_total))
    col3.metric("Top Reserving Segment", top_segment)
    col4.metric("Top Segment Share", format_percent(top_segment_share))

    col5, col6, col7 = st.columns(3)
    col5.metric("Number of Reserving Segments", f"{segment_count:,}")
    col6.metric("Number of Mapped Risk Codes", f"{risk_code_count:,}")
    col7.metric(
        "Highest Material GW ULR Combination",
        highest_ulr_combo,
        delta=format_ulr(highest_ulr_value) if highest_ulr_value is not None else None,
    )


def plot_reserving_segment_ranking_bar_race(
    premium_df, top_n, selected_period=None
):
    """Create an animated horizontal weighted GWP ranking chart."""
    if premium_df.empty:
        st.warning("No reserving-segment premium data is available for the ranking chart.")
        return None

    segments = _top_segments_for_period(premium_df, top_n, selected_period)
    if not segments:
        st.warning("No valid reserving segments are available for the ranking chart.")
        return None

    df = premium_df[premium_df[RESERVING_SEGMENT_COLUMN].isin(segments)].copy()
    periods = _period_lookup_frame(df)
    period_list = periods[PERIOD_STR_COLUMN].tolist()
    if not period_list:
        return None

    display_n = len(segments)
    full_grid = (
        periods.assign(KEY=1)
        .merge(
            pd.DataFrame({RESERVING_SEGMENT_COLUMN: segments, "KEY": 1}),
            on="KEY",
        )
        .drop(columns="KEY")
    )
    df_full = full_grid.merge(
        df,
        on=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PERIOD_LABEL_COLUMN,
            RESERVING_SEGMENT_COLUMN,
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
        df_full,
        period_list,
        date_lookup,
        segments,
        steps_between_periods=12,
    )
    race_df = pd.concat(frames_data, ignore_index=True)
    race_df = race_df[
        (race_df["Y_POS"] > 0) & (race_df[PREMIUM_COLUMN] > 0)
    ].copy()
    if race_df.empty:
        st.warning("No positive weighted GWP values are available for the ranking chart.")
        return None

    segment_colors = _dimension_color_map(segments)
    max_x = max(race_df[PREMIUM_COLUMN].max() * 1.35, 1)
    tick_vals = _premium_tick_values(max_x)
    tick_text = ["0" if value == 0 else format_currency(value) for value in tick_vals]
    frame_ids = race_df["FRAME_ID"].drop_duplicates().tolist()
    period_frame_map = {period: f"{period}_00" for period in period_list}

    initial_frame = frame_ids[0]
    initial_df = race_df[race_df["FRAME_ID"] == initial_frame].sort_values("Y_POS")
    initial_label = initial_df[PERIOD_LABEL_COLUMN].iloc[0]

    fig = go.Figure()
    fig.add_trace(_bar_race_trace(initial_df, segment_colors))

    frames = []
    for frame_id in frame_ids:
        temp = race_df[race_df["FRAME_ID"] == frame_id].sort_values("Y_POS")
        period_label = temp[PERIOD_LABEL_COLUMN].iloc[0]
        frames.append(
            go.Frame(
                name=frame_id,
                data=[_bar_race_trace(temp, segment_colors)],
                layout=go.Layout(
                    annotations=[_period_watermark(period_label, x=0.84, y=0.13, size=72)],
                    title_text=(
                        "Reserving Segment Weighted GWP Ranking Over Time"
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
        title=f"Reserving Segment Weighted GWP Ranking Over Time - {initial_label}",
        template="plotly_white",
        autosize=True,
        height=_ranking_chart_height(display_n),
        title_font=dict(size=20, color="#000000"),
        font=dict(size=15, color="#000000"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=120, r=140, t=105, b=135),
        xaxis=dict(
            title=dict(
                text="Weighted Gross Written Premium USD",
                font=dict(size=18, color="#000000"),
            ),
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
        sliders=[_period_slider(slider_steps)],
        showlegend=False,
    )
    return fig


def plot_segment_risk_code_matrix(
    segment_risk_code_df,
    top_n_segments,
    top_n_risk_codes,
    selected_ulr_labels,
    selected_period=None,
):
    """Create the animated faceted reserving segment x risk code ULR matrix."""
    if segment_risk_code_df.empty:
        st.warning("No segment/risk-code data is available for the diagnostic matrix.")
        return None

    selected_ulr_columns = _selected_ulr_columns(
        segment_risk_code_df, selected_ulr_labels
    )
    if not selected_ulr_columns:
        st.warning("Select at least one ULR type to display in the diagnostic matrix.")
        return None

    latest_df = _filter_period(segment_risk_code_df, selected_period)
    if latest_df.empty:
        latest_period = _latest_period(segment_risk_code_df)
        latest_df = _filter_period(segment_risk_code_df, latest_period)
    if latest_df.empty:
        return None

    top_segments = _top_segments_for_period(
        segment_risk_code_df, top_n_segments, selected_period
    )
    top_risk_codes = _top_risk_codes_for_period(
        segment_risk_code_df, top_n_risk_codes, selected_period
    )
    df = segment_risk_code_df[
        segment_risk_code_df[RESERVING_SEGMENT_COLUMN].isin(top_segments)
        & segment_risk_code_df[RISK_CODE_COLUMN].isin(top_risk_codes)
    ].copy()
    if df.empty:
        st.warning("No segment/risk-code rows are available for the selected filters.")
        return None

    segment_order = (
        latest_df[latest_df[RESERVING_SEGMENT_COLUMN].isin(top_segments)]
        .groupby(RESERVING_SEGMENT_COLUMN)[PREMIUM_COLUMN]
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
    long_df = _segment_risk_code_ulr_long_df(df, selected_ulr_columns)
    if long_df.empty:
        st.warning("No loss ratio data is available for the selected ULR filters.")
        return None

    period_order = _period_lookup_frame(long_df)[PERIOD_STR_COLUMN].tolist()
    facet_rows = int(np.ceil(len(selected_ulr_columns) / 2))
    chart_height = _segment_risk_code_matrix_height(
        len(risk_code_order), facet_rows
    )
    segment_tick_text = _wrapped_tick_labels(segment_order, max_line_chars=11)

    fig = px.scatter(
        long_df.sort_values(
            [
                PERIOD_DATE_COLUMN,
                "ULR_TYPE",
                RESERVING_SEGMENT_COLUMN,
                RISK_CODE_COLUMN,
            ]
        ),
        x=RESERVING_SEGMENT_COLUMN,
        y=RISK_CODE_COLUMN,
        facet_col="ULR_TYPE",
        facet_col_wrap=2,
        animation_frame=PERIOD_STR_COLUMN,
        animation_group="SEGMENT_RISK_CODE_ULR_KEY",
        size=PREMIUM_COLUMN,
        color="WEIGHTED_ULR_PCT",
        color_continuous_scale="RdYlGn_r",
        size_max=54,
        hover_name=RESERVING_SEGMENT_COLUMN,
        hover_data={
            RISK_CODE_COLUMN: True,
            PERIOD_LABEL_COLUMN: True,
            "ULR_TYPE": True,
            "WEIGHTED_GWP_LABEL": True,
            "WEIGHTED_ULR_PCT": ":.2f",
            POLICY_COUNT_COLUMN: ":,.0f",
            ROW_COUNT_COLUMN: ":,.0f",
            BROKER_COUNT_COLUMN: ":,.0f",
            "SEGMENT_RISK_CODE_ULR_KEY": False,
            PREMIUM_COLUMN: False,
        },
        category_orders={
            RESERVING_SEGMENT_COLUMN: segment_order,
            RISK_CODE_COLUMN: risk_code_order,
            "ULR_TYPE": [ULR_LABELS[col] for col in selected_ulr_columns],
            PERIOD_STR_COLUMN: period_order,
        },
        title="Reserving Segment x Risk Code Diagnostic Matrix by Weighted ULR Over Time",
    )
    fig.update_layout(
        height=chart_height,
        template="plotly_white",
        title_font=dict(size=18, color="#000000"),
        xaxis_title="",
        yaxis_title="Final Risk Code",
        font=dict(size=14, color="#000000"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=210, r=135, t=110, b=215),
    )
    fig.add_annotation(
        text="Reserving Segment",
        x=0.5,
        y=-0.085,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=15, color="#000000"),
    )
    fig.update_coloraxes(
        colorbar=dict(
            title=dict(text="Weighted ULR (%)", font=dict(size=14, color="#000000")),
            tickfont=dict(size=13, color="#000000"),
        )
    )
    fig.for_each_xaxis(
        lambda axis: axis.update(
            categoryorder="array",
            categoryarray=segment_order,
            tickmode="array",
            tickvals=segment_order,
            ticktext=segment_tick_text,
            tickangle=0,
            automargin=True,
            showgrid=True,
            gridcolor="#e5e7eb",
            title_text="",
            tickfont=dict(size=11, color="#000000"),
        )
    )
    fig.for_each_yaxis(
        lambda axis: axis.update(
            categoryorder="array",
            categoryarray=risk_code_order,
            automargin=True,
            showgrid=True,
            gridcolor="#e5e7eb",
            title_font=dict(size=15, color="#000000"),
            tickfont=dict(size=13, color="#000000"),
        )
    )
    fig.for_each_annotation(
        lambda annotation: annotation.update(
            text=annotation.text.split("=")[-1],
            font=dict(size=14, color="#000000"),
        )
    )
    if fig.layout.updatemenus:
        fig.layout.updatemenus[0].y = -0.115
        fig.layout.updatemenus[0].x = 0.03
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 900
        fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 400
    if fig.layout.sliders:
        fig.layout.sliders[0].currentvalue = {
            "prefix": "Accounting Period: ",
            "font": {"size": 15, "color": "#000000"},
        }
        fig.layout.sliders[0].font = {"size": 12, "color": "#000000"}
        fig.layout.sliders[0].x = 0.12
        fig.layout.sliders[0].len = 0.82
        fig.layout.sliders[0].y = -0.125
        fig.layout.sliders[0].pad = {"t": 24, "b": 4}
    return fig


def plot_reserving_segment_risk_code_split(
    segment_risk_code_df,
    top_n_segments,
    top_n_risk_codes,
    selected_period=None,
    group_small_risk_codes=True,
):
    """Create a selected-period stacked premium split by risk code."""
    if segment_risk_code_df.empty:
        st.warning("No segment/risk-code data is available for the premium split chart.")
        return None

    period = selected_period or _latest_period(segment_risk_code_df)
    period_df = _filter_period(segment_risk_code_df, period)
    if period_df.empty:
        st.warning("No segment/risk-code rows are available for the selected period.")
        return None

    top_segments = _top_segments_for_period(
        segment_risk_code_df, top_n_segments, period
    )
    df = period_df[period_df[RESERVING_SEGMENT_COLUMN].isin(top_segments)].copy()
    if df.empty:
        st.warning("No top reserving segments are available for the premium split chart.")
        return None

    top_risk_codes = (
        df.groupby(RISK_CODE_COLUMN)[PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=False)
        .head(top_n_risk_codes)
        .index
        .tolist()
    )
    if group_small_risk_codes:
        df["RISK_CODE_DISPLAY"] = df[RISK_CODE_COLUMN].where(
            df[RISK_CODE_COLUMN].isin(top_risk_codes),
            "Other Risk Codes",
        )
    else:
        df = df[df[RISK_CODE_COLUMN].isin(top_risk_codes)].copy()
        df["RISK_CODE_DISPLAY"] = df[RISK_CODE_COLUMN]

    plot_df = (
        df.groupby(
            [RESERVING_SEGMENT_COLUMN, "RISK_CODE_DISPLAY"],
            as_index=False,
        )
        .agg(
            **{
                PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum"),
                POLICY_COUNT_COLUMN: (POLICY_COUNT_COLUMN, "sum"),
                ROW_COUNT_COLUMN: (ROW_COUNT_COLUMN, "sum"),
                BROKER_COUNT_COLUMN: (BROKER_COUNT_COLUMN, "sum"),
            }
        )
    )
    if plot_df.empty:
        return None

    plot_df[PREMIUM_BN_COLUMN] = plot_df[PREMIUM_COLUMN] / 1_000_000_000
    plot_df["WEIGHTED_GWP_LABEL"] = plot_df[PREMIUM_COLUMN].map(format_currency)
    scale, unit_label = _premium_axis_scale(plot_df[PREMIUM_COLUMN].max())
    plot_df["PREMIUM_AXIS_VALUE"] = plot_df[PREMIUM_COLUMN] / scale

    segment_order = (
        plot_df.groupby(RESERVING_SEGMENT_COLUMN)[PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=True)
        .index
        .tolist()
    )
    risk_code_order = (
        plot_df.groupby("RISK_CODE_DISPLAY")[PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=False)
        .index
        .tolist()
    )
    if "Other Risk Codes" in risk_code_order:
        risk_code_order = [
            code for code in risk_code_order if code != "Other Risk Codes"
        ] + ["Other Risk Codes"]

    period_label = _period_label_for_period(period_df, period)
    color_map = _dimension_color_map(risk_code_order)
    if "Other Risk Codes" in color_map:
        color_map["Other Risk Codes"] = "#9ca3af"

    fig = px.bar(
        plot_df,
        x="PREMIUM_AXIS_VALUE",
        y=RESERVING_SEGMENT_COLUMN,
        color="RISK_CODE_DISPLAY",
        orientation="h",
        color_discrete_map=color_map,
        category_orders={
            RESERVING_SEGMENT_COLUMN: segment_order,
            "RISK_CODE_DISPLAY": risk_code_order,
        },
        hover_name=RESERVING_SEGMENT_COLUMN,
        hover_data={
            "RISK_CODE_DISPLAY": True,
            "WEIGHTED_GWP_LABEL": True,
            PREMIUM_COLUMN: False,
            PREMIUM_BN_COLUMN: ":,.2f",
            "PREMIUM_AXIS_VALUE": False,
            POLICY_COUNT_COLUMN: ":,.0f",
            ROW_COUNT_COLUMN: ":,.0f",
            BROKER_COUNT_COLUMN: ":,.0f",
            RESERVING_SEGMENT_COLUMN: False,
        },
        title=(
            f"Reserving Segment Premium Split by Top {len(top_risk_codes)} Risk Codes "
            f"- Weighted GWP USD, {period_label}"
        ),
    )
    fig.update_layout(
        height=max(720, len(segment_order) * 58),
        template="plotly_white",
        xaxis_title=f"Weighted Gross Written Premium USD ({unit_label})",
        yaxis_title="Reserving Segment",
        legend_title_text="Final Risk Code",
        title_font=dict(size=18, color="#000000"),
        font=dict(size=13, color="#000000"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=260, r=330, t=95, b=85),
        barmode="stack",
        legend=dict(
            title=dict(text="Final Risk Code", font=dict(size=14, color="#000000")),
            font=dict(size=13, color="#000000"),
            x=1.02,
            y=1,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.96)",
            bordercolor="#d1d5db",
            borderwidth=1,
            itemsizing="constant",
            itemwidth=34,
            traceorder="normal",
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#e5e7eb",
        zeroline=True,
        zerolinecolor="#d1d5db",
        title_font=dict(size=15, color="#000000"),
        tickfont=dict(size=13, color="#000000"),
    )
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=segment_order,
        automargin=True,
        title_font=dict(size=15, color="#000000"),
        tickfont=dict(size=13, color="#000000"),
    )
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


def _prepare_common_segment_data(df, require_risk_code, filter_usd):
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

    if filter_usd and "CURRENCY" in cleaned.columns:
        cleaned["CURRENCY"] = cleaned["CURRENCY"].astype("string").str.strip().str.upper()
        cleaned = cleaned[cleaned["CURRENCY"] == "USD"].copy()

    _standardise_ulr_columns(cleaned)
    numeric_cols = [PREMIUM_COLUMN] + COUNT_COLUMNS + ULR_COLUMNS
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for count_column in COUNT_COLUMNS:
        if count_column not in cleaned.columns:
            cleaned[count_column] = 0
        cleaned[count_column] = cleaned[count_column].fillna(0)

    required = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        PREMIUM_COLUMN,
    ]
    if require_risk_code:
        required.append(RISK_CODE_COLUMN)
    missing = [col for col in required if col not in cleaned.columns]
    if missing:
        st.warning(
            "Reserving-segment dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    cleaned = cleaned.dropna(subset=required)
    cleaned[RESERVING_SEGMENT_COLUMN] = (
        cleaned[RESERVING_SEGMENT_COLUMN].astype("string").str.strip()
    )
    cleaned = cleaned[
        ~_invalid_dimension_mask(cleaned[RESERVING_SEGMENT_COLUMN])
    ].copy()

    if require_risk_code:
        cleaned[RISK_CODE_COLUMN] = (
            cleaned[RISK_CODE_COLUMN].astype("string").str.strip().str.upper()
        )
        cleaned = cleaned[~_invalid_dimension_mask(cleaned[RISK_CODE_COLUMN])].copy()

    cleaned = cleaned[cleaned[PREMIUM_COLUMN] > 0].copy()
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
        "Reserving-segment dataset is missing a weighted premium column. "
        "Expected one of: " + ", ".join(PREMIUM_FALLBACK_COLUMNS)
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

    working = df.copy()
    for count_column in COUNT_COLUMNS:
        if count_column not in working.columns:
            working[count_column] = 0

    agg_spec = {
        PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum"),
        POLICY_COUNT_COLUMN: (POLICY_COUNT_COLUMN, "sum"),
        ROW_COUNT_COLUMN: (ROW_COUNT_COLUMN, "sum"),
        BROKER_COUNT_COLUMN: (BROKER_COUNT_COLUMN, "sum"),
    }
    grouped = (
        working.groupby(group_columns, dropna=False, as_index=False)
        .agg(**agg_spec)
        .copy()
    )

    for ulr_col in [col for col in ULR_COLUMNS if col in working.columns]:
        valid = working[working[ulr_col].notna() & (working[PREMIUM_COLUMN] > 0)].copy()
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
    return grouped.sort_values(
        [PERIOD_DATE_COLUMN, PREMIUM_COLUMN],
        ascending=[True, False],
    )


def _segment_risk_code_ulr_long_df(df, selected_ulr_columns):
    id_vars = [
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        PREMIUM_COLUMN,
        PREMIUM_BN_COLUMN,
        "WEIGHTED_GWP_LABEL",
        POLICY_COUNT_COLUMN,
        ROW_COUNT_COLUMN,
        BROKER_COUNT_COLUMN,
    ]
    long_df = df.melt(
        id_vars=id_vars,
        value_vars=selected_ulr_columns,
        var_name="ULR_TYPE",
        value_name="WEIGHTED_ULR",
    )
    long_df["ULR_TYPE"] = long_df["ULR_TYPE"].map(ULR_LABELS).fillna(
        long_df["ULR_TYPE"]
    )
    long_df = long_df.dropna(subset=["WEIGHTED_ULR"])
    if long_df.empty:
        return long_df
    long_df["WEIGHTED_ULR"] = _normalise_ulr_series(long_df["WEIGHTED_ULR"])
    long_df["WEIGHTED_ULR_PCT"] = long_df["WEIGHTED_ULR"] * 100
    long_df["SEGMENT_RISK_CODE_ULR_KEY"] = (
        long_df[RESERVING_SEGMENT_COLUMN].astype(str)
        + " | "
        + long_df[RISK_CODE_COLUMN].astype(str)
        + " | "
        + long_df["ULR_TYPE"].astype(str)
    )
    return long_df.sort_values(
        [PERIOD_DATE_COLUMN, "ULR_TYPE", RESERVING_SEGMENT_COLUMN, RISK_CODE_COLUMN]
    )


def _selected_ulr_columns(df, selected_ulr_labels):
    available = [
        col for col in ULR_COLUMNS if col in df.columns and df[col].notna().any()
    ]
    if not available:
        return []
    selected_labels = selected_ulr_labels or [ULR_LABELS[col] for col in available]
    return [
        col
        for col in available
        if ULR_LABELS.get(col, col) in selected_labels
    ]


def _segment_risk_code_matrix_height(risk_code_count, facet_rows):
    row_height = max(560, risk_code_count * 34 + 250)
    return min(max(facet_rows * row_height + 180, 900), 2400)


def _top_segments_for_period(df, top_n, selected_period=None):
    if df.empty:
        return []
    period = selected_period or _latest_period(df)
    period_df = _filter_period(df, period)
    if period_df.empty:
        period_df = df.copy()
    return (
        period_df.groupby(RESERVING_SEGMENT_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)
        .head(top_n)[RESERVING_SEGMENT_COLUMN]
        .tolist()
    )


def _top_risk_codes_for_period(df, top_n, selected_period=None):
    if df.empty or RISK_CODE_COLUMN not in df.columns:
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


def _period_lookup_frame(df):
    if df.empty:
        return pd.DataFrame(
            columns=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]
        )
    return (
        df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .drop_duplicates()
        .sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    )


def _build_interpolated_bar_frames(
    df_full, period_list, date_lookup, segments, steps_between_periods
):
    frames_data = []
    for i in range(len(period_list) - 1):
        p1 = period_list[i]
        p2 = period_list[i + 1]
        d1 = df_full[df_full[PERIOD_STR_COLUMN] == p1].set_index(
            RESERVING_SEGMENT_COLUMN
        )
        d2 = df_full[df_full[PERIOD_STR_COLUMN] == p2].set_index(
            RESERVING_SEGMENT_COLUMN
        )
        d1 = d1.reindex(segments).fillna(0)
        d2 = d2.reindex(segments).fillna(0)

        for step in range(steps_between_periods):
            t = step / steps_between_periods
            temp = pd.DataFrame(
                {
                    RESERVING_SEGMENT_COLUMN: segments,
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
            temp[PERIOD_LABEL_COLUMN] = pd.to_datetime(date_lookup[p1]).strftime(
                "%b %Y"
            )
            frames_data.append(temp)

    last_period = period_list[-1]
    last_temp = df_full[df_full[PERIOD_STR_COLUMN] == last_period].copy()
    last_temp = (
        last_temp.set_index(RESERVING_SEGMENT_COLUMN)
        .reindex(segments)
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
                RESERVING_SEGMENT_COLUMN,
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


def _bar_race_trace(df, segment_colors):
    return go.Bar(
        x=df[PREMIUM_COLUMN],
        y=df["Y_POS"],
        orientation="h",
        marker=dict(
            color=[
                segment_colors.get(segment, "#2563eb")
                for segment in df[RESERVING_SEGMENT_COLUMN]
            ],
            line=dict(color="rgba(255,255,255,0.9)", width=1),
        ),
        width=0.84,
        text=[
            f"<b>{segment}</b>  {format_currency(value)}"
            for segment, value in zip(
                df[RESERVING_SEGMENT_COLUMN],
                df[PREMIUM_COLUMN],
            )
        ],
        textposition="outside",
        textfont=dict(size=16, color="#000000"),
        cliponaxis=False,
        customdata=np.stack(
            [
                df[RESERVING_SEGMENT_COLUMN],
                df[POLICY_COUNT_COLUMN],
                df[ROW_COUNT_COLUMN],
                df[PERIOD_LABEL_COLUMN],
            ],
            axis=-1,
        ),
        hovertemplate=(
            "Reserving Segment: %{customdata[0]}<br>"
            "Period: %{customdata[3]}<br>"
            "Weighted GWP USD: $%{x:,.0f}<br>"
            "Policy Count: %{customdata[1]:,.0f}<br>"
            "Row Count: %{customdata[2]:,.0f}"
            "<extra></extra>"
        ),
    )


def _dimension_color_map(values):
    palette = (
        px.colors.qualitative.Bold
        + px.colors.qualitative.Set3
        + px.colors.qualitative.Pastel
        + px.colors.qualitative.Safe
    )
    return {value: palette[i % len(palette)] for i, value in enumerate(values)}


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


def _period_slider(slider_steps):
    return {
        "active": 0,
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

    periods = pd.concat(period_frames, ignore_index=True).dropna(
        subset=[PERIOD_STR_COLUMN]
    )
    periods = periods.drop_duplicates(subset=[PERIOD_STR_COLUMN])
    periods = periods.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    return list(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_LABEL_COLUMN]))


def _period_label_for_period(period_df, period):
    if not period_df.empty and PERIOD_LABEL_COLUMN in period_df.columns:
        return period_df[PERIOD_LABEL_COLUMN].iloc[0]
    return period or "Selected Period"


def _premium_total(df):
    if df.empty or PREMIUM_COLUMN not in df.columns:
        return 0
    return df[PREMIUM_COLUMN].sum()


def _premium_axis_scale(max_value):
    if pd.isna(max_value) or max_value >= 1_000_000_000:
        return 1_000_000_000, "$bn"
    if max_value >= 1_000_000:
        return 1_000_000, "$m"
    return 1, "$"


def _wrapped_tick_labels(values, max_line_chars):
    labels = []
    for value in values:
        words = str(value).split()
        lines = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and len(candidate) > max_line_chars:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        labels.append("<br>".join(lines) if lines else str(value))
    return labels


def _ranking_chart_height(segment_count):
    return min(max(segment_count * 38 + 360, 820), 1500)


def _material_segment_risk_code_df(period_df, total_gwp):
    if period_df.empty or total_gwp <= 0:
        return period_df.iloc[0:0].copy()
    return period_df[period_df[PREMIUM_COLUMN] >= total_gwp * 0.01].copy()


def _insight_bullets(items):
    escaped_items = [item.replace("$", "\\$") for item in items]
    return "\n\n".join(f"- {item}" for item in escaped_items)


def _reserving_segment_insight_text(
    premium_df, segment_risk_code_df, selected_period
):
    period = (
        selected_period
        or _latest_period(premium_df)
        or _latest_period(segment_risk_code_df)
    )
    period_premium_df = _filter_period(premium_df, period)
    period_risk_df = _filter_period(segment_risk_code_df, period)
    if period_premium_df.empty and period_risk_df.empty:
        return "Reserving segment insights are not available for the selected accounting period."

    period_display = _period_label_for_period(
        period_premium_df if not period_premium_df.empty else period_risk_df,
        period,
    )
    premium_total = _premium_total(period_premium_df)
    mapped_total = _premium_total(period_risk_df)
    display_total = premium_total if premium_total > 0 else mapped_total

    source_df = period_premium_df if not period_premium_df.empty else period_risk_df
    segment_totals = (
        source_df.groupby(RESERVING_SEGMENT_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)
    )
    top_segment_row = segment_totals.iloc[0] if not segment_totals.empty else None
    top_five_share = (
        segment_totals.head(5)[PREMIUM_COLUMN].sum() / display_total
        if display_total > 0 and not segment_totals.empty
        else 0
    )

    bullets = [
        f"Period: {period_display}",
        f"Total reserving-segment weighted GWP is {format_currency(display_total)}.",
        f"Mapped segment/risk-code weighted GWP is {format_currency(mapped_total)}.",
        "WEIGHTED_GWP is cumulative by accounting period, so metrics and split charts use the selected period only.",
    ]

    if top_segment_row is not None:
        top_segment_share = (
            top_segment_row[PREMIUM_COLUMN] / display_total
            if display_total > 0
            else np.nan
        )
        bullets.extend(
            [
                f"Top reserving segment is {top_segment_row[RESERVING_SEGMENT_COLUMN]} with {format_currency(top_segment_row[PREMIUM_COLUMN])}.",
                f"Top reserving segment share is {format_percent(top_segment_share)}.",
                f"Top five reserving segments account for {top_five_share:.1%} of selected-period weighted GWP.",
            ]
        )

    if period_premium_df.empty:
        bullets.append(
            "Segment premium ranking is unavailable for this period, so totals rely on mapped segment/risk-code data."
        )
    elif mapped_total > premium_total * 1.05 and premium_total > 0:
        bullets.append(
            "Mapped segment/risk-code weighted GWP is higher than the segment premium dataset, indicating a source alignment or mapping duplication issue."
        )

    bullets.extend(_risk_code_mix_insight_bullets(period_risk_df, mapped_total))

    high_priority = _high_premium_high_ulr_combinations(period_risk_df, mapped_total)
    if high_priority:
        bullets.append(
            f"Combinations {', '.join(high_priority)} combine high mapped weighted GWP with elevated GW ULR and should be prioritised for review."
        )
    else:
        bullets.append(
            "No material segment/risk-code combination is simultaneously in the highest mapped premium group and elevated GW ULR group for the selected period."
        )

    concentration_text = (
        "Mapped premium is concentrated in a small number of reserving segments."
        if top_five_share >= 0.65
        else "Mapped premium is more distributed across the selected-period reserving segment base."
    )
    bullets.append(concentration_text)
    bullets.append(
        "Matrix and split visuals should be interpreted as mapped risk-code views, not full portfolio totals."
    )
    bullets.append(
        "Treat small-premium, high-ULR combinations as watchlist items rather than immediate priority unless their mapped weighted GWP is material."
    )
    return _insight_bullets(bullets)


def _risk_code_mix_insight_bullets(period_risk_df, mapped_total):
    if period_risk_df.empty:
        return [
            "Risk-code mix insights are not available because the segment/risk-code diagnostic dataset is missing or empty for the selected period."
        ]

    largest = period_risk_df.sort_values(PREMIUM_COLUMN, ascending=False).iloc[0]
    bullets = [
        f"Largest segment/risk-code combination is {largest[RESERVING_SEGMENT_COLUMN]} / {largest[RISK_CODE_COLUMN]} with {format_currency(largest[PREMIUM_COLUMN])}."
    ]

    segment_totals = (
        period_risk_df.groupby(RESERVING_SEGMENT_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)
    )
    if not segment_totals.empty:
        top_segment = segment_totals.iloc[0][RESERVING_SEGMENT_COLUMN]
        top_segment_rows = period_risk_df[
            period_risk_df[RESERVING_SEGMENT_COLUMN] == top_segment
        ]
        risk_totals = (
            top_segment_rows.groupby(RISK_CODE_COLUMN, as_index=False)[PREMIUM_COLUMN]
            .sum()
            .sort_values(PREMIUM_COLUMN, ascending=False)
        )
        if not risk_totals.empty:
            top_risk = risk_totals.iloc[0]
            segment_total = risk_totals[PREMIUM_COLUMN].sum()
            risk_share = (
                top_risk[PREMIUM_COLUMN] / segment_total if segment_total > 0 else np.nan
            )
            bullets.append(
                f"Within {top_segment}, the largest risk code is {top_risk[RISK_CODE_COLUMN]} at {format_percent(risk_share)} of mapped segment premium."
            )

    material_df = _material_segment_risk_code_df(period_risk_df, mapped_total)
    if not material_df.empty and "GW_ULR_WEIGHTED" in material_df.columns:
        ulr_rows = material_df[material_df["GW_ULR_WEIGHTED"].notna()].copy()
        if not ulr_rows.empty:
            ulr_rows["NORMALISED_ULR"] = _normalise_ulr_series(
                ulr_rows["GW_ULR_WEIGHTED"]
            )
            highest = ulr_rows.sort_values("NORMALISED_ULR", ascending=False).iloc[0]
            bullets.append(
                f"Highest material segment/risk-code GW ULR combination is {highest[RESERVING_SEGMENT_COLUMN]} / {highest[RISK_CODE_COLUMN]} at {format_ulr(highest['NORMALISED_ULR'])}."
            )
    return bullets


def _high_premium_high_ulr_combinations(period_risk_df, total_gwp):
    if (
        period_risk_df.empty
        or total_gwp <= 0
        or "GW_ULR_WEIGHTED" not in period_risk_df.columns
    ):
        return []

    df = period_risk_df[period_risk_df["GW_ULR_WEIGHTED"].notna()].copy()
    if df.empty:
        return []
    df["NORMALISED_ULR"] = _normalise_ulr_series(df["GW_ULR_WEIGHTED"])
    premium_threshold = max(total_gwp * 0.05, df[PREMIUM_COLUMN].quantile(0.75))
    ulr_threshold = df["NORMALISED_ULR"].quantile(0.75)
    combos = (
        df[
            (df[PREMIUM_COLUMN] >= premium_threshold)
            & (df["NORMALISED_ULR"] >= ulr_threshold)
        ]
        .sort_values(PREMIUM_COLUMN, ascending=False)
        .head(5)
        .apply(
            lambda row: f"{row[RESERVING_SEGMENT_COLUMN]} / {row[RISK_CODE_COLUMN]}",
            axis=1,
        )
        .tolist()
    )
    return combos
