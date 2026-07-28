"""Reserving KPI Analysis page and pure data-preparation helpers.

The prepared Dataiku KPI dataset is the source of truth for reserving amounts.
Ratios remain decimal ratios internally and are calculated from summed amounts.
"""

import re

import numpy as np
import pandas as pd


RESERVING_KPI_DATASET = "RECON_ADS_RESERVING_RESULTS_RESERVING_KPIS"
IBNR_BURN_RATE_DATASET = "GW_IBNR_BURN_RATE_Q2_2026_VS_Q4_2025"
SURVIVAL_RATIO_DATASET = "GW_SURVIVAL_RATIO_Q2_2026_VS_Q4_2025"
RESERVE_OVER_TIME_DATASET = "RESERVE_OVER_TIME_GE_NE_Q4_2025_VS_Q1_2026"
GW_SURVIVAL_RATIO_DATASET = SURVIVAL_RATIO_DATASET
ALL_RESERVING_SEGMENTS = "All reserving segments"
ENTITY_COLUMN = "ENTITY"
RESERVING_SEGMENT_COLUMN = "RESERVING_SEGMENT"
UNDERWRITING_PERIOD_COLUMN = "UNDERWRITING_PERIOD"
PERIOD_SORT_COLUMN = "_UNDERWRITING_PERIOD_SORT"
PERIOD_DISPLAY_COLUMN = "_UNDERWRITING_PERIOD_DISPLAY"
DIMENSION_COLUMNS = [
    ENTITY_COLUMN,
    RESERVING_SEGMENT_COLUMN,
    UNDERWRITING_PERIOD_COLUMN,
]
IBNR_BURN_RATE_AMOUNT_COLUMNS = [
    "GW_INCURRED_CLAIMS_T",
    "GW_INCURRED_CLAIMS_T_MINUS_1",
    "GW_TOTAL_IBNR_T_MINUS_1",
]
IBNR_BURN_RATE_MOVEMENT_COLUMN = "GW_INCURRED_CLAIMS_MOVEMENT"
IBNR_BURN_RATE_PERCENT_COLUMN = "GW_IBNR_BURN_RATE_PCT"
IBNR_BURN_RATE_RATIO_COLUMN = "GW_IBNR_BURN_RATE"
IBNR_BURN_RATE_NORMALISED_COLUMN = "_GW_IBNR_BURN_RATE_RATIO"
IBNR_BURN_RATE_REQUIRED_COLUMNS = [*DIMENSION_COLUMNS, *IBNR_BURN_RATE_AMOUNT_COLUMNS]
SURVIVAL_RATIO_METADATA_COLUMNS = [
    "CURRENT_PROCESSING_RUN_ID",
    "CURRENT_SNAPSHOT_DATE",
    "PREVIOUS_PROCESSING_RUN_ID",
    "PREVIOUS_SNAPSHOT_DATE",
]
RESERVE_OVER_TIME_METADATA_COLUMNS = [
    "T_PROCESSING_RUN_ID",
    "T_SNAPSHOT_DATE",
    "T_PLUS_1_PROCESSING_RUN_ID",
    "T_PLUS_1_SNAPSHOT_DATE",
    "T_PLUS_2_PROCESSING_RUN_ID",
    "T_PLUS_2_SNAPSHOT_DATE",
]
DEFAULT_IBNR_BURN_BASIS = "Gross Written"
IBNR_BURN_BASIS_CONFIG = {
    "Gross Written": {
        "short_code": "GW",
        "label": "Gross Written",
        "current_incurred": "GW_INCURRED_CLAIMS_T",
        "previous_incurred": "GW_INCURRED_CLAIMS_T_MINUS_1",
        "previous_ibnr": "GW_TOTAL_IBNR_T_MINUS_1",
        "movement": "GW_INCURRED_CLAIMS_MOVEMENT",
        "rate": "GW_IBNR_BURN_RATE",
        "rate_pct": "GW_IBNR_BURN_RATE_PCT",
        "current_incurred_count": "GW_CURRENT_INCURRED_ROW_COUNT",
        "previous_incurred_count": "GW_PREVIOUS_INCURRED_ROW_COUNT",
        "previous_ibnr_count": "GW_PREVIOUS_TOTAL_IBNR_ROW_COUNT",
        "chart_title": "Gross Written IBNR Burn Rate by Underwriting Period",
    },
    "Gross Earned": {
        "short_code": "GE",
        "label": "Gross Earned",
        "current_incurred": "GE_INCURRED_CLAIMS_T",
        "previous_incurred": "GE_INCURRED_CLAIMS_T_MINUS_1",
        "previous_ibnr": "GE_TOTAL_IBNR_T_MINUS_1",
        "movement": "GE_INCURRED_CLAIMS_MOVEMENT",
        "rate": "GE_IBNR_BURN_RATE",
        "rate_pct": "GE_IBNR_BURN_RATE_PCT",
        "current_incurred_count": "GE_CURRENT_INCURRED_ROW_COUNT",
        "previous_incurred_count": "GE_PREVIOUS_INCURRED_ROW_COUNT",
        "previous_ibnr_count": "GE_PREVIOUS_TOTAL_IBNR_ROW_COUNT",
        "chart_title": "Gross Earned IBNR Burn Rate by Underwriting Period",
    },
    "Net Written": {
        "short_code": "NW",
        "label": "Net Written",
        "current_incurred": "NW_INCURRED_CLAIMS_T",
        "previous_incurred": "NW_INCURRED_CLAIMS_T_MINUS_1",
        "previous_ibnr": "NW_TOTAL_IBNR_T_MINUS_1",
        "movement": "NW_INCURRED_CLAIMS_MOVEMENT",
        "rate": "NW_IBNR_BURN_RATE",
        "rate_pct": "NW_IBNR_BURN_RATE_PCT",
        "current_incurred_count": "NW_CURRENT_INCURRED_ROW_COUNT",
        "previous_incurred_count": "NW_PREVIOUS_INCURRED_ROW_COUNT",
        "previous_ibnr_count": "NW_PREVIOUS_TOTAL_IBNR_ROW_COUNT",
        "chart_title": "Net Written IBNR Burn Rate by Underwriting Period",
    },
    "Net Earned": {
        "short_code": "NE",
        "label": "Net Earned",
        "current_incurred": "NE_INCURRED_CLAIMS_T",
        "previous_incurred": "NE_INCURRED_CLAIMS_T_MINUS_1",
        "previous_ibnr": "NE_TOTAL_IBNR_T_MINUS_1",
        "movement": "NE_INCURRED_CLAIMS_MOVEMENT",
        "rate": "NE_IBNR_BURN_RATE",
        "rate_pct": "NE_IBNR_BURN_RATE_PCT",
        "current_incurred_count": "NE_CURRENT_INCURRED_ROW_COUNT",
        "previous_incurred_count": "NE_PREVIOUS_INCURRED_ROW_COUNT",
        "previous_ibnr_count": "NE_PREVIOUS_TOTAL_IBNR_ROW_COUNT",
        "chart_title": "Net Earned IBNR Burn Rate by Underwriting Period",
    },
}
IBNR_BURN_BASIS_OPTIONS = tuple(IBNR_BURN_BASIS_CONFIG)
DEFAULT_SURVIVAL_RATIO_BASIS = "Gross Written"
SURVIVAL_RATIO_BASIS_CONFIG = {
    "Gross Written": {
        "short_code": "GW",
        "label": "Gross Written",
        "reserve": "GW_TOTAL_IBNR_T",
        "paid_current": "GW_PAID_CLAIMS_T",
        "paid_previous": "GW_PAID_CLAIMS_T_MINUS_1",
        "paid_movement": "GW_PAID_CLAIMS_MOVEMENT",
        "ratio": "GW_SURVIVAL_RATIO",
        "chart_title": "Gross Written Survival Ratio by Underwriting Period",
    },
    "Gross Earned": {
        "short_code": "GE",
        "label": "Gross Earned",
        "reserve": "GE_TOTAL_IBNR_T",
        "paid_current": "GE_PAID_CLAIMS_T",
        "paid_previous": "GE_PAID_CLAIMS_T_MINUS_1",
        "paid_movement": "GE_PAID_CLAIMS_MOVEMENT",
        "ratio": "GE_SURVIVAL_RATIO",
        "chart_title": "Gross Earned Survival Ratio by Underwriting Period",
    },
    "Net Written": {
        "short_code": "NW",
        "label": "Net Written",
        "reserve": "NW_TOTAL_IBNR_T",
        "paid_current": "NW_PAID_CLAIMS_T",
        "paid_previous": "NW_PAID_CLAIMS_T_MINUS_1",
        "paid_movement": "NW_PAID_CLAIMS_MOVEMENT",
        "ratio": "NW_SURVIVAL_RATIO",
        "chart_title": "Net Written Survival Ratio by Underwriting Period",
    },
    "Net Earned": {
        "short_code": "NE",
        "label": "Net Earned",
        "reserve": "NE_TOTAL_IBNR_T",
        "paid_current": "NE_PAID_CLAIMS_T",
        "paid_previous": "NE_PAID_CLAIMS_T_MINUS_1",
        "paid_movement": "NE_PAID_CLAIMS_MOVEMENT",
        "ratio": "NE_SURVIVAL_RATIO",
        "chart_title": "Net Earned Survival Ratio by Underwriting Period",
    },
}
SURVIVAL_RATIO_BASIS_OPTIONS = tuple(SURVIVAL_RATIO_BASIS_CONFIG)
DEFAULT_RESERVE_OVER_TIME_BASIS = "Gross Earned"
RESERVE_OVER_TIME_BASIS_CONFIG = {
    "Gross Earned": {
        "short_code": "GE",
        "label": "Gross Earned",
        "ultimate_t": "GE_ULTIMATE_CLAIMS_T",
        "premium_t": "GEP_T",
        "ulr_t": "GE_ULR_T",
        "ultimate_t1": "GE_ULTIMATE_CLAIMS_T_PLUS_1",
        "premium_t1": "GEP_T_PLUS_1",
        "ulr_t1": "GE_ULR_T_PLUS_1",
        "ultimate_t2": "GE_ULTIMATE_CLAIMS_T_PLUS_2",
        "premium_t2": "GEP_T_PLUS_2",
        "ulr_t2": "GE_ULR_T_PLUS_2",
        "ratio_t1": "GE_RESERVE_OVER_TIME_T_VS_T_PLUS_1",
        "ratio_t2": "GE_RESERVE_OVER_TIME_T_VS_T_PLUS_2",
        "chart_title": "Gross Earned Reserve Over Time by Underwriting Period",
    },
    "Net Earned": {
        "short_code": "NE",
        "label": "Net Earned",
        "ultimate_t": "NE_ULTIMATE_CLAIMS_T",
        "premium_t": "NEP_T",
        "ulr_t": "NE_ULR_T",
        "ultimate_t1": "NE_ULTIMATE_CLAIMS_T_PLUS_1",
        "premium_t1": "NEP_T_PLUS_1",
        "ulr_t1": "NE_ULR_T_PLUS_1",
        "ultimate_t2": "NE_ULTIMATE_CLAIMS_T_PLUS_2",
        "premium_t2": "NEP_T_PLUS_2",
        "ulr_t2": "NE_ULR_T_PLUS_2",
        "ratio_t1": "NE_RESERVE_OVER_TIME_T_VS_T_PLUS_1",
        "ratio_t2": "NE_RESERVE_OVER_TIME_T_VS_T_PLUS_2",
        "chart_title": "Net Earned Reserve Over Time by Underwriting Period",
    },
}
RESERVE_OVER_TIME_BASIS_OPTIONS = tuple(RESERVE_OVER_TIME_BASIS_CONFIG)
CURRENT_RESERVE_PERIOD = "2026 Q2"
PREVIOUS_RESERVE_PERIOD = "2025 Q4"
CURRENT_PROCESSING_RUN_ID = "1783345265448"
PREVIOUS_PROCESSING_RUN_ID = "1767955815771"
RESERVING_ULR_VIEW_OPTIONS = {
    "Gross Written ULR": {
        "prefix": "GW",
        "premium_col": "GWP",
        "ultimate_col": "GW Ult",
        "ulr_col": "GW ULR",
        "gibner_col": "GW IBNER + IBNYR",
        "sibner_col": "GW SIBNER + GIBNER Total",
        "major_event_col": "GW SIBNER + GIBNER ME",
    },
    "Gross Earned ULR": {
        "prefix": "GE",
        "premium_col": "GEP",
        "ultimate_col": "GE Ult",
        "ulr_col": "GE ULR",
        "gibner_col": "GE IBNER + IBNYR",
        "sibner_col": "GE SIBNER + GIBNER Total",
        "major_event_col": "GE SIBNER + GIBNER ME",
    },
    "Net Written ULR": {
        "prefix": "NW",
        "premium_col": "NWP",
        "ultimate_col": "NW Ult",
        "ulr_col": "NW ULR",
        "gibner_col": "NW IBNER + IBNYR",
        "sibner_col": "NW SIBNER + GIBNER Total",
        "major_event_col": "NW SIBNER + GIBNER ME",
    },
    "Net Earned ULR": {
        "prefix": "NE",
        "premium_col": "NEP",
        "ultimate_col": "NE Ult",
        "ulr_col": "NE ULR",
        "gibner_col": "NE IBNER + IBNYR",
        "sibner_col": "NE SIBNER + GIBNER Total",
        "major_event_col": "NE SIBNER + GIBNER ME",
    },
}

RESERVING_COMPONENTS = (
    {
        "key": "gibner",
        "label": "GIBNER",
        "trace_name": "GIBNER % of Ultimate Claims",
        "metric_column": "gibner_ratio",
        "amount_metric_column": "gibner_amount",
        "line": {"color": "#1f4e79", "width": 3, "dash": "solid"},
        "marker": {"size": 8, "symbol": "circle"},
    },
    {
        "key": "sibner",
        "label": "SIBNER",
        "trace_name": "SIBNER % of Ultimate Claims",
        "metric_column": "sibner_ratio",
        "amount_metric_column": "sibner_amount",
        "line": {"color": "#0f766e", "width": 3, "dash": "dash"},
        "marker": {"size": 8, "symbol": "diamond"},
    },
    {
        "key": "major_event",
        "label": "Major Event",
        "trace_name": "Major Event % of Ultimate Claims",
        "metric_column": "major_event_ratio",
        "amount_metric_column": "major_event_amount",
        "line": {"color": "#d97706", "width": 3, "dash": "dot"},
        "marker": {"size": 8, "symbol": "square"},
    },
)

def render_reserving_kpi_page():
    """Render the dedicated reserving KPI trend and diagnostic page."""
    import streamlit as st

    from risk_code import _apply_page_style

    _apply_page_style()
    st.title("Reserving KPI Analysis")
    st.caption(
        "Review GIBNER, SIBNER and Major Event development across underwriting periods. "
        "Major Event is shown separately but is already included within SIBNER."
    )

    with st.spinner("Loading reserving KPI dataset..."):
        raw_df = load_reserving_kpi_dataset(RESERVING_KPI_DATASET)
    if raw_df.empty:
        st.error(
            "Unable to load RECON_ADS_RESERVING_RESULTS_RESERVING_KPIS. "
            "Confirm that the dataset exists and is accessible in the live Dataiku project."
        )
        return

    prepared_df = prepare_reserving_kpi_data(raw_df)
    dimension_errors = validate_reserving_kpi_data(prepared_df)
    if dimension_errors:
        st.error("Reserving KPI data is not ready: " + " ".join(dimension_errors))
        return

    st.sidebar.header("Reserving KPI Filters")
    selected_segment = st.sidebar.selectbox(
        "Reserving segment",
        options=[ALL_RESERVING_SEGMENTS, *reserving_segment_options(prepared_df)],
        index=0,
        key="reserving_kpi_reserving_segment",
    )
    selected_ulr_view = st.sidebar.selectbox(
        "ULR basis",
        options=list(RESERVING_ULR_VIEW_OPTIONS),
        index=0,
        key="reserving_kpi_ulr_basis",
    )
    selected_scope_df = filter_reserving_segment(prepared_df, selected_segment)
    selection_errors = validate_reserving_kpi_data(selected_scope_df, selected_ulr_view)
    if selection_errors:
        st.error("Selected reserving KPI view is not available: " + " ".join(selection_errors))
        return

    view_config = RESERVING_ULR_VIEW_OPTIONS[selected_ulr_view]
    period_metrics = aggregate_period_metrics(selected_scope_df, view_config)
    if period_metrics.empty:
        st.info("No reserving KPI rows are available for the selected scope.")
        return

    latest_metrics = period_metrics.iloc[-1]
    st.subheader("Key Metrics")
    cards = st.columns(6)
    cards[0].metric("Latest underwriting period", latest_metrics[PERIOD_DISPLAY_COLUMN])
    cards[1].metric("Selected Ultimate Claims", format_currency(latest_metrics["ultimate"]))
    cards[2].metric("Selected ULR", format_percent(latest_metrics["ulr"]))
    cards[3].metric(
        "GIBNER % of Ultimate Claims",
        format_percent(latest_metrics["gibner_ratio"]),
    )
    cards[4].metric(
        "SIBNER % of Ultimate Claims",
        format_percent(latest_metrics["sibner_ratio"]),
    )
    cards[5].metric(
        "Major Event % of Ultimate Claims",
        format_percent(latest_metrics["major_event_ratio"]),
    )

    st.subheader("Reserving KPI Detail")
    render_reserving_kpi_detail_table(
        build_reserving_kpi_detail_table(selected_scope_df, view_config)
    )

    st.subheader("Reserving KPI Trends")
    st.caption(
        "GIBNER, SIBNER and Major Event as a percentage of Ultimate Claims across "
        "underwriting periods."
    )
    st.plotly_chart(
        plot_reserving_kpi_trend(period_metrics, selected_ulr_view),
        use_container_width=True,
        theme=None,
    )

    render_ibnr_burn_rate_section(selected_segment)
    render_survival_ratio_section(selected_segment)
    render_reserve_over_time_section(selected_segment)

    render_reserving_formula_expander()


def load_reserving_kpi_dataset(dataset_name):
    """Load the live Dataiku dataset without creating a local substitute connection."""
    try:
        import dataiku

        return dataiku.Dataset(dataset_name).get_dataframe()
    except Exception:
        return pd.DataFrame()


def load_ibnr_burn_rate_dataset():
    """Load the prepared Gross Written IBNR burn-rate dataset from Dataiku."""
    return load_reserving_kpi_dataset(IBNR_BURN_RATE_DATASET)


def load_gw_survival_ratio_dataset():
    """Load the prepared multi-basis Survival Ratio dataset."""
    return load_survival_ratio_dataset()


def load_survival_ratio_dataset():
    """Load the prepared multi-basis Survival Ratio dataset."""
    return load_reserving_kpi_dataset(SURVIVAL_RATIO_DATASET)


def load_reserve_over_time_dataset():
    """Load the prepared earned-basis Reserve Over Time dataset."""
    return load_reserving_kpi_dataset(RESERVE_OVER_TIME_DATASET)


def prepare_reserving_kpi_data(df):
    """Canonicalise columns, coerce amount fields, and retain sortable periods."""
    if df is None or df.empty:
        return pd.DataFrame()

    prepared = _canonicalise_expected_columns(df.copy())
    for column in _expected_numeric_columns():
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    if UNDERWRITING_PERIOD_COLUMN in prepared.columns:
        period_info = prepared[UNDERWRITING_PERIOD_COLUMN].map(_underwriting_period_info)
        prepared[PERIOD_SORT_COLUMN] = period_info.map(lambda value: value[0])
        prepared[PERIOD_DISPLAY_COLUMN] = period_info.map(lambda value: value[1])
    return prepared


def prepare_ibnr_burn_rate_data(df):
    """Standardise the prepared burn-rate data without deriving raw reserving values.

    The source percentage is retained as a normalised decimal for row-level diagnostics.
    Displayed values are recalculated from summed incurred claims and IBNR amounts.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    expected_columns = set(DIMENSION_COLUMNS) | set(_all_ibnr_burn_rate_source_columns()) | {
        "CURRENT_PROCESSING_RUN_ID",
        "PREVIOUS_PROCESSING_RUN_ID",
        "CURRENT_SNAPSHOT_DATE",
        "PREVIOUS_SNAPSHOT_DATE",
    }
    prepared = _canonicalise_columns(df.copy(), expected_columns)
    for column in _all_ibnr_burn_rate_source_columns():
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    if IBNR_BURN_RATE_PERCENT_COLUMN in prepared.columns:
        # This prepared source column stores percentage points, e.g. 50.0 for 50%.
        prepared[IBNR_BURN_RATE_NORMALISED_COLUMN] = (
            prepared[IBNR_BURN_RATE_PERCENT_COLUMN] / 100
        )
    elif IBNR_BURN_RATE_RATIO_COLUMN in prepared.columns:
        # The alternative source column is already a decimal ratio.
        prepared[IBNR_BURN_RATE_NORMALISED_COLUMN] = prepared[IBNR_BURN_RATE_RATIO_COLUMN]

    if UNDERWRITING_PERIOD_COLUMN in prepared.columns:
        period_info = prepared[UNDERWRITING_PERIOD_COLUMN].map(_underwriting_period_info)
        prepared[PERIOD_SORT_COLUMN] = period_info.map(lambda value: value[0])
        prepared[PERIOD_DISPLAY_COLUMN] = period_info.map(lambda value: value[1])
    return prepared


def prepare_gw_survival_ratio_data(df):
    """Standardise the prepared Survival Ratio data."""
    return prepare_survival_ratio_data(df)


def prepare_survival_ratio_data(df):
    """Standardise the prepared multi-basis Survival Ratio data."""
    if df is None or df.empty:
        return pd.DataFrame()

    expected_columns = set(DIMENSION_COLUMNS) | set(_all_survival_ratio_source_columns()) | set(
        SURVIVAL_RATIO_METADATA_COLUMNS
    )
    prepared = _canonicalise_columns(df.copy(), expected_columns)
    for column in _all_survival_ratio_source_columns():
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    if UNDERWRITING_PERIOD_COLUMN in prepared.columns:
        period_info = prepared[UNDERWRITING_PERIOD_COLUMN].map(_underwriting_period_info)
        prepared[PERIOD_SORT_COLUMN] = period_info.map(lambda value: value[0])
        prepared[PERIOD_DISPLAY_COLUMN] = period_info.map(lambda value: value[1])
    return prepared


def prepare_reserve_over_time_data(df):
    """Standardise the prepared earned-basis Reserve Over Time data."""
    if df is None or df.empty:
        return pd.DataFrame()

    expected_columns = set(DIMENSION_COLUMNS) | set(_all_reserve_over_time_source_columns()) | set(
        RESERVE_OVER_TIME_METADATA_COLUMNS
    )
    prepared = _canonicalise_columns(df.copy(), expected_columns)
    for column in _all_reserve_over_time_source_columns():
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    if UNDERWRITING_PERIOD_COLUMN in prepared.columns:
        period_info = prepared[UNDERWRITING_PERIOD_COLUMN].map(_underwriting_period_info)
        prepared[PERIOD_SORT_COLUMN] = period_info.map(lambda value: value[0])
        prepared[PERIOD_DISPLAY_COLUMN] = period_info.map(lambda value: value[1])
    return prepared


def validate_reserving_kpi_data(df, selected_ulr_view=None):
    """Return actionable validation messages for dimensions and a ULR basis."""
    if df is None or df.empty:
        return ["No rows are available for the selected scope."]

    errors = []
    missing_dimensions = [column for column in DIMENSION_COLUMNS if column not in df.columns]
    if missing_dimensions:
        errors.append("Missing required dimension column(s): " + ", ".join(missing_dimensions) + ".")
    elif PERIOD_SORT_COLUMN not in df.columns or df[PERIOD_SORT_COLUMN].isna().all():
        errors.append("UNDERWRITING_PERIOD cannot be sorted.")

    if selected_ulr_view is None or selected_ulr_view not in RESERVING_ULR_VIEW_OPTIONS:
        return errors

    view_config = RESERVING_ULR_VIEW_OPTIONS[selected_ulr_view]
    required_columns = _required_amount_columns(view_config)
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        errors.append(
            f"{selected_ulr_view} is missing required amount column(s): "
            + ", ".join(missing_columns)
            + "."
        )
        return errors

    return errors


def reserving_segment_options(df):
    """Return clean, sorted non-null reserving segment labels."""
    if RESERVING_SEGMENT_COLUMN not in df.columns:
        return []
    values = df[RESERVING_SEGMENT_COLUMN].dropna().astype(str).str.strip()
    return sorted(value for value in values.unique().tolist() if value)


def filter_reserving_segment(df, selected_segment):
    """Apply the single-select reserving segment filter without altering other rows."""
    if selected_segment in (None, ALL_RESERVING_SEGMENTS) or RESERVING_SEGMENT_COLUMN not in df.columns:
        return df.copy()
    return df[df[RESERVING_SEGMENT_COLUMN].astype(str).str.strip() == str(selected_segment)].copy()


def validate_ibnr_burn_rate_data(df, selected_bases=None):
    """Return actionable errors for the prepared IBNR burn-rate dataset."""
    if df is None or df.empty:
        return ["No rows are available in the IBNR burn-rate dataset."]

    selected_bases = _normalise_selected_ibnr_bases(selected_bases)

    missing_columns = [
        column for column in DIMENSION_COLUMNS if column not in df.columns
    ]
    if missing_columns:
        return [
            "Missing required IBNR burn-rate column(s): " + ", ".join(missing_columns) + "."
        ]
    missing_basis_columns = [
        column
        for basis in selected_bases
        for column in _required_ibnr_burn_rate_columns(get_ibnr_basis_config(basis))
        if column not in df.columns
    ]
    if missing_basis_columns:
        return [
            "Missing required IBNR burn-rate column(s): "
            + ", ".join(dict.fromkeys(missing_basis_columns))
            + "."
        ]
    if not _has_valid_underwriting_period(df):
        return ["No valid underwriting periods are available for IBNR burn-rate analysis."]
    return []


def validate_gw_survival_ratio_data(df):
    """Return actionable errors for the prepared Survival Ratio dataset."""
    return validate_survival_ratio_data(df)


def validate_survival_ratio_data(df, selected_bases=DEFAULT_SURVIVAL_RATIO_BASIS):
    """Return actionable errors for the prepared Survival Ratio dataset and basis."""
    if df is None or df.empty:
        return ["No rows are available in the Survival Ratio dataset."]

    selected_bases = _normalise_selected_survival_ratio_bases(selected_bases)
    missing_columns = [
        column
        for basis in selected_bases
        for column in _required_survival_ratio_columns(get_survival_ratio_basis_config(basis))
        if column not in df.columns
    ]
    missing_dimensions = [
        column
        for column in DIMENSION_COLUMNS
        if column not in df.columns
    ]
    missing_columns = [*missing_dimensions, *missing_columns]
    if missing_columns:
        return [
            "Missing required Survival Ratio column(s): "
            + ", ".join(dict.fromkeys(missing_columns))
            + "."
        ]
    if not _has_valid_underwriting_period(df):
        return [
            "No valid underwriting periods are available for Survival Ratio analysis."
        ]
    return []


def validate_reserve_over_time_data(df, selected_basis=DEFAULT_RESERVE_OVER_TIME_BASIS):
    """Return actionable errors for the prepared Reserve Over Time dataset and basis."""
    if df is None or df.empty:
        return ["No rows are available in the Reserve Over Time dataset."]

    missing_dimensions = [
        column for column in DIMENSION_COLUMNS if column not in df.columns
    ]
    config = get_reserve_over_time_basis_config(selected_basis)
    missing_basis_columns = [
        column for column in _required_reserve_over_time_columns(config)
        if column not in df.columns
    ]
    missing_columns = [*missing_dimensions, *missing_basis_columns]
    if missing_columns:
        return [
            "Missing required Reserve Over Time column(s): "
            + ", ".join(dict.fromkeys(missing_columns))
            + "."
        ]
    if not _has_valid_underwriting_period(df):
        return [
            "No valid underwriting periods are available for Reserve Over Time analysis."
        ]
    return []


def aggregate_ibnr_burn_rate_by_underwriting_period(df, selected_basis=DEFAULT_IBNR_BURN_BASIS):
    """Sum amounts by underwriting period and derive the selected-basis burn rate.

    The percentage supplied by the prepared dataset is intentionally not averaged. This
    preserves the correct ratio when the selected scope contains multiple entities or
    reserving segments.
    """
    return _aggregate_ibnr_burn_rate(
        df,
        [PERIOD_SORT_COLUMN, PERIOD_DISPLAY_COLUMN],
        selected_basis,
    )


def aggregate_gw_survival_ratio_by_underwriting_period(df):
    """Sum reserve and paid-claim movement by period, then calculate the ratio once."""
    return aggregate_survival_ratio_by_underwriting_period(df)


def aggregate_survival_ratio_by_underwriting_period(
    df,
    selected_basis=DEFAULT_SURVIVAL_RATIO_BASIS,
):
    """Sum selected-basis reserve and paid claims by period, then calculate the ratio once."""
    if df is None or df.empty:
        return pd.DataFrame()
    config = get_survival_ratio_basis_config(selected_basis)
    required_columns = [
        PERIOD_SORT_COLUMN,
        PERIOD_DISPLAY_COLUMN,
        config["reserve"],
        config["paid_current"],
        config["paid_previous"],
    ]
    if any(column not in df.columns for column in required_columns):
        return pd.DataFrame()

    amount_names = {
        config["reserve"]: "current_total_ibnr",
        config["paid_current"]: "current_paid_claims",
        config["paid_previous"]: "previous_paid_claims",
    }
    grouped = (
        df.groupby([PERIOD_SORT_COLUMN, PERIOD_DISPLAY_COLUMN], dropna=False)[list(amount_names)]
        .sum(min_count=1)
        .reset_index()
        .rename(columns=amount_names)
    )
    grouped["paid_claims_movement"] = (
        grouped["current_paid_claims"] - grouped["previous_paid_claims"]
    )
    grouped["survival_ratio"] = safe_ratio(
        grouped["current_total_ibnr"], grouped["paid_claims_movement"]
    )
    return grouped.sort_values(PERIOD_SORT_COLUMN, kind="stable").reset_index(drop=True)


def aggregate_reserve_over_time_by_underwriting_period(
    df,
    selected_basis=DEFAULT_RESERVE_OVER_TIME_BASIS,
):
    """Recalculate ULRs from summed amounts, then compare Q4 2025 to Q1/Q2 2026."""
    if df is None or df.empty:
        return pd.DataFrame()
    config = get_reserve_over_time_basis_config(selected_basis)
    amount_names = {
        config["ultimate_t"]: "ultimate_t",
        config["premium_t"]: "premium_t",
        config["ultimate_t1"]: "ultimate_t1",
        config["premium_t1"]: "premium_t1",
        config["ultimate_t2"]: "ultimate_t2",
        config["premium_t2"]: "premium_t2",
    }
    required_columns = [
        PERIOD_SORT_COLUMN,
        PERIOD_DISPLAY_COLUMN,
        *amount_names,
    ]
    if any(column not in df.columns for column in required_columns):
        return pd.DataFrame()

    grouped = (
        df.groupby([PERIOD_SORT_COLUMN, PERIOD_DISPLAY_COLUMN], dropna=False)[list(amount_names)]
        .sum(min_count=1)
        .reset_index()
        .rename(columns=amount_names)
    )
    grouped["ulr_t"] = safe_ratio(grouped["ultimate_t"], grouped["premium_t"])
    grouped["ulr_t1"] = safe_ratio(grouped["ultimate_t1"], grouped["premium_t1"])
    grouped["ulr_t2"] = safe_ratio(grouped["ultimate_t2"], grouped["premium_t2"])
    grouped["ratio_t1"] = safe_ratio(grouped["ulr_t"], grouped["ulr_t1"])
    grouped["ratio_t2"] = safe_ratio(grouped["ulr_t"], grouped["ulr_t2"])
    return grouped.sort_values(PERIOD_SORT_COLUMN, kind="stable").reset_index(drop=True)


def build_ibnr_burn_rate_detail_table(df, selected_bases=DEFAULT_IBNR_BURN_BASIS):
    """Build a display-ready table aggregated to entity, segment, and period."""
    selected_bases = _normalise_selected_ibnr_bases(selected_bases)
    group_columns = [
        ENTITY_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        PERIOD_SORT_COLUMN,
        PERIOD_DISPLAY_COLUMN,
    ]
    detail_frames = []
    for basis in selected_bases:
        basis_detail = _aggregate_ibnr_burn_rate(df, group_columns, basis)
        if basis_detail.empty:
            continue
        config = get_ibnr_basis_config(basis)
        short_code = config["short_code"]
        basis_detail = basis_detail.rename(
            columns={
                "current_incurred": f"Current incurred claims ({short_code})",
                "previous_incurred": f"Previous incurred claims ({short_code})",
                "incurred_movement": f"Incurred claims movement ({short_code})",
                "previous_total_ibnr": f"Previous total IBNR ({short_code})",
                "ibnr_burn_rate": f"IBNR burn rate ({short_code})",
            }
        )
        detail_frames.append(basis_detail)

    if not detail_frames:
        return pd.DataFrame(
            columns=[
                "Entity",
                "Reserving segment",
                "Underwriting period",
                *[
                    column
                    for basis in selected_bases
                    for column in _ibnr_burn_rate_display_columns(get_ibnr_basis_config(basis))
                ],
            ]
        )
    detail = detail_frames[0]
    join_keys = [
        ENTITY_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        PERIOD_SORT_COLUMN,
        PERIOD_DISPLAY_COLUMN,
    ]
    for basis_detail in detail_frames[1:]:
        detail = detail.merge(basis_detail, on=join_keys, how="outer")
    detail = detail.rename(
        columns={
            ENTITY_COLUMN: "Entity",
            RESERVING_SEGMENT_COLUMN: "Reserving segment",
            PERIOD_DISPLAY_COLUMN: "Underwriting period",
        }
    )
    detail = (
        detail.sort_values(
            ["Entity", "Reserving segment", PERIOD_SORT_COLUMN],
            ascending=[True, True, True],
            kind="stable",
        )
        .drop(columns=PERIOD_SORT_COLUMN)
        .reset_index(drop=True)
    )
    metric_columns = [
        column
        for basis in selected_bases
        for column in _ibnr_burn_rate_display_columns(get_ibnr_basis_config(basis))
        if column in detail.columns
    ]
    return detail[
        [
            "Entity",
            "Reserving segment",
            "Underwriting period",
            *metric_columns,
        ]
    ]


def build_gw_survival_ratio_detail_table(df):
    """Build business-facing Survival Ratio detail."""
    return build_survival_ratio_detail_table(df)


def build_survival_ratio_detail_table(df, selected_bases=DEFAULT_SURVIVAL_RATIO_BASIS):
    """Build business-facing selected-basis Survival Ratio detail."""
    selected_bases = _normalise_selected_survival_ratio_bases(selected_bases)
    display_columns = [
        column
        for basis in selected_bases
        for column in _survival_ratio_display_columns(get_survival_ratio_basis_config(basis))
    ]
    columns = ["Entity", "Reserving segment", "Underwriting period", *display_columns]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    base_columns = [
        ENTITY_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        UNDERWRITING_PERIOD_COLUMN,
        PERIOD_SORT_COLUMN,
        PERIOD_DISPLAY_COLUMN,
    ]
    if any(column not in df.columns for column in base_columns):
        return pd.DataFrame()

    detail = pd.DataFrame(
        {
            "Entity": df[ENTITY_COLUMN],
            "Reserving segment": df[RESERVING_SEGMENT_COLUMN],
            "Underwriting period": df[PERIOD_DISPLAY_COLUMN],
            "_period_sort": df[PERIOD_SORT_COLUMN],
        }
    )
    for basis in selected_bases:
        config = get_survival_ratio_basis_config(basis)
        if any(column not in df.columns for column in _required_survival_ratio_columns(config)):
            return pd.DataFrame()
        short_code = config["short_code"]
        detail[f"Current total IBNR ({short_code})"] = df[config["reserve"]]
        detail[f"Current paid claims ({short_code})"] = df[config["paid_current"]]
        detail[f"Previous paid claims ({short_code})"] = df[config["paid_previous"]]
        detail[f"Paid claims movement ({short_code})"] = df[config["paid_movement"]]
        detail[f"Survival ratio ({short_code})"] = df[config["ratio"]]

    return (
        detail.sort_values(
            ["Entity", "Reserving segment", "_period_sort"],
            ascending=[True, True, True],
            kind="stable",
        )
        .drop(columns="_period_sort")
        .reset_index(drop=True)
    )[columns]


def build_reserve_over_time_detail_table(df, selected_basis=DEFAULT_RESERVE_OVER_TIME_BASIS):
    """Build business-facing selected-basis Reserve Over Time detail."""
    columns = [
        "Entity",
        "Reserving segment",
        "Underwriting period",
        "Q4 2025 ultimate claims",
        "Q4 2025 earned premium",
        "Q4 2025 ULR",
        "Q1 2026 ultimate claims",
        "Q1 2026 earned premium",
        "Q1 2026 ULR",
        "Q2 2026 ultimate claims",
        "Q2 2026 earned premium",
        "Q2 2026 ULR",
        "Q4 2025 vs Q1 2026 ratio",
        "Q4 2025 vs Q2 2026 ratio",
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)
    config = get_reserve_over_time_basis_config(selected_basis)
    required_columns = [
        ENTITY_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        PERIOD_SORT_COLUMN,
        PERIOD_DISPLAY_COLUMN,
        *_required_reserve_over_time_columns(config),
    ]
    if any(column not in df.columns for column in required_columns):
        return pd.DataFrame()

    detail = pd.DataFrame(
        {
            "Entity": df[ENTITY_COLUMN],
            "Reserving segment": df[RESERVING_SEGMENT_COLUMN],
            "Underwriting period": df[PERIOD_DISPLAY_COLUMN],
            "_period_sort": df[PERIOD_SORT_COLUMN],
            "Q4 2025 ultimate claims": df[config["ultimate_t"]],
            "Q4 2025 earned premium": df[config["premium_t"]],
            "Q4 2025 ULR": df[config["ulr_t"]],
            "Q1 2026 ultimate claims": df[config["ultimate_t1"]],
            "Q1 2026 earned premium": df[config["premium_t1"]],
            "Q1 2026 ULR": df[config["ulr_t1"]],
            "Q2 2026 ultimate claims": df[config["ultimate_t2"]],
            "Q2 2026 earned premium": df[config["premium_t2"]],
            "Q2 2026 ULR": df[config["ulr_t2"]],
            "Q4 2025 vs Q1 2026 ratio": df[config["ratio_t1"]],
            "Q4 2025 vs Q2 2026 ratio": df[config["ratio_t2"]],
        }
    )
    return (
        detail.sort_values(
            ["Entity", "Reserving segment", "_period_sort"],
            ascending=[True, True, True],
            kind="stable",
        )
        .drop(columns="_period_sort")
        .reset_index(drop=True)
    )[columns]


def _aggregate_ibnr_burn_rate(df, group_columns, selected_basis=DEFAULT_IBNR_BURN_BASIS):
    """Aggregate prepared burn-rate amounts and calculate the ratio once."""
    if df is None or df.empty:
        return pd.DataFrame()
    config = get_ibnr_basis_config(selected_basis)
    amount_names = {
        config["current_incurred"]: "current_incurred",
        config["previous_incurred"]: "previous_incurred",
        config["previous_ibnr"]: "previous_total_ibnr",
    }
    required_columns = [*group_columns, *amount_names]
    if any(column not in df.columns for column in required_columns):
        return pd.DataFrame()

    grouped = (
        df.groupby(group_columns, dropna=False)[list(amount_names)]
        .sum(min_count=1)
        .reset_index()
        .rename(columns=amount_names)
    )
    grouped["incurred_movement"] = (
        grouped["current_incurred"] - grouped["previous_incurred"]
    )
    grouped["ibnr_burn_rate"] = safe_ratio(
        grouped["incurred_movement"], grouped["previous_total_ibnr"]
    )
    return grouped.sort_values(PERIOD_SORT_COLUMN, kind="stable").reset_index(drop=True)


def render_ibnr_burn_rate_section(selected_segment):
    """Render the selected burn-rate diagnostics independent of the ULR basis."""
    import streamlit as st

    st.subheader("IBNR Burn Rate Analysis")
    selected_bases = st.sidebar.multiselect(
        "IBNR burn rate basis",
        options=list(IBNR_BURN_BASIS_OPTIONS),
        default=[DEFAULT_IBNR_BURN_BASIS],
        key="reserving_ibnr_burn_basis",
    )
    if not selected_bases:
        st.info("Select at least one IBNR burn-rate basis to show the table and chart.")
        return
    selected_bases = _normalise_selected_ibnr_bases(selected_bases)

    with st.spinner("Loading IBNR burn-rate dataset..."):
        raw_df = load_ibnr_burn_rate_dataset()
    if raw_df.empty:
        st.info(
            "IBNR burn-rate data is unavailable locally. Confirm that "
            f"{IBNR_BURN_RATE_DATASET} exists and is accessible in the live Dataiku project."
        )
        return

    prepared_df = prepare_ibnr_burn_rate_data(raw_df)
    errors = validate_ibnr_burn_rate_data(prepared_df, selected_bases)
    if errors:
        st.error("IBNR burn-rate data is not ready: " + " ".join(errors))
        return

    selected_scope_df = filter_reserving_segment(prepared_df, selected_segment)
    if selected_scope_df.empty:
        st.info("No IBNR burn-rate rows are available for the selected reserving segment.")
        return
    selected_scope_errors = validate_ibnr_burn_rate_data(selected_scope_df, selected_bases)
    if selected_scope_errors:
        st.info(" ".join(selected_scope_errors))
        return

    detail_df = build_ibnr_burn_rate_detail_table(selected_scope_df, selected_bases)
    if detail_df.empty:
        st.info("IBNR burn rate cannot be calculated for the selected scope.")
        return

    st.subheader("IBNR Burn Rate Detail")
    st.caption(
        f"Current run: {CURRENT_PROCESSING_RUN_ID} — {CURRENT_RESERVE_PERIOD} | "
        f"Previous run: {PREVIOUS_PROCESSING_RUN_ID} — {PREVIOUS_RESERVE_PERIOD}"
    )
    render_ibnr_burn_rate_detail_table(detail_df)

    exclude_2019 = st.checkbox(
        "Exclude 2019 underwriting period from chart",
        value=True,
        key="reserving_ibnr_burn_exclude_2019",
    )
    chart_metrics = {}
    for basis in selected_bases:
        period_metrics = aggregate_ibnr_burn_rate_by_underwriting_period(selected_scope_df, basis)
        if exclude_2019 and not period_metrics.empty:
            period_metrics = period_metrics[~_is_underwriting_year(period_metrics, 2019)]
        chart_metrics[basis] = period_metrics

    if not any(not metrics.empty for metrics in chart_metrics.values()):
        st.info("No valid underwriting periods are available for IBNR burn-rate analysis.")
        return
    if any(
        not metrics.empty and metrics["ibnr_burn_rate"].notna().any()
        for metrics in chart_metrics.values()
    ):
        st.plotly_chart(
            plot_ibnr_burn_rate_by_underwriting_period(chart_metrics, selected_bases),
            use_container_width=True,
            theme=None,
        )
    elif all(
        metrics.empty
        or metrics["previous_total_ibnr"].isna().all()
        or (metrics["previous_total_ibnr"].fillna(0) == 0).all()
        for metrics in chart_metrics.values()
    ):
        st.info("Previous total IBNR is zero or null for all displayed underwriting periods.")
    else:
        st.info("IBNR burn rate cannot be calculated for the selected scope.")


def render_gw_survival_ratio_section(selected_segment):
    """Render Survival Ratio diagnostics below IBNR Burn Rate."""
    render_survival_ratio_section(selected_segment)


def render_survival_ratio_section(selected_segment):
    """Render the selected Survival Ratio diagnostics independent of other bases."""
    import streamlit as st

    st.subheader("Survival Ratio Analysis")
    selected_bases = st.sidebar.multiselect(
        "Survival ratio basis",
        options=list(SURVIVAL_RATIO_BASIS_OPTIONS),
        default=[DEFAULT_SURVIVAL_RATIO_BASIS],
        key="reserving_survival_ratio_basis",
    )
    if not selected_bases:
        st.info("Select at least one Survival Ratio basis to show the table and chart.")
        return
    selected_bases = _normalise_selected_survival_ratio_bases(selected_bases)

    with st.spinner("Loading Survival Ratio dataset..."):
        raw_df = load_survival_ratio_dataset()
    if raw_df.empty:
        st.info(
            "Survival Ratio data is unavailable locally. Confirm that "
            f"{SURVIVAL_RATIO_DATASET} exists in the local project."
        )
        return

    prepared_df = prepare_survival_ratio_data(raw_df)
    errors = validate_survival_ratio_data(prepared_df, selected_bases)
    if errors:
        st.warning("Survival Ratio data is not ready: " + " ".join(errors))
        return

    selected_scope_df = filter_reserving_segment(prepared_df, selected_segment)
    if selected_scope_df.empty:
        st.info("No Survival Ratio rows are available for the selected reserving segment.")
        return
    selected_scope_errors = validate_survival_ratio_data(selected_scope_df, selected_bases)
    if selected_scope_errors:
        st.info(" ".join(selected_scope_errors))
        return

    detail_df = build_survival_ratio_detail_table(selected_scope_df, selected_bases)
    if detail_df.empty:
        st.info("Survival Ratio cannot be calculated for the selected scope.")
        return
    detail_title = (
        f"{selected_bases[0]} Survival Ratio Detail"
        if len(selected_bases) == 1
        else "Survival Ratio Detail"
    )
    st.subheader(detail_title)
    st.caption(_gw_survival_ratio_run_caption(selected_scope_df))
    render_survival_ratio_detail_table(detail_df)

    exclude_2019 = st.checkbox(
        "Exclude 2019 underwriting period from Survival Ratio chart",
        value=True,
        key="reserving_survival_ratio_exclude_2019",
    )
    chart_metrics = {}
    for basis in selected_bases:
        period_metrics = aggregate_survival_ratio_by_underwriting_period(
            selected_scope_df,
            basis,
        )
        if exclude_2019 and not period_metrics.empty:
            period_metrics = period_metrics[~_is_underwriting_year(period_metrics, 2019)]
        chart_metrics[basis] = period_metrics

    if not any(not metrics.empty for metrics in chart_metrics.values()):
        st.info("No valid underwriting periods are available for Survival Ratio analysis.")
    elif any(
        not metrics.empty and metrics["survival_ratio"].notna().any()
        for metrics in chart_metrics.values()
    ):
        st.plotly_chart(
            plot_survival_ratio_by_underwriting_period(chart_metrics, selected_bases),
            use_container_width=True,
            theme=None,
        )
    else:
        st.info("Paid claims movement is zero or null for all displayed underwriting periods.")


def render_reserve_over_time_section(selected_segment):
    """Render earned-basis Reserve Over Time diagnostics below Survival Ratio."""
    import streamlit as st

    st.subheader("Reserve Over Time")
    st.caption(
        "Compares the 2025 Q4 ultimate loss ratio with the same business at the "
        "2026 Q1 and 2026 Q2 reserve valuations."
    )
    selected_basis = st.sidebar.selectbox(
        "Reserve over time basis",
        options=list(RESERVE_OVER_TIME_BASIS_OPTIONS),
        index=list(RESERVE_OVER_TIME_BASIS_OPTIONS).index(DEFAULT_RESERVE_OVER_TIME_BASIS),
        key="reserving_reserve_over_time_basis",
    )

    with st.spinner("Loading Reserve Over Time dataset..."):
        raw_df = load_reserve_over_time_dataset()
    if raw_df.empty:
        st.info(
            "Reserve Over Time data is unavailable locally. Confirm that "
            f"{RESERVE_OVER_TIME_DATASET} exists in the local project."
        )
        return

    prepared_df = prepare_reserve_over_time_data(raw_df)
    errors = validate_reserve_over_time_data(prepared_df, selected_basis)
    if errors:
        st.warning("Reserve Over Time data is not ready: " + " ".join(errors))
        return

    selected_scope_df = filter_reserving_segment(prepared_df, selected_segment)
    if selected_scope_df.empty:
        st.info("No Reserve Over Time rows are available for the selected reserving segment.")
        return
    selected_scope_errors = validate_reserve_over_time_data(selected_scope_df, selected_basis)
    if selected_scope_errors:
        st.info(" ".join(selected_scope_errors))
        return

    detail_df = build_reserve_over_time_detail_table(selected_scope_df, selected_basis)
    if detail_df.empty:
        st.info("Reserve Over Time cannot be calculated for the selected scope.")
        return
    st.subheader(f"{selected_basis} Reserve Over Time Detail")
    st.caption(_reserve_over_time_run_caption(selected_scope_df))
    render_reserve_over_time_detail_table(detail_df)

    period_metrics = aggregate_reserve_over_time_by_underwriting_period(
        selected_scope_df,
        selected_basis,
    )
    if period_metrics.empty:
        st.info("No valid underwriting periods are available for Reserve Over Time analysis.")
    elif period_metrics[["ratio_t1", "ratio_t2"]].notna().any().any():
        st.plotly_chart(
            plot_reserve_over_time_by_underwriting_period(period_metrics, selected_basis),
            use_container_width=True,
            theme=None,
        )
    else:
        st.info("Earned premium or later ULR is zero or null for all displayed underwriting periods.")


def render_reserving_formula_expander():
    """Render structured formula guidance for all Reserving KPI page sections."""
    import streamlit as st

    with st.expander("How these reserving KPIs are calculated"):
        (
            components_tab,
            burn_rate_tab,
            survival_tab,
            reserve_over_time_tab,
        ) = st.tabs(
            [
                "Reserve components and ULR",
                "IBNR Burn Rate",
                "Survival Ratio",
                "Reserve Over Time",
            ]
        )
        with components_tab:
            _render_reserve_components_formula_tab()
        with burn_rate_tab:
            _render_ibnr_burn_rate_formula_tab()
        with survival_tab:
            _render_survival_ratio_formula_tab()
        with reserve_over_time_tab:
            _render_reserve_over_time_formula_tab()


def _render_formula_block(title, latex_formula, explanation):
    import streamlit as st

    st.markdown(f"**{title}**")
    st.latex(latex_formula)
    st.caption(explanation)


def _render_period_summary(period_rows):
    import streamlit as st

    st.markdown("**Valuation periods**")
    for label, value in period_rows:
        st.markdown(f"- **{label}:** {value}")


def _render_basis_summary(title, bases, include_definitions=True):
    import streamlit as st

    st.markdown(f"**{title}**")
    st.markdown(", ".join(bases))
    if include_definitions:
        st.markdown(
            """
            - **Gross Written:** gross, earned and unearned.
            - **Gross Earned:** gross, earned only.
            - **Net Written:** gross plus configured ceded RI types, earned and unearned.
            - **Net Earned:** gross plus configured ceded RI types, earned only.
            """
        )


def _render_interpretation(items):
    import streamlit as st

    st.markdown("**How to read it**")
    for item in items:
        st.markdown(f"- {item}")


def _render_reserve_components_formula_tab():
    import streamlit as st

    st.markdown("### Reserve component definitions")
    st.markdown(
        """
        - **GIBNER** = IBNER + IBNYR where `SPECIFIC_IBNR_FLAG = 0`.
        - **SIBNER** = SIBNER + GIBNER where `SPECIFIC_IBNR_FLAG = 1` and
          `CLAIM_SIZE` is AT, LL or ME.
        - **Major Event** = SIBNER + GIBNER where `SPECIFIC_IBNR_FLAG = 1`
          and `CLAIM_SIZE` is ME. Major Event is already included in SIBNER,
          so do not add it again.
        """
    )
    st.divider()
    _render_formula_block(
        "Ultimate loss ratio",
        r"\text{ULR} = \frac{\text{Ultimate Claims}}{\text{Premium}}",
        "ULR compares expected ultimate claims with the relevant premium basis.",
    )
    _render_formula_block(
        "Component percentage of ultimate",
        r"\text{Component \% of Ultimate} = \frac{\text{Selected Reserve Component}}{\text{Ultimate Claims}}",
        "Component percentage shows how much of ultimate claims is represented by the selected reserve component.",
    )


def _render_ibnr_burn_rate_formula_tab():
    import streamlit as st

    st.markdown("### IBNR Burn Rate")
    _render_formula_block(
        "IBNR Burn Rate",
        r"\text{IBNR Burn Rate} = \frac{\text{Current Incurred Claims} - \text{Previous Incurred Claims}}{\text{Previous Total IBNR}}",
        "The numerator is the movement in cumulative incurred claims; the denominator is total IBNR held at the previous valuation.",
    )
    st.info(
        "Current valuation: 2026 Q2 full close\n\n"
        "Previous valuation: 2025 Q4 full close\n\n"
        "Comparison: 2026 Q2 minus 2025 Q4"
    )
    _render_basis_summary(
        "Available bases",
        ["Gross Written", "Gross Earned", "Net Written", "Net Earned"],
    )
    _render_interpretation(
        [
            "A positive value means incurred claims increased.",
            "A negative value means incurred claims decreased.",
            "A very large result can occur when previous total IBNR is very small.",
            "A zero previous IBNR produces an undefined result shown as `N/A`.",
            "This KPI has its own basis selector; it is not controlled by the general ULR selector.",
        ]
    )


def _render_survival_ratio_formula_tab():
    import streamlit as st

    st.markdown("### Survival Ratio")
    _render_formula_block(
        "Survival Ratio",
        r"\text{Survival Ratio} = \frac{\text{Current Total IBNR}}{\text{Current Paid Claims} - \text{Previous Paid Claims}}",
        "The numerator is total IBNR held at 2026 Q2; the denominator is paid-claims movement from 2025 Q4 to 2026 Q2.",
    )
    st.info(
        "Current valuation: 2026 Q2 full close\n\n"
        "Previous valuation: 2025 Q4 full close\n\n"
        "Paid-claims movement = Paid Claims at 2026 Q2 - Paid Claims at 2025 Q4"
    )
    _render_basis_summary(
        "Available bases",
        ["Gross Written", "Gross Earned", "Net Written", "Net Earned"],
    )
    _render_interpretation(
        [
            "The result is a multiple, for example `4.2x`, not a percentage.",
            "A higher ratio may indicate more reserve relative to recent payments or a slower payment pattern.",
            "A lower ratio indicates less reserve relative to recent paid-claims movement.",
            "Negative results may reflect negative paid movement, recoveries or corrections.",
            "Zero paid-claims movement produces an undefined result shown as `N/A`.",
        ]
    )


def _render_reserve_over_time_formula_tab():
    import streamlit as st

    st.markdown("### Reserve Over Time")
    _render_formula_block(
        "Earned ULR at valuation q",
        r"\text{Earned ULR at valuation } q = \frac{\text{Ultimate Claims at valuation } q}{\text{Earned Premium at valuation } q}",
        "Each valuation ULR is calculated from ultimate claims and earned premium at that valuation.",
    )
    _render_formula_block(
        "Q4 2025 vs Q1 2026",
        r"\text{Q4 2025 vs Q1 2026} = \frac{\text{Earned ULR at Q4 2025}}{\text{Earned ULR at Q1 2026}}",
        "This is the first development point against the Q4 2025 baseline.",
    )
    _render_formula_block(
        "Q4 2025 vs Q2 2026",
        r"\text{Q4 2025 vs Q2 2026} = \frac{\text{Earned ULR at Q4 2025}}{\text{Earned ULR at Q2 2026}}",
        "This is the second development point against the same Q4 2025 baseline.",
    )
    st.info(
        "Baseline valuation: 2025 Q4 full close\n\n"
        "First development point: 2026 Q1 full close\n\n"
        "Second development point: 2026 Q2 full close"
    )
    st.warning(
        "Both comparisons use 2025 Q4 as the common baseline. The second comparison "
        "is Q4 2025 divided by Q2 2026; it is not Q1 2026 divided by Q2 2026."
    )
    _render_basis_summary(
        "Available bases",
        ["Gross Earned", "Net Earned"],
        include_definitions=False,
    )
    st.caption(
        "This KPI uses earned premium in the formula, so Gross Written and Net Written "
        "are not offered."
    )
    _render_interpretation(
        [
            "`1.000x` means the ULR is unchanged.",
            "Below `1.000x` means the later ULR is higher and may indicate adverse development.",
            "Above `1.000x` means the later ULR is lower and may indicate favourable development.",
            "Movement may result from changes in ultimate claims, earned premium or both.",
            "Treat it as a development indicator rather than automatic proof of reserve strength or weakness.",
        ]
    )


def aggregate_period_metrics(df, view_config):
    """Sum amount columns by period and derive the displayed ratios."""
    if df.empty:
        return pd.DataFrame()

    amount_columns = {
        "premium": view_config["premium_col"],
        "ultimate": view_config["ultimate_col"],
        "gibner_amount": view_config["gibner_col"],
        "sibner_amount": view_config["sibner_col"],
        "major_event_amount": view_config["major_event_col"],
    }
    grouped = (
        df.groupby([PERIOD_SORT_COLUMN, PERIOD_DISPLAY_COLUMN], dropna=False)[list(amount_columns.values())]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={column: metric for metric, column in amount_columns.items()})
    )
    grouped["ulr"] = safe_ratio(grouped["ultimate"], grouped["premium"])
    grouped["gibner_ratio"] = safe_ratio(grouped["gibner_amount"], grouped["ultimate"])
    grouped["sibner_ratio"] = safe_ratio(grouped["sibner_amount"], grouped["ultimate"])
    grouped["major_event_ratio"] = safe_ratio(grouped["major_event_amount"], grouped["ultimate"])
    return grouped.sort_values(PERIOD_SORT_COLUMN, kind="stable").reset_index(drop=True)


def build_reserving_kpi_detail_table(df, view_config):
    """Build row-level values using amount columns and calculated decimal ratios."""
    prefix = view_config["prefix"]
    ultimate = df[view_config["ultimate_col"]]
    output = pd.DataFrame(
        {
            "Entity": df[ENTITY_COLUMN],
            "Reserving segment": df[RESERVING_SEGMENT_COLUMN],
            "Underwriting period": df[PERIOD_DISPLAY_COLUMN],
            "_period_sort": df[PERIOD_SORT_COLUMN],
            view_config["premium_col"]: df[view_config["premium_col"]],
            f"{prefix} Ultimate Claims": ultimate,
            f"{prefix} ULR": safe_ratio(ultimate, df[view_config["premium_col"]]),
            f"{prefix} GIBNER": df[view_config["gibner_col"]],
            f"{prefix} GIBNER % Ultimate": safe_ratio(df[view_config["gibner_col"]], ultimate),
            f"{prefix} SIBNER": df[view_config["sibner_col"]],
            f"{prefix} SIBNER % Ultimate": safe_ratio(
                df[view_config["sibner_col"]], ultimate
            ),
            f"{prefix} Major Event": df[view_config["major_event_col"]],
            f"{prefix} Major Event % Ultimate": safe_ratio(df[view_config["major_event_col"]], ultimate),
        }
    )
    return (
        output.sort_values(
            ["_period_sort", "Reserving segment", "Entity"],
            ascending=[False, True, True],
            kind="stable",
        )
        .drop(columns="_period_sort")
        .reset_index(drop=True)
    )


def render_reserving_kpi_detail_table(detail_df):
    """Render an interactive diagnostic table with sortable and resizable columns."""
    import streamlit as st

    _apply_light_dataframe_style()
    display_df = _prepare_interactive_table_display(detail_df)
    st.dataframe(
        _light_dataframe_styler(display_df),
        use_container_width=True,
        hide_index=True,
        height=_interactive_table_height(detail_df),
        column_config=_interactive_table_column_config(detail_df),
    )


def render_ibnr_burn_rate_detail_table(detail_df):
    """Render the burn-rate detail table with sortable and resizable columns."""
    import streamlit as st

    _apply_light_dataframe_style()
    display_df = _prepare_interactive_table_display(detail_df)
    st.dataframe(
        _light_dataframe_styler(display_df),
        use_container_width=True,
        hide_index=True,
        height=_interactive_table_height(detail_df),
        column_config=_interactive_table_column_config(detail_df),
    )


def render_gw_survival_ratio_detail_table(detail_df):
    """Render the Survival Ratio table with light table styling."""
    render_survival_ratio_detail_table(detail_df)


def render_survival_ratio_detail_table(detail_df):
    """Render the Survival Ratio table with light table styling."""
    import streamlit as st

    _apply_light_dataframe_style()
    display_df = _format_survival_ratio_detail_display(detail_df)
    st.dataframe(
        _light_dataframe_styler(display_df),
        use_container_width=True,
        hide_index=True,
        height=_interactive_table_height(detail_df),
        column_config=_survival_ratio_table_column_config(display_df),
    )


def render_reserve_over_time_detail_table(detail_df):
    """Render the Reserve Over Time table with light table styling."""
    import streamlit as st

    _apply_light_dataframe_style()
    display_df = _format_reserve_over_time_detail_display(detail_df)
    st.dataframe(
        _light_dataframe_styler(display_df),
        use_container_width=True,
        hide_index=True,
        height=_interactive_table_height(detail_df),
        column_config=_survival_ratio_table_column_config(display_df),
    )


def _format_reserving_kpi_detail_display(detail_df):
    display_df = detail_df.copy()
    percentage_columns = [column for column in display_df.columns if "% Ultimate" in column or column.endswith(" ULR")]
    amount_columns = [
        column for column in display_df.columns
        if column not in {"Entity", "Reserving segment", "Underwriting period", *percentage_columns}
    ]
    for column in percentage_columns:
        display_df[column] = display_df[column].map(format_percent)
    for column in amount_columns:
        display_df[column] = display_df[column].map(format_currency)
    return display_df.fillna("N/A")


def _format_gw_survival_ratio_detail_display(detail_df):
    return _format_survival_ratio_detail_display(detail_df)


def _format_survival_ratio_detail_display(detail_df):
    display_df = detail_df.copy()
    amount_columns = [
        column
        for column in display_df.columns
        if column.startswith(
            (
                "Current total IBNR",
                "Current paid claims",
                "Previous paid claims",
                "Paid claims movement",
            )
        )
    ]
    for column in amount_columns:
        if column in display_df.columns:
            display_df[column] = display_df[column].map(format_currency)
    for column in [column for column in display_df.columns if column.startswith("Survival ratio")]:
        display_df[column] = display_df[column].map(format_multiple)
    return display_df.fillna("N/A")


def _format_ibnr_burn_rate_detail_display(detail_df):
    """Use existing compact money and percentage formatting for burn-rate details."""
    display_df = detail_df.copy()
    percentage_columns = [
        column for column in display_df.columns if column.startswith("IBNR burn rate")
    ]
    amount_columns = [
        column
        for column in display_df.columns
        if column.startswith(
            (
                "Current incurred claims",
                "Previous incurred claims",
                "Incurred claims movement",
                "Previous total IBNR",
            )
        )
    ]
    for column in percentage_columns:
        if column in display_df.columns:
            display_df[column] = display_df[column].map(format_percent)
    for column in amount_columns:
        if column in display_df.columns:
            display_df[column] = display_df[column].map(format_currency)
    return display_df.fillna("N/A")


def _format_reserve_over_time_detail_display(detail_df):
    display_df = detail_df.copy()
    amount_columns = [
        column
        for column in display_df.columns
        if column.endswith("ultimate claims") or column.endswith("earned premium")
    ]
    ulr_columns = [
        column for column in display_df.columns if column.endswith("ULR")
    ]
    ratio_columns = [
        column for column in display_df.columns if column.endswith("ratio")
    ]
    for column in amount_columns:
        display_df[column] = display_df[column].map(format_currency)
    for column in ulr_columns:
        display_df[column] = display_df[column].map(format_percent)
    for column in ratio_columns:
        display_df[column] = display_df[column].map(format_multiple_2)
    return display_df.fillna("N/A")


def _interactive_table_height(detail_df):
    return 38 + min(max(len(detail_df), 2), 14) * 35


def _prepare_interactive_table_display(detail_df):
    display_df = detail_df.copy()
    for column in _percentage_display_columns(display_df):
        display_df[column] = pd.to_numeric(display_df[column], errors="coerce") * 100
    return display_df


def _light_dataframe_styler(display_df):
    return (
        display_df.style.set_properties(
            **{
                "background-color": "#ffffff",
                "color": "#111827",
                "border-color": "#e5e7eb",
            }
        )
        .set_table_styles(
            [
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#f8fafc"),
                        ("color", "#111827"),
                        ("border-color", "#d9e2ec"),
                    ],
                },
                {
                    "selector": "td",
                    "props": [
                        ("background-color", "#ffffff"),
                        ("color", "#111827"),
                        ("border-color", "#e5e7eb"),
                    ],
                },
            ]
        )
    )


def _apply_light_dataframe_style():
    try:
        import streamlit as st
    except ModuleNotFoundError:
        return

    st.markdown(
        """
        <style>
        div[data-testid="stDataFrame"] {
            background: #ffffff !important;
            border: 1px solid #d9e2ec !important;
            border-radius: 6px !important;
            overflow: hidden !important;
        }
        div[data-testid="stDataFrame"] [role="grid"],
        div[data-testid="stDataFrame"] [role="row"],
        div[data-testid="stDataFrame"] [role="gridcell"] {
            background-color: #ffffff !important;
            color: #111827 !important;
            border-color: #e5e7eb !important;
        }
        div[data-testid="stDataFrame"] [role="columnheader"],
        div[data-testid="stDataFrame"] [data-testid="stDataFrameResizableHeader"] {
            background-color: #f8fafc !important;
            color: #111827 !important;
            border-color: #d9e2ec !important;
            font-weight: 700 !important;
        }
        div[data-testid="stDataFrame"] canvas {
            background-color: #ffffff !important;
        }
        div[data-testid="stDataFrame"] ::-webkit-scrollbar-track {
            background: #f1f5f9 !important;
        }
        div[data-testid="stDataFrame"] ::-webkit-scrollbar-thumb {
            background: #94a3b8 !important;
            border-radius: 8px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _interactive_table_column_config(detail_df):
    try:
        import streamlit as st
    except ModuleNotFoundError:
        return {}

    config = {}
    for column in detail_df.columns:
        if column == "Entity":
            config[column] = st.column_config.TextColumn(column, width="small")
        elif column == "Reserving segment":
            config[column] = st.column_config.TextColumn(column, width="medium")
        elif column == "Underwriting period":
            config[column] = st.column_config.TextColumn(column, width="small")
        elif "burn rate" in column or "% Ultimate" in column or column.endswith(" ULR"):
            config[column] = st.column_config.NumberColumn(
                column,
                width="medium",
                format="%.1f%%",
            )
        else:
            config[column] = st.column_config.NumberColumn(
                column,
                width="medium",
                format="$%.0f",
            )
    return config


def _gw_survival_ratio_table_column_config(display_df):
    return _survival_ratio_table_column_config(display_df)


def _survival_ratio_table_column_config(display_df):
    try:
        import streamlit as st
    except ModuleNotFoundError:
        return {}

    config = {}
    for column in display_df.columns:
        if column == "Reserving segment":
            config[column] = st.column_config.TextColumn(column, width="medium")
        else:
            config[column] = st.column_config.TextColumn(column, width="small")
    return config


def _gw_survival_ratio_run_caption(df):
    current_run = _first_non_empty_value(df, "CURRENT_PROCESSING_RUN_ID")
    current_snapshot = _first_non_empty_value(df, "CURRENT_SNAPSHOT_DATE")
    previous_run = _first_non_empty_value(df, "PREVIOUS_PROCESSING_RUN_ID")
    previous_snapshot = _first_non_empty_value(df, "PREVIOUS_SNAPSHOT_DATE")

    current_label = _join_present([current_run, current_snapshot], " — ")
    previous_label = _join_present([previous_run, previous_snapshot], " — ")
    if current_label and previous_label:
        return f"Current run: {current_label} | Previous run: {previous_label}"
    if current_label:
        return f"Current run: {current_label}"
    if previous_label:
        return f"Previous run: {previous_label}"
    return (
        f"Current run: {CURRENT_PROCESSING_RUN_ID} — {CURRENT_RESERVE_PERIOD} | "
        f"Previous run: {PREVIOUS_PROCESSING_RUN_ID} — {PREVIOUS_RESERVE_PERIOD}"
    )


def _reserve_over_time_run_caption(df):
    baseline = _join_present(
        [
            _first_non_empty_value(df, "T_PROCESSING_RUN_ID"),
            _first_non_empty_value(df, "T_SNAPSHOT_DATE"),
        ],
        " — ",
    )
    q1 = _join_present(
        [
            _first_non_empty_value(df, "T_PLUS_1_PROCESSING_RUN_ID"),
            _first_non_empty_value(df, "T_PLUS_1_SNAPSHOT_DATE"),
        ],
        " — ",
    )
    q2 = _join_present(
        [
            _first_non_empty_value(df, "T_PLUS_2_PROCESSING_RUN_ID"),
            _first_non_empty_value(df, "T_PLUS_2_SNAPSHOT_DATE"),
        ],
        " — ",
    )
    labels = []
    if baseline:
        labels.append(f"Q4 2025 baseline: {baseline}")
    if q1:
        labels.append(f"Q1 2026: {q1}")
    if q2:
        labels.append(f"Q2 2026: {q2}")
    return " | ".join(labels) if labels else "Q4 2025 baseline compared with Q1 2026 and Q2 2026 valuations"


def _first_non_empty_value(df, column):
    if df is None or column not in df.columns:
        return None
    values = df[column].dropna().astype(str).str.strip()
    values = values[values.ne("")]
    if values.empty:
        return None
    return values.iloc[0]


def _join_present(values, separator):
    return separator.join(str(value) for value in values if value)


def _percentage_display_columns(df):
    return [
        column
        for column in df.columns
        if "burn rate" in column or "% Ultimate" in column or column.endswith(" ULR")
    ]


def plot_reserving_kpi_trend(period_metrics, selected_ulr_view):
    """Create the three reserving-component percentage traces for one ULR basis."""
    import plotly.graph_objects as go

    view_config = RESERVING_ULR_VIEW_OPTIONS[selected_ulr_view]
    metrics = period_metrics.copy()
    figure = go.Figure()
    for component in RESERVING_COMPONENTS:
        formula = _component_formula_label(view_config, component["label"])
        customdata = np.column_stack(
            [
                metrics[PERIOD_DISPLAY_COLUMN],
                np.full(len(metrics), component["trace_name"], dtype=object),
                np.full(len(metrics), formula, dtype=object),
                metrics[component["amount_metric_column"]].map(format_hover_currency),
                metrics["ultimate"].map(format_hover_currency),
            ]
        )
        figure.add_trace(
            go.Scatter(
                x=metrics[PERIOD_DISPLAY_COLUMN],
                y=metrics[component["metric_column"]],
                name=component["trace_name"],
                mode="lines+markers",
                line=component["line"],
                marker=component["marker"],
                customdata=customdata,
                hovertemplate=(
                    "<b>Underwriting period:</b> %{customdata[0]}<br>"
                    "<b>Metric:</b> %{customdata[1]}<br>"
                    "<b>Value:</b> %{y:.1%}<br>"
                    "<b>Formula:</b> %{customdata[2]}<br>"
                    f"<b>{component['label']}:</b> %{{customdata[3]}}<br>"
                    "<b>Ultimate Claims:</b> %{customdata[4]}<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        title="Reserving KPI Trends",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        hovermode="closest",
        height=460,
        legend=dict(title=dict(text="Metric", font=dict(color="#111827", size=12)), orientation="h", y=1.12, x=0, font=dict(color="#111827", size=12)),
        margin=dict(l=70, r=25, t=85, b=70),
        font=dict(color="#111827", size=13),
        title_font=dict(color="#111827", size=18),
    )
    figure.update_xaxes(title="Underwriting period", showgrid=False, linecolor="#94a3b8", tickcolor="#94a3b8")
    figure.update_yaxes(
        title="Percentage of Ultimate Claims",
        tickformat=".1%",
        showgrid=True,
        gridcolor="#dbe3ec",
        linecolor="#94a3b8",
        tickcolor="#94a3b8",
        zeroline=True,
        zerolinecolor="#6b7280",
    )
    return figure


def plot_gw_survival_ratio_by_underwriting_period(period_metrics):
    """Create the Survival Ratio trace by underwriting period."""
    return plot_survival_ratio_by_underwriting_period(period_metrics)


def plot_reserve_over_time_by_underwriting_period(
    period_metrics,
    selected_basis=DEFAULT_RESERVE_OVER_TIME_BASIS,
):
    """Create Q4-baseline Reserve Over Time comparison line traces."""
    import plotly.graph_objects as go

    config = get_reserve_over_time_basis_config(selected_basis)
    metrics = period_metrics.copy()
    valid_values = pd.concat(
        [metrics["ratio_t1"], metrics["ratio_t2"]],
        ignore_index=True,
    ).dropna()
    y_range = None
    if not valid_values.empty:
        y_min = min(valid_values.min(), 1.0)
        y_max = max(valid_values.max(), 1.0)
        spread = y_max - y_min
        padding = max(spread * 0.20, 0.01)
        y_range = [y_min - padding, y_max + padding]

    comparisons = (
        {
            "name": "Q4 2025 vs Q1 2026",
            "later_label": "Q1 2026",
            "ratio": "ratio_t1",
            "later_ulr": "ulr_t1",
            "line": {"color": "#1f4e79", "dash": "solid", "symbol": "circle"},
        },
        {
            "name": "Q4 2025 vs Q2 2026",
            "later_label": "Q2 2026",
            "ratio": "ratio_t2",
            "later_ulr": "ulr_t2",
            "line": {"color": "#d97706", "dash": "dash", "symbol": "diamond"},
        },
    )
    figure = go.Figure()
    for comparison in comparisons:
        customdata = np.column_stack(
            [
                metrics[PERIOD_DISPLAY_COLUMN],
                np.full(len(metrics), config["label"], dtype=object),
                np.full(len(metrics), comparison["name"], dtype=object),
                metrics["ulr_t"].map(format_percent),
                metrics[comparison["later_ulr"]].map(format_percent),
                metrics[comparison["ratio"]].map(format_multiple_3),
            ]
        )
        line_style = comparison["line"]
        figure.add_trace(
            go.Scatter(
                x=metrics[PERIOD_DISPLAY_COLUMN],
                y=metrics[comparison["ratio"]],
                mode="lines+markers",
                name=comparison["name"],
                line={
                    "color": line_style["color"],
                    "width": 3,
                    "dash": line_style["dash"],
                },
                marker={
                    "size": 8,
                    "symbol": line_style["symbol"],
                    "color": line_style["color"],
                },
                customdata=customdata,
                hovertemplate=(
                    "<b>Underwriting period:</b> %{customdata[0]}<br>"
                    "<b>Basis:</b> %{customdata[1]}<br>"
                    "<b>Comparison:</b> %{customdata[2]}<br>"
                    "<b>Q4 2025 ULR:</b> %{customdata[3]}<br>"
                    f"<b>{comparison['later_label']} ULR:</b> %{{customdata[4]}}<br>"
                    "<b>Reserve over time ratio:</b> %{customdata[5]}<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        title=config["chart_title"],
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        hovermode="closest",
        height=460,
        showlegend=True,
        legend=dict(
            title=dict(text="Comparison", font=dict(color="#111827", size=12)),
            orientation="h",
            y=1.12,
            x=0,
            font=dict(color="#111827", size=12),
        ),
        margin=dict(l=70, r=25, t=85, b=70),
        font=dict(color="#111827", size=13),
        title_font=dict(color="#111827", size=18),
    )
    figure.update_xaxes(
        title="Underwriting period",
        showgrid=False,
        linecolor="#94a3b8",
        tickcolor="#94a3b8",
    )
    figure.update_yaxes(
        title="Reserve over time ratio",
        ticksuffix="x",
        tickformat=".2f",
        range=y_range,
        showgrid=True,
        gridcolor="#dbe3ec",
        linecolor="#94a3b8",
        tickcolor="#94a3b8",
        zeroline=True,
        zerolinecolor="#6b7280",
    )
    figure.add_hline(
        y=1,
        line_color="#374151",
        line_width=1,
        line_dash="dash",
        annotation_text="1.00x — No ULR change",
        annotation_position="top left",
    )
    return figure


def plot_survival_ratio_by_underwriting_period(
    period_metrics,
    selected_bases=DEFAULT_SURVIVAL_RATIO_BASIS,
):
    """Create selected-basis Survival Ratio traces by underwriting period."""
    import plotly.graph_objects as go

    selected_bases = _normalise_selected_survival_ratio_bases(selected_bases)
    if isinstance(period_metrics, dict):
        metrics_by_basis = period_metrics
    else:
        metrics_by_basis = {selected_bases[0]: period_metrics}

    line_styles = {
        "Gross Written": {"color": "#1f4e79", "dash": "solid", "symbol": "circle"},
        "Gross Earned": {"color": "#0f766e", "dash": "dash", "symbol": "diamond"},
        "Net Written": {"color": "#d97706", "dash": "dot", "symbol": "square"},
        "Net Earned": {"color": "#7c3aed", "dash": "dashdot", "symbol": "triangle-up"},
    }
    figure = go.Figure()
    for basis in selected_bases:
        config = get_survival_ratio_basis_config(basis)
        metrics = metrics_by_basis.get(basis, pd.DataFrame()).copy()
        if metrics.empty:
            continue
        customdata = np.column_stack(
            [
                metrics[PERIOD_DISPLAY_COLUMN],
                np.full(len(metrics), config["label"], dtype=object),
                metrics["survival_ratio"].map(format_multiple),
                metrics["current_total_ibnr"].map(format_hover_currency),
                metrics["paid_claims_movement"].map(format_hover_currency),
            ]
        )
        style = line_styles[basis]
        figure.add_trace(go.Scatter(
            x=metrics[PERIOD_DISPLAY_COLUMN],
            y=metrics["survival_ratio"],
            name=f"{config['label']} Survival Ratio",
            mode="lines+markers",
            line={"color": style["color"], "width": 3, "dash": style["dash"]},
            marker={"size": 8, "symbol": style["symbol"]},
            customdata=customdata,
            hovertemplate=(
                "<b>Underwriting period:</b> %{customdata[0]}<br>"
                "<b>Basis:</b> %{customdata[1]}<br>"
                "<b>Survival ratio:</b> %{customdata[2]}<br>"
                "<b>Current total IBNR:</b> %{customdata[3]}<br>"
                "<b>Paid claims movement:</b> %{customdata[4]}<extra></extra>"
            ),
        ))
    title = (
        get_survival_ratio_basis_config(selected_bases[0])["chart_title"]
        if len(selected_bases) == 1
        else "Survival Ratio by Underwriting Period"
    )
    figure.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        hovermode="closest",
        height=460,
        showlegend=len(selected_bases) > 1,
        legend=dict(
            title=dict(text="Metric", font=dict(color="#111827", size=12)),
            orientation="h",
            y=1.12,
            x=0,
            font=dict(color="#111827", size=12),
        ),
        margin=dict(l=70, r=25, t=85, b=70),
        font=dict(color="#111827", size=13),
        title_font=dict(color="#111827", size=18),
    )
    figure.update_xaxes(
        title="Underwriting period",
        showgrid=False,
        linecolor="#94a3b8",
        tickcolor="#94a3b8",
    )
    figure.update_yaxes(
        title="Survival ratio",
        ticksuffix="x",
        tickformat=".1f",
        showgrid=True,
        gridcolor="#dbe3ec",
        linecolor="#94a3b8",
        tickcolor="#94a3b8",
        zeroline=True,
        zerolinecolor="#6b7280",
    )
    figure.add_hline(y=0, line_color="#374151", line_width=1.5)
    return figure


def plot_ibnr_burn_rate_by_underwriting_period(
    period_metrics,
    selected_bases=DEFAULT_IBNR_BURN_BASIS,
):
    """Create selected-basis IBNR burn-rate traces by underwriting period."""
    import plotly.graph_objects as go

    selected_bases = _normalise_selected_ibnr_bases(selected_bases)
    if isinstance(period_metrics, dict):
        metrics_by_basis = period_metrics
    else:
        metrics_by_basis = {selected_bases[0]: period_metrics}

    line_styles = {
        "Gross Written": {"color": "#1f4e79", "dash": "solid", "symbol": "circle"},
        "Gross Earned": {"color": "#0f766e", "dash": "dash", "symbol": "diamond"},
        "Net Written": {"color": "#d97706", "dash": "dot", "symbol": "square"},
        "Net Earned": {"color": "#7c3aed", "dash": "dashdot", "symbol": "triangle-up"},
    }
    figure = go.Figure()
    for basis in selected_bases:
        config = get_ibnr_basis_config(basis)
        metrics = metrics_by_basis.get(basis, pd.DataFrame()).copy()
        if metrics.empty:
            continue
        customdata = np.column_stack(
            [
                metrics[PERIOD_DISPLAY_COLUMN],
                np.full(len(metrics), config["label"], dtype=object),
                metrics["incurred_movement"].map(format_hover_currency),
                metrics["previous_total_ibnr"].map(format_hover_currency),
            ]
        )
        style = line_styles[basis]
        figure.add_trace(go.Scatter(
            x=metrics[PERIOD_DISPLAY_COLUMN],
            y=metrics["ibnr_burn_rate"],
            name=f"{config['label']} IBNR Burn Rate",
            mode="lines+markers",
            line={"color": style["color"], "width": 3, "dash": style["dash"]},
            marker={"size": 8, "symbol": style["symbol"]},
            customdata=customdata,
            hovertemplate=(
                "<b>Underwriting period:</b> %{customdata[0]}<br>"
                "<b>Basis:</b> %{customdata[1]}<br>"
                "<b>IBNR burn rate:</b> %{y:.1%}<br>"
                "<b>Incurred claims movement:</b> %{customdata[2]}<br>"
                "<b>Previous total IBNR:</b> %{customdata[3]}<extra></extra>"
            ),
        ))
    title = (
        get_ibnr_basis_config(selected_bases[0])["chart_title"]
        if len(selected_bases) == 1
        else "IBNR Burn Rate by Underwriting Period"
    )
    figure.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        hovermode="closest",
        height=460,
        showlegend=len(selected_bases) > 1,
        legend=dict(
            title=dict(text="Metric", font=dict(color="#111827", size=12)),
            orientation="h",
            y=1.12,
            x=0,
            font=dict(color="#111827", size=12),
        ),
        margin=dict(l=70, r=25, t=85, b=70),
        font=dict(color="#111827", size=13),
        title_font=dict(color="#111827", size=18),
    )
    figure.update_xaxes(
        title="Underwriting period",
        showgrid=False,
        linecolor="#94a3b8",
        tickcolor="#94a3b8",
    )
    figure.update_yaxes(
        title="IBNR burn rate",
        tickformat=".1%",
        showgrid=True,
        gridcolor="#dbe3ec",
        linecolor="#94a3b8",
        tickcolor="#94a3b8",
        zeroline=True,
        zerolinecolor="#6b7280",
    )
    figure.add_hline(y=0, line_color="#374151", line_width=1.5)
    return figure


def safe_ratio(numerator, denominator):
    """Return a decimal ratio, preserving missing and zero denominators as NaN."""
    numerator_series = pd.to_numeric(numerator, errors="coerce")
    denominator_series = pd.to_numeric(denominator, errors="coerce")
    return numerator_series.divide(denominator_series.where(denominator_series != 0))


def format_currency(value):
    """Use compact currency formatting and retain negative reserve releases."""
    if value is None or pd.isna(value):
        return "N/A"
    value = float(value)
    sign, absolute = ("-", abs(value)) if value < 0 else ("", value)
    if absolute >= 1_000_000_000:
        return f"{sign}${absolute / 1_000_000_000:.2f}bn"
    if absolute >= 1_000_000:
        return f"{sign}${absolute / 1_000_000:.0f}m"
    return f"{sign}${absolute:,.0f}"


def format_hover_currency(value):
    """Format chart hover money with one decimal in compact large-value units."""
    if value is None or pd.isna(value):
        return "N/A"
    value = float(value)
    sign, absolute = ("-", abs(value)) if value < 0 else ("", value)
    if absolute >= 1_000_000_000:
        return f"{sign}${absolute / 1_000_000_000:.1f}bn"
    if absolute >= 1_000_000:
        return f"{sign}${absolute / 1_000_000:.1f}m"
    return f"{sign}${absolute:,.0f}"


def format_percent(value):
    """Format an internal decimal ratio once; 0.25 is displayed as 25.0%."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.1f}%"


def format_multiple(value):
    """Format an internal ratio as a multiple rather than a percentage."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.1f}x"


def format_multiple_2(value):
    """Format a multiple with two decimals for Reserve Over Time comparisons."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.2f}x"


def format_multiple_3(value):
    """Format a multiple with three decimals for close-to-1.00x chart values."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.3f}x"


def _required_amount_columns(view_config):
    return [
        view_config["premium_col"],
        view_config["ultimate_col"],
        view_config["gibner_col"],
        view_config["sibner_col"],
        view_config["major_event_col"],
    ]


def get_ibnr_basis_config(selected_basis):
    """Return a copy of the selected IBNR burn-rate basis configuration."""
    if selected_basis not in IBNR_BURN_BASIS_CONFIG:
        selected_basis = DEFAULT_IBNR_BURN_BASIS
    return dict(IBNR_BURN_BASIS_CONFIG[selected_basis])


def get_survival_ratio_basis_config(selected_basis):
    """Return a copy of the selected Survival Ratio basis configuration."""
    if selected_basis not in SURVIVAL_RATIO_BASIS_CONFIG:
        selected_basis = DEFAULT_SURVIVAL_RATIO_BASIS
    return dict(SURVIVAL_RATIO_BASIS_CONFIG[selected_basis])


def get_reserve_over_time_basis_config(selected_basis):
    """Return a copy of the selected Reserve Over Time basis configuration."""
    if selected_basis not in RESERVE_OVER_TIME_BASIS_CONFIG:
        selected_basis = DEFAULT_RESERVE_OVER_TIME_BASIS
    return dict(RESERVE_OVER_TIME_BASIS_CONFIG[selected_basis])


def _normalise_selected_ibnr_bases(selected_bases):
    if selected_bases is None:
        return [DEFAULT_IBNR_BURN_BASIS]
    if isinstance(selected_bases, str):
        selected_bases = [selected_bases]
    normalised = [basis for basis in selected_bases if basis in IBNR_BURN_BASIS_CONFIG]
    return normalised or [DEFAULT_IBNR_BURN_BASIS]


def _normalise_selected_survival_ratio_bases(selected_bases):
    if selected_bases is None:
        return [DEFAULT_SURVIVAL_RATIO_BASIS]
    if isinstance(selected_bases, str):
        selected_bases = [selected_bases]
    normalised = [
        basis for basis in selected_bases if basis in SURVIVAL_RATIO_BASIS_CONFIG
    ]
    return normalised or [DEFAULT_SURVIVAL_RATIO_BASIS]


def _required_ibnr_burn_rate_columns(config):
    return [
        config["current_incurred"],
        config["previous_incurred"],
        config["previous_ibnr"],
        config["movement"],
        config["rate"],
    ]


def _all_ibnr_burn_rate_source_columns():
    keys = (
        "current_incurred",
        "previous_incurred",
        "previous_ibnr",
        "movement",
        "rate",
        "rate_pct",
        "current_incurred_count",
        "previous_incurred_count",
        "previous_ibnr_count",
    )
    return [
        config[key]
        for config in IBNR_BURN_BASIS_CONFIG.values()
        for key in keys
    ]


def _required_survival_ratio_columns(config):
    return [
        config["reserve"],
        config["paid_current"],
        config["paid_previous"],
        config["paid_movement"],
        config["ratio"],
    ]


def _all_survival_ratio_source_columns():
    keys = ("reserve", "paid_current", "paid_previous", "paid_movement", "ratio")
    return [
        config[key]
        for config in SURVIVAL_RATIO_BASIS_CONFIG.values()
        for key in keys
    ]


def _required_reserve_over_time_columns(config):
    return [
        config["ultimate_t"],
        config["premium_t"],
        config["ulr_t"],
        config["ultimate_t1"],
        config["premium_t1"],
        config["ulr_t1"],
        config["ultimate_t2"],
        config["premium_t2"],
        config["ulr_t2"],
        config["ratio_t1"],
        config["ratio_t2"],
    ]


def _all_reserve_over_time_source_columns():
    keys = (
        "ultimate_t",
        "premium_t",
        "ulr_t",
        "ultimate_t1",
        "premium_t1",
        "ulr_t1",
        "ultimate_t2",
        "premium_t2",
        "ulr_t2",
        "ratio_t1",
        "ratio_t2",
    )
    return [
        config[key]
        for config in RESERVE_OVER_TIME_BASIS_CONFIG.values()
        for key in keys
    ]


def _survival_ratio_display_columns(config):
    short_code = config["short_code"]
    return [
        f"Current total IBNR ({short_code})",
        f"Current paid claims ({short_code})",
        f"Previous paid claims ({short_code})",
        f"Paid claims movement ({short_code})",
        f"Survival ratio ({short_code})",
    ]


def _ibnr_burn_rate_display_columns(config):
    short_code = config["short_code"]
    return [
        f"Current incurred claims ({short_code})",
        f"Previous incurred claims ({short_code})",
        f"Incurred claims movement ({short_code})",
        f"Previous total IBNR ({short_code})",
        f"IBNR burn rate ({short_code})",
    ]


def _component_formula_label(view_config, component_label):
    return f"{view_config['prefix']} {component_label} / {view_config['prefix']} Ultimate"


def _canonicalise_expected_columns(df):
    expected_columns = set(DIMENSION_COLUMNS) | _expected_numeric_columns()
    return _canonicalise_columns(df, expected_columns)


def _canonicalise_columns(df, expected_columns):
    """Rename known columns despite harmless source whitespace or casing differences."""
    normalised_expected = {_normalise_column_name(column): column for column in expected_columns}
    rename_map = {}
    for column in df.columns:
        canonical_name = normalised_expected.get(_normalise_column_name(column))
        if canonical_name and column != canonical_name and canonical_name not in df.columns:
            rename_map[column] = canonical_name
    return df.rename(columns=rename_map)


def _expected_numeric_columns():
    return {
        column
        for config in RESERVING_ULR_VIEW_OPTIONS.values()
        for key, column in config.items()
        if key.endswith("_col")
    }


def _normalise_column_name(column):
    return re.sub(r"\s+", " ", str(column).strip()).upper()


def _underwriting_period_info(value):
    """Return sortable and clean display forms without monthly-period parsing."""
    if pd.isna(value):
        return "2|", "N/A"
    if isinstance(value, (int, np.integer)):
        return f"0|{int(value):012d}", str(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        if float(value).is_integer():
            return f"0|{int(value):012d}", str(int(value))
        return f"0|{float(value):020.6f}", format(float(value), "g")
    text = str(value).strip()
    if not text:
        return "2|", "N/A"
    decimal_year_match = re.fullmatch(r"([+-]?\d+)\.0+", text)
    if decimal_year_match:
        integer_period = int(decimal_year_match.group(1))
        return f"0|{integer_period:012d}", str(integer_period)
    numeric_match = re.search(r"(?<!\d)(\d{4,})(?!\d)", text)
    if numeric_match:
        return f"0|{int(numeric_match.group(1)):012d}|{text}", text
    return f"1|{text.casefold()}", text


def _has_valid_underwriting_period(df):
    """Treat blank and null period labels as invalid rather than charting them as N/A."""
    if UNDERWRITING_PERIOD_COLUMN not in df.columns:
        return False
    periods = df[UNDERWRITING_PERIOD_COLUMN]
    return periods.notna().any() and periods.dropna().astype(str).str.strip().ne("").any()


def _is_underwriting_year(df, year):
    """Identify a year in a display label, including labels such as ``AY 2019``."""
    if PERIOD_DISPLAY_COLUMN not in df.columns:
        return pd.Series(False, index=df.index)
    return df[PERIOD_DISPLAY_COLUMN].astype(str).str.contains(
        rf"(?<!\d){int(year)}(?:\.0+)?(?!\d)",
        regex=True,
        na=False,
    )
