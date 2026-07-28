"""Reserving KPI Analysis page and pure data-preparation helpers.

The prepared Dataiku KPI dataset is the source of truth for reserving amounts.
Ratios remain decimal ratios internally and are calculated from summed amounts.
"""

import html
import re

import numpy as np
import pandas as pd


RESERVING_KPI_DATASET = "RECON_ADS_RESERVING_RESULTS_RESERVING_KPIS"
IBNR_BURN_RATE_DATASET = "GW_IBNR_BURN_RATE_Q2_2026_VS_Q4_2025"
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


def _ibnr_burn_basis_config(short_code, label, explanation):
    return {
        "short_code": short_code,
        "label": label,
        "current_incurred": f"{short_code}_INCURRED_CLAIMS_T",
        "previous_incurred": f"{short_code}_INCURRED_CLAIMS_T_MINUS_1",
        "previous_ibnr": f"{short_code}_TOTAL_IBNR_T_MINUS_1",
        "movement": f"{short_code}_INCURRED_CLAIMS_MOVEMENT",
        "rate": f"{short_code}_IBNR_BURN_RATE",
        "rate_pct": f"{short_code}_IBNR_BURN_RATE_PCT",
        "current_incurred_count": f"{short_code}_CURRENT_INCURRED_ROW_COUNT",
        "previous_incurred_count": f"{short_code}_PREVIOUS_INCURRED_ROW_COUNT",
        "previous_ibnr_count": f"{short_code}_PREVIOUS_TOTAL_IBNR_ROW_COUNT",
        "normalised_rate": f"_{short_code}_IBNR_BURN_RATE_RATIO",
        "chart_title": f"{label} IBNR Burn Rate by Underwriting Period",
        "detail_title": f"{label} IBNR Burn Rate Detail",
        "explanation": explanation,
    }


IBNR_BURN_BASIS_CONFIG = {
    "Gross Written": _ibnr_burn_basis_config(
        "GW",
        "Gross Written",
        "gross RI type, earned and unearned business",
    ),
    "Gross Earned": _ibnr_burn_basis_config(
        "GE",
        "Gross Earned",
        "gross RI type, earned business only",
    ),
    "Net Written": _ibnr_burn_basis_config(
        "NW",
        "Net Written",
        "gross plus the configured ceded RI types, earned and unearned business",
    ),
    "Net Earned": _ibnr_burn_basis_config(
        "NE",
        "Net Earned",
        "gross plus the configured ceded RI types, earned business only",
    ),
}
IBNR_BURN_BASIS_OPTIONS = tuple(IBNR_BURN_BASIS_CONFIG)
DEFAULT_IBNR_BURN_BASIS = "Gross Written"

# Backwards-compatible Gross Written aliases used by existing callers/tests.
_DEFAULT_IBNR_CONFIG = IBNR_BURN_BASIS_CONFIG[DEFAULT_IBNR_BURN_BASIS]
IBNR_BURN_RATE_AMOUNT_COLUMNS = [
    _DEFAULT_IBNR_CONFIG["current_incurred"],
    _DEFAULT_IBNR_CONFIG["previous_incurred"],
    _DEFAULT_IBNR_CONFIG["previous_ibnr"],
]
IBNR_BURN_RATE_MOVEMENT_COLUMN = _DEFAULT_IBNR_CONFIG["movement"]
IBNR_BURN_RATE_PERCENT_COLUMN = _DEFAULT_IBNR_CONFIG["rate_pct"]
IBNR_BURN_RATE_RATIO_COLUMN = _DEFAULT_IBNR_CONFIG["rate"]
IBNR_BURN_RATE_NORMALISED_COLUMN = _DEFAULT_IBNR_CONFIG["normalised_rate"]
IBNR_BURN_RATE_REQUIRED_COLUMNS = [*DIMENSION_COLUMNS, *IBNR_BURN_RATE_AMOUNT_COLUMNS]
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

    selected_ibnr_burn_basis = render_ibnr_burn_rate_section(selected_segment)

    with st.expander("How these reserving KPIs are calculated"):
        ibnr_config = get_ibnr_basis_config(selected_ibnr_burn_basis)
        st.markdown(
            f"""
            - **GIBNER** = IBNER + IBNYR where `SPECIFIC_IBNR_FLAG = 0`.
            - **SIBNER** = SIBNER + GIBNER where `SPECIFIC_IBNR_FLAG = 1` and
              `CLAIM_SIZE` is AT, LL or ME.
            - **Major Event** = SIBNER + GIBNER where `SPECIFIC_IBNR_FLAG = 1`
              and `CLAIM_SIZE` is ME.
            - **ULR** = Ultimate Claims / Premium.
            - **GIBNER % Ultimate** = GIBNER / Ultimate Claims.
            - **SIBNER % Ultimate** = SIBNER / Ultimate Claims.
            - **Major Event % Ultimate** = Major Event / Ultimate Claims.

            Major Event is shown separately for additional detail, but is already included in
            SIBNER: do not add it again, and do not sum the three chart
            lines. Ultimate Claims remains the full denominator. Streamlit sums amounts
            before calculating ratios; it does not recreate raw reserving logic. The
            upstream Dataiku dataset performs the raw reserving calculation. Negative reserve
            releases remain visible. Non-ME is not stored separately in this frontend dataset;
            if needed, derive it as total SIBNER minus Major Event.

            **{ibnr_config['label']} IBNR burn rate** uses {ibnr_config['explanation']}.
            The configured ceded RI types are `ceded_QS`, `ceded_WAQS`, `ceded_FAC`,
            `ceded_XoL` and `ceded_XoL_Agg`.

            **IBNR burn rate** = movement in incurred claims between the current and
            previous runs / previous-run total IBNR.

            Current valuation: **2026 Q2 full close**. Previous valuation: **2025 Q4 full
            close**.

            A positive rate means incurred claims increased relative to prior IBNR; a negative
            rate means they decreased. An unusually large rate may be caused by a very small
            previous IBNR denominator. A zero-denominator rate is shown as `N/A` in the table
            and as a gap in the chart. The chart compares underwriting periods using the
            selected current and previous processing runs; it is not a historical processing-run
            trend.
            """
        )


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

    expected_columns = set(DIMENSION_COLUMNS) | {
        "CURRENT_PROCESSING_RUN_ID",
        "PREVIOUS_PROCESSING_RUN_ID",
        "CURRENT_SNAPSHOT_DATE",
        "PREVIOUS_SNAPSHOT_DATE",
    }
    for config in IBNR_BURN_BASIS_CONFIG.values():
        expected_columns.update(
            config[key]
            for key in (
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
        )
    prepared = _canonicalise_columns(df.copy(), expected_columns)
    numeric_columns = set()
    for config in IBNR_BURN_BASIS_CONFIG.values():
        numeric_columns.update(
            config[key]
            for key in (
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
        )
    for column in numeric_columns:
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    for config in IBNR_BURN_BASIS_CONFIG.values():
        if config["rate"] in prepared.columns:
            prepared[config["normalised_rate"]] = prepared[config["rate"]]
        elif config["rate_pct"] in prepared.columns:
            # The _PCT source column stores percentage points, e.g. 50.0 for 50%.
            prepared[config["normalised_rate"]] = prepared[config["rate_pct"]] / 100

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


def get_ibnr_basis_config(selected_basis=DEFAULT_IBNR_BURN_BASIS):
    """Return the single source-of-truth mapping for one IBNR burn-rate basis."""
    return IBNR_BURN_BASIS_CONFIG.get(
        selected_basis,
        IBNR_BURN_BASIS_CONFIG[DEFAULT_IBNR_BURN_BASIS],
    )


def _ibnr_burn_rate_required_columns(selected_basis):
    config = get_ibnr_basis_config(selected_basis)
    return [
        *DIMENSION_COLUMNS,
        config["current_incurred"],
        config["previous_incurred"],
        config["previous_ibnr"],
        config["movement"],
    ]


def validate_ibnr_burn_rate_data(df, selected_basis=DEFAULT_IBNR_BURN_BASIS):
    """Return actionable errors for one selected prepared IBNR basis."""
    if df is None or df.empty:
        return ["No rows are available in the IBNR burn-rate dataset."]

    missing_columns = [
        column for column in _ibnr_burn_rate_required_columns(selected_basis)
        if column not in df.columns
    ]
    if missing_columns:
        return [
            "Missing required IBNR burn-rate column(s): " + ", ".join(missing_columns) + "."
        ]
    config = get_ibnr_basis_config(selected_basis)
    if config["rate"] not in df.columns and config["rate_pct"] not in df.columns:
        return [
            f"Missing required IBNR burn-rate field for {selected_basis}: "
            f"{config['rate']} or {config['rate_pct']}."
        ]
    if not _has_valid_underwriting_period(df):
        return ["No valid underwriting periods are available for IBNR burn-rate analysis."]
    return []


def aggregate_ibnr_burn_rate_by_underwriting_period(
    df,
    selected_basis=DEFAULT_IBNR_BURN_BASIS,
):
    """Sum selected-basis amounts by underwriting period and derive its burn rate.

    The percentage supplied by the prepared dataset is intentionally not averaged. This
    preserves the correct ratio when the selected scope contains multiple entities or
    reserving segments.
    """
    return _aggregate_ibnr_burn_rate(
        df,
        [PERIOD_SORT_COLUMN, PERIOD_DISPLAY_COLUMN],
        selected_basis,
    )


def build_ibnr_burn_rate_detail_table(
    df,
    selected_basis=DEFAULT_IBNR_BURN_BASIS,
):
    """Build a display-ready table from the selected basis' row-level fields."""
    config = get_ibnr_basis_config(selected_basis)
    if df is None or df.empty or any(
        column not in df.columns
        for column in (
            ENTITY_COLUMN,
            RESERVING_SEGMENT_COLUMN,
            PERIOD_SORT_COLUMN,
            PERIOD_DISPLAY_COLUMN,
            config["current_incurred"],
            config["previous_incurred"],
            config["previous_ibnr"],
        )
    ):
        return pd.DataFrame(
            columns=[
                "Entity",
                "Reserving segment",
                "Underwriting period",
                "Current incurred claims",
                "Previous incurred claims",
                "Incurred claims movement",
                "Previous total IBNR",
                "IBNR burn rate",
            ]
        )
    current = pd.to_numeric(df[config["current_incurred"]], errors="coerce")
    previous = pd.to_numeric(df[config["previous_incurred"]], errors="coerce")
    previous_ibnr = pd.to_numeric(df[config["previous_ibnr"]], errors="coerce")
    if config["movement"] in df.columns:
        movement = pd.to_numeric(df[config["movement"]], errors="coerce")
    else:
        movement = current - previous
    rate = _ibnr_rate_series(df, config)
    detail = pd.DataFrame(
        {
            "Entity": df[ENTITY_COLUMN],
            "Reserving segment": df[RESERVING_SEGMENT_COLUMN],
            "Underwriting period": df[PERIOD_DISPLAY_COLUMN],
            PERIOD_SORT_COLUMN: df[PERIOD_SORT_COLUMN],
            "Current incurred claims": current,
            "Previous incurred claims": previous,
            "Incurred claims movement": movement,
            "Previous total IBNR": previous_ibnr,
            "IBNR burn rate": rate,
        }
    )
    detail = (
        detail.sort_values(
            [PERIOD_SORT_COLUMN, "Reserving segment", "Entity"],
            ascending=[False, True, True],
            kind="stable",
        )
        .drop(columns=PERIOD_SORT_COLUMN)
        .reset_index(drop=True)
    )
    return detail[
        [
            "Entity",
            "Reserving segment",
            "Underwriting period",
            "Current incurred claims",
            "Previous incurred claims",
            "Incurred claims movement",
            "Previous total IBNR",
            "IBNR burn rate",
        ]
    ]


def _aggregate_ibnr_burn_rate(df, group_columns, selected_basis=DEFAULT_IBNR_BURN_BASIS):
    """Aggregate selected-basis amounts and calculate the ratio once."""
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


def _ibnr_rate_series(df, config):
    """Return the selected source rate as a decimal without double percentage scaling."""
    if config["rate"] in df.columns:
        return pd.to_numeric(df[config["rate"]], errors="coerce")
    if config["rate_pct"] in df.columns:
        return pd.to_numeric(df[config["rate_pct"]], errors="coerce") / 100
    return pd.Series(np.nan, index=df.index, dtype=float)


def render_ibnr_burn_rate_section(
    selected_segment,
    selected_basis=None,
):
    """Render the selected IBNR burn-rate diagnostics independently of ULR."""
    import streamlit as st

    st.subheader("IBNR Burn Rate Analysis")
    if selected_basis is None:
        selected_basis = st.radio(
            "IBNR burn rate basis",
            options=IBNR_BURN_BASIS_OPTIONS,
            index=0,
            horizontal=True,
            key="reserving_ibnr_burn_basis_main",
        )
    config = get_ibnr_basis_config(selected_basis)
    st.caption(
        "Shows how much of the IBNR held at the 2025 Q4 full close emerged into "
        "incurred claims by the 2026 Q2 full close."
    )
    st.caption(
        "Higher positive values could indicate weaker previous IBNR and should be reviewed "
        "in context."
    )
    st.caption(
        f"Selected basis: {config['label']}. This section is not affected by the selected "
        "ULR basis."
    )

    with st.spinner("Loading IBNR burn-rate dataset..."):
        raw_df = load_ibnr_burn_rate_dataset()
    if raw_df.empty:
        st.info(
            "IBNR burn-rate data is unavailable locally. Confirm that "
            f"{IBNR_BURN_RATE_DATASET} exists and is accessible in the live Dataiku project."
        )
        return selected_basis

    prepared_df = prepare_ibnr_burn_rate_data(raw_df)
    errors = validate_ibnr_burn_rate_data(prepared_df, selected_basis)
    if errors:
        st.error("IBNR burn-rate data is not ready: " + " ".join(errors))
        return selected_basis

    selected_scope_df = filter_reserving_segment(prepared_df, selected_segment)
    if selected_scope_df.empty:
        st.info("No IBNR burn-rate rows are available for the selected reserving segment.")
        return selected_basis
    selected_scope_errors = validate_ibnr_burn_rate_data(selected_scope_df, selected_basis)
    if selected_scope_errors:
        st.info(" ".join(selected_scope_errors))
        return selected_basis

    detail_df = build_ibnr_burn_rate_detail_table(selected_scope_df, selected_basis)
    if detail_df.empty:
        st.info("IBNR burn rate cannot be calculated for the selected scope.")
        return selected_basis

    st.subheader(config["detail_title"])
    st.caption(
        f"Current run: {CURRENT_PROCESSING_RUN_ID} — {CURRENT_RESERVE_PERIOD} | "
        f"Previous run: {PREVIOUS_PROCESSING_RUN_ID} — {PREVIOUS_RESERVE_PERIOD}"
    )
    render_ibnr_burn_rate_detail_table(detail_df)

    period_metrics = aggregate_ibnr_burn_rate_by_underwriting_period(
        selected_scope_df,
        selected_basis,
    )
    if period_metrics.empty:
        st.info("No valid underwriting periods are available for IBNR burn-rate analysis.")
        return selected_basis

    exclude_2019 = st.checkbox(
        "Exclude 2019 underwriting period from chart",
        value=True,
        key="ibnr_burn_rate_exclude_2019_default_on",
        help="This affects only the chart; the IBNR Burn Rate Detail table remains complete.",
    )
    chart_metrics = (
        period_metrics.loc[~_is_underwriting_year(period_metrics, 2019)].copy()
        if exclude_2019
        else period_metrics
    )
    if chart_metrics.empty:
        st.info("No underwriting periods remain after excluding 2019 from the chart.")
    elif chart_metrics["ibnr_burn_rate"].notna().any():
        st.plotly_chart(
            plot_ibnr_burn_rate_by_underwriting_period(chart_metrics, selected_basis),
            use_container_width=True,
            theme=None,
        )
    elif chart_metrics["previous_total_ibnr"].isna().all() or (
        chart_metrics["previous_total_ibnr"].fillna(0) == 0
    ).all():
        st.info("Previous total IBNR is zero or null for all displayed underwriting periods.")
    else:
        st.info("IBNR burn rate cannot be calculated for the selected scope.")
    return selected_basis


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
    """Render a light, scrollable, sticky-header diagnostic table."""
    import streamlit as st

    st.markdown(_reserving_kpi_table_html(detail_df), unsafe_allow_html=True)


def render_ibnr_burn_rate_detail_table(detail_df):
    """Render the burn-rate detail table with the same light dashboard table style."""
    import streamlit as st

    st.markdown(
        _reserving_kpi_table_html(
            detail_df,
            formatter=_format_ibnr_burn_rate_detail_display,
        ),
        unsafe_allow_html=True,
    )


def _reserving_kpi_table_html(detail_df, formatter=None):
    if formatter is None:
        formatter = _format_reserving_kpi_detail_display
    display_df = formatter(detail_df)
    column_widths = _reserving_kpi_table_column_widths(display_df)
    header_html = "".join(
        "<th style='width:{width}px;min-width:{width}px;max-width:{width}px' title='{title}'>{label}</th>".format(
            width=column_widths[column], title=html.escape(str(column)), label=html.escape(str(column))
        )
        for column in display_df.columns
    )
    rows_html = []
    for _, row in display_df.iterrows():
        cells = []
        for column in display_df.columns:
            align = "left" if column in {"Entity", "Reserving segment"} else "right"
            if column == "Underwriting period":
                align = "center"
            value = row[column]
            cells.append("<td style='text-align:{align};' title='{title}'>{value}</td>".format(
                align=align, title=html.escape(str(value)), value=html.escape(str(value))
            ))
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    table_width = sum(column_widths.values())
    table_height = 46 + min(max(len(display_df), 2), 14) * 32
    return (
        "<style>"
        ".reserving-kpi-table-scroll{{overflow:auto;max-height:{height}px;border:1px solid #d9e2ec;border-radius:6px;background:#ffffff;margin-bottom:1rem;}}"
        ".reserving-kpi-table{{border-collapse:collapse;min-width:{width}px;width:100%;font-size:0.82rem;color:#111827;}}"
        ".reserving-kpi-table th{{position:sticky;top:0;background:#f8fafc;color:#111827;border-bottom:1px solid #cbd5e1;padding:0.55rem 0.65rem;text-align:left;font-weight:700;white-space:nowrap;z-index:1;}}"
        ".reserving-kpi-table td{{border-bottom:1px solid #e5e7eb;padding:0.48rem 0.65rem;white-space:nowrap;background:#ffffff;}}"
        ".reserving-kpi-table tbody tr:nth-child(even) td{{background:#f9fafb;}}"
        ".reserving-kpi-table tbody tr:hover td{{background:#eff6ff;}}"
        "</style><div class='reserving-kpi-table-scroll'><table class='reserving-kpi-table'>"
        "<thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table></div>"
    ).format(height=table_height, width=table_width, header=header_html, rows="".join(rows_html))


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


def _format_ibnr_burn_rate_detail_display(detail_df):
    """Use existing compact money and percentage formatting for burn-rate details."""
    display_df = detail_df.copy()
    percentage_columns = ["IBNR burn rate"]
    amount_columns = [
        "Current incurred claims",
        "Previous incurred claims",
        "Incurred claims movement",
        "Previous total IBNR",
    ]
    for column in percentage_columns:
        if column in display_df.columns:
            display_df[column] = display_df[column].map(format_percent)
    for column in amount_columns:
        if column in display_df.columns:
            display_df[column] = display_df[column].map(format_currency)
    return display_df.fillna("N/A")


def _reserving_kpi_table_column_widths(display_df):
    widths = {"Entity": 120, "Reserving segment": 210, "Underwriting period": 132}
    for column in display_df.columns:
        widths.setdefault(column, 170 if "%" in column else 155)
    return widths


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


def plot_ibnr_burn_rate_by_underwriting_period(
    period_metrics,
    selected_basis=DEFAULT_IBNR_BURN_BASIS,
):
    """Create one selected-basis IBNR burn-rate trace by underwriting period."""
    import plotly.graph_objects as go

    config = get_ibnr_basis_config(selected_basis)
    metrics = period_metrics.copy()
    customdata = np.column_stack(
        [
            metrics[PERIOD_DISPLAY_COLUMN],
            np.full(len(metrics), config["label"], dtype=object),
            metrics["incurred_movement"].map(format_hover_currency),
            metrics["previous_total_ibnr"].map(format_hover_currency),
        ]
    )
    figure = go.Figure(
        go.Scatter(
            x=metrics[PERIOD_DISPLAY_COLUMN],
            y=metrics["ibnr_burn_rate"],
            name=f"{config['label']} IBNR Burn Rate",
            mode="lines+markers",
            line={"color": "#1f4e79", "width": 3, "dash": "solid"},
            marker={"size": 8, "symbol": "circle"},
            customdata=customdata,
            hovertemplate=(
                "<b>Underwriting period:</b> %{customdata[0]}<br>"
                "<b>Basis:</b> %{customdata[1]}<br>"
                "<b>IBNR burn rate:</b> %{y:.1%}<br>"
                "<b>Incurred claims movement:</b> %{customdata[2]}<br>"
                "<b>Previous total IBNR:</b> %{customdata[3]}<extra></extra>"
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


def _required_amount_columns(view_config):
    return [
        view_config["premium_col"],
        view_config["ultimate_col"],
        view_config["gibner_col"],
        view_config["sibner_col"],
        view_config["major_event_col"],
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
