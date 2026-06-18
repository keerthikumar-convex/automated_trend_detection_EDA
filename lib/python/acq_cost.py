import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ACQ_COST_PORTFOLIO_DATASET = "ACQ_COST_PORTFOLIO_BY_PERIOD"
ACQ_COST_BY_BROKER_DATASET = "ACQ_COST_BY_BROKER_PERIOD"
ACQ_COST_BY_COUNTRY_DATASET = "ACQ_COST_BY_COUNTRY_PERIOD"
ACQ_COST_BY_PLACING_BASIS_DATASET = "ACQ_COST_BY_PLACING_BASIS_PERIOD"
ACQ_COST_BY_RISK_CODE_DATASET = "ACQ_COST_BY_RISK_CODE_PERIOD"
ACQ_COST_BY_BROKER_PLACING_BASIS_DATASET = "ACQ_COST_BY_BROKER_PLACING_BASIS_PERIOD"
ACQ_COST_ULR_PORTFOLIO_DATASET = "ACQ_COST_ULR_PORTFOLIO_BY_PERIOD"

PERIOD_COLUMN = "ACCOUNTING_PERIOD"
PERIOD_STR_COLUMN = "ACCOUNTING_PERIOD_STR"
PERIOD_DATE_COLUMN = "ACCOUNTING_PERIOD_DATE"
PERIOD_LABEL_COLUMN = "ACCOUNTING_PERIOD_LABEL"
RESERVING_SEGMENT_COLUMN = "RESERVING_SEGMENT"
CURRENCY_COLUMN = "CURRENCY"

BROKER_GROUP_COLUMN = "BROKER_GROUP"
COUNTRY_COLUMN = "ASSURED_COUNTRY"
PLACING_BASIS_COLUMN = "PLACING_BASIS_INRISK"
RISK_CODE_COLUMN = "FINAL_RISK_CODE"

PREMIUM_COLUMN = "GROSS_WRITTEN_PREMIUM"
SPEND_COLUMN = "GROSS_ACQ_COST_SPEND"
RAW_ACQ_COST_COLUMN = "TOTAL_GROSS_ACQ_COSTS_RAW"
MAGNITUDE_COLUMN = "GROSS_ACQ_COST_MAGNITUDE"
RATIO_COLUMN = "ACQ_COST_RATIO"
RATIO_PCT_COLUMN = "ACQ_COST_RATIO_PCT"

RISK_PREMIUM_COLUMN = "WEIGHTED_GWP"
RISK_SPEND_COLUMN = "WEIGHTED_ACQ_COST_SPEND"
RISK_RAW_ACQ_COST_COLUMN = "WEIGHTED_TOTAL_GROSS_ACQ_COSTS_RAW"
RISK_MAGNITUDE_COLUMN = "WEIGHTED_ACQ_COST_MAGNITUDE"

ULR_PREMIUM_COLUMN = "TOTAL_PREMIUM"
ULR_PREMIUM_M_COLUMN = "TOTAL_PREMIUM_M"
ACQ_COST_SPEND_M_COLUMN = "ACQ_COST_SPEND_M"
WEIGHTED_ULR_PCT_COLUMN = "WEIGHTED_ULR_PCT"
ULR_TYPE_COLUMN = "ULR_TYPE"

ACQ_COST_RANK_BY_SPEND = "Acquisition Cost $"
ACQ_COST_RANK_BY_RATIO = "Acquisition Cost %"
ACQ_COST_RANK_BY_PREMIUM = "Premium $"
ACQ_COST_RANKING_OPTIONS = [
    ACQ_COST_RANK_BY_SPEND,
    ACQ_COST_RANK_BY_RATIO,
    ACQ_COST_RANK_BY_PREMIUM,
]
RANKING_METRIC_COLUMN = "ACQ_COST_RANKING_METRIC"
PERIOD_AVG_RANKING_METRIC_COLUMN = "PERIOD_AVG_ACQ_COST_RANKING_METRIC"

POLICY_COUNT_COLUMN = "POLICY_COUNT"
ROW_COUNT_COLUMN = "ROW_COUNT"
RAW_BROKER_NAME_COUNT_COLUMN = "RAW_BROKER_NAME_COUNT"
MAPPED_POLICY_COUNT_COLUMN = "MAPPED_POLICY_COUNT"
UNMAPPED_POLICY_COUNT_COLUMN = "UNMAPPED_POLICY_COUNT"
NEGATIVE_COST_ROW_COUNT_COLUMN = "NEGATIVE_ACQ_COST_ROW_COUNT"
ZERO_COST_ROW_COUNT_COLUMN = "ZERO_ACQ_COST_ROW_COUNT"
POSITIVE_COST_ROW_COUNT_COLUMN = "POSITIVE_ACQ_COST_ROW_COUNT"
NULL_COST_ROW_COUNT_COLUMN = "NULL_ACQ_COST_ROW_COUNT"

COUNT_COLUMNS = [
    POLICY_COUNT_COLUMN,
    ROW_COUNT_COLUMN,
    RAW_BROKER_NAME_COUNT_COLUMN,
    MAPPED_POLICY_COUNT_COLUMN,
    UNMAPPED_POLICY_COUNT_COLUMN,
    NEGATIVE_COST_ROW_COUNT_COLUMN,
    ZERO_COST_ROW_COUNT_COLUMN,
    POSITIVE_COST_ROW_COUNT_COLUMN,
    NULL_COST_ROW_COUNT_COLUMN,
]

ULR_COLUMNS = [
    "WEIGHTED_GW_ULR",
    "WEIGHTED_GE_ULR",
    "WEIGHTED_NW_ULR",
    "WEIGHTED_NE_ULR",
]

ULR_PCT_COLUMNS = [
    "WEIGHTED_GW_ULR_PCT",
    "WEIGHTED_GE_ULR_PCT",
    "WEIGHTED_NW_ULR_PCT",
    "WEIGHTED_NE_ULR_PCT",
]

ULR_LABELS = {
    "WEIGHTED_GW_ULR": "Gross Written ULR",
    "WEIGHTED_GE_ULR": "Gross Earned ULR",
    "WEIGHTED_NW_ULR": "Net Written ULR",
    "WEIGHTED_NE_ULR": "Net Earned ULR",
}

ULR_SHORT_LABELS = {
    "WEIGHTED_GW_ULR": "GW ULR",
    "WEIGHTED_GE_ULR": "GE ULR",
    "WEIGHTED_NW_ULR": "NW ULR",
    "WEIGHTED_NE_ULR": "NE ULR",
}

UNKNOWN_TEXT_VALUES = {
    "",
    "NAN",
    "NONE",
    "NULL",
    "NA",
    "N/A",
    "<NA>",
    "MISSING",
    "NOT AVAILABLE",
}

UNMAPPED_RISK_CODE_VALUES = {
    "UNMAPPED",
    "UNKNOWN",
    "N/A",
    "NA",
    "NONE",
    "NULL",
    "UNSPECIFIED",
    "NOT AVAILABLE",
    "NO RISK CODE",
    "NO CODE",
    "BLANK",
}

CHART_PALETTE = [
    "#2563eb",
    "#16a34a",
    "#f97316",
    "#9333ea",
    "#dc2626",
    "#0891b2",
    "#ca8a04",
    "#4f46e5",
    "#be123c",
    "#0f766e",
    "#7c3aed",
    "#ea580c",
    "#0284c7",
    "#65a30d",
    "#db2777",
    "#334155",
    "#0d9488",
    "#b45309",
    "#1d4ed8",
    "#7e22ce",
]


def _cache_data_decorator(func):
    cache_data = getattr(st, "cache_data", None)
    if cache_data is None:
        return func
    return cache_data(show_spinner=False, ttl=3600)(func)


@_cache_data_decorator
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


def render_acq_cost_page():
    _apply_page_style()

    st.title("Acquisition Cost Analysis")
    st.caption(
        "Monitor acquisition cost spend, acquisition cost ratios, and the broker, "
        "country, placing-basis, risk-code, and ULR drivers over accounting periods."
    )

    with st.spinner("Loading acquisition cost datasets..."):
        portfolio_df = prepare_portfolio_acq_cost_data(
            load_dataiku_dataset(ACQ_COST_PORTFOLIO_DATASET)
        )
        broker_df = prepare_standard_acq_cost_data(
            load_dataiku_dataset(ACQ_COST_BY_BROKER_DATASET),
            BROKER_GROUP_COLUMN,
        )
        country_df = prepare_standard_acq_cost_data(
            load_dataiku_dataset(ACQ_COST_BY_COUNTRY_DATASET),
            COUNTRY_COLUMN,
        )
        placing_basis_df = prepare_standard_acq_cost_data(
            load_dataiku_dataset(ACQ_COST_BY_PLACING_BASIS_DATASET),
            PLACING_BASIS_COLUMN,
        )
        risk_code_df = prepare_risk_code_acq_cost_data(
            load_dataiku_dataset(ACQ_COST_BY_RISK_CODE_DATASET)
        )
        broker_placing_basis_df = prepare_standard_acq_cost_data(
            load_dataiku_dataset(ACQ_COST_BY_BROKER_PLACING_BASIS_DATASET),
            [BROKER_GROUP_COLUMN, PLACING_BASIS_COLUMN],
        )
        ulr_df = prepare_acq_cost_ulr_data(
            load_dataiku_dataset(ACQ_COST_ULR_PORTFOLIO_DATASET)
        )

    if (
        portfolio_df.empty
        and broker_df.empty
        and country_df.empty
        and placing_basis_df.empty
        and risk_code_df.empty
        and broker_placing_basis_df.empty
        and ulr_df.empty
    ):
        st.error("No Acquisition Cost Analysis datasets are available.")
        st.stop()

    st.sidebar.header("Acq Cost Filters")

    period_options = _period_options(
        portfolio_df,
        broker_df,
        country_df,
        placing_basis_df,
        risk_code_df,
        broker_placing_basis_df,
        ulr_df,
    )
    latest_period = period_options[-1][0] if period_options else None
    period_labels = {period: label for period, label in period_options}

    selected_period = latest_period
    if period_options:
        selected_period = st.sidebar.selectbox(
            "Accounting period",
            options=[period for period, _ in period_options],
            index=len(period_options) - 1,
            format_func=lambda period: period_labels.get(period, period),
            key="acq_cost_accounting_period",
        )

    reserving_segment_options = _reserving_segment_options(
        broker_df,
        country_df,
        placing_basis_df,
        risk_code_df,
        broker_placing_basis_df,
    )
    selected_reserving_segment = None
    if reserving_segment_options:
        selected_reserving_segment = st.sidebar.selectbox(
            "Reserving segment",
            options=["All reserving segments", *reserving_segment_options],
            index=0,
            key="acq_cost_reserving_segment",
        )
        if selected_reserving_segment == "All reserving segments":
            selected_reserving_segment = None

    selected_currency = None

    selected_ranking_mode = st.sidebar.selectbox(
        "Rank acquisition cost by",
        options=ACQ_COST_RANKING_OPTIONS,
        index=0,
        key="acq_cost_ranking_mode",
    )

    top_n_brokers = st.sidebar.slider(
        "Top N broker groups", min_value=5, max_value=30, value=15
    )
    top_n_countries = st.sidebar.slider(
        "Top N countries", min_value=5, max_value=30, value=15
    )
    top_n_placing_basis = st.sidebar.slider(
        "Top N placing basis groups", min_value=5, max_value=25, value=12
    )
    top_n_risk_codes = st.sidebar.slider(
        "Top N risk codes", min_value=5, max_value=40, value=20
    )
    include_unmapped_risk_codes = st.sidebar.checkbox(
        "Include UNMAPPED risk codes", value=False
    )

    available_ulr_labels = _available_ulr_labels(ulr_df)
    selected_ulr_labels = []
    if available_ulr_labels:
        selected_ulr_labels = st.sidebar.multiselect(
            "Portfolio ULR types",
            options=available_ulr_labels,
            default=available_ulr_labels,
        )

    filtered_broker_df = _filter_reserving_segment(
        broker_df, selected_reserving_segment
    )
    filtered_country_df = _filter_reserving_segment(
        country_df, selected_reserving_segment
    )
    filtered_placing_basis_df = _filter_reserving_segment(
        placing_basis_df, selected_reserving_segment
    )
    filtered_risk_code_df = _filter_reserving_segment(
        risk_code_df, selected_reserving_segment
    )
    filtered_broker_placing_basis_df = _filter_reserving_segment(
        broker_placing_basis_df, selected_reserving_segment
    )
    risk_code_all_period_df = aggregate_risk_code_acq_cost_period_metrics(
        filtered_risk_code_df
    )
    risk_code_mapped_period_df = aggregate_risk_code_acq_cost_period_metrics(
        _filter_unmapped_risk_codes(filtered_risk_code_df)
    )
    if not include_unmapped_risk_codes:
        filtered_risk_code_df = _filter_unmapped_risk_codes(filtered_risk_code_df)

    broker_period_df = aggregate_standard_acq_cost_period_metrics(
        filtered_broker_df, BROKER_GROUP_COLUMN
    )
    country_period_df = aggregate_standard_acq_cost_period_metrics(
        filtered_country_df, COUNTRY_COLUMN
    )
    country_chart_period_df = _filter_unknown_dimension(
        country_period_df, COUNTRY_COLUMN
    )
    placing_basis_period_df = aggregate_standard_acq_cost_period_metrics(
        filtered_placing_basis_df, PLACING_BASIS_COLUMN
    )
    risk_code_period_df = aggregate_risk_code_acq_cost_period_metrics(
        filtered_risk_code_df
    )
    broker_placing_basis_period_df = aggregate_standard_acq_cost_period_metrics(
        filtered_broker_placing_basis_df,
        [BROKER_GROUP_COLUMN, PLACING_BASIS_COLUMN],
    )

    with st.container():
        st.subheader("Key Metrics")
        create_acq_cost_kpis(
            portfolio_df,
            broker_period_df,
            country_period_df,
            placing_basis_period_df,
            risk_code_period_df,
            selected_period,
            selected_reserving_segment,
            selected_currency,
        )

    with st.container():
        st.subheader("Portfolio Premium vs Acquisition Cost Spend and Ratio Over Time")
        portfolio_fig = plot_portfolio_acq_cost_trend(portfolio_df, selected_period)
        if portfolio_fig:
            st.plotly_chart(portfolio_fig, use_container_width=True, theme=None)
        st.caption(
            "Shows portfolio premium, acquisition cost spend, and acquisition cost ratio over accounting periods."
        )

    with st.container():
        broker_ranking_title = _acq_cost_ranking_title("Broker", selected_ranking_mode)
        st.subheader(broker_ranking_title)
        broker_fig = plot_acq_cost_ranking_bar_race(
            broker_period_df,
            dimension_column=BROKER_GROUP_COLUMN,
            title=broker_ranking_title,
            entity_label="Broker Group",
            premium_column=PREMIUM_COLUMN,
            spend_column=SPEND_COLUMN,
            raw_column=RAW_ACQ_COST_COLUMN,
            magnitude_column=MAGNITUDE_COLUMN,
            x_axis_title="Gross Acquisition Cost Spend",
            y_axis_title="Broker Group",
            top_n=top_n_brokers,
            title_suffix=_segment_suffix(selected_reserving_segment),
            initial_period=selected_period,
            ranking_mode=selected_ranking_mode,
            premium_axis_title="Gross Written Premium",
        )
        if broker_fig:
            st.plotly_chart(broker_fig, use_container_width=True)
        st.caption(
            "Shows which broker groups receive the most acquisition cost spend and whether their ratios sit above portfolio average."
        )

    with st.container():
        country_ranking_title = _acq_cost_ranking_title("Country", selected_ranking_mode)
        st.subheader(country_ranking_title)
        country_suffix = _segment_suffix(selected_reserving_segment)
        country_fig = plot_acq_cost_ranking_bar_race(
            country_chart_period_df,
            dimension_column=COUNTRY_COLUMN,
            title=country_ranking_title,
            entity_label="Assured Country",
            premium_column=PREMIUM_COLUMN,
            spend_column=SPEND_COLUMN,
            raw_column=RAW_ACQ_COST_COLUMN,
            magnitude_column=MAGNITUDE_COLUMN,
            x_axis_title="Gross Acquisition Cost Spend",
            y_axis_title="Assured Country",
            top_n=top_n_countries,
            title_suffix=country_suffix,
            initial_period=selected_period,
            ranking_mode=selected_ranking_mode,
            premium_axis_title="Gross Written Premium",
        )
        if country_fig:
            st.plotly_chart(country_fig, use_container_width=True)
        st.caption(
            "Shows which known assured countries drive acquisition cost spend over accounting periods. Unknown country rows are excluded from this chart and its period average line."
        )

    with st.container():
        placing_basis_ranking_title = _acq_cost_ranking_title(
            "Placing Basis", selected_ranking_mode
        )
        st.subheader(placing_basis_ranking_title)
        placing_basis_fig = plot_acq_cost_ranking_bar_race(
            placing_basis_period_df,
            dimension_column=PLACING_BASIS_COLUMN,
            title=placing_basis_ranking_title,
            entity_label="Placing Basis",
            premium_column=PREMIUM_COLUMN,
            spend_column=SPEND_COLUMN,
            raw_column=RAW_ACQ_COST_COLUMN,
            magnitude_column=MAGNITUDE_COLUMN,
            x_axis_title="Gross Acquisition Cost Spend",
            y_axis_title="Placing Basis",
            top_n=top_n_placing_basis,
            title_suffix=_segment_suffix(selected_reserving_segment),
            initial_period=selected_period,
            ranking_mode=selected_ranking_mode,
            premium_axis_title="Gross Written Premium",
        )
        if placing_basis_fig:
            st.plotly_chart(placing_basis_fig, use_container_width=True)
        st.caption(
            "Shows which placing basis groups drive acquisition cost spend over accounting periods."
        )

    with st.container():
        risk_code_ranking_title = _acq_cost_ranking_title(
            "Risk Code", selected_ranking_mode
        )
        st.subheader(risk_code_ranking_title)
        mapped_suffix = (
            "Including UNMAPPED" if include_unmapped_risk_codes else "Mapped Risk Codes Only"
        )
        risk_code_fig = plot_acq_cost_ranking_bar_race(
            risk_code_period_df,
            dimension_column=RISK_CODE_COLUMN,
            title=risk_code_ranking_title,
            entity_label="Risk Code",
            premium_column=RISK_PREMIUM_COLUMN,
            spend_column=RISK_SPEND_COLUMN,
            raw_column=RISK_RAW_ACQ_COST_COLUMN,
            magnitude_column=RISK_MAGNITUDE_COLUMN,
            x_axis_title="Weighted Acquisition Cost Spend",
            y_axis_title="Risk Code",
            top_n=top_n_risk_codes,
            title_suffix=f"{_segment_suffix(selected_reserving_segment)} | {mapped_suffix}",
            premium_hover_label="Weighted GWP",
            raw_hover_label="Weighted Raw Acquisition Cost",
            spend_hover_label="Weighted Acquisition Cost Spend",
            magnitude_hover_label="Weighted Acquisition Cost Magnitude",
            left_margin=180,
            initial_period=selected_period,
            ranking_mode=selected_ranking_mode,
            premium_axis_title="Weighted GWP",
        )
        if risk_code_fig:
            st.plotly_chart(risk_code_fig, use_container_width=True)
        st.caption(
            "Shows which risk codes drive weighted acquisition cost spend and acquisition cost ratio movement."
        )
        risk_code_bubble_fig = plot_risk_code_acq_cost_bubble(
            risk_code_period_df,
            top_n=top_n_risk_codes,
            selected_reserving_segment=selected_reserving_segment,
            initial_period=selected_period,
            ranking_mode=selected_ranking_mode,
        )
        if risk_code_bubble_fig:
            st.plotly_chart(risk_code_bubble_fig, use_container_width=True)
        st.caption(
            "Shows whether risk codes with meaningful weighted premium also carry elevated acquisition cost."
        )

    with st.container():
        st.subheader("Acquisition Cost Insights")
        st.info(
            _acq_cost_insight_text(
                portfolio_df,
                broker_period_df,
                country_period_df,
                placing_basis_period_df,
                risk_code_period_df,
                risk_code_all_period_df,
                risk_code_mapped_period_df,
                broker_placing_basis_period_df,
                ulr_df,
                selected_period,
                selected_reserving_segment,
                selected_currency,
            )
        )
        manual_notes = st.text_area(
            "Acquisition Cost Notes",
            value="",
            placeholder="Add any manual notes, stakeholder comments, or investigation points here...",
            height=120,
            key="acq_cost_manual_notes",
        )
        if manual_notes.strip():
            st.info(manual_notes)


def prepare_portfolio_acq_cost_data(df):
    """Clean portfolio-level acquisition cost data for the first notebook chart."""
    if df.empty:
        return df.copy()

    cleaned = clean_accounting_period(_uppercase_columns(df))
    missing = _missing_columns(
        cleaned,
        [PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PREMIUM_COLUMN, SPEND_COLUMN],
    )
    if missing:
        st.error(
            "Portfolio acquisition cost dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    _coerce_numeric_columns(
        cleaned,
        [
            PREMIUM_COLUMN,
            RAW_ACQ_COST_COLUMN,
            SPEND_COLUMN,
            MAGNITUDE_COLUMN,
            RATIO_COLUMN,
            *COUNT_COLUMNS,
        ],
    )
    _ensure_numeric_columns(
        cleaned,
        [
            RAW_ACQ_COST_COLUMN,
            MAGNITUDE_COLUMN,
            POLICY_COUNT_COLUMN,
            ROW_COUNT_COLUMN,
            NEGATIVE_COST_ROW_COUNT_COLUMN,
            ZERO_COST_ROW_COUNT_COLUMN,
            POSITIVE_COST_ROW_COUNT_COLUMN,
            NULL_COST_ROW_COUNT_COLUMN,
        ],
    )
    cleaned[RATIO_COLUMN] = _safe_ratio(cleaned[SPEND_COLUMN], cleaned[PREMIUM_COLUMN])
    cleaned[RATIO_PCT_COLUMN] = cleaned[RATIO_COLUMN] * 100

    cleaned = cleaned.dropna(
        subset=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PREMIUM_COLUMN, SPEND_COLUMN]
    )
    cleaned = cleaned.sort_values(PERIOD_DATE_COLUMN).reset_index(drop=True)
    return cleaned


def prepare_standard_acq_cost_data(df, dimension_column):
    """Clean broker/country/placing-basis acquisition cost datasets."""
    if df.empty:
        return df.copy()

    dimension_columns = _as_list(dimension_column)
    cleaned = clean_accounting_period(_uppercase_columns(df))
    missing = _missing_columns(
        cleaned,
        [
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            *dimension_columns,
            PREMIUM_COLUMN,
            SPEND_COLUMN,
        ],
    )
    if missing:
        st.error(
            f"{', '.join(dimension_columns)} acquisition cost dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    for column in dimension_columns:
        cleaned[column] = _clean_text_series(cleaned[column], "Unknown")
    _normalise_reserving_segment_column(cleaned)
    if CURRENCY_COLUMN in cleaned.columns:
        cleaned[CURRENCY_COLUMN] = _clean_text_series(
            cleaned[CURRENCY_COLUMN], "Unknown"
        ).str.upper()

    _coerce_numeric_columns(
        cleaned,
        [
            PREMIUM_COLUMN,
            RAW_ACQ_COST_COLUMN,
            SPEND_COLUMN,
            MAGNITUDE_COLUMN,
            RATIO_COLUMN,
            *COUNT_COLUMNS,
        ],
    )
    _ensure_numeric_columns(
        cleaned,
        [
            RAW_ACQ_COST_COLUMN,
            MAGNITUDE_COLUMN,
            POLICY_COUNT_COLUMN,
            ROW_COUNT_COLUMN,
            NEGATIVE_COST_ROW_COUNT_COLUMN,
            ZERO_COST_ROW_COUNT_COLUMN,
            POSITIVE_COST_ROW_COUNT_COLUMN,
            NULL_COST_ROW_COUNT_COLUMN,
        ],
    )
    cleaned[RATIO_COLUMN] = _safe_ratio(cleaned[SPEND_COLUMN], cleaned[PREMIUM_COLUMN])
    cleaned[RATIO_PCT_COLUMN] = cleaned[RATIO_COLUMN] * 100

    cleaned = cleaned.dropna(
        subset=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            *dimension_columns,
            PREMIUM_COLUMN,
            SPEND_COLUMN,
        ]
    )
    for column in dimension_columns:
        cleaned = cleaned[cleaned[column].astype("string").str.strip() != ""].copy()
    return cleaned


def prepare_risk_code_acq_cost_data(df):
    """Clean risk-code acquisition cost data from the final notebook."""
    if df.empty:
        return df.copy()

    cleaned = clean_accounting_period(_uppercase_columns(df))
    missing = _missing_columns(
        cleaned,
        [
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            RISK_CODE_COLUMN,
            RISK_PREMIUM_COLUMN,
            RISK_SPEND_COLUMN,
        ],
    )
    if missing:
        st.error(
            "Risk code acquisition cost dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    cleaned[RISK_CODE_COLUMN] = (
        _clean_text_series(cleaned[RISK_CODE_COLUMN], "UNMAPPED")
        .str.upper()
        .replace({value: "UNMAPPED" for value in UNKNOWN_TEXT_VALUES})
    )
    _normalise_reserving_segment_column(cleaned)
    _coerce_numeric_columns(
        cleaned,
        [
            RISK_PREMIUM_COLUMN,
            RISK_RAW_ACQ_COST_COLUMN,
            RISK_SPEND_COLUMN,
            RISK_MAGNITUDE_COLUMN,
            RATIO_COLUMN,
            *COUNT_COLUMNS,
        ],
    )
    _ensure_numeric_columns(
        cleaned,
        [
            RISK_RAW_ACQ_COST_COLUMN,
            RISK_MAGNITUDE_COLUMN,
            POLICY_COUNT_COLUMN,
            ROW_COUNT_COLUMN,
            MAPPED_POLICY_COUNT_COLUMN,
            UNMAPPED_POLICY_COUNT_COLUMN,
            NEGATIVE_COST_ROW_COUNT_COLUMN,
            ZERO_COST_ROW_COUNT_COLUMN,
            POSITIVE_COST_ROW_COUNT_COLUMN,
            NULL_COST_ROW_COUNT_COLUMN,
        ],
    )
    cleaned[RATIO_COLUMN] = _safe_ratio(
        cleaned[RISK_SPEND_COLUMN], cleaned[RISK_PREMIUM_COLUMN]
    )
    cleaned[RATIO_PCT_COLUMN] = cleaned[RATIO_COLUMN] * 100

    cleaned = cleaned.dropna(
        subset=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            RISK_CODE_COLUMN,
            RISK_PREMIUM_COLUMN,
            RISK_SPEND_COLUMN,
        ]
    )
    return cleaned


def prepare_acq_cost_ulr_data(df):
    """Clean the portfolio acquisition-cost/ULR dataset for the final notebook chart."""
    if df.empty:
        return df.copy()

    cleaned = clean_accounting_period(_uppercase_columns(df))
    missing = _missing_columns(
        cleaned,
        [PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, ULR_PREMIUM_COLUMN, SPEND_COLUMN],
    )
    if missing:
        st.error(
            "Portfolio acquisition cost ULR dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    _coerce_numeric_columns(
        cleaned,
        [
            ULR_PREMIUM_COLUMN,
            ULR_PREMIUM_M_COLUMN,
            SPEND_COLUMN,
            ACQ_COST_SPEND_M_COLUMN,
            RATIO_COLUMN,
            RATIO_PCT_COLUMN,
            *ULR_COLUMNS,
            *ULR_PCT_COLUMNS,
        ],
    )
    if ULR_PREMIUM_M_COLUMN not in cleaned.columns:
        cleaned[ULR_PREMIUM_M_COLUMN] = cleaned[ULR_PREMIUM_COLUMN] / 1_000_000
    if ACQ_COST_SPEND_M_COLUMN not in cleaned.columns:
        cleaned[ACQ_COST_SPEND_M_COLUMN] = cleaned[SPEND_COLUMN] / 1_000_000
    if RATIO_PCT_COLUMN not in cleaned.columns:
        cleaned[RATIO_PCT_COLUMN] = _ratio_to_pct_series(cleaned[RATIO_COLUMN])
    else:
        cleaned[RATIO_PCT_COLUMN] = _ratio_to_pct_series(cleaned[RATIO_PCT_COLUMN])

    for ulr_col in ULR_COLUMNS:
        pct_col = f"{ulr_col}_PCT"
        if pct_col in cleaned.columns:
            cleaned[pct_col] = _ratio_to_pct_series(cleaned[pct_col])
        elif ulr_col in cleaned.columns:
            cleaned[pct_col] = _ratio_to_pct_series(cleaned[ulr_col])

    cleaned = cleaned.dropna(
        subset=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            ULR_PREMIUM_COLUMN,
            SPEND_COLUMN,
            RATIO_PCT_COLUMN,
        ]
    )
    return cleaned.sort_values(PERIOD_DATE_COLUMN).reset_index(drop=True)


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


def aggregate_standard_acq_cost_period_metrics(df, dimension_column):
    """Aggregate filtered broker/country/placing-basis data back to period-category."""
    if df.empty:
        return df.copy()

    dimension_columns = _as_list(dimension_column)
    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        *dimension_columns,
    ]
    agg_spec = {
        PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum"),
        RAW_ACQ_COST_COLUMN: (RAW_ACQ_COST_COLUMN, "sum"),
        SPEND_COLUMN: (SPEND_COLUMN, "sum"),
        MAGNITUDE_COLUMN: (MAGNITUDE_COLUMN, "sum"),
    }
    for col in COUNT_COLUMNS:
        if col in df.columns:
            agg_spec[col] = (col, "sum")

    grouped = (
        df.groupby(group_columns, dropna=False, as_index=False)
        .agg(**agg_spec)
        .sort_values([PERIOD_DATE_COLUMN, SPEND_COLUMN], ascending=[True, False])
    )
    _ensure_numeric_columns(grouped, COUNT_COLUMNS)
    grouped[RATIO_COLUMN] = _safe_ratio(grouped[SPEND_COLUMN], grouped[PREMIUM_COLUMN])
    grouped[RATIO_PCT_COLUMN] = grouped[RATIO_COLUMN] * 100
    return grouped


def aggregate_risk_code_acq_cost_period_metrics(df):
    """Aggregate filtered risk-code data back to period-risk-code."""
    if df.empty:
        return df.copy()

    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        RISK_CODE_COLUMN,
    ]
    agg_spec = {
        RISK_PREMIUM_COLUMN: (RISK_PREMIUM_COLUMN, "sum"),
        RISK_RAW_ACQ_COST_COLUMN: (RISK_RAW_ACQ_COST_COLUMN, "sum"),
        RISK_SPEND_COLUMN: (RISK_SPEND_COLUMN, "sum"),
        RISK_MAGNITUDE_COLUMN: (RISK_MAGNITUDE_COLUMN, "sum"),
    }
    for col in COUNT_COLUMNS:
        if col in df.columns:
            agg_spec[col] = (col, "sum")

    grouped = (
        df.groupby(group_columns, dropna=False, as_index=False)
        .agg(**agg_spec)
        .sort_values([PERIOD_DATE_COLUMN, RISK_SPEND_COLUMN], ascending=[True, False])
    )
    _ensure_numeric_columns(grouped, COUNT_COLUMNS)
    grouped[RATIO_COLUMN] = _safe_ratio(
        grouped[RISK_SPEND_COLUMN], grouped[RISK_PREMIUM_COLUMN]
    )
    grouped[RATIO_PCT_COLUMN] = grouped[RATIO_COLUMN] * 100
    return grouped


def create_acq_cost_kpis(
    portfolio_df,
    broker_df,
    country_df,
    placing_basis_df,
    risk_code_df,
    selected_period=None,
    selected_reserving_segment=None,
    selected_currency=None,
):
    """Render acquisition cost KPI cards for the selected period and filters."""
    period = selected_period or _latest_period(portfolio_df)
    if selected_currency:
        kpi_df, premium_col, spend_col = _first_available_period_source(
            period,
            [
                (country_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (broker_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (placing_basis_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (risk_code_df, RISK_PREMIUM_COLUMN, RISK_SPEND_COLUMN),
            ],
        )
    elif selected_reserving_segment:
        kpi_df, premium_col, spend_col = _first_available_period_source(
            period,
            [
                (broker_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (country_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (placing_basis_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (risk_code_df, RISK_PREMIUM_COLUMN, RISK_SPEND_COLUMN),
            ],
        )
    else:
        kpi_df, premium_col, spend_col = _first_available_period_source(
            period,
            [
                (portfolio_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (broker_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (country_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (placing_basis_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (risk_code_df, RISK_PREMIUM_COLUMN, RISK_SPEND_COLUMN),
            ],
        )

    total_premium = kpi_df[premium_col].sum() if not kpi_df.empty else 0
    total_spend = kpi_df[spend_col].sum() if not kpi_df.empty else 0
    acq_cost_ratio = total_spend / total_premium if total_premium else np.nan

    period_label = _period_label_for_period(
        period,
        portfolio_df,
        broker_df,
        country_df,
        placing_basis_df,
        risk_code_df,
    )
    context_parts = [period_label or "the selected accounting period"]
    if selected_reserving_segment:
        context_parts.append(f"reserving segment {selected_reserving_segment}")
    if selected_currency:
        context_parts.append(f"country currency {selected_currency}")
    context = " | ".join(context_parts)

    summary_cols = st.columns(3)
    summary_cols[0].metric(
        "Period Gross Written Premium", format_money(total_premium)
    )
    summary_cols[1].metric(
        "Period Gross Acquisition Cost Spend", format_money(total_spend)
    )
    summary_cols[2].metric(
        "Period Gross Acquisition Cost Ratio", format_pct(acq_cost_ratio * 100)
    )
    st.caption(
        "Period spend is the gross acquisition cost spend for "
        f"{context}. Period ratio = gross acquisition cost spend / gross written premium."
    )

    driver_sources = [
        (
            "Top Broker Spend Driver",
            broker_df,
            BROKER_GROUP_COLUMN,
            SPEND_COLUMN,
            False,
        ),
        ("Top Country Spend Driver", country_df, COUNTRY_COLUMN, SPEND_COLUMN, True),
        (
            "Top Placing Basis Spend Driver",
            placing_basis_df,
            PLACING_BASIS_COLUMN,
            SPEND_COLUMN,
            False,
        ),
        (
            "Top Risk Code Spend Driver",
            risk_code_df,
            RISK_CODE_COLUMN,
            RISK_SPEND_COLUMN,
            False,
        ),
    ]
    driver_cols = st.columns(4)
    for col, (
        label,
        source_df,
        dimension_col,
        source_spend_col,
        exclude_unknown,
    ) in zip(
        driver_cols, driver_sources
    ):
        driver_name, driver_spend = _top_spend_driver(
            source_df,
            period,
            dimension_col,
            source_spend_col,
            exclude_unknown=exclude_unknown,
        )
        col.metric(
            label,
            driver_name,
            delta=(
                f"{format_money(driver_spend)} period spend"
                if driver_spend is not None
                else None
            ),
        )


def plot_portfolio_acq_cost_trend(df, initial_period=None):
    """Portfolio premium, acquisition cost spend, and ratio animation."""
    if df.empty:
        return None

    chart_df = df.dropna(
        subset=[PERIOD_DATE_COLUMN, PREMIUM_COLUMN, SPEND_COLUMN, RATIO_PCT_COLUMN]
    ).copy()
    chart_df = chart_df.sort_values(PERIOD_DATE_COLUMN).reset_index(drop=True)
    if chart_df.empty:
        st.warning("No portfolio acquisition cost trend data is available.")
        return None

    max_money = max(
        chart_df[PREMIUM_COLUMN].max(skipna=True),
        chart_df[SPEND_COLUMN].max(skipna=True),
    )
    if pd.isna(max_money) or max_money <= 0:
        max_money = 1

    money_axis_max = max_money * 1.25
    tick_vals, tick_text = _money_tick_values(money_axis_max)

    ratio_min = chart_df[RATIO_PCT_COLUMN].min(skipna=True)
    ratio_max = chart_df[RATIO_PCT_COLUMN].max(skipna=True)
    if pd.isna(ratio_min) or pd.isna(ratio_max):
        ratio_min, ratio_max = 0, 1
    ratio_padding = max((ratio_max - ratio_min) * 0.30, 0.5)
    ratio_axis_min = max(0, ratio_min - ratio_padding)
    ratio_axis_max = ratio_max + ratio_padding

    frames = []
    for i in range(len(chart_df)):
        temp = chart_df.iloc[: i + 1].copy()
        period_label = chart_df.loc[i, PERIOD_LABEL_COLUMN]
        customdata = np.stack(
            [
                temp[PERIOD_LABEL_COLUMN],
                temp[SPEND_COLUMN],
                temp[RAW_ACQ_COST_COLUMN],
                temp[RATIO_PCT_COLUMN],
                temp[POLICY_COUNT_COLUMN],
                temp[ROW_COUNT_COLUMN],
                temp[NEGATIVE_COST_ROW_COUNT_COLUMN],
                temp[ZERO_COST_ROW_COUNT_COLUMN],
                temp[POSITIVE_COST_ROW_COUNT_COLUMN],
                temp[NULL_COST_ROW_COUNT_COLUMN],
            ],
            axis=-1,
        )
        frames.append(
            go.Frame(
                name=str(chart_df.loc[i, PERIOD_STR_COLUMN]),
                data=[
                    go.Bar(
                        x=temp[PERIOD_DATE_COLUMN],
                        y=temp[PREMIUM_COLUMN],
                        name="Gross Written Premium",
                        text=[format_money(v) for v in temp[PREMIUM_COLUMN]],
                        textposition="outside",
                        marker=dict(
                            color="#5B6CFF",
                            line=dict(color="rgba(255,255,255,0.9)", width=1),
                        ),
                        customdata=customdata,
                        hovertemplate=(
                            "Period: %{customdata[0]}<br>"
                            "Gross Written Premium: $%{y:,.0f}<br>"
                            "Acquisition Cost Spend: $%{customdata[1]:,.0f}<br>"
                            "Raw Acquisition Cost: $%{customdata[2]:,.0f}<br>"
                            "Acquisition Cost Ratio: %{customdata[3]:.1f}%<br>"
                            "Policy Count: %{customdata[4]:,.0f}<br>"
                            "Row Count: %{customdata[5]:,.0f}<br>"
                            "Negative Cost Rows: %{customdata[6]:,.0f}<br>"
                            "Zero Cost Rows: %{customdata[7]:,.0f}<br>"
                            "Positive Adjustment Rows: %{customdata[8]:,.0f}<br>"
                            "Null Cost Rows: %{customdata[9]:,.0f}"
                            "<extra></extra>"
                        ),
                    ),
                    go.Scatter(
                        x=temp[PERIOD_DATE_COLUMN],
                        y=temp[SPEND_COLUMN],
                        name="Acquisition Cost Spend",
                        mode="lines+markers+text",
                        text=[format_money(v) for v in temp[SPEND_COLUMN]],
                        textposition="top center",
                        yaxis="y",
                        line=dict(color="#F59E0B", width=3),
                        marker=dict(size=8, color="#F59E0B"),
                        hovertemplate=(
                            "Period: %{x|%b %Y}<br>"
                            "Acquisition Cost Spend: $%{y:,.0f}<extra></extra>"
                        ),
                    ),
                    go.Scatter(
                        x=temp[PERIOD_DATE_COLUMN],
                        y=temp[RATIO_PCT_COLUMN],
                        name="Acquisition Cost Ratio",
                        mode="lines+markers+text",
                        text=[format_pct(v) for v in temp[RATIO_PCT_COLUMN]],
                        textposition="bottom center",
                        yaxis="y2",
                        line=dict(color="#EF4444", width=3),
                        marker=dict(size=8, color="#EF4444"),
                        hovertemplate=(
                            "Period: %{x|%b %Y}<br>"
                            "Acquisition Cost Ratio: %{y:.1f}%<extra></extra>"
                        ),
                    ),
                ],
                layout=go.Layout(
                    title_text=(
                        "Portfolio Premium vs Acquisition Cost Spend and Ratio "
                        f"Over Time - {period_label}"
                    ),
                    annotations=[_period_watermark(period_label, x=0.83, y=0.16, size=72)],
                ),
            )
        )

    slider_steps = [
        {
            "label": row[PERIOD_LABEL_COLUMN],
            "method": "animate",
            "args": [
                [str(row[PERIOD_STR_COLUMN])],
                {
                    "frame": {"duration": 0, "redraw": True},
                    "mode": "immediate",
                    "transition": {"duration": 0},
                },
            ],
        }
        for _, row in chart_df.iterrows()
    ]

    initial_index = _period_index_from_frame(
        chart_df[PERIOD_STR_COLUMN].tolist(), initial_period
    )
    initial_label = chart_df.iloc[initial_index][PERIOD_LABEL_COLUMN]
    fig = go.Figure(data=frames[initial_index].data, frames=frames)
    fig.update_layout(
        title=dict(
            text=(
                "Portfolio Premium vs Acquisition Cost Spend and Ratio Over Time "
                f"- {initial_label}"
            ),
            x=0.01,
            y=0.97,
            xanchor="left",
            yanchor="top",
            font=dict(size=18, color="#000000"),
        ),
        autosize=True,
        height=760,
        plot_bgcolor="#f3f6fb",
        paper_bgcolor="white",
        font=dict(color="#000000", size=13),
        margin=dict(l=90, r=120, t=105, b=130),
        xaxis=dict(
            title=dict(
                text="Accounting Period",
                font=dict(size=14, color="#000000"),
                standoff=18,
            ),
            tickformat="%b %Y",
            range=[
                chart_df[PERIOD_DATE_COLUMN].min() - pd.DateOffset(days=20),
                chart_df[PERIOD_DATE_COLUMN].max() + pd.DateOffset(days=20),
            ],
            showline=True,
            linecolor="#000000",
            linewidth=1.5,
            mirror=False,
            showgrid=False,
            tickfont=dict(size=12, color="#000000"),
            tickcolor="#000000",
        ),
        yaxis=dict(
            title=dict(
                text="Gross Written Premium / Acquisition Cost Spend",
                font=dict(size=14, color="#000000"),
                standoff=18,
            ),
            tickvals=tick_vals,
            ticktext=tick_text,
            range=[0, money_axis_max],
            showgrid=True,
            gridcolor="white",
            zeroline=True,
            zerolinecolor="#000000",
            showline=True,
            linecolor="#000000",
            linewidth=1.5,
            tickfont=dict(size=12, color="#000000"),
            tickcolor="#000000",
        ),
        yaxis2=dict(
            title=dict(
                text="Acquisition Cost Ratio",
                font=dict(size=14, color="#000000"),
                standoff=18,
            ),
            overlaying="y",
            side="right",
            ticksuffix="%",
            range=[ratio_axis_min, ratio_axis_max],
            showgrid=False,
            zeroline=False,
            showline=True,
            linecolor="#000000",
            linewidth=1.5,
            tickfont=dict(size=12, color="#000000"),
            tickcolor="#000000",
        ),
        annotations=[_period_watermark(initial_label, x=0.83, y=0.16, size=72)],
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1,
            font=dict(size=12, color="#000000"),
            bgcolor="rgba(255,255,255,0.85)",
        ),
        updatemenus=[_animation_buttons(chart_df[PERIOD_STR_COLUMN].tolist(), y=-0.13)],
        sliders=[
            _animation_slider(
                slider_steps,
                prefix="Accounting Period: ",
                pad_top=65,
                active=initial_index,
            )
        ],
        bargap=0.25,
    )
    return fig


def plot_acq_cost_ranking_bar_race(
    df,
    dimension_column,
    title,
    entity_label,
    premium_column,
    spend_column,
    raw_column,
    magnitude_column,
    x_axis_title,
    y_axis_title,
    top_n,
    title_suffix,
    premium_hover_label="Gross Written Premium",
    raw_hover_label="Raw Acquisition Cost",
    spend_hover_label="Acquisition Cost Spend",
    magnitude_hover_label="Acquisition Cost Magnitude",
    left_margin=260,
    initial_period=None,
    ranking_mode=ACQ_COST_RANK_BY_SPEND,
    premium_axis_title="Gross Written Premium",
):
    """Animated ranking chart used by broker, country, placing-basis, and risk code."""
    if df.empty:
        return None

    chart_df = df.copy()
    ranking_config = _acq_cost_ranking_config(
        ranking_mode,
        spend_column=spend_column,
        premium_column=premium_column,
        spend_axis_title=x_axis_title,
        premium_axis_title=premium_axis_title,
    )
    required = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        dimension_column,
        premium_column,
        spend_column,
    ]
    missing = _missing_columns(chart_df, required)
    if missing:
        st.warning(f"{title} cannot render. Missing: {', '.join(missing)}")
        return None

    chart_df = chart_df[
        chart_df[PERIOD_DATE_COLUMN].notna()
        & chart_df[dimension_column].notna()
        & chart_df[premium_column].notna()
        & chart_df[spend_column].notna()
    ].copy()
    _ensure_ranking_metric_columns(chart_df, premium_column, spend_column, ranking_config)
    chart_df = chart_df[
        chart_df[RANKING_METRIC_COLUMN].notna()
        & (chart_df[RANKING_METRIC_COLUMN] > 0)
    ].copy()
    if chart_df.empty:
        st.warning(f"No {entity_label.lower()} acquisition cost data is available.")
        return None

    top_categories_df = _rank_categories_for_mode(
        chart_df, dimension_column, premium_column, spend_column, ranking_config
    )
    top_categories = top_categories_df.head(top_n)[dimension_column].tolist()
    if not top_categories:
        return None

    chart_df = chart_df[chart_df[dimension_column].isin(top_categories)].copy()
    category_colour_map = {
        category: CHART_PALETTE[i % len(CHART_PALETTE)]
        for i, category in enumerate(top_categories)
    }

    periods = (
        chart_df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .drop_duplicates()
        .sort_values(PERIOD_DATE_COLUMN)
    )
    full_grid = (
        periods.assign(KEY=1)
        .merge(
            pd.DataFrame({dimension_column: top_categories, "KEY": 1}),
            on="KEY",
        )
        .drop(columns="KEY")
    )
    chart_df = full_grid.merge(
        chart_df,
        on=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PERIOD_LABEL_COLUMN,
            dimension_column,
        ],
        how="left",
    )

    fill_zero_cols = [
        premium_column,
        raw_column,
        spend_column,
        magnitude_column,
        *COUNT_COLUMNS,
    ]
    _ensure_numeric_columns(chart_df, fill_zero_cols)
    _ensure_ranking_metric_columns(chart_df, premium_column, spend_column, ranking_config)
    chart_df = chart_df[
        chart_df[RANKING_METRIC_COLUMN].notna()
        & (chart_df[RANKING_METRIC_COLUMN] > 0)
        & chart_df[RATIO_PCT_COLUMN].notna()
    ].copy()
    if chart_df.empty:
        st.warning(f"No {entity_label.lower()} acquisition cost data is available.")
        return None

    portfolio_total_spend = chart_df[spend_column].sum()
    portfolio_total_premium = chart_df[premium_column].sum()
    portfolio_avg_ratio_pct = (
        portfolio_total_spend / portfolio_total_premium * 100
        if portfolio_total_premium
        else np.nan
    )

    period_avg_metric = (
        chart_df.groupby(PERIOD_STR_COLUMN, as_index=False)[RANKING_METRIC_COLUMN]
        .mean()
        .rename(columns={RANKING_METRIC_COLUMN: PERIOD_AVG_RANKING_METRIC_COLUMN})
    )
    chart_df = chart_df.merge(period_avg_metric, on=PERIOD_STR_COLUMN, how="left")
    chart_df[PERIOD_AVG_RANKING_METRIC_COLUMN] = chart_df[
        PERIOD_AVG_RANKING_METRIC_COLUMN
    ].fillna(0)

    max_metric = chart_df[RANKING_METRIC_COLUMN].max(skipna=True)
    if pd.isna(max_metric) or max_metric <= 0:
        max_metric = 1
    x_axis_max = max_metric * (
        1.40 if ranking_config["axis_type"] == "pct" else 1.55
    )
    if ranking_config["axis_type"] == "pct":
        xaxis_tick_settings = {"ticksuffix": "%", "tickformat": ".1f"}
    else:
        tick_vals, tick_text = _money_tick_values(x_axis_max)
        xaxis_tick_settings = {"tickvals": tick_vals, "ticktext": tick_text}

    def ratio_label_colour(ratio_pct):
        if pd.isna(ratio_pct) or pd.isna(portfolio_avg_ratio_pct):
            return "#6b7280"
        return "#dc2626" if ratio_pct > portfolio_avg_ratio_pct else "#15803d"

    def average_metric_shape(avg_value):
        return dict(
            type="line",
            xref="x",
            yref="paper",
            x0=avg_value,
            x1=avg_value,
            y0=0,
            y1=1,
            line=dict(color="#111827", width=2, dash="dash"),
        )

    def average_metric_annotation(avg_value):
        return dict(
            x=avg_value,
            y=1.015,
            xref="x",
            yref="paper",
            text=(
                f"{ranking_config['average_label']}: "
                f"{ranking_config['formatter'](avg_value)}"
            ),
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            font=dict(size=12, color="#111827"),
            bgcolor="rgba(255,255,255,0.90)",
            bordercolor="#d1d5db",
            borderwidth=1,
            borderpad=4,
        )

    def ratio_legend_annotation():
        return dict(
            x=0.01,
            y=1.080,
            xref="paper",
            yref="paper",
            text=(
                f"Portfolio average ratio: {format_pct(portfolio_avg_ratio_pct)}"
                f" &nbsp;&nbsp;&nbsp; "
                f"<span style='color:#dc2626;'>Red</span> = above avg ratio"
                f" &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"<span style='color:#15803d;'>Green</span> = below/equal avg ratio"
            ),
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font=dict(size=13, color="#111827"),
        )

    def right_label_annotations(frame_df):
        annotations = []
        for _, row in frame_df.iterrows():
            base_x = row[RANKING_METRIC_COLUMN]
            if ranking_config["mode"] == ACQ_COST_RANK_BY_SPEND:
                label_specs = [
                    ("PREMIUM_LABEL", x_axis_max * 0.008, "#111827"),
                    ("ACQ_SPEND_LABEL", x_axis_max * 0.115, "#1d4ed8"),
                    (
                        "ACQ_RATIO_LABEL",
                        x_axis_max * 0.225,
                        ratio_label_colour(row[RATIO_PCT_COLUMN]),
                    ),
                ]
            elif ranking_config["mode"] == ACQ_COST_RANK_BY_RATIO:
                label_specs = [
                    (
                        "ACQ_RATIO_LABEL",
                        x_axis_max * 0.012,
                        ratio_label_colour(row[RATIO_PCT_COLUMN]),
                    )
                ]
            else:
                label_specs = [("PREMIUM_LABEL", x_axis_max * 0.012, "#111827")]

            for label_column, x_offset, colour in label_specs:
                annotations.append(
                    dict(
                        x=base_x + x_offset,
                        y=row[dimension_column],
                        text=row[label_column],
                        xref="x",
                        yref="y",
                        showarrow=False,
                        xanchor="left",
                        yanchor="middle",
                        font=dict(size=12, color=colour),
                    )
                )
        return annotations

    period_order = (
        chart_df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .drop_duplicates()
        .sort_values(PERIOD_DATE_COLUMN)
    )
    suffix_text = f" | {title_suffix}" if title_suffix else ""
    frames = []
    for _, period_row in period_order.iterrows():
        period = period_row[PERIOD_STR_COLUMN]
        period_label = period_row[PERIOD_LABEL_COLUMN]
        frame_df = _ranking_frame_df(
            chart_df,
            period,
            dimension_column,
            premium_column,
            spend_column,
            top_n,
            ranking_config,
        )
        period_avg_value = frame_df[PERIOD_AVG_RANKING_METRIC_COLUMN].iloc[0]
        customdata = _ranking_customdata(
            frame_df,
            dimension_column,
            premium_column,
            raw_column,
            spend_column,
            magnitude_column,
        )
        hovertemplate = _ranking_hovertemplate(
            entity_label,
            premium_hover_label,
            raw_hover_label,
            spend_hover_label,
            magnitude_hover_label,
            portfolio_avg_ratio_pct,
            ranking_config["average_hover_label"],
            ranking_config["average_hover_value_template"],
            context_label=title_suffix,
            include_mapping_counts=(
                MAPPED_POLICY_COUNT_COLUMN in frame_df.columns
                and UNMAPPED_POLICY_COUNT_COLUMN in frame_df.columns
                and frame_df[MAPPED_POLICY_COUNT_COLUMN].sum()
                + frame_df[UNMAPPED_POLICY_COUNT_COLUMN].sum()
                > 0
            ),
        )
        annotations = (
            right_label_annotations(frame_df)
            + [
                _period_watermark(period_label, x=0.72, y=0.10, size=76),
                average_metric_annotation(period_avg_value),
                ratio_legend_annotation(),
            ]
        )
        frames.append(
            go.Frame(
                name=str(period),
                data=[
                    go.Bar(
                        x=frame_df[RANKING_METRIC_COLUMN],
                        y=frame_df[dimension_column],
                        orientation="h",
                        text=None,
                        customdata=customdata,
                        hovertemplate=hovertemplate,
                        marker=dict(
                            color=frame_df[dimension_column].map(category_colour_map),
                            line=dict(color="rgba(255,255,255,0.95)", width=1.2),
                        ),
                    )
                ],
                layout=go.Layout(
                    title_text=f"{title} - {period_label}{suffix_text}",
                    annotations=annotations,
                    shapes=[average_metric_shape(period_avg_value)],
                ),
            )
        )

    if not frames:
        return None

    initial_index = _period_index_from_frame(
        period_order[PERIOD_STR_COLUMN].tolist(), initial_period
    )
    initial_period = period_order.iloc[initial_index][PERIOD_STR_COLUMN]
    initial_period_label = period_order.iloc[initial_index][PERIOD_LABEL_COLUMN]
    initial_frame_df = _ranking_frame_df(
        chart_df,
        initial_period,
        dimension_column,
        premium_column,
        spend_column,
        top_n,
        ranking_config,
    )
    initial_avg_value = initial_frame_df[PERIOD_AVG_RANKING_METRIC_COLUMN].iloc[0]
    initial_annotations = (
        right_label_annotations(initial_frame_df)
        + [
            _period_watermark(initial_period_label, x=0.72, y=0.10, size=76),
            average_metric_annotation(initial_avg_value),
            ratio_legend_annotation(),
        ]
    )
    slider_steps = [
        {
            "label": row[PERIOD_LABEL_COLUMN],
            "method": "animate",
            "args": [
                [str(row[PERIOD_STR_COLUMN])],
                {
                    "frame": {"duration": 0, "redraw": True},
                    "mode": "immediate",
                    "transition": {"duration": 0},
                },
            ],
        }
        for _, row in period_order.iterrows()
    ]

    fig = go.Figure(data=frames[initial_index].data, frames=frames)
    fig.update_layout(
        title=dict(
            text=f"{title} - {initial_period_label}{suffix_text}",
            x=0.01,
            y=0.965,
            xanchor="left",
            yanchor="top",
            font=dict(size=17, color="#111827"),
        ),
        autosize=True,
        height=max(760, min(1040, 380 + (top_n * 32))),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=left_margin, r=90, t=185, b=135),
        xaxis=dict(
            title=dict(
                text=ranking_config["axis_title"],
                font=dict(size=14, color="#000000"),
                standoff=18,
            ),
            range=[0, x_axis_max],
            showgrid=True,
            gridcolor="#e5e7eb",
            zeroline=True,
            zerolinecolor="#000000",
            showline=True,
            linecolor="#000000",
            linewidth=1.5,
            tickfont=dict(size=13, color="#000000"),
            tickcolor="#000000",
            ticks="outside",
            **xaxis_tick_settings,
        ),
        yaxis=dict(
            title=dict(
                text=y_axis_title,
                font=dict(size=14, color="#000000"),
                standoff=18,
            ),
            showgrid=False,
            zeroline=False,
            showline=True,
            linecolor="#000000",
            linewidth=1.5,
            tickfont=dict(size=13, color="#000000"),
            tickcolor="#000000",
            ticks="outside",
        ),
        annotations=initial_annotations,
        shapes=[average_metric_shape(initial_avg_value)],
        updatemenus=[
            _animation_buttons(period_order[PERIOD_STR_COLUMN].tolist(), y=-0.12)
        ],
        sliders=[
            _animation_slider(
                slider_steps,
                prefix="Accounting Period: ",
                pad_top=65,
                active=initial_index,
            )
        ],
        showlegend=False,
    )
    return fig


def plot_risk_code_acq_cost_bubble(
    df,
    top_n,
    selected_reserving_segment=None,
    initial_period=None,
    ranking_mode=ACQ_COST_RANK_BY_SPEND,
):
    """Animated risk-code acquisition cost bubble chart."""
    if df.empty:
        return None

    title = "Risk Code Acquisition Cost Bubble Analysis"
    required = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        RISK_CODE_COLUMN,
        RISK_PREMIUM_COLUMN,
        RISK_SPEND_COLUMN,
    ]
    missing = _missing_columns(df, required)
    if missing:
        st.warning(f"{title} cannot render. Missing: {', '.join(missing)}")
        return None

    chart_df = df.copy()
    ranking_config = _acq_cost_ranking_config(
        ranking_mode,
        spend_column=RISK_SPEND_COLUMN,
        premium_column=RISK_PREMIUM_COLUMN,
        spend_axis_title="Weighted Acquisition Cost Spend",
        premium_axis_title="Weighted GWP",
    )
    _ensure_ranking_metric_columns(
        chart_df, RISK_PREMIUM_COLUMN, RISK_SPEND_COLUMN, ranking_config
    )
    chart_df = chart_df[
        chart_df[PERIOD_DATE_COLUMN].notna()
        & chart_df[PERIOD_STR_COLUMN].notna()
        & chart_df[RISK_CODE_COLUMN].notna()
        & chart_df[RISK_PREMIUM_COLUMN].notna()
        & chart_df[RISK_SPEND_COLUMN].notna()
        & chart_df[RANKING_METRIC_COLUMN].notna()
    ].copy()
    if chart_df.empty:
        st.warning("No risk-code acquisition cost bubble data is available.")
        return None

    top_categories_df = _rank_categories_for_mode(
        chart_df,
        RISK_CODE_COLUMN,
        RISK_PREMIUM_COLUMN,
        RISK_SPEND_COLUMN,
        ranking_config,
    )
    top_categories = top_categories_df.head(top_n)[RISK_CODE_COLUMN].tolist()
    if not top_categories:
        st.warning("No top risk codes are available for the acquisition cost bubble chart.")
        return None

    period_order = (
        chart_df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .drop_duplicates()
        .sort_values(PERIOD_DATE_COLUMN)
    )
    full_grid = (
        period_order.assign(KEY=1)
        .merge(pd.DataFrame({RISK_CODE_COLUMN: top_categories, "KEY": 1}), on="KEY")
        .drop(columns="KEY")
    )
    chart_df = full_grid.merge(
        chart_df,
        on=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PERIOD_LABEL_COLUMN,
            RISK_CODE_COLUMN,
        ],
        how="left",
    )
    _ensure_numeric_columns(
        chart_df,
        [
            RISK_PREMIUM_COLUMN,
            RISK_RAW_ACQ_COST_COLUMN,
            RISK_SPEND_COLUMN,
            RISK_MAGNITUDE_COLUMN,
            *COUNT_COLUMNS,
        ],
    )
    chart_df[RATIO_COLUMN] = _safe_ratio(
        chart_df[RISK_SPEND_COLUMN], chart_df[RISK_PREMIUM_COLUMN]
    )
    chart_df[RATIO_PCT_COLUMN] = chart_df[RATIO_COLUMN] * 100
    _ensure_ranking_metric_columns(
        chart_df, RISK_PREMIUM_COLUMN, RISK_SPEND_COLUMN, ranking_config
    )

    x_column = ranking_config["source_column"]
    x_axis_title = ranking_config["axis_title"]
    x_axis_type = ranking_config["axis_type"]
    if ranking_config["mode"] == ACQ_COST_RANK_BY_RATIO:
        color_column = RISK_SPEND_COLUMN
        color_title = "Weighted Acq Cost Spend"
        color_tickprefix = "$"
        color_ticksuffix = ""
        color_tickformat = ",.0f"
    else:
        color_column = RATIO_PCT_COLUMN
        color_title = "Acq Cost Ratio"
        color_tickprefix = ""
        color_ticksuffix = "%"
        color_tickformat = ".1f"

    context_label = _segment_suffix(selected_reserving_segment)
    chart_df["BUBBLE_CONTEXT"] = context_label
    chart_df["ANIMATION_PERIOD"] = chart_df[PERIOD_STR_COLUMN].map(
        dict(zip(period_order[PERIOD_STR_COLUMN], period_order[PERIOD_LABEL_COLUMN]))
    )
    chart_df = chart_df[
        chart_df[x_column].notna()
        & chart_df[color_column].notna()
        & (chart_df[RISK_PREMIUM_COLUMN] > 0)
    ].copy()
    if chart_df.empty:
        st.warning("No risk-code acquisition cost bubble data is available.")
        return None

    x_min, x_max = _padded_range(
        chart_df[x_column],
        0.18,
        fallback=1 if x_axis_type == "pct" else 1_000_000,
    )
    if x_axis_type == "pct":
        x_min = min(0, x_min)
    else:
        x_min = max(0, x_min)
    if pd.isna(x_max) or x_max <= x_min:
        x_max = x_min + (1 if x_axis_type == "pct" else 1_000_000)

    fig = px.scatter(
        chart_df,
        x=x_column,
        y=RISK_CODE_COLUMN,
        animation_frame="ANIMATION_PERIOD",
        animation_group=RISK_CODE_COLUMN,
        size=RISK_PREMIUM_COLUMN,
        color=color_column,
        hover_name=RISK_CODE_COLUMN,
        hover_data={
            RISK_CODE_COLUMN: False,
            PERIOD_LABEL_COLUMN: True,
            "BUBBLE_CONTEXT": True,
            RISK_PREMIUM_COLUMN: ":,.0f",
            RISK_SPEND_COLUMN: ":,.0f",
            RATIO_PCT_COLUMN: ":.1f",
            POLICY_COUNT_COLUMN: ":,.0f",
            ROW_COUNT_COLUMN: ":,.0f",
            "ANIMATION_PERIOD": False,
        },
        category_orders={
            RISK_CODE_COLUMN: list(reversed(top_categories)),
            "ANIMATION_PERIOD": period_order[PERIOD_LABEL_COLUMN].tolist(),
        },
        labels={
            x_column: x_axis_title,
            RISK_CODE_COLUMN: "Risk Code",
            RISK_PREMIUM_COLUMN: "Weighted GWP",
            RISK_SPEND_COLUMN: "Weighted Acquisition Cost Spend",
            RATIO_PCT_COLUMN: "Acquisition Cost Ratio (%)",
            POLICY_COUNT_COLUMN: "Policy Count",
            ROW_COUNT_COLUMN: "Row Count",
            "BUBBLE_CONTEXT": "Reserving Segment",
        },
        range_x=[x_min, x_max],
        size_max=48,
        color_continuous_scale="Viridis",
        title=title,
    )
    fig.update_layout(
        height=max(680, min(760, 430 + (len(top_categories) * 14))),
        template="plotly_white",
        title=dict(
            text=f"{title} - {context_label}",
            x=0.01,
            y=0.97,
            xanchor="left",
            yanchor="top",
            font=dict(size=18, color="#111827"),
        ),
        margin=dict(l=170, r=145, t=115, b=130),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        font=dict(size=13, color="#000000"),
        coloraxis_colorbar=dict(
            title=dict(text=color_title, font=dict(size=12, color="#000000")),
            tickfont=dict(size=11, color="#000000"),
            outlinecolor="#000000",
            outlinewidth=1,
            tickprefix=color_tickprefix,
            ticksuffix=color_ticksuffix,
            tickformat=color_tickformat,
        ),
    )
    xaxis_settings = {
        "title_text": x_axis_title,
        "showgrid": True,
        "gridcolor": "#e5e7eb",
        "zeroline": True,
        "zerolinecolor": "#000000",
        "showline": True,
        "linecolor": "#000000",
        "linewidth": 1.5,
        "tickfont": dict(size=12, color="#000000"),
        "tickcolor": "#000000",
        "ticks": "outside",
        "title_font": dict(size=13, color="#000000"),
        "title_standoff": 24,
        "range": [x_min, x_max],
    }
    if x_axis_type == "pct":
        xaxis_settings.update({"ticksuffix": "%", "tickformat": ".1f"})
    else:
        xaxis_settings.update({"tickprefix": "$", "tickformat": ",.0f"})
    fig.update_xaxes(**xaxis_settings)
    fig.update_yaxes(
        title_text="Risk Code",
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor="#000000",
        linewidth=1.5,
        tickfont=dict(size=12, color="#000000"),
        tickcolor="#000000",
        ticks="outside",
        title_font=dict(size=13, color="#000000"),
        title_standoff=20,
        automargin=True,
    )
    fig.update_traces(
        marker=dict(
            sizemode="area",
            opacity=0.78,
            line=dict(width=0.8, color="rgba(17,24,39,0.75)"),
        )
    )
    if fig.layout.sliders:
        fig.layout.sliders[0].pad = {"t": 65, "b": 20}
        fig.layout.sliders[0].currentvalue = {
            "prefix": "Accounting Period: ",
            "font": {"size": 13, "color": "#000000"},
        }
        fig.layout.sliders[0].font = {"size": 12, "color": "#000000"}
        fig.layout.sliders[0].x = 0.08
        fig.layout.sliders[0].len = 0.86
    if fig.layout.updatemenus:
        fig.layout.updatemenus[0].x = 0.02
        fig.layout.updatemenus[0].y = -0.08
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 850
        fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 350
    initial_period_label = _period_label_from_order(period_order, initial_period)
    _set_initial_animation_frame(fig, initial_period_label)
    return fig


def plot_acq_cost_ulr_bubble(df, selected_ulr_labels=None, initial_period=None):
    """Animated faceted bubble chart for acquisition cost ratio vs weighted ULR."""
    if df.empty:
        return None

    ulr_mapping = _ulr_source_mapping(df)
    if not ulr_mapping:
        st.warning(
            "No ULR columns found for the acquisition cost ULR diagnostic chart."
        )
        return None

    selected = selected_ulr_labels or list(ulr_mapping.keys())
    selected = [label for label in selected if label in ulr_mapping]
    if not selected:
        st.warning("Select at least one ULR type for the ULR diagnostic chart.")
        return None

    id_cols = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        ULR_PREMIUM_COLUMN,
        ULR_PREMIUM_M_COLUMN,
        SPEND_COLUMN,
        ACQ_COST_SPEND_M_COLUMN,
        RATIO_PCT_COLUMN,
    ]
    id_cols = [col for col in id_cols if col in df.columns]

    long_parts = []
    for ulr_label in selected:
        ulr_col = ulr_mapping[ulr_label]
        temp = df[id_cols + [ulr_col]].copy()
        temp[ULR_TYPE_COLUMN] = ulr_label
        temp[WEIGHTED_ULR_PCT_COLUMN] = temp[ulr_col]
        long_parts.append(temp)

    if not long_parts:
        return None

    long_df = pd.concat(long_parts, ignore_index=True)
    long_df = long_df[
        long_df[PERIOD_STR_COLUMN].notna()
        & long_df[ULR_TYPE_COLUMN].notna()
        & long_df[WEIGHTED_ULR_PCT_COLUMN].notna()
        & long_df[RATIO_PCT_COLUMN].notna()
        & long_df[ULR_PREMIUM_COLUMN].notna()
        & long_df[ACQ_COST_SPEND_M_COLUMN].notna()
    ].copy()
    if long_df.empty:
        st.warning("No acquisition cost ULR diagnostic data is available.")
        return None

    x_min, x_max = _padded_range(long_df[WEIGHTED_ULR_PCT_COLUMN], 0.25, fallback=2)
    y_min, y_max = _padded_range(long_df[RATIO_PCT_COLUMN], 0.20, fallback=1)

    period_order = (
        long_df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .drop_duplicates()
        .sort_values(PERIOD_DATE_COLUMN)
    )
    period_labels = dict(
        zip(period_order[PERIOD_STR_COLUMN], period_order[PERIOD_LABEL_COLUMN])
    )
    long_df["ANIMATION_PERIOD"] = long_df[PERIOD_STR_COLUMN].map(period_labels)

    fig = px.scatter(
        long_df,
        x=WEIGHTED_ULR_PCT_COLUMN,
        y=RATIO_PCT_COLUMN,
        animation_frame="ANIMATION_PERIOD",
        animation_group=ULR_TYPE_COLUMN,
        facet_col=ULR_TYPE_COLUMN,
        facet_col_wrap=2,
        facet_row_spacing=0.16,
        facet_col_spacing=0.08,
        size=ULR_PREMIUM_COLUMN,
        color=ACQ_COST_SPEND_M_COLUMN,
        hover_name=PERIOD_LABEL_COLUMN,
        hover_data={
            PERIOD_STR_COLUMN: True,
            ULR_TYPE_COLUMN: True,
            ULR_PREMIUM_COLUMN: ":,.0f",
            ULR_PREMIUM_M_COLUMN: ":,.2f",
            SPEND_COLUMN: ":,.0f",
            ACQ_COST_SPEND_M_COLUMN: ":,.2f",
            WEIGHTED_ULR_PCT_COLUMN: ":.2f",
            RATIO_PCT_COLUMN: ":.2f",
            "ANIMATION_PERIOD": False,
        },
        category_orders={
            ULR_TYPE_COLUMN: [label for label in ULR_LABELS.values() if label in selected],
            "ANIMATION_PERIOD": period_order[PERIOD_LABEL_COLUMN].tolist(),
        },
        size_max=45,
        range_x=[x_min, x_max],
        range_y=[y_min, y_max],
        title="Portfolio Acquisition Cost Ratio vs Weighted ULR Over Time",
    )
    fig.update_layout(
        height=1000,
        template="plotly_white",
        title=dict(
            text="Portfolio Acquisition Cost Ratio vs Weighted ULR Over Time",
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            font=dict(size=18, color="#111827"),
        ),
        margin=dict(l=125, r=205, t=135, b=185),
        font=dict(size=13, color="#000000"),
        coloraxis_colorbar=dict(
            title=dict(text="Acq Cost Spend ($m)", font=dict(size=13, color="#000000")),
            tickfont=dict(size=12, color="#000000"),
            outlinecolor="#000000",
            outlinewidth=1,
            x=1.03,
            y=0.55,
            len=0.75,
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(
        title_text="Weighted ULR (%)",
        ticksuffix="%",
        showgrid=True,
        gridcolor="#e5e7eb",
        zeroline=True,
        zerolinecolor="#000000",
        showline=True,
        linecolor="#000000",
        linewidth=1.5,
        tickfont=dict(size=12, color="#000000"),
        tickcolor="#000000",
        ticks="outside",
        title_font=dict(size=13, color="#000000"),
        title_standoff=32,
        automargin=True,
        matches=None,
        range=[x_min, x_max],
    )
    fig.update_yaxes(
        title_text="Acquisition Cost Ratio (%)",
        ticksuffix="%",
        showgrid=True,
        gridcolor="#e5e7eb",
        zeroline=True,
        zerolinecolor="#000000",
        showline=True,
        linecolor="#000000",
        linewidth=1.5,
        tickfont=dict(size=12, color="#000000"),
        tickcolor="#000000",
        ticks="outside",
        title_font=dict(size=13, color="#000000"),
        title_standoff=28,
        automargin=True,
        matches=None,
        range=[y_min, y_max],
    )
    # Keep the faceted ULR chart readable: only show X-axis titles on the
    # bottom row and Y-axis titles on the left column. This avoids the middle
    # overlap when all four ULR panels are selected.
    try:
        fig.update_xaxes(title_text="", row=1)
        fig.update_xaxes(title_text="Weighted ULR (%)", row=2)
        fig.update_yaxes(title_text="Acquisition Cost Ratio (%)", col=1)
        fig.update_yaxes(title_text="", col=2)
    except Exception:
        pass

    fig.for_each_annotation(
        lambda annotation: annotation.update(
            text=annotation.text.replace(f"{ULR_TYPE_COLUMN}=", ""),
            font=dict(size=14, color="#111827"),
        )
    )
    fig.update_traces(
        marker=dict(
            sizemode="area",
            opacity=0.75,
            line=dict(width=0.7, color="DarkSlateGrey"),
        )
    )
    if fig.layout.sliders:
        fig.layout.sliders[0].pad = {"t": 75, "b": 20}
        fig.layout.sliders[0].currentvalue = {
            "prefix": "Accounting Period: ",
            "font": {"size": 13, "color": "#000000"},
        }
        fig.layout.sliders[0].font = {"size": 12, "color": "#000000"}
        fig.layout.sliders[0].x = 0.08
        fig.layout.sliders[0].len = 0.86
    if fig.layout.updatemenus:
        fig.layout.updatemenus[0].x = 0.02
        fig.layout.updatemenus[0].y = -0.08
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 900
        fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 400
    initial_period_label = _period_label_from_order(period_order, initial_period)
    _set_initial_animation_frame(fig, initial_period_label)
    return fig


def format_money(value):
    if value is None or pd.isna(value):
        return "N/A"
    value = float(value)
    abs_value = abs(value)
    if abs_value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}bn"
    if abs_value >= 1_000_000:
        return f"${value / 1_000_000:.0f}m"
    if abs_value >= 1_000:
        return f"${value / 1_000:.0f}k"
    return f"${value:,.0f}"


def format_pct(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.1f}%"


def _acq_cost_ranking_title(entity_name, ranking_mode):
    mode = _normalise_acq_cost_ranking_mode(ranking_mode)
    if mode == ACQ_COST_RANK_BY_RATIO:
        return f"{entity_name} Acquisition Cost Ratio Ranking Over Time"
    if mode == ACQ_COST_RANK_BY_PREMIUM:
        return f"{entity_name} Premium Ranking with Acquisition Cost Metrics Over Time"
    return f"{entity_name} Acquisition Cost Spend Ranking Over Time"


def _normalise_acq_cost_ranking_mode(ranking_mode):
    if ranking_mode in ACQ_COST_RANKING_OPTIONS:
        return ranking_mode
    return ACQ_COST_RANK_BY_SPEND


def _acq_cost_ranking_config(
    ranking_mode,
    spend_column,
    premium_column,
    spend_axis_title,
    premium_axis_title,
):
    mode = _normalise_acq_cost_ranking_mode(ranking_mode)
    if mode == ACQ_COST_RANK_BY_RATIO:
        return {
            "mode": mode,
            "source_column": RATIO_PCT_COLUMN,
            "axis_title": "Acquisition Cost Ratio",
            "axis_type": "pct",
            "average_label": "Period avg ratio",
            "average_hover_label": "Period Avg Acq Cost Ratio",
            "average_hover_value_template": "%{customdata[7]:.1f}%",
            "formatter": format_pct,
        }
    if mode == ACQ_COST_RANK_BY_PREMIUM:
        return {
            "mode": mode,
            "source_column": premium_column,
            "axis_title": premium_axis_title,
            "axis_type": "money",
            "average_label": "Period avg premium",
            "average_hover_label": "Period Avg Premium",
            "average_hover_value_template": "$%{customdata[7]:,.0f}",
            "formatter": format_money,
        }
    return {
        "mode": ACQ_COST_RANK_BY_SPEND,
        "source_column": spend_column,
        "axis_title": spend_axis_title,
        "axis_type": "money",
        "average_label": "Period avg spend",
        "average_hover_label": "Period Avg Acq Cost Spend",
        "average_hover_value_template": "$%{customdata[7]:,.0f}",
        "formatter": format_money,
    }


def _ensure_ranking_metric_columns(df, premium_column, spend_column, ranking_config):
    _coerce_numeric_columns(df, [premium_column, spend_column])
    df[RATIO_COLUMN] = _safe_ratio(df[spend_column], df[premium_column])
    df[RATIO_PCT_COLUMN] = df[RATIO_COLUMN] * 100
    source_column = ranking_config["source_column"]
    if source_column == RATIO_PCT_COLUMN:
        df[RANKING_METRIC_COLUMN] = df[RATIO_PCT_COLUMN]
    else:
        df[RANKING_METRIC_COLUMN] = pd.to_numeric(
            df[source_column], errors="coerce"
        )


def _rank_categories_for_mode(
    df, dimension_column, premium_column, spend_column, ranking_config
):
    if ranking_config["mode"] == ACQ_COST_RANK_BY_RATIO:
        grouped = (
            df.groupby(dimension_column, as_index=False)
            .agg(
                **{
                    premium_column: (premium_column, "sum"),
                    spend_column: (spend_column, "sum"),
                }
            )
        )
        grouped[RANKING_METRIC_COLUMN] = (
            _safe_ratio(grouped[spend_column], grouped[premium_column]) * 100
        )
    else:
        grouped = (
            df.groupby(dimension_column, as_index=False)[ranking_config["source_column"]]
            .sum()
            .rename(columns={ranking_config["source_column"]: RANKING_METRIC_COLUMN})
        )
    return (
        grouped.dropna(subset=[RANKING_METRIC_COLUMN])
        .sort_values(RANKING_METRIC_COLUMN, ascending=False)
        .reset_index(drop=True)
    )


def _uppercase_columns(df):
    cleaned = df.copy()
    cleaned.columns = [str(col).upper().strip() for col in cleaned.columns]
    return cleaned


def _missing_columns(df, columns):
    return [col for col in columns if col not in df.columns]


def _as_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _coerce_numeric_columns(df, columns):
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def _ensure_numeric_columns(df, columns):
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        else:
            df[col] = 0


def _clean_text_series(series, default_value):
    cleaned = series.astype("string").str.strip()
    unknown = cleaned.fillna("").str.upper().isin(UNKNOWN_TEXT_VALUES)
    return cleaned.mask(unknown, default_value).fillna(default_value)


def _normalise_reserving_segment_column(df):
    if RESERVING_SEGMENT_COLUMN in df.columns:
        df[RESERVING_SEGMENT_COLUMN] = _clean_text_series(
            df[RESERVING_SEGMENT_COLUMN], "Unknown"
        )


def _safe_ratio(numerator, denominator):
    denominator = denominator.replace({0: np.nan})
    return numerator / denominator


def _ratio_to_pct_series(series):
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.where(numeric.abs() > 3, numeric * 100)


def _filter_period(df, period):
    if df.empty or period is None or PERIOD_STR_COLUMN not in df.columns:
        return df.copy() if not df.empty else df
    return df[df[PERIOD_STR_COLUMN] == period].copy()


def _period_label_for_period(period, *dfs):
    for df in dfs:
        if (
            df.empty
            or period is None
            or PERIOD_STR_COLUMN not in df.columns
            or PERIOD_LABEL_COLUMN not in df.columns
        ):
            continue
        period_df = df[df[PERIOD_STR_COLUMN] == period]
        if not period_df.empty:
            return period_df[PERIOD_LABEL_COLUMN].iloc[0]
    return period


def _top_spend_driver(
    df, period, dimension_column, spend_column, exclude_unknown=False
):
    if (
        df.empty
        or period is None
        or dimension_column not in df.columns
        or spend_column not in df.columns
    ):
        return "N/A", None

    period_df = _filter_period(df, period)
    if period_df.empty:
        return "N/A", None
    if exclude_unknown:
        period_df = period_df[
            ~period_df[dimension_column]
            .astype("string")
            .str.strip()
            .str.upper()
            .eq("UNKNOWN")
        ].copy()
        if period_df.empty:
            return "N/A", None

    grouped = (
        period_df.groupby(dimension_column, dropna=False, as_index=False)[spend_column]
        .sum()
        .dropna(subset=[spend_column])
        .sort_values(spend_column, ascending=False)
    )
    if grouped.empty:
        return "N/A", None

    top_row = grouped.iloc[0]
    driver_name = top_row[dimension_column]
    if pd.isna(driver_name) or str(driver_name).strip() == "":
        driver_name = "Unknown"
    return str(driver_name), top_row[spend_column]


def _is_unknown_dimension_value(series):
    return (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .isin({*UNKNOWN_TEXT_VALUES, "UNKNOWN", "UNK"})
    )


def _filter_unknown_dimension(df, dimension_column):
    """Remove Unknown/blank dimension rows from visual-only datasets."""
    if df.empty or dimension_column not in df.columns:
        return df.copy()
    return df[~_is_unknown_dimension_value(df[dimension_column])].copy()


def _filter_reserving_segment(df, selected_reserving_segment):
    if (
        df.empty
        or selected_reserving_segment is None
        or RESERVING_SEGMENT_COLUMN not in df.columns
    ):
        return df.copy()
    return df[df[RESERVING_SEGMENT_COLUMN] == selected_reserving_segment].copy()


def _filter_currency(df, selected_currency):
    if df.empty or selected_currency is None or CURRENCY_COLUMN not in df.columns:
        return df.copy()
    return df[df[CURRENCY_COLUMN] == selected_currency].copy()


def _filter_unmapped_risk_codes(df):
    if df.empty or RISK_CODE_COLUMN not in df.columns:
        return df.copy()
    return df[
        ~df[RISK_CODE_COLUMN].astype("string").str.upper().isin(UNMAPPED_RISK_CODE_VALUES)
    ].copy()


def _reserving_segment_options(*dfs):
    values = []
    for df in dfs:
        if not df.empty and RESERVING_SEGMENT_COLUMN in df.columns:
            values.extend(
                df[RESERVING_SEGMENT_COLUMN]
                .dropna()
                .astype(str)
                .str.strip()
                .loc[lambda series: series != ""]
                .unique()
                .tolist()
            )
    return sorted(set(values))


def _currency_options(df):
    if df.empty or CURRENCY_COLUMN not in df.columns:
        return []
    return sorted(
        df[CURRENCY_COLUMN]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda series: series != ""]
        .unique()
        .tolist()
    )


def _available_ulr_labels(df):
    if df.empty:
        return []
    labels = []
    mapping = _ulr_source_mapping(df)
    for label in ULR_LABELS.values():
        if label in mapping and df[mapping[label]].notna().any():
            labels.append(label)
    return labels


def _ulr_source_mapping(df):
    mapping = {}
    for ulr_col, ulr_label in ULR_LABELS.items():
        pct_col = f"{ulr_col}_PCT"
        if pct_col in df.columns:
            mapping[ulr_label] = pct_col
        elif ulr_col in df.columns:
            mapping[ulr_label] = ulr_col
    return mapping


def _period_options(*dfs):
    rows = []
    for df in dfs:
        if df.empty or PERIOD_STR_COLUMN not in df.columns:
            continue
        period_df = df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]].dropna(
            subset=[PERIOD_STR_COLUMN]
        )
        rows.append(period_df)
    if not rows:
        return []
    periods = (
        pd.concat(rows, ignore_index=True)
        .drop_duplicates(subset=[PERIOD_STR_COLUMN])
        .sort_values(PERIOD_DATE_COLUMN)
    )
    return list(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_LABEL_COLUMN]))


def _latest_period(df):
    if df.empty or PERIOD_STR_COLUMN not in df.columns:
        return None
    period_df = (
        df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN]]
        .dropna(subset=[PERIOD_STR_COLUMN])
        .drop_duplicates()
        .sort_values(PERIOD_DATE_COLUMN)
    )
    if period_df.empty:
        return None
    return period_df.iloc[-1][PERIOD_STR_COLUMN]


def _first_available_period_source(period, sources):
    for df, premium_col, spend_col in sources:
        period_df = _filter_period(df, period)
        if not period_df.empty and premium_col in period_df.columns and spend_col in period_df.columns:
            return period_df, premium_col, spend_col
    return pd.DataFrame(), PREMIUM_COLUMN, SPEND_COLUMN


def _segment_suffix(selected_reserving_segment):
    return selected_reserving_segment or "All Reserving Segments"


def _money_tick_values(axis_max):
    max_value = axis_max / 1.25 if axis_max else 0
    if max_value <= 10_000_000:
        tick_step = 1_000_000
    elif max_value <= 50_000_000:
        tick_step = 5_000_000
    elif max_value <= 100_000_000:
        tick_step = 10_000_000
    elif max_value <= 500_000_000:
        tick_step = 50_000_000
    elif max_value <= 1_000_000_000:
        tick_step = 100_000_000
    elif max_value <= 5_000_000_000:
        tick_step = 250_000_000
    else:
        tick_step = 2_500_000_000

    tick_vals = np.arange(0, axis_max + tick_step, tick_step)
    tick_text = ["0" if value == 0 else format_money(value) for value in tick_vals]
    return tick_vals, tick_text


def _ranking_frame_df(
    df,
    period,
    dimension_column,
    premium_column,
    spend_column,
    top_n,
    ranking_config,
):
    frame_df = df[df[PERIOD_STR_COLUMN] == period].copy()
    frame_df = (
        frame_df.sort_values(RANKING_METRIC_COLUMN, ascending=False)
        .head(top_n)
        .sort_values(RANKING_METRIC_COLUMN, ascending=True)
        .reset_index(drop=True)
    )
    frame_df["PREMIUM_LABEL"] = frame_df[premium_column].apply(
        lambda value: f"Prem: {format_money(value)}"
    )
    frame_df["ACQ_SPEND_LABEL"] = frame_df[spend_column].apply(
        lambda value: f"Acq Cost: {format_money(value)}"
    )
    frame_df["ACQ_RATIO_LABEL"] = frame_df[RATIO_PCT_COLUMN].apply(
        lambda value: f"Ratio: {format_pct(value)}"
    )
    frame_df[dimension_column] = frame_df[dimension_column].astype(str)
    return frame_df


def _ranking_customdata(
    frame_df,
    dimension_column,
    premium_column,
    raw_column,
    spend_column,
    magnitude_column,
):
    customdata_cols = [
        frame_df[dimension_column],
        frame_df[PERIOD_LABEL_COLUMN],
        frame_df[premium_column],
        frame_df[raw_column],
        frame_df[spend_column],
        frame_df[magnitude_column],
        frame_df[RATIO_PCT_COLUMN],
        frame_df[PERIOD_AVG_RANKING_METRIC_COLUMN],
        frame_df[POLICY_COUNT_COLUMN],
        frame_df[ROW_COUNT_COLUMN],
    ]
    if (
        MAPPED_POLICY_COUNT_COLUMN in frame_df.columns
        and UNMAPPED_POLICY_COUNT_COLUMN in frame_df.columns
        and frame_df[MAPPED_POLICY_COUNT_COLUMN].sum()
        + frame_df[UNMAPPED_POLICY_COUNT_COLUMN].sum()
        > 0
    ):
        customdata_cols.extend(
            [
                frame_df[MAPPED_POLICY_COUNT_COLUMN],
                frame_df[UNMAPPED_POLICY_COUNT_COLUMN],
            ]
        )
    if NEGATIVE_COST_ROW_COUNT_COLUMN in frame_df.columns:
        customdata_cols.extend(
            [
                frame_df[NEGATIVE_COST_ROW_COUNT_COLUMN],
                frame_df[ZERO_COST_ROW_COUNT_COLUMN],
                frame_df[POSITIVE_COST_ROW_COUNT_COLUMN],
                frame_df[NULL_COST_ROW_COUNT_COLUMN],
            ]
        )
    return np.stack(customdata_cols, axis=-1)


def _ranking_hovertemplate(
    entity_label,
    premium_hover_label,
    raw_hover_label,
    spend_hover_label,
    magnitude_hover_label,
    portfolio_avg_ratio_pct,
    period_average_hover_label,
    period_average_hover_value_template,
    context_label=None,
    include_mapping_counts=False,
):
    hovertemplate = (
        f"{entity_label}: %{{customdata[0]}}<br>"
        "Period: %{customdata[1]}<br>"
        f"{premium_hover_label}: $%{{customdata[2]:,.0f}}<br>"
        f"{raw_hover_label}: $%{{customdata[3]:,.0f}}<br>"
        f"{spend_hover_label}: $%{{customdata[4]:,.0f}}<br>"
        f"{magnitude_hover_label}: $%{{customdata[5]:,.0f}}<br>"
        "Acquisition Cost Ratio: %{customdata[6]:.1f}%<br>"
        f"{period_average_hover_label}: {period_average_hover_value_template}<br>"
        f"Portfolio Avg Acq Cost Ratio: {format_pct(portfolio_avg_ratio_pct)}<br>"
        "Policy Count: %{customdata[8]:,.0f}<br>"
        "Row Count: %{customdata[9]:,.0f}"
    )
    if context_label:
        hovertemplate += f"<br>Context: {context_label}"
    next_index = 10
    if include_mapping_counts:
        hovertemplate += (
            f"<br>Mapped Policy Count: %{{customdata[{next_index}]:,.0f}}"
            f"<br>Unmapped Policy Count: %{{customdata[{next_index + 1}]:,.0f}}"
        )
        next_index += 2
    hovertemplate += (
        f"<br>Negative Cost Rows: %{{customdata[{next_index}]:,.0f}}"
        f"<br>Zero Cost Rows: %{{customdata[{next_index + 1}]:,.0f}}"
        f"<br>Positive Adjustment Rows: %{{customdata[{next_index + 2}]:,.0f}}"
        f"<br>Null Cost Rows: %{{customdata[{next_index + 3}]:,.0f}}"
        "<extra></extra>"
    )
    return hovertemplate


def _period_watermark(period_label, x=0.72, y=0.10, size=76):
    return dict(
        text=period_label,
        x=x,
        y=y,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=size, color="rgba(120,120,120,0.18)"),
    )


def _animation_buttons(periods, y=-0.12):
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
                    [str(period) for period in periods],
                    {
                        "frame": {"duration": 700, "redraw": True},
                        "transition": {"duration": 350, "easing": "linear"},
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


def _animation_slider(steps, prefix, pad_top=65, active=0):
    return {
        "active": active,
        "currentvalue": {
            "prefix": prefix,
            "font": {"size": 15, "color": "#000000"},
        },
        "pad": {"t": pad_top},
        "x": 0.08,
        "len": 0.86,
        "font": {"size": 12, "color": "#000000"},
        "steps": steps,
    }


def _period_index_from_frame(periods, selected_period):
    period_list = [str(period) for period in periods]
    if selected_period and str(selected_period) in period_list:
        return period_list.index(str(selected_period))
    return max(len(period_list) - 1, 0)


def _period_label_from_order(period_order, selected_period):
    if period_order.empty:
        return None
    period_values = period_order[PERIOD_STR_COLUMN].astype(str)
    if selected_period and str(selected_period) in set(period_values):
        return period_order.loc[
            period_values == str(selected_period), PERIOD_LABEL_COLUMN
        ].iloc[0]
    return period_order.iloc[-1][PERIOD_LABEL_COLUMN]


def _set_initial_animation_frame(fig, initial_frame_name):
    if not fig or not initial_frame_name or not getattr(fig, "frames", None):
        return fig

    frame_names = [frame.name for frame in fig.frames]
    if initial_frame_name not in frame_names:
        return fig

    frame_index = frame_names.index(initial_frame_name)
    initial_frame = fig.frames[frame_index]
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
        slider.active = frame_index
    return fig


def _padded_range(series, padding_share, fallback):
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return 0, fallback
    data_min = clean.min()
    data_max = clean.max()
    spread = data_max - data_min
    padding = spread * padding_share
    if pd.isna(padding) or padding == 0:
        padding = fallback
    return data_min - padding, data_max + padding


def _acq_cost_insight_text(
    portfolio_df,
    broker_df,
    country_df,
    placing_basis_df,
    risk_code_df,
    risk_code_all_df,
    risk_code_mapped_df,
    broker_placing_basis_df,
    ulr_df,
    selected_period,
    selected_reserving_segment,
    selected_currency,
):
    period = selected_period or _latest_period(portfolio_df)
    period_label = _period_label_for_period(
        period,
        portfolio_df,
        broker_df,
        country_df,
        placing_basis_df,
        risk_code_all_df,
        ulr_df,
    )
    period_label = period_label or "the selected period"

    source_df, premium_col, spend_col = _insight_total_source(
        period,
        portfolio_df,
        broker_df,
        country_df,
        placing_basis_df,
        risk_code_all_df,
        selected_reserving_segment,
        selected_currency,
    )
    total_premium = _sum_column(source_df, premium_col)
    total_spend = _sum_column(source_df, spend_col)
    portfolio_ratio_pct = _ratio_pct(total_spend, total_premium)

    context_bits = []
    if selected_reserving_segment:
        context_bits.append(f"reserving segment {selected_reserving_segment}")
    if selected_currency:
        context_bits.append(f"currency {selected_currency}")
    context = " | ".join(context_bits) if context_bits else "All reserving segments"

    broker_summary = _dimension_period_summary(
        broker_df, period, BROKER_GROUP_COLUMN, PREMIUM_COLUMN, SPEND_COLUMN
    )
    country_summary = _dimension_period_summary(
        country_df, period, COUNTRY_COLUMN, PREMIUM_COLUMN, SPEND_COLUMN
    )
    known_country_summary = _dimension_period_summary(
        country_df,
        period,
        COUNTRY_COLUMN,
        PREMIUM_COLUMN,
        SPEND_COLUMN,
        exclude_unknown=True,
    )
    placing_summary = _dimension_period_summary(
        placing_basis_df,
        period,
        PLACING_BASIS_COLUMN,
        PREMIUM_COLUMN,
        SPEND_COLUMN,
    )
    risk_summary = _dimension_period_summary(
        risk_code_mapped_df,
        period,
        RISK_CODE_COLUMN,
        RISK_PREMIUM_COLUMN,
        RISK_SPEND_COLUMN,
    )
    risk_all_summary = _dimension_period_summary(
        risk_code_all_df,
        period,
        RISK_CODE_COLUMN,
        RISK_PREMIUM_COLUMN,
        RISK_SPEND_COLUMN,
    )

    broker_watchlist = _high_ratio_candidates(
        broker_summary,
        max(portfolio_ratio_pct + 4.5, 19.5),
        min_premium_share=0.005,
        min_spend_share=0.01,
        limit=4,
    )
    efficient_brokers = _efficient_candidates(
        broker_summary, portfolio_ratio_pct, min_spend_share=0.01, limit=5
    )
    country_watchlist = _high_ratio_candidates(
        known_country_summary,
        max(portfolio_ratio_pct + 4.5, 19.5),
        min_premium_share=0.003,
        min_spend_share=0.005,
        limit=2,
    )
    placing_watchlist = _high_ratio_candidates(
        placing_summary,
        max(portfolio_ratio_pct + 5.0, 20.0),
        min_premium_share=0.005,
        min_spend_share=0.005,
        limit=3,
    )
    risk_watchlist = _high_ratio_candidates(
        risk_summary,
        max(portfolio_ratio_pct + 5.0, 20.0),
        min_premium_share=0.005,
        min_spend_share=0.005,
        limit=6,
    )

    focus_items = _focus_items_from_watchlists(
        [
            (broker_watchlist, BROKER_GROUP_COLUMN),
            (country_watchlist, COUNTRY_COLUMN),
            (placing_watchlist, PLACING_BASIS_COLUMN),
            (risk_watchlist, RISK_CODE_COLUMN),
        ]
    )

    sections = [
        "### Acquisition Cost Insights - Clean Business Takeaways",
        f"**Period:** {period_label}  \n**View:** {context}",
        "**1. Portfolio trend: premium, acquisition-cost spend, and ratio**",
        *_portfolio_period_lines(
            source_df, premium_col, spend_col, total_premium, total_spend, portfolio_ratio_pct
        ),
        *_portfolio_trend_lines(portfolio_df, period),
        "**2. Broker ranking: spend is concentrated in the largest brokers**",
        *_dimension_takeaway_lines(
            broker_summary,
            BROKER_GROUP_COLUMN,
            PREMIUM_COLUMN,
            SPEND_COLUMN,
            "broker",
            detail_limit=5,
        ),
        *_watchlist_lines(
            broker_watchlist,
            BROKER_GROUP_COLUMN,
            PREMIUM_COLUMN,
            SPEND_COLUMN,
            "broker",
            "These brokers combine meaningful spend with high acquisition-cost ratios.",
        ),
        *_efficient_lines(efficient_brokers, BROKER_GROUP_COLUMN, PREMIUM_COLUMN, SPEND_COLUMN),
        "**3. Country ranking: known countries plus Unknown caveat**",
        *_country_takeaway_lines(country_summary, known_country_summary),
        *_watchlist_lines(
            country_watchlist,
            COUNTRY_COLUMN,
            PREMIUM_COLUMN,
            SPEND_COLUMN,
            "country",
            "These countries have high ratios, but are smaller portfolio drivers.",
        ),
        "**4. Placing-basis ranking: structural cost mix**",
        *_dimension_takeaway_lines(
            placing_summary,
            PLACING_BASIS_COLUMN,
            PREMIUM_COLUMN,
            SPEND_COLUMN,
            "placing basis",
            detail_limit=5,
        ),
        *_watchlist_lines(
            placing_watchlist,
            PLACING_BASIS_COLUMN,
            PREMIUM_COLUMN,
            SPEND_COLUMN,
            "placing basis",
            "These placing-basis groups are the main ratio concerns.",
        ),
        "**5. Risk-code ranking: weighted acquisition-cost drivers**",
        "- Risk-code acquisition cost uses weighted premium and weighted acquisition cost, so policies split across multiple risk codes are not double-counted.",
        *_dimension_takeaway_lines(
            risk_summary,
            RISK_CODE_COLUMN,
            RISK_PREMIUM_COLUMN,
            RISK_SPEND_COLUMN,
            "risk code",
            detail_limit=5,
        ),
        *_watchlist_lines(
            risk_watchlist,
            RISK_CODE_COLUMN,
            RISK_PREMIUM_COLUMN,
            RISK_SPEND_COLUMN,
            "risk code",
            "These risk codes are the most useful review queue because they are material and elevated.",
        ),
        *_unmapped_risk_code_lines(risk_all_summary, risk_summary),
        "**6. Portfolio ratio vs weighted ULR: diagnostic context**",
        *_ulr_diagnostic_lines(ulr_df, period),
        "**7. Final stakeholder message**",
        (
            f"- For {period_label}, the view wrote {format_money(total_premium)} of premium "
            f"and spent {format_money(total_spend)} on acquisition cost, giving a "
            f"{format_pct(portfolio_ratio_pct)} acquisition-cost ratio."
        ),
        (
            "- Overall, acquisition-cost spend is growing broadly in line with premium. "
            f"The main business focus should be high-ratio pockets: {', '.join(focus_items)}."
            if focus_items
            else "- Overall, acquisition-cost spend is growing broadly in line with premium; no material high-ratio focus list is available for this selection."
        ),
    ]
    return _insight_markdown("\n\n".join(sections))


def _insight_total_source(
    period,
    portfolio_df,
    broker_df,
    country_df,
    placing_basis_df,
    risk_code_df,
    selected_reserving_segment,
    selected_currency,
):
    if selected_currency:
        return _first_available_period_source(
            period,
            [
                (country_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (broker_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (placing_basis_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (risk_code_df, RISK_PREMIUM_COLUMN, RISK_SPEND_COLUMN),
            ],
        )
    if selected_reserving_segment:
        return _first_available_period_source(
            period,
            [
                (broker_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (country_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (placing_basis_df, PREMIUM_COLUMN, SPEND_COLUMN),
                (risk_code_df, RISK_PREMIUM_COLUMN, RISK_SPEND_COLUMN),
            ],
        )
    return _first_available_period_source(
        period,
        [
            (portfolio_df, PREMIUM_COLUMN, SPEND_COLUMN),
            (broker_df, PREMIUM_COLUMN, SPEND_COLUMN),
            (country_df, PREMIUM_COLUMN, SPEND_COLUMN),
            (placing_basis_df, PREMIUM_COLUMN, SPEND_COLUMN),
            (risk_code_df, RISK_PREMIUM_COLUMN, RISK_SPEND_COLUMN),
        ],
    )


def _sum_column(df, column):
    if df.empty or column not in df.columns:
        return 0
    return pd.to_numeric(df[column], errors="coerce").fillna(0).sum()


def _ratio_pct(spend, premium):
    spend_numeric = pd.to_numeric(spend, errors="coerce")
    premium_numeric = pd.to_numeric(premium, errors="coerce")
    if np.isscalar(premium_numeric):
        return spend_numeric / premium_numeric * 100 if premium_numeric else np.nan
    return np.where(premium_numeric != 0, spend_numeric / premium_numeric * 100, np.nan)


def _safe_threshold(value, fallback):
    return fallback if pd.isna(value) else value


def _dimension_label(row, dimension_columns):
    columns = _as_list(dimension_columns)
    values = []
    for column in columns:
        value = row[column] if column in row.index else ""
        values.append("Unknown" if pd.isna(value) or str(value).strip() == "" else str(value))
    return " / ".join(values)


def _dimension_period_summary(
    df,
    period,
    dimension_columns,
    premium_column,
    spend_column,
    exclude_unknown=False,
):
    dimension_columns = _as_list(dimension_columns)
    period_df = _filter_period(df, period)
    required = [*dimension_columns, premium_column, spend_column]
    if period_df.empty or any(column not in period_df.columns for column in required):
        return pd.DataFrame()
    if exclude_unknown:
        for column in dimension_columns:
            period_df = period_df[~_is_unknown_dimension_value(period_df[column])].copy()
    if period_df.empty:
        return pd.DataFrame()

    agg_spec = {
        premium_column: (premium_column, "sum"),
        spend_column: (spend_column, "sum"),
    }
    for count_column in COUNT_COLUMNS:
        if count_column in period_df.columns:
            agg_spec[count_column] = (count_column, "sum")

    summary = (
        period_df.groupby(dimension_columns, dropna=False, as_index=False)
        .agg(**agg_spec)
        .sort_values(spend_column, ascending=False)
    )
    _ensure_numeric_columns(summary, COUNT_COLUMNS)
    total_premium = _sum_column(summary, premium_column)
    total_spend = _sum_column(summary, spend_column)
    summary["PREMIUM_SHARE"] = np.where(
        total_premium > 0, summary[premium_column] / total_premium, np.nan
    )
    summary["SPEND_SHARE"] = np.where(
        total_spend > 0, summary[spend_column] / total_spend, np.nan
    )
    summary[RATIO_PCT_COLUMN] = _ratio_pct(summary[spend_column], summary[premium_column])
    summary["DIMENSION_LABEL"] = summary.apply(
        lambda row: _dimension_label(row, dimension_columns), axis=1
    )
    return summary


def _top_share(summary, spend_column, top_n):
    if summary.empty or spend_column not in summary.columns:
        return np.nan
    total = _sum_column(summary, spend_column)
    if not total:
        return np.nan
    return summary.sort_values(spend_column, ascending=False).head(top_n)[spend_column].sum() / total


def _ratio_phrase(row, premium_column, spend_column):
    return (
        f"premium {format_money(row[premium_column])}, spend {format_money(row[spend_column])}, "
        f"ratio {format_pct(row[RATIO_PCT_COLUMN])}, spend share {_format_ratio_share(row['SPEND_SHARE'])}"
    )


def _format_ratio_share(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.1f}%"


def _insight_markdown(text):
    return text.replace("$", "\\$")


def _portfolio_period_lines(
    source_df,
    premium_col,
    spend_col,
    total_premium,
    total_spend,
    portfolio_ratio_pct,
):
    lines = [
        f"- Total premium is {format_money(total_premium)}.",
        f"- Gross acquisition-cost spend is {format_money(total_spend)}.",
        f"- Acquisition-cost ratio is {format_pct(portfolio_ratio_pct)}, or about ${total_spend / total_premium * 100:.2f} per $100 of premium."
        if total_premium
        else "- Acquisition-cost ratio is not available because premium is zero.",
    ]
    raw_total = _sum_column(source_df, RAW_ACQ_COST_COLUMN)
    if raw_total:
        raw_prefix = "-" if raw_total < 0 else ""
        lines.append(
            f"- Raw acquisition cost is {raw_prefix}{format_money(abs(raw_total))}, converted into positive spend for business reporting."
        )
    count_bits = []
    null_cost_count = None
    for label, column in [
        ("negative", NEGATIVE_COST_ROW_COUNT_COLUMN),
        ("zero", ZERO_COST_ROW_COUNT_COLUMN),
        ("positive", POSITIVE_COST_ROW_COUNT_COLUMN),
        ("null", NULL_COST_ROW_COUNT_COLUMN),
    ]:
        if column in source_df.columns:
            row_count = int(_sum_column(source_df, column))
            count_bits.append(f"{label} {row_count:,.0f}")
            if column == NULL_COST_ROW_COUNT_COLUMN:
                null_cost_count = row_count
    if count_bits:
        lines.append(f"- Acquisition-cost row checks: {', '.join(count_bits)}.")
    if null_cost_count == 0:
        lines.append(
            "- Conclusion: acquisition-cost data is usable for business reporting, with no null acquisition-cost rows in this view."
        )
    elif null_cost_count is not None:
        lines.append(
            "- Conclusion: acquisition-cost data is usable, but null acquisition-cost rows should remain visible as a data-quality check."
        )
    else:
        lines.append(
            "- Conclusion: acquisition-cost data is usable for business reporting."
        )
    return lines


def _portfolio_trend_lines(portfolio_df, selected_period):
    if portfolio_df.empty or PREMIUM_COLUMN not in portfolio_df.columns or SPEND_COLUMN not in portfolio_df.columns:
        return ["- Portfolio trend data is not available for this selection."]
    trend_df = portfolio_df.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN]).copy()
    if selected_period and PERIOD_STR_COLUMN in trend_df.columns:
        selected_dates = trend_df.loc[
            trend_df[PERIOD_STR_COLUMN] == selected_period, PERIOD_DATE_COLUMN
        ].dropna()
        if not selected_dates.empty:
            trend_df = trend_df[trend_df[PERIOD_DATE_COLUMN] <= selected_dates.max()].copy()
    if len(trend_df) < 2:
        return ["- Portfolio trend needs at least two periods to calculate movement."]
    first = trend_df.iloc[0]
    last = trend_df.iloc[-1]
    first_ratio = first[RATIO_PCT_COLUMN] if RATIO_PCT_COLUMN in first.index else _ratio_pct(first[SPEND_COLUMN], first[PREMIUM_COLUMN])
    last_ratio = last[RATIO_PCT_COLUMN] if RATIO_PCT_COLUMN in last.index else _ratio_pct(last[SPEND_COLUMN], last[PREMIUM_COLUMN])
    high = trend_df.loc[trend_df[RATIO_PCT_COLUMN].idxmax()] if RATIO_PCT_COLUMN in trend_df.columns else last
    low = trend_df.loc[trend_df[RATIO_PCT_COLUMN].idxmin()] if RATIO_PCT_COLUMN in trend_df.columns else first
    premium_change = last[PREMIUM_COLUMN] - first[PREMIUM_COLUMN]
    spend_change = last[SPEND_COLUMN] - first[SPEND_COLUMN]
    premium_growth = premium_change / first[PREMIUM_COLUMN] * 100 if first[PREMIUM_COLUMN] else np.nan
    spend_growth = spend_change / first[SPEND_COLUMN] * 100 if first[SPEND_COLUMN] else np.nan
    return [
        f"- From {first[PERIOD_LABEL_COLUMN]} to {last[PERIOD_LABEL_COLUMN]}, premium moved from {format_money(first[PREMIUM_COLUMN])} to {format_money(last[PREMIUM_COLUMN])} ({format_money(premium_change)}, {format_pct(premium_growth)}).",
        f"- Acquisition-cost spend moved from {format_money(first[SPEND_COLUMN])} to {format_money(last[SPEND_COLUMN])} ({format_money(spend_change)}, {format_pct(spend_growth)}).",
        f"- Ratio movement was {format_pct(last_ratio - first_ratio)} percentage points, from {format_pct(first_ratio)} to {format_pct(last_ratio)}.",
        f"- Highest ratio period: {high[PERIOD_LABEL_COLUMN]} at {format_pct(high[RATIO_PCT_COLUMN])}; lowest: {low[PERIOD_LABEL_COLUMN]} at {format_pct(low[RATIO_PCT_COLUMN])}.",
        "- Conclusion: spend growth is mostly premium growth; the portfolio ratio remains stable unless the selected filter shows otherwise.",
    ]


def _dimension_takeaway_lines(
    summary,
    dimension_column,
    premium_column,
    spend_column,
    entity_label,
    detail_limit=5,
):
    if summary.empty:
        return [f"- {entity_label.title()} acquisition-cost summary is not available."]
    lines = []
    top_rows = summary.sort_values(spend_column, ascending=False).head(detail_limit)
    for _, row in top_rows.iterrows():
        lines.append(f"- **{_dimension_label(row, dimension_column)}**: {_ratio_phrase(row, premium_column, spend_column)}.")
    share_bits = []
    for n in [3, 5, 10]:
        share = _top_share(summary, spend_column, n)
        if pd.notna(share):
            share_bits.append(f"top {n} {_format_ratio_share(share)}")
    if share_bits:
        lines.append(f"- Concentration: {', '.join(share_bits)} of acquisition-cost spend.")
    lines.append(
        f"- Conclusion: {entity_label} spend is concentrated; ratio differences show where to review cost intensity, not just size."
    )
    return lines


def _high_ratio_candidates(
    summary,
    ratio_threshold,
    min_premium_share=0,
    min_spend_share=0,
    limit=5,
):
    if summary.empty:
        return pd.DataFrame()
    threshold = _safe_threshold(ratio_threshold, 20)
    watchlist = summary[
        (summary[RATIO_PCT_COLUMN] >= threshold)
        & (summary["PREMIUM_SHARE"].fillna(0) >= min_premium_share)
        & (summary["SPEND_SHARE"].fillna(0) >= min_spend_share)
    ].copy()
    if watchlist.empty:
        return watchlist
    watchlist["WATCH_SCORE"] = watchlist["SPEND_SHARE"].fillna(0) * watchlist[RATIO_PCT_COLUMN].fillna(0)
    return watchlist.sort_values(["WATCH_SCORE", RATIO_PCT_COLUMN], ascending=[False, False]).head(limit)


def _efficient_candidates(summary, portfolio_ratio_pct, min_spend_share=0.01, limit=5):
    if summary.empty:
        return pd.DataFrame()
    threshold = _safe_threshold(portfolio_ratio_pct, 15)
    efficient = summary[
        (summary["SPEND_SHARE"].fillna(0) >= min_spend_share)
        & (summary[RATIO_PCT_COLUMN] <= threshold)
    ].copy()
    if efficient.empty:
        return efficient
    return efficient.sort_values(["SPEND_SHARE", RATIO_PCT_COLUMN], ascending=[False, True]).head(limit)


def _watchlist_lines(
    watchlist,
    dimension_column,
    premium_column,
    spend_column,
    entity_label,
    intro,
):
    if watchlist.empty:
        return [f"- No material high-ratio {entity_label} is available for this selection."]
    lines = [f"- {intro}"]
    for _, row in watchlist.iterrows():
        lines.append(f"- **{_dimension_label(row, dimension_column)}**: {_ratio_phrase(row, premium_column, spend_column)}.")
    lines.append(
        f"- Conclusion: {', '.join(watchlist['DIMENSION_LABEL'].tolist())} are the most useful {entity_label} watchlist items."
    )
    return lines


def _efficient_lines(efficient, dimension_column, premium_column, spend_column):
    if efficient.empty:
        return ["- No large efficient broker is available for this selection."]
    lines = ["- Efficient broker performers have large spend or premium with ratios below or close to the portfolio average."]
    for _, row in efficient.iterrows():
        lines.append(f"- **{_dimension_label(row, dimension_column)}**: {_ratio_phrase(row, premium_column, spend_column)}.")
    return lines


def _country_takeaway_lines(country_summary, known_country_summary):
    if country_summary.empty:
        return ["- Country acquisition-cost summary is not available."]
    lines = _dimension_takeaway_lines(
        known_country_summary,
        COUNTRY_COLUMN,
        PREMIUM_COLUMN,
        SPEND_COLUMN,
        "known-country",
        detail_limit=5,
    )
    unknown = country_summary[
        country_summary[COUNTRY_COLUMN].astype("string").str.strip().str.upper().eq("UNKNOWN")
    ]
    if not unknown.empty:
        row = unknown.iloc[0]
        lines.append(
            f"- Important caveat: Unknown country has {format_money(row[PREMIUM_COLUMN])} premium, "
            f"{format_money(row[SPEND_COLUMN])} spend, {_format_ratio_share(row['SPEND_SHARE'])} spend share, "
            f"and a {format_pct(row[RATIO_PCT_COLUMN])} ratio."
        )
        lines.append(
            "- Conclusion: explain Unknown country separately before presenting country-level acquisition-cost conclusions."
        )
    return lines


def _broker_placing_lines(summary):
    if summary.empty:
        return ["- Broker x placing-basis acquisition-cost detail is not available."]
    top_rows = summary.sort_values(SPEND_COLUMN, ascending=False).head(5)
    lines = ["- The largest expensive pockets are usually specific broker and placing-basis combinations."]
    for _, row in top_rows.iterrows():
        lines.append(f"- **{_dimension_label(row, [BROKER_GROUP_COLUMN, PLACING_BASIS_COLUMN])}**: {_ratio_phrase(row, PREMIUM_COLUMN, SPEND_COLUMN)}.")
    high_pockets = top_rows[top_rows[RATIO_PCT_COLUMN] >= 20]
    if not high_pockets.empty:
        lines.append(
            f"- Conclusion: strongest review pockets are {', '.join(high_pockets['DIMENSION_LABEL'].head(3).tolist())}."
        )
    else:
        lines.append("- Conclusion: the largest pockets are visible, but none are above a 20% ratio in this selection.")
    return lines


def _unmapped_risk_code_lines(risk_all_summary, risk_mapped_summary):
    if risk_all_summary.empty:
        return ["- Risk-code reconciliation is not available."]
    total_premium = _sum_column(risk_all_summary, RISK_PREMIUM_COLUMN)
    total_spend = _sum_column(risk_all_summary, RISK_SPEND_COLUMN)
    mapped_premium = _sum_column(risk_mapped_summary, RISK_PREMIUM_COLUMN)
    mapped_spend = _sum_column(risk_mapped_summary, RISK_SPEND_COLUMN)
    unmapped = risk_all_summary[
        risk_all_summary[RISK_CODE_COLUMN].astype("string").str.upper().isin(UNMAPPED_RISK_CODE_VALUES)
    ]
    if unmapped.empty:
        return [
            f"- Including all risk codes, weighted premium is {format_money(total_premium)} and weighted acquisition-cost spend is {format_money(total_spend)}.",
            "- UNMAPPED risk-code spend is not material or not present for this selection.",
        ]
    row = unmapped.iloc[0]
    lines = [
        f"- Including UNMAPPED, total weighted GWP is {format_money(total_premium)}; excluding UNMAPPED it is {format_money(mapped_premium)}.",
        f"- UNMAPPED weighted GWP is {format_money(row[RISK_PREMIUM_COLUMN])}; acquisition-cost spend is {format_money(row[RISK_SPEND_COLUMN])}.",
        f"- UNMAPPED acquisition-cost ratio is {format_pct(row[RATIO_PCT_COLUMN])}, with {_format_ratio_share(row['PREMIUM_SHARE'])} premium share and {_format_ratio_share(row['SPEND_SHARE'])} spend share.",
        f"- Mapped risk-code spend is {format_money(mapped_spend)}, versus all-risk-code spend of {format_money(total_spend)}.",
        "- Conclusion: keep UNMAPPED for reconciliation, but normally exclude it from stakeholder risk-code rankings and mention it as a caveat.",
    ]
    return lines


def _ulr_diagnostic_lines(ulr_df, selected_period):
    if ulr_df.empty:
        return ["- ULR diagnostic data is not available."]
    period_df = _filter_period(ulr_df, selected_period)
    if period_df.empty:
        return ["- ULR diagnostic data is not available for the selected period."]
    row = period_df.iloc[0]
    lines = [f"- For the selected period, acquisition-cost ratio is {format_pct(row[RATIO_PCT_COLUMN])}."]
    for ulr_col in ULR_COLUMNS:
        pct_col = f"{ulr_col}_PCT"
        value_col = pct_col if pct_col in row.index else ulr_col
        if value_col in row.index and pd.notna(row[value_col]):
            lines.append(f"- {ULR_SHORT_LABELS.get(ulr_col, ulr_col)}: {format_pct(row[value_col])}.")
    lines.append(
        "- Conclusion: use this graph as context for whether higher acquisition-cost periods line up with higher ULR periods; it is diagnostic, not proof of causation."
    )
    return lines


def _growth_worsening_watchlist(broker_df, selected_period, limit=3):
    if broker_df.empty:
        return pd.DataFrame()
    trend_df = broker_df.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN]).copy()
    if selected_period and PERIOD_STR_COLUMN in trend_df.columns:
        selected_dates = trend_df.loc[
            trend_df[PERIOD_STR_COLUMN] == selected_period, PERIOD_DATE_COLUMN
        ].dropna()
        if not selected_dates.empty:
            trend_df = trend_df[trend_df[PERIOD_DATE_COLUMN] <= selected_dates.max()].copy()
    rows = []
    for broker, group in trend_df.groupby(BROKER_GROUP_COLUMN, dropna=False):
        ordered = group.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
        if len(ordered) < 2:
            continue
        first = ordered.iloc[0]
        last = ordered.iloc[-1]
        premium_change = last[PREMIUM_COLUMN] - first[PREMIUM_COLUMN]
        spend_change = last[SPEND_COLUMN] - first[SPEND_COLUMN]
        ratio_change = last[RATIO_PCT_COLUMN] - first[RATIO_PCT_COLUMN]
        if premium_change <= 0 or spend_change <= 0 or ratio_change < 3:
            continue
        rows.append(
            {
                BROKER_GROUP_COLUMN: broker,
                "DIMENSION_LABEL": str(broker),
                "FIRST_PERIOD": first[PERIOD_LABEL_COLUMN],
                "LAST_PERIOD": last[PERIOD_LABEL_COLUMN],
                "FIRST_PREMIUM": first[PREMIUM_COLUMN],
                "LAST_PREMIUM": last[PREMIUM_COLUMN],
                "FIRST_SPEND": first[SPEND_COLUMN],
                "LAST_SPEND": last[SPEND_COLUMN],
                "FIRST_RATIO": first[RATIO_PCT_COLUMN],
                "LAST_RATIO": last[RATIO_PCT_COLUMN],
                "PREMIUM_CHANGE": premium_change,
                "SPEND_CHANGE": spend_change,
                "RATIO_CHANGE": ratio_change,
            }
        )
    if not rows:
        return pd.DataFrame()
    result = pd.DataFrame(rows)
    return result.sort_values(["SPEND_CHANGE", "RATIO_CHANGE"], ascending=[False, False]).head(limit)


def _growth_watchlist_lines(growth_watchlist):
    if growth_watchlist.empty:
        return ["- No material broker growth plus worsening acquisition-cost ratio item is flagged for this selection."]
    lines = ["- Brokers listed here grew premium and spend while the acquisition-cost ratio worsened meaningfully."]
    for _, row in growth_watchlist.iterrows():
        lines.append(
            f"- **{row['DIMENSION_LABEL']}**: premium {format_money(row['FIRST_PREMIUM'])} to {format_money(row['LAST_PREMIUM'])}; "
            f"spend {format_money(row['FIRST_SPEND'])} to {format_money(row['LAST_SPEND'])}; "
            f"ratio {format_pct(row['FIRST_RATIO'])} to {format_pct(row['LAST_RATIO'])} "
            f"({format_pct(row['RATIO_CHANGE'])} percentage points)."
        )
    return lines


def _reconciliation_lines(
    portfolio_df,
    broker_summary,
    country_summary,
    placing_summary,
    risk_all_summary,
    selected_period,
):
    portfolio_period = _filter_period(portfolio_df, selected_period)
    if portfolio_period.empty:
        return ["- Portfolio reconciliation data is not available."]
    portfolio_premium = _sum_column(portfolio_period, PREMIUM_COLUMN)
    portfolio_spend = _sum_column(portfolio_period, SPEND_COLUMN)
    lines = [
        f"- Portfolio total is {format_money(portfolio_premium)} premium and {format_money(portfolio_spend)} acquisition-cost spend."
    ]
    for label, summary, premium_col, spend_col in [
        ("Broker", broker_summary, PREMIUM_COLUMN, SPEND_COLUMN),
        ("Country", country_summary, PREMIUM_COLUMN, SPEND_COLUMN),
        ("Placing basis", placing_summary, PREMIUM_COLUMN, SPEND_COLUMN),
        ("Risk code", risk_all_summary, RISK_PREMIUM_COLUMN, RISK_SPEND_COLUMN),
    ]:
        if summary.empty:
            continue
        premium_delta = _sum_column(summary, premium_col) - portfolio_premium
        spend_delta = _sum_column(summary, spend_col) - portfolio_spend
        lines.append(
            f"- {label} delta versus portfolio: premium {format_money(premium_delta)}, spend {format_money(spend_delta)}."
        )
    lines.append(
        "- Conclusion: broker, country, and placing-basis outputs should reconcile closely; risk-code can differ slightly because it uses mapping and weighting logic."
    )
    return lines


def _focus_items(placing_watchlist, broker_watchlist, risk_watchlist, dimension_columns):
    items = []
    for watchlist, dimension_column in zip(
        [placing_watchlist, broker_watchlist, risk_watchlist], dimension_columns
    ):
        if watchlist.empty:
            continue
        items.extend(
            _dimension_label(row, dimension_column)
            for _, row in watchlist.head(4).iterrows()
        )
    seen = set()
    ordered = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered[:8]


def _focus_items_from_watchlists(watchlist_specs, limit=8):
    items = []
    for watchlist, dimension_column in watchlist_specs:
        if watchlist.empty:
            continue
        items.extend(
            _dimension_label(row, dimension_column)
            for _, row in watchlist.head(3).iterrows()
        )
    seen = set()
    ordered = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered[:limit]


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
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span {
            color: #111827 !important;
        }

        /* Sidebar select boxes: keep the closed control white/readable. */
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
        section[data-testid="stSidebar"] div[data-baseweb="input"] > div,
        section[data-testid="stSidebar"] div[data-baseweb="select"] input {
            background: #ffffff !important;
            color: #111827 !important;
            border-color: #d1d5db !important;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] span,
        section[data-testid="stSidebar"] div[data-baseweb="select"] div,
        section[data-testid="stSidebar"] div[data-baseweb="select"] input {
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] svg {
            fill: #111827 !important;
            color: #111827 !important;
        }

        /* Streamlit/BaseWeb dropdown menus are rendered outside the sidebar,
           so style the popover globally to avoid the dark unreadable menu. */
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="menu"],
        div[data-baseweb="menu"] > div,
        div[data-testid="stSelectboxVirtualDropdown"],
        ul[role="listbox"],
        div[role="listbox"] {
            background: #ffffff !important;
            color: #111827 !important;
            border: 1px solid #d1d5db !important;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16) !important;
        }
        div[data-baseweb="popover"] *,
        div[data-baseweb="menu"] *,
        div[data-testid="stSelectboxVirtualDropdown"] *,
        ul[role="listbox"] *,
        div[role="listbox"] * {
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
        }
        ul[role="listbox"] li,
        div[role="option"],
        li[role="option"],
        div[data-testid="stSelectboxVirtualDropdown"] div[role="option"] {
            background: #ffffff !important;
            color: #111827 !important;
        }
        ul[role="listbox"] li:hover,
        div[role="option"]:hover,
        li[role="option"]:hover,
        div[data-testid="stSelectboxVirtualDropdown"] div[role="option"]:hover {
            background: #e5e7eb !important;
            color: #111827 !important;
        }
        div[aria-selected="true"],
        li[aria-selected="true"],
        div[role="option"][aria-selected="true"],
        li[role="option"][aria-selected="true"] {
            background: #f3f4f6 !important;
            color: #111827 !important;
            font-weight: 600 !important;
        }
        div[data-baseweb="popover"] svg,
        div[data-baseweb="menu"] svg,
        div[data-testid="stSelectboxVirtualDropdown"] svg {
            fill: #111827 !important;
            color: #111827 !important;
        }

        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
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
