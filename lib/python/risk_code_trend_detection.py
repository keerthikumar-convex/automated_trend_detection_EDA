import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from risk_code import (
    BROKER_GROUP_COLUMN,
    BROKER_RISK_CODE_DATASET,
    PERIOD_DATE_COLUMN,
    PERIOD_LABEL_COLUMN,
    PERIOD_STR_COLUMN,
    POLICY_COUNT_COLUMN,
    PREMIUM_COLUMN,
    RESERVING_SEGMENT_COLUMN,
    RESERVING_SEGMENT_RISK_CODE_DATASET,
    RISK_CODE_COLUMN,
    RISK_CODE_DATASET,
    ROW_COUNT_COLUMN,
    ULR_COLUMNS,
    ULR_LABELS,
    _apply_page_style,
    _default_accounting_period,
    _filter_reserving_segment,
    _normalise_reserving_segment_column,
    _normalise_ulr_series,
    _period_options,
    _premium_source_column,
    _reserving_segment_options,
    _standardise_risk_code_column,
    _standardise_ulr_columns,
    _uppercase_columns,
    clean_accounting_period,
    format_currency,
    format_ulr,
    load_dataiku_dataset,
    prepare_broker_risk_code_data,
    prepare_segment_risk_code_data,
)


ALL_RESERVING_SEGMENTS = "All reserving segments"
MOVEMENT_VIEW_PREMIUM = "Premium / Share movement"
MOVEMENT_VIEW_ACQ_COST = "Acquisition Cost movement"
ACQ_COST_RISK_CODE_ULR_DATASET = "ACQ_COST_RISK_CODE_ULR_DIAGNOSTIC_SUMMARY"
EARNED_PREMIUM_COLUMN = "WEIGHTED_GEP"
NET_WRITTEN_PREMIUM_COLUMN = "WEIGHTED_NWP"
NET_EARNED_PREMIUM_COLUMN = "WEIGHTED_NEP"
TREND_ULR_VIEW_OPTIONS = {
    "Gross Written ULR": {
        "ulr_column": "GW_ULR_WEIGHTED",
        "premium_column": PREMIUM_COLUMN,
        "premium_label": "weighted GWP",
        "premium_short_label": "GWP",
        "movement_label": "GWP movement",
    },
    "Gross Earned ULR": {
        "ulr_column": "GE_ULR_WEIGHTED",
        "premium_column": EARNED_PREMIUM_COLUMN,
        "premium_label": "weighted GEP",
        "premium_short_label": "GEP",
        "movement_label": "GEP movement",
    },
    "Net Written ULR": {
        "ulr_column": "NW_ULR_WEIGHTED",
        "premium_column": NET_WRITTEN_PREMIUM_COLUMN,
        "premium_label": "weighted NWP",
        "premium_short_label": "NWP",
        "movement_label": "NWP movement",
    },
    "Net Earned ULR": {
        "ulr_column": "NE_ULR_WEIGHTED",
        "premium_column": NET_EARNED_PREMIUM_COLUMN,
        "premium_label": "weighted NEP",
        "premium_short_label": "NEP",
        "movement_label": "NEP movement",
    },
}
RESERVING_SEGMENT_DISPLAY_COLUMN = "RESERVING_SEGMENT_DISPLAY"
RISK_CODE_POCKET_COLUMN = "RISK_CODE_POCKET"
SEGMENT_TOTAL_GWP_COLUMN = "SEGMENT_TOTAL_GWP"
PORTFOLIO_TOTAL_GWP_COLUMN = "TOTAL_MAPPED_GWP_FOR_ACCOUNTING_PERIOD"
SEGMENT_RISK_CODE_SHARE_COLUMN = "SEGMENT_RISK_CODE_SHARE"
PORTFOLIO_RISK_CODE_SHARE_COLUMN = "PORTFOLIO_RISK_CODE_SHARE"
SEGMENT_SHARE_CHANGE_COLUMN = "SEGMENT_SHARE_CHANGE_PTS"
PORTFOLIO_SHARE_CHANGE_COLUMN = "PORTFOLIO_SHARE_CHANGE_PTS"
ACQ_WEIGHTED_GWP_COLUMN = "ACQ_WEIGHTED_GWP"
ULR_WEIGHTED_GWP_COLUMN = "ULR_WEIGHTED_GWP"
ULR_WEIGHTED_GEP_COLUMN = "ULR_WEIGHTED_GEP"
ULR_WEIGHTED_NWP_COLUMN = "ULR_WEIGHTED_NWP"
ULR_WEIGHTED_NEP_COLUMN = "ULR_WEIGHTED_NEP"
ACQ_COST_SPEND_COLUMN = "WEIGHTED_ACQ_COST_SPEND"
ACQ_COST_RATIO_COLUMN = "ACQ_COST_RATIO"
ACQ_COST_RAW_COLUMN = "WEIGHTED_TOTAL_GROSS_ACQ_COSTS_RAW"
ACQ_COST_MAGNITUDE_COLUMN = "WEIGHTED_ACQ_COST_MAGNITUDE"
ACQ_COST_RATIO_CHANGE_COLUMN = "ACQ_COST_RATIO_CHANGE_PTS"
ACQ_COST_SPEND_CHANGE_COLUMN = "ACQ_COST_SPEND_CHANGE"
ACQ_GWP_CHANGE_COLUMN = "ACQ_GWP_CHANGE"
HAS_ULR_MATCH_COLUMN = "HAS_ULR_MATCH"
CAN_CLASSIFY_COLUMN = "CAN_CLASSIFY"
CLASSIFICATION_STATUS_COLUMN = "CLASSIFICATION_STATUS"
POCKET_KEY_COLUMNS = [RESERVING_SEGMENT_COLUMN, RISK_CODE_COLUMN]

CATEGORY_REVIEW = "Review"
CATEGORY_OPPORTUNITY = "Opportunity"
CATEGORY_DISCIPLINE = "Discipline"
CATEGORY_GROWTH = "Growth"
CATEGORY_NEUTRAL = "Neutral"
CATEGORY_OTHER = "Other"
CATEGORY_ORDER = [
    CATEGORY_REVIEW,
    CATEGORY_OPPORTUNITY,
    CATEGORY_DISCIPLINE,
    CATEGORY_GROWTH,
]
CATEGORY_DISPLAY_ORDER = [*CATEGORY_ORDER, CATEGORY_OTHER]
CATEGORY_SORT = {
    category: index for index, category in enumerate(CATEGORY_DISPLAY_ORDER)
}
CATEGORY_COLORS = {
    CATEGORY_REVIEW: "#e74c3c",
    CATEGORY_OPPORTUNITY: "#8e44ad",
    CATEGORY_DISCIPLINE: "#21a67a",
    CATEGORY_GROWTH: "#2f6fed",
    CATEGORY_OTHER: "#94a3b8",
}

COMBINED_CATEGORY_ORDER = CATEGORY_DISPLAY_ORDER
COMBINED_CATEGORY_COLORS = {
    **CATEGORY_COLORS,
    CATEGORY_NEUTRAL: "#94a3b8",
}
BUBBLE_CHART_CATEGORIES = CATEGORY_DISPLAY_ORDER

# Legacy aliases are retained only so unused old helper functions do not break if
# called from an exploratory notebook. The Streamlit page uses CATEGORY_ORDER.
CATEGORY_PRIORITY_REVIEW = CATEGORY_REVIEW
CATEGORY_POSITIVE_DISCIPLINE = CATEGORY_DISCIPLINE
CATEGORY_CONTROLLED_GROWTH = CATEGORY_GROWTH
POSITIVE_CONTROLLED_GROWTH = CATEGORY_GROWTH
POSITIVE_DISCIPLINE = CATEGORY_DISCIPLINE
POSITIVE_STABLE_MATERIAL = CATEGORY_NEUTRAL
POSITIVE_ORDER = []
POSITIVE_SORT = {}
SEVERITY_ORDER = {}
UNMAPPED_CODES = {"UNMAPPED"}
INVALID_RISK_CODES = {"", "NAN", "NONE", "NULL", "UNKNOWN", "<NA>"}


def render_risk_code_trend_detection_page():
    _apply_page_style()
    _apply_trend_page_style()

    st.title("Premium and Acquisition Cost Analysis")
    st.caption(
        "Compares premium/share movement and acquisition-cost movement with ULR behaviour inside each reserving segment."
    )

    st.sidebar.header("Premium and Acquisition Cost Filters")
    include_unmapped = st.sidebar.checkbox(
        "Include unmapped risk codes",
        value=False,
        key="risk_code_trend_include_unmapped",
        help="Default is mapped risk codes only. Include UNMAPPED only for reconciliation and data-quality context.",
    )

    risk_source, all_scope_period_df = _load_trend_base_analysis(include_unmapped)

    if risk_source.empty:
        st.warning("No usable risk-code trend source rows are available.")
        return

    reserving_segment_options = _reserving_segment_options(risk_source)
    if not reserving_segment_options:
        segment_df = _load_trend_segment_source()
        reserving_segment_options = _reserving_segment_options(segment_df)

    selected_reserving_segment = None
    if reserving_segment_options:
        selected_segment_label = st.sidebar.selectbox(
            "Reserving segment",
            options=[ALL_RESERVING_SEGMENTS, *reserving_segment_options],
            index=0,
            key="risk_code_trend_reserving_segment",
            help="Open the dropdown and type to search the available reserving segments.",
        )
        if selected_segment_label != ALL_RESERVING_SEGMENTS:
            selected_reserving_segment = selected_segment_label

    scope_period_df = _filter_reserving_segment(
        all_scope_period_df,
        selected_reserving_segment,
    )
    if scope_period_df.empty:
        st.warning("No risk-code rows are available for the selected reserving segment.")
        return
    portfolio_period_df = all_scope_period_df

    period_options = _period_options(scope_period_df)
    if not period_options:
        st.warning("No usable accounting periods are available for trend detection.")
        return

    period_labels = dict(period_options)
    selected_period = _render_period_selector(period_options, period_labels)
    lookback_start_period = _render_lookback_selector(
        scope_period_df, selected_period, period_labels
    )

    risk_code_options = _risk_code_options(scope_period_df, selected_period)
    selected_risk_codes = _render_risk_code_filter(
        risk_code_options,
        selected_reserving_segment,
    )

    ulr_view_options = list(TREND_ULR_VIEW_OPTIONS)
    selected_ulr_view = st.sidebar.selectbox(
        "ULR view",
        options=ulr_view_options,
        index=0,
        key="risk_code_trend_ulr_view",
    )
    selected_ulr_config = TREND_ULR_VIEW_OPTIONS[selected_ulr_view]
    selected_ulr_column = selected_ulr_config["ulr_column"]
    selected_premium_column = selected_ulr_config["premium_column"]
    selected_ulr_columns = [selected_ulr_column]
    missing_selected_columns = [
        col
        for col in [selected_ulr_column, selected_premium_column]
        if col not in scope_period_df.columns
    ]
    unusable_selected_columns = [
        col
        for col in [selected_ulr_column, selected_premium_column]
        if col in scope_period_df.columns
        and pd.to_numeric(scope_period_df[col], errors="coerce").notna().sum() == 0
    ]
    if missing_selected_columns:
        st.error(
            f"{selected_ulr_view} requires "
            + " and ".join([selected_premium_column, selected_ulr_column])
            + ". Missing column(s): "
            + ", ".join(missing_selected_columns)
            + "."
        )
        return
    if unusable_selected_columns:
        st.error(
            f"{selected_ulr_view} requires usable "
            + " and ".join([selected_premium_column, selected_ulr_column])
            + ". No numeric values are available for: "
            + ", ".join(unusable_selected_columns)
            + "."
        )
        return

    display_filters = _render_display_filter_controls(
        selected_ulr_config["premium_short_label"]
    )
    display_filters["include_other"] = st.sidebar.checkbox(
        "Include Other risk-code pockets",
        value=True,
        key="risk_code_trend_include_other",
        help=(
            "Shows rows that do not fall into Review, Opportunity, Discipline, "
            "or Growth because ULR/share movement is zero or unavailable."
        ),
    )
    display_filters["selected_ulr_label"] = selected_ulr_view
    display_filters["selected_ulr_labels"] = [selected_ulr_view]
    display_filters["selected_premium_column"] = selected_premium_column
    display_filters["selected_premium_label"] = selected_ulr_config["premium_label"]
    display_filters["selected_premium_short_label"] = selected_ulr_config[
        "premium_short_label"
    ]

    acq_display_filters = _render_acq_cost_display_filter_controls("GWP")
    acq_display_filters["include_acq_other"] = st.sidebar.checkbox(
        "Include Other acquisition-cost pockets",
        value=True,
        key="risk_code_trend_include_acq_other",
        help=(
            "Shows acquisition-cost rows that do not fall into Review, Opportunity, "
            "Discipline, or Growth because movement is zero, unavailable, invalid, "
            "unmapped, or non-classifiable."
        ),
    )
    acq_display_filters["selected_ulr_label"] = selected_ulr_view
    acq_display_filters["selected_ulr_labels"] = [selected_ulr_view]
    acq_display_filters["selected_premium_column"] = PREMIUM_COLUMN
    acq_display_filters["selected_premium_label"] = "weighted GWP"
    acq_display_filters["selected_premium_short_label"] = "GWP"

    filtered_scope_df = scope_period_df.copy()
    if selected_risk_codes:
        filtered_scope_df = filtered_scope_df[
            filtered_scope_df[RISK_CODE_COLUMN].isin(selected_risk_codes)
        ].copy()
    trend_df = _trend_result_from_cache(
        include_unmapped,
        selected_reserving_segment,
        selected_period,
        lookback_start_period,
        selected_ulr_column,
        selected_premium_column,
    )
    if selected_risk_codes and not trend_df.empty:
        trend_df = trend_df[trend_df[RISK_CODE_COLUMN].isin(selected_risk_codes)].copy()
    if trend_df.empty:
        st.warning("No risk-code rows have enough baseline and latest data for the selected period range.")
        return

    selected_period_label = period_labels.get(selected_period, selected_period)
    start_period_label = period_labels.get(lookback_start_period, lookback_start_period)
    scope_label = selected_reserving_segment or ALL_RESERVING_SEGMENTS

    acq_source, all_acq_scope_period_df = _load_acq_cost_trend_base_analysis(
        include_unmapped
    )
    acq_scope_period_df = pd.DataFrame()
    filtered_acq_scope_df = pd.DataFrame()
    acq_trend_df = pd.DataFrame()
    acq_display_trend_df = pd.DataFrame()
    acq_categorized_df = pd.DataFrame()
    acq_detection_results_df = pd.DataFrame()
    acq_selected_premium_column = PREMIUM_COLUMN
    if not all_acq_scope_period_df.empty:
        acq_scope_period_df = _filter_reserving_segment(
            all_acq_scope_period_df,
            selected_reserving_segment,
        )
        filtered_acq_scope_df = acq_scope_period_df.copy()
        if selected_risk_codes and not filtered_acq_scope_df.empty:
            filtered_acq_scope_df = filtered_acq_scope_df[
                filtered_acq_scope_df[RISK_CODE_COLUMN].isin(selected_risk_codes)
            ].copy()
        if not acq_scope_period_df.empty:
            acq_selected_premium_column = _acq_cost_premium_basis_column(
                acq_scope_period_df
            )
            acq_required_columns = [
                selected_ulr_column,
                acq_selected_premium_column,
            ]
            acq_required_columns = [
                col for col in acq_required_columns if col is not None
            ]
            acq_missing_selected_columns = [
                col
                for col in acq_required_columns
                if col not in acq_scope_period_df.columns
            ]
            acq_unusable_selected_columns = [
                col
                for col in acq_required_columns
                if col in acq_scope_period_df.columns
                and pd.to_numeric(acq_scope_period_df[col], errors="coerce")
                .notna()
                .sum()
                == 0
            ]
            if acq_selected_premium_column is None:
                acq_missing_selected_columns.append(ACQ_WEIGHTED_GWP_COLUMN)
            if acq_missing_selected_columns or acq_unusable_selected_columns:
                st.warning(
                    f"{selected_ulr_view} acquisition-cost movement requires usable "
                    + " and ".join(acq_required_columns or [selected_ulr_column])
                    + ". Missing or empty column(s): "
                    + ", ".join(
                        acq_missing_selected_columns + acq_unusable_selected_columns
                    )
                    + "."
                )
            else:
                acq_trend_df = _acq_trend_result_from_cache(
                    include_unmapped,
                    selected_reserving_segment,
                    selected_period,
                    lookback_start_period,
                    selected_ulr_column,
                    acq_selected_premium_column,
                )
            if selected_risk_codes and not acq_trend_df.empty:
                acq_trend_df = acq_trend_df[
                    acq_trend_df[RISK_CODE_COLUMN].isin(selected_risk_codes)
                ].copy()

    latest_scope = _period_or_latest_before(scope_period_df, selected_period)
    display_filters["selected_scope_current_gwp"] = (
        latest_scope[selected_premium_column].sum()
        if not latest_scope.empty and selected_premium_column in latest_scope.columns
        else 0.0
    )
    display_trend_df = _apply_display_filters(trend_df, display_filters)
    categorized_df = _categorized_trends(display_trend_df)

    latest_acq_scope = _period_or_latest_before(filtered_acq_scope_df, selected_period)
    acq_display_filters["selected_scope_current_acq_spend"] = (
        latest_acq_scope[ACQ_COST_SPEND_COLUMN].sum()
        if not latest_acq_scope.empty and ACQ_COST_SPEND_COLUMN in latest_acq_scope.columns
        else 0.0
    )
    acq_display_filters["selected_scope_current_acq_gwp"] = (
        latest_acq_scope[ACQ_WEIGHTED_GWP_COLUMN].sum()
        if not latest_acq_scope.empty and ACQ_WEIGHTED_GWP_COLUMN in latest_acq_scope.columns
        else 0.0
    )
    acq_display_trend_df = _apply_acq_cost_display_filters(
        acq_trend_df,
        acq_display_filters,
    )
    acq_categorized_df = _categorized_acq_cost_trends(acq_display_trend_df)
    acq_detection_results_df = _combined_acq_cost_detection_results(
        acq_display_trend_df,
        acq_display_filters,
    )

    _render_header_kpis(
        scope_period_df,
        portfolio_period_df,
        display_trend_df,
        categorized_df,
        selected_period,
        display_filters,
        acq_scope_period_df=filtered_acq_scope_df,
        acq_categorized_df=acq_categorized_df,
    )

    st.subheader("Premium Movement Summary")
    st.caption(
        "Premium / Share movement. This table remains premium/share only and uses ULR movement against risk-code share movement inside each reserving segment."
    )
    detection_results_df = _combined_detection_results(
        display_trend_df,
        display_filters,
    )
    premium_visible_df, premium_selected_index = _render_detection_summary(
        detection_results_df,
        display_filters,
        start_period_label,
        selected_period_label,
    )
    _render_premium_movement_history(
        scope_period_df,
        premium_visible_df,
        premium_selected_index,
        selected_reserving_segment,
        selected_risk_codes,
        selected_period,
        lookback_start_period,
        selected_ulr_column,
        selected_ulr_view,
        selected_premium_column,
    )

    st.subheader("Acquisition Cost Movement Summary")
    st.caption(
        f"Acquisition Cost movement. This separate table uses {ACQ_COST_RISK_CODE_ULR_DATASET} and does not mix premium/share columns with acquisition-cost movement columns."
    )
    acq_visible_df, acq_selected_index = _render_acq_cost_movement_summary(
        acq_detection_results_df,
        acq_display_filters,
        start_period_label,
        selected_period_label,
        source_available=not acq_source.empty,
    )
    _render_acq_cost_movement_history(
        acq_scope_period_df,
        acq_visible_df,
        acq_selected_index,
        selected_reserving_segment,
        selected_risk_codes,
        selected_period,
        lookback_start_period,
        selected_ulr_column,
        selected_ulr_view,
    )


@st.cache_data(show_spinner=False, ttl=600)
def _load_trend_risk_source(include_unmapped):
    return prepare_trend_risk_code_data(
        load_dataiku_dataset(RISK_CODE_DATASET),
        include_unmapped=include_unmapped,
        dataset_label=RISK_CODE_DATASET,
    )


@st.cache_data(show_spinner=False, ttl=600)
def _load_trend_base_analysis(include_unmapped):
    risk_source = _load_trend_risk_source(include_unmapped)
    if risk_source.empty:
        return risk_source, pd.DataFrame()
    scope_period_df, _ = _aggregate_scope_period_risk(
        risk_source,
        portfolio_source=risk_source,
    )
    return risk_source, scope_period_df


@st.cache_data(show_spinner=False, ttl=600)
def _load_acq_cost_trend_source(include_unmapped):
    return prepare_acq_cost_trend_data(
        load_dataiku_dataset(ACQ_COST_RISK_CODE_ULR_DATASET),
        include_unmapped=include_unmapped,
        dataset_label=ACQ_COST_RISK_CODE_ULR_DATASET,
    )


@st.cache_data(show_spinner=False, ttl=600)
def _load_acq_cost_trend_base_analysis(include_unmapped):
    acq_source = _load_acq_cost_trend_source(include_unmapped)
    if acq_source.empty:
        return acq_source, pd.DataFrame()
    return acq_source, _aggregate_acq_cost_scope_period_risk(acq_source)


@st.cache_data(show_spinner=False, ttl=600)
def _load_trend_broker_source():
    return _normalise_prepared_ulrs(
        prepare_broker_risk_code_data(load_dataiku_dataset(BROKER_RISK_CODE_DATASET))
    )


@st.cache_data(show_spinner=False, ttl=600)
def _load_trend_segment_source():
    return _normalise_prepared_ulrs(
        prepare_segment_risk_code_data(
            load_dataiku_dataset(RESERVING_SEGMENT_RISK_CODE_DATASET)
        )
    )


def _trend_result_from_cache(
    include_unmapped,
    selected_reserving_segment,
    selected_period,
    lookback_start_period,
    selected_ulr_column,
    selected_premium_column,
):
    return _cached_build_risk_code_trend_detection(
        include_unmapped,
        selected_reserving_segment or "",
        selected_period,
        lookback_start_period,
        selected_ulr_column,
        selected_premium_column,
    )


def _acq_trend_result_from_cache(
    include_unmapped,
    selected_reserving_segment,
    selected_period,
    lookback_start_period,
    selected_ulr_column,
    selected_premium_column,
):
    return _cached_build_acq_cost_trend_detection(
        include_unmapped,
        selected_reserving_segment or "",
        selected_period,
        lookback_start_period,
        selected_ulr_column,
        selected_premium_column,
    )


@st.cache_data(show_spinner=False, ttl=600)
def _cached_build_risk_code_trend_detection(
    include_unmapped,
    selected_reserving_segment,
    selected_period,
    lookback_start_period,
    selected_ulr_column,
    selected_premium_column,
):
    _, all_scope_period_df = _load_trend_base_analysis(include_unmapped)
    scope_period_df = _filter_reserving_segment(
        all_scope_period_df,
        selected_reserving_segment or None,
    )
    return build_risk_code_trend_detection(
        scope_period_df,
        selected_period=selected_period,
        lookback_start_period=lookback_start_period,
        selected_ulr_column=selected_ulr_column,
        selected_premium_column=selected_premium_column,
        thresholds={},
    )


@st.cache_data(show_spinner=False, ttl=600)
def _cached_build_acq_cost_trend_detection(
    include_unmapped,
    selected_reserving_segment,
    selected_period,
    lookback_start_period,
    selected_ulr_column,
    selected_premium_column,
):
    _, all_scope_period_df = _load_acq_cost_trend_base_analysis(include_unmapped)
    scope_period_df = _filter_reserving_segment(
        all_scope_period_df,
        selected_reserving_segment or None,
    )
    return build_acq_cost_trend_detection(
        scope_period_df,
        selected_period=selected_period,
        lookback_start_period=lookback_start_period,
        selected_ulr_column=selected_ulr_column,
        selected_premium_column=selected_premium_column,
    )


def _include_other_bucket(filters):
    return bool(filters.get("include_other", False)) if filters else False


def _include_acq_other_bucket(filters):
    return bool(filters.get("include_acq_other", False)) if filters else False


def _visible_category_order(filters):
    if _include_other_bucket(filters):
        return CATEGORY_DISPLAY_ORDER
    return CATEGORY_ORDER


def _visible_acq_category_order(filters):
    if _include_acq_other_bucket(filters):
        return CATEGORY_DISPLAY_ORDER
    return CATEGORY_ORDER


def _internal_visible_categories(filters):
    if _include_other_bucket(filters):
        return [*CATEGORY_ORDER, CATEGORY_NEUTRAL]
    return CATEGORY_ORDER


def _internal_visible_acq_categories(filters):
    if _include_acq_other_bucket(filters):
        return [*CATEGORY_ORDER, CATEGORY_NEUTRAL]
    return CATEGORY_ORDER


def prepare_trend_risk_code_data(df, include_unmapped=False, dataset_label="risk-code dataset"):
    if df is None or df.empty:
        return pd.DataFrame()

    cleaned = _uppercase_columns(df)
    cleaned = _standardise_risk_code_column(cleaned)
    cleaned = clean_accounting_period(cleaned)

    premium_source = _premium_source_column(cleaned)
    if not premium_source:
        return pd.DataFrame()
    if premium_source != PREMIUM_COLUMN:
        cleaned[PREMIUM_COLUMN] = cleaned[premium_source]

    _standardise_ulr_columns(cleaned)
    numeric_cols = [
        *_trend_premium_columns(),
        POLICY_COUNT_COLUMN,
        ROW_COUNT_COLUMN,
    ] + _trend_ulr_columns()
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for count_col in [POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        if count_col not in cleaned.columns:
            cleaned[count_col] = 0
        cleaned[count_col] = cleaned[count_col].fillna(0)

    required = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        PREMIUM_COLUMN,
    ]
    missing = [col for col in required if col not in cleaned.columns]
    if missing:
        st.warning(f"{dataset_label} is missing required column(s): " + ", ".join(missing))
        return pd.DataFrame()

    cleaned = cleaned.dropna(subset=required)
    cleaned[RISK_CODE_COLUMN] = (
        cleaned[RISK_CODE_COLUMN].astype("string").str.strip().str.upper()
    )
    cleaned = cleaned[
        ~_invalid_risk_code_mask(cleaned[RISK_CODE_COLUMN], include_unmapped)
    ].copy()
    for premium_col in _trend_premium_columns():
        if premium_col not in cleaned.columns:
            cleaned[premium_col] = np.nan

    cleaned = cleaned[pd.to_numeric(cleaned[PREMIUM_COLUMN], errors="coerce") > 0].copy()
    if cleaned.empty:
        return cleaned

    _normalise_reserving_segment_column(cleaned)
    for col in _trend_ulr_columns():
        if col in cleaned.columns:
            cleaned[col] = _normalise_ulr_series(cleaned[col])
        else:
            cleaned[col] = np.nan
    return cleaned


def prepare_acq_cost_trend_data(
    df,
    include_unmapped=False,
    dataset_label=ACQ_COST_RISK_CODE_ULR_DATASET,
):
    if df is None or df.empty:
        return pd.DataFrame()

    cleaned = _uppercase_columns(df)
    cleaned = _standardise_risk_code_column(cleaned)
    cleaned = clean_accounting_period(cleaned)
    _standardise_ulr_columns(cleaned)

    required = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        ACQ_WEIGHTED_GWP_COLUMN,
        ACQ_COST_SPEND_COLUMN,
        ACQ_COST_RATIO_COLUMN,
        CAN_CLASSIFY_COLUMN,
    ]
    missing = [col for col in required if col not in cleaned.columns]
    if missing:
        st.warning(f"{dataset_label} is missing required column(s): " + ", ".join(missing))
        return pd.DataFrame()

    numeric_cols = [
        ACQ_WEIGHTED_GWP_COLUMN,
        *_acq_cost_ulr_weight_columns(),
        PREMIUM_COLUMN,
        *_trend_premium_columns(),
        ACQ_COST_SPEND_COLUMN,
        ACQ_COST_RATIO_COLUMN,
        ACQ_COST_RAW_COLUMN,
        ACQ_COST_MAGNITUDE_COLUMN,
        "ACQ_POLICY_COUNT",
        "ULR_POLICY_COUNT",
        "ACQ_ROW_COUNT",
        "ULR_ROW_COUNT",
        "MAPPED_POLICY_COUNT",
        "UNMAPPED_POLICY_COUNT",
        "POSITIVE_ACQ_COST_ROW_COUNT",
        "NEGATIVE_ACQ_COST_ROW_COUNT",
        "ZERO_ACQ_COST_ROW_COUNT",
    ] + _trend_ulr_columns()
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if PREMIUM_COLUMN not in cleaned.columns:
        cleaned[PREMIUM_COLUMN] = cleaned[ACQ_WEIGHTED_GWP_COLUMN]

    for flag_col in [HAS_ULR_MATCH_COLUMN, CAN_CLASSIFY_COLUMN]:
        if flag_col in cleaned.columns:
            cleaned[flag_col] = _normalise_binary_flag_series(cleaned[flag_col])
        else:
            cleaned[flag_col] = 0

    if CLASSIFICATION_STATUS_COLUMN not in cleaned.columns:
        cleaned[CLASSIFICATION_STATUS_COLUMN] = "N/A"

    cleaned = cleaned.dropna(
        subset=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            RESERVING_SEGMENT_COLUMN,
            RISK_CODE_COLUMN,
        ]
    )
    cleaned[RISK_CODE_COLUMN] = (
        cleaned[RISK_CODE_COLUMN].astype("string").str.strip().str.upper()
    )
    cleaned = cleaned[
        ~_invalid_risk_code_mask(cleaned[RISK_CODE_COLUMN], include_unmapped)
    ].copy()
    if cleaned.empty:
        return cleaned

    _normalise_reserving_segment_column(cleaned)
    for col in _trend_ulr_columns():
        if col in cleaned.columns:
            cleaned[col] = _normalise_ulr_series(cleaned[col])
        else:
            cleaned[col] = np.nan
    for col in [
        ACQ_WEIGHTED_GWP_COLUMN,
        *_acq_cost_ulr_weight_columns(),
        PREMIUM_COLUMN,
        *_trend_premium_columns(),
        ACQ_COST_SPEND_COLUMN,
        ACQ_COST_RATIO_COLUMN,
    ]:
        if col not in cleaned.columns:
            cleaned[col] = np.nan
    return cleaned


def _normalise_binary_flag_series(series):
    numeric = pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip().str.upper()
    mapped = text.map(
        {
            "TRUE": 1,
            "T": 1,
            "YES": 1,
            "Y": 1,
            "1": 1,
            "FALSE": 0,
            "F": 0,
            "NO": 0,
            "N": 0,
            "0": 0,
        }
    )
    return numeric.fillna(mapped).fillna(0).astype(float)


def build_risk_code_trend_detection(
    scope_period_df,
    selected_period,
    lookback_start_period,
    selected_ulr_column,
    selected_premium_column,
    thresholds,
):
    if scope_period_df.empty:
        return pd.DataFrame()

    date_lookup = _period_date_lookup(scope_period_df)
    selected_date = date_lookup.get(selected_period)
    start_date = date_lookup.get(lookback_start_period)
    if selected_date is None or start_date is None:
        return pd.DataFrame()

    source = scope_period_df[
        (scope_period_df[PERIOD_DATE_COLUMN] >= start_date)
        & (scope_period_df[PERIOD_DATE_COLUMN] <= selected_date)
    ].copy()
    if source.empty:
        return pd.DataFrame()

    ordered = source.sort_values(
        POCKET_KEY_COLUMNS + [PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN]
    )
    baseline_df = ordered.groupby(POCKET_KEY_COLUMNS, dropna=False, as_index=False).first()
    latest_df = ordered.groupby(POCKET_KEY_COLUMNS, dropna=False, as_index=False).last()
    paired = baseline_df.merge(
        latest_df,
        on=POCKET_KEY_COLUMNS,
        how="inner",
        suffixes=("_BASELINE", "_LATEST"),
    )
    if paired.empty:
        return pd.DataFrame()

    baseline_premium = _paired_numeric_column(paired, selected_premium_column, "BASELINE")
    latest_premium = _paired_numeric_column(paired, selected_premium_column, "LATEST")
    baseline_share_col = _segment_share_column(selected_premium_column)
    latest_share_col = _segment_share_column(selected_premium_column)
    baseline_portfolio_share_col = _portfolio_share_column(selected_premium_column)
    latest_portfolio_share_col = _portfolio_share_column(selected_premium_column)

    trend_df = pd.DataFrame(
        {
            RESERVING_SEGMENT_COLUMN: paired[RESERVING_SEGMENT_COLUMN],
            RISK_CODE_COLUMN: paired[RISK_CODE_COLUMN],
            RESERVING_SEGMENT_DISPLAY_COLUMN: paired.get(
                f"{RESERVING_SEGMENT_DISPLAY_COLUMN}_LATEST",
                paired[RESERVING_SEGMENT_COLUMN],
            ),
            "BASELINE_PERIOD": paired[f"{PERIOD_STR_COLUMN}_BASELINE"],
            "BASELINE_PERIOD_LABEL": paired[f"{PERIOD_LABEL_COLUMN}_BASELINE"],
            "LATEST_PERIOD": paired[f"{PERIOD_STR_COLUMN}_LATEST"],
            "LATEST_PERIOD_LABEL": paired[f"{PERIOD_LABEL_COLUMN}_LATEST"],
            "BASELINE_GWP": baseline_premium,
            "LATEST_GWP": latest_premium,
            "BASELINE_SEGMENT_SHARE": pd.to_numeric(
                paired.get(
                    f"{baseline_share_col}_BASELINE",
                    pd.Series(np.nan, index=paired.index),
                ),
                errors="coerce",
            ),
            "LATEST_SEGMENT_SHARE": pd.to_numeric(
                paired.get(
                    f"{latest_share_col}_LATEST",
                    pd.Series(np.nan, index=paired.index),
                ),
                errors="coerce",
            ),
            "BASELINE_PORTFOLIO_SHARE": pd.to_numeric(
                paired.get(
                    f"{baseline_portfolio_share_col}_BASELINE",
                    pd.Series(np.nan, index=paired.index),
                ),
                errors="coerce",
            ),
            "LATEST_PORTFOLIO_SHARE": pd.to_numeric(
                paired.get(
                    f"{latest_portfolio_share_col}_LATEST",
                    pd.Series(np.nan, index=paired.index),
                ),
                errors="coerce",
            ),
        }
    )
    trend_df[RISK_CODE_POCKET_COLUMN] = [
        _format_pocket_label(segment, risk_code)
        for segment, risk_code in zip(
            trend_df[RESERVING_SEGMENT_COLUMN],
            trend_df[RISK_CODE_COLUMN],
        )
    ]
    trend_df["GWP_CHANGE"] = trend_df["LATEST_GWP"] - trend_df["BASELINE_GWP"]
    trend_df["GWP_GROWTH_PCT"] = np.where(
        trend_df["BASELINE_GWP"] > 0,
        trend_df["GWP_CHANGE"] / trend_df["BASELINE_GWP"],
        np.nan,
    )
    trend_df[SEGMENT_SHARE_CHANGE_COLUMN] = (
        trend_df["LATEST_SEGMENT_SHARE"] - trend_df["BASELINE_SEGMENT_SHARE"]
    )
    trend_df[PORTFOLIO_SHARE_CHANGE_COLUMN] = (
        trend_df["LATEST_PORTFOLIO_SHARE"] - trend_df["BASELINE_PORTFOLIO_SHARE"]
    )
    trend_df["BASELINE_SHARE"] = trend_df["BASELINE_SEGMENT_SHARE"]
    trend_df["LATEST_SHARE"] = trend_df["LATEST_SEGMENT_SHARE"]
    trend_df["SHARE_CHANGE_PTS"] = trend_df[SEGMENT_SHARE_CHANGE_COLUMN]
    trend_df["PREMIUM_BASIS_COLUMN"] = selected_premium_column
    trend_df["PREMIUM_BASIS_LABEL"] = _premium_basis_label(selected_premium_column)
    trend_df["PREMIUM_BASIS_SHORT_LABEL"] = _premium_basis_short_label(
        selected_premium_column
    )

    trigger_df = _select_trigger_ulr_frame(paired, selected_ulr_column)
    if trigger_df.empty:
        return pd.DataFrame()
    trend_df = pd.concat([trend_df, trigger_df], axis=1)
    trend_df = trend_df[trend_df["TRIGGER_ULR_CHANGE_PTS"].notna()].copy()
    if trend_df.empty:
        return pd.DataFrame()

    baseline_col = f"{selected_ulr_column}_BASELINE"
    latest_col = f"{selected_ulr_column}_LATEST"
    trend_df[f"BASELINE_{selected_ulr_column}"] = (
        paired[baseline_col] if baseline_col in paired.columns else np.nan
    )
    trend_df[f"LATEST_{selected_ulr_column}"] = (
        paired[latest_col] if latest_col in paired.columns else np.nan
    )
    trend_df[f"{selected_ulr_column}_CHANGE_PTS"] = trend_df[
        "TRIGGER_ULR_CHANGE_PTS"
    ]

    trend_df["DETECTION_CATEGORY"] = _detection_category_frame(trend_df)
    trend_df["TREND_SCORE"] = _trend_score_frame(trend_df)
    trend_df["COMBINED_CATEGORY"] = _combined_category_series(trend_df)
    trend_df["COMPUTED_REASON"] = trend_df.apply(
        lambda row: _computed_reason(row, thresholds),
        axis=1,
    )
    return _sort_trend_rows(trend_df)


def build_acq_cost_trend_detection(
    scope_period_df,
    selected_period,
    lookback_start_period,
    selected_ulr_column,
    selected_premium_column,
):
    if scope_period_df.empty:
        return pd.DataFrame()

    date_lookup = _period_date_lookup(scope_period_df)
    selected_date = date_lookup.get(selected_period)
    start_date = date_lookup.get(lookback_start_period)
    if selected_date is None or start_date is None:
        return pd.DataFrame()

    source = scope_period_df[
        (scope_period_df[PERIOD_DATE_COLUMN] >= start_date)
        & (scope_period_df[PERIOD_DATE_COLUMN] <= selected_date)
    ].copy()
    if source.empty:
        return pd.DataFrame()

    ordered = source.sort_values(
        POCKET_KEY_COLUMNS + [PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN]
    )
    baseline_df = ordered.groupby(POCKET_KEY_COLUMNS, dropna=False, as_index=False).first()
    latest_df = ordered.groupby(POCKET_KEY_COLUMNS, dropna=False, as_index=False).last()
    paired = baseline_df.merge(
        latest_df,
        on=POCKET_KEY_COLUMNS,
        how="inner",
        suffixes=("_BASELINE", "_LATEST"),
    )
    if paired.empty:
        return pd.DataFrame()

    baseline_spend = _paired_numeric_column(paired, ACQ_COST_SPEND_COLUMN, "BASELINE")
    latest_spend = _paired_numeric_column(paired, ACQ_COST_SPEND_COLUMN, "LATEST")
    basis_premium_column = (
        selected_premium_column
        if _column_has_numeric_values(scope_period_df, selected_premium_column)
        else _acq_cost_premium_basis_column(scope_period_df)
    )
    if basis_premium_column is None:
        basis_premium_column = ACQ_WEIGHTED_GWP_COLUMN
    baseline_gwp = _paired_numeric_column(paired, basis_premium_column, "BASELINE")
    latest_gwp = _paired_numeric_column(paired, basis_premium_column, "LATEST")
    baseline_ratio = _paired_numeric_column(paired, ACQ_COST_RATIO_COLUMN, "BASELINE")
    latest_ratio = _paired_numeric_column(paired, ACQ_COST_RATIO_COLUMN, "LATEST")

    trend_df = pd.DataFrame(
        {
            RESERVING_SEGMENT_COLUMN: paired[RESERVING_SEGMENT_COLUMN],
            RISK_CODE_COLUMN: paired[RISK_CODE_COLUMN],
            RESERVING_SEGMENT_DISPLAY_COLUMN: paired.get(
                f"{RESERVING_SEGMENT_DISPLAY_COLUMN}_LATEST",
                paired[RESERVING_SEGMENT_COLUMN],
            ),
            RISK_CODE_POCKET_COLUMN: [
                _format_pocket_label(segment, risk_code)
                for segment, risk_code in zip(
                    paired[RESERVING_SEGMENT_COLUMN],
                    paired[RISK_CODE_COLUMN],
                )
            ],
            "BASELINE_PERIOD": paired[f"{PERIOD_STR_COLUMN}_BASELINE"],
            "BASELINE_PERIOD_LABEL": paired[f"{PERIOD_LABEL_COLUMN}_BASELINE"],
            "LATEST_PERIOD": paired[f"{PERIOD_STR_COLUMN}_LATEST"],
            "LATEST_PERIOD_LABEL": paired[f"{PERIOD_LABEL_COLUMN}_LATEST"],
            "BASELINE_ACQ_COST_SPEND": baseline_spend,
            "LATEST_ACQ_COST_SPEND": latest_spend,
            "BASELINE_ACQ_COST_RATIO": baseline_ratio,
            "LATEST_ACQ_COST_RATIO": latest_ratio,
            "BASELINE_ACQ_WEIGHTED_GWP": baseline_gwp,
            "LATEST_ACQ_WEIGHTED_GWP": latest_gwp,
            "BASELINE_ULR_WEIGHTED_GWP": _paired_numeric_column(
                paired, ULR_WEIGHTED_GWP_COLUMN, "BASELINE"
            ),
            "LATEST_ULR_WEIGHTED_GWP": _paired_numeric_column(
                paired, ULR_WEIGHTED_GWP_COLUMN, "LATEST"
            ),
            "BASELINE_CAN_CLASSIFY": _paired_numeric_column(
                paired, CAN_CLASSIFY_COLUMN, "BASELINE"
            ).fillna(0),
            "LATEST_CAN_CLASSIFY": _paired_numeric_column(
                paired, CAN_CLASSIFY_COLUMN, "LATEST"
            ).fillna(0),
            "CLASSIFICATION_STATUS": paired.get(
                f"{CLASSIFICATION_STATUS_COLUMN}_LATEST",
                pd.Series("N/A", index=paired.index),
            ),
        }
    )
    trend_df[ACQ_COST_RATIO_CHANGE_COLUMN] = latest_ratio - baseline_ratio
    trend_df[ACQ_COST_SPEND_CHANGE_COLUMN] = latest_spend - baseline_spend
    trend_df[ACQ_GWP_CHANGE_COLUMN] = latest_gwp - baseline_gwp
    trend_df["BASELINE_GWP"] = baseline_gwp
    trend_df["LATEST_GWP"] = latest_gwp
    trend_df["GWP_CHANGE"] = trend_df[ACQ_GWP_CHANGE_COLUMN]
    trend_df["PREMIUM_BASIS_COLUMN"] = basis_premium_column
    trend_df["PREMIUM_BASIS_LABEL"] = "weighted GWP"
    trend_df["PREMIUM_BASIS_SHORT_LABEL"] = "GWP"
    trend_df["GWP_GROWTH_PCT"] = np.where(
        baseline_gwp > 0,
        trend_df[ACQ_GWP_CHANGE_COLUMN] / baseline_gwp,
        np.nan,
    )

    trigger_df = _select_trigger_ulr_frame(paired, selected_ulr_column)
    if trigger_df.empty:
        trigger_df = pd.DataFrame(
            {
                "TRIGGER_ULR_COLUMN": None,
                "TRIGGER_ULR_TYPE": None,
                "BASELINE_ULR": np.nan,
                "TRIGGER_BASELINE_ULR": np.nan,
                "TRIGGER_LATEST_ULR": np.nan,
                "TRIGGER_ULR_CHANGE_PTS": np.nan,
            },
            index=paired.index,
        )
    trend_df = pd.concat([trend_df, trigger_df], axis=1)

    baseline_col = f"{selected_ulr_column}_BASELINE"
    latest_col = f"{selected_ulr_column}_LATEST"
    trend_df[f"BASELINE_{selected_ulr_column}"] = (
        paired[baseline_col] if baseline_col in paired.columns else np.nan
    )
    trend_df[f"LATEST_{selected_ulr_column}"] = (
        paired[latest_col] if latest_col in paired.columns else np.nan
    )
    trend_df[f"{selected_ulr_column}_CHANGE_PTS"] = trend_df[
        "TRIGGER_ULR_CHANGE_PTS"
    ]

    trend_df["DETECTION_CATEGORY"] = _acq_cost_detection_category_frame(trend_df)
    trend_df["TREND_SCORE"] = _acq_cost_trend_score_frame(trend_df)
    trend_df["COMBINED_CATEGORY"] = _combined_category_series(trend_df)
    trend_df["COMPUTED_REASON"] = trend_df.apply(
        _computed_acq_cost_reason,
        axis=1,
    )
    return _sort_acq_cost_trend_rows(trend_df)


def _paired_numeric_column(paired, column, suffix):
    paired_col = f"{column}_{suffix}"
    if paired_col not in paired.columns:
        return pd.Series(np.nan, index=paired.index)
    return pd.to_numeric(paired[paired_col], errors="coerce")


def _acq_cost_detection_category_frame(df):
    ulr_change = pd.to_numeric(df["TRIGGER_ULR_CHANGE_PTS"], errors="coerce")
    ratio_change = pd.to_numeric(df[ACQ_COST_RATIO_CHANGE_COLUMN], errors="coerce")
    risk_codes = df[RISK_CODE_COLUMN].astype("string").str.strip().str.upper()
    can_classify = (
        pd.to_numeric(df.get("BASELINE_CAN_CLASSIFY"), errors="coerce").fillna(0).eq(1)
        & pd.to_numeric(df.get("LATEST_CAN_CLASSIFY"), errors="coerce").fillna(0).eq(1)
        & ulr_change.notna()
        & ratio_change.notna()
        & ~risk_codes.isin(UNMAPPED_CODES | INVALID_RISK_CODES)
    )
    categories = np.select(
        [
            can_classify & ulr_change.gt(0) & ratio_change.gt(0),
            can_classify & ulr_change.lt(0) & ratio_change.lt(0),
            can_classify & ulr_change.gt(0) & ratio_change.lt(0),
            can_classify & ulr_change.lt(0) & ratio_change.gt(0),
        ],
        [
            CATEGORY_REVIEW,
            CATEGORY_OPPORTUNITY,
            CATEGORY_DISCIPLINE,
            CATEGORY_GROWTH,
        ],
        default=CATEGORY_NEUTRAL,
    )
    return categories


def _acq_cost_trend_score_frame(df):
    ulr_change = pd.to_numeric(df["TRIGGER_ULR_CHANGE_PTS"], errors="coerce").abs()
    ratio_change = pd.to_numeric(df[ACQ_COST_RATIO_CHANGE_COLUMN], errors="coerce").abs()
    latest_spend = pd.to_numeric(df["LATEST_ACQ_COST_SPEND"], errors="coerce").fillna(0)
    spend_cap = max(float(latest_spend.quantile(0.95)) if not latest_spend.empty else 0.0, 1.0)
    ulr_norm = np.clip(ulr_change / 0.25, 0, 1)
    ratio_norm = np.clip(ratio_change / 0.02, 0, 1)
    spend_norm = np.clip(latest_spend / spend_cap, 0, 1)
    return (
        0.45 * ulr_norm.fillna(0)
        + 0.35 * ratio_norm.fillna(0)
        + 0.20 * spend_norm.fillna(0)
    ) * 100


def _computed_acq_cost_reason(row):
    code = row.get(RISK_CODE_POCKET_COLUMN, row.get(RISK_CODE_COLUMN, "Risk code"))
    category = row.get("DETECTION_CATEGORY")
    display_category = _display_category(category)
    premium_label = row.get("PREMIUM_BASIS_LABEL", "weighted GWP")
    if category in CATEGORY_ORDER:
        ulr_direction, ratio_direction = _acq_movement_reason_words(category)
        return (
            f"{code} is {display_category} because {row.get('TRIGGER_ULR_TYPE', 'selected ULR')} "
            f"{ulr_direction} from {format_ulr(row.get('BASELINE_ULR'))} to "
            f"{format_ulr(row.get('TRIGGER_LATEST_ULR'))} and acquisition-cost ratio "
            f"{ratio_direction} from {_format_pct(row.get('BASELINE_ACQ_COST_RATIO'))} "
            f"to {_format_pct(row.get('LATEST_ACQ_COST_RATIO'))}. Current weighted "
            f"acquisition-cost spend is {format_currency(row.get('LATEST_ACQ_COST_SPEND'))}; "
            f"current {premium_label} is {format_currency(row.get('LATEST_ACQ_WEIGHTED_GWP'))}."
        )
    return (
        f"{code} is Other for acquisition-cost movement because it does not meet one "
        "of the four direction rules, is unmapped or invalid, is non-classifiable, "
        "or has missing ULR/acquisition-cost ratio movement. "
        f"Classification status: {row.get('CLASSIFICATION_STATUS', 'N/A')}."
    )


PORTFOLIO_MAP_HOVER_COLUMNS = [
    RISK_CODE_POCKET_COLUMN,
    RESERVING_SEGMENT_COLUMN,
    RISK_CODE_COLUMN,
    "COMBINED_CATEGORY",
    "TRIGGER_ULR_TYPE",
    "BASELINE_ULR_LABEL",
    "LATEST_ULR_LABEL",
    "ULR_CHANGE_LABEL",
    "BASELINE_SHARE_LABEL",
    "LATEST_SHARE_LABEL",
    "SHARE_CHANGE_LABEL",
    "BASELINE_PORTFOLIO_SHARE_LABEL",
    "LATEST_PORTFOLIO_SHARE_LABEL",
    "BASELINE_GWP_LABEL",
    "LATEST_GWP_LABEL",
    "GWP_CHANGE_LABEL",
    "LATEST_PERIOD_LABEL",
    "PERIOD_RANGE_LABEL",
    "GWP_GROWTH_LABEL",
]

ACQ_COST_MAP_HOVER_COLUMNS = [
    RISK_CODE_POCKET_COLUMN,
    RESERVING_SEGMENT_COLUMN,
    RISK_CODE_COLUMN,
    "COMBINED_CATEGORY",
    "TRIGGER_ULR_TYPE",
    "BASELINE_ULR_LABEL",
    "LATEST_ULR_LABEL",
    "ULR_CHANGE_LABEL",
    "BASELINE_ACQ_COST_RATIO_LABEL",
    "LATEST_ACQ_COST_RATIO_LABEL",
    "ACQ_COST_RATIO_CHANGE_LABEL",
    "BASELINE_ACQ_COST_SPEND_LABEL",
    "LATEST_ACQ_COST_SPEND_LABEL",
    "ACQ_COST_SPEND_CHANGE_LABEL",
    "LATEST_ACQ_WEIGHTED_GWP_LABEL",
    "LATEST_ULR_WEIGHTED_GWP_LABEL",
    "LATEST_PERIOD_LABEL",
    "PERIOD_RANGE_LABEL",
    "CLASSIFICATION_STATUS",
]


def plot_contradiction_map(trend_df, thresholds, scope_label, period_range_label):
    if trend_df.empty:
        return None

    display_df, bubble_sizeref = _prepare_portfolio_map_display_df(
        trend_df,
        period_range_label=period_range_label,
    )
    fig = go.Figure()
    for category in _visible_category_order(thresholds):
        temp = display_df[display_df["COMBINED_CATEGORY"] == category].copy()
        fig.add_trace(
            _portfolio_map_trace(
                temp,
                category,
                bubble_sizeref,
                scope_label=scope_label,
                visible=_portfolio_map_default_trace_visibility(category),
            )
        )

    x_range = _chart_range(
        display_df["ULR_CHANGE_DISPLAY"],
        threshold=0,
    )
    y_range = _chart_range(display_df["SHARE_CHANGE_DISPLAY"], threshold=0)

    _apply_portfolio_map_layout(
        fig,
        x_range,
        y_range,
        thresholds,
        bottom_margin=85,
        include_animation_controls=False,
    )
    return fig


def plot_animated_contradiction_map(
    map_frames,
    thresholds,
    scope_label,
    fallback_period_range_label,
):
    if not map_frames:
        return None

    prepared_frames = []
    all_display_frames = []
    all_latest_gwp = []
    for frame in map_frames:
        frame_df = frame["map_df"].copy()
        if not frame_df.empty:
            all_latest_gwp.append(pd.to_numeric(frame_df["LATEST_GWP"], errors="coerce"))
    visual_gwp_cap = _portfolio_map_visual_gwp_cap(
        pd.concat(all_latest_gwp, ignore_index=True) if all_latest_gwp else pd.Series(dtype=float)
    )
    for frame in map_frames:
        display_df, bubble_sizeref = _prepare_portfolio_map_display_df(
            frame["map_df"],
            period_range_label=frame.get("period_range_label", fallback_period_range_label),
            visual_gwp_cap=visual_gwp_cap,
        )
        prepared_frames.append({**frame, "display_df": display_df, "bubble_sizeref": bubble_sizeref})
        if not display_df.empty:
            all_display_frames.append(display_df)

    if not all_display_frames:
        return None

    all_display_df = pd.concat(all_display_frames, ignore_index=True)
    x_range = _chart_range(
        all_display_df["ULR_CHANGE_DISPLAY"],
        threshold=0,
    )
    y_range = _chart_range(all_display_df["SHARE_CHANGE_DISPLAY"], threshold=0)

    initial_index = len(prepared_frames) - 1
    initial_frame = prepared_frames[initial_index]
    fig = go.Figure()
    for category in _visible_category_order(thresholds):
        temp = _portfolio_map_category_frame(initial_frame["display_df"], category)
        fig.add_trace(
            _portfolio_map_trace(
                temp,
                category,
                initial_frame["bubble_sizeref"],
                scope_label=scope_label,
                visible=_portfolio_map_default_trace_visibility(category),
            )
        )

    plotly_frames = []
    frame_ids = []
    slider_steps = []
    for frame in prepared_frames:
        frame_id = frame["period"]
        frame_ids.append(frame_id)
        plotly_frames.append(
            go.Frame(
                name=frame_id,
                data=[
                    _portfolio_map_trace(
                        _portfolio_map_category_frame(frame["display_df"], category),
                        category,
                        frame["bubble_sizeref"],
                        scope_label=scope_label,
                        include_visible=False,
                    )
                    for category in _visible_category_order(thresholds)
                ],
            )
        )
        slider_steps.append(
            {
                "label": frame["period_slider_label"],
                "method": "animate",
                "args": [
                    [frame_id],
                    {
                        "frame": {"duration": 0, "redraw": True},
                        "mode": "immediate",
                        "transition": {"duration": 0},
                    },
                ],
            }
        )
    fig.frames = plotly_frames

    _apply_portfolio_map_layout(
        fig,
        x_range,
        y_range,
        thresholds,
        bottom_margin=155,
        include_animation_controls=True,
        frame_ids=frame_ids,
        slider_steps=slider_steps,
        active_period_index=initial_index,
    )
    return fig


def _build_portfolio_map_animation_frames(
    include_unmapped,
    selected_reserving_segment,
    lookback_start_period,
    selected_period,
    selected_ulr_columns,
    selected_premium_column,
    thresholds,
    selected_risk_codes=None,
):
    selected_ulr_column = selected_ulr_columns[0] if selected_ulr_columns else None
    trend_frames = _cached_build_portfolio_map_trend_frames(
        include_unmapped,
        selected_reserving_segment or "",
        lookback_start_period,
        selected_period,
        selected_ulr_column,
        selected_premium_column,
    )
    frames = []
    selected_risk_codes = set(selected_risk_codes or [])
    for frame in trend_frames:
        frame_trend_df = frame["trend_df"]
        if selected_risk_codes and not frame_trend_df.empty:
            frame_trend_df = frame_trend_df[
                frame_trend_df[RISK_CODE_COLUMN].isin(selected_risk_codes)
            ].copy()
        frames.append(
            {
                **frame,
                "trend_df": frame_trend_df,
                "map_df": _combined_map_rows(
                    frame_trend_df,
                    filters=thresholds,
                ),
            }
        )
    return frames


@st.cache_data(show_spinner=False, ttl=600)
def _cached_build_portfolio_map_trend_frames(
    include_unmapped,
    selected_reserving_segment,
    lookback_start_period,
    selected_period,
    selected_ulr_column,
    selected_premium_column,
):
    _, all_scope_period_df = _load_trend_base_analysis(include_unmapped)
    filtered_scope_df = _filter_reserving_segment(
        all_scope_period_df,
        selected_reserving_segment or None,
    )
    periods = _portfolio_map_animation_periods(
        filtered_scope_df,
        lookback_start_period,
        selected_period,
    )
    frames = []
    for period_row in periods:
        frame_period = period_row[PERIOD_STR_COLUMN]
        frame_trend_df = build_risk_code_trend_detection(
            filtered_scope_df,
            selected_period=frame_period,
            lookback_start_period=lookback_start_period,
            selected_ulr_column=selected_ulr_column,
            selected_premium_column=selected_premium_column,
            thresholds={},
        )
        start_label = periods[0][PERIOD_LABEL_COLUMN]
        frame_label = period_row[PERIOD_LABEL_COLUMN]
        frames.append(
            {
                "period": frame_period,
                "period_label": frame_label,
                "period_slider_label": pd.to_datetime(
                    period_row[PERIOD_DATE_COLUMN]
                ).strftime("%b %Y"),
                "period_range_label": f"{start_label} to {frame_label}",
                "trend_df": frame_trend_df,
            }
        )
    return frames


def _portfolio_map_animation_periods(df, lookback_start_period, selected_period):
    if df.empty:
        return []
    periods = (
        df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .dropna(subset=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN])
        .drop_duplicates()
        .sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    )
    date_lookup = dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))
    start_date = date_lookup.get(lookback_start_period)
    selected_date = date_lookup.get(selected_period)
    if start_date is None or selected_date is None:
        return []
    periods = periods[
        (periods[PERIOD_DATE_COLUMN] >= start_date)
        & (periods[PERIOD_DATE_COLUMN] <= selected_date)
    ]
    return [row for _, row in periods.iterrows()]


def _prepare_portfolio_map_display_df(
    trend_df,
    period_range_label,
    visual_gwp_cap=None,
):
    if trend_df.empty:
        return pd.DataFrame(), 1.0

    plot_df = trend_df.copy()
    if "COMBINED_CATEGORY" not in plot_df.columns:
        plot_df["COMBINED_CATEGORY"] = _combined_category_series(plot_df)
    plot_df["ULR_CHANGE_DISPLAY"] = plot_df["TRIGGER_ULR_CHANGE_PTS"] * 100
    plot_df["SHARE_CHANGE_DISPLAY"] = (
        plot_df.get(SEGMENT_SHARE_CHANGE_COLUMN, plot_df["SHARE_CHANGE_PTS"]) * 100
    )
    latest_gwp = pd.to_numeric(plot_df["LATEST_GWP"], errors="coerce").fillna(0)
    visual_gwp_cap = _portfolio_map_visual_gwp_cap(latest_gwp, visual_gwp_cap)
    plot_df["BUBBLE_SIZE_VALUE"] = latest_gwp.clip(lower=0, upper=visual_gwp_cap)
    bubble_sizeref = max(2.0 * visual_gwp_cap / (54.0**2), 1.0)
    plot_df["PERIOD_RANGE_LABEL"] = period_range_label
    display_df = _with_display_columns(plot_df)
    for column in PORTFOLIO_MAP_HOVER_COLUMNS:
        if column not in display_df.columns:
            display_df[column] = "N/A"
    return display_df, bubble_sizeref


def _portfolio_map_visual_gwp_cap(latest_gwp, override=None):
    if override is not None:
        return max(float(override), 1.0)
    latest_gwp = pd.to_numeric(latest_gwp, errors="coerce").fillna(0)
    if latest_gwp.empty:
        return 1.0
    if len(latest_gwp) >= 8:
        return max(float(latest_gwp.quantile(0.95)), 1.0)
    return max(float(latest_gwp.quantile(0.95)), float(latest_gwp.max()), 1.0)


def _portfolio_map_category_frame(display_df, category):
    if display_df.empty or "COMBINED_CATEGORY" not in display_df.columns:
        return pd.DataFrame(columns=PORTFOLIO_MAP_HOVER_COLUMNS)
    return display_df[display_df["COMBINED_CATEGORY"] == category].copy()


def _portfolio_map_default_trace_visibility(category):
    return "legendonly" if category == CATEGORY_OTHER else True


def _portfolio_map_trace(
    temp,
    category,
    bubble_sizeref,
    scope_label,
    visible=None,
    include_visible=True,
):
    trace_kwargs = {}
    if include_visible and visible is not None:
        trace_kwargs["visible"] = visible
    if temp.empty:
        x_values = []
        y_values = []
        size_values = []
        customdata = []
    else:
        x_values = temp["ULR_CHANGE_DISPLAY"]
        y_values = temp["SHARE_CHANGE_DISPLAY"]
        size_values = temp["BUBBLE_SIZE_VALUE"]
        customdata = temp[PORTFOLIO_MAP_HOVER_COLUMNS].to_numpy()
    return go.Scatter(
        x=x_values,
        y=y_values,
        mode="markers",
        name=_display_category(category),
        cliponaxis=False,
        marker=dict(
            size=size_values,
            sizemode="area",
            sizeref=bubble_sizeref,
            sizemin=7,
            color=COMBINED_CATEGORY_COLORS.get(category, "#64748b"),
            opacity=0.78,
            line=dict(color="white", width=1),
        ),
        customdata=customdata,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Category: %{customdata[3]}<br>"
            "Reserving segment: %{customdata[1]}<br>"
            "Risk code: %{customdata[2]}<br>"
            "Current accounting period: %{customdata[16]}<br>"
            "Trigger ULR: %{customdata[4]}<br>"
            "Baseline ULR: %{customdata[5]}<br>"
            "Current ULR: %{customdata[6]}<br>"
            "ULR movement: %{customdata[7]}<br>"
            "Baseline share inside segment: %{customdata[8]}<br>"
            "Current share inside segment: %{customdata[9]}<br>"
            "Share movement inside segment: %{customdata[10]}<br>"
            "Baseline share of total portfolio: %{customdata[11]}<br>"
            "Current share of total portfolio: %{customdata[12]}<br>"
            "Baseline selected premium: %{customdata[13]}<br>"
            "Current selected premium: %{customdata[14]}<br>"
            "Selected premium movement: %{customdata[15]}<br>"
            "Selected premium growth: %{customdata[18]}<br>"
            f"Scope: {html.escape(str(scope_label))}<br>"
            "Period range: %{customdata[17]}"
            "<extra></extra>"
        ),
        **trace_kwargs,
    )


def _apply_portfolio_map_layout(
    fig,
    x_range,
    y_range,
    thresholds,
    bottom_margin,
    include_animation_controls,
    frame_ids=None,
    slider_steps=None,
    active_period_index=0,
):
    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#334155",
        line_width=2,
        annotation_text="No ULR movement",
        annotation_position="top",
        annotation_font_size=12,
        annotation_font_color="#111827",
        annotation_bgcolor="rgba(255,255,255,0.80)",
    )
    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#334155",
        line_width=2,
    )
    fig.add_annotation(
        x=x_range[1],
        y=0,
        text="No share movement",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        xshift=-8,
        yshift=6,
        font=dict(size=12, color="#111827"),
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="rgba(0,0,0,0.08)",
        borderpad=3,
    )
    _add_map_quadrant_labels(fig, x_range, y_range)
    layout_kwargs = {}
    if include_animation_controls and frame_ids and slider_steps:
        layout_kwargs["updatemenus"] = [
            _portfolio_map_animation_buttons(frame_ids, y=-0.18, frame_duration=700)
        ]
        layout_kwargs["sliders"] = [
            _portfolio_map_period_slider(slider_steps, active=active_period_index)
        ]
    fig.update_layout(
        template="plotly_white",
        height=760,
        margin=dict(l=95, r=70, t=50, b=bottom_margin),
        paper_bgcolor="white",
        plot_bgcolor="#fbfcfe",
        font=dict(color="#111827"),
        legend=dict(
            title=dict(text="Movement bucket", font=dict(color="#111827", size=12)),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color="#111827", size=12),
        ),
        xaxis_title="ULR movement from baseline to current (%)",
        yaxis_title="Movement in risk-code share inside segment (%)",
        **layout_kwargs,
    )
    fig.update_xaxes(
        range=x_range,
        gridcolor="#E5E7EB",
        zeroline=True,
        zerolinecolor="#CBD5E1",
        zerolinewidth=1,
        title_font=dict(color="#111827", size=15),
        tickfont=dict(color="#374151", size=14),
    )
    fig.update_yaxes(
        range=y_range,
        gridcolor="#E5E7EB",
        zeroline=True,
        zerolinecolor="#CBD5E1",
        zerolinewidth=1,
        title_font=dict(color="#111827", size=15),
        tickfont=dict(color="#374151", size=14),
    )


def _portfolio_map_animation_buttons(frame_ids, y, frame_duration):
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


def _portfolio_map_period_slider(slider_steps, active=0):
    return {
        "active": active,
        "currentvalue": {
            "prefix": "Accounting Period: ",
            "font": {"size": 15, "color": "#111827"},
        },
        "pad": {"t": 58},
        "x": 0.08,
        "len": 0.86,
        "font": {"size": 12, "color": "#111827"},
        "steps": slider_steps,
    }


def plot_animated_acq_cost_movement_map(
    map_frames,
    thresholds,
    scope_label,
    fallback_period_range_label,
):
    if not map_frames:
        return None

    prepared_frames = []
    all_display_frames = []
    all_latest_spend = []
    for frame in map_frames:
        frame_df = frame["map_df"].copy()
        if not frame_df.empty:
            all_latest_spend.append(
                pd.to_numeric(frame_df["LATEST_ACQ_COST_SPEND"], errors="coerce")
            )
    visual_spend_cap = _acq_cost_map_visual_spend_cap(
        pd.concat(all_latest_spend, ignore_index=True)
        if all_latest_spend
        else pd.Series(dtype=float)
    )
    for frame in map_frames:
        display_df, bubble_sizeref = _prepare_acq_cost_map_display_df(
            frame["map_df"],
            period_range_label=frame.get("period_range_label", fallback_period_range_label),
            visual_spend_cap=visual_spend_cap,
        )
        prepared_frames.append({**frame, "display_df": display_df, "bubble_sizeref": bubble_sizeref})
        if not display_df.empty:
            all_display_frames.append(display_df)

    if not all_display_frames:
        return None

    all_display_df = pd.concat(all_display_frames, ignore_index=True)
    x_range = _chart_range(all_display_df["ULR_CHANGE_DISPLAY"], threshold=0)
    y_range = _chart_range(all_display_df["ACQ_RATIO_CHANGE_DISPLAY"], threshold=0)

    initial_index = len(prepared_frames) - 1
    initial_frame = prepared_frames[initial_index]
    fig = go.Figure()
    for category in _visible_acq_category_order(thresholds):
        temp = _acq_cost_map_category_frame(initial_frame["display_df"], category)
        fig.add_trace(
            _acq_cost_map_trace(
                temp,
                category,
                initial_frame["bubble_sizeref"],
                scope_label=scope_label,
                visible=_portfolio_map_default_trace_visibility(category),
            )
        )

    plotly_frames = []
    frame_ids = []
    slider_steps = []
    for frame in prepared_frames:
        frame_id = frame["period"]
        frame_ids.append(frame_id)
        plotly_frames.append(
            go.Frame(
                name=frame_id,
                data=[
                    _acq_cost_map_trace(
                        _acq_cost_map_category_frame(frame["display_df"], category),
                        category,
                        frame["bubble_sizeref"],
                        scope_label=scope_label,
                        include_visible=False,
                    )
                    for category in _visible_acq_category_order(thresholds)
                ],
            )
        )
        slider_steps.append(
            {
                "label": frame["period_slider_label"],
                "method": "animate",
                "args": [
                    [frame_id],
                    {
                        "frame": {"duration": 0, "redraw": True},
                        "mode": "immediate",
                        "transition": {"duration": 0},
                    },
                ],
            }
        )
    fig.frames = plotly_frames

    _apply_acq_cost_map_layout(
        fig,
        x_range,
        y_range,
        bottom_margin=155,
        include_animation_controls=True,
        frame_ids=frame_ids,
        slider_steps=slider_steps,
        active_period_index=initial_index,
    )
    return fig


def _build_acq_cost_map_animation_frames(
    include_unmapped,
    selected_reserving_segment,
    lookback_start_period,
    selected_period,
    selected_ulr_columns,
    selected_premium_column,
    thresholds,
    selected_risk_codes=None,
):
    selected_ulr_column = selected_ulr_columns[0] if selected_ulr_columns else None
    trend_frames = _cached_build_acq_cost_map_trend_frames(
        include_unmapped,
        selected_reserving_segment or "",
        lookback_start_period,
        selected_period,
        selected_ulr_column,
        selected_premium_column,
    )
    frames = []
    selected_risk_codes = set(selected_risk_codes or [])
    for frame in trend_frames:
        frame_trend_df = frame["trend_df"]
        if selected_risk_codes and not frame_trend_df.empty:
            frame_trend_df = frame_trend_df[
                frame_trend_df[RISK_CODE_COLUMN].isin(selected_risk_codes)
            ].copy()
        frames.append(
            {
                **frame,
                "trend_df": frame_trend_df,
                "map_df": _combined_acq_cost_map_rows(
                    frame_trend_df,
                    filters=thresholds,
                ),
            }
        )
    return frames


@st.cache_data(show_spinner=False, ttl=600)
def _cached_build_acq_cost_map_trend_frames(
    include_unmapped,
    selected_reserving_segment,
    lookback_start_period,
    selected_period,
    selected_ulr_column,
    selected_premium_column,
):
    _, all_scope_period_df = _load_acq_cost_trend_base_analysis(include_unmapped)
    filtered_scope_df = _filter_reserving_segment(
        all_scope_period_df,
        selected_reserving_segment or None,
    )
    periods = _portfolio_map_animation_periods(
        filtered_scope_df,
        lookback_start_period,
        selected_period,
    )
    frames = []
    for period_row in periods:
        frame_period = period_row[PERIOD_STR_COLUMN]
        frame_trend_df = build_acq_cost_trend_detection(
            filtered_scope_df,
            selected_period=frame_period,
            lookback_start_period=lookback_start_period,
            selected_ulr_column=selected_ulr_column,
            selected_premium_column=selected_premium_column,
        )
        start_label = periods[0][PERIOD_LABEL_COLUMN]
        frame_label = period_row[PERIOD_LABEL_COLUMN]
        frames.append(
            {
                "period": frame_period,
                "period_label": frame_label,
                "period_slider_label": pd.to_datetime(
                    period_row[PERIOD_DATE_COLUMN]
                ).strftime("%b %Y"),
                "period_range_label": f"{start_label} to {frame_label}",
                "trend_df": frame_trend_df,
            }
        )
    return frames


def _prepare_acq_cost_map_display_df(
    trend_df,
    period_range_label,
    visual_spend_cap=None,
):
    if trend_df.empty:
        return pd.DataFrame(), 1.0

    plot_df = trend_df.copy()
    if "COMBINED_CATEGORY" not in plot_df.columns:
        plot_df["COMBINED_CATEGORY"] = _combined_category_series(plot_df)
    plot_df["ULR_CHANGE_DISPLAY"] = plot_df["TRIGGER_ULR_CHANGE_PTS"] * 100
    plot_df["ACQ_RATIO_CHANGE_DISPLAY"] = (
        plot_df[ACQ_COST_RATIO_CHANGE_COLUMN] * 100
    )
    latest_spend = pd.to_numeric(plot_df["LATEST_ACQ_COST_SPEND"], errors="coerce").fillna(0)
    visual_spend_cap = _acq_cost_map_visual_spend_cap(latest_spend, visual_spend_cap)
    plot_df["BUBBLE_SIZE_VALUE"] = latest_spend.clip(lower=0, upper=visual_spend_cap)
    bubble_sizeref = max(2.0 * visual_spend_cap / (54.0**2), 1.0)
    plot_df["PERIOD_RANGE_LABEL"] = period_range_label
    display_df = _with_acq_cost_display_columns(plot_df)
    for column in ACQ_COST_MAP_HOVER_COLUMNS:
        if column not in display_df.columns:
            display_df[column] = "N/A"
    return display_df, bubble_sizeref


def _acq_cost_map_visual_spend_cap(latest_spend, override=None):
    if override is not None:
        return max(float(override), 1.0)
    latest_spend = pd.to_numeric(latest_spend, errors="coerce").fillna(0)
    if latest_spend.empty:
        return 1.0
    if len(latest_spend) >= 8:
        return max(float(latest_spend.quantile(0.95)), 1.0)
    return max(float(latest_spend.quantile(0.95)), float(latest_spend.max()), 1.0)


def _acq_cost_map_category_frame(display_df, category):
    if display_df.empty or "COMBINED_CATEGORY" not in display_df.columns:
        return pd.DataFrame(columns=ACQ_COST_MAP_HOVER_COLUMNS)
    return display_df[display_df["COMBINED_CATEGORY"] == category].copy()


def _acq_cost_map_trace(
    temp,
    category,
    bubble_sizeref,
    scope_label,
    visible=None,
    include_visible=True,
):
    trace_kwargs = {}
    if include_visible and visible is not None:
        trace_kwargs["visible"] = visible
    if temp.empty:
        x_values = []
        y_values = []
        size_values = []
        customdata = []
    else:
        x_values = temp["ULR_CHANGE_DISPLAY"]
        y_values = temp["ACQ_RATIO_CHANGE_DISPLAY"]
        size_values = temp["BUBBLE_SIZE_VALUE"]
        customdata = temp[ACQ_COST_MAP_HOVER_COLUMNS].to_numpy()
    return go.Scatter(
        x=x_values,
        y=y_values,
        mode="markers",
        name=_display_category(category),
        cliponaxis=False,
        marker=dict(
            size=size_values,
            sizemode="area",
            sizeref=bubble_sizeref,
            sizemin=7,
            color=COMBINED_CATEGORY_COLORS.get(category, "#64748b"),
            opacity=0.78,
            line=dict(color="white", width=1),
        ),
        customdata=customdata,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Acq movement bucket: %{customdata[3]}<br>"
            "Reserving segment: %{customdata[1]}<br>"
            "Risk code: %{customdata[2]}<br>"
            "Current accounting period: %{customdata[16]}<br>"
            "Trigger ULR: %{customdata[4]}<br>"
            "Baseline ULR: %{customdata[5]}<br>"
            "Current ULR: %{customdata[6]}<br>"
            "ULR movement: %{customdata[7]}<br>"
            "Baseline acq cost ratio: %{customdata[8]}<br>"
            "Current acq cost ratio: %{customdata[9]}<br>"
            "Acq cost ratio movement: %{customdata[10]}<br>"
            "Baseline acq cost spend: %{customdata[11]}<br>"
            "Current acq cost spend: %{customdata[12]}<br>"
            "Acq cost spend movement: %{customdata[13]}<br>"
            "Current acq weighted GWP: %{customdata[14]}<br>"
            "Current ULR weighted GWP context: %{customdata[15]}<br>"
            "Classification status: %{customdata[18]}<br>"
            f"Scope: {html.escape(str(scope_label))}<br>"
            "Period range: %{customdata[17]}"
            "<extra></extra>"
        ),
        **trace_kwargs,
    )


def _apply_acq_cost_map_layout(
    fig,
    x_range,
    y_range,
    bottom_margin,
    include_animation_controls,
    frame_ids=None,
    slider_steps=None,
    active_period_index=0,
):
    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#334155",
        line_width=2,
        annotation_text="No ULR movement",
        annotation_position="top",
        annotation_font_size=12,
        annotation_font_color="#111827",
        annotation_bgcolor="rgba(255,255,255,0.80)",
    )
    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#334155",
        line_width=2,
    )
    fig.add_annotation(
        x=x_range[1],
        y=0,
        text="No acquisition-cost ratio movement",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        xshift=-8,
        yshift=6,
        font=dict(size=12, color="#111827"),
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="rgba(0,0,0,0.08)",
        borderpad=3,
    )
    _add_acq_cost_map_quadrant_labels(fig, x_range, y_range)
    layout_kwargs = {}
    if include_animation_controls and frame_ids and slider_steps:
        layout_kwargs["updatemenus"] = [
            _portfolio_map_animation_buttons(frame_ids, y=-0.18, frame_duration=700)
        ]
        layout_kwargs["sliders"] = [
            _portfolio_map_period_slider(slider_steps, active=active_period_index)
        ]
    fig.update_layout(
        template="plotly_white",
        height=760,
        margin=dict(l=95, r=70, t=50, b=bottom_margin),
        paper_bgcolor="white",
        plot_bgcolor="#fbfcfe",
        font=dict(color="#111827"),
        legend=dict(
            title=dict(text="Acq movement bucket", font=dict(color="#111827", size=12)),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color="#111827", size=12),
        ),
        xaxis_title="ULR movement from baseline to current (%)",
        yaxis_title="Movement in acquisition-cost ratio (%)",
        **layout_kwargs,
    )
    fig.update_xaxes(
        range=x_range,
        gridcolor="#E5E7EB",
        zeroline=True,
        zerolinecolor="#CBD5E1",
        zerolinewidth=1,
        title_font=dict(color="#111827", size=15),
        tickfont=dict(color="#374151", size=14),
    )
    fig.update_yaxes(
        range=y_range,
        gridcolor="#E5E7EB",
        zeroline=True,
        zerolinecolor="#CBD5E1",
        zerolinewidth=1,
        title_font=dict(color="#111827", size=15),
        tickfont=dict(color="#374151", size=14),
    )


def _add_acq_cost_map_quadrant_labels(fig, x_range, y_range):
    x_min, x_max = x_range
    y_min, y_max = y_range
    annotation_style = dict(
        showarrow=False,
        font=dict(size=13, color="#111827"),
        bgcolor="rgba(255,255,255,0.75)",
        bordercolor="rgba(0,0,0,0.08)",
        borderpad=3,
    )
    fig.add_annotation(
        x=x_max,
        y=y_max,
        text="<b>Review:</b> ULR up, acq ratio up",
        xanchor="right",
        yanchor="top",
        **annotation_style,
    )
    fig.add_annotation(
        x=x_min,
        y=y_min,
        text="<b>Opportunity:</b> ULR down, acq ratio down",
        xanchor="left",
        yanchor="bottom",
        **annotation_style,
    )
    fig.add_annotation(
        x=x_min,
        y=y_max,
        text="<b>Growth:</b> ULR down, acq ratio up",
        xanchor="left",
        yanchor="top",
        **annotation_style,
    )
    fig.add_annotation(
        x=x_max,
        y=y_min,
        text="<b>Discipline:</b> ULR up, acq ratio down",
        xanchor="right",
        yanchor="bottom",
        **annotation_style,
    )


def plot_risk_code_ulr_diagnostic_bubble(
    scope_period_df,
    trend_df,
    selected_period,
    lookback_start_period,
    selected_ulr_columns,
    selected_category,
    top_n=15,
):
    if scope_period_df.empty or trend_df.empty or not selected_ulr_columns:
        return None

    selected_category = (
        selected_category
        if selected_category in BUBBLE_CHART_CATEGORIES
        else BUBBLE_CHART_CATEGORIES[0]
    )
    periods = _portfolio_map_animation_periods(
        scope_period_df,
        lookback_start_period,
        selected_period,
    )
    if len(periods) < 2:
        st.info("At least two accounting periods are needed to animate ULR movement.")
        return None

    selected_ulr_columns = [
        col for col in selected_ulr_columns if col in scope_period_df.columns
    ]
    if not selected_ulr_columns:
        return None

    period_values = [row[PERIOD_STR_COLUMN] for row in periods]
    initial_period = (
        selected_period if selected_period in period_values else period_values[-1]
    )
    active_period_index = period_values.index(initial_period)

    category_df = trend_df.copy()
    category_df["BUBBLE_CATEGORY"] = category_df.apply(
        _headline_detection_category,
        axis=1,
    )
    category_df = category_df[
        category_df["BUBBLE_CATEGORY"].isin(BUBBLE_CHART_CATEGORIES)
        & category_df["BUBBLE_CATEGORY"].eq(selected_category)
    ].copy()
    if category_df.empty:
        return None

    latest_df = _period_or_latest_before(scope_period_df, selected_period)
    latest_gwp_fallback = pd.DataFrame(
        columns=POCKET_KEY_COLUMNS + ["CURRENT_PERIOD_GWP"]
    )
    if not latest_df.empty and PREMIUM_COLUMN in latest_df.columns:
        latest_gwp_fallback = (
            latest_df.groupby(POCKET_KEY_COLUMNS, as_index=False)[PREMIUM_COLUMN]
            .sum()
            .rename(columns={PREMIUM_COLUMN: "CURRENT_PERIOD_GWP"})
        )

    if "LATEST_GWP" not in category_df.columns:
        category_df["LATEST_GWP"] = np.nan
    ranking_df = category_df[POCKET_KEY_COLUMNS + ["LATEST_GWP"]].copy()
    ranking_df = ranking_df.merge(
        latest_gwp_fallback,
        on=POCKET_KEY_COLUMNS,
        how="left",
    )
    ranking_df["TOP_N_RANK_GWP"] = pd.to_numeric(
        ranking_df["LATEST_GWP"], errors="coerce"
    )
    ranking_df["TOP_N_RANK_GWP"] = ranking_df["TOP_N_RANK_GWP"].fillna(
        pd.to_numeric(ranking_df["CURRENT_PERIOD_GWP"], errors="coerce")
    )
    ranking_df["TOP_N_RANK_GWP"] = ranking_df["TOP_N_RANK_GWP"].fillna(0)
    top_key_df = (
        ranking_df.sort_values("TOP_N_RANK_GWP", ascending=False)
        .drop_duplicates(POCKET_KEY_COLUMNS)
        .head(top_n)
        .copy()
    )
    if top_key_df.empty:
        return None

    top_keys = set(
        zip(top_key_df[RESERVING_SEGMENT_COLUMN], top_key_df[RISK_CODE_COLUMN])
    )
    top_key_order = [
        (row[RESERVING_SEGMENT_COLUMN], row[RISK_CODE_COLUMN])
        for _, row in top_key_df.iterrows()
    ]
    y_order = [_format_risk_code_first_pocket_key(key) for key in top_key_order]
    y_axis_tick_text = [
        _format_risk_code_first_pocket_key(
            (_truncate_label(segment, 42), risk_code)
        )
        for segment, risk_code in top_key_order
    ]

    metadata_cols = [
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        "DETECTION_CATEGORY",
        "COMBINED_CATEGORY",
        "TRIGGER_ULR_TYPE",
        "TRIGGER_ULR_CHANGE_PTS",
        "BASELINE_ULR",
        "TRIGGER_LATEST_ULR",
        "BASELINE_SEGMENT_SHARE",
        "BASELINE_SHARE",
        "LATEST_SEGMENT_SHARE",
        "LATEST_SHARE",
        SEGMENT_SHARE_CHANGE_COLUMN,
        "SHARE_CHANGE_PTS",
        "GWP_GROWTH_PCT",
    ]
    for col in metadata_cols:
        if col not in category_df.columns:
            category_df[col] = np.nan
    metadata_df = (
        category_df[metadata_cols + ["BUBBLE_CATEGORY"]]
        .drop_duplicates(POCKET_KEY_COLUMNS)
        .copy()
    )
    metadata_df["LATEST_CATEGORY_CLASSIFICATION"] = metadata_df["BUBBLE_CATEGORY"]
    metadata_df["TRIGGER_ULR_TYPE"] = metadata_df["TRIGGER_ULR_TYPE"].fillna("N/A")
    metadata_df["BASELINE_ULR_LABEL"] = metadata_df["BASELINE_ULR"].map(format_ulr)
    metadata_df["LATEST_ULR_LABEL"] = metadata_df["TRIGGER_LATEST_ULR"].map(format_ulr)
    metadata_df["ULR_CHANGE_LABEL"] = metadata_df["TRIGGER_ULR_CHANGE_PTS"].map(
        _format_signed_pts
    )
    metadata_df["BASELINE_SHARE_LABEL"] = metadata_df.get(
        "BASELINE_SEGMENT_SHARE", metadata_df["BASELINE_SHARE"]
    ).map(_format_pct)
    metadata_df["LATEST_SHARE_LABEL"] = metadata_df.get(
        "LATEST_SEGMENT_SHARE", metadata_df["LATEST_SHARE"]
    ).map(_format_pct)
    metadata_df["SHARE_CHANGE_LABEL"] = metadata_df.get(
        SEGMENT_SHARE_CHANGE_COLUMN, metadata_df["SHARE_CHANGE_PTS"]
    ).map(_format_signed_pts)
    metadata_df["GWP_GROWTH_LABEL"] = metadata_df["GWP_GROWTH_PCT"].map(_format_pct)

    chart_df = scope_period_df[
        scope_period_df[PERIOD_STR_COLUMN].isin(period_values)
    ].copy()
    chart_df["__POCKET_KEY"] = list(
        zip(chart_df[RESERVING_SEGMENT_COLUMN], chart_df[RISK_CODE_COLUMN])
    )
    chart_df = chart_df[chart_df["__POCKET_KEY"].isin(top_keys)].copy()
    if chart_df.empty:
        return None

    chart_df = chart_df.merge(metadata_df, on=POCKET_KEY_COLUMNS, how="inner")
    chart_df["RISK_CODE_FIRST_POCKET_FULL"] = chart_df["__POCKET_KEY"].map(
        _format_risk_code_first_pocket_key
    )
    chart_df["WEIGHTED_GWP_LABEL"] = chart_df[PREMIUM_COLUMN].map(format_currency)
    chart_df["WEIGHTED_GWP_BN"] = chart_df[PREMIUM_COLUMN] / 1_000_000_000

    id_cols = [
        PERIOD_STR_COLUMN,
        PERIOD_LABEL_COLUMN,
        PERIOD_DATE_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        "RISK_CODE_FIRST_POCKET_FULL",
        "BUBBLE_CATEGORY",
        "LATEST_CATEGORY_CLASSIFICATION",
        PREMIUM_COLUMN,
        "WEIGHTED_GWP_LABEL",
        "WEIGHTED_GWP_BN",
        "BASELINE_ULR_LABEL",
        "LATEST_ULR_LABEL",
        "ULR_CHANGE_LABEL",
        "BASELINE_SHARE_LABEL",
        "LATEST_SHARE_LABEL",
        "SHARE_CHANGE_LABEL",
        "GWP_GROWTH_LABEL",
    ]
    long_df = chart_df.melt(
        id_vars=id_cols,
        value_vars=selected_ulr_columns,
        var_name="ULR_COLUMN",
        value_name="WEIGHTED_ULR",
    ).dropna(subset=["WEIGHTED_ULR"])
    if long_df.empty:
        return None

    long_df["WEIGHTED_ULR"] = _normalise_ulr_series(long_df["WEIGHTED_ULR"])
    long_df["WEIGHTED_ULR_PCT"] = long_df["WEIGHTED_ULR"] * 100
    long_df["ULR_TYPE"] = long_df["ULR_COLUMN"].map(_ulr_view_label_for_column)

    max_gwp = max(
        float(pd.to_numeric(long_df[PREMIUM_COLUMN], errors="coerce").max()),
        1.0,
    )
    max_gwp_bn = max(float(long_df["WEIGHTED_GWP_BN"].max()), 0.01)
    bubble_sizeref = max(2.0 * max_gwp / (60.0**2), 1.0)
    x_min = min(0.0, float(long_df["WEIGHTED_ULR_PCT"].min()) - 5.0)
    x_max = float(long_df["WEIGHTED_ULR_PCT"].max()) + 5.0
    if not np.isfinite(x_max) or x_max <= x_min:
        x_max = x_min + 10.0

    cols = 1 if len(selected_ulr_columns) == 1 else 2
    rows = int(np.ceil(len(selected_ulr_columns) / cols))
    subplot_titles = [_ulr_view_label_for_column(col) for col in selected_ulr_columns]
    fig = make_subplots(
        rows=rows,
        cols=cols,
        shared_xaxes=False,
        shared_yaxes=True,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.03 if cols > 1 else 0.0,
        vertical_spacing=0.16 if rows > 1 else 0.0,
    )

    hover_cols = [
        PERIOD_LABEL_COLUMN,
        "BUBBLE_CATEGORY",
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        "RISK_CODE_FIRST_POCKET_FULL",
        "ULR_TYPE",
        "WEIGHTED_ULR_PCT",
        "WEIGHTED_GWP_LABEL",
        "LATEST_CATEGORY_CLASSIFICATION",
        "BASELINE_ULR_LABEL",
        "LATEST_ULR_LABEL",
        "ULR_CHANGE_LABEL",
        "BASELINE_SHARE_LABEL",
        "LATEST_SHARE_LABEL",
        "SHARE_CHANGE_LABEL",
        "GWP_GROWTH_LABEL",
    ]

    def _bubble_trace(frame_period, ulr_col):
        plot_df = long_df[
            long_df[PERIOD_STR_COLUMN].eq(frame_period)
            & long_df["ULR_COLUMN"].eq(ulr_col)
        ].copy()
        plot_df = plot_df.sort_values(
            "RISK_CODE_FIRST_POCKET_FULL",
            key=lambda series: series.map(
                {label: idx for idx, label in enumerate(y_order)}
            ),
        )
        return go.Scatter(
            x=plot_df["WEIGHTED_ULR_PCT"],
            y=plot_df["RISK_CODE_FIRST_POCKET_FULL"],
            mode="markers",
            name=_ulr_view_label_for_column(ulr_col),
            marker=dict(
                size=plot_df[PREMIUM_COLUMN],
                sizemode="area",
                sizeref=bubble_sizeref,
                sizemin=8,
                color=plot_df["WEIGHTED_GWP_BN"],
                coloraxis="coloraxis",
                opacity=0.82,
                line=dict(color="white", width=2),
            ),
            customdata=plot_df[hover_cols].to_numpy(),
            hovertemplate=(
                "<b>%{customdata[4]}</b><br>"
                "Accounting period: %{customdata[0]}<br>"
                "Category: %{customdata[1]}<br>"
                "Reserving segment: %{customdata[2]}<br>"
                "Risk code: %{customdata[3]}<br>"
                "Display pocket name: %{customdata[4]}<br>"
                "ULR type: %{customdata[5]}<br>"
                "Weighted ULR: %{customdata[6]:.1f}%<br>"
                "Weighted GWP: %{customdata[7]}<br>"
                "Latest category classification: %{customdata[8]}<br>"
                "Baseline ULR: %{customdata[9]}<br>"
                "Latest/current ULR: %{customdata[10]}<br>"
                "ULR movement: %{customdata[11]}<br>"
                "Baseline share inside segment: %{customdata[12]}<br>"
                "Current share inside segment: %{customdata[13]}<br>"
                "Share movement inside segment: %{customdata[14]}<br>"
                "Weighted GWP growth: %{customdata[15]}"
                "<extra></extra>"
            ),
            showlegend=False,
        )

    for trace_index, ulr_col in enumerate(selected_ulr_columns):
        fig.add_trace(
            _bubble_trace(initial_period, ulr_col),
            row=(trace_index // cols) + 1,
            col=(trace_index % cols) + 1,
        )

    fig.frames = [
        go.Frame(
            name=period,
            data=[
                _bubble_trace(period, ulr_col) for ulr_col in selected_ulr_columns
            ],
        )
        for period in period_values
    ]

    slider_steps = [
        {
            "args": [
                [period],
                {
                    "frame": {"duration": 550, "redraw": True},
                    "mode": "immediate",
                    "transition": {"duration": 250},
                },
            ],
            "label": str(period),
            "method": "animate",
        }
        for period, period_row in zip(period_values, periods)
    ]

    height = min(max(780, rows * (340 + 28 * len(y_order)) + 150), 1850)
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=245, r=120, t=105, b=125),
        paper_bgcolor="white",
        plot_bgcolor="#fbfcfe",
        font=dict(size=14, color="#111827"),
        title=dict(
            text=(
                f"Top {len(top_key_df)} {selected_category} segment/risk-code pockets "
                "by weighted ULR over time"
            ),
            font=dict(size=20, color="#111827"),
            x=0,
            xanchor="left",
        ),
        coloraxis=dict(
            colorscale="Viridis",
            cmin=0,
            cmax=max_gwp_bn,
            colorbar=dict(
                title=dict(
                    text="Weighted GWP ($bn)",
                    font=dict(size=14, color="#111827"),
                ),
                tickfont=dict(size=13, color="#111827"),
            ),
        ),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "showactive": False,
                "x": 0.12,
                "y": -0.105,
                "xanchor": "left",
                "yanchor": "top",
                "bgcolor": "white",
                "bordercolor": "#94a3b8",
                "borderwidth": 1,
                "font": {"size": 13, "color": "#111827"},
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 650, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 250},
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
        ],
        sliders=[
            {
                "active": active_period_index,
                "x": 0.205,
                "y": -0.105,
                "len": 0.72,
                "bgcolor": "white",
                "activebgcolor": "#dbeafe",
                "bordercolor": "#94a3b8",
                "borderwidth": 1,
                "tickcolor": "#111827",
                "ticklen": 7,
                "currentvalue": {
                    "prefix": "Accounting Period: ",
                    "font": {"size": 16, "color": "#111827"},
                },
                "font": {"size": 12, "color": "#111827"},
                "pad": {"t": 38, "b": 6},
                "steps": slider_steps,
            }
        ],
    )
    for row_index in range(1, rows + 1):
        for col_index in range(1, cols + 1):
            trace_index = (row_index - 1) * cols + (col_index - 1)
            if trace_index >= len(selected_ulr_columns):
                continue
            fig.update_xaxes(
                title_text="Weighted ULR (%)",
                range=[x_min, x_max],
                ticksuffix="%",
                gridcolor="#e5e7eb",
                zerolinecolor="#cbd5e1",
                title_font=dict(size=15, color="#111827"),
                tickfont=dict(size=13, color="#111827"),
                row=row_index,
                col=col_index,
            )
            y_axis_updates = dict(
                categoryorder="array",
                categoryarray=list(reversed(y_order)),
                gridcolor="#eef2f7",
                zerolinecolor="#e5e7eb",
                title_font=dict(size=15, color="#111827"),
                tickfont=dict(size=13, color="#111827"),
                automargin=True,
            )
            if col_index == 1:
                y_axis_updates.update(
                    title_text="Risk code + reserving segment",
                    tickmode="array",
                    tickvals=y_order,
                    ticktext=y_axis_tick_text,
                    showticklabels=True,
                )
            else:
                y_axis_updates.update(
                    title_text=None,
                    showticklabels=False,
                    ticks="",
                )
            fig.update_yaxes(**y_axis_updates, row=row_index, col=col_index)
    fig.for_each_annotation(
        lambda annotation: annotation.update(font=dict(size=14, color="#111827"))
    )
    return fig


def plot_acq_cost_ulr_diagnostic_bubble(
    scope_period_df,
    trend_df,
    selected_period,
    lookback_start_period,
    selected_ulr_columns,
    selected_category,
    top_n=15,
):
    if scope_period_df.empty or trend_df.empty or not selected_ulr_columns:
        return None

    selected_category = (
        selected_category
        if selected_category in BUBBLE_CHART_CATEGORIES
        else BUBBLE_CHART_CATEGORIES[0]
    )
    periods = _portfolio_map_animation_periods(
        scope_period_df,
        lookback_start_period,
        selected_period,
    )
    if len(periods) < 2:
        st.info("At least two accounting periods are needed to animate acquisition-cost movement.")
        return None

    selected_ulr_columns = [
        col for col in selected_ulr_columns if col in scope_period_df.columns
    ]
    if not selected_ulr_columns:
        return None

    period_values = [row[PERIOD_STR_COLUMN] for row in periods]
    initial_period = selected_period if selected_period in period_values else period_values[-1]
    active_period_index = period_values.index(initial_period)

    category_df = trend_df.copy()
    category_df["BUBBLE_CATEGORY"] = category_df.apply(
        _headline_detection_category,
        axis=1,
    )
    category_df = category_df[
        category_df["BUBBLE_CATEGORY"].isin(BUBBLE_CHART_CATEGORIES)
        & category_df["BUBBLE_CATEGORY"].eq(selected_category)
    ].copy()
    if category_df.empty:
        return None

    ranking_df = category_df[
        POCKET_KEY_COLUMNS + ["LATEST_ACQ_COST_SPEND"]
    ].copy()
    ranking_df["TOP_N_RANK_SPEND"] = pd.to_numeric(
        ranking_df["LATEST_ACQ_COST_SPEND"], errors="coerce"
    ).fillna(0)
    top_key_df = (
        ranking_df.sort_values("TOP_N_RANK_SPEND", ascending=False)
        .drop_duplicates(POCKET_KEY_COLUMNS)
        .head(top_n)
        .copy()
    )
    if top_key_df.empty:
        return None

    top_keys = set(
        zip(top_key_df[RESERVING_SEGMENT_COLUMN], top_key_df[RISK_CODE_COLUMN])
    )
    top_key_order = [
        (row[RESERVING_SEGMENT_COLUMN], row[RISK_CODE_COLUMN])
        for _, row in top_key_df.iterrows()
    ]
    y_order = [_format_risk_code_first_pocket_key(key) for key in top_key_order]
    y_axis_tick_text = [
        _format_risk_code_first_pocket_key(
            (_truncate_label(segment, 42), risk_code)
        )
        for segment, risk_code in top_key_order
    ]

    metadata_cols = [
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        "DETECTION_CATEGORY",
        "COMBINED_CATEGORY",
        "TRIGGER_ULR_TYPE",
        "TRIGGER_ULR_CHANGE_PTS",
        "BASELINE_ULR",
        "TRIGGER_LATEST_ULR",
        "BASELINE_ACQ_COST_RATIO",
        "LATEST_ACQ_COST_RATIO",
        ACQ_COST_RATIO_CHANGE_COLUMN,
        ACQ_COST_SPEND_CHANGE_COLUMN,
        "LATEST_ACQ_COST_SPEND",
    ]
    for col in metadata_cols:
        if col not in category_df.columns:
            category_df[col] = np.nan
    metadata_df = (
        category_df[metadata_cols + ["BUBBLE_CATEGORY"]]
        .drop_duplicates(POCKET_KEY_COLUMNS)
        .copy()
    )
    metadata_df["LATEST_CATEGORY_CLASSIFICATION"] = metadata_df["BUBBLE_CATEGORY"]
    metadata_df["TRIGGER_ULR_TYPE"] = metadata_df["TRIGGER_ULR_TYPE"].fillna("N/A")
    metadata_df["BASELINE_ULR_LABEL"] = metadata_df["BASELINE_ULR"].map(format_ulr)
    metadata_df["LATEST_ULR_LABEL"] = metadata_df["TRIGGER_LATEST_ULR"].map(format_ulr)
    metadata_df["ULR_CHANGE_LABEL"] = metadata_df["TRIGGER_ULR_CHANGE_PTS"].map(
        _format_signed_pts
    )
    metadata_df["BASELINE_ACQ_COST_RATIO_LABEL"] = metadata_df[
        "BASELINE_ACQ_COST_RATIO"
    ].map(_format_pct)
    metadata_df["LATEST_ACQ_COST_RATIO_LABEL"] = metadata_df[
        "LATEST_ACQ_COST_RATIO"
    ].map(_format_pct)
    metadata_df["ACQ_COST_RATIO_CHANGE_LABEL"] = metadata_df[
        ACQ_COST_RATIO_CHANGE_COLUMN
    ].map(_format_signed_share_pts)
    metadata_df["ACQ_COST_SPEND_CHANGE_LABEL"] = metadata_df[
        ACQ_COST_SPEND_CHANGE_COLUMN
    ].map(_format_signed_currency)

    chart_df = scope_period_df[
        scope_period_df[PERIOD_STR_COLUMN].isin(period_values)
    ].copy()
    chart_df["__POCKET_KEY"] = list(
        zip(chart_df[RESERVING_SEGMENT_COLUMN], chart_df[RISK_CODE_COLUMN])
    )
    chart_df = chart_df[chart_df["__POCKET_KEY"].isin(top_keys)].copy()
    if chart_df.empty:
        return None

    chart_df = chart_df.merge(metadata_df, on=POCKET_KEY_COLUMNS, how="inner")
    chart_df["RISK_CODE_FIRST_POCKET_FULL"] = chart_df["__POCKET_KEY"].map(
        _format_risk_code_first_pocket_key
    )
    chart_df["ACQ_COST_SPEND_LABEL"] = chart_df[ACQ_COST_SPEND_COLUMN].map(
        format_currency
    )
    chart_df["ACQ_WEIGHTED_GWP_LABEL"] = chart_df[ACQ_WEIGHTED_GWP_COLUMN].map(
        format_currency
    )
    chart_df["ACQ_COST_RATIO_PCT"] = chart_df[ACQ_COST_RATIO_COLUMN] * 100
    chart_df["ACQ_COST_RATIO_LABEL"] = chart_df[ACQ_COST_RATIO_COLUMN].map(_format_pct)

    id_cols = [
        PERIOD_STR_COLUMN,
        PERIOD_LABEL_COLUMN,
        PERIOD_DATE_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        "RISK_CODE_FIRST_POCKET_FULL",
        "BUBBLE_CATEGORY",
        "LATEST_CATEGORY_CLASSIFICATION",
        ACQ_COST_SPEND_COLUMN,
        "ACQ_COST_SPEND_LABEL",
        ACQ_WEIGHTED_GWP_COLUMN,
        "ACQ_WEIGHTED_GWP_LABEL",
        "ACQ_COST_RATIO_PCT",
        "ACQ_COST_RATIO_LABEL",
        "BASELINE_ULR_LABEL",
        "LATEST_ULR_LABEL",
        "ULR_CHANGE_LABEL",
        "BASELINE_ACQ_COST_RATIO_LABEL",
        "LATEST_ACQ_COST_RATIO_LABEL",
        "ACQ_COST_RATIO_CHANGE_LABEL",
        "ACQ_COST_SPEND_CHANGE_LABEL",
    ]
    long_df = chart_df.melt(
        id_vars=id_cols,
        value_vars=selected_ulr_columns,
        var_name="ULR_COLUMN",
        value_name="WEIGHTED_ULR",
    ).dropna(subset=["WEIGHTED_ULR"])
    if long_df.empty:
        return None

    long_df["WEIGHTED_ULR"] = _normalise_ulr_series(long_df["WEIGHTED_ULR"])
    long_df["WEIGHTED_ULR_PCT"] = long_df["WEIGHTED_ULR"] * 100
    long_df["ULR_TYPE"] = long_df["ULR_COLUMN"].map(_ulr_view_label_for_column)

    max_spend = max(
        float(pd.to_numeric(long_df[ACQ_COST_SPEND_COLUMN], errors="coerce").max()),
        1.0,
    )
    max_ratio_pct = max(
        float(pd.to_numeric(long_df["ACQ_COST_RATIO_PCT"], errors="coerce").max()),
        0.01,
    )
    bubble_sizeref = max(2.0 * max_spend / (60.0**2), 1.0)
    x_min = min(0.0, float(long_df["WEIGHTED_ULR_PCT"].min()) - 5.0)
    x_max = float(long_df["WEIGHTED_ULR_PCT"].max()) + 5.0
    if not np.isfinite(x_max) or x_max <= x_min:
        x_max = x_min + 10.0

    cols = 1 if len(selected_ulr_columns) == 1 else 2
    rows = int(np.ceil(len(selected_ulr_columns) / cols))
    subplot_titles = [_ulr_view_label_for_column(col) for col in selected_ulr_columns]
    fig = make_subplots(
        rows=rows,
        cols=cols,
        shared_xaxes=False,
        shared_yaxes=True,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.03 if cols > 1 else 0.0,
        vertical_spacing=0.16 if rows > 1 else 0.0,
    )

    hover_cols = [
        PERIOD_LABEL_COLUMN,
        "BUBBLE_CATEGORY",
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        "RISK_CODE_FIRST_POCKET_FULL",
        "ULR_TYPE",
        "WEIGHTED_ULR_PCT",
        "ACQ_COST_RATIO_LABEL",
        "ACQ_COST_SPEND_LABEL",
        "ACQ_WEIGHTED_GWP_LABEL",
        "LATEST_CATEGORY_CLASSIFICATION",
        "BASELINE_ULR_LABEL",
        "LATEST_ULR_LABEL",
        "ULR_CHANGE_LABEL",
        "BASELINE_ACQ_COST_RATIO_LABEL",
        "LATEST_ACQ_COST_RATIO_LABEL",
        "ACQ_COST_RATIO_CHANGE_LABEL",
        "ACQ_COST_SPEND_CHANGE_LABEL",
    ]

    def _bubble_trace(frame_period, ulr_col):
        plot_df = long_df[
            long_df[PERIOD_STR_COLUMN].eq(frame_period)
            & long_df["ULR_COLUMN"].eq(ulr_col)
        ].copy()
        plot_df = plot_df.sort_values(
            "RISK_CODE_FIRST_POCKET_FULL",
            key=lambda series: series.map(
                {label: idx for idx, label in enumerate(y_order)}
            ),
        )
        return go.Scatter(
            x=plot_df["WEIGHTED_ULR_PCT"],
            y=plot_df["RISK_CODE_FIRST_POCKET_FULL"],
            mode="markers",
            name=_ulr_view_label_for_column(ulr_col),
            marker=dict(
                size=plot_df[ACQ_COST_SPEND_COLUMN],
                sizemode="area",
                sizeref=bubble_sizeref,
                sizemin=8,
                color=pd.to_numeric(plot_df["ACQ_COST_RATIO_PCT"], errors="coerce").fillna(0),
                coloraxis="coloraxis",
                opacity=0.82,
                line=dict(color="white", width=2),
            ),
            customdata=plot_df[hover_cols].to_numpy(),
            hovertemplate=(
                "<b>%{customdata[4]}</b><br>"
                "Accounting period: %{customdata[0]}<br>"
                "Acq movement bucket: %{customdata[1]}<br>"
                "Reserving segment: %{customdata[2]}<br>"
                "Risk code: %{customdata[3]}<br>"
                "ULR type: %{customdata[5]}<br>"
                "Weighted ULR: %{customdata[6]:.1f}%<br>"
                "Acq cost ratio: %{customdata[7]}<br>"
                "Weighted acq cost spend: %{customdata[8]}<br>"
                "Weighted GWP: %{customdata[9]}<br>"
                "Latest category classification: %{customdata[10]}<br>"
                "Baseline ULR: %{customdata[11]}<br>"
                "Latest/current ULR: %{customdata[12]}<br>"
                "ULR movement: %{customdata[13]}<br>"
                "Baseline acq cost ratio: %{customdata[14]}<br>"
                "Current acq cost ratio: %{customdata[15]}<br>"
                "Acq cost ratio movement: %{customdata[16]}<br>"
                "Acq cost spend movement: %{customdata[17]}"
                "<extra></extra>"
            ),
            showlegend=False,
        )

    for trace_index, ulr_col in enumerate(selected_ulr_columns):
        fig.add_trace(
            _bubble_trace(initial_period, ulr_col),
            row=(trace_index // cols) + 1,
            col=(trace_index % cols) + 1,
        )

    fig.frames = [
        go.Frame(
            name=period,
            data=[
                _bubble_trace(period, ulr_col) for ulr_col in selected_ulr_columns
            ],
        )
        for period in period_values
    ]
    slider_steps = [
        {
            "args": [
                [period],
                {
                    "frame": {"duration": 550, "redraw": True},
                    "mode": "immediate",
                    "transition": {"duration": 250},
                },
            ],
            "label": str(period),
            "method": "animate",
        }
        for period, period_row in zip(period_values, periods)
    ]

    height = min(max(780, rows * (340 + 28 * len(y_order)) + 150), 1850)
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=245, r=120, t=105, b=125),
        paper_bgcolor="white",
        plot_bgcolor="#fbfcfe",
        font=dict(size=14, color="#111827"),
        title=dict(
            text=(
                f"Top {len(top_key_df)} {selected_category} acquisition-cost movement pockets "
                "by weighted ULR over time"
            ),
            font=dict(size=20, color="#111827"),
            x=0,
            xanchor="left",
        ),
        coloraxis=dict(
            colorscale="Viridis",
            cmin=0,
            cmax=max_ratio_pct,
            colorbar=dict(
                title=dict(
                    text="Acq cost ratio (%)",
                    font=dict(size=14, color="#111827"),
                ),
                tickfont=dict(size=13, color="#111827"),
            ),
        ),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "showactive": False,
                "x": 0.12,
                "y": -0.105,
                "xanchor": "left",
                "yanchor": "top",
                "bgcolor": "white",
                "bordercolor": "#94a3b8",
                "borderwidth": 1,
                "font": {"size": 13, "color": "#111827"},
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 650, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 250},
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
        ],
        sliders=[
            {
                "active": active_period_index,
                "x": 0.205,
                "y": -0.105,
                "len": 0.72,
                "bgcolor": "white",
                "activebgcolor": "#dbeafe",
                "bordercolor": "#94a3b8",
                "borderwidth": 1,
                "tickcolor": "#111827",
                "ticklen": 7,
                "currentvalue": {
                    "prefix": "Accounting Period: ",
                    "font": {"size": 16, "color": "#111827"},
                },
                "font": {"size": 12, "color": "#111827"},
                "pad": {"t": 38, "b": 6},
                "steps": slider_steps,
            }
        ],
    )
    for row_index in range(1, rows + 1):
        for col_index in range(1, cols + 1):
            trace_index = (row_index - 1) * cols + (col_index - 1)
            if trace_index >= len(selected_ulr_columns):
                continue
            fig.update_xaxes(
                title_text="Weighted ULR (%)",
                range=[x_min, x_max],
                ticksuffix="%",
                gridcolor="#e5e7eb",
                zerolinecolor="#cbd5e1",
                title_font=dict(size=15, color="#111827"),
                tickfont=dict(size=13, color="#111827"),
                row=row_index,
                col=col_index,
            )
            y_axis_updates = dict(
                categoryorder="array",
                categoryarray=list(reversed(y_order)),
                gridcolor="#eef2f7",
                zerolinecolor="#e5e7eb",
                title_font=dict(size=15, color="#111827"),
                tickfont=dict(size=13, color="#111827"),
                automargin=True,
            )
            if col_index == 1:
                y_axis_updates.update(
                    title_text="Risk code + reserving segment",
                    tickmode="array",
                    tickvals=y_order,
                    ticktext=y_axis_tick_text,
                    showticklabels=True,
                )
            else:
                y_axis_updates.update(
                    title_text=None,
                    showticklabels=False,
                    ticks="",
                )
            fig.update_yaxes(**y_axis_updates, row=row_index, col=col_index)
    fig.for_each_annotation(
        lambda annotation: annotation.update(font=dict(size=14, color="#111827"))
    )
    return fig


def plot_selected_risk_code_evidence(
    scope_period_df,
    selected_risk_code,
    selected_reserving_segment,
    selected_ulr_columns,
    trigger_ulr_column,
    trigger_ulr_type,
    category,
    selected_period,
    lookback_start_period,
    thresholds,
):
    if scope_period_df.empty or not selected_risk_code:
        return None

    date_lookup = _period_date_lookup(scope_period_df)
    selected_date = date_lookup.get(selected_period)
    start_date = date_lookup.get(lookback_start_period)
    if selected_date is None or start_date is None:
        return None

    df = scope_period_df[
        (scope_period_df[RISK_CODE_COLUMN] == selected_risk_code)
        & (scope_period_df[RESERVING_SEGMENT_COLUMN] == selected_reserving_segment)
        & (scope_period_df[PERIOD_DATE_COLUMN] >= start_date)
        & (scope_period_df[PERIOD_DATE_COLUMN] <= selected_date)
    ].copy()
    if df.empty:
        return None

    selected_premium_column = thresholds.get("selected_premium_column", PREMIUM_COLUMN)
    selected_premium_label = thresholds.get(
        "selected_premium_label",
        _premium_basis_label(selected_premium_column),
    )
    segment_share_column = _segment_share_column(selected_premium_column)
    portfolio_share_column = _portfolio_share_column(selected_premium_column)
    if selected_premium_column not in df.columns or segment_share_column not in df.columns:
        return None

    df = df.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    df["TRIGGER_ULR"] = _series_trigger_ulr(df, selected_ulr_columns, trigger_ulr_column)
    df["TRIGGER_ULR_DISPLAY"] = df["TRIGGER_ULR"] * 100
    df["SHARE_DISPLAY"] = df[segment_share_column] * 100
    df["PREMIUM_LABEL"] = df[selected_premium_column].map(format_currency)
    df["PORTFOLIO_SHARE_LABEL"] = (
        df[portfolio_share_column].map(_format_pct)
        if portfolio_share_column in df.columns
        else "N/A"
    )
    df["CATEGORY"] = category
    df["TRIGGER_ULR_TYPE"] = trigger_ulr_type

    customdata = df[
        [
            PERIOD_LABEL_COLUMN,
            RESERVING_SEGMENT_COLUMN,
            RISK_CODE_COLUMN,
            "CATEGORY",
            "TRIGGER_ULR_TYPE",
            "TRIGGER_ULR_DISPLAY",
            "SHARE_DISPLAY",
            "PREMIUM_LABEL",
            "PORTFOLIO_SHARE_LABEL",
        ]
    ].to_numpy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df[PERIOD_LABEL_COLUMN],
            y=df["TRIGGER_ULR_DISPLAY"],
            name=trigger_ulr_type,
            mode="lines+markers",
            line=dict(color="#e74c3c", width=3),
            marker=dict(size=8),
            customdata=customdata,
            hovertemplate=(
                "Accounting period: %{customdata[0]}<br>"
                "Reserving segment: %{customdata[1]}<br>"
                "Risk code: %{customdata[2]}<br>"
                "Category: %{customdata[3]}<br>"
                "Trigger ULR type: %{customdata[4]}<br>"
                "Trigger ULR value: %{customdata[5]:.1f}%<br>"
                "Share inside segment: %{customdata[6]:.2f}%<br>"
                f"{selected_premium_label}: %{{customdata[7]}}<br>"
                "Portfolio share: %{customdata[8]}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df[PERIOD_LABEL_COLUMN],
            y=df["SHARE_DISPLAY"],
            name="Share inside segment",
            mode="lines+markers",
            line=dict(color="#2f6fed", width=3),
            marker=dict(size=8),
            yaxis="y2",
            customdata=customdata,
            hovertemplate=(
                "Accounting period: %{customdata[0]}<br>"
                "Reserving segment: %{customdata[1]}<br>"
                "Risk code: %{customdata[2]}<br>"
                "Category: %{customdata[3]}<br>"
                "Trigger ULR type: %{customdata[4]}<br>"
                "Trigger ULR value: %{customdata[5]:.1f}%<br>"
                "Share inside segment: %{customdata[6]:.2f}%<br>"
                f"{selected_premium_label}: %{{customdata[7]}}<br>"
                "Portfolio share: %{customdata[8]}"
                "<extra></extra>"
            ),
        )
    )
    y_max = df["TRIGGER_ULR_DISPLAY"].max()
    title_segment = _truncate_label(selected_reserving_segment, 42)
    fig.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=78, r=90, t=72, b=76),
        paper_bgcolor="white",
        plot_bgcolor="#fbfcfe",
        font=dict(color="#111827"),
        title=dict(
            text=f"{selected_risk_code} in {title_segment} — {category}",
            font=dict(color="#111827", size=17),
            x=0,
            xanchor="left",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color="#111827", size=12),
        ),
        xaxis_title="Accounting period",
        yaxis=dict(
            title=dict(
                text=f"{trigger_ulr_type} (%)",
                font=dict(color="#111827"),
            ),
            range=[0, max(y_max * 1.15, 10)],
            gridcolor="#E5E7EB",
            tickfont=dict(color="#374151"),
            zerolinecolor="#CBD5E1",
        ),
        yaxis2=dict(
            title=dict(
                text="Risk-code share inside segment (%)",
                font=dict(color="#111827"),
            ),
            overlaying="y",
            side="right",
            rangemode="tozero",
            showgrid=False,
            tickfont=dict(color="#374151"),
            zerolinecolor="#CBD5E1",
        ),
    )
    fig.update_xaxes(
        gridcolor="#E5E7EB",
        title_font=dict(color="#111827"),
        tickfont=dict(color="#374151"),
    )
    return fig


def plot_selected_acq_cost_evidence(
    scope_period_df,
    selected_risk_code,
    selected_reserving_segment,
    selected_ulr_columns,
    trigger_ulr_column,
    trigger_ulr_type,
    category,
    selected_period,
    lookback_start_period,
    thresholds,
):
    if scope_period_df.empty or not selected_risk_code:
        return None

    date_lookup = _period_date_lookup(scope_period_df)
    selected_date = date_lookup.get(selected_period)
    start_date = date_lookup.get(lookback_start_period)
    if selected_date is None or start_date is None:
        return None

    df = scope_period_df[
        (scope_period_df[RISK_CODE_COLUMN] == selected_risk_code)
        & (scope_period_df[RESERVING_SEGMENT_COLUMN] == selected_reserving_segment)
        & (scope_period_df[PERIOD_DATE_COLUMN] >= start_date)
        & (scope_period_df[PERIOD_DATE_COLUMN] <= selected_date)
    ].copy()
    if df.empty:
        return None

    selected_ulr_columns = [col for col in selected_ulr_columns if col in df.columns]
    if not selected_ulr_columns:
        return None

    df = df.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    df["TRIGGER_ULR"] = _series_trigger_ulr(df, selected_ulr_columns, trigger_ulr_column)
    df["TRIGGER_ULR_DISPLAY"] = df["TRIGGER_ULR"] * 100
    df["ACQ_COST_RATIO_DISPLAY"] = df[ACQ_COST_RATIO_COLUMN] * 100
    df["ACQ_COST_SPEND_LABEL"] = df[ACQ_COST_SPEND_COLUMN].map(format_currency)
    df["ACQ_WEIGHTED_GWP_LABEL"] = df[ACQ_WEIGHTED_GWP_COLUMN].map(format_currency)
    df["CATEGORY"] = category
    df["TRIGGER_ULR_TYPE"] = trigger_ulr_type

    customdata = df[
        [
            PERIOD_LABEL_COLUMN,
            RESERVING_SEGMENT_COLUMN,
            RISK_CODE_COLUMN,
            "CATEGORY",
            "TRIGGER_ULR_TYPE",
            "TRIGGER_ULR_DISPLAY",
            "ACQ_COST_RATIO_DISPLAY",
            "ACQ_COST_SPEND_LABEL",
            "ACQ_WEIGHTED_GWP_LABEL",
        ]
    ].to_numpy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df[PERIOD_LABEL_COLUMN],
            y=df["TRIGGER_ULR_DISPLAY"],
            name=trigger_ulr_type,
            mode="lines+markers",
            line=dict(color="#e74c3c", width=3),
            marker=dict(size=8),
            customdata=customdata,
            hovertemplate=(
                "Accounting period: %{customdata[0]}<br>"
                "Reserving segment: %{customdata[1]}<br>"
                "Risk code: %{customdata[2]}<br>"
                "Acq movement bucket: %{customdata[3]}<br>"
                "Trigger ULR type: %{customdata[4]}<br>"
                "Trigger ULR value: %{customdata[5]:.1f}%<br>"
                "Acq cost ratio: %{customdata[6]:.2f}%<br>"
                "Weighted acq cost spend: %{customdata[7]}<br>"
                "Weighted GWP: %{customdata[8]}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df[PERIOD_LABEL_COLUMN],
            y=df["ACQ_COST_RATIO_DISPLAY"],
            name="Acq cost ratio",
            mode="lines+markers",
            line=dict(color="#2f6fed", width=3),
            marker=dict(size=8),
            yaxis="y2",
            customdata=customdata,
            hovertemplate=(
                "Accounting period: %{customdata[0]}<br>"
                "Reserving segment: %{customdata[1]}<br>"
                "Risk code: %{customdata[2]}<br>"
                "Acq movement bucket: %{customdata[3]}<br>"
                "Trigger ULR type: %{customdata[4]}<br>"
                "Trigger ULR value: %{customdata[5]:.1f}%<br>"
                "Acq cost ratio: %{customdata[6]:.2f}%<br>"
                "Weighted acq cost spend: %{customdata[7]}<br>"
                "Weighted GWP: %{customdata[8]}"
                "<extra></extra>"
            ),
        )
    )
    y_max = pd.to_numeric(df["TRIGGER_ULR_DISPLAY"], errors="coerce").max()
    y_max = y_max if pd.notna(y_max) else 10
    title_segment = _truncate_label(selected_reserving_segment, 42)
    fig.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=78, r=90, t=72, b=76),
        paper_bgcolor="white",
        plot_bgcolor="#fbfcfe",
        font=dict(color="#111827"),
        title=dict(
            text=f"{selected_risk_code} in {title_segment} - {category} acquisition-cost movement",
            font=dict(color="#111827", size=17),
            x=0,
            xanchor="left",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color="#111827", size=12),
        ),
        xaxis_title="Accounting period",
        yaxis=dict(
            title=dict(
                text=f"{trigger_ulr_type} (%)",
                font=dict(color="#111827"),
            ),
            range=[0, max(y_max * 1.15, 10)],
            gridcolor="#E5E7EB",
            tickfont=dict(color="#374151"),
            zerolinecolor="#CBD5E1",
        ),
        yaxis2=dict(
            title=dict(
                text="Acquisition-cost ratio (%)",
                font=dict(color="#111827"),
            ),
            overlaying="y",
            side="right",
            rangemode="tozero",
            showgrid=False,
            tickfont=dict(color="#374151"),
            zerolinecolor="#CBD5E1",
        ),
    )
    fig.update_xaxes(
        gridcolor="#E5E7EB",
        title_font=dict(color="#111827"),
        tickfont=dict(color="#374151"),
    )
    return fig



def _render_premium_movement_history(
    scope_period_df,
    visible_detection_df,
    selected_index,
    selected_reserving_segment,
    selected_risk_codes,
    selected_period,
    lookback_start_period,
    selected_ulr_column,
    selected_ulr_view,
    selected_premium_column,
):
    st.markdown("**Premium Movement History**")
    premium_label = _premium_basis_label(selected_premium_column)
    st.caption(f"Bars show {premium_label}; line shows {selected_ulr_view}.")

    subject = _history_subject_from_visible_table(
        visible_detection_df,
        selected_index,
        selected_reserving_segment,
        selected_risk_codes,
    )
    if subject is None:
        st.info("No premium movement history is available for the selected risk-code pocket.")
        return

    fig = plot_premium_movement_history(
        scope_period_df,
        subject,
        selected_period,
        lookback_start_period,
        selected_premium_column,
        selected_ulr_column,
        selected_ulr_view,
    )
    if fig is None:
        st.info("No premium movement history is available for the selected risk-code pocket.")
        return
    st.plotly_chart(fig, use_container_width=True, theme=None)


def _render_acq_cost_movement_history(
    scope_period_df,
    visible_detection_df,
    selected_index,
    selected_reserving_segment,
    selected_risk_codes,
    selected_period,
    lookback_start_period,
    selected_ulr_column,
    selected_ulr_view,
):
    st.markdown("**Acquisition Cost Movement History**")
    st.caption(
        "Bars show acquisition-cost spend; lines show acquisition-cost ratio and selected ULR."
    )

    subject = _history_subject_from_visible_table(
        visible_detection_df,
        selected_index,
        selected_reserving_segment,
        selected_risk_codes,
    )
    if subject is None:
        st.info(
            "No acquisition-cost movement history is available for the selected risk-code pocket."
        )
        return

    fig = plot_acq_cost_movement_history(
        scope_period_df,
        subject,
        selected_period,
        lookback_start_period,
        selected_ulr_column,
        selected_ulr_view,
    )
    if fig is None:
        st.info(
            "No acquisition-cost movement history is available for the selected risk-code pocket."
        )
        return
    st.plotly_chart(fig, use_container_width=True, theme=None)


def _history_subject_from_visible_table(
    visible_detection_df,
    selected_index,
    selected_reserving_segment=None,
    selected_risk_codes=None,
):
    if visible_detection_df is None or visible_detection_df.empty:
        return None
    explicit_risk_codes = _normalised_selected_risk_codes(selected_risk_codes)
    if selected_index is not None and selected_index in visible_detection_df.index:
        row = visible_detection_df.loc[selected_index]
        risk_code = _normalise_history_label_value(row.get("_risk_code", row.get("Risk code")))
        reserving_segment = _normalise_history_label_value(
            row.get("_reserving_segment", row.get("Reserving segment"))
        )
        if not risk_code:
            return None
        return _history_subject(
            risk_code_label=risk_code,
            reserving_segment_label=reserving_segment
            or selected_reserving_segment
            or ALL_RESERVING_SEGMENTS,
            risk_codes=[risk_code],
            pockets=[(reserving_segment, risk_code)] if reserving_segment else None,
        )

    if len(explicit_risk_codes) == 1:
        return _history_subject(
            risk_code_label=explicit_risk_codes[0],
            reserving_segment_label=selected_reserving_segment or ALL_RESERVING_SEGMENTS,
            risk_codes=explicit_risk_codes,
            reserving_segment=selected_reserving_segment,
        )

    pockets = _visible_history_pockets(visible_detection_df)
    risk_code_label = (
        explicit_risk_codes[0]
        if len(explicit_risk_codes) == 1
        else "All selected risk codes"
    )
    if not explicit_risk_codes and not pockets:
        return None
    return _history_subject(
        risk_code_label=risk_code_label,
        reserving_segment_label=selected_reserving_segment or ALL_RESERVING_SEGMENTS,
        risk_codes=explicit_risk_codes or None,
        reserving_segment=selected_reserving_segment,
        pockets=pockets,
    )


def _history_subject(
    risk_code_label,
    reserving_segment_label,
    risk_codes=None,
    reserving_segment=None,
    pockets=None,
):
    return {
        "risk_code_label": risk_code_label,
        "reserving_segment_label": reserving_segment_label,
        "risk_codes": risk_codes,
        "reserving_segment": reserving_segment,
        "pockets": pockets,
    }


def _normalised_selected_risk_codes(selected_risk_codes):
    if not selected_risk_codes:
        return []
    return [
        str(risk_code).strip()
        for risk_code in selected_risk_codes
        if str(risk_code).strip()
    ]


def _normalise_history_label_value(value):
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _visible_history_pockets(visible_detection_df):
    pockets = []
    seen = set()
    for _, row in visible_detection_df.iterrows():
        risk_code = _normalise_history_label_value(row.get("_risk_code", row.get("Risk code")))
        reserving_segment = _normalise_history_label_value(
            row.get("_reserving_segment", row.get("Reserving segment"))
        )
        if not risk_code:
            continue
        key = (reserving_segment, risk_code)
        if key in seen:
            continue
        seen.add(key)
        pockets.append(key)
    return pockets


def plot_premium_movement_history(
    scope_period_df,
    history_subject,
    selected_period,
    lookback_start_period,
    selected_premium_column,
    selected_ulr_column,
    selected_ulr_view,
):
    chart_df = _premium_movement_history_frame(
        scope_period_df,
        history_subject,
        selected_period,
        lookback_start_period,
        selected_premium_column,
        selected_ulr_column,
    )
    if chart_df.empty:
        return None

    premium_label = _premium_basis_title_label(selected_premium_column)
    ulr_label = _ulr_view_label_for_column(selected_ulr_column)
    chart_df["PREMIUM_LABEL"] = chart_df[selected_premium_column].map(
        _format_display_currency
    )
    chart_df["ULR_PCT"] = chart_df[selected_ulr_column] * 100
    chart_df["ULR_LABEL"] = chart_df["ULR_PCT"].map(_format_history_percent)
    chart_df["RISK_CODE_LABEL"] = history_subject["risk_code_label"]
    chart_df["SCOPE_LABEL"] = history_subject["reserving_segment_label"]

    customdata = np.column_stack(
        [
            chart_df[PERIOD_LABEL_COLUMN].astype(str),
            chart_df["RISK_CODE_LABEL"].astype(str),
            chart_df["SCOPE_LABEL"].astype(str),
            chart_df["PREMIUM_LABEL"].astype(str),
            chart_df["ULR_LABEL"].astype(str),
        ]
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=chart_df[PERIOD_DATE_COLUMN],
            y=chart_df[selected_premium_column],
            name=premium_label,
            text=[
                _format_display_currency(value)
                for value in chart_df[selected_premium_column]
            ],
            textposition="auto",
            textfont=dict(size=12),
            insidetextfont=dict(color="white", size=12),
            outsidetextfont=dict(color="#000000", size=12),
            cliponaxis=False,
            marker=dict(
                color="#5B6CFF",
                line=dict(color="rgba(255,255,255,0.9)", width=1),
            ),
            customdata=customdata,
            hovertemplate=(
                "Accounting period: %{customdata[0]}<br>"
                "Risk code: %{customdata[1]}<br>"
                "Reserving segment: %{customdata[2]}<br>"
                f"{premium_label}: %{{customdata[3]}}<br>"
                f"{ulr_label}: %{{customdata[4]}}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df[PERIOD_DATE_COLUMN],
            y=chart_df["ULR_PCT"],
            name=ulr_label,
            mode="lines+markers",
            yaxis="y2",
            line=dict(color="#EF4444", width=3),
            marker=dict(size=8, color="#EF4444"),
            customdata=customdata,
            hovertemplate=(
                "Accounting period: %{customdata[0]}<br>"
                "Risk code: %{customdata[1]}<br>"
                "Reserving segment: %{customdata[2]}<br>"
                f"{premium_label}: %{{customdata[3]}}<br>"
                f"{ulr_label}: %{{customdata[4]}}"
                "<extra></extra>"
            ),
        )
    )
    return _apply_history_chart_layout(
        fig,
        chart_df,
        title=_history_chart_title("Premium Movement History", history_subject),
        money_axis_title=premium_label,
        percent_axis_title=ulr_label,
        money_values=chart_df[selected_premium_column],
        percent_values=[chart_df["ULR_PCT"]],
    )


def plot_acq_cost_movement_history(
    scope_period_df,
    history_subject,
    selected_period,
    lookback_start_period,
    selected_ulr_column,
    selected_ulr_view,
):
    chart_df = _acq_cost_movement_history_frame(
        scope_period_df,
        history_subject,
        selected_period,
        lookback_start_period,
        selected_ulr_column,
    )
    if chart_df.empty:
        return None

    ulr_label = _ulr_view_label_for_column(selected_ulr_column)
    chart_df["ACQ_SPEND_LABEL"] = chart_df[ACQ_COST_SPEND_COLUMN].map(
        _format_display_currency
    )
    chart_df["ACQ_COST_RATIO_PCT"] = chart_df[ACQ_COST_RATIO_COLUMN] * 100
    chart_df["ULR_PCT"] = chart_df[selected_ulr_column] * 100
    chart_df["ACQ_COST_RATIO_LABEL"] = chart_df["ACQ_COST_RATIO_PCT"].map(
        _format_history_percent
    )
    chart_df["ULR_LABEL"] = chart_df["ULR_PCT"].map(_format_history_percent)
    chart_df["RISK_CODE_LABEL"] = history_subject["risk_code_label"]
    chart_df["SCOPE_LABEL"] = history_subject["reserving_segment_label"]

    customdata = np.column_stack(
        [
            chart_df[PERIOD_LABEL_COLUMN].astype(str),
            chart_df["RISK_CODE_LABEL"].astype(str),
            chart_df["SCOPE_LABEL"].astype(str),
            chart_df["ACQ_SPEND_LABEL"].astype(str),
            chart_df["ACQ_COST_RATIO_LABEL"].astype(str),
            chart_df["ULR_LABEL"].astype(str),
        ]
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=chart_df[PERIOD_DATE_COLUMN],
            y=chart_df[ACQ_COST_SPEND_COLUMN],
            name="Acquisition Cost Spend",
            text=[
                _format_display_currency(value)
                for value in chart_df[ACQ_COST_SPEND_COLUMN]
            ],
            textposition="auto",
            textfont=dict(size=12),
            insidetextfont=dict(color="white", size=12),
            outsidetextfont=dict(color="#000000", size=12),
            cliponaxis=False,
            marker=dict(
                color="#5B6CFF",
                line=dict(color="rgba(255,255,255,0.9)", width=1),
            ),
            customdata=customdata,
            hovertemplate=(
                "Accounting period: %{customdata[0]}<br>"
                "Risk code: %{customdata[1]}<br>"
                "Reserving segment: %{customdata[2]}<br>"
                "Acquisition Cost Spend: %{customdata[3]}<br>"
                "Acquisition Cost Ratio: %{customdata[4]}<br>"
                f"{ulr_label}: %{{customdata[5]}}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df[PERIOD_DATE_COLUMN],
            y=chart_df["ACQ_COST_RATIO_PCT"],
            name="Acquisition Cost Ratio",
            mode="lines+markers",
            yaxis="y2",
            line=dict(color="#F59E0B", width=3),
            marker=dict(size=8, color="#F59E0B"),
            customdata=customdata,
            hovertemplate=(
                "Accounting period: %{customdata[0]}<br>"
                "Risk code: %{customdata[1]}<br>"
                "Reserving segment: %{customdata[2]}<br>"
                "Acquisition Cost Spend: %{customdata[3]}<br>"
                "Acquisition Cost Ratio: %{customdata[4]}<br>"
                f"{ulr_label}: %{{customdata[5]}}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df[PERIOD_DATE_COLUMN],
            y=chart_df["ULR_PCT"],
            name=ulr_label,
            mode="lines+markers",
            yaxis="y2",
            line=dict(color="#EF4444", width=3),
            marker=dict(size=8, color="#EF4444"),
            customdata=customdata,
            hovertemplate=(
                "Accounting period: %{customdata[0]}<br>"
                "Risk code: %{customdata[1]}<br>"
                "Reserving segment: %{customdata[2]}<br>"
                "Acquisition Cost Spend: %{customdata[3]}<br>"
                "Acquisition Cost Ratio: %{customdata[4]}<br>"
                f"{ulr_label}: %{{customdata[5]}}"
                "<extra></extra>"
            ),
        )
    )
    return _apply_history_chart_layout(
        fig,
        chart_df,
        title=_history_chart_title(
            "Acquisition Cost Movement History",
            history_subject,
        ),
        money_axis_title="Acquisition Cost Spend",
        percent_axis_title="Acquisition Cost Ratio / ULR",
        money_values=chart_df[ACQ_COST_SPEND_COLUMN],
        percent_values=[chart_df["ACQ_COST_RATIO_PCT"], chart_df["ULR_PCT"]],
    )


def _premium_movement_history_frame(
    scope_period_df,
    history_subject,
    selected_period,
    lookback_start_period,
    selected_premium_column,
    selected_ulr_column,
):
    required_columns = [
        PERIOD_DATE_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        selected_premium_column,
        selected_ulr_column,
    ]
    if _missing_history_columns(scope_period_df, required_columns):
        return pd.DataFrame()

    source = _history_source_slice(
        scope_period_df,
        history_subject,
        selected_period,
        lookback_start_period,
    )
    if source.empty:
        return pd.DataFrame()

    source[selected_premium_column] = pd.to_numeric(
        source[selected_premium_column],
        errors="coerce",
    )
    source[selected_ulr_column] = pd.to_numeric(
        source[selected_ulr_column],
        errors="coerce",
    )
    source["_ULR_WEIGHT"] = source[selected_premium_column].fillna(0)
    source["_ULR_NUMERATOR"] = source[selected_ulr_column] * source["_ULR_WEIGHT"]
    group_columns = [PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN, PERIOD_LABEL_COLUMN]
    grouped = (
        source.groupby(group_columns, dropna=False, as_index=False)
        .agg(
            **{
                selected_premium_column: (selected_premium_column, "sum"),
                "_ULR_NUMERATOR": ("_ULR_NUMERATOR", "sum"),
                "_ULR_WEIGHT": ("_ULR_WEIGHT", "sum"),
            }
        )
        .copy()
    )
    grouped[selected_ulr_column] = (
        grouped["_ULR_NUMERATOR"] / grouped["_ULR_WEIGHT"].replace({0: np.nan})
    )
    return _complete_history_months(
        grouped[
            [
                PERIOD_DATE_COLUMN,
                PERIOD_STR_COLUMN,
                PERIOD_LABEL_COLUMN,
                selected_premium_column,
                selected_ulr_column,
            ]
        ],
        scope_period_df,
        selected_period,
        lookback_start_period,
        history_subject["risk_code_label"],
        [selected_premium_column, selected_ulr_column],
    )


def _acq_cost_movement_history_frame(
    scope_period_df,
    history_subject,
    selected_period,
    lookback_start_period,
    selected_ulr_column,
):
    required_columns = [
        PERIOD_DATE_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        ACQ_WEIGHTED_GWP_COLUMN,
        ACQ_COST_SPEND_COLUMN,
        ACQ_COST_RATIO_COLUMN,
        selected_ulr_column,
    ]
    if _missing_history_columns(scope_period_df, required_columns):
        return pd.DataFrame()

    source = _history_source_slice(
        scope_period_df,
        history_subject,
        selected_period,
        lookback_start_period,
    )
    if source.empty:
        return pd.DataFrame()

    for col in [
        ACQ_WEIGHTED_GWP_COLUMN,
        ACQ_COST_SPEND_COLUMN,
        ACQ_COST_RATIO_COLUMN,
        selected_ulr_column,
    ]:
        source[col] = pd.to_numeric(source[col], errors="coerce")
    source["_ACQ_RATIO_WEIGHT"] = source[ACQ_WEIGHTED_GWP_COLUMN].fillna(0)
    source["_ACQ_RATIO_NUMERATOR"] = (
        source[ACQ_COST_RATIO_COLUMN] * source["_ACQ_RATIO_WEIGHT"]
    )
    weight_col = _acq_cost_history_ulr_weight_column(source, selected_ulr_column)
    if weight_col is not None and weight_col in source.columns:
        source["_ULR_WEIGHT"] = pd.to_numeric(source[weight_col], errors="coerce").fillna(0)
    else:
        source["_ULR_WEIGHT"] = 0.0
    source["_ULR_NUMERATOR"] = source[selected_ulr_column] * source["_ULR_WEIGHT"]

    group_columns = [PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN, PERIOD_LABEL_COLUMN]
    grouped = (
        source.groupby(group_columns, dropna=False, as_index=False)
        .agg(
            **{
                ACQ_WEIGHTED_GWP_COLUMN: (ACQ_WEIGHTED_GWP_COLUMN, "sum"),
                ACQ_COST_SPEND_COLUMN: (ACQ_COST_SPEND_COLUMN, "sum"),
                "_ACQ_RATIO_NUMERATOR": ("_ACQ_RATIO_NUMERATOR", "sum"),
                "_ACQ_RATIO_WEIGHT": ("_ACQ_RATIO_WEIGHT", "sum"),
                "_ULR_NUMERATOR": ("_ULR_NUMERATOR", "sum"),
                "_ULR_WEIGHT": ("_ULR_WEIGHT", "sum"),
            }
        )
        .copy()
    )
    grouped[ACQ_COST_RATIO_COLUMN] = (
        grouped["_ACQ_RATIO_NUMERATOR"]
        / grouped["_ACQ_RATIO_WEIGHT"].replace({0: np.nan})
    )
    grouped[selected_ulr_column] = (
        grouped["_ULR_NUMERATOR"] / grouped["_ULR_WEIGHT"].replace({0: np.nan})
    )
    return _complete_history_months(
        grouped[
            [
                PERIOD_DATE_COLUMN,
                PERIOD_STR_COLUMN,
                PERIOD_LABEL_COLUMN,
                ACQ_COST_SPEND_COLUMN,
                ACQ_COST_RATIO_COLUMN,
                selected_ulr_column,
            ]
        ],
        scope_period_df,
        selected_period,
        lookback_start_period,
        history_subject["risk_code_label"],
        [ACQ_COST_SPEND_COLUMN, ACQ_COST_RATIO_COLUMN, selected_ulr_column],
    )


def _history_source_slice(
    scope_period_df,
    history_subject,
    selected_period,
    lookback_start_period,
):
    if scope_period_df is None or scope_period_df.empty:
        return pd.DataFrame()
    date_lookup = _period_date_lookup(scope_period_df)
    selected_date = date_lookup.get(selected_period)
    start_date = date_lookup.get(lookback_start_period)
    if selected_date is None or start_date is None:
        return pd.DataFrame()
    source = scope_period_df[
        (scope_period_df[PERIOD_DATE_COLUMN] >= start_date)
        & (scope_period_df[PERIOD_DATE_COLUMN] <= selected_date)
    ].copy()
    risk_codes = history_subject.get("risk_codes")
    if risk_codes:
        source = source[source[RISK_CODE_COLUMN].astype(str).isin(risk_codes)].copy()
    selected_reserving_segment = history_subject.get("reserving_segment")
    if selected_reserving_segment is not None:
        source = source[
            source[RESERVING_SEGMENT_COLUMN].astype(str)
            == str(selected_reserving_segment)
        ].copy()
    pockets = history_subject.get("pockets")
    if pockets:
        pocket_index = pd.MultiIndex.from_frame(
            source[[RESERVING_SEGMENT_COLUMN, RISK_CODE_COLUMN]].astype(str)
        )
        selected_pockets = pd.MultiIndex.from_tuples(
            [(str(segment), str(risk_code)) for segment, risk_code in pockets],
            names=[RESERVING_SEGMENT_COLUMN, RISK_CODE_COLUMN],
        )
        source = source[pocket_index.isin(selected_pockets)].copy()
    return source


def _complete_history_months(
    grouped_df,
    period_source_df,
    selected_period,
    lookback_start_period,
    selected_risk_code,
    value_columns,
):
    months = _history_month_frame(period_source_df, lookback_start_period, selected_period)
    if months.empty:
        return pd.DataFrame()
    output = months.merge(
        grouped_df.drop(columns=[PERIOD_STR_COLUMN, PERIOD_LABEL_COLUMN], errors="ignore"),
        on=PERIOD_DATE_COLUMN,
        how="left",
    )
    output[RISK_CODE_COLUMN] = selected_risk_code
    output = output.sort_values(PERIOD_DATE_COLUMN).reset_index(drop=True)
    has_values = False
    for col in value_columns:
        if col in output.columns and pd.to_numeric(output[col], errors="coerce").notna().any():
            has_values = True
            break
    return output if has_values else pd.DataFrame()


def _history_chart_title(base_title, history_subject):
    return (
        f"{base_title} - {history_subject['risk_code_label']} / "
        f"{history_subject['reserving_segment_label']}"
    )


def _history_month_frame(period_source_df, lookback_start_period, selected_period):
    date_lookup = _period_date_lookup(period_source_df)
    start_date = date_lookup.get(lookback_start_period)
    selected_date = date_lookup.get(selected_period)
    if start_date is None or selected_date is None:
        return pd.DataFrame()
    start_month = pd.to_datetime(start_date).to_period("M")
    selected_month = pd.to_datetime(selected_date).to_period("M")
    if selected_month < start_month:
        return pd.DataFrame()
    month_periods = pd.period_range(start_month, selected_month, freq="M")
    month_dates = month_periods.to_timestamp()
    return pd.DataFrame(
        {
            PERIOD_DATE_COLUMN: month_dates,
            PERIOD_STR_COLUMN: [period.strftime("%Y%m") for period in month_periods],
            PERIOD_LABEL_COLUMN: [date.strftime("%b %Y") for date in month_dates],
        }
    )


def _missing_history_columns(df, columns):
    return (
        df is None
        or df.empty
        or any(col not in df.columns for col in columns)
    )


def _apply_history_chart_layout(
    fig,
    chart_df,
    title,
    money_axis_title,
    percent_axis_title,
    money_values,
    percent_values,
):
    max_money = pd.to_numeric(money_values, errors="coerce").max(skipna=True)
    if pd.isna(max_money) or max_money <= 0:
        max_money = 1
    money_axis_max = max_money * 1.35
    tick_vals, tick_text = _history_money_tick_values(money_axis_max)
    percent_axis_min, percent_axis_max = _history_percent_axis_range(percent_values)
    tick_angle = -45 if len(chart_df) > 8 else 0

    fig.update_layout(
        title=dict(
            text=title,
            x=0.01,
            y=0.97,
            xanchor="left",
            yanchor="top",
            font=dict(size=18, color="#000000"),
        ),
        autosize=True,
        height=560,
        plot_bgcolor="#f3f6fb",
        paper_bgcolor="white",
        font=dict(color="#000000", size=13),
        margin=dict(l=90, r=120, t=105, b=115),
        uniformtext=dict(minsize=10, mode="show"),
        xaxis=dict(
            title=dict(
                text="Accounting Period",
                font=dict(size=14, color="#000000"),
                standoff=18,
            ),
            tickmode="array",
            tickvals=chart_df[PERIOD_DATE_COLUMN],
            ticktext=chart_df[PERIOD_LABEL_COLUMN],
            tickangle=tick_angle,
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
                text=money_axis_title,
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
                text=percent_axis_title,
                font=dict(size=14, color="#000000"),
                standoff=18,
            ),
            overlaying="y",
            side="right",
            ticksuffix="%",
            range=[percent_axis_min, percent_axis_max],
            showgrid=False,
            zeroline=False,
            showline=True,
            linecolor="#000000",
            linewidth=1.5,
            tickfont=dict(size=12, color="#000000"),
            tickcolor="#000000",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1,
            font=dict(size=12, color="#000000"),
            bgcolor="rgba(255,255,255,0.85)",
        ),
        bargap=0.25,
    )
    return fig


def _history_money_tick_values(axis_max):
    max_value = axis_max / 1.35 if axis_max else 0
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
    tick_text = [
        "0" if value == 0 else _format_display_currency(value)
        for value in tick_vals
    ]
    return tick_vals, tick_text


def _history_percent_axis_range(percent_values):
    values = []
    for series in percent_values:
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if not numeric.empty:
            values.append(numeric)
    if not values:
        return 0, 100
    combined = pd.concat(values, ignore_index=True)
    axis_max = combined.max()
    if pd.isna(axis_max):
        return 0, 100
    return 0, max(100.0, float(axis_max) + 5.0)


def _sparse_history_labels(values, formatter, max_labels=14):
    total = len(values)
    if total == 0:
        return []
    step = max(int(np.ceil(total / max_labels)), 1) if total > max_labels else 1
    labels = []
    for idx, value in enumerate(values):
        if pd.isna(value):
            labels.append("")
        elif step == 1 or idx % step == 0 or idx == total - 1:
            labels.append(formatter(value))
        else:
            labels.append("")
    return labels


def _format_history_percent(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.1f}%"


def _render_period_selector(period_options, period_labels):
    period_values = [period for period, _ in period_options]
    default_period = _default_accounting_period(period_options)
    return st.sidebar.selectbox(
        "Compare to",
        options=period_values,
        index=period_values.index(default_period),
        format_func=lambda period: period_labels.get(period, period),
        key="risk_code_trend_accounting_period",
    )


def _render_lookback_selector(scope_period_df, selected_period, period_labels):
    date_lookup = _period_date_lookup(scope_period_df)
    selected_date = date_lookup.get(selected_period)
    if selected_date is None:
        options = sorted(date_lookup.keys())
    else:
        options = [
            period
            for period, period_date in sorted(date_lookup.items(), key=lambda item: item[1])
            if period_date <= selected_date
        ]
    if not options:
        return selected_period
    return st.sidebar.selectbox(
        "Compare from",
        options=options,
        index=0,
        format_func=lambda period: period_labels.get(period, period),
        key="risk_code_trend_lookback_start_period",
    )


def _render_risk_code_filter(risk_code_options, selected_reserving_segment):
    if not risk_code_options:
        return []

    help_text = (
        "Leave blank to include all risk codes for this reserving segment."
        if selected_reserving_segment
        else "Leave blank to include all valid risk codes."
    )
    if selected_reserving_segment:
        return st.sidebar.multiselect(
            "Filter risk codes",
            options=risk_code_options,
            default=[],
            key="risk_code_trend_risk_codes_segment",
            help=help_text,
        )

    return st.sidebar.multiselect(
        "Filter risk codes",
        options=risk_code_options,
        default=[],
        key="risk_code_trend_risk_codes_all_segments",
        help=help_text,
    )


def _render_display_filter_controls(premium_short_label="GWP"):
    with st.sidebar.expander("Premium movement display filters", expanded=True):
        min_current_gwp_m = st.number_input(
            f"Minimum current weighted {premium_short_label} ($m)",
            min_value=0.0,
            max_value=250.0,
            value=0.0,
            step=1.0,
            key="risk_code_trend_min_current_gwp_m",
            help=f"Enter the minimum current weighted {premium_short_label} in millions.",
        )
        min_abs_ulr_change_pts = st.number_input(
            "Minimum absolute ULR movement (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=1.0,
            format="%.2f",
            key="risk_code_trend_min_abs_ulr_change_pts",
            help="For example, 1.00 means a 1% ULR movement.",
        )
        min_abs_share_change_pts = st.number_input(
            "Minimum absolute share movement inside segment (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=1.0,
            format="%.2f",
            key="risk_code_trend_min_abs_share_change_pts",
            help="For example, 0.10 means a 0.10% movement. The +/- buttons move by 1.00%.",
        )
    return {
        "min_current_gwp": float(min_current_gwp_m) * 1_000_000,
        "min_abs_ulr_change": float(min_abs_ulr_change_pts) / 100.0,
        "min_abs_ulr_change_pts": float(min_abs_ulr_change_pts),
        "min_abs_share_change": float(min_abs_share_change_pts) / 100.0,
        "min_abs_share_change_pts": float(min_abs_share_change_pts),
    }


def _render_acq_cost_display_filter_controls(premium_short_label="GWP"):
    with st.sidebar.expander("Acquisition-cost movement display filters", expanded=True):
        min_current_acq_cost_spend_m = st.number_input(
            "Minimum current acq cost spend ($m)",
            min_value=0.0,
            max_value=250.0,
            value=0.0,
            step=1.0,
            key="risk_code_trend_min_current_acq_cost_spend_m",
            help="Enter the minimum current acquisition-cost spend in millions.",
        )
        min_abs_acq_cost_ratio_change_pts = st.number_input(
            "Minimum absolute acq cost ratio movement (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=1.0,
            format="%.2f",
            key="risk_code_trend_min_abs_acq_cost_ratio_change_pts",
            help="For example, 1.00 means a 1% acquisition-cost ratio movement.",
        )
        min_abs_acq_gwp_change_m = st.number_input(
            f"Minimum absolute {premium_short_label} movement ($m)",
            min_value=0.0,
            max_value=500.0,
            value=0.0,
            step=1.0,
            key="risk_code_trend_min_abs_acq_gwp_change_m",
            help=(
                f"Enter the minimum absolute weighted {premium_short_label} movement "
                "in millions."
            ),
        )
    return {
        "min_current_acq_cost_spend": float(min_current_acq_cost_spend_m) * 1_000_000,
        "min_abs_acq_cost_ratio_change": (
            float(min_abs_acq_cost_ratio_change_pts) / 100.0
        ),
        "min_abs_acq_cost_ratio_change_pts": float(min_abs_acq_cost_ratio_change_pts),
        "min_abs_acq_gwp_change": float(min_abs_acq_gwp_change_m) * 1_000_000,
        "min_abs_acq_gwp_change_m": float(min_abs_acq_gwp_change_m),
    }


def _render_movement_view_selector():
    movement_view_options = [MOVEMENT_VIEW_PREMIUM, MOVEMENT_VIEW_ACQ_COST]
    view_key = "risk_code_trend_movement_view"
    if st.session_state.get(view_key) not in movement_view_options:
        st.session_state[view_key] = MOVEMENT_VIEW_PREMIUM
    st.markdown("**Movement view**")
    movement_view = st.radio(
        "Movement view",
        options=movement_view_options,
        index=movement_view_options.index(st.session_state[view_key]),
        horizontal=True,
        label_visibility="collapsed",
        key=view_key,
        help=(
            "Controls the movement map, evidence section, and ULR diagnostic bubble chart. "
            "Summary tables remain separate so premium/share and acquisition-cost columns are not mixed."
        ),
    )
    st.caption(f"Active movement view for Section 4: {movement_view}.")
    return movement_view



def _render_header_kpis(
    scope_period_df,
    portfolio_period_df,
    trend_df,
    categorized_df,
    selected_period,
    thresholds,
    acq_scope_period_df=None,
    acq_categorized_df=None,
):
    latest_scope = _period_or_latest_before(scope_period_df, selected_period)
    selected_premium_column = thresholds.get("selected_premium_column", PREMIUM_COLUMN)
    selected_premium_short_label = thresholds.get(
        "selected_premium_short_label",
        _premium_basis_short_label(selected_premium_column),
    )
    latest_mapped_premium = (
        latest_scope[selected_premium_column].sum()
        if not latest_scope.empty and selected_premium_column in latest_scope.columns
        else 0
    )
    valid_pocket_count = len(trend_df) if trend_df is not None and not trend_df.empty else 0
    review_df = categorized_df[
        categorized_df["DETECTION_CATEGORY"] == CATEGORY_REVIEW
    ].copy()
    opportunity_df = categorized_df[
        categorized_df["DETECTION_CATEGORY"] == CATEGORY_OPPORTUNITY
    ].copy()
    largest_review = "N/A"
    largest_review_detail = "No Review pockets"
    average_review_change = np.nan
    review_premium = 0.0
    if not review_df.empty:
        highest = _sort_trend_rows(review_df).iloc[0]
        largest_review = highest.get(RISK_CODE_POCKET_COLUMN, highest[RISK_CODE_COLUMN])
        largest_review_detail = (
            f"{highest['TRIGGER_ULR_TYPE']} {_format_signed_pts(highest['TRIGGER_ULR_CHANGE_PTS'])}"
        )
        average_review_change = review_df["TRIGGER_ULR_CHANGE_PTS"].mean()
        review_premium = review_df["LATEST_GWP"].sum()
    opportunity_premium = opportunity_df["LATEST_GWP"].sum() if not opportunity_df.empty else 0.0
    selected_scope_review_share = (
        review_premium / latest_mapped_premium if latest_mapped_premium > 0 else np.nan
    )
    selected_scope_opportunity_share = (
        opportunity_premium / latest_mapped_premium if latest_mapped_premium > 0 else np.nan
    )
    selected_scope_acq_spend = np.nan
    selected_scope_acq_ratio = np.nan
    review_acq_spend = np.nan
    average_review_acq_ratio_change = np.nan
    if acq_scope_period_df is not None and not acq_scope_period_df.empty:
        latest_acq_scope = _period_or_latest_before(acq_scope_period_df, selected_period)
        if not latest_acq_scope.empty:
            selected_scope_acq_spend = pd.to_numeric(
                latest_acq_scope.get(ACQ_COST_SPEND_COLUMN),
                errors="coerce",
            ).sum()
            selected_scope_acq_gwp = pd.to_numeric(
                latest_acq_scope.get(ACQ_WEIGHTED_GWP_COLUMN),
                errors="coerce",
            ).sum()
            selected_scope_acq_ratio = (
                selected_scope_acq_spend / selected_scope_acq_gwp
                if selected_scope_acq_gwp > 0
                else np.nan
            )
    if acq_categorized_df is not None and not acq_categorized_df.empty:
        review_acq_df = acq_categorized_df[
            acq_categorized_df["DETECTION_CATEGORY"] == CATEGORY_REVIEW
        ].copy()
        if not review_acq_df.empty:
            review_acq_spend = pd.to_numeric(
                review_acq_df["LATEST_ACQ_COST_SPEND"], errors="coerce"
            ).sum()
            average_review_acq_ratio_change = pd.to_numeric(
                review_acq_df[ACQ_COST_RATIO_CHANGE_COLUMN], errors="coerce"
            ).mean()
    cards = [
        {
            "label": f"Selected-scope mapped {selected_premium_short_label}",
            "value": format_currency(latest_mapped_premium),
            "detail": "Latest selected accounting period",
        },
        {
            "label": "Valid reserving-segment/risk-code pockets",
            "value": f"{valid_pocket_count:,}",
            "detail": "After display filters",
        },
        {
            "label": f"Review share of selected-scope {selected_premium_short_label}",
            "value": _format_pct(selected_scope_review_share),
            "detail": (
                f"{format_currency(review_premium)} Review {selected_premium_short_label} out of "
                f"{format_currency(latest_mapped_premium)} selected-scope mapped {selected_premium_short_label}"
            ),
        },
        {
            "label": "Largest Review pocket",
            "value": largest_review,
            "detail": largest_review_detail,
        },
        {
            "label": "Average Review ULR movement",
            "value": _format_signed_pts(average_review_change),
            "detail": "Review rows only",
        },
        {
            "label": f"Opportunity share of selected-scope {selected_premium_short_label}",
            "value": _format_pct(selected_scope_opportunity_share),
            "detail": (
                f"{format_currency(opportunity_premium)} Opportunity {selected_premium_short_label} out of "
                f"{format_currency(latest_mapped_premium)} selected-scope mapped {selected_premium_short_label}"
            ),
        },
        {
            "label": "Selected-scope Acq Cost Spend",
            "value": _format_currency_or_na(selected_scope_acq_spend),
            "detail": "Latest selected accounting period",
        },
        {
            "label": "Selected-scope Acq Cost Ratio",
            "value": _format_pct(selected_scope_acq_ratio),
            "detail": "Current acq cost spend divided by current acq weighted GWP",
        },
        {
            "label": "Review Acq Cost Spend",
            "value": _format_currency_or_na(review_acq_spend),
            "detail": "Current acquisition-cost spend for Review rows",
        },
        {
            "label": "Average Review Acq Cost Ratio Movement",
            "value": _format_signed_share_pts(average_review_acq_ratio_change),
            "detail": "Review rows only",
        },
    ]
    _render_card_grid(cards)


def _combined_detection_results(
    trend_df,
    thresholds,
):
    if trend_df.empty:
        return pd.DataFrame()

    visible_categories = _visible_category_order(thresholds)
    source = trend_df.copy()
    source["Category"] = source["DETECTION_CATEGORY"].map(_display_category)
    source = source[source["Category"].isin(visible_categories)].copy()
    if source.empty:
        return pd.DataFrame()

    share_change_values = (
        source[SEGMENT_SHARE_CHANGE_COLUMN]
        if SEGMENT_SHARE_CHANGE_COLUMN in source.columns
        else source["SHARE_CHANGE_PTS"]
    )
    baseline_share_values = (
        source["BASELINE_SEGMENT_SHARE"]
        if "BASELINE_SEGMENT_SHARE" in source.columns
        else source["BASELINE_SHARE"]
    )
    latest_share_values = (
        source["LATEST_SEGMENT_SHARE"]
        if "LATEST_SEGMENT_SHARE" in source.columns
        else source["LATEST_SHARE"]
    )
    output = pd.DataFrame(
        {
            "Category": source["Category"],
            "Risk code": source[RISK_CODE_COLUMN],
            "Reserving segment": source.get(
                RESERVING_SEGMENT_DISPLAY_COLUMN,
                pd.Series("N/A", index=source.index),
            ),
            "Trigger ULR type": source.get(
                "TRIGGER_ULR_TYPE",
                pd.Series("N/A", index=source.index),
            ),
            "ULR movement": source["TRIGGER_ULR_CHANGE_PTS"] * 100,
            "Share movement inside segment": share_change_values * 100,
            "Latest weighted GWP": source["LATEST_GWP"],
            "Current ULR": source["TRIGGER_LATEST_ULR"] * 100,
            "Computed reason": source.get(
                "COMPUTED_REASON",
                pd.Series(index=source.index, dtype=object),
            ),
            "Baseline ULR": source["BASELINE_ULR"] * 100,
            "Baseline share inside segment": baseline_share_values * 100,
            "Current share inside segment": latest_share_values * 100,
            "Baseline portfolio share": source.get(
                "BASELINE_PORTFOLIO_SHARE",
                pd.Series(index=source.index, dtype=float),
            )
            * 100,
            "Latest portfolio share": source.get(
                "LATEST_PORTFOLIO_SHARE",
                pd.Series(index=source.index, dtype=float),
            )
            * 100,
            "Baseline weighted GWP": source["BASELINE_GWP"],
            "Latest weighted GWP detail": source["LATEST_GWP"],
            "GWP change": source["GWP_CHANGE"],
            "Weighted GWP growth %": source["GWP_GROWTH_PCT"] * 100,
            "Trend score": source["TREND_SCORE"],
            "_category_sort": source["Category"].map(_combined_detection_sort),
            "_sort_score": source["TREND_SCORE"].fillna(0),
            "_latest_gwp": source["LATEST_GWP"].fillna(0),
            "_latest_ulr": source["TRIGGER_LATEST_ULR"],
            "_reserving_segment": source.get(
                RESERVING_SEGMENT_COLUMN,
                pd.Series("Unknown", index=source.index),
            ),
            "_risk_code": source.get(
                RISK_CODE_COLUMN,
                pd.Series("", index=source.index),
            ),
        }
    )
    output["Computed reason"] = output["Computed reason"].fillna(
        output["Risk code"].astype(str)
        + " is "
        + output["Category"].astype(str)
        + " based on ULR and share movement direction."
    )
    return output.sort_values(
        ["_category_sort", "_sort_score", "_latest_gwp"],
        ascending=[True, False, False],
    ).reset_index(drop=True)


def _combined_acq_cost_detection_results(
    trend_df,
    thresholds,
):
    if trend_df.empty:
        return pd.DataFrame()

    visible_categories = _visible_acq_category_order(thresholds)
    source = trend_df.copy()
    source["Category"] = source["DETECTION_CATEGORY"].map(_display_category)
    source = source[source["Category"].isin(visible_categories)].copy()
    if source.empty:
        return pd.DataFrame()

    output = pd.DataFrame(
        {
            "Category": source["Category"],
            "Risk code": source[RISK_CODE_COLUMN],
            "Reserving segment": source.get(
                RESERVING_SEGMENT_DISPLAY_COLUMN,
                pd.Series("N/A", index=source.index),
            ),
            "Trigger ULR type": source.get(
                "TRIGGER_ULR_TYPE",
                pd.Series("N/A", index=source.index),
            ),
            "Baseline ULR": source["BASELINE_ULR"] * 100,
            "Current ULR": source["TRIGGER_LATEST_ULR"] * 100,
            "ULR movement": source["TRIGGER_ULR_CHANGE_PTS"] * 100,
            "Baseline acq cost ratio": source["BASELINE_ACQ_COST_RATIO"] * 100,
            "Current acq cost ratio": source["LATEST_ACQ_COST_RATIO"] * 100,
            "Acq cost ratio movement": source[ACQ_COST_RATIO_CHANGE_COLUMN] * 100,
            "Baseline acq cost spend": source["BASELINE_ACQ_COST_SPEND"],
            "Current acq cost spend": source["LATEST_ACQ_COST_SPEND"],
            "Acq cost spend movement": source[ACQ_COST_SPEND_CHANGE_COLUMN],
            "Baseline weighted GWP": source["BASELINE_ACQ_WEIGHTED_GWP"],
            "Current weighted GWP": source["LATEST_ACQ_WEIGHTED_GWP"],
            "GWP movement": source[ACQ_GWP_CHANGE_COLUMN],
            "Classification status": source.get(
                "CLASSIFICATION_STATUS",
                pd.Series("N/A", index=source.index),
            ),
            "Computed reason": source.get(
                "COMPUTED_REASON",
                pd.Series(index=source.index, dtype=object),
            ),
            "Trend score": source["TREND_SCORE"],
            "_category_sort": source["Category"].map(_combined_detection_sort),
            "_sort_score": source["TREND_SCORE"].fillna(0),
            "_latest_acq_cost_spend": source["LATEST_ACQ_COST_SPEND"].fillna(0),
            "_latest_ulr": source["TRIGGER_LATEST_ULR"],
            "_reserving_segment": source.get(
                RESERVING_SEGMENT_COLUMN,
                pd.Series("Unknown", index=source.index),
            ),
            "_risk_code": source.get(
                RISK_CODE_COLUMN,
                pd.Series("", index=source.index),
            ),
        }
    )
    output["Computed reason"] = output["Computed reason"].fillna(
        output["Risk code"].astype(str)
        + " is "
        + output["Category"].astype(str)
        + " based on ULR and acquisition-cost ratio movement direction."
    )
    return output.sort_values(
        ["_category_sort", "_sort_score", "_latest_acq_cost_spend"],
        ascending=[True, False, False],
    ).reset_index(drop=True)


def _headline_detection_category(row):
    detection_category = row.get("DETECTION_CATEGORY")
    return _display_category(detection_category)


def _display_category(category):
    if category in CATEGORY_ORDER:
        return category
    if category in {CATEGORY_NEUTRAL, CATEGORY_OTHER}:
        return CATEGORY_OTHER
    return CATEGORY_OTHER


def _combined_detection_sort(category):
    return CATEGORY_SORT.get(category, 99)


def _combined_detection_score(row, category):
    return row.get("TREND_SCORE", 0) if pd.notna(row.get("TREND_SCORE")) else 0


def _short_detection_reason(row, category, fallback_reason, thresholds):
    if fallback_reason:
        return fallback_reason
    risk_code = row.get(RISK_CODE_POCKET_COLUMN) or row.get(RISK_CODE_COLUMN, "Risk code")
    return f"{risk_code} is {category} based on ULR and share movement direction."


def _format_score(value):
    return "N/A" if value is None or pd.isna(value) else f"{value:.1f}"


def _format_bool_flag(value):
    if value is None or pd.isna(value):
        return "N/A"
    return "Yes" if bool(value) else "No"


def _risk_code_detection_display_columns():
    return [
        "Category",
        "Risk code",
        "Reserving segment",
        "Trigger ULR type",
        "Baseline ULR",
        "Current ULR",
        "ULR movement",
        "Baseline share inside segment",
        "Current share inside segment",
        "Share movement inside segment",
        "Baseline portfolio share",
        "Latest portfolio share",
        "Baseline weighted GWP",
        "Latest weighted GWP detail",
        "GWP change",
        "Weighted GWP growth %",
        "Computed reason",
    ]


def _acq_cost_detection_display_columns():
    return [
        "Category",
        "Risk code",
        "Reserving segment",
        "Trigger ULR type",
        "Baseline ULR",
        "Current ULR",
        "ULR movement",
        "Baseline acq cost ratio",
        "Current acq cost ratio",
        "Acq cost ratio movement",
        "Baseline acq cost spend",
        "Current acq cost spend",
        "Acq cost spend movement",
        "Baseline weighted GWP",
        "Current weighted GWP",
        "GWP movement",
        "Classification status",
        "Computed reason",
    ]


def _detection_table_premium_column_renames(filters):
    short_label = (filters or {}).get("selected_premium_short_label", "GWP")
    return {
        "Latest weighted GWP detail": f"Latest weighted {short_label}",
        "Baseline weighted GWP": f"Baseline weighted {short_label}",
        "Latest weighted GWP": f"Latest weighted {short_label}",
        "Current weighted GWP": f"Current weighted {short_label}",
        "GWP change": f"{short_label} movement",
        "GWP movement": f"{short_label} movement",
        "Weighted GWP growth %": f"Weighted {short_label} growth %",
    }


def _render_detection_summary(
    detection_df,
    thresholds,
    start_period_label,
    selected_period_label,
):
    if detection_df.empty:
        _render_headline_detection_cards(detection_df, thresholds)
        st.markdown("**Premium movement table**")
        st.info("No segment/risk-code pocket movements match the selected display filters.")
        return pd.DataFrame(), None

    _render_headline_detection_cards(detection_df, thresholds)
    st.markdown("**Premium movement table**")

    table_df = detection_df.copy()

    display_columns = _risk_code_detection_display_columns()

    if table_df.empty:
        st.info("No movement rows match the visible display filters.")
        return pd.DataFrame(), None

    display_df = table_df[display_columns].rename(
        columns=_detection_table_premium_column_renames(thresholds)
    )
    unfiltered_row_count = len(display_df)
    display_df = _render_detection_table_filters(display_df)
    if display_df.empty:
        st.info("No detection rows match the selected table filters.")
        return pd.DataFrame(), None

    selected_row_position = None
    with st.container():
        st.caption(
            "Showing 10 visible rows at a time; use the visible scrollbars to review "
            f"{len(display_df):,} of {unfiltered_row_count:,} rows and all columns."
        )
        st.markdown(
            '<div class="trend-detection-table-shell">',
            unsafe_allow_html=True,
        )
        selected_row_position = _render_selectable_detection_dataframe(
            _style_detection_display_table(display_df),
            display_df,
            height=_detection_table_height(display_df),
            column_config=_detection_table_column_config(),
            key="risk_code_trend_premium_movement_table",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    visible_detection_df = table_df.loc[display_df.index].copy()
    selected_index = _selected_visible_row_index(
        visible_detection_df,
        selected_row_position,
    )
    return visible_detection_df, selected_index


def _render_acq_cost_movement_summary(
    detection_df,
    thresholds,
    start_period_label,
    selected_period_label,
    source_available=True,
):
    _render_acq_headline_detection_cards(detection_df, thresholds)
    st.markdown("**Acquisition-cost movement table**")
    if not source_available:
        st.info(
            f"{ACQ_COST_RISK_CODE_ULR_DATASET} is not available in this local/offline context. "
            "Live Dataiku can load the dataset by name when connected."
        )
        return pd.DataFrame(), None
    if detection_df.empty:
        st.info("No acquisition-cost movement rows match the selected display filters.")
        return pd.DataFrame(), None

    table_df = detection_df.copy()
    display_columns = _acq_cost_detection_display_columns()
    display_df = table_df[display_columns]
    display_df = display_df.rename(
        columns=_detection_table_premium_column_renames(thresholds)
    )
    unfiltered_row_count = len(display_df)
    display_df = _render_detection_table_filters(
        display_df,
        filter_columns_key="risk_code_trend_acq_detection_table_filter_columns",
        key_prefix="risk_code_trend_acq_detection_table_filter",
    )
    if display_df.empty:
        st.info("No acquisition-cost detection rows match the selected table filters.")
        return pd.DataFrame(), None

    selected_row_position = None
    with st.container():
        st.caption(
            "Showing 10 visible rows at a time; use the visible scrollbars to review "
            f"{len(display_df):,} of {unfiltered_row_count:,} acquisition-cost rows and all columns."
        )
        st.markdown(
            '<div class="trend-detection-table-shell">',
            unsafe_allow_html=True,
        )
        selected_row_position = _render_selectable_detection_dataframe(
            _style_detection_display_table(display_df),
            display_df,
            height=_detection_table_height(display_df),
            column_config=_detection_table_column_config(),
            key="risk_code_trend_acq_movement_table",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    visible_detection_df = table_df.loc[display_df.index].copy()
    selected_index = _selected_visible_row_index(
        visible_detection_df,
        selected_row_position,
    )
    return visible_detection_df, selected_index


def _render_selectable_detection_dataframe(
    styled_df,
    display_df,
    height,
    column_config,
    key,
):
    kwargs = dict(
        hide_index=True,
        use_container_width=True,
        height=height,
        column_config=column_config,
    )
    try:
        event = st.dataframe(
            styled_df,
            key=key,
            on_select="rerun",
            selection_mode="single-row",
            **kwargs,
        )
    except TypeError:
        st.dataframe(styled_df, **kwargs)
        return None

    selected_rows = _dataframe_selected_rows(event)
    if not selected_rows:
        return None
    selected_position = selected_rows[0]
    if selected_position is None or selected_position < 0:
        return None
    if selected_position >= len(display_df):
        return None
    return int(selected_position)


def _dataframe_selected_rows(event):
    if event is None:
        return []
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if selection is None:
        return []
    if isinstance(selection, dict):
        return selection.get("rows", []) or []
    return getattr(selection, "rows", []) or []


def _selected_visible_row_index(visible_df, selected_row_position):
    if visible_df is None or visible_df.empty:
        return None
    if selected_row_position is None:
        return None
    if selected_row_position < 0 or selected_row_position >= len(visible_df):
        return None
    return visible_df.index[selected_row_position]


def _render_detection_table_filters(
    display_df,
    filter_columns_key="risk_code_trend_detection_table_filter_columns",
    key_prefix="risk_code_trend_detection_table_filter",
):
    if display_df.empty:
        return display_df

    filtered_df = display_df.copy()
    with st.expander("Table column filters", expanded=False):
        saved_columns = st.session_state.get(filter_columns_key, [])
        valid_saved_columns = [
            column for column in saved_columns if column in display_df.columns
        ]
        if saved_columns != valid_saved_columns:
            st.session_state[filter_columns_key] = valid_saved_columns
        selected_columns = st.multiselect(
            "Filter by columns",
            options=list(display_df.columns),
            key=filter_columns_key,
            help="Choose one or more visible table columns, then select values or type text to filter rows.",
        )
        for column in selected_columns:
            filtered_df = _apply_detection_table_column_filter(
                filtered_df,
                column,
                key_prefix=key_prefix,
            )
    return filtered_df


def _apply_detection_table_column_filter(
    display_df,
    column,
    key_prefix="risk_code_trend_detection_table_filter",
):
    if column not in display_df.columns or display_df.empty:
        return display_df

    filter_key = _detection_table_filter_key(column, key_prefix=key_prefix)
    if _is_detection_table_numeric_filter_column(column):
        return _apply_detection_table_numeric_filter(
            display_df,
            column,
            display_df[column],
            filter_key,
        )

    values = display_df[column].fillna("N/A").astype(str)
    unique_values = sorted(values.unique(), key=lambda value: value.lower())
    if len(unique_values) <= 200:
        values_key = f"{filter_key}_values"
        saved_values = st.session_state.get(values_key, [])
        valid_saved_values = [value for value in saved_values if value in unique_values]
        if saved_values != valid_saved_values:
            st.session_state[values_key] = valid_saved_values
        selected_values = st.multiselect(
            f"{column} values",
            options=unique_values,
            key=values_key,
            help="Leave empty to keep all values for this column.",
        )
        if selected_values:
            return display_df[values.isin(selected_values)].copy()
        return display_df

    search_text = st.text_input(
        f"{column} contains",
        value="",
        key=f"{filter_key}_contains",
        help="Case-insensitive text filter for this column.",
    ).strip()
    if search_text:
        return display_df[
            values.str.contains(search_text, case=False, na=False, regex=False)
        ].copy()
    return display_df


def _is_detection_table_numeric_filter_column(column):
    return column in _detection_table_numeric_filter_columns()


def _detection_table_numeric_filter_columns():
    return {
        "Baseline ULR",
        "Current ULR",
        "ULR movement",
        "Baseline share inside segment",
        "Current share inside segment",
        "Share movement inside segment",
        "Baseline portfolio share",
        "Latest portfolio share",
        "Baseline weighted GWP",
        "Latest weighted GWP",
        "Current weighted GWP",
        "GWP change",
        "GWP movement",
        "Weighted GWP growth %",
        "Baseline weighted GEP",
        "Latest weighted GEP",
        "Current weighted GEP",
        "GEP change",
        "GEP movement",
        "Weighted GEP growth %",
        "Baseline weighted NWP",
        "Latest weighted NWP",
        "Current weighted NWP",
        "NWP change",
        "NWP movement",
        "Weighted NWP growth %",
        "Baseline weighted NEP",
        "Latest weighted NEP",
        "Current weighted NEP",
        "NEP change",
        "NEP movement",
        "Weighted NEP growth %",
        "Baseline acq cost ratio",
        "Current acq cost ratio",
        "Acq cost ratio movement",
        "Baseline acq cost spend",
        "Current acq cost spend",
        "Acq cost spend movement",
    }


def _apply_detection_table_numeric_filter(display_df, column, values, filter_key):
    numeric_values = pd.to_numeric(values, errors="coerce")
    if numeric_values.isna().all():
        numeric_values = values.map(_numeric_value_from_display_text)
        numeric_values = pd.to_numeric(numeric_values, errors="coerce")
    valid_values = numeric_values.dropna()
    if valid_values.empty:
        st.info(f"No numeric values are available for {column}.")
        return display_df

    operator_key = f"{filter_key}_operator"
    threshold_key = f"{filter_key}_threshold"
    second_threshold_key = f"{filter_key}_second_threshold"

    st.markdown(
        _numeric_filter_detail_html(column, valid_values),
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([0.9, 1.1, 1.1])
    with col1:
        operator = st.selectbox(
            "Operator",
            options=[">=", "<=", ">", "<", "=", "Between"],
            key=operator_key,
            help=_numeric_filter_help_text(column),
        )
    with col2:
        threshold_text = st.text_input(
            "Threshold",
            value="",
            key=threshold_key,
            help=_numeric_filter_help_text(column),
        ).strip()
    second_threshold_text = ""
    if operator == "Between":
        with col3:
            second_threshold_text = st.text_input(
                "Upper threshold",
                value="",
                key=second_threshold_key,
                help="Rows are kept when the value is between the two thresholds, inclusive.",
            ).strip()

    if not threshold_text:
        return display_df

    threshold = _parse_detection_table_numeric_threshold(threshold_text, column)
    if threshold is None:
        st.warning(f"Enter a numeric threshold for {column}.")
        return display_df

    if operator == "Between":
        if not second_threshold_text:
            return display_df
        second_threshold = _parse_detection_table_numeric_threshold(
            second_threshold_text,
            column,
        )
        if second_threshold is None:
            st.warning(f"Enter a numeric upper threshold for {column}.")
            return display_df
        lower, upper = sorted([threshold, second_threshold])
        mask = numeric_values.between(lower, upper, inclusive="both")
    elif operator == ">=":
        mask = numeric_values >= threshold
    elif operator == "<=":
        mask = numeric_values <= threshold
    elif operator == ">":
        mask = numeric_values > threshold
    elif operator == "<":
        mask = numeric_values < threshold
    else:
        mask = pd.Series(
            np.isclose(numeric_values, threshold, rtol=0, atol=0.000001),
            index=display_df.index,
        ) & numeric_values.notna()

    return display_df[mask.fillna(False)].copy()


def _parse_detection_table_numeric_threshold(value, column=None):
    if value is None:
        return None
    text_value = str(value).strip()
    if not text_value:
        return None
    if _is_detection_table_currency_filter_column(column):
        return _parse_detection_table_currency_threshold(text_value)
    numeric_value = _numeric_value_from_display_text(text_value)
    return numeric_value


def _parse_detection_table_currency_threshold(value):
    text_value = (
        str(value)
        .strip()
        .lower()
        .replace("$", "")
        .replace(",", "")
    )
    if not text_value:
        return None
    multiplier = 1.0
    if text_value.endswith("bn"):
        multiplier = 1_000_000_000.0
        text_value = text_value[:-2].strip()
    elif text_value.endswith("m"):
        multiplier = 1_000_000.0
        text_value = text_value[:-1].strip()
    try:
        return float(text_value) * multiplier
    except ValueError:
        return None


def _is_detection_table_currency_filter_column(column):
    return column in {
        "Baseline weighted GWP",
        "Latest weighted GWP",
        "Current weighted GWP",
        "GWP change",
        "GWP movement",
        "Baseline weighted GEP",
        "Latest weighted GEP",
        "Current weighted GEP",
        "GEP change",
        "GEP movement",
        "Baseline weighted NWP",
        "Latest weighted NWP",
        "Current weighted NWP",
        "NWP change",
        "NWP movement",
        "Baseline weighted NEP",
        "Latest weighted NEP",
        "Current weighted NEP",
        "NEP change",
        "NEP movement",
        "Baseline acq cost spend",
        "Current acq cost spend",
        "Acq cost spend movement",
    }


def _is_plain_numeric_threshold(value):
    text_value = str(value).strip().lower()
    if not text_value:
        return False
    if any(token in text_value for token in ("$", ",", "m", "bn", "%", "pts")):
        return False
    try:
        float(text_value)
    except ValueError:
        return False
    return True


def _numeric_filter_help_text(column):
    if _is_detection_table_currency_filter_column(column):
        return "For currency columns, plain numbers are raw dollars. Use 25m for $25m or 1.5bn for $1.5bn."
    if (
        "ULR" in column
        or "share" in column.lower()
        or "growth" in column.lower()
        or "ratio" in column.lower()
    ):
        return "Use displayed percent values. Example: enter 15 for 15%."
    return "Enter a numeric threshold using the same units shown in the table."


def _numeric_filter_detail_html(column, valid_values):
    minimum = valid_values.min()
    maximum = valid_values.max()
    return (
        "<div class='trend-numeric-filter-detail'>"
        "<span class='trend-numeric-filter-title'>{column}</span>"
        "<span>Available range: <b>{minimum}</b> to <b>{maximum}</b></span>"
        "<span>{instructions}</span>"
        "</div>"
    ).format(
        column=html.escape(str(column)),
        minimum=html.escape(_format_detection_filter_numeric_value(column, minimum)),
        maximum=html.escape(_format_detection_filter_numeric_value(column, maximum)),
        instructions=html.escape(_numeric_filter_help_text(column)),
    )


def _format_detection_filter_numeric_value(column, value):
    if value is None or pd.isna(value):
        return "N/A"
    value = float(value)
    if _is_detection_table_currency_filter_column(column):
        if column in {
            "GWP change",
            "GWP movement",
            "GEP change",
            "GEP movement",
            "NWP change",
            "NWP movement",
            "NEP change",
            "NEP movement",
            "Acq cost spend movement",
        }:
            return _format_signed_display_currency(value)
        return _format_display_currency(value)
    if column in {"ULR movement"}:
        return _format_adaptive_points(value, min_decimals=2, max_decimals=2)
    if column in {"Share movement inside segment", "Acq cost ratio movement"}:
        return _format_adaptive_points(value, min_decimals=2, max_decimals=2)
    if column in {
        "Baseline ULR",
        "Current ULR",
        "Weighted GWP growth %",
        "Weighted GEP growth %",
        "Weighted NWP growth %",
        "Weighted NEP growth %",
        "Baseline acq cost ratio",
        "Current acq cost ratio",
    }:
        return _format_adaptive_percent(value, min_decimals=4, max_decimals=6)
    if "share" in column.lower() or "ratio" in column.lower():
        return _format_adaptive_percent(value, min_decimals=4, max_decimals=6)
    return f"{value:,.2f}"


def _detection_table_filter_key(
    column,
    key_prefix="risk_code_trend_detection_table_filter",
):
    key = "".join(
        character.lower() if character.isalnum() else "_"
        for character in str(column)
    ).strip("_")
    return f"{key_prefix}_{key or 'column'}"


def _style_detection_display_table(display_df):
    return (
        display_df.style
        .apply(_detection_table_row_styles, axis=1)
        .format(_detection_table_formatters(), na_rep="N/A")
    )


def _detection_table_row_styles(row):
    return [
        _detection_table_cell_style(column, row[column])
        for column in row.index
    ]


def _detection_table_column_config():
    return {
        column: st.column_config.Column(width=width)
        for column, width in _detection_table_column_widths().items()
    }


def _detection_table_formatters():
    return {
        "Baseline ULR": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Current ULR": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "ULR movement": lambda value: _format_adaptive_points(
            value, min_decimals=2, max_decimals=2
        ),
        "Baseline share inside segment": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Current share inside segment": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Share movement inside segment": lambda value: _format_adaptive_points(
            value, min_decimals=2, max_decimals=2
        ),
        "Baseline portfolio share": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Latest portfolio share": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Baseline weighted GWP": _format_display_currency,
        "Latest weighted GWP": _format_display_currency,
        "Current weighted GWP": _format_display_currency,
        "GWP change": _format_signed_display_currency,
        "GWP movement": _format_signed_display_currency,
        "Weighted GWP growth %": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Baseline weighted GEP": _format_display_currency,
        "Latest weighted GEP": _format_display_currency,
        "Current weighted GEP": _format_display_currency,
        "GEP change": _format_signed_display_currency,
        "GEP movement": _format_signed_display_currency,
        "Weighted GEP growth %": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Baseline weighted NWP": _format_display_currency,
        "Latest weighted NWP": _format_display_currency,
        "Current weighted NWP": _format_display_currency,
        "NWP change": _format_signed_display_currency,
        "NWP movement": _format_signed_display_currency,
        "Weighted NWP growth %": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Baseline weighted NEP": _format_display_currency,
        "Latest weighted NEP": _format_display_currency,
        "Current weighted NEP": _format_display_currency,
        "NEP change": _format_signed_display_currency,
        "NEP movement": _format_signed_display_currency,
        "Weighted NEP growth %": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Baseline acq cost ratio": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Current acq cost ratio": lambda value: _format_adaptive_percent(
            value, min_decimals=4, max_decimals=6
        ),
        "Acq cost ratio movement": lambda value: _format_adaptive_points(
            value, min_decimals=2, max_decimals=2
        ),
        "Baseline acq cost spend": _format_display_currency,
        "Current acq cost spend": _format_display_currency,
        "Acq cost spend movement": _format_signed_display_currency,
    }


def _render_detection_html_table(display_df):
    st.markdown(
        _detection_table_html(display_df),
        unsafe_allow_html=True,
    )


def _detection_table_height(display_df):
    visible_rows = min(max(len(display_df), 2), 10)
    return 44 + visible_rows * 31


def _detection_table_html(display_df):
    column_widths = _detection_table_column_widths()
    header_html = "".join(
        "<th style='width:{width}px;min-width:{width}px;max-width:{width}px' "
        "title='{title}'>{label}</th>".format(
            width=column_widths.get(column, 120),
            title=html.escape(str(column)),
            label=html.escape(str(column)),
        )
        for column in display_df.columns
    )
    rows_html = []
    for _, row in display_df.iterrows():
        cell_html = []
        for column in display_df.columns:
            value = row[column]
            cell_html.append(
                "<td style='{style}' title='{title}'>{value}</td>".format(
                    style=_detection_table_cell_style(column, value),
                    title=html.escape(str(value)),
                    value=html.escape(str(value)),
                )
            )
        rows_html.append("<tr>" + "".join(cell_html) + "</tr>")

    table_width = sum(column_widths.get(column, 120) for column in display_df.columns)
    table_height = _detection_table_height(display_df)
    return (
        "<div class='trend-html-table-scroll' style='max-height:{height}px;'>"
        "<table class='trend-html-detection-table' style='min-width:{width}px;'>"
        "<thead><tr>{header}</tr></thead>"
        "<tbody>{rows}</tbody>"
        "</table>"
        "</div>"
    ).format(
        height=table_height,
        width=table_width,
        header=header_html,
        rows="".join(rows_html),
    )

def _detection_table_column_widths():
    return {
        "Category": 82,
        "Risk code": 56,
        "Reserving segment": 160,
        "Trigger ULR type": 130,
        "Baseline ULR": 104,
        "Current ULR": 104,
        "ULR movement": 112,
        "Baseline share inside segment": 154,
        "Current share inside segment": 136,
        "Share movement inside segment": 120,
        "Baseline portfolio share": 146,
        "Latest portfolio share": 140,
        "Baseline weighted GWP": 142,
        "Latest weighted GWP": 130,
        "Current weighted GWP": 138,
        "GWP change": 110,
        "GWP movement": 112,
        "Weighted GWP growth %": 120,
        "Baseline weighted GEP": 142,
        "Latest weighted GEP": 130,
        "Current weighted GEP": 138,
        "GEP change": 110,
        "GEP movement": 112,
        "Weighted GEP growth %": 120,
        "Baseline weighted NWP": 142,
        "Latest weighted NWP": 130,
        "Current weighted NWP": 138,
        "NWP change": 110,
        "NWP movement": 112,
        "Weighted NWP growth %": 120,
        "Baseline weighted NEP": 142,
        "Latest weighted NEP": 130,
        "Current weighted NEP": 138,
        "NEP change": 110,
        "NEP movement": 112,
        "Weighted NEP growth %": 120,
        "Baseline acq cost ratio": 142,
        "Current acq cost ratio": 136,
        "Acq cost ratio movement": 128,
        "Baseline acq cost spend": 150,
        "Current acq cost spend": 144,
        "Acq cost spend movement": 142,
        "Classification status": 168,
        "Computed reason": 360,
    }


def _detection_table_cell_style(column, value):
    style = (
        "border:1px solid #94a3b8;padding:6px 8px;color:#111827;"
        "background-color:#ffffff;white-space:nowrap;overflow:hidden;"
        "text-overflow:ellipsis;"
    )
    if column == "Category":
        return style + _category_table_cell_style(value)
    if column in {
        "ULR movement",
        "Share movement inside segment",
        "GWP change",
        "GEP change",
        "NWP change",
        "NEP change",
        "Acq cost ratio movement",
        "Acq cost spend movement",
        "GWP movement",
        "GEP movement",
        "NWP movement",
        "NEP movement",
    }:
        return style + _points_table_cell_style(value)
    if column in {
        "Baseline ULR",
        "Current ULR",
        "Baseline share inside segment",
        "Current share inside segment",
        "Baseline portfolio share",
        "Latest portfolio share",
        "Baseline weighted GWP",
        "Latest weighted GWP",
        "Current weighted GWP",
        "Weighted GWP growth %",
        "Baseline weighted GEP",
        "Latest weighted GEP",
        "Current weighted GEP",
        "Weighted GEP growth %",
        "Baseline weighted NWP",
        "Latest weighted NWP",
        "Current weighted NWP",
        "Weighted NWP growth %",
        "Baseline weighted NEP",
        "Latest weighted NEP",
        "Current weighted NEP",
        "Weighted NEP growth %",
        "Baseline acq cost ratio",
        "Current acq cost ratio",
        "Baseline acq cost spend",
        "Current acq cost spend",
    }:
        return style + "text-align:right;"
    return style


def _category_table_cell_style(category):
    styles = {
        CATEGORY_REVIEW: "background-color:#fee2e2;color:#111827;font-weight:700;",
        CATEGORY_OPPORTUNITY: "background-color:#f3e8ff;color:#111827;font-weight:700;",
        CATEGORY_DISCIPLINE: "background-color:#dcfce7;color:#111827;font-weight:700;",
        CATEGORY_GROWTH: "background-color:#dbeafe;color:#111827;font-weight:700;",
    }
    return styles.get(category, "background-color:#f1f5f9;color:#111827;font-weight:700;")


def _severity_table_cell_style(severity):
    styles = {
        "High": "background-color:#fee2e2;color:#111827;font-weight:700;text-align:center;",
        "Medium": "background-color:#fef3c7;color:#111827;font-weight:700;text-align:center;",
        "Low": "background-color:#d1fae5;color:#111827;font-weight:700;text-align:center;",
    }
    return styles.get(severity, "background-color:#f8fafc;color:#111827;text-align:center;")


def _points_table_cell_style(value):
    numeric_value = _numeric_value_from_display_text(value)
    base_style = "font-weight:700;text-align:right;border:1px solid #d6dee8;"
    if numeric_value is None:
        return f"{base_style}background-color:#f8fafc;color:#475569;"
    if numeric_value > 0:
        return f"{base_style}background-color:#fee2e2;color:#991b1b;"
    if numeric_value < 0:
        return f"{base_style}background-color:#dcfce7;color:#166534;"
    return f"{base_style}background-color:#f1f5f9;color:#334155;"


def _numeric_value_from_display_text(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text_value = str(value).strip()
    if not text_value or text_value.upper() == "N/A":
        return None
    cleaned = (
        text_value.replace("$", "")
        .replace(",", "")
        .replace("pts", "")
        .replace("%", "")
        .strip()
    )
    multiplier = 1.0
    if cleaned.lower().endswith("bn"):
        multiplier = 1_000_000_000.0
        cleaned = cleaned[:-2].strip()
    elif cleaned.lower().endswith("m"):
        multiplier = 1_000_000.0
        cleaned = cleaned[:-1].strip()
    try:
        return float(cleaned) * multiplier
    except ValueError:
        return None


def _format_adaptive_percent(value, min_decimals=3, max_decimals=6):
    numeric_value = _numeric_value_from_display_text(value)
    if numeric_value is None:
        return "N/A"
    return (
        _format_adaptive_number(
            numeric_value,
            min_decimals=min_decimals,
            max_decimals=max_decimals,
        )
        + "%"
    )


def _format_adaptive_points(value, min_decimals=3, max_decimals=6):
    numeric_value = _numeric_value_from_display_text(value)
    if numeric_value is None:
        return "N/A"
    return (
        _format_adaptive_number(
            numeric_value,
            min_decimals=min_decimals,
            max_decimals=max_decimals,
            signed=True,
        )
        + "%"
    )


def _format_adaptive_number(
    value,
    min_decimals=3,
    max_decimals=6,
    signed=False,
):
    numeric_value = float(value)
    precision = min_decimals
    while (
        numeric_value != 0
        and round(abs(numeric_value), precision) == 0
        and precision < max_decimals
    ):
        precision += 1
    sign = "+" if signed else ""
    return f"{numeric_value:{sign},.{precision}f}"


def _format_display_currency(value):
    numeric_value = _numeric_value_from_display_text(value)
    if numeric_value is None:
        return "N/A"
    sign = "-" if numeric_value < 0 else ""
    abs_value = abs(numeric_value)
    if abs_value >= 1_000_000_000:
        return f"{sign}${_format_currency_scaled_value(abs_value / 1_000_000_000)}bn"
    if abs_value >= 1_000_000:
        return f"{sign}${_format_currency_scaled_value(abs_value / 1_000_000)}m"
    return f"{sign}${abs_value:,.0f}"


def _format_signed_display_currency(value):
    numeric_value = _numeric_value_from_display_text(value)
    if numeric_value is None:
        return "N/A"
    if numeric_value > 0:
        return "+" + _format_display_currency(numeric_value)
    if numeric_value < 0:
        return "-" + _format_display_currency(abs(numeric_value))
    return _format_display_currency(0)


def _format_currency_scaled_value(value):
    if value >= 100:
        return f"{value:,.0f}"
    if value >= 10:
        return f"{value:,.1f}"
    return f"{value:,.2f}"


def _render_headline_detection_cards(detection_df, thresholds):
    selected_scope_premium = float(thresholds.get("selected_scope_current_gwp", 0.0) or 0.0)
    premium_short_label = (thresholds or {}).get("selected_premium_short_label", "GWP")
    premium_label = (thresholds or {}).get("selected_premium_label", "weighted GWP")
    cards = []
    for category in _visible_category_order(thresholds):
        if detection_df.empty or "Category" not in detection_df.columns:
            category_df = pd.DataFrame()
        else:
            category_df = detection_df[detection_df["Category"].eq(category)].copy()
        latest_gwp = (
            pd.to_numeric(category_df.get("_latest_gwp"), errors="coerce").fillna(0).sum()
            if not category_df.empty
            else 0.0
        )
        cards.append(
            {
                "label": category,
                "value": f"{len(category_df):,}",
                "detail_html": _movement_card_detail_html(
                    category,
                    latest_gwp,
                    selected_scope_premium,
                    premium_label,
                    premium_short_label,
                ),
                "accent": CATEGORY_COLORS[category],
            }
        )
    _render_card_grid(cards)


def _movement_card_detail_html(
    category,
    latest_premium,
    selected_scope_premium,
    premium_label="weighted GWP",
    premium_short_label="GWP",
):
    rule, meaning = _movement_card_text(category)
    share = latest_premium / selected_scope_premium if selected_scope_premium > 0 else np.nan
    rows = [
        f"<div class='trend-rule-title'>{html.escape(rule)}</div>",
        f"<div>{html.escape(meaning)}</div>",
        f"<div>Current {html.escape(premium_label)}: <b>{html.escape(format_currency(latest_premium))}</b></div>",
        f"<div>Share of selected-scope {html.escape(premium_short_label)}: <b>{html.escape(_format_pct(share))}</b></div>",
    ]
    return "".join(rows)


def _movement_card_text(category):
    text = {
        CATEGORY_REVIEW: (
            "ULR up + share up",
            "Performance worsened and exposure increased.",
        ),
        CATEGORY_OPPORTUNITY: (
            "ULR down + share down",
            "Performance improved but exposure reduced.",
        ),
        CATEGORY_DISCIPLINE: (
            "ULR up + share down",
            "Performance worsened and exposure reduced.",
        ),
        CATEGORY_GROWTH: (
            "ULR down + share up",
            "Performance improved and exposure increased.",
        ),
        CATEGORY_OTHER: (
            "No clear movement bucket",
            "ULR or share movement is flat, missing, or unavailable.",
        ),
    }
    return text.get(category, ("No clear movement bucket", "No main bucket."))


def _render_acq_headline_detection_cards(detection_df, thresholds):
    selected_scope_spend = float(
        thresholds.get("selected_scope_current_acq_spend", 0.0) or 0.0
    )
    cards = []
    for category in _visible_acq_category_order(thresholds):
        if detection_df.empty or "Category" not in detection_df.columns:
            category_df = pd.DataFrame()
        else:
            category_df = detection_df[detection_df["Category"].eq(category)].copy()
        latest_spend = (
            pd.to_numeric(
                category_df.get("_latest_acq_cost_spend"),
                errors="coerce",
            )
            .fillna(0)
            .sum()
            if not category_df.empty
            else 0.0
        )
        cards.append(
            {
                "label": category,
                "value": f"{len(category_df):,}",
                "detail_html": _acq_movement_card_detail_html(
                    category,
                    latest_spend,
                    selected_scope_spend,
                ),
                "accent": CATEGORY_COLORS[category],
            }
        )
    _render_card_grid(cards)


def _acq_movement_card_detail_html(category, latest_spend, selected_scope_spend):
    rule, meaning = _acq_movement_card_text(category)
    share = latest_spend / selected_scope_spend if selected_scope_spend > 0 else np.nan
    rows = [
        f"<div class='trend-rule-title'>{html.escape(rule)}</div>",
        f"<div>{html.escape(meaning)}</div>",
        f"<div>Current weighted acq cost spend: <b>{html.escape(format_currency(latest_spend))}</b></div>",
        f"<div>Share of selected-scope acq spend: <b>{html.escape(_format_pct(share))}</b></div>",
    ]
    return "".join(rows)


def _acq_movement_card_text(category):
    text = {
        CATEGORY_REVIEW: (
            "ULR up + acq cost ratio up",
            "Performance worsened and acquisition-cost ratio increased.",
        ),
        CATEGORY_OPPORTUNITY: (
            "ULR down + acq cost ratio down",
            "Performance improved and acquisition-cost ratio reduced.",
        ),
        CATEGORY_DISCIPLINE: (
            "ULR up + acq cost ratio down",
            "Performance worsened while acquisition-cost ratio reduced.",
        ),
        CATEGORY_GROWTH: (
            "ULR down + acq cost ratio up",
            "Performance improved while acquisition-cost ratio increased.",
        ),
        CATEGORY_OTHER: (
            "No clear acq-cost movement bucket",
            "Movement is flat, missing, invalid, unmapped, or non-classifiable.",
        ),
    }
    return text.get(category, ("No clear acq-cost movement bucket", "No main bucket."))



def _render_selected_risk_code_evidence(
    scope_period_df,
    trend_df,
    detection_results_df,
    selected_ulr_columns,
    selected_period,
    lookback_start_period,
    thresholds,
):
    evidence_options_df = _all_evidence_options(trend_df, detection_results_df)
    if evidence_options_df.empty:
        st.info("No classified risk-code pockets are available for the selected filters.")
        return None

    available_categories = [
        category
        for category in _evidence_category_order()
        if category in set(evidence_options_df["Category"])
    ]
    if not available_categories:
        st.info("No classified risk-code pockets are available for the selected filters.")
        return None

    category_key = "risk_code_trend_selected_evidence_category"
    if st.session_state.get(category_key) not in available_categories:
        st.session_state[category_key] = available_categories[0]
    selected_evidence_category = st.selectbox(
        "Movement bucket",
        options=available_categories,
        index=available_categories.index(st.session_state[category_key]),
        key=category_key,
    )
    evidence_options_df = evidence_options_df[
        evidence_options_df["Category"].eq(selected_evidence_category)
    ].copy()
    if evidence_options_df.empty:
        st.info(
            "No classified risk-code pockets are available for "
            f"{selected_evidence_category}."
        )
        return None

    options = [
        (row["_reserving_segment"], row["_risk_code"])
        for _, row in evidence_options_df.iterrows()
    ]
    default_pocket = options[0]
    pocket_key = "risk_code_trend_selected_evidence_code"
    if st.session_state.get(pocket_key) not in options:
        st.session_state[pocket_key] = default_pocket

    selected_pocket = st.selectbox(
        "Select risk-code pocket",
        options=options,
        index=options.index(st.session_state[pocket_key]),
        format_func=_format_risk_code_first_pocket_key,
        key=pocket_key,
    )
    selected_segment, selected_risk_code = selected_pocket
    trend_row = _trend_row_for_pocket(trend_df, selected_pocket)
    category = _evidence_category(trend_row) if trend_row is not None else "N/A"
    trigger_col = (
        trend_row["TRIGGER_ULR_COLUMN"]
        if trend_row is not None and "TRIGGER_ULR_COLUMN" in trend_row.index
        else selected_ulr_columns[0]
    )
    trigger_type = (
        trend_row["TRIGGER_ULR_TYPE"]
        if trend_row is not None and "TRIGGER_ULR_TYPE" in trend_row.index
        else _ulr_view_label_for_column(selected_ulr_columns[0])
    )
    fig = plot_selected_risk_code_evidence(
        scope_period_df,
        selected_risk_code,
        selected_segment,
        selected_ulr_columns,
        trigger_col,
        trigger_type,
        category,
        selected_period,
        lookback_start_period,
        thresholds,
    )
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            "No time-series evidence is available for "
            f"{_format_pocket_label(selected_segment, selected_risk_code)}."
        )

    if trend_row is not None:
        st.info(_evidence_pointer_text(trend_row, category))
    return {
        "reserving_segment": selected_segment,
        "risk_code": selected_risk_code,
    }


def _combined_table_evidence_options(detection_results_df):
    if detection_results_df is None or detection_results_df.empty:
        return pd.DataFrame()

    output = detection_results_df.copy()
    output = output[output["Category"].isin(_evidence_category_order())].copy()
    if output.empty:
        return output

    if "_reserving_segment" not in output.columns:
        output["_reserving_segment"] = output.get(
            "Reserving segment split", pd.Series(index=output.index, dtype=object)
        )
    if "_risk_code" not in output.columns:
        output["_risk_code"] = output.get(
            "Risk code", pd.Series(index=output.index, dtype=object)
        )
    if "_latest_ulr" not in output.columns:
        output["_latest_ulr"] = output.get(
            "Latest ULR", pd.Series(index=output.index, dtype=object)
        ).map(_numeric_value_from_display_text)

    return _sort_evidence_options(output)


def _trend_evidence_options(trend_df):
    if trend_df is None or trend_df.empty:
        return pd.DataFrame()

    output = pd.DataFrame(
        {
            "Category": _display_category_series(trend_df.get("DETECTION_CATEGORY")),
            "_reserving_segment": trend_df.get(
                RESERVING_SEGMENT_COLUMN,
                pd.Series("Unknown", index=trend_df.index),
            ),
            "_risk_code": trend_df.get(
                RISK_CODE_COLUMN,
                pd.Series("", index=trend_df.index),
            ),
            "_latest_ulr": trend_df.get(
                "TRIGGER_LATEST_ULR",
                pd.Series(np.nan, index=trend_df.index),
            ),
        }
    )
    return _sort_evidence_options(output)


def _all_evidence_options(trend_df, detection_results_df):
    option_frames = [
        frame
        for frame in (
            _combined_table_evidence_options(detection_results_df),
            _trend_evidence_options(trend_df),
        )
        if frame is not None and not frame.empty
    ]
    if not option_frames:
        return pd.DataFrame()

    output = pd.concat(option_frames, ignore_index=True)
    output = output[output["Category"].isin(_evidence_category_order())].copy()
    output = output.drop_duplicates(
        subset=["Category", "_reserving_segment", "_risk_code"],
        keep="first",
    )
    return _sort_evidence_options(output)


def _sort_evidence_options(options_df):
    if options_df is None or options_df.empty:
        return pd.DataFrame()

    output = options_df.copy()
    output["_CATEGORY_SORT"] = output["Category"].map(
        {category: index for index, category in enumerate(_evidence_category_order())}
    )
    output["_LATEST_ULR_SORT"] = pd.to_numeric(
        output["_latest_ulr"], errors="coerce"
    ).fillna(-np.inf)
    output["_RISK_CODE_SORT"] = output["_risk_code"].astype(str)
    output["_SEGMENT_SORT"] = output["_reserving_segment"].astype(str)
    output = output.sort_values(
        [
            "_CATEGORY_SORT",
            "_LATEST_ULR_SORT",
            "_RISK_CODE_SORT",
            "_SEGMENT_SORT",
        ],
        ascending=[True, False, True, True],
    )
    return output.drop(
        columns=[
            "_CATEGORY_SORT",
            "_LATEST_ULR_SORT",
            "_RISK_CODE_SORT",
            "_SEGMENT_SORT",
        ]
    )


def _evidence_category_order():
    return CATEGORY_DISPLAY_ORDER


def _evidence_category(row):
    if row is None:
        return CATEGORY_NEUTRAL
    return _display_category(_combined_category(row))


def _evidence_pointer_text(row, category):
    risk_code = row.get(RISK_CODE_COLUMN, "Risk code")
    reserving_segment = row.get(RESERVING_SEGMENT_COLUMN, "reserving segment")
    trigger_type = row.get("TRIGGER_ULR_TYPE", "selected ULR")
    baseline_ulr = format_ulr(row.get("BASELINE_ULR"))
    latest_ulr = format_ulr(row.get("TRIGGER_LATEST_ULR"))
    ulr_movement = _format_signed_pts(row.get("TRIGGER_ULR_CHANGE_PTS"))
    baseline_share = _format_pct(row.get("BASELINE_SHARE"))
    latest_share = _format_pct(row.get("LATEST_SHARE"))
    share_movement = _format_signed_share_pts(row.get("SHARE_CHANGE_PTS"))
    latest_gwp = format_currency(row.get("LATEST_GWP"))
    premium_label = row.get("PREMIUM_BASIS_LABEL", "weighted GWP")
    if category == CATEGORY_OTHER:
        return (
            f"{risk_code} in {reserving_segment} is Other because it does not meet "
            "one of the four movement-bucket direction rules. "
            f"{trigger_type} moved from {baseline_ulr} to {latest_ulr} "
            f"({ulr_movement}), while {premium_label} share inside the segment moved from "
            f"{baseline_share} to {latest_share} ({share_movement}). "
            f"Current {premium_label} is {latest_gwp}."
        )
    ulr_direction, share_direction = _movement_reason_words(category)
    base = (
        f"{risk_code} in {reserving_segment} was classified as {category} because "
    )
    return (
        f"{base}{trigger_type} {ulr_direction} from {baseline_ulr} to {latest_ulr} "
        f"({ulr_movement}), while {premium_label} share inside the segment {share_direction} from "
        f"{baseline_share} to {latest_share} ({share_movement}). "
        f"Current {premium_label} is {latest_gwp}."
    )


def _render_selected_acq_cost_evidence(
    scope_period_df,
    trend_df,
    detection_results_df,
    selected_ulr_columns,
    selected_period,
    lookback_start_period,
    thresholds,
):
    evidence_options_df = _all_acq_evidence_options(trend_df, detection_results_df)
    if evidence_options_df.empty:
        st.info("No acquisition-cost classified risk-code pockets are available for the selected filters.")
        return None

    available_categories = [
        category
        for category in _evidence_category_order()
        if category in set(evidence_options_df["Category"])
    ]
    if not available_categories:
        st.info("No acquisition-cost classified risk-code pockets are available for the selected filters.")
        return None

    category_key = "risk_code_trend_selected_acq_evidence_category"
    if st.session_state.get(category_key) not in available_categories:
        st.session_state[category_key] = available_categories[0]
    selected_evidence_category = st.selectbox(
        "Acquisition-cost movement bucket",
        options=available_categories,
        index=available_categories.index(st.session_state[category_key]),
        key=category_key,
    )
    evidence_options_df = evidence_options_df[
        evidence_options_df["Category"].eq(selected_evidence_category)
    ].copy()
    if evidence_options_df.empty:
        st.info(
            "No acquisition-cost classified risk-code pockets are available for "
            f"{selected_evidence_category}."
        )
        return None

    options = [
        (row["_reserving_segment"], row["_risk_code"])
        for _, row in evidence_options_df.iterrows()
    ]
    default_pocket = options[0]
    pocket_key = "risk_code_trend_selected_acq_evidence_code"
    if st.session_state.get(pocket_key) not in options:
        st.session_state[pocket_key] = default_pocket

    selected_pocket = st.selectbox(
        "Select risk-code pocket",
        options=options,
        index=options.index(st.session_state[pocket_key]),
        format_func=_format_risk_code_first_pocket_key,
        key=pocket_key,
    )
    selected_segment, selected_risk_code = selected_pocket
    trend_row = _trend_row_for_pocket(trend_df, selected_pocket)
    category = _evidence_category(trend_row) if trend_row is not None else "N/A"
    trigger_col = (
        trend_row["TRIGGER_ULR_COLUMN"]
        if trend_row is not None and "TRIGGER_ULR_COLUMN" in trend_row.index
        else selected_ulr_columns[0]
    )
    trigger_type = (
        trend_row["TRIGGER_ULR_TYPE"]
        if trend_row is not None and "TRIGGER_ULR_TYPE" in trend_row.index
        else _ulr_view_label_for_column(selected_ulr_columns[0])
    )
    fig = plot_selected_acq_cost_evidence(
        scope_period_df,
        selected_risk_code,
        selected_segment,
        selected_ulr_columns,
        trigger_col,
        trigger_type,
        category,
        selected_period,
        lookback_start_period,
        thresholds,
    )
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            "No acquisition-cost time-series evidence is available for "
            f"{_format_pocket_label(selected_segment, selected_risk_code)}."
        )

    if trend_row is not None:
        st.info(_acq_evidence_pointer_text(trend_row, category))
    return {
        "reserving_segment": selected_segment,
        "risk_code": selected_risk_code,
    }


def _combined_acq_table_evidence_options(detection_results_df):
    if detection_results_df is None or detection_results_df.empty:
        return pd.DataFrame()

    output = detection_results_df.copy()
    output = output[output["Category"].isin(_evidence_category_order())].copy()
    if output.empty:
        return output

    if "_reserving_segment" not in output.columns:
        output["_reserving_segment"] = output.get(
            "Reserving segment", pd.Series(index=output.index, dtype=object)
        )
    if "_risk_code" not in output.columns:
        output["_risk_code"] = output.get(
            "Risk code", pd.Series(index=output.index, dtype=object)
        )
    if "_latest_ulr" not in output.columns:
        output["_latest_ulr"] = output.get(
            "Current ULR", pd.Series(index=output.index, dtype=object)
        ).map(_numeric_value_from_display_text)
    if "_latest_acq_cost_spend" not in output.columns:
        output["_latest_acq_cost_spend"] = output.get(
            "Current acq cost spend", pd.Series(index=output.index, dtype=object)
        ).map(_numeric_value_from_display_text)

    return _sort_acq_evidence_options(output)


def _acq_trend_evidence_options(trend_df):
    if trend_df is None or trend_df.empty:
        return pd.DataFrame()

    output = pd.DataFrame(
        {
            "Category": _display_category_series(trend_df.get("DETECTION_CATEGORY")),
            "_reserving_segment": trend_df.get(
                RESERVING_SEGMENT_COLUMN,
                pd.Series("Unknown", index=trend_df.index),
            ),
            "_risk_code": trend_df.get(
                RISK_CODE_COLUMN,
                pd.Series("", index=trend_df.index),
            ),
            "_latest_ulr": trend_df.get(
                "TRIGGER_LATEST_ULR",
                pd.Series(np.nan, index=trend_df.index),
            ),
            "_latest_acq_cost_spend": trend_df.get(
                "LATEST_ACQ_COST_SPEND",
                pd.Series(0, index=trend_df.index),
            ),
        }
    )
    return _sort_acq_evidence_options(output)


def _all_acq_evidence_options(trend_df, detection_results_df):
    option_frames = [
        frame
        for frame in (
            _combined_acq_table_evidence_options(detection_results_df),
            _acq_trend_evidence_options(trend_df),
        )
        if frame is not None and not frame.empty
    ]
    if not option_frames:
        return pd.DataFrame()

    output = pd.concat(option_frames, ignore_index=True)
    output = output[output["Category"].isin(_evidence_category_order())].copy()
    output = output.drop_duplicates(
        subset=["Category", "_reserving_segment", "_risk_code"],
        keep="first",
    )
    return _sort_acq_evidence_options(output)


def _sort_acq_evidence_options(options_df):
    if options_df is None or options_df.empty:
        return pd.DataFrame()

    output = options_df.copy()
    output["_CATEGORY_SORT"] = output["Category"].map(
        {category: index for index, category in enumerate(_evidence_category_order())}
    )
    output["_LATEST_ACQ_SPEND_SORT"] = pd.to_numeric(
        output.get("_latest_acq_cost_spend"),
        errors="coerce",
    ).fillna(-np.inf)
    output["_LATEST_ULR_SORT"] = pd.to_numeric(
        output["_latest_ulr"], errors="coerce"
    ).fillna(-np.inf)
    output["_RISK_CODE_SORT"] = output["_risk_code"].astype(str)
    output["_SEGMENT_SORT"] = output["_reserving_segment"].astype(str)
    output = output.sort_values(
        [
            "_CATEGORY_SORT",
            "_LATEST_ACQ_SPEND_SORT",
            "_LATEST_ULR_SORT",
            "_RISK_CODE_SORT",
            "_SEGMENT_SORT",
        ],
        ascending=[True, False, False, True, True],
    )
    return output.drop(
        columns=[
            "_CATEGORY_SORT",
            "_LATEST_ACQ_SPEND_SORT",
            "_LATEST_ULR_SORT",
            "_RISK_CODE_SORT",
            "_SEGMENT_SORT",
        ]
    )


def _acq_evidence_pointer_text(row, category):
    risk_code = row.get(RISK_CODE_COLUMN, "Risk code")
    reserving_segment = row.get(RESERVING_SEGMENT_COLUMN, "reserving segment")
    trigger_type = row.get("TRIGGER_ULR_TYPE", "selected ULR")
    baseline_ulr = format_ulr(row.get("BASELINE_ULR"))
    latest_ulr = format_ulr(row.get("TRIGGER_LATEST_ULR"))
    ulr_movement = _format_signed_pts(row.get("TRIGGER_ULR_CHANGE_PTS"))
    baseline_ratio = _format_pct(row.get("BASELINE_ACQ_COST_RATIO"))
    latest_ratio = _format_pct(row.get("LATEST_ACQ_COST_RATIO"))
    ratio_movement = _format_signed_share_pts(row.get(ACQ_COST_RATIO_CHANGE_COLUMN))
    latest_spend = format_currency(row.get("LATEST_ACQ_COST_SPEND"))
    latest_gwp = format_currency(row.get("LATEST_ACQ_WEIGHTED_GWP"))
    premium_label = row.get("PREMIUM_BASIS_LABEL", "weighted GWP")
    status = row.get("CLASSIFICATION_STATUS", "N/A")
    if category == CATEGORY_OTHER:
        return (
            f"{risk_code} in {reserving_segment} is Other for acquisition-cost movement "
            "because it does not meet one of the four direction rules, is unmapped or "
            "invalid, is non-classifiable, or has missing movement values. "
            f"{trigger_type} moved from {baseline_ulr} to {latest_ulr} "
            f"({ulr_movement}), while acquisition-cost ratio moved from "
            f"{baseline_ratio} to {latest_ratio} ({ratio_movement}). "
            f"Current weighted acquisition-cost spend is {latest_spend}; current "
            f"{premium_label} is {latest_gwp}. Classification status: {status}."
        )
    ulr_direction, ratio_direction = _acq_movement_reason_words(category)
    return (
        f"{risk_code} in {reserving_segment} was classified as {category} because "
        f"{trigger_type} {ulr_direction} from {baseline_ulr} to {latest_ulr} "
        f"({ulr_movement}), while acquisition-cost ratio {ratio_direction} from "
        f"{baseline_ratio} to {latest_ratio} ({ratio_movement}). Current weighted "
        f"acquisition-cost spend is {latest_spend}; current {premium_label} is {latest_gwp}."
    )


def _render_drilldown_section(
    broker_df,
    segment_df,
    selected_risk_code,
    selected_reserving_segment,
    selected_period,
    lookback_start_period,
    selected_ulr_columns,
    trend_df,
):
    if not selected_risk_code:
        st.info("Select a risk code to view broker and reserving-segment pockets.")
        return

    trend_row = _trend_row_for_code(
        trend_df, selected_risk_code, selected_reserving_segment
    )
    trigger_col = (
        trend_row["TRIGGER_ULR_COLUMN"]
        if trend_row is not None and "TRIGGER_ULR_COLUMN" in trend_row.index
        else selected_ulr_columns[0]
    )
    trigger_label = (
        trend_row["TRIGGER_ULR_TYPE"]
        if trend_row is not None and "TRIGGER_ULR_TYPE" in trend_row.index
        else _ulr_view_label_for_column(selected_ulr_columns[0])
    )

    broker_scope = _filter_reserving_segment(broker_df, selected_reserving_segment)
    segment_scope = _filter_reserving_segment(segment_df, selected_reserving_segment)
    broker_table = _build_pocket_table(
        broker_scope,
        BROKER_GROUP_COLUMN,
        selected_risk_code,
        selected_period,
        lookback_start_period,
        selected_ulr_columns,
        trigger_col,
        trigger_label,
        "broker",
    )
    segment_table = _build_pocket_table(
        segment_scope,
        RESERVING_SEGMENT_COLUMN,
        selected_risk_code,
        selected_period,
        lookback_start_period,
        selected_ulr_columns,
        trigger_col,
        trigger_label,
        "reserving segment",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Top broker pockets**")
        if broker_table.empty:
            st.info(f"No broker drilldown rows are available for {selected_risk_code}.")
        else:
            st.dataframe(broker_table, hide_index=True, use_container_width=True)
    with col2:
        st.markdown("**Top reserving segment pockets**")
        if segment_table.empty:
            st.info(f"No reserving-segment drilldown rows are available for {selected_risk_code}.")
        else:
            st.dataframe(segment_table, hide_index=True, use_container_width=True)


def _aggregate_acq_cost_scope_period_risk(scoped_source):
    if scoped_source.empty:
        return pd.DataFrame()

    scoped_source = scoped_source.copy()
    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
    ]
    sum_columns = [
        ACQ_WEIGHTED_GWP_COLUMN,
        *_acq_cost_ulr_weight_columns(),
        *_trend_premium_columns(),
        ACQ_COST_SPEND_COLUMN,
        ACQ_COST_RAW_COLUMN,
        ACQ_COST_MAGNITUDE_COLUMN,
        "ACQ_POLICY_COUNT",
        "ULR_POLICY_COUNT",
        "ACQ_ROW_COUNT",
        "ULR_ROW_COUNT",
        "MAPPED_POLICY_COUNT",
        "UNMAPPED_POLICY_COUNT",
        "POSITIVE_ACQ_COST_ROW_COUNT",
        "NEGATIVE_ACQ_COST_ROW_COUNT",
        "ZERO_ACQ_COST_ROW_COUNT",
    ]

    present_sum_columns = [col for col in sum_columns if col in scoped_source.columns]
    for col in present_sum_columns:
        scoped_source[col] = pd.to_numeric(scoped_source[col], errors="coerce")

    grouped = scoped_source.groupby(group_columns, dropna=False, as_index=False)
    if present_sum_columns:
        aggregated = grouped[present_sum_columns].sum(min_count=1)
    else:
        aggregated = scoped_source[group_columns].drop_duplicates().copy()

    for col in sum_columns:
        if col not in aggregated.columns:
            aggregated[col] = np.nan

    flag_columns = [
        col
        for col in [HAS_ULR_MATCH_COLUMN, CAN_CLASSIFY_COLUMN]
        if col in scoped_source.columns
    ]
    if flag_columns:
        flag_source = scoped_source[group_columns + flag_columns].copy()
        for col in flag_columns:
            flag_source[col] = pd.to_numeric(flag_source[col], errors="coerce").fillna(0)
        flag_values = flag_source.groupby(group_columns, dropna=False, as_index=False)[
            flag_columns
        ].max()
        aggregated = aggregated.merge(flag_values, on=group_columns, how="left")
    for col in [HAS_ULR_MATCH_COLUMN, CAN_CLASSIFY_COLUMN]:
        if col not in aggregated.columns:
            aggregated[col] = 0.0

    if CLASSIFICATION_STATUS_COLUMN in scoped_source.columns:
        status_source = scoped_source[group_columns + [CLASSIFICATION_STATUS_COLUMN]].copy()
        status_source[CLASSIFICATION_STATUS_COLUMN] = (
            status_source[CLASSIFICATION_STATUS_COLUMN]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )
        status_source = status_source.dropna(subset=[CLASSIFICATION_STATUS_COLUMN])
        if status_source.empty:
            aggregated[CLASSIFICATION_STATUS_COLUMN] = "N/A"
        else:
            status_values = status_source.groupby(
                group_columns,
                dropna=False,
                as_index=False,
            )[CLASSIFICATION_STATUS_COLUMN].first()
            aggregated = aggregated.merge(status_values, on=group_columns, how="left")
            aggregated[CLASSIFICATION_STATUS_COLUMN] = aggregated[
                CLASSIFICATION_STATUS_COLUMN
            ].fillna("N/A")
    else:
        aggregated[CLASSIFICATION_STATUS_COLUMN] = "N/A"

    for col in _trend_ulr_columns():
        if col not in scoped_source.columns:
            aggregated[col] = np.nan
            continue
        weight_col = _acq_cost_ulr_weight_column(scoped_source, col)
        if weight_col is not None and weight_col in scoped_source.columns:
            weights = pd.to_numeric(scoped_source[weight_col], errors="coerce").fillna(0)
        else:
            weights = pd.Series(0.0, index=scoped_source.index)
        values = pd.to_numeric(scoped_source[col], errors="coerce")
        valid = values.notna() & weights.gt(0)
        if not valid.any():
            aggregated[col] = np.nan
            continue
        weighted_source = scoped_source.loc[valid, group_columns].copy()
        weighted_source["_ULR_NUMERATOR"] = values[valid] * weights[valid]
        weighted_source["_ULR_DENOMINATOR"] = weights[valid]
        weighted_values = (
            weighted_source.groupby(group_columns, dropna=False, as_index=False)
            .agg(
                _ULR_NUMERATOR=("_ULR_NUMERATOR", "sum"),
                _ULR_DENOMINATOR=("_ULR_DENOMINATOR", "sum"),
            )
            .copy()
        )
        weighted_values[col] = (
            weighted_values["_ULR_NUMERATOR"]
            / weighted_values["_ULR_DENOMINATOR"].replace({0: np.nan})
        )
        aggregated = aggregated.merge(
            weighted_values[group_columns + [col]],
            on=group_columns,
            how="left",
        )

    if aggregated.empty:
        return aggregated

    aggregated[ACQ_COST_RATIO_COLUMN] = np.where(
        pd.to_numeric(aggregated[ACQ_WEIGHTED_GWP_COLUMN], errors="coerce") != 0,
        pd.to_numeric(aggregated[ACQ_COST_SPEND_COLUMN], errors="coerce")
        / pd.to_numeric(aggregated[ACQ_WEIGHTED_GWP_COLUMN], errors="coerce"),
        np.nan,
    )
    aggregated[RESERVING_SEGMENT_DISPLAY_COLUMN] = (
        aggregated[RESERVING_SEGMENT_COLUMN]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("Unknown")
    )
    aggregated[RISK_CODE_POCKET_COLUMN] = [
        _format_pocket_label(segment, risk_code)
        for segment, risk_code in zip(
            aggregated[RESERVING_SEGMENT_COLUMN],
            aggregated[RISK_CODE_COLUMN],
        )
    ]
    return aggregated


def _weighted_average_series(values, weights):
    value_series = pd.to_numeric(values, errors="coerce")
    weight_series = pd.to_numeric(weights, errors="coerce").fillna(0)
    valid = value_series.notna() & weight_series.gt(0)
    if not valid.any():
        return np.nan
    total_weight = weight_series[valid].sum()
    if total_weight <= 0:
        return np.nan
    return float((value_series[valid] * weight_series[valid]).sum() / total_weight)


def _trend_premium_columns():
    return _dedupe_preserve_order(
        config["premium_column"] for config in TREND_ULR_VIEW_OPTIONS.values()
    )


def _trend_ulr_weight_columns():
    return {
        config["ulr_column"]: config["premium_column"]
        for config in TREND_ULR_VIEW_OPTIONS.values()
    }


def _trend_ulr_columns():
    return _dedupe_preserve_order(
        [*ULR_COLUMNS, *(config["ulr_column"] for config in TREND_ULR_VIEW_OPTIONS.values())]
    )


def _acq_cost_ulr_weight_columns():
    return [
        ULR_WEIGHTED_GWP_COLUMN,
        ULR_WEIGHTED_GEP_COLUMN,
        ULR_WEIGHTED_NWP_COLUMN,
        ULR_WEIGHTED_NEP_COLUMN,
    ]


def _premium_basis_suffix(premium_column):
    config = _premium_basis_config(premium_column)
    return config["premium_short_label"]


def _premium_basis_config(premium_column):
    for config in TREND_ULR_VIEW_OPTIONS.values():
        if config["premium_column"] == premium_column:
            return config
    return TREND_ULR_VIEW_OPTIONS["Gross Written ULR"]


def _premium_basis_label(premium_column):
    return _premium_basis_config(premium_column)["premium_label"]


def _premium_basis_short_label(premium_column):
    return _premium_basis_config(premium_column)["premium_short_label"]


def _premium_basis_title_label(premium_column):
    return _premium_basis_label(premium_column).replace("weighted", "Weighted", 1)


def _premium_basis_movement_label(premium_column):
    return _premium_basis_config(premium_column).get(
        "movement_label",
        f"{_premium_basis_short_label(premium_column)} movement",
    )


def _ulr_view_label_for_column(ulr_column):
    for view_label, config in TREND_ULR_VIEW_OPTIONS.items():
        if config["ulr_column"] == ulr_column:
            return view_label
    return ULR_LABELS.get(ulr_column, ulr_column)


def _column_has_numeric_values(df, column):
    return (
        column in df.columns
        and pd.to_numeric(df[column], errors="coerce").notna().sum() > 0
    )


def _acq_cost_premium_basis_column(df):
    for col in [PREMIUM_COLUMN, ACQ_WEIGHTED_GWP_COLUMN, ULR_WEIGHTED_GWP_COLUMN]:
        if _column_has_numeric_values(df, col):
            return col
    return None


def _acq_cost_ulr_weight_column(df, ulr_column):
    preferred_premium_col = _trend_ulr_weight_columns().get(ulr_column)
    preferred_col = {
        PREMIUM_COLUMN: ULR_WEIGHTED_GWP_COLUMN,
        EARNED_PREMIUM_COLUMN: ULR_WEIGHTED_GEP_COLUMN,
        NET_WRITTEN_PREMIUM_COLUMN: ULR_WEIGHTED_NWP_COLUMN,
        NET_EARNED_PREMIUM_COLUMN: ULR_WEIGHTED_NEP_COLUMN,
    }.get(preferred_premium_col)
    fallback_cols = [
        ULR_WEIGHTED_GWP_COLUMN,
        PREMIUM_COLUMN,
        ACQ_WEIGHTED_GWP_COLUMN,
    ]
    for col in _dedupe_preserve_order([preferred_col, *fallback_cols]):
        if col is not None and _column_has_numeric_values(df, col):
            return col
    return None


def _acq_cost_history_ulr_weight_column(df, ulr_column):
    preferred_col = _trend_ulr_weight_columns().get(ulr_column)
    acq_weight_col = {
        PREMIUM_COLUMN: ULR_WEIGHTED_GWP_COLUMN,
        EARNED_PREMIUM_COLUMN: ULR_WEIGHTED_GEP_COLUMN,
        NET_WRITTEN_PREMIUM_COLUMN: ULR_WEIGHTED_NWP_COLUMN,
        NET_EARNED_PREMIUM_COLUMN: ULR_WEIGHTED_NEP_COLUMN,
    }.get(preferred_col)
    fallback_cols = [
        acq_weight_col,
        ULR_WEIGHTED_GWP_COLUMN,
        ACQ_WEIGHTED_GWP_COLUMN,
    ]
    for col in _dedupe_preserve_order(fallback_cols):
        if col is not None and _column_has_numeric_values(df, col):
            return col
    return None


def _scope_total_column(premium_column):
    suffix = _premium_basis_suffix(premium_column)
    return f"SCOPE_MAPPED_{suffix}"


def _segment_total_column(premium_column):
    suffix = _premium_basis_suffix(premium_column)
    return SEGMENT_TOTAL_GWP_COLUMN if suffix == "GWP" else f"SEGMENT_TOTAL_{suffix}"


def _portfolio_total_column(premium_column):
    suffix = _premium_basis_suffix(premium_column)
    return (
        PORTFOLIO_TOTAL_GWP_COLUMN
        if suffix == "GWP"
        else f"TOTAL_MAPPED_{suffix}_FOR_ACCOUNTING_PERIOD"
    )


def _segment_share_column(premium_column):
    suffix = _premium_basis_suffix(premium_column)
    return (
        SEGMENT_RISK_CODE_SHARE_COLUMN
        if suffix == "GWP"
        else f"SEGMENT_RISK_CODE_{suffix}_SHARE"
    )


def _portfolio_share_column(premium_column):
    suffix = _premium_basis_suffix(premium_column)
    return (
        PORTFOLIO_RISK_CODE_SHARE_COLUMN
        if suffix == "GWP"
        else f"PORTFOLIO_RISK_CODE_{suffix}_SHARE"
    )



def _aggregate_scope_period_risk(scoped_source, portfolio_source=None):
    if scoped_source.empty:
        return pd.DataFrame(), pd.DataFrame()
    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
    ]
    sum_columns = [
        *_trend_premium_columns(),
        POLICY_COUNT_COLUMN,
        ROW_COUNT_COLUMN,
    ]
    source = scoped_source.copy()
    for col in sum_columns:
        if col not in source.columns:
            source[col] = 0 if col in {POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN} else np.nan
        source[col] = pd.to_numeric(source[col], errors="coerce")

    aggregated = (
        source.groupby(group_columns, dropna=False, as_index=False)[sum_columns]
        .sum(min_count=1)
        .copy()
    )

    for ulr_col, premium_col in _trend_ulr_weight_columns().items():
        if ulr_col not in source.columns:
            aggregated[ulr_col] = np.nan
            continue
        if premium_col not in source.columns:
            aggregated[ulr_col] = np.nan
            continue
        values = pd.to_numeric(source[ulr_col], errors="coerce")
        weights = pd.to_numeric(source[premium_col], errors="coerce")
        valid = values.notna() & weights.gt(0)
        if not valid.any():
            aggregated[ulr_col] = np.nan
            continue
        weighted_source = source.loc[valid, group_columns].copy()
        weighted_source["_ULR_NUMERATOR"] = values[valid] * weights[valid]
        weighted_source["_ULR_DENOMINATOR"] = weights[valid]
        ulr_grouped = (
            weighted_source.groupby(group_columns, dropna=False, as_index=False)
            .agg(
                _ULR_NUMERATOR=("_ULR_NUMERATOR", "sum"),
                _ULR_DENOMINATOR=("_ULR_DENOMINATOR", "sum"),
            )
            .copy()
        )
        ulr_grouped[ulr_col] = (
            ulr_grouped["_ULR_NUMERATOR"]
            / ulr_grouped["_ULR_DENOMINATOR"].replace({0: np.nan})
        )
        aggregated = aggregated.merge(
            ulr_grouped[group_columns + [ulr_col]],
            on=group_columns,
            how="left",
        )

    for col in _trend_ulr_columns():
        if col not in aggregated.columns:
            aggregated[col] = np.nan

    for premium_col in _trend_premium_columns():
        aggregated[premium_col] = pd.to_numeric(
            aggregated[premium_col], errors="coerce"
        )
    aggregated["WEIGHTED_GWP_BN"] = aggregated[PREMIUM_COLUMN] / 1_000_000_000
    aggregated["WEIGHTED_GWP_LABEL"] = aggregated[PREMIUM_COLUMN].map(format_currency)
    aggregated = aggregated.sort_values(
        [PERIOD_DATE_COLUMN, PREMIUM_COLUMN], ascending=[True, False]
    )
    aggregated[RESERVING_SEGMENT_DISPLAY_COLUMN] = (
        aggregated[RESERVING_SEGMENT_COLUMN]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("Unknown")
    )
    aggregated[RISK_CODE_POCKET_COLUMN] = aggregated.apply(
        lambda row: _format_pocket_label(
            row[RESERVING_SEGMENT_COLUMN], row[RISK_CODE_COLUMN]
        ),
        axis=1,
    )

    period_columns = [PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]
    segment_period_columns = period_columns + [RESERVING_SEGMENT_COLUMN]

    portfolio_source = portfolio_source if portfolio_source is not None else scoped_source
    for premium_col in _trend_premium_columns():
        if premium_col not in aggregated.columns:
            aggregated[premium_col] = np.nan
        scope_total_col = _scope_total_column(premium_col)
        segment_total_col = _segment_total_column(premium_col)
        portfolio_total_col = _portfolio_total_column(premium_col)
        segment_share_col = _segment_share_column(premium_col)
        portfolio_share_col = _portfolio_share_column(premium_col)

        period_totals_for_col = (
            aggregated.groupby(period_columns, dropna=False, as_index=False)[premium_col]
            .sum()
            .rename(columns={premium_col: scope_total_col})
        )
        aggregated = aggregated.merge(
            period_totals_for_col,
            on=period_columns,
            how="left",
        )

        segment_totals = (
            aggregated.groupby(segment_period_columns, dropna=False, as_index=False)[
                premium_col
            ]
            .sum()
            .rename(columns={premium_col: segment_total_col})
        )
        aggregated = aggregated.merge(
            segment_totals,
            on=segment_period_columns,
            how="left",
        )

        if premium_col in portfolio_source.columns:
            portfolio_totals = (
                portfolio_source.groupby(period_columns, dropna=False, as_index=False)[
                    premium_col
                ]
                .sum()
                .rename(columns={premium_col: portfolio_total_col})
            )
        else:
            portfolio_totals = period_totals_for_col.rename(
                columns={scope_total_col: portfolio_total_col}
            )
        aggregated = aggregated.merge(
            portfolio_totals,
            on=period_columns,
            how="left",
        )
        aggregated[segment_share_col] = (
            aggregated[premium_col]
            / aggregated[segment_total_col].replace({0: np.nan})
        )
        aggregated[portfolio_share_col] = (
            aggregated[premium_col]
            / aggregated[portfolio_total_col].replace({0: np.nan})
        )

    aggregated["SCOPE_MAPPED_GWP"] = aggregated[_scope_total_column(PREMIUM_COLUMN)]
    aggregated[SEGMENT_TOTAL_GWP_COLUMN] = aggregated[_segment_total_column(PREMIUM_COLUMN)]
    aggregated[PORTFOLIO_TOTAL_GWP_COLUMN] = aggregated[
        _portfolio_total_column(PREMIUM_COLUMN)
    ]
    aggregated[SEGMENT_RISK_CODE_SHARE_COLUMN] = aggregated[
        _segment_share_column(PREMIUM_COLUMN)
    ]
    aggregated[PORTFOLIO_RISK_CODE_SHARE_COLUMN] = aggregated[
        _portfolio_share_column(PREMIUM_COLUMN)
    ]
    aggregated["RISK_CODE_SHARE"] = aggregated[SEGMENT_RISK_CODE_SHARE_COLUMN]
    period_total_columns = _dedupe_preserve_order(
        ["SCOPE_MAPPED_GWP", *(_scope_total_column(col) for col in _trend_premium_columns())]
    )
    period_totals = aggregated[period_columns + period_total_columns].drop_duplicates()
    return aggregated, period_totals


def _reserving_segment_display_lookup(scoped_source, group_columns):
    if (
        scoped_source.empty
        or RESERVING_SEGMENT_COLUMN not in scoped_source.columns
    ):
        return pd.DataFrame(
            columns=group_columns + [RESERVING_SEGMENT_DISPLAY_COLUMN]
        )

    source = scoped_source[
        group_columns + [RESERVING_SEGMENT_COLUMN, PREMIUM_COLUMN]
    ].copy()
    source[RESERVING_SEGMENT_COLUMN] = (
        source[RESERVING_SEGMENT_COLUMN].astype("string").str.strip()
    )
    source = source[source[RESERVING_SEGMENT_COLUMN].fillna("").ne("")].copy()
    if source.empty:
        return pd.DataFrame(
            columns=group_columns + [RESERVING_SEGMENT_DISPLAY_COLUMN]
        )

    source[PREMIUM_COLUMN] = pd.to_numeric(
        source[PREMIUM_COLUMN], errors="coerce"
    ).fillna(0)
    rows = []
    for keys, group in source.groupby(group_columns, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        segment_gwp = (
            group.groupby(RESERVING_SEGMENT_COLUMN, dropna=False, as_index=False)[
                PREMIUM_COLUMN
            ]
            .sum()
            .sort_values(
                [PREMIUM_COLUMN, RESERVING_SEGMENT_COLUMN],
                ascending=[False, True],
            )
        )
        rows.append(
            {
                **dict(zip(group_columns, keys)),
                RESERVING_SEGMENT_DISPLAY_COLUMN: _format_reserving_segment_membership(
                    segment_gwp
                ),
            }
        )
    return pd.DataFrame(rows)


def _format_reserving_segment_membership(segment_gwp):
    if segment_gwp is None or segment_gwp.empty:
        return "N/A"

    clean = segment_gwp.copy()
    clean[RESERVING_SEGMENT_COLUMN] = (
        clean[RESERVING_SEGMENT_COLUMN].astype("string").str.strip()
    )
    clean = clean[
        clean[RESERVING_SEGMENT_COLUMN]
        .fillna("")
        .str.upper()
        .map(lambda value: value not in INVALID_RISK_CODES)
    ].copy()
    clean[PREMIUM_COLUMN] = pd.to_numeric(
        clean[PREMIUM_COLUMN], errors="coerce"
    ).fillna(0)
    clean = clean[clean[PREMIUM_COLUMN] > 0].copy()
    if clean.empty:
        return "N/A"

    clean = clean.sort_values(
        [PREMIUM_COLUMN, RESERVING_SEGMENT_COLUMN], ascending=[False, True]
    )
    total_gwp = clean[PREMIUM_COLUMN].sum()
    if total_gwp <= 0:
        return "N/A"

    visible_count = 3
    visible = clean.head(visible_count).copy()
    labels = [
        (
            f"{row[RESERVING_SEGMENT_COLUMN]} "
            f"{_format_pct(row[PREMIUM_COLUMN] / total_gwp)}"
        )
        for _, row in visible.iterrows()
    ]
    remaining = clean.iloc[visible_count:]
    if not remaining.empty:
        labels.append(
            f"Other {_format_pct(remaining[PREMIUM_COLUMN].sum() / total_gwp)}"
        )
    return "; ".join(labels)


def _normalise_prepared_ulrs(df):
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()
    output = df.copy()
    for col in ULR_COLUMNS:
        if col in output.columns:
            output[col] = _normalise_ulr_series(output[col])
    return output


def _invalid_risk_code_mask(series, include_unmapped):
    values = series.astype("string").str.strip().str.upper()
    invalid_codes = INVALID_RISK_CODES.copy()
    if not include_unmapped:
        invalid_codes = invalid_codes | UNMAPPED_CODES
    return values.isna() | values.isin(invalid_codes)


def _select_trigger_ulr_frame(paired, selected_ulr_column):
    if (
        f"{selected_ulr_column}_BASELINE" not in paired.columns
        or f"{selected_ulr_column}_LATEST" not in paired.columns
    ):
        return pd.DataFrame(index=paired.index)

    baseline_trigger = pd.to_numeric(
        paired[f"{selected_ulr_column}_BASELINE"], errors="coerce"
    )
    latest_trigger = pd.to_numeric(
        paired[f"{selected_ulr_column}_LATEST"], errors="coerce"
    )
    valid = baseline_trigger.notna() & latest_trigger.notna()
    change_trigger = latest_trigger - baseline_trigger
    trigger_columns = pd.Series(selected_ulr_column, index=paired.index, dtype=object)
    trigger_labels = pd.Series(
        _ulr_view_label_for_column(selected_ulr_column),
        index=paired.index,
        dtype=object,
    )

    return pd.DataFrame(
        {
            "TRIGGER_ULR_COLUMN": trigger_columns.where(valid, None),
            "TRIGGER_ULR_TYPE": trigger_labels.where(valid, None),
            "BASELINE_ULR": baseline_trigger.where(valid, np.nan),
            "TRIGGER_BASELINE_ULR": baseline_trigger.where(valid, np.nan),
            "TRIGGER_LATEST_ULR": latest_trigger.where(valid, np.nan),
            "TRIGGER_ULR_CHANGE_PTS": change_trigger.where(valid, np.nan),
        },
        index=paired.index,
    )


def _detection_category(row, thresholds):
    ulr_change = row.get("TRIGGER_ULR_CHANGE_PTS")
    share_change = row.get(SEGMENT_SHARE_CHANGE_COLUMN, row.get("SHARE_CHANGE_PTS"))
    if pd.isna(ulr_change) or pd.isna(share_change):
        return CATEGORY_NEUTRAL
    if ulr_change > 0 and share_change > 0:
        return CATEGORY_REVIEW
    if ulr_change < 0 and share_change < 0:
        return CATEGORY_OPPORTUNITY
    if ulr_change > 0 and share_change < 0:
        return CATEGORY_DISCIPLINE
    if ulr_change < 0 and share_change > 0:
        return CATEGORY_GROWTH
    return CATEGORY_NEUTRAL


def _detection_category_frame(df):
    ulr_change = pd.to_numeric(df["TRIGGER_ULR_CHANGE_PTS"], errors="coerce")
    share_change = pd.to_numeric(
        df.get(SEGMENT_SHARE_CHANGE_COLUMN, df["SHARE_CHANGE_PTS"]),
        errors="coerce",
    )
    return np.select(
        [
            ulr_change.gt(0) & share_change.gt(0),
            ulr_change.lt(0) & share_change.lt(0),
            ulr_change.gt(0) & share_change.lt(0),
            ulr_change.lt(0) & share_change.gt(0),
        ],
        [
            CATEGORY_REVIEW,
            CATEGORY_OPPORTUNITY,
            CATEGORY_DISCIPLINE,
            CATEGORY_GROWTH,
        ],
        default=CATEGORY_NEUTRAL,
    )


def _trend_score(row):
    ulr_norm = np.clip(abs(row["TRIGGER_ULR_CHANGE_PTS"]) / 0.25, 0, 1)
    share_norm = np.clip(abs(row["SHARE_CHANGE_PTS"]) / 0.02, 0, 1)
    latest_share_norm = np.clip(max(row["LATEST_SHARE"], 0) / 0.05, 0, 1)
    return float((0.45 * ulr_norm + 0.35 * share_norm + 0.20 * latest_share_norm) * 100)


def _trend_score_frame(df):
    ulr_change = pd.to_numeric(df["TRIGGER_ULR_CHANGE_PTS"], errors="coerce").abs()
    share_change = pd.to_numeric(df["SHARE_CHANGE_PTS"], errors="coerce").abs()
    latest_share = pd.to_numeric(df["LATEST_SHARE"], errors="coerce").clip(lower=0)
    ulr_norm = np.clip(ulr_change / 0.25, 0, 1)
    share_norm = np.clip(share_change / 0.02, 0, 1)
    latest_share_norm = np.clip(latest_share / 0.05, 0, 1)
    return (
        0.45 * ulr_norm.fillna(0)
        + 0.35 * share_norm.fillna(0)
        + 0.20 * latest_share_norm.fillna(0)
    ) * 100


def _computed_reason(row, thresholds):
    code = row.get(RISK_CODE_POCKET_COLUMN, row[RISK_CODE_COLUMN])
    category = row.get("DETECTION_CATEGORY")
    display_category = _display_category(category)
    premium_label = row.get("PREMIUM_BASIS_LABEL", "weighted GWP")
    if category in CATEGORY_ORDER:
        ulr_direction, share_direction = _movement_reason_words(category)
        ulr_text = (
            f"{row['TRIGGER_ULR_TYPE']} {ulr_direction} from "
            f"{format_ulr(row['BASELINE_ULR'])} to {format_ulr(row['TRIGGER_LATEST_ULR'])}"
        )
        share_text = (
            f"{premium_label} share inside the segment {share_direction} from "
            f"{_format_pct(row['BASELINE_SHARE'])} to {_format_pct(row['LATEST_SHARE'])}"
        )
        return (
            f"{code} is {display_category} because {ulr_text} and {share_text}. "
            f"Current {premium_label} is {format_currency(row.get('LATEST_GWP'))}."
        )
    return (
        f"{code} is Other because it does not meet one of the four direction rules. "
        "ULR movement or share movement is zero, missing, or unavailable. "
        f"Current {premium_label} is {format_currency(row.get('LATEST_GWP'))}."
    )


def _movement_reason_words(category):
    if category in {CATEGORY_REVIEW, CATEGORY_DISCIPLINE}:
        ulr_word = "increased" if category == CATEGORY_REVIEW else "worsened"
    else:
        ulr_word = "improved"
    share_word = "increased" if category in {CATEGORY_REVIEW, CATEGORY_GROWTH} else "reduced"
    return ulr_word, share_word


def _acq_movement_reason_words(category):
    if category in {CATEGORY_REVIEW, CATEGORY_DISCIPLINE}:
        ulr_word = "increased" if category == CATEGORY_REVIEW else "worsened"
    else:
        ulr_word = "improved"
    ratio_word = (
        "increased" if category in {CATEGORY_REVIEW, CATEGORY_GROWTH} else "reduced"
    )
    return ulr_word, ratio_word


def _combined_category(row):
    category = row.get("DETECTION_CATEGORY")
    return category if category in CATEGORY_ORDER else CATEGORY_OTHER


def _combined_category_series(df):
    if df is None or "DETECTION_CATEGORY" not in df:
        return pd.Series(CATEGORY_OTHER, index=getattr(df, "index", None))
    category = df["DETECTION_CATEGORY"]
    return category.where(category.isin(CATEGORY_ORDER), CATEGORY_OTHER)


def _display_category_series(series):
    if series is None:
        return pd.Series(dtype=object)
    return series.where(series.isin(CATEGORY_ORDER), CATEGORY_OTHER)


def _with_display_columns(df):
    if df.empty:
        return df.copy()
    output = df.copy()
    output["BASELINE_ULR_LABEL"] = output["BASELINE_ULR"].map(format_ulr)
    output["LATEST_ULR_LABEL"] = output["TRIGGER_LATEST_ULR"].map(format_ulr)
    output["ULR_CHANGE_LABEL"] = output["TRIGGER_ULR_CHANGE_PTS"].map(_format_signed_pts)
    baseline_share_values = (
        output["BASELINE_SEGMENT_SHARE"]
        if "BASELINE_SEGMENT_SHARE" in output.columns
        else output["BASELINE_SHARE"]
    )
    latest_share_values = (
        output["LATEST_SEGMENT_SHARE"]
        if "LATEST_SEGMENT_SHARE" in output.columns
        else output["LATEST_SHARE"]
    )
    share_change_values = (
        output[SEGMENT_SHARE_CHANGE_COLUMN]
        if SEGMENT_SHARE_CHANGE_COLUMN in output.columns
        else output["SHARE_CHANGE_PTS"]
    )
    output["BASELINE_SHARE_LABEL"] = baseline_share_values.map(_format_pct)
    output["LATEST_SHARE_LABEL"] = latest_share_values.map(_format_pct)
    output["SHARE_CHANGE_LABEL"] = share_change_values.map(_format_signed_share_pts)
    output["BASELINE_PORTFOLIO_SHARE_LABEL"] = output.get(
        "BASELINE_PORTFOLIO_SHARE", pd.Series(index=output.index, dtype=float)
    ).map(_format_pct)
    output["LATEST_PORTFOLIO_SHARE_LABEL"] = output.get(
        "LATEST_PORTFOLIO_SHARE", pd.Series(index=output.index, dtype=float)
    ).map(_format_pct)
    output["BASELINE_GWP_LABEL"] = output["BASELINE_GWP"].map(format_currency)
    output["LATEST_GWP_LABEL"] = output["LATEST_GWP"].map(format_currency)
    output["GWP_CHANGE_LABEL"] = output["GWP_CHANGE"].map(_format_signed_currency)
    output["GWP_GROWTH_LABEL"] = output.get(
        "GWP_GROWTH_PCT", pd.Series(index=output.index, dtype=float)
    ).map(_format_pct)
    return output


def _with_acq_cost_display_columns(df):
    if df.empty:
        return df.copy()
    output = df.copy()
    output["BASELINE_ULR_LABEL"] = output["BASELINE_ULR"].map(format_ulr)
    output["LATEST_ULR_LABEL"] = output["TRIGGER_LATEST_ULR"].map(format_ulr)
    output["ULR_CHANGE_LABEL"] = output["TRIGGER_ULR_CHANGE_PTS"].map(_format_signed_pts)
    output["BASELINE_ACQ_COST_RATIO_LABEL"] = output["BASELINE_ACQ_COST_RATIO"].map(
        _format_pct
    )
    output["LATEST_ACQ_COST_RATIO_LABEL"] = output["LATEST_ACQ_COST_RATIO"].map(
        _format_pct
    )
    output["ACQ_COST_RATIO_CHANGE_LABEL"] = output[
        ACQ_COST_RATIO_CHANGE_COLUMN
    ].map(_format_signed_share_pts)
    output["BASELINE_ACQ_COST_SPEND_LABEL"] = output[
        "BASELINE_ACQ_COST_SPEND"
    ].map(format_currency)
    output["LATEST_ACQ_COST_SPEND_LABEL"] = output[
        "LATEST_ACQ_COST_SPEND"
    ].map(format_currency)
    output["ACQ_COST_SPEND_CHANGE_LABEL"] = output[
        ACQ_COST_SPEND_CHANGE_COLUMN
    ].map(_format_signed_currency)
    output["BASELINE_ACQ_WEIGHTED_GWP_LABEL"] = output[
        "BASELINE_ACQ_WEIGHTED_GWP"
    ].map(format_currency)
    output["LATEST_ACQ_WEIGHTED_GWP_LABEL"] = output[
        "LATEST_ACQ_WEIGHTED_GWP"
    ].map(format_currency)
    output["LATEST_ULR_WEIGHTED_GWP_LABEL"] = output.get(
        "LATEST_ULR_WEIGHTED_GWP",
        pd.Series(index=output.index, dtype=float),
    ).map(format_currency)
    output["GWP_CHANGE_LABEL"] = output[ACQ_GWP_CHANGE_COLUMN].map(
        _format_signed_currency
    )
    return output


def _truncate_label(value, max_chars):
    text = str(value).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "..."


def _categorized_trends(trend_df):
    if trend_df.empty or "DETECTION_CATEGORY" not in trend_df.columns:
        return pd.DataFrame()
    return _sort_trend_rows(
        trend_df[trend_df["DETECTION_CATEGORY"].isin(CATEGORY_ORDER)].copy()
    )


def _categorized_acq_cost_trends(trend_df):
    if trend_df.empty or "DETECTION_CATEGORY" not in trend_df.columns:
        return pd.DataFrame()
    return _sort_acq_cost_trend_rows(
        trend_df[trend_df["DETECTION_CATEGORY"].isin(CATEGORY_ORDER)].copy()
    )


def _apply_display_filters(trend_df, filters):
    if trend_df.empty:
        return trend_df.copy()
    output = trend_df.copy()
    output = output[
        output["DETECTION_CATEGORY"].isin(_internal_visible_categories(filters))
    ].copy()
    min_current_gwp = float(filters.get("min_current_gwp", 0.0) or 0.0)
    min_abs_ulr_change = float(filters.get("min_abs_ulr_change", 0.0) or 0.0)
    min_abs_share_change = float(filters.get("min_abs_share_change", 0.0) or 0.0)
    if min_current_gwp > 0:
        output = output[pd.to_numeric(output["LATEST_GWP"], errors="coerce") >= min_current_gwp].copy()
    if min_abs_ulr_change > 0:
        output = output[
            pd.to_numeric(output["TRIGGER_ULR_CHANGE_PTS"], errors="coerce").abs()
            >= min_abs_ulr_change
        ].copy()
    if min_abs_share_change > 0:
        share_change_values = (
            output[SEGMENT_SHARE_CHANGE_COLUMN]
            if SEGMENT_SHARE_CHANGE_COLUMN in output.columns
            else output["SHARE_CHANGE_PTS"]
        )
        output = output[
            pd.to_numeric(share_change_values, errors="coerce").abs()
            >= min_abs_share_change
        ].copy()
    return _sort_trend_rows(output)


def _apply_acq_cost_display_filters(trend_df, filters):
    if trend_df.empty:
        return trend_df.copy()
    output = trend_df.copy()
    output = output[
        output["DETECTION_CATEGORY"].isin(_internal_visible_acq_categories(filters))
    ].copy()
    min_current_spend = float(filters.get("min_current_acq_cost_spend", 0.0) or 0.0)
    min_abs_ratio_change = float(
        filters.get("min_abs_acq_cost_ratio_change", 0.0) or 0.0
    )
    min_abs_gwp_change = float(filters.get("min_abs_acq_gwp_change", 0.0) or 0.0)
    if min_current_spend > 0:
        output = output[
            pd.to_numeric(output["LATEST_ACQ_COST_SPEND"], errors="coerce")
            >= min_current_spend
        ].copy()
    if min_abs_ratio_change > 0:
        output = output[
            pd.to_numeric(output[ACQ_COST_RATIO_CHANGE_COLUMN], errors="coerce").abs()
            >= min_abs_ratio_change
        ].copy()
    if min_abs_gwp_change > 0:
        output = output[
            pd.to_numeric(output[ACQ_GWP_CHANGE_COLUMN], errors="coerce").abs()
            >= min_abs_gwp_change
        ].copy()
    return _sort_acq_cost_trend_rows(output)


def _positive_trends(trend_df, thresholds):
    if (
        trend_df.empty
        or not thresholds.get("include_positive_performers", True)
        or "POSITIVE_CATEGORY" not in trend_df.columns
    ):
        return pd.DataFrame()
    return _sort_positive_rows(trend_df[trend_df["POSITIVE_CATEGORY"].notna()].copy())


def _combined_map_rows(
    trend_df,
    filters,
):
    if trend_df.empty:
        return trend_df.copy()

    output = _apply_display_filters(trend_df, filters)
    output["COMBINED_CATEGORY"] = _combined_category_series(output)
    return output[
        output["COMBINED_CATEGORY"].isin(_visible_category_order(filters))
    ].copy()


def _combined_acq_cost_map_rows(
    trend_df,
    filters,
):
    if trend_df.empty:
        return trend_df.copy()

    output = _apply_acq_cost_display_filters(trend_df, filters)
    output["COMBINED_CATEGORY"] = _combined_category_series(output)
    return output[
        output["COMBINED_CATEGORY"].isin(_visible_acq_category_order(filters))
    ].copy()


def _sort_trend_rows(df):
    if df.empty:
        return df.copy()
    output = df.copy()
    output["_CATEGORY_SORT"] = output["DETECTION_CATEGORY"].map(CATEGORY_SORT).fillna(99)
    output = output.sort_values(
        ["_CATEGORY_SORT", "TREND_SCORE", "LATEST_GWP"],
        ascending=[True, False, False],
    )
    return output.drop(columns=["_CATEGORY_SORT"])


def _sort_acq_cost_trend_rows(df):
    if df.empty:
        return df.copy()
    output = df.copy()
    output["_CATEGORY_SORT"] = output["DETECTION_CATEGORY"].map(CATEGORY_SORT).fillna(99)
    output = output.sort_values(
        ["_CATEGORY_SORT", "TREND_SCORE", "LATEST_ACQ_COST_SPEND"],
        ascending=[True, False, False],
    )
    return output.drop(columns=["_CATEGORY_SORT"])


def _sort_positive_rows(df):
    if df.empty:
        return df.copy()
    output = df.copy()
    output["_POSITIVE_SORT"] = output["POSITIVE_CATEGORY"].map(POSITIVE_SORT).fillna(99)
    output = output.sort_values(
        ["_POSITIVE_SORT", "POSITIVE_SCORE", "LATEST_GWP"],
        ascending=[True, False, False],
    )
    return output.drop(columns=["_POSITIVE_SORT"])


def _category_count(df, category):
    if df.empty or "DETECTION_CATEGORY" not in df.columns:
        return 0
    return int(df["DETECTION_CATEGORY"].eq(category).sum())


def _positive_category_count(df, category):
    if df.empty or "POSITIVE_CATEGORY" not in df.columns:
        return 0
    return int(df["POSITIVE_CATEGORY"].eq(category).sum())


def _period_date_lookup(df):
    if df.empty:
        return {}
    periods = (
        df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN]]
        .dropna(subset=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN])
        .drop_duplicates()
        .sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    )
    return dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))


def _risk_code_options(scope_period_df, selected_period):
    date_lookup = _period_date_lookup(scope_period_df)
    selected_date = date_lookup.get(selected_period)
    source = scope_period_df.copy()
    if selected_date is not None:
        source = source[source[PERIOD_DATE_COLUMN] <= selected_date].copy()
    latest = _period_or_latest_before(source, selected_period)
    if latest.empty:
        latest = source
    return (
        latest.groupby(RISK_CODE_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)[RISK_CODE_COLUMN]
        .tolist()
    )


def _period_or_latest_before(df, selected_period):
    if df.empty:
        return df.copy()
    period_df = df[df[PERIOD_STR_COLUMN] == selected_period].copy()
    if not period_df.empty:
        return period_df
    date_lookup = _period_date_lookup(df)
    selected_date = date_lookup.get(selected_period)
    source = df
    if selected_date is not None:
        source = df[df[PERIOD_DATE_COLUMN] <= selected_date]
    if source.empty:
        return df.iloc[0:0].copy()
    latest_date = source[PERIOD_DATE_COLUMN].max()
    return source[source[PERIOD_DATE_COLUMN] == latest_date].copy()


def _series_trigger_ulr(df, selected_ulr_columns, trigger_ulr_column):
    if trigger_ulr_column in df.columns:
        return df[trigger_ulr_column]
    return df[selected_ulr_columns[0]]


def _pocket_keys_from_df(df):
    if df is None or df.empty:
        return []
    return [_pocket_key_from_row(row) for _, row in df.iterrows()]


def _pocket_key_from_row(row):
    return (
        str(row.get(RESERVING_SEGMENT_COLUMN, "Unknown")),
        str(row.get(RISK_CODE_COLUMN, "")),
    )


def _normalise_pocket_key(pocket_key):
    if isinstance(pocket_key, tuple):
        if len(pocket_key) >= 2:
            return str(pocket_key[0]), str(pocket_key[1])
        if len(pocket_key) == 1:
            return "Unknown", str(pocket_key[0])
    return "Unknown", str(pocket_key)


def _format_pocket_key(pocket_key):
    segment, risk_code = _normalise_pocket_key(pocket_key)
    return _format_pocket_label(segment, risk_code)


def _format_risk_code_first_pocket_key(pocket_key):
    segment, risk_code = _normalise_pocket_key(pocket_key)
    segment = str(segment or "Unknown").strip() or "Unknown"
    code = str(risk_code or "").strip()
    return f"{code} + {segment}" if code else segment


def _format_pocket_label(reserving_segment, risk_code):
    segment = str(reserving_segment or "Unknown").strip() or "Unknown"
    code = str(risk_code or "").strip()
    return f"{segment} + {code}" if code else segment


def _dedupe_preserve_order(values):
    seen = set()
    output = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _trend_row_for_pocket(trend_df, pocket_key):
    if trend_df.empty:
        return None
    reserving_segment, risk_code = _normalise_pocket_key(pocket_key)
    rows = trend_df[
        (trend_df[RESERVING_SEGMENT_COLUMN].astype(str) == reserving_segment)
        & (trend_df[RISK_CODE_COLUMN].astype(str) == risk_code)
    ]
    if rows.empty:
        return None
    return rows.iloc[0]


def _trend_row_for_code(trend_df, risk_code, reserving_segment=None):
    if trend_df.empty:
        return None
    rows = trend_df[trend_df[RISK_CODE_COLUMN] == risk_code]
    if reserving_segment is not None and RESERVING_SEGMENT_COLUMN in rows.columns:
        rows = rows[rows[RESERVING_SEGMENT_COLUMN].astype(str) == str(reserving_segment)]
    if rows.empty:
        return None
    return rows.iloc[0]


def _build_pocket_table(
    drill_df,
    dimension_col,
    selected_risk_code,
    selected_period,
    lookback_start_period,
    selected_ulr_columns,
    trigger_ulr_column,
    trigger_label,
    dimension_label,
    limit=8,
):
    if (
        drill_df is None
        or drill_df.empty
        or dimension_col not in drill_df.columns
        or RISK_CODE_COLUMN not in drill_df.columns
    ):
        return pd.DataFrame()

    date_lookup = _period_date_lookup(drill_df)
    selected_date = date_lookup.get(selected_period)
    start_date = date_lookup.get(lookback_start_period)
    if selected_date is None or start_date is None:
        return pd.DataFrame()

    source = drill_df[
        (drill_df[RISK_CODE_COLUMN] == selected_risk_code)
        & (drill_df[PERIOD_DATE_COLUMN] >= start_date)
        & (drill_df[PERIOD_DATE_COLUMN] <= selected_date)
    ].copy()
    if source.empty:
        return pd.DataFrame()

    latest_rows = _period_or_latest_before(source, selected_period)
    if latest_rows.empty:
        return pd.DataFrame()
    latest_period = latest_rows[PERIOD_STR_COLUMN].iloc[0]
    total_latest_gwp = latest_rows[PREMIUM_COLUMN].sum()

    rows = []
    for dimension_value, group in source.groupby(dimension_col, dropna=False):
        ordered = group.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
        latest_candidates = ordered[ordered[PERIOD_STR_COLUMN] == latest_period]
        if latest_candidates.empty:
            continue
        latest = latest_candidates.iloc[-1]
        baseline_candidates = ordered[ordered[PERIOD_DATE_COLUMN] >= start_date]
        if baseline_candidates.empty:
            continue
        baseline = baseline_candidates.iloc[0]
        latest_ulr = _row_trigger_ulr(latest, selected_ulr_columns, trigger_ulr_column)
        baseline_ulr = _row_trigger_ulr(baseline, selected_ulr_columns, trigger_ulr_column)
        ulr_change = (
            latest_ulr - baseline_ulr
            if pd.notna(latest_ulr) and pd.notna(baseline_ulr)
            else np.nan
        )
        latest_gwp = float(latest[PREMIUM_COLUMN])
        rows.append(
            {
                "dimension": dimension_value,
                "latest_gwp": latest_gwp,
                "share": latest_gwp / total_latest_gwp if total_latest_gwp > 0 else np.nan,
                "latest_ulr": latest_ulr,
                "ulr_change": ulr_change,
            }
        )
    if not rows:
        return pd.DataFrame()

    pocket_df = pd.DataFrame(rows).sort_values("latest_gwp", ascending=False).head(limit)
    table_rows = []
    for rank, (_, row) in enumerate(pocket_df.iterrows(), start=1):
        rank_label = "Largest" if rank == 1 else f"Rank {rank}"
        table_rows.append(
            {
                dimension_col.replace("_", " ").title(): row["dimension"],
                "Latest weighted GWP": format_currency(row["latest_gwp"]),
                "Share within selected risk code": _format_pct(row["share"]),
                "Selected/latest ULR": format_ulr(row["latest_ulr"]),
                "ULR movement": _format_signed_pts(row["ulr_change"]),
                "Comment generated from values": (
                    f"{rank_label} {dimension_label} pocket for {selected_risk_code}; "
                    f"latest weighted GWP {format_currency(row['latest_gwp'])}, "
                    f"share within selected risk code {_format_pct(row['share'])}, "
                    f"and {trigger_label} {format_ulr(row['latest_ulr'])}."
                ),
            }
        )
    return pd.DataFrame(table_rows)


def _row_trigger_ulr(row, selected_ulr_columns, trigger_ulr_column):
    if trigger_ulr_column in row.index:
        return row[trigger_ulr_column]
    return row[selected_ulr_columns[0]] if selected_ulr_columns[0] in row.index else np.nan


def _selected_ulr_text(row, selected_ulr_columns):
    parts = []
    for col in selected_ulr_columns:
        if col in row.index and pd.notna(row[col]):
            parts.append(f"{_ulr_view_label_for_column(col)} {format_ulr(row[col])}")
    return "; ".join(parts) if parts else "N/A"


def _chart_range(series, threshold, cap=None):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        values = pd.Series([0, threshold])
    max_abs = max(values.abs().max(), abs(threshold), 0.1)
    if cap is not None:
        max_abs = min(max_abs, cap)
    padding = max(max_abs * 0.12, abs(threshold) * 0.5, 0.1)
    return [-(max_abs + padding), max_abs + padding]


def _add_map_quadrant_labels(fig, x_range, y_range):
    x_min, x_max = x_range
    y_min, y_max = y_range
    annotation_style = dict(
        showarrow=False,
        font=dict(size=13, color="#111827"),
        bgcolor="rgba(255,255,255,0.75)",
        bordercolor="rgba(0,0,0,0.08)",
        borderpad=3,
    )
    fig.add_annotation(
        x=x_max,
        y=y_max,
        text="<b>Review:</b> ULR up, share up",
        xanchor="right",
        yanchor="top",
        **annotation_style,
    )
    fig.add_annotation(
        x=x_min,
        y=y_min,
        text="<b>Opportunity:</b> ULR down, share down",
        xanchor="left",
        yanchor="bottom",
        **annotation_style,
    )
    fig.add_annotation(
        x=x_min,
        y=y_max,
        text="<b>Growth:</b> ULR down, share up",
        xanchor="left",
        yanchor="top",
        **annotation_style,
    )
    fig.add_annotation(
        x=x_max,
        y=y_min,
        text="<b>Discipline:</b> ULR up, share down",
        xanchor="right",
        yanchor="bottom",
        **annotation_style,
    )


def _render_card_grid(cards):
    card_html = []
    for card in cards:
        accent = card.get("accent", "#dfe5ee")
        if card.get("detail_html"):
            detail = card["detail_html"]
        else:
            detail = html.escape(str(card.get("detail", "")))
        card_html.append(
            "<div class='trend-card' style='border-left-color:{accent}'>"
            "<div class='trend-card-label'>{label}</div>"
            "<div class='trend-card-value'>{value}</div>"
            "<div class='trend-card-detail'>{detail}</div>"
            "</div>".format(
                accent=html.escape(accent),
                label=html.escape(str(card.get("label", ""))),
                value=html.escape(str(card.get("value", ""))),
                detail=detail,
            )
        )
    st.markdown(
        "<div class='trend-card-grid'>" + "".join(card_html) + "</div>",
        unsafe_allow_html=True,
    )


def _apply_trend_page_style():
    st.markdown(
        """
        <style>
        .trend-card-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 12px;
            margin: 8px 0 20px;
            align-items: stretch;
        }
        .trend-card {
            background: #ffffff;
            border: 1px solid #dfe5ee;
            border-left: 5px solid #dfe5ee;
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(20,32,51,0.04);
            min-height: 0;
        }
        .trend-card-label {
            color: #596579;
            font-size: 12px;
            font-weight: 700;
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 0;
        }
        .trend-card-value {
            color: #142033;
            font-size: 27px;
            font-weight: 800;
            line-height: 1.12;
            margin-bottom: 8px;
            overflow-wrap: anywhere;
        }
        .trend-card-detail {
            color: #687386;
            font-size: 13px;
            line-height: 1.35;
        }
        .trend-rule-title {
            color: #334155;
            font-size: 12px;
            font-weight: 800;
            margin: 2px 0 6px;
        }
        .trend-rule-group {
            color: #475569;
            font-size: 11px;
            font-weight: 800;
            margin: 8px 0 2px;
            text-transform: uppercase;
            letter-spacing: 0;
        }
        .trend-rule-row {
            display: grid;
            grid-template-columns: minmax(0, 1fr) minmax(96px, auto);
            gap: 10px;
            align-items: baseline;
            border-top: 1px solid #eef2f7;
            padding: 4px 0;
        }
        .trend-rule-row span {
            color: #64748b;
            min-width: 0;
            white-space: normal;
            overflow-wrap: anywhere;
        }
        .trend-rule-row strong {
            color: #111827;
            font-weight: 700;
            text-align: right;
            min-width: 0;
            overflow-wrap: anywhere;
        }
        .trend-numeric-filter-detail {
            display: flex;
            flex-wrap: wrap;
            gap: 8px 14px;
            align-items: center;
            background: #ffffff;
            border: 1px solid #d6dee8;
            border-radius: 6px;
            color: #111827;
            font-size: 12px;
            line-height: 1.35;
            margin: 8px 0 8px;
            padding: 8px 10px;
        }
        .trend-numeric-filter-title {
            color: #0f172a;
            font-weight: 800;
        }
        @media (max-width: 760px) {
            .trend-card-grid {
                grid-template-columns: 1fr;
            }
            .trend-rule-row {
                grid-template-columns: 1fr;
                gap: 2px;
            }
            .trend-rule-row strong {
                text-align: left;
            }
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #000000;
            border-radius: 8px;
            overflow: hidden;
        }
        div[data-testid="stDataFrame"] [role="columnheader"],
        div[data-testid="stDataFrame"] [data-testid="stDataFrameResizableHeader"] {
            background-color: #ffffff !important;
            color: #111827 !important;
            border-color: #000000 !important;
        }
        div[data-testid="stDataFrame"] [role="gridcell"],
        div[data-testid="stDataFrame"] [role="row"] {
            border-color: #000000 !important;
        }
        .trend-detection-table-shell div[data-testid="stDataFrame"] {
            border: 1px solid #111827 !important;
            border-radius: 6px !important;
            overflow: hidden !important;
        }
        .trend-detection-table-shell div[data-testid="stDataFrame"] [role="grid"] {
            border-collapse: collapse !important;
        }
        .trend-detection-table-shell div[data-testid="stDataFrame"] [role="columnheader"] {
            background-color: #1f2430 !important;
            color: #ffffff !important;
            border-right: 1px solid #64748b !important;
            border-bottom: 1px solid #111827 !important;
            font-size: 12px !important;
            font-weight: 700 !important;
        }
        .trend-detection-table-shell div[data-testid="stDataFrame"] [role="gridcell"] {
            border-right: 1px solid #d6dee8 !important;
            border-bottom: 1px solid #e2e8f0 !important;
            font-size: 12px !important;
            line-height: 1.2 !important;
        }
        .trend-detection-table-shell div[data-testid="stDataFrame"] ::-webkit-scrollbar {
            width: 14px;
            height: 14px;
        }
        .trend-detection-table-shell div[data-testid="stDataFrame"] ::-webkit-scrollbar-track {
            background: #e5e7eb;
            border: 1px solid #cbd5e1;
        }
        .trend-detection-table-shell div[data-testid="stDataFrame"] ::-webkit-scrollbar-thumb {
            background: #64748b;
            border-radius: 8px;
            border: 2px solid #e5e7eb;
        }
        .trend-detection-table-shell div[data-testid="stDataFrame"] ::-webkit-scrollbar-thumb:hover {
            background: #334155;
        }
        .trend-html-table-scroll {
            width: 100%;
            overflow: scroll;
            border: 1px solid #111827;
            border-radius: 6px;
            background: #ffffff;
            scrollbar-color: #64748b #e5e7eb;
            scrollbar-width: auto;
        }
        .trend-html-table-scroll::-webkit-scrollbar {
            width: 14px;
            height: 14px;
        }
        .trend-html-table-scroll::-webkit-scrollbar-track {
            background: #e5e7eb;
            border: 1px solid #cbd5e1;
        }
        .trend-html-table-scroll::-webkit-scrollbar-thumb {
            background: #64748b;
            border-radius: 8px;
            border: 2px solid #e5e7eb;
        }
        .trend-html-table-scroll::-webkit-scrollbar-thumb:hover {
            background: #334155;
        }
        .trend-html-detection-table {
            border-collapse: collapse;
            table-layout: fixed;
            background: #ffffff;
            font-size: 12px;
        }
        .trend-html-detection-table th {
            position: sticky;
            top: 0;
            z-index: 2;
            background: #1f2430;
            color: #ffffff;
            border: 1px solid #64748b;
            padding: 7px 8px;
            text-align: left;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .trend-html-detection-table td {
            border: 1px solid #94a3b8;
            padding: 6px 8px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            background: #ffffff;
        }
        .trend-html-detection-table tbody tr:nth-child(even) td {
            background-color: #f8fafc;
        }
        div[data-baseweb="select"] > div {
            background-color: #ffffff !important;
            color: #111827 !important;
            border-color: #94a3b8 !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div {
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
        }
        div[data-baseweb="select"]:focus-within > div {
            background-color: #ffffff !important;
            border-color: #2f6fed !important;
            box-shadow: 0 0 0 1px #2f6fed !important;
        }
        div[data-baseweb="tag"] {
            background-color: #eef4ff !important;
            border: 1px solid #9db7e8 !important;
            border-radius: 6px !important;
            color: #111827 !important;
        }
        div[data-baseweb="tag"] span,
        div[data-baseweb="tag"] svg {
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
        }
        div[data-baseweb="input"],
        div[data-baseweb="input"] > div {
            background-color: #ffffff !important;
            border-color: #94a3b8 !important;
        }
        div[data-baseweb="input"] input,
        div[data-baseweb="input"] textarea {
            background-color: #ffffff !important;
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
            caret-color: #111827 !important;
            opacity: 1 !important;
        }
        div[data-baseweb="input"] input::placeholder,
        div[data-baseweb="input"] textarea::placeholder {
            color: #64748b !important;
            -webkit-text-fill-color: #64748b !important;
            opacity: 1 !important;
        }
        div[data-baseweb="input"]:focus-within,
        div[data-baseweb="input"]:focus-within > div {
            background-color: #ffffff !important;
            border-color: #2f6fed !important;
            box-shadow: 0 0 0 1px #2f6fed !important;
        }
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] textarea,
        section[data-testid="stSidebar"] [data-baseweb="input"] input {
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
            opacity: 1 !important;
        }
        section[data-testid="stSidebar"] [data-baseweb="input"],
        section[data-testid="stSidebar"] [data-baseweb="input"] > div {
            background-color: #ffffff !important;
            border-color: #94a3b8 !important;
        }
        section[data-testid="stSidebar"] [data-baseweb="input"]:focus-within,
        section[data-testid="stSidebar"] [data-baseweb="input"]:focus-within > div {
            background-color: #ffffff !important;
            border-color: #2f6fed !important;
            box-shadow: 0 0 0 1px #2f6fed !important;
        }
        section[data-testid="stSidebar"] div.stButton > button,
        section[data-testid="stSidebar"] div.stFormSubmitButton > button {
            background: #ffffff !important;
            color: #111827 !important;
            border: 1px solid #64748b !important;
            border-radius: 6px !important;
            font-weight: 700 !important;
        }
        section[data-testid="stSidebar"] div.stButton > button:hover,
        section[data-testid="stSidebar"] div.stFormSubmitButton > button:hover {
            background: #e8f0ff !important;
            color: #0f172a !important;
            border-color: #2f6fed !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_pct(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.2f}%"


def _format_signed_pts(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{float(value) * 100:.2f}%"


def _format_signed_share_pts(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{float(value) * 100:.2f}%"


def _format_abs_pts(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{abs(float(value)) * 100:.2f}%"


def _format_signed_currency(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{format_currency(value)}"


def _format_currency_or_na(value):
    if value is None or pd.isna(value):
        return "N/A"
    return format_currency(value)


def _bullet_text(items):
    safe_items = [f"- {item}" for item in items if item]
    return "\n".join(safe_items) if safe_items else "- No metric-driven insights are available."
