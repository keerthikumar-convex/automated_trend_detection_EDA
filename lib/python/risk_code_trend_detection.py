import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    from st_aggrid import AgGrid, JsCode
except ImportError:
    AgGrid = None
    JsCode = None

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
    _aggregate_weighted_metrics,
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
AVERAGE_ULR_COLUMN = "AVERAGE_SELECTED_ULR"
RESERVING_SEGMENT_DISPLAY_COLUMN = "RESERVING_SEGMENT_DISPLAY"
RISK_CODE_POCKET_COLUMN = "RISK_CODE_POCKET"
SEGMENT_TOTAL_GWP_COLUMN = "SEGMENT_TOTAL_GWP"
PORTFOLIO_TOTAL_GWP_COLUMN = "TOTAL_MAPPED_GWP_FOR_ACCOUNTING_PERIOD"
SEGMENT_RISK_CODE_SHARE_COLUMN = "SEGMENT_RISK_CODE_SHARE"
PORTFOLIO_RISK_CODE_SHARE_COLUMN = "PORTFOLIO_RISK_CODE_SHARE"
SEGMENT_SHARE_CHANGE_COLUMN = "SEGMENT_SHARE_CHANGE_PTS"
PORTFOLIO_SHARE_CHANGE_COLUMN = "PORTFOLIO_SHARE_CHANGE_PTS"
POCKET_KEY_COLUMNS = [RESERVING_SEGMENT_COLUMN, RISK_CODE_COLUMN]

CATEGORY_PRIORITY_REVIEW = "Priority review"
CATEGORY_POSITIVE_DISCIPLINE = "Positive discipline"
CATEGORY_CONTROLLED_GROWTH = "Controlled growth"
CATEGORY_ORDER = [
    CATEGORY_PRIORITY_REVIEW,
]
CATEGORY_SORT = {category: index for index, category in enumerate(CATEGORY_ORDER)}
CATEGORY_COLORS = {
    CATEGORY_PRIORITY_REVIEW: "#e74c3c",
    CATEGORY_POSITIVE_DISCIPLINE: "#21a67a",
    CATEGORY_CONTROLLED_GROWTH: "#2f6fed",
}

POSITIVE_CONTROLLED_GROWTH = "Controlled growth"
POSITIVE_DISCIPLINE = "Positive discipline"
POSITIVE_STABLE_MATERIAL = "Stable material performer"
POSITIVE_ORDER = [
    POSITIVE_CONTROLLED_GROWTH,
    POSITIVE_DISCIPLINE,
    POSITIVE_STABLE_MATERIAL,
]
POSITIVE_SORT = {category: index for index, category in enumerate(POSITIVE_ORDER)}
COMBINED_CATEGORY_ORDER = [
    CATEGORY_PRIORITY_REVIEW,
    POSITIVE_DISCIPLINE,
    POSITIVE_CONTROLLED_GROWTH,
    POSITIVE_STABLE_MATERIAL,
    "Other",
]
COMBINED_CATEGORY_COLORS = {
    CATEGORY_PRIORITY_REVIEW: "#e74c3c",
    POSITIVE_DISCIPLINE: "#21a67a",
    POSITIVE_CONTROLLED_GROWTH: "#2f6fed",
    POSITIVE_STABLE_MATERIAL: "#7e3f98",
    "Priority Review": "#e74c3c",
    "Positive Discipline": "#21a67a",
    "Controlled Growth": "#2f6fed",
    "Stable Material Performer": "#7e3f98",
    "Other": "#94a3b8",
}
BUBBLE_CHART_CATEGORIES = [
    "Priority Review",
    "Positive Discipline",
    "Controlled Growth",
    "Stable Material Performer",
    "Other",
]

SEVERITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}
UNMAPPED_CODES = {"UNMAPPED"}
INVALID_RISK_CODES = {"", "NAN", "NONE", "NULL", "UNKNOWN", "<NA>"}

SENSITIVITY_PRESETS = {
    "Sensitive": {
        "min_ulr_deterioration_pts": 3.0,
        "min_current_ulr_pct": 50.0,
        "min_segment_share_increase_pts": 0.05,
        "min_latest_gwp_m": 10.0,
        "min_latest_segment_share_pct": 0.10,
        "min_latest_portfolio_share_pct": 0.01,
        "controlled_ulr_pct": 65.0,
        "stable_ulr_band_pts": 4.0,
        "stable_segment_share_band_pts": 0.15,
        "severe_current_ulr_threshold": 0.75,
        "severe_ulr_deterioration_threshold": 0.15,
        "material_gwp_increase_threshold": 10_000_000.0,
        "material_gwp_growth_threshold": 0.15,
        "meaningful_share_reduction_abs_threshold": 0.010,
    },
    "Balanced": {
        "min_ulr_deterioration_pts": 5.0,
        "min_current_ulr_pct": 50.0,
        "min_segment_share_increase_pts": 0.10,
        "min_latest_gwp_m": 25.0,
        "min_latest_segment_share_pct": 0.25,
        "min_latest_portfolio_share_pct": 0.02,
        "controlled_ulr_pct": 60.0,
        "stable_ulr_band_pts": 3.0,
        "stable_segment_share_band_pts": 0.10,
        "severe_current_ulr_threshold": 0.80,
        "severe_ulr_deterioration_threshold": 0.20,
        "material_gwp_increase_threshold": 20_000_000.0,
        "material_gwp_growth_threshold": 0.20,
        "meaningful_share_reduction_abs_threshold": 0.015,
    },
    "Conservative": {
        "min_ulr_deterioration_pts": 10.0,
        "min_current_ulr_pct": 60.0,
        "min_segment_share_increase_pts": 0.25,
        "min_latest_gwp_m": 50.0,
        "min_latest_segment_share_pct": 0.50,
        "min_latest_portfolio_share_pct": 0.05,
        "controlled_ulr_pct": 55.0,
        "stable_ulr_band_pts": 2.0,
        "stable_segment_share_band_pts": 0.05,
        "severe_current_ulr_threshold": 0.85,
        "severe_ulr_deterioration_threshold": 0.25,
        "material_gwp_increase_threshold": 50_000_000.0,
        "material_gwp_growth_threshold": 0.25,
        "meaningful_share_reduction_abs_threshold": 0.020,
    },
}

CUSTOM_RULE_STATE_KEY = "risk_code_trend_applied_custom_rules"
CUSTOM_RULE_VERSION_KEY = "risk_code_trend_custom_rule_version"
CUSTOM_RULE_WIDGET_PREFIX = "risk_code_trend_custom_rule"
CUSTOM_RULE_RESET_TO_BALANCED_KEY = "risk_code_trend_reset_custom_to_balanced"
ACTIVE_RULE_STATE_KEY = "risk_code_trend_active_rule_values"
ACTIVE_SENSITIVITY_STATE_KEY = "risk_code_trend_active_sensitivity"
TREND_RESULT_SIGNATURE_KEY = "risk_code_trend_result_signature"
TREND_RESULT_DF_KEY = "risk_code_trend_result_df"

CUSTOM_RULE_INPUT_LIMITS = {
    "min_ulr_deterioration_pts": (0.0, 200.0),
    "min_current_ulr_pct": (0.0, 300.0),
    "min_segment_share_increase_pts": (0.0, 100.0),
    "min_latest_gwp_m": (0.0, 10000.0),
    "min_latest_segment_share_pct": (0.0, 100.0),
    "min_latest_portfolio_share_pct": (0.0, 100.0),
    "controlled_ulr_pct": (0.0, 300.0),
    "stable_ulr_band_pts": (0.0, 200.0),
    "stable_segment_share_band_pts": (0.0, 100.0),
    "severe_current_ulr_threshold": (0.0, 300.0),
    "severe_ulr_deterioration_threshold": (0.0, 200.0),
    "material_gwp_increase_threshold": (0.0, 10000.0),
    "material_gwp_growth_threshold": (0.0, 1000.0),
    "meaningful_share_reduction_abs_threshold": (0.0, 100.0),
}

CUSTOM_RULE_INPUT_FORMATS = {
    "severe_current_ulr_threshold": {"display_scale": 100.0, "storage_scale": 0.01},
    "severe_ulr_deterioration_threshold": {"display_scale": 100.0, "storage_scale": 0.01},
    "material_gwp_increase_threshold": {"display_scale": 1 / 1_000_000.0, "storage_scale": 1_000_000.0},
    "material_gwp_growth_threshold": {"display_scale": 100.0, "storage_scale": 0.01},
    "meaningful_share_reduction_abs_threshold": {"display_scale": 100.0, "storage_scale": 0.01},
}

DETECTION_CARD_RULE_GROUPS = {
    "Priority Review": (
        (
            "Standard trigger",
            (
                ("ULR increase", "ulr_increase"),
                ("Current ULR", "current_ulr_min"),
                ("Share increase inside segment", "segment_share_increase"),
                ("Current GWP", "current_gwp"),
                ("Current share inside segment", "current_segment_share"),
                ("Current share of total portfolio", "current_portfolio_share"),
            ),
        ),
        (
            "Severe override",
            (
                ("Current ULR", "severe_current_ulr"),
                ("ULR increase", "severe_ulr_increase"),
                ("Current GWP", "current_gwp"),
                ("GWP increase", "material_gwp_increase"),
                ("GWP growth", "material_gwp_growth"),
                ("Share reduction is not meaningful", "share_reduction_not_meaningful"),
            ),
        ),
        (
            "Configuration",
            (
                ("Method", "method"),
                ("Preset", "preset"),
            ),
        ),
    ),
    "Positive Discipline": (
        (
            "Performance checks",
            (
                ("ULR increase", "ulr_increase"),
                ("Current ULR", "current_ulr_min"),
            ),
        ),
        (
            "Exposure checks",
            (
                ("Meaningful share reduction", "meaningful_share_reduction_definition"),
                ("Severe override", "severe_override_false"),
            ),
        ),
        (
            "Size / materiality checks",
            (
                ("Current GWP", "current_gwp"),
                ("Current share inside segment", "current_segment_share"),
            ),
        ),
        (
            "Configuration",
            (
                ("Method", "method"),
                ("Preset", "preset"),
            ),
        ),
    ),
    "Controlled Growth": (
        (
            "Performance checks",
            (
                ("Current ULR", "current_ulr_controlled"),
                ("ULR increase", "ulr_below_deterioration_threshold"),
            ),
        ),
        (
            "Exposure checks",
            (
                ("Share increase inside segment", "segment_share_increase"),
            ),
        ),
        (
            "Size / materiality checks",
            (
                ("Current GWP", "current_gwp"),
                ("Current share inside segment", "current_segment_share"),
            ),
        ),
        (
            "Configuration",
            (
                ("Method", "method"),
                ("Preset", "preset"),
            ),
        ),
    ),
    "Stable Material Performer": (
        (
            "Performance checks",
            (
                ("Current ULR", "current_ulr_controlled"),
                ("ULR movement band", "ulr_movement_band"),
            ),
        ),
        (
            "Exposure checks",
            (
                ("Share movement inside segment", "segment_share_band"),
            ),
        ),
        (
            "Size / materiality checks",
            (
                ("Current GWP", "current_gwp"),
                ("Current share inside segment", "current_segment_share"),
            ),
        ),
        (
            "Configuration",
            (
                ("Method", "method"),
                ("Preset", "preset"),
            ),
        ),
    ),
}


def render_risk_code_trend_detection_page():
    _apply_page_style()
    _apply_trend_page_style()

    st.title("Risk Code Trend Detection")
    st.caption(
        "Automatically flags reserving-segment/risk-code pockets where ULR is worsening while segment share is increasing."
    )

    st.sidebar.header("Risk Code Trend Filters")
    include_unmapped = st.sidebar.checkbox(
        "Include UNMAPPED risk code context",
        value=False,
        key="risk_code_trend_include_unmapped",
        help="Default is mapped risk codes only. Include UNMAPPED only for reconciliation and data-quality context.",
    )

    risk_source = _load_trend_risk_source(include_unmapped)
    broker_df = _load_trend_broker_source()
    segment_df = _load_trend_segment_source()

    if risk_source.empty:
        st.warning("No usable risk-code trend source rows are available.")
        return

    reserving_segment_options = _reserving_segment_options(risk_source)
    if not reserving_segment_options:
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

    scoped_source = _filter_reserving_segment(risk_source, selected_reserving_segment)
    if scoped_source.empty:
        st.warning("No risk-code rows are available for the selected reserving segment.")
        return

    scope_period_df, _ = _aggregate_scope_period_risk(
        scoped_source, portfolio_source=risk_source
    )
    if scope_period_df.empty:
        st.warning("No aggregated risk-code trend rows are available after filtering.")
        return
    portfolio_period_df, _ = _aggregate_scope_period_risk(
        risk_source, portfolio_source=risk_source
    )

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

    available_ulr_labels = [
        ULR_LABELS[col] for col in ULR_COLUMNS if col in scope_period_df.columns
    ]
    selected_ulr_types = st.sidebar.multiselect(
        "ULR type selector",
        options=available_ulr_labels,
        default=available_ulr_labels,
        key="risk_code_trend_ulr_types",
    )
    selected_ulr_columns = _selected_ulr_columns(scope_period_df, selected_ulr_types)
    if not selected_ulr_columns:
        st.warning("Select at least one available ULR type to run trend detection.")
        return

    method_options = [
        "Worst selected ULR deterioration",
        "Average selected ULR deterioration",
    ]
    if len(selected_ulr_columns) == 1:
        method_options.append("Specific selected ULR only")
    detection_method = st.sidebar.selectbox(
        "ULR detection method",
        options=method_options,
        index=0,
        key="risk_code_trend_detection_method",
    )

    thresholds = _render_threshold_controls()
    thresholds["detection_method"] = detection_method
    thresholds["selected_ulr_labels"] = [
        ULR_LABELS.get(col, col) for col in selected_ulr_columns
    ]
    category_filter = [CATEGORY_PRIORITY_REVIEW]

    active_risk_codes = (
        selected_risk_codes if selected_risk_codes else risk_code_options
    )
    filtered_scope_df = scope_period_df.copy()
    if selected_risk_codes:
        filtered_scope_df = filtered_scope_df[
            filtered_scope_df[RISK_CODE_COLUMN].isin(selected_risk_codes)
        ].copy()
    trend_signature = _trend_result_signature(
        include_unmapped=include_unmapped,
        selected_reserving_segment=selected_reserving_segment,
        selected_period=selected_period,
        lookback_start_period=lookback_start_period,
        selected_risk_codes=selected_risk_codes,
        selected_ulr_columns=selected_ulr_columns,
        detection_method=detection_method,
        thresholds=thresholds,
    )
    trend_df = _trend_result_from_session_cache(
        trend_signature,
        filtered_scope_df,
        selected_period,
        lookback_start_period,
        selected_ulr_columns,
        detection_method,
        thresholds,
    )
    if trend_df.empty:
        st.warning("No risk-code rows have enough baseline and latest data for the selected period range.")
        return

    categorized_df = _categorized_trends(trend_df)
    positive_df = _positive_trends(trend_df, thresholds)
    displayed_df = _sort_trend_rows(
        categorized_df[categorized_df["DETECTION_CATEGORY"].isin(category_filter)].copy()
    )
    positive_filter = thresholds["positive_category_filter"]
    displayed_positive_df = _sort_positive_rows(
        positive_df[positive_df["POSITIVE_CATEGORY"].isin(positive_filter)].copy()
    )
    combined_map_df = _combined_map_rows(
        trend_df,
        category_filter=category_filter,
        positive_filter=positive_filter,
        include_positive_performers=thresholds["include_positive_performers"],
    )
    top_n_alerts = int(thresholds["top_n_alerts"])
    displayed_top_df = displayed_df.head(top_n_alerts)
    displayed_positive_top_df = displayed_positive_df.head(top_n_alerts)

    selected_period_label = period_labels.get(selected_period, selected_period)
    start_period_label = period_labels.get(lookback_start_period, lookback_start_period)
    scope_label = selected_reserving_segment or ALL_RESERVING_SEGMENTS

    _render_header_kpis(
        scope_period_df,
        portfolio_period_df,
        trend_df,
        categorized_df,
        selected_period,
        thresholds,
    )

    st.subheader("2. Risk Code Detection Summary")
    detection_results_df = _combined_detection_results(
        trend_df,
        thresholds,
        category_filter=category_filter,
        positive_filter=positive_filter,
        include_other=True,
    )
    _render_detection_summary(
        detection_results_df,
        thresholds,
        start_period_label,
        selected_period_label,
    )

    st.subheader("3. Risk Code Trend Opportunity & Alert Map")
    st.caption(
        "Each bubble is one reserving-segment/risk-code pocket. X-axis shows ULR deterioration. "
        "Y-axis shows change in risk-code share inside the reserving segment. Bubble size shows current GWP."
    )
    map_frames = _build_portfolio_map_animation_frames(
        filtered_scope_df,
        lookback_start_period,
        selected_period,
        selected_ulr_columns,
        detection_method,
        thresholds,
        category_filter=category_filter,
        positive_filter=positive_filter,
    )
    if len(map_frames) < 2:
        st.info("Select at least two accounting periods for trend detection and portfolio-map animation.")
    else:
        map_fig = plot_animated_contradiction_map(
            map_frames,
            thresholds,
            scope_label=scope_label,
            fallback_period_range_label=f"{start_period_label} to {selected_period_label}",
        )
        if map_fig is not None:
            st.plotly_chart(map_fig, use_container_width=True)
        else:
            st.info("No categorized risk-code trends match the current category filter.")

    st.subheader("4. Why this risk-code pocket was flagged")
    st.caption(
        "Select a classified risk-code pocket to see how ULR, segment share, and GWP moved from the lookback period to the selected period."
    )
    _render_selected_risk_code_evidence(
        scope_period_df,
        trend_df,
        detection_results_df,
        selected_ulr_columns,
        selected_period,
        lookback_start_period,
        thresholds,
    )

    st.subheader("5. Risk Code ULR Diagnostic Bubble Chart")
    st.caption(
        "This chart shows the selected classified segment/risk-code pockets by weighted ULR and weighted GWP over time. Use the category selector to focus on Priority Review, Positive Discipline, Controlled Growth, Stable Material Performer, or Other."
    )
    bubble_chart_category = st.selectbox(
        "Bubble chart category",
        options=BUBBLE_CHART_CATEGORIES,
        index=0,
        key="risk_code_trend_bubble_chart_category",
    )
    if selected_period == lookback_start_period:
        st.info("At least two accounting periods are needed to animate ULR movement.")
    else:
        bubble_fig = plot_risk_code_ulr_diagnostic_bubble(
            filtered_scope_df,
            trend_df,
            selected_period,
            lookback_start_period,
            selected_ulr_columns,
            bubble_chart_category,
            top_n=15,
        )
        if bubble_fig is not None:
            st.plotly_chart(bubble_fig, use_container_width=True)
        else:
            st.info("No ULR diagnostic bubble chart is available for the selected filters.")


@st.cache_data(show_spinner=False, ttl=600)
def _load_trend_risk_source(include_unmapped):
    return prepare_trend_risk_code_data(
        load_dataiku_dataset(RISK_CODE_DATASET),
        include_unmapped=include_unmapped,
        dataset_label=RISK_CODE_DATASET,
    )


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


def _trend_result_from_session_cache(
    signature,
    filtered_scope_df,
    selected_period,
    lookback_start_period,
    selected_ulr_columns,
    detection_method,
    thresholds,
):
    if (
        st.session_state.get(TREND_RESULT_SIGNATURE_KEY) == signature
        and TREND_RESULT_DF_KEY in st.session_state
    ):
        return st.session_state[TREND_RESULT_DF_KEY].copy()

    trend_df = build_risk_code_trend_detection(
        filtered_scope_df,
        selected_period=selected_period,
        lookback_start_period=lookback_start_period,
        selected_ulr_columns=selected_ulr_columns,
        detection_method=detection_method,
        thresholds=thresholds,
    )
    st.session_state[TREND_RESULT_SIGNATURE_KEY] = signature
    st.session_state[TREND_RESULT_DF_KEY] = trend_df.copy()
    return trend_df


def _trend_result_signature(
    include_unmapped,
    selected_reserving_segment,
    selected_period,
    lookback_start_period,
    selected_risk_codes,
    selected_ulr_columns,
    detection_method,
    thresholds,
):
    threshold_keys = (
        "min_ulr_deterioration_pts",
        "min_current_ulr_pct",
        "min_segment_share_increase_pts",
        "min_latest_gwp_m",
        "min_latest_segment_share_pct",
        "min_latest_portfolio_share_pct",
        "controlled_ulr_pct",
        "stable_ulr_band_pts",
        "stable_segment_share_band_pts",
        "severe_current_ulr_threshold",
        "severe_ulr_deterioration_threshold",
        "material_gwp_increase_threshold",
        "material_gwp_growth_threshold",
        "meaningful_share_reduction_abs_threshold",
        "sensitivity_preset",
    )
    threshold_signature = tuple(
        (key, _signature_value(thresholds.get(key))) for key in threshold_keys
    )
    return (
        bool(include_unmapped),
        selected_reserving_segment or ALL_RESERVING_SEGMENTS,
        selected_period,
        lookback_start_period,
        tuple(sorted(str(code) for code in selected_risk_codes)),
        tuple(str(col) for col in selected_ulr_columns),
        detection_method,
        threshold_signature,
    )


def _signature_value(value):
    if isinstance(value, float):
        return round(value, 8)
    return value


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
    numeric_cols = [PREMIUM_COLUMN, POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN] + ULR_COLUMNS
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
    cleaned = cleaned[pd.to_numeric(cleaned[PREMIUM_COLUMN], errors="coerce") > 0].copy()
    if cleaned.empty:
        return cleaned

    _normalise_reserving_segment_column(cleaned)
    for col in ULR_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = _normalise_ulr_series(cleaned[col])
        else:
            cleaned[col] = np.nan
    return cleaned


def build_risk_code_trend_detection(
    scope_period_df,
    selected_period,
    lookback_start_period,
    selected_ulr_columns,
    detection_method,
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

    rows = []
    for pocket_key, group in source.groupby(POCKET_KEY_COLUMNS, dropna=False):
        reserving_segment, risk_code = _normalise_pocket_key(pocket_key)
        ordered = group.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
        latest_candidates = ordered[ordered[PERIOD_DATE_COLUMN] <= selected_date]
        baseline_candidates = ordered[ordered[PERIOD_DATE_COLUMN] >= start_date]
        if latest_candidates.empty or baseline_candidates.empty:
            continue
        baseline = baseline_candidates.iloc[0]
        latest = latest_candidates.iloc[-1]

        trigger = _select_trigger_ulr(
            baseline, latest, selected_ulr_columns, detection_method
        )
        if not trigger:
            continue

        baseline_gwp = float(baseline[PREMIUM_COLUMN])
        latest_gwp = float(latest[PREMIUM_COLUMN])
        baseline_segment_share = float(baseline[SEGMENT_RISK_CODE_SHARE_COLUMN])
        latest_segment_share = float(latest[SEGMENT_RISK_CODE_SHARE_COLUMN])
        baseline_portfolio_share = float(
            baseline.get(PORTFOLIO_RISK_CODE_SHARE_COLUMN, np.nan)
        )
        latest_portfolio_share = float(
            latest.get(PORTFOLIO_RISK_CODE_SHARE_COLUMN, np.nan)
        )
        segment_share_change = latest_segment_share - baseline_segment_share
        portfolio_share_change = latest_portfolio_share - baseline_portfolio_share
        row = {
            RESERVING_SEGMENT_COLUMN: reserving_segment,
            RISK_CODE_COLUMN: risk_code,
            RISK_CODE_POCKET_COLUMN: _format_pocket_label(
                reserving_segment, risk_code
            ),
            RESERVING_SEGMENT_DISPLAY_COLUMN: latest.get(
                RESERVING_SEGMENT_DISPLAY_COLUMN, reserving_segment
            ),
            "BASELINE_PERIOD": baseline[PERIOD_STR_COLUMN],
            "BASELINE_PERIOD_LABEL": baseline[PERIOD_LABEL_COLUMN],
            "LATEST_PERIOD": latest[PERIOD_STR_COLUMN],
            "LATEST_PERIOD_LABEL": latest[PERIOD_LABEL_COLUMN],
            "BASELINE_GWP": baseline_gwp,
            "LATEST_GWP": latest_gwp,
            "GWP_CHANGE": latest_gwp - baseline_gwp,
            "GWP_GROWTH_PCT": (
                (latest_gwp - baseline_gwp) / baseline_gwp
                if baseline_gwp > 0
                else np.nan
            ),
            "BASELINE_SEGMENT_SHARE": baseline_segment_share,
            "LATEST_SEGMENT_SHARE": latest_segment_share,
            SEGMENT_SHARE_CHANGE_COLUMN: segment_share_change,
            "BASELINE_PORTFOLIO_SHARE": baseline_portfolio_share,
            "LATEST_PORTFOLIO_SHARE": latest_portfolio_share,
            PORTFOLIO_SHARE_CHANGE_COLUMN: portfolio_share_change,
            "BASELINE_SHARE": baseline_segment_share,
            "LATEST_SHARE": latest_segment_share,
            "SHARE_CHANGE_PTS": segment_share_change,
            **trigger,
        }
        for col in selected_ulr_columns:
            row[f"BASELINE_{col}"] = baseline[col] if col in baseline.index else np.nan
            row[f"LATEST_{col}"] = latest[col] if col in latest.index else np.nan
            row[f"{col}_CHANGE_PTS"] = (
                latest[col] - baseline[col]
                if col in baseline.index
                and col in latest.index
                and pd.notna(baseline[col])
                and pd.notna(latest[col])
                else np.nan
            )
        row["SHARE_REDUCTION_ABS"] = _share_reduction_abs(row)
        row["MEANINGFUL_SHARE_REDUCTION"] = _meaningful_share_reduction(row, thresholds)
        row["SEVERE_PRIORITY_OVERRIDE"] = _severe_priority_override(row, thresholds)
        row["PRIORITY_TRIGGER_TYPE"] = _priority_trigger_type(row, thresholds)
        row["DETECTION_CATEGORY"] = _detection_category(row, thresholds)
        row["SEVERITY"] = _severity(row)
        row["TREND_SCORE"] = _trend_score(row)
        row["COMPUTED_REASON"] = _computed_reason(row, thresholds)
        row["POSITIVE_CATEGORY"] = _positive_category(row, thresholds)
        row["POSITIVE_SCORE"] = _positive_score(row, thresholds)
        row["POSITIVE_REASON"] = _positive_reason(row, thresholds)
        row["COMBINED_CATEGORY"] = _combined_category(row)
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    trend_df = pd.DataFrame(rows)
    return _sort_trend_rows(trend_df)


PORTFOLIO_MAP_HOVER_COLUMNS = [
    RISK_CODE_POCKET_COLUMN,
    RESERVING_SEGMENT_COLUMN,
    RISK_CODE_COLUMN,
    "COMBINED_CATEGORY",
    "SEVERITY",
    "TRIGGER_ULR_TYPE",
    "BASELINE_ULR_LABEL",
    "LATEST_ULR_LABEL",
    "ULR_CHANGE_LABEL",
    "BASELINE_SHARE_LABEL",
    "LATEST_SHARE_LABEL",
    "SHARE_CHANGE_LABEL",
    "LATEST_PORTFOLIO_SHARE_LABEL",
    "BASELINE_GWP_LABEL",
    "LATEST_GWP_LABEL",
    "GWP_CHANGE_LABEL",
    "LATEST_PERIOD_LABEL",
    "PERIOD_RANGE_LABEL",
    "PRIORITY_TRIGGER_TYPE_LABEL",
    "MEANINGFUL_SHARE_REDUCTION_LABEL",
    "GWP_GROWTH_LABEL",
]


def plot_contradiction_map(trend_df, thresholds, scope_label, period_range_label):
    if trend_df.empty:
        return None

    display_df, bubble_sizeref = _prepare_portfolio_map_display_df(
        trend_df,
        period_range_label=period_range_label,
    )
    fig = go.Figure()
    for category in COMBINED_CATEGORY_ORDER:
        temp = display_df[display_df["COMBINED_CATEGORY"] == category].copy()
        fig.add_trace(
            _portfolio_map_trace(
                temp,
                category,
                bubble_sizeref,
                scope_label=scope_label,
                visible=True if category == CATEGORY_PRIORITY_REVIEW else "legendonly",
            )
        )

    x_threshold = thresholds["min_ulr_deterioration_pts"]
    y_threshold = thresholds["min_segment_share_increase_pts"]
    x_range = _chart_range(
        display_df["ULR_CHANGE_DISPLAY"],
        threshold=x_threshold,
        cap=thresholds["chart_ulr_change_cap_pts"] if thresholds["apply_chart_cap"] else None,
    )
    y_range = _chart_range(display_df["SHARE_CHANGE_DISPLAY"], threshold=y_threshold)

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
    x_threshold = thresholds["min_ulr_deterioration_pts"]
    y_threshold = thresholds["min_segment_share_increase_pts"]
    x_range = _chart_range(
        all_display_df["ULR_CHANGE_DISPLAY"],
        threshold=x_threshold,
        cap=thresholds["chart_ulr_change_cap_pts"] if thresholds["apply_chart_cap"] else None,
    )
    y_range = _chart_range(all_display_df["SHARE_CHANGE_DISPLAY"], threshold=y_threshold)

    initial_index = len(prepared_frames) - 1
    initial_frame = prepared_frames[initial_index]
    fig = go.Figure()
    for category in COMBINED_CATEGORY_ORDER:
        temp = _portfolio_map_category_frame(initial_frame["display_df"], category)
        fig.add_trace(
            _portfolio_map_trace(
                temp,
                category,
                initial_frame["bubble_sizeref"],
                scope_label=scope_label,
                visible=True if category == CATEGORY_PRIORITY_REVIEW else "legendonly",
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
                    for category in COMBINED_CATEGORY_ORDER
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
    filtered_scope_df,
    lookback_start_period,
    selected_period,
    selected_ulr_columns,
    detection_method,
    thresholds,
    category_filter,
    positive_filter,
):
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
            selected_ulr_columns=selected_ulr_columns,
            detection_method=detection_method,
            thresholds=thresholds,
        )
        frame_map_df = _combined_map_rows(
            frame_trend_df,
            category_filter=category_filter,
            positive_filter=positive_filter,
            include_positive_performers=thresholds.get("include_positive_performers", True),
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
                "map_df": frame_map_df,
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
        plot_df["COMBINED_CATEGORY"] = plot_df.apply(_combined_category, axis=1)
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
            "Trigger ULR: %{customdata[5]}<br>"
            "Baseline ULR: %{customdata[6]}<br>"
            "Current ULR: %{customdata[7]}<br>"
            "ULR change: %{customdata[8]}<br>"
            "Baseline share inside segment: %{customdata[9]}<br>"
            "Current share inside segment: %{customdata[10]}<br>"
            "Share change inside segment: %{customdata[11]}<br>"
            "Current share of total portfolio: %{customdata[12]}<br>"
            "Baseline weighted GWP: %{customdata[13]}<br>"
            "Current weighted GWP: %{customdata[14]}<br>"
            "GWP change: %{customdata[15]}<br>"
            "Priority trigger type: %{customdata[18]}<br>"
            "Meaningful share reduction: %{customdata[19]}<br>"
            "Weighted GWP growth: %{customdata[20]}<br>"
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
    x_threshold = thresholds["min_ulr_deterioration_pts"]
    y_threshold = thresholds["min_segment_share_increase_pts"]
    fig.add_vline(
        x=x_threshold,
        line_dash="dash",
        line_color="#334155",
        line_width=2,
        annotation_text=f"ULR alert threshold: +{x_threshold:.1f} pts",
        annotation_position="top",
        annotation_font_size=12,
        annotation_font_color="#111827",
        annotation_bgcolor="rgba(255,255,255,0.80)",
    )
    fig.add_hline(
        y=y_threshold,
        line_dash="dash",
        line_color="#334155",
        line_width=2,
    )
    fig.add_annotation(
        x=x_range[1],
        y=y_threshold,
        text=f"Share increase threshold: +{y_threshold:.2f} pts",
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
            title=dict(text="Detection category", font=dict(color="#111827", size=12)),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color="#111827", size=12),
        ),
        xaxis_title="ULR change from baseline to current, percentage points",
        yaxis_title="Change in risk-code share inside segment, percentage points",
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
        "POSITIVE_CATEGORY",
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
        "PRIORITY_TRIGGER_TYPE",
        "MEANINGFUL_SHARE_REDUCTION",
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
    metadata_df["PRIORITY_TRIGGER_TYPE_LABEL"] = metadata_df[
        "PRIORITY_TRIGGER_TYPE"
    ].fillna("")
    metadata_df["MEANINGFUL_SHARE_REDUCTION_LABEL"] = metadata_df[
        "MEANINGFUL_SHARE_REDUCTION"
    ].map(_format_bool_flag)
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
        "PRIORITY_TRIGGER_TYPE_LABEL",
        "MEANINGFUL_SHARE_REDUCTION_LABEL",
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
    long_df["ULR_TYPE"] = (
        long_df["ULR_COLUMN"].map(ULR_LABELS).fillna(long_df["ULR_COLUMN"])
    )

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
    subplot_titles = [ULR_LABELS.get(col, col) for col in selected_ulr_columns]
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
        "PRIORITY_TRIGGER_TYPE_LABEL",
        "MEANINGFUL_SHARE_REDUCTION_LABEL",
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
            name=ULR_LABELS.get(ulr_col, ulr_col),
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
                "Priority trigger type: %{customdata[15]}<br>"
                "Meaningful share reduction: %{customdata[16]}<br>"
                "Weighted GWP growth: %{customdata[17]}"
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

    df = df.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    df["TRIGGER_ULR"] = _series_trigger_ulr(df, selected_ulr_columns, trigger_ulr_column)
    df["TRIGGER_ULR_DISPLAY"] = df["TRIGGER_ULR"] * 100
    df["SHARE_DISPLAY"] = df[SEGMENT_RISK_CODE_SHARE_COLUMN] * 100
    df["WEIGHTED_GWP_LABEL"] = df[PREMIUM_COLUMN].map(format_currency)
    df["PORTFOLIO_SHARE_LABEL"] = (
        df[PORTFOLIO_RISK_CODE_SHARE_COLUMN].map(_format_pct)
        if PORTFOLIO_RISK_CODE_SHARE_COLUMN in df.columns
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
            "WEIGHTED_GWP_LABEL",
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
                "Weighted GWP: %{customdata[7]}<br>"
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
                "Weighted GWP: %{customdata[7]}<br>"
                "Portfolio share: %{customdata[8]}"
                "<extra></extra>"
            ),
        )
    )
    y_max = df["TRIGGER_ULR_DISPLAY"].max()
    if thresholds["apply_chart_cap"]:
        y_max = min(max(y_max, thresholds["min_current_ulr_pct"]), thresholds["chart_ulr_level_cap_pct"])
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
            range=[0, max(y_max * 1.15, thresholds["min_current_ulr_pct"] + 5, 10)],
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


def plot_risk_code_weighted_gwp_context(
    scope_period_df,
    trend_df,
    selected_period,
    lookback_start_period,
    selected_ulr_columns,
    top_n=15,
):
    if scope_period_df.empty:
        return None

    periods = _portfolio_map_animation_periods(
        scope_period_df,
        lookback_start_period,
        selected_period,
    )
    if not periods:
        return None

    latest_df = _period_or_latest_before(scope_period_df, selected_period)
    if latest_df.empty:
        return None

    top_latest_df = (
        latest_df.sort_values(PREMIUM_COLUMN, ascending=False)
        .head(top_n)
        .copy()
        .reset_index(drop=True)
    )
    if top_latest_df.empty:
        return None

    top_latest_df["LATEST_RANK"] = top_latest_df.index + 1
    top_latest_df["POCKET_KEY"] = list(
        zip(top_latest_df[RESERVING_SEGMENT_COLUMN], top_latest_df[RISK_CODE_COLUMN])
    )
    top_key_order = top_latest_df["POCKET_KEY"].tolist()
    top_keys = set(top_key_order)
    y_order = [_format_risk_code_first_pocket_key(key) for key in top_key_order]
    y_axis_tick_text = [
        _format_risk_code_first_pocket_key((_truncate_label(segment, 42), risk_code))
        for segment, risk_code in top_key_order
    ]

    movement_cols = [
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        "TRIGGER_ULR_TYPE",
        "TRIGGER_ULR_CHANGE_PTS",
        "DETECTION_CATEGORY",
        "POSITIVE_CATEGORY",
        "POSITIVE_SCORE",
        "COMBINED_CATEGORY",
        "SEVERITY",
    ]
    movement = trend_df[[col for col in movement_cols if col in trend_df.columns]].copy()
    if not movement.empty:
        movement["LATEST_CATEGORY"] = movement.apply(_headline_detection_category, axis=1)
    else:
        movement = pd.DataFrame(columns=POCKET_KEY_COLUMNS + ["LATEST_CATEGORY"])

    metadata = top_latest_df[
        POCKET_KEY_COLUMNS + ["LATEST_RANK", PREMIUM_COLUMN]
    ].rename(columns={PREMIUM_COLUMN: "LATEST_WEIGHTED_GWP"})
    metadata = metadata.merge(movement, on=POCKET_KEY_COLUMNS, how="left")
    metadata["LATEST_CATEGORY"] = metadata["LATEST_CATEGORY"].fillna("Other")
    metadata["TRIGGER_ULR_TYPE"] = metadata.get("TRIGGER_ULR_TYPE", "N/A")
    metadata["ULR_MOVEMENT_LABEL"] = metadata.get(
        "TRIGGER_ULR_CHANGE_PTS", pd.Series(index=metadata.index, dtype=float)
    ).map(_format_signed_pts)
    metadata["DETECTION_CATEGORY"] = metadata.get("DETECTION_CATEGORY", "Below threshold")
    metadata["POSITIVE_CATEGORY"] = metadata.get("POSITIVE_CATEGORY", "None")
    metadata["COMBINED_CATEGORY"] = metadata.get("COMBINED_CATEGORY", "Other")
    metadata["SEVERITY"] = metadata.get("SEVERITY", "N/A")
    metadata["POSITIVE_SCORE_LABEL"] = metadata.get(
        "POSITIVE_SCORE", pd.Series(index=metadata.index, dtype=float)
    ).map(lambda value: "N/A" if pd.isna(value) else f"{value:.1f}")
    metadata["LATEST_WEIGHTED_GWP_LABEL"] = metadata["LATEST_WEIGHTED_GWP"].map(
        format_currency
    )

    period_values = [row[PERIOD_STR_COLUMN] for row in periods]
    initial_period = (
        selected_period if selected_period in period_values else period_values[-1]
    )
    active_period_index = period_values.index(initial_period)

    chart_df = scope_period_df[
        scope_period_df[PERIOD_STR_COLUMN].isin(period_values)
    ].copy()
    chart_df["POCKET_KEY"] = list(
        zip(chart_df[RESERVING_SEGMENT_COLUMN], chart_df[RISK_CODE_COLUMN])
    )
    chart_df = chart_df[chart_df["POCKET_KEY"].isin(top_keys)].copy()
    if chart_df.empty:
        return None

    chart_df = chart_df.merge(metadata, on=POCKET_KEY_COLUMNS, how="inner")
    chart_df["RISK_CODE_FIRST_POCKET"] = chart_df["POCKET_KEY"].map(
        _format_risk_code_first_pocket_key
    )
    chart_df["SEGMENT_SHARE_LABEL"] = chart_df[SEGMENT_RISK_CODE_SHARE_COLUMN].map(
        _format_pct
    )
    chart_df["WEIGHTED_GWP_LABEL"] = chart_df[PREMIUM_COLUMN].map(format_currency)
    chart_df["SELECTED_ULR_LABELS"] = chart_df.apply(
        lambda row: _selected_ulr_text(row, selected_ulr_columns), axis=1
    )
    chart_df["BAR_COLOR"] = chart_df["LATEST_CATEGORY"].map(
        lambda category: COMBINED_CATEGORY_COLORS.get(category, "#64748b")
    )
    chart_df["LATEST_CATEGORY"] = chart_df["LATEST_CATEGORY"].fillna("Other")

    x_max = float(pd.to_numeric(chart_df[PREMIUM_COLUMN], errors="coerce").max())
    if not np.isfinite(x_max) or x_max <= 0:
        x_max = 1.0
    x_range = [0, x_max * 1.12]

    hover_cols = [
        "LATEST_RANK",
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        "WEIGHTED_GWP_LABEL",
        "LATEST_WEIGHTED_GWP_LABEL",
        "SEGMENT_SHARE_LABEL",
        "SELECTED_ULR_LABELS",
        "TRIGGER_ULR_TYPE",
        "ULR_MOVEMENT_LABEL",
        "LATEST_CATEGORY",
        "POSITIVE_SCORE_LABEL",
        "SEVERITY",
        PERIOD_LABEL_COLUMN,
    ]

    def _ranking_frame_df(frame_period):
        frame_df = chart_df[chart_df[PERIOD_STR_COLUMN].eq(frame_period)].copy()
        frame_keys = set(
            zip(frame_df[RESERVING_SEGMENT_COLUMN], frame_df[RISK_CODE_COLUMN])
        )
        missing_df = metadata[
            ~metadata[POCKET_KEY_COLUMNS]
            .apply(tuple, axis=1)
            .isin(frame_keys)
        ].copy()
        if not missing_df.empty:
            missing_df[PERIOD_STR_COLUMN] = frame_period
            missing_df[PERIOD_LABEL_COLUMN] = frame_period
            missing_df[PREMIUM_COLUMN] = 0
            missing_df["WEIGHTED_GWP_LABEL"] = format_currency(0)
            missing_df["SEGMENT_SHARE_LABEL"] = "N/A"
            missing_df["SELECTED_ULR_LABELS"] = "N/A"
            missing_df["RISK_CODE_FIRST_POCKET"] = list(
                zip(missing_df[RESERVING_SEGMENT_COLUMN], missing_df[RISK_CODE_COLUMN])
            )
            missing_df["RISK_CODE_FIRST_POCKET"] = missing_df[
                "RISK_CODE_FIRST_POCKET"
            ].map(_format_risk_code_first_pocket_key)
            missing_df["BAR_COLOR"] = missing_df["LATEST_CATEGORY"].map(
                lambda category: COMBINED_CATEGORY_COLORS.get(category, "#64748b")
            )
            frame_df = pd.concat([frame_df, missing_df], ignore_index=True)
        return frame_df.sort_values("LATEST_RANK", ascending=True)

    def _bar_trace(frame_period):
        frame_df = _ranking_frame_df(frame_period)
        return go.Bar(
            x=frame_df[PREMIUM_COLUMN],
            y=frame_df["RISK_CODE_FIRST_POCKET"],
            orientation="h",
            marker=dict(color=frame_df["BAR_COLOR"]),
            customdata=frame_df[hover_cols].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Latest-period rank: %{customdata[0]}<br>"
                "Reserving segment: %{customdata[1]}<br>"
                "Risk code: %{customdata[2]}<br>"
                "Accounting period: %{customdata[12]}<br>"
                "Frame weighted GWP: %{customdata[3]}<br>"
                "Latest weighted GWP: %{customdata[4]}<br>"
                "Current share inside segment: %{customdata[5]}<br>"
                "Selected ULRs: %{customdata[6]}<br>"
                "Trigger ULR: %{customdata[7]}<br>"
                "ULR movement: %{customdata[8]}<br>"
                "Latest category: %{customdata[9]}<br>"
                "Positive score: %{customdata[10]}<br>"
                "Severity: %{customdata[11]}"
                "<extra></extra>"
            ),
        )

    fig = go.Figure(
        data=[_bar_trace(initial_period)],
        frames=[
            go.Frame(name=period, data=[_bar_trace(period)])
            for period in period_values
        ],
    )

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
        for period in period_values
    ]

    fig.update_layout(
        template="plotly_white",
        height=max(520, len(top_latest_df) * 34 + 190),
        margin=dict(l=220, r=70, t=70, b=135),
        paper_bgcolor="white",
        plot_bgcolor="#fbfcfe",
        font=dict(size=13, color="#111827"),
        title=dict(
            text=f"Top {len(top_latest_df)} segment/risk-code pockets by latest weighted GWP",
            font=dict(size=18, color="#111827"),
            x=0,
            xanchor="left",
        ),
        xaxis_title="Weighted GWP",
        yaxis_title="Risk code + reserving segment",
        showlegend=False,
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "showactive": False,
                "x": 0.12,
                "y": -0.18,
                "xanchor": "left",
                "yanchor": "top",
                "bgcolor": "white",
                "bordercolor": "#94a3b8",
                "borderwidth": 1,
                "font": {"size": 12, "color": "#111827"},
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
                "y": -0.18,
                "len": 0.72,
                "bgcolor": "white",
                "activebgcolor": "#dbeafe",
                "bordercolor": "#94a3b8",
                "borderwidth": 1,
                "tickcolor": "#111827",
                "ticklen": 7,
                "currentvalue": {
                    "prefix": "Accounting Period: ",
                    "font": {"size": 14, "color": "#111827"},
                },
                "font": {"size": 11, "color": "#111827"},
                "pad": {"t": 36, "b": 6},
                "steps": slider_steps,
            }
        ],
    )
    fig.update_xaxes(
        gridcolor="#e5e7eb",
        tickprefix="$",
        range=x_range,
        title_font=dict(size=14, color="#111827"),
        tickfont=dict(size=12, color="#111827"),
    )
    fig.update_yaxes(
        autorange="reversed",
        categoryorder="array",
        categoryarray=list(reversed(y_order)),
        tickmode="array",
        tickvals=y_order,
        ticktext=y_axis_tick_text,
        gridcolor="#eef2f7",
        title_font=dict(size=14, color="#111827"),
        tickfont=dict(size=12, color="#111827"),
        automargin=True,
    )
    return fig


def _render_period_selector(period_options, period_labels):
    period_values = [period for period, _ in period_options]
    default_period = _default_accounting_period(period_options)
    return st.sidebar.selectbox(
        "Accounting period",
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
        "Lookback start period",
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
            "Risk code filter",
            options=risk_code_options,
            default=[],
            key="risk_code_trend_risk_codes_segment",
            help=help_text,
        )

    with st.sidebar.expander("Optional: filter specific risk codes", expanded=False):
        return st.multiselect(
            "Risk code filter",
            options=risk_code_options,
            default=[],
            key="risk_code_trend_risk_codes_all_segments",
            help=help_text,
        )


def _render_threshold_controls():
    if st.session_state.pop(CUSTOM_RULE_RESET_TO_BALANCED_KEY, False):
        st.session_state["risk_code_trend_sensitivity"] = "Balanced"

    sensitivity = st.sidebar.selectbox(
        "Detection sensitivity preset",
        options=["Sensitive", "Balanced", "Conservative", "Custom"],
        index=1,
        key="risk_code_trend_sensitivity",
    )

    if sensitivity == "Custom":
        rule_values, active_sensitivity = _render_custom_rule_form()
    else:
        _clear_custom_rule_session()
        rule_values = _rule_values_from_preset(sensitivity)
        _set_active_rule_values(rule_values, sensitivity)
        active_sensitivity = sensitivity
        _render_rule_summary("Preset rules", rule_values)

    with st.sidebar.expander("Detection display options", expanded=False):
        top_n_alerts = st.slider(
            "Top N alerts to show",
            min_value=5,
            max_value=50,
            value=15,
            key="risk_code_trend_top_n_alerts",
        )

    thresholds = _thresholds_from_rule_values(rule_values, active_sensitivity)
    thresholds.update(
        {
            "include_positive_performers": True,
            "positive_category_filter": POSITIVE_ORDER,
            "top_n_alerts": int(top_n_alerts),
        }
    )
    return thresholds


def _rule_values_from_preset(sensitivity):
    values = SENSITIVITY_PRESETS.get(sensitivity, SENSITIVITY_PRESETS["Balanced"])
    return _complete_rule_values(values)


def _complete_rule_values(values):
    defaults = SENSITIVITY_PRESETS["Balanced"]
    completed = {key: float(defaults[key]) for key in defaults}
    alias_map = {
        "min_latest_ulr_pct": "min_current_ulr_pct",
        "min_share_increase_pts": "min_segment_share_increase_pts",
        "min_latest_share_pct": "min_latest_segment_share_pct",
        "stable_share_band_pts": "stable_segment_share_band_pts",
    }
    normalised_values = {}
    for key, value in (values or {}).items():
        normalised_values[alias_map.get(key, key)] = value
    for key, value in normalised_values.items():
        if key in completed:
            completed[key] = float(value)
    return completed


def _custom_rule_session_values():
    if CUSTOM_RULE_STATE_KEY not in st.session_state:
        st.session_state[CUSTOM_RULE_STATE_KEY] = _visible_rule_values(
            _active_rule_session_values()
        )
    return _complete_rule_values(st.session_state[CUSTOM_RULE_STATE_KEY])


def _active_rule_session_values():
    if ACTIVE_RULE_STATE_KEY not in st.session_state:
        _set_active_rule_values(SENSITIVITY_PRESETS["Balanced"], "Balanced")
    return _complete_rule_values(st.session_state[ACTIVE_RULE_STATE_KEY])


def _active_sensitivity_label():
    if ACTIVE_SENSITIVITY_STATE_KEY not in st.session_state:
        _set_active_rule_values(SENSITIVITY_PRESETS["Balanced"], "Balanced")
    return st.session_state[ACTIVE_SENSITIVITY_STATE_KEY]


def _set_active_rule_values(values, sensitivity):
    st.session_state[ACTIVE_RULE_STATE_KEY] = _visible_rule_values(values)
    st.session_state[ACTIVE_SENSITIVITY_STATE_KEY] = sensitivity


def _clear_custom_rule_session():
    for key in list(st.session_state.keys()):
        if (
            key == CUSTOM_RULE_STATE_KEY
            or key == CUSTOM_RULE_VERSION_KEY
            or key == CUSTOM_RULE_RESET_TO_BALANCED_KEY
            or str(key).startswith(f"{CUSTOM_RULE_WIDGET_PREFIX}_")
        ):
            del st.session_state[key]


def _visible_rule_values(values):
    completed = _complete_rule_values(values)
    return {
        "min_ulr_deterioration_pts": completed["min_ulr_deterioration_pts"],
        "min_current_ulr_pct": completed["min_current_ulr_pct"],
        "min_segment_share_increase_pts": completed["min_segment_share_increase_pts"],
        "min_latest_gwp_m": completed["min_latest_gwp_m"],
        "min_latest_segment_share_pct": completed["min_latest_segment_share_pct"],
        "min_latest_portfolio_share_pct": completed["min_latest_portfolio_share_pct"],
        "controlled_ulr_pct": completed["controlled_ulr_pct"],
        "stable_ulr_band_pts": completed["stable_ulr_band_pts"],
        "stable_segment_share_band_pts": completed["stable_segment_share_band_pts"],
        "severe_current_ulr_threshold": completed["severe_current_ulr_threshold"],
        "severe_ulr_deterioration_threshold": completed["severe_ulr_deterioration_threshold"],
        "material_gwp_increase_threshold": completed["material_gwp_increase_threshold"],
        "material_gwp_growth_threshold": completed["material_gwp_growth_threshold"],
        "meaningful_share_reduction_abs_threshold": completed["meaningful_share_reduction_abs_threshold"],
    }


def _render_custom_rule_form():
    draft_values = _custom_rule_session_values()
    submitted_values = {}

    st.sidebar.markdown("**Custom detection rules**")
    with st.sidebar.form(
        f"risk_code_trend_custom_rules_form_{st.session_state.get(CUSTOM_RULE_VERSION_KEY, 0)}"
    ):
        with st.expander("Priority Review rules", expanded=True):
            submitted_values["min_ulr_deterioration_pts"] = _render_custom_text_input(
                "min_ulr_deterioration_pts",
                draft_values,
                "ULR increase must be at least",
                unit_help="points",
            )
            submitted_values["min_current_ulr_pct"] = _render_custom_text_input(
                "min_current_ulr_pct",
                draft_values,
                "Current ULR must be at least",
                unit_help="%",
            )
            submitted_values["min_segment_share_increase_pts"] = _render_custom_text_input(
                "min_segment_share_increase_pts",
                draft_values,
                "Share increase inside segment must be at least",
                unit_help="percentage points",
            )
            submitted_values["min_latest_gwp_m"] = _render_custom_text_input(
                "min_latest_gwp_m",
                draft_values,
                "Current GWP must be at least",
                unit_help="$m",
            )
            submitted_values["min_latest_segment_share_pct"] = _render_custom_text_input(
                "min_latest_segment_share_pct",
                draft_values,
                "Current share inside segment must be at least",
                unit_help="%",
            )
            submitted_values["min_latest_portfolio_share_pct"] = _render_custom_text_input(
                "min_latest_portfolio_share_pct",
                draft_values,
                "Current share of total portfolio must be at least",
                unit_help="%",
            )

        with st.expander("Positive Discipline rules", expanded=False):
            _render_shared_custom_rule(
                "Uses ULR increase threshold from Priority Review",
                "min_ulr_deterioration_pts",
                "signed_pts",
                draft_values,
            )
            _render_shared_custom_rule(
                "Uses Current GWP threshold from Priority Review",
                "min_latest_gwp_m",
                "money_m",
                draft_values,
            )
            _render_shared_custom_rule(
                "Uses Current share inside segment from Priority Review",
                "min_latest_segment_share_pct",
                "pct",
                draft_values,
            )
            submitted_values["meaningful_share_reduction_abs_threshold"] = _render_custom_text_input(
                "meaningful_share_reduction_abs_threshold",
                draft_values,
                "Meaningful share reduction, points",
                unit_help="percentage points",
            )
            st.caption("Severe Priority Review override must be false.")

        with st.expander("Priority severe override rules", expanded=False):
            submitted_values["severe_current_ulr_threshold"] = _render_custom_text_input(
                "severe_current_ulr_threshold",
                draft_values,
                "Severe current ULR threshold",
                unit_help="%",
            )
            submitted_values["severe_ulr_deterioration_threshold"] = _render_custom_text_input(
                "severe_ulr_deterioration_threshold",
                draft_values,
                "Severe ULR increase threshold",
                unit_help="points",
            )
            _render_shared_custom_rule(
                "Uses Current GWP threshold from Priority Review",
                "min_latest_gwp_m",
                "money_m",
                draft_values,
            )
            submitted_values["material_gwp_increase_threshold"] = _render_custom_text_input(
                "material_gwp_increase_threshold",
                draft_values,
                "Minimum GWP increase for severe override",
                unit_help="$m",
            )
            submitted_values["material_gwp_growth_threshold"] = _render_custom_text_input(
                "material_gwp_growth_threshold",
                draft_values,
                "Minimum GWP growth % for severe override",
                unit_help="%",
            )
            _render_shared_custom_rule(
                "Meaningful share reduction, points",
                "meaningful_share_reduction_abs_threshold",
                "signed_threshold_pts",
                draft_values,
            )

        with st.expander("Controlled Growth rules", expanded=False):
            _render_shared_custom_rule(
                "Uses Share increase inside segment from Priority Review",
                "min_segment_share_increase_pts",
                "signed_pts",
                draft_values,
            )
            _render_shared_custom_rule(
                "Uses ULR increase threshold from Priority Review: must stay below",
                "min_ulr_deterioration_pts",
                "signed_pts",
                draft_values,
            )
            submitted_values["controlled_ulr_pct"] = _render_custom_text_input(
                "controlled_ulr_pct",
                draft_values,
                "Current ULR must be at or below",
                unit_help="%",
            )
            _render_shared_custom_rule(
                "Uses Current GWP threshold from Priority Review",
                "min_latest_gwp_m",
                "money_m",
                draft_values,
            )
            _render_shared_custom_rule(
                "Uses Current share inside segment from Priority Review",
                "min_latest_segment_share_pct",
                "pct",
                draft_values,
            )

        with st.expander("Stable Material Performer rules", expanded=False):
            _render_shared_custom_rule(
                "Uses Current ULR controlled threshold from Controlled Growth",
                "controlled_ulr_pct",
                "lte_pct",
                draft_values,
            )
            submitted_values["stable_ulr_band_pts"] = _render_custom_text_input(
                "stable_ulr_band_pts",
                draft_values,
                "ULR movement must stay within",
                unit_help="+/- points",
            )
            submitted_values["stable_segment_share_band_pts"] = _render_custom_text_input(
                "stable_segment_share_band_pts",
                draft_values,
                "Share movement inside segment must stay within",
                unit_help="+/- percentage points",
            )
            _render_shared_custom_rule(
                "Uses Current GWP threshold from Priority Review",
                "min_latest_gwp_m",
                "money_m",
                draft_values,
            )
            _render_shared_custom_rule(
                "Uses Current share inside segment from Priority Review",
                "min_latest_segment_share_pct",
                "pct",
                draft_values,
            )

        apply_custom = st.form_submit_button("Apply custom rules")
        reset_custom = st.form_submit_button("Reset custom rules to Balanced")

    if reset_custom:
        balanced_values = _complete_rule_values(SENSITIVITY_PRESETS["Balanced"])
        st.session_state[CUSTOM_RULE_STATE_KEY] = _visible_rule_values(balanced_values)
        _set_active_rule_values(balanced_values, "Balanced")
        st.session_state[CUSTOM_RULE_RESET_TO_BALANCED_KEY] = True
        st.session_state[CUSTOM_RULE_VERSION_KEY] = (
            int(st.session_state.get(CUSTOM_RULE_VERSION_KEY, 0)) + 1
        )
        _rerun_streamlit_page()

    if apply_custom:
        applied_values, errors = _parse_custom_rule_inputs(submitted_values, draft_values)
        if errors:
            st.sidebar.error("Check custom rule values: " + "; ".join(errors))
            return _active_rule_session_values(), _active_sensitivity_label()
        st.session_state[CUSTOM_RULE_STATE_KEY] = _visible_rule_values(applied_values)
        _set_active_rule_values(applied_values, "Custom")
        st.sidebar.success("Custom rules applied.")
        return applied_values, "Custom"

    return _active_rule_session_values(), _active_sensitivity_label()


def _custom_rule_widget_key(rule_key, version=None):
    if version is None:
        version = int(st.session_state.get(CUSTOM_RULE_VERSION_KEY, 0))
    return f"{CUSTOM_RULE_WIDGET_PREFIX}_{version}_{rule_key}"


def _render_custom_text_input(
    rule_key,
    draft_values,
    label,
    unit_help,
):
    widget_key = _custom_rule_widget_key(rule_key)
    value = st.text_input(
        label,
        value=_format_rule_input_value(rule_key, draft_values[rule_key]),
        key=widget_key,
        help=unit_help,
        placeholder="Enter a number",
    )
    st.caption(unit_help)
    return value


def _parse_custom_rule_inputs(submitted_values, fallback_values):
    parsed_values = _complete_rule_values(fallback_values)
    errors = []
    for rule_key, raw_value in submitted_values.items():
        text_value = str(raw_value).strip().replace(",", "")
        if not text_value:
            errors.append(f"{_custom_rule_error_label(rule_key)} is blank")
            continue
        try:
            numeric_value = float(text_value)
        except ValueError:
            errors.append(f"{_custom_rule_error_label(rule_key)} must be a number")
            continue

        min_value, max_value = CUSTOM_RULE_INPUT_LIMITS[rule_key]
        if numeric_value < min_value or numeric_value > max_value:
            errors.append(
                f"{_custom_rule_error_label(rule_key)} must be between "
                f"{_format_compact_number(min_value, 2)} and "
                f"{_format_compact_number(max_value, 2)}"
            )
            continue
        parsed_values[rule_key] = _custom_rule_storage_value(rule_key, numeric_value)
    return parsed_values, errors


def _format_rule_input_value(rule_key, value):
    display_value = _custom_rule_display_value(rule_key, value)
    return f"{float(display_value):.2f}"


def _custom_rule_display_value(rule_key, value):
    config = CUSTOM_RULE_INPUT_FORMATS.get(rule_key)
    if not config:
        return float(value)
    return float(value) * float(config["display_scale"])


def _custom_rule_storage_value(rule_key, display_value):
    config = CUSTOM_RULE_INPUT_FORMATS.get(rule_key)
    if not config:
        return float(display_value)
    return float(display_value) * float(config["storage_scale"])


def _custom_rule_error_label(rule_key):
    labels = {
        "severe_current_ulr_threshold": "Severe current ULR threshold",
        "severe_ulr_deterioration_threshold": "Severe ULR increase threshold",
        "material_gwp_increase_threshold": "Minimum GWP increase for severe override",
        "material_gwp_growth_threshold": "Minimum GWP growth % for severe override",
        "meaningful_share_reduction_abs_threshold": "Meaningful share reduction, points",
    }
    return labels.get(rule_key, rule_key.replace("_", " "))


def _render_shared_custom_rule(label, rule_key, value_format, values):
    st.caption(f"{label}: {_format_custom_rule_value(values[rule_key], value_format)}")


def _format_custom_rule_value(value, value_format):
    value = float(value)
    if value_format == "signed_pts":
        return f"+{_format_compact_number(value, 2)} pts"
    if value_format == "money_m":
        return f"${_format_compact_number(value, 2)}m"
    if value_format == "lte_pct":
        return f"<={_format_compact_number(value, 2)}%"
    if value_format == "pct":
        return f"{_format_compact_number(value, 2)}%"
    if value_format == "pct_threshold":
        return f"{_format_compact_number(value * 100.0, 2)}%"
    if value_format == "signed_threshold_pts":
        return f"+{_format_compact_number(value * 100.0, 2)} pts"
    if value_format == "money_threshold":
        return format_currency(value)
    return _format_compact_number(value, 2)


def _format_compact_number(value, decimals):
    return f"{float(value):.{decimals}f}".rstrip("0").rstrip(".")


def _rerun_streamlit_page():
    if hasattr(st, "rerun"):
        st.rerun()
    elif hasattr(st, "experimental_rerun"):
        st.experimental_rerun()


def _render_rule_summary(title, values):
    with st.sidebar.expander(title, expanded=False):
        st.markdown("**ULR rules**")
        st.caption(
            f"ULR increase >= +{values['min_ulr_deterioration_pts']:.1f} pts; "
            f"current ULR >= {values['min_current_ulr_pct']:.1f}%; "
            f"controlled ULR <= {values['controlled_ulr_pct']:.1f}%"
        )
        st.markdown("**Share inside segment rules**")
        st.caption(
            f"Share increase inside segment >= +{values['min_segment_share_increase_pts']:.2f} pts; "
            "meaningful share reduction inside segment >= "
            f"{values['meaningful_share_reduction_abs_threshold'] * 100.0:.2f} pts; "
            f"stable segment share movement band within +/-{values['stable_segment_share_band_pts']:.2f} pts"
        )
        st.markdown("**Materiality rules**")
        st.caption(
            f"GWP >= {format_currency(values['min_latest_gwp_m'] * 1_000_000)}; "
            f"current share inside segment >= {values['min_latest_segment_share_pct']:.2f}%; "
            f"current share of total portfolio >= {values['min_latest_portfolio_share_pct']:.2f}%"
        )
        st.markdown("**Stability rules**")
        st.caption(f"ULR band within +/-{values['stable_ulr_band_pts']:.1f} pts")
        st.markdown("**Severe Priority Review override**")
        st.caption(
            f"Current ULR >= {values['severe_current_ulr_threshold'] * 100.0:.1f}%; "
            f"ULR increase >= +{values['severe_ulr_deterioration_threshold'] * 100.0:.1f} pts; "
            f"GWP increase >= {format_currency(values['material_gwp_increase_threshold'])}; "
            f"GWP growth >= {values['material_gwp_growth_threshold'] * 100.0:.1f}%; "
            "share reduction is not meaningful"
        )


def _thresholds_from_rule_values(values, sensitivity):
    values = _complete_rule_values(values)
    min_ulr_deterioration_pts = float(values["min_ulr_deterioration_pts"])
    min_current_ulr_pct = float(values["min_current_ulr_pct"])
    min_segment_share_increase_pts = float(values["min_segment_share_increase_pts"])
    min_latest_gwp_m = float(values["min_latest_gwp_m"])
    min_latest_segment_share_pct = float(values["min_latest_segment_share_pct"])
    min_latest_portfolio_share_pct = float(values["min_latest_portfolio_share_pct"])
    controlled_ulr_pct = float(values["controlled_ulr_pct"])
    stable_ulr_band_pts = float(values["stable_ulr_band_pts"])
    stable_segment_share_band_pts = float(values["stable_segment_share_band_pts"])
    severe_current_ulr_threshold = float(values["severe_current_ulr_threshold"])
    severe_ulr_deterioration_threshold = float(values["severe_ulr_deterioration_threshold"])
    material_gwp_increase_threshold = float(values["material_gwp_increase_threshold"])
    material_gwp_growth_threshold = float(values["material_gwp_growth_threshold"])
    meaningful_share_reduction_abs_threshold = float(
        values["meaningful_share_reduction_abs_threshold"]
    )

    return {
        "min_ulr_deterioration_pts": min_ulr_deterioration_pts,
        "min_ulr_deterioration": min_ulr_deterioration_pts / 100.0,
        "min_current_ulr_pct": min_current_ulr_pct,
        "min_current_ulr": min_current_ulr_pct / 100.0,
        "min_segment_share_increase_pts": min_segment_share_increase_pts,
        "min_segment_share_increase": min_segment_share_increase_pts / 100.0,
        "min_latest_gwp": min_latest_gwp_m * 1_000_000,
        "min_latest_segment_share_pct": min_latest_segment_share_pct,
        "min_latest_segment_share": min_latest_segment_share_pct / 100.0,
        "min_latest_portfolio_share_pct": min_latest_portfolio_share_pct,
        "min_latest_portfolio_share": min_latest_portfolio_share_pct / 100.0,
        "controlled_ulr_pct": controlled_ulr_pct,
        "controlled_ulr": controlled_ulr_pct / 100.0,
        "stable_ulr_band_pts": stable_ulr_band_pts,
        "stable_ulr_band": stable_ulr_band_pts / 100.0,
        "stable_segment_share_band_pts": stable_segment_share_band_pts,
        "stable_segment_share_band": stable_segment_share_band_pts / 100.0,
        "severe_current_ulr_threshold": severe_current_ulr_threshold,
        "severe_current_ulr_threshold_pct": severe_current_ulr_threshold * 100.0,
        "severe_ulr_deterioration_threshold": severe_ulr_deterioration_threshold,
        "severe_ulr_deterioration_threshold_pts": severe_ulr_deterioration_threshold * 100.0,
        "material_gwp_increase_threshold": material_gwp_increase_threshold,
        "material_gwp_growth_threshold": material_gwp_growth_threshold,
        "material_gwp_growth_threshold_pct": material_gwp_growth_threshold * 100.0,
        "meaningful_share_reduction_abs_threshold": meaningful_share_reduction_abs_threshold,
        "meaningful_share_reduction_abs_threshold_pts": meaningful_share_reduction_abs_threshold * 100.0,
        "min_share_increase_pts": min_segment_share_increase_pts,
        "min_share_increase": min_segment_share_increase_pts / 100.0,
        "min_latest_share_pct": min_latest_segment_share_pct,
        "min_latest_share": min_latest_segment_share_pct / 100.0,
        "stable_share_band_pts": stable_segment_share_band_pts,
        "stable_share_band": stable_segment_share_band_pts / 100.0,
        "sensitivity_preset": sensitivity,
        "apply_chart_cap": True,
        "chart_ulr_level_cap_pct": 200.0,
        "chart_ulr_change_cap_pts": 200.0,
    }


def _render_header_kpis(
    scope_period_df,
    portfolio_period_df,
    trend_df,
    categorized_df,
    selected_period,
    thresholds,
):
    latest_scope = _period_or_latest_before(scope_period_df, selected_period)
    latest_mapped_gwp = latest_scope[PREMIUM_COLUMN].sum() if not latest_scope.empty else 0
    latest_portfolio = _period_or_latest_before(portfolio_period_df, selected_period)
    portfolio_mapped_gwp = (
        latest_portfolio[PREMIUM_COLUMN].sum() if not latest_portfolio.empty else 0
    )
    valid_latest = latest_scope[
        ~latest_scope[RISK_CODE_COLUMN].astype("string").str.upper().isin(UNMAPPED_CODES)
    ]
    valid_code_count = valid_latest[RISK_CODE_COLUMN].nunique() if not valid_latest.empty else 0
    priority_df = categorized_df[
        categorized_df["DETECTION_CATEGORY"] == CATEGORY_PRIORITY_REVIEW
    ].copy()
    highest_priority = "N/A"
    highest_priority_detail = "No Priority review alerts"
    average_deterioration = np.nan
    priority_gwp = 0.0
    if not priority_df.empty:
        highest = _sort_trend_rows(priority_df).iloc[0]
        highest_priority = highest.get(RISK_CODE_POCKET_COLUMN, highest[RISK_CODE_COLUMN])
        highest_priority_detail = (
            f"{highest['TRIGGER_ULR_TYPE']} { _format_signed_pts(highest['TRIGGER_ULR_CHANGE_PTS']) }"
        )
        average_deterioration = priority_df["TRIGGER_ULR_CHANGE_PTS"].mean()
        priority_gwp = priority_df["LATEST_GWP"].sum()

    selected_scope_priority_share = (
        priority_gwp / latest_mapped_gwp if latest_mapped_gwp > 0 else np.nan
    )
    total_portfolio_priority_share = (
        priority_gwp / portfolio_mapped_gwp if portfolio_mapped_gwp > 0 else np.nan
    )
    cards = [
        {
            "label": "Selected-scope mapped GWP",
            "value": format_currency(latest_mapped_gwp),
            "detail": "Latest selected accounting period",
        },
        {
            "label": "Valid mapped risk codes",
            "value": f"{valid_code_count:,}",
            "detail": "Latest selected accounting period",
        },
        {
            "label": "Priority Share of Total Portfolio GWP",
            "value": _format_pct(total_portfolio_priority_share),
            "detail": (
                f"{format_currency(priority_gwp)} priority GWP out of "
                f"{format_currency(portfolio_mapped_gwp)} total mapped GWP"
            ),
        },
        {
            "label": "Highest priority pocket",
            "value": highest_priority,
            "detail": highest_priority_detail,
        },
        {
            "label": "Average priority ULR deterioration",
            "value": _format_signed_pts(average_deterioration),
            "detail": "Priority review rows only",
        },
        {
            "label": "Priority Share of Selected Scope GWP",
            "value": _format_pct(selected_scope_priority_share),
            "detail": (
                f"{format_currency(priority_gwp)} priority GWP out of "
                f"{format_currency(latest_mapped_gwp)} selected-scope mapped GWP"
            ),
        },
    ]
    _render_card_grid(cards)


def _combined_detection_results(
    trend_df,
    thresholds,
    category_filter=None,
    positive_filter=None,
    include_other=False,
):
    if trend_df.empty:
        return pd.DataFrame()

    category_filter = set(category_filter or [])
    positive_filter = set(positive_filter or [])
    if not thresholds.get("include_positive_performers", True):
        positive_filter = set()
    allowed_categories = set()
    if CATEGORY_PRIORITY_REVIEW in category_filter:
        allowed_categories.add("Priority Review")
    if include_other:
        allowed_categories.add("Other")
    positive_category_display = {
        POSITIVE_DISCIPLINE: "Positive Discipline",
        POSITIVE_CONTROLLED_GROWTH: "Controlled Growth",
        POSITIVE_STABLE_MATERIAL: "Stable Material Performer",
    }
    allowed_categories |= {
        display
        for positive_category, display in positive_category_display.items()
        if positive_category in positive_filter
    }

    rows = []
    for _, row in trend_df.iterrows():
        category = _headline_detection_category(row)
        if not category or category not in allowed_categories:
            continue
        is_positive = category in {
            _display_category(POSITIVE_DISCIPLINE),
            _display_category(POSITIVE_CONTROLLED_GROWTH),
            _display_category(POSITIVE_STABLE_MATERIAL),
        }
        reason = (
            row.get("POSITIVE_REASON")
            if is_positive
            else row.get("COMPUTED_REASON")
        )
        rows.append(
            {
                "Category": category,
                "Risk code": row[RISK_CODE_COLUMN],
                "Reserving segment split": row.get(
                    RESERVING_SEGMENT_DISPLAY_COLUMN, "N/A"
                ),
                "Trigger ULR type": row.get("TRIGGER_ULR_TYPE", "N/A"),
                "Priority trigger type": row.get("PRIORITY_TRIGGER_TYPE", ""),
                "ULR movement": _format_signed_pts(row.get("TRIGGER_ULR_CHANGE_PTS")),
                "Share movement inside segment": _format_signed_pts(
                    row.get(SEGMENT_SHARE_CHANGE_COLUMN, row.get("SHARE_CHANGE_PTS"))
                ),
                "Latest weighted GWP": format_currency(row.get("LATEST_GWP")),
                "Current ULR": format_ulr(row.get("TRIGGER_LATEST_ULR")),
                "Computed reason": _short_detection_reason(row, category, reason, thresholds),
                "Baseline ULR": format_ulr(row.get("BASELINE_ULR")),
                "Baseline share inside segment": _format_pct(row.get("BASELINE_SEGMENT_SHARE", row.get("BASELINE_SHARE"))),
                "Current share inside segment": _format_pct(row.get("LATEST_SEGMENT_SHARE", row.get("LATEST_SHARE"))),
                "Baseline portfolio share": _format_pct(row.get("BASELINE_PORTFOLIO_SHARE")),
                "Latest portfolio share": _format_pct(row.get("LATEST_PORTFOLIO_SHARE")),
                "Baseline weighted GWP": format_currency(row.get("BASELINE_GWP")),
                "Latest weighted GWP detail": format_currency(row.get("LATEST_GWP")),
                "GWP change": _format_signed_currency(row.get("GWP_CHANGE")),
                "Weighted GWP growth %": _format_pct(row.get("GWP_GROWTH_PCT")),
                "Meaningful share reduction": _format_bool_flag(row.get("MEANINGFUL_SHARE_REDUCTION")),
                "Trend score": _format_score(row.get("TREND_SCORE")),
                "Positive score": _format_score(row.get("POSITIVE_SCORE")),
                "Severity": row.get("SEVERITY") or "N/A",
                "_category_sort": _combined_detection_sort(category),
                "_severity_sort": _combined_detection_severity_sort(row, category),
                "_sort_score": _combined_detection_score(row, category),
                "_latest_gwp": row.get("LATEST_GWP", 0),
                "_latest_ulr": row.get("TRIGGER_LATEST_ULR", np.nan),
                "_reserving_segment": row.get(RESERVING_SEGMENT_COLUMN, "Unknown"),
                "_risk_code": row.get(RISK_CODE_COLUMN, ""),
            }
        )

    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["_category_sort", "_severity_sort", "_sort_score", "_latest_gwp"],
            ascending=[True, True, False, False],
        )
        .reset_index(drop=True)
    )


def _headline_detection_category(row):
    detection_category = row.get("DETECTION_CATEGORY")
    positive_category = row.get("POSITIVE_CATEGORY")
    if detection_category == CATEGORY_PRIORITY_REVIEW:
        return _display_category(CATEGORY_PRIORITY_REVIEW)
    if positive_category == POSITIVE_DISCIPLINE:
        return _display_category(POSITIVE_DISCIPLINE)
    if positive_category == POSITIVE_CONTROLLED_GROWTH:
        return _display_category(POSITIVE_CONTROLLED_GROWTH)
    if positive_category == POSITIVE_STABLE_MATERIAL:
        return _display_category(POSITIVE_STABLE_MATERIAL)
    return "Other"


def _display_category(category):
    display_names = {
        CATEGORY_PRIORITY_REVIEW: "Priority Review",
        CATEGORY_POSITIVE_DISCIPLINE: "Positive Discipline",
        CATEGORY_CONTROLLED_GROWTH: "Controlled Growth",
        POSITIVE_DISCIPLINE: "Positive Discipline",
        POSITIVE_CONTROLLED_GROWTH: "Controlled Growth",
        POSITIVE_STABLE_MATERIAL: "Stable Material Performer",
        "Other": "Other",
    }
    return display_names.get(category, str(category).title())


def _combined_detection_sort(category):
    order = {
        "Priority Review": 1,
        "Positive Discipline": 2,
        "Controlled Growth": 3,
        "Stable Material Performer": 4,
        "Other": 99,
    }
    return order.get(category, 99)


def _combined_detection_score(row, category):
    if category == "Priority Review":
        return row.get("TREND_SCORE", 0) if pd.notna(row.get("TREND_SCORE")) else 0
    return row.get("POSITIVE_SCORE", 0) if pd.notna(row.get("POSITIVE_SCORE")) else 0


def _combined_detection_severity_sort(row, category):
    return SEVERITY_ORDER.get(row.get("SEVERITY"), 99)


def _short_detection_reason(row, category, fallback_reason, thresholds):
    if fallback_reason:
        return fallback_reason
    risk_code = row.get(RISK_CODE_POCKET_COLUMN) or row.get(RISK_CODE_COLUMN, "Risk code")
    return f"{risk_code} remained outside the headline detection categories."


def _format_score(value):
    return "N/A" if value is None or pd.isna(value) else f"{value:.1f}"


def _format_bool_flag(value):
    if value is None or pd.isna(value):
        return "N/A"
    return "Yes" if bool(value) else "No"


def _render_detection_summary(
    detection_df,
    thresholds,
    start_period_label,
    selected_period_label,
):
    if detection_df.empty:
        _render_headline_detection_cards(detection_df, thresholds)
        st.markdown("**Combined detection table**")
        st.info("No segment/risk-code pocket movements met the selected detection thresholds.")
        return

    _render_headline_detection_cards(detection_df, thresholds)
    st.markdown("**Combined detection table**")

    table_df = detection_df.copy()
    include_other_rows = st.checkbox(
        "Include Other risk-code pockets",
        value=False,
        key="risk_code_trend_include_other_detection_table",
        help=(
            "Show risk-code pockets that did not fall into Priority Review, "
            "Positive Discipline, Controlled Growth, or Stable Material Performer."
        ),
    )
    if not include_other_rows and "Category" in table_df.columns:
        table_df = table_df[table_df["Category"].ne("Other")].copy()

    display_columns = [
        "Category",
        "Risk code",
        "Reserving segment split",
        "Trigger ULR type",
        "Priority trigger type",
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
        "Meaningful share reduction",
        "Severity",
        "Computed reason",
    ]

    if table_df.empty:
        st.info("No detection rows match the visible category filter.")
        return

    display_df = table_df[display_columns].rename(
        columns={
            "Reserving segment split": "Reserving segment",
            "Latest weighted GWP detail": "Latest weighted GWP",
        }
    )

    with st.container():
        st.caption(
            f"Showing 10 visible rows at a time; use the column header filters to review all {len(display_df):,} rows and columns."
        )
        st.markdown(
            '<div class="trend-detection-table-shell">',
            unsafe_allow_html=True,
        )
        _render_detection_table_grid(display_df)
        st.markdown("</div>", unsafe_allow_html=True)


def _render_detection_table_grid(display_df):
    if AgGrid is None or JsCode is None:
        st.warning(
            "Install streamlit-aggrid in the Streamlit environment to enable column-header filters."
        )
        st.dataframe(
            _style_detection_display_table(display_df),
            hide_index=True,
            use_container_width=True,
            height=_detection_table_height(display_df),
            column_config=_detection_table_column_config(),
        )
        return

    AgGrid(
        display_df,
        gridOptions=_detection_aggrid_options(display_df),
        height=_detection_aggrid_height(display_df),
        fit_columns_on_grid_load=False,
        allow_unsafe_jscode=True,
        enable_enterprise_modules=False,
        theme="streamlit",
        custom_css=_detection_aggrid_css(),
    )


def _detection_aggrid_options(display_df):
    return {
        "columnDefs": _detection_aggrid_column_defs(display_df),
        "defaultColDef": {
            "sortable": True,
            "filter": "agTextColumnFilter",
            "floatingFilter": True,
            "resizable": True,
            "suppressSizeToFit": True,
            "menuTabs": ["filterMenuTab", "generalMenuTab", "columnsMenuTab"],
        },
        "rowHeight": 31,
        "headerHeight": 32,
        "floatingFiltersHeight": 34,
        "suppressFieldDotNotation": True,
        "enableCellTextSelection": True,
        "ensureDomOrder": True,
        "domLayout": "normal",
    }


def _detection_aggrid_column_defs(display_df):
    column_widths = _detection_table_column_widths()
    return [
        {
            "field": column,
            "headerName": column,
            "width": column_widths.get(column, 120),
            "minWidth": column_widths.get(column, 120),
            "maxWidth": column_widths.get(column, 120),
            "tooltipField": column,
            "cellStyle": _detection_aggrid_cell_style(column),
        }
        for column in display_df.columns
    ]


def _detection_aggrid_cell_style(column):
    if column == "Category":
        return JsCode(
            """
            function(params) {
                const styles = {
                    "Priority Review": {"backgroundColor":"#fee2e2","color":"#111827","fontWeight":"700"},
                    "Positive Discipline": {"backgroundColor":"#dcfce7","color":"#111827","fontWeight":"700"},
                    "Controlled Growth": {"backgroundColor":"#dbeafe","color":"#111827","fontWeight":"700"},
                    "Stable Material Performer": {"backgroundColor":"#f3e8ff","color":"#111827","fontWeight":"700"},
                    "Other": {"backgroundColor":"#f1f5f9","color":"#111827","fontWeight":"700"}
                };
                return styles[params.value] || {"backgroundColor":"#f1f5f9","color":"#111827","fontWeight":"700"};
            }
            """
        )
    if column == "Severity":
        return JsCode(
            """
            function(params) {
                const styles = {
                    "High": {"backgroundColor":"#fee2e2","color":"#111827","fontWeight":"700","textAlign":"center"},
                    "Medium": {"backgroundColor":"#fef3c7","color":"#111827","fontWeight":"700","textAlign":"center"},
                    "Low": {"backgroundColor":"#d1fae5","color":"#111827","fontWeight":"700","textAlign":"center"}
                };
                return styles[params.value] || {"backgroundColor":"#f8fafc","color":"#111827","textAlign":"center"};
            }
            """
        )
    if column in {"ULR movement", "Share movement inside segment", "GWP change"}:
        return JsCode(
            """
            function(params) {
                const text = String(params.value || "").replace("$", "").replace(",", "").replace("pts", "").replace("%", "").trim();
                const value = parseFloat(text);
                const base = {"fontWeight":"700","textAlign":"right","border":"1px solid #d6dee8"};
                if (Number.isNaN(value)) {
                    return {...base, "backgroundColor":"#f8fafc", "color":"#475569"};
                }
                if (value > 0) {
                    return {...base, "backgroundColor":"#fee2e2", "color":"#991b1b"};
                }
                if (value < 0) {
                    return {...base, "backgroundColor":"#dcfce7", "color":"#166534"};
                }
                return {...base, "backgroundColor":"#f1f5f9", "color":"#334155"};
            }
            """
        )
    if column in {
        "Baseline ULR",
        "Current ULR",
        "Baseline share inside segment",
        "Current share inside segment",
        "Baseline portfolio share",
        "Latest portfolio share",
        "Baseline weighted GWP",
        "Latest weighted GWP",
        "Weighted GWP growth %",
    }:
        return {"textAlign": "right"}
    return {}


def _detection_aggrid_css():
    return {
        ".ag-root-wrapper": {
            "border": "1px solid #111827 !important",
            "border-radius": "6px !important",
        },
        ".ag-header": {
            "background-color": "#111827 !important",
            "color": "#f8fafc !important",
        },
        ".ag-header-cell": {
            "background-color": "#111827 !important",
            "color": "#f8fafc !important",
            "border-right": "1px solid #374151 !important",
            "padding-left": "6px !important",
            "padding-right": "6px !important",
        },
        ".ag-header-cell-label": {
            "color": "#f8fafc !important",
        },
        ".ag-header-cell-text": {
            "color": "#f8fafc !important",
            "font-size": "12px !important",
            "font-weight": "700 !important",
        },
        ".ag-floating-filter": {
            "background-color": "#111827 !important",
            "border-right": "1px solid #374151 !important",
        },
        ".ag-floating-filter-input": {
            "font-size": "12px !important",
        },
        ".ag-cell": {
            "border-right": "1px solid #94a3b8 !important",
            "border-bottom": "1px solid #e2e8f0 !important",
            "color": "#111827 !important",
            "font-size": "12px !important",
            "padding-left": "8px !important",
            "padding-right": "8px !important",
            "white-space": "nowrap !important",
            "overflow": "hidden !important",
            "text-overflow": "ellipsis !important",
        },
    }


def _detection_aggrid_height(display_df):
    visible_rows = min(max(len(display_df), 2), 10)
    return 68 + visible_rows * 31


def _style_detection_display_table(display_df):
    return display_df.style.apply(_detection_table_row_styles, axis=1)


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
        "Category": 105,
        "Risk code": 39,
        "Reserving segment split": 105,
        "Reserving segment": 105,
        "Trigger ULR type": 110,
        "Priority trigger type": 145,
        "Baseline ULR": 70,
        "Current ULR": 65,
        "ULR movement": 81,
        "Baseline share inside segment": 77,
        "Current share inside segment": 73,
        "Share movement inside segment": 71,
        "Baseline portfolio share": 97,
        "Latest portfolio share": 97,
        "Baseline weighted GWP": 96,
        "Latest weighted GWP": 81,
        "GWP change": 65,
        "Weighted GWP growth %": 82,
        "Meaningful share reduction": 100,
        "Severity": 56,
        "Computed reason": 300,
    }


def _detection_table_cell_style(column, value):
    style = (
        "border:1px solid #94a3b8;padding:6px 8px;color:#111827;"
        "background-color:#ffffff;white-space:nowrap;overflow:hidden;"
        "text-overflow:ellipsis;"
    )
    if column == "Category":
        return style + _category_table_cell_style(value)
    if column == "Severity":
        return style + _severity_table_cell_style(value)
    if column in {"ULR movement", "Share movement inside segment", "GWP change"}:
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
        "Weighted GWP growth %",
    }:
        return style + "text-align:right;"
    return style


def _category_table_cell_style(category):
    styles = {
        "Priority Review": "background-color:#fee2e2;color:#111827;font-weight:700;",
        "Positive Discipline": "background-color:#dcfce7;color:#111827;font-weight:700;",
        "Controlled Growth": "background-color:#dbeafe;color:#111827;font-weight:700;",
        "Stable Material Performer": "background-color:#f3e8ff;color:#111827;font-weight:700;",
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
        multiplier = 1_000.0
        cleaned = cleaned[:-2].strip()
    elif cleaned.lower().endswith("m"):
        cleaned = cleaned[:-1].strip()
    try:
        return float(cleaned) * multiplier
    except ValueError:
        return None


def _render_headline_detection_cards(detection_df, thresholds):
    headline_categories = [
        "Priority Review",
        "Positive Discipline",
        "Controlled Growth",
        "Stable Material Performer",
    ]
    counts = {
        category: int(detection_df["Category"].eq(category).sum())
        if not detection_df.empty and "Category" in detection_df.columns
        else 0
        for category in headline_categories
    }
    cards = [
        {
            "label": "Priority Review",
            "value": f"{counts['Priority Review']:,}",
            "detail_html": _detection_card_rules_html("Priority Review", thresholds),
            "accent": CATEGORY_COLORS[CATEGORY_PRIORITY_REVIEW],
        },
        {
            "label": "Positive Discipline",
            "value": f"{counts['Positive Discipline']:,}",
            "detail_html": _detection_card_rules_html("Positive Discipline", thresholds),
            "accent": COMBINED_CATEGORY_COLORS[POSITIVE_DISCIPLINE],
        },
        {
            "label": "Controlled Growth",
            "value": f"{counts['Controlled Growth']:,}",
            "detail_html": _detection_card_rules_html("Controlled Growth", thresholds),
            "accent": COMBINED_CATEGORY_COLORS[POSITIVE_CONTROLLED_GROWTH],
        },
        {
            "label": "Stable Material Performer",
            "value": f"{counts['Stable Material Performer']:,}",
            "detail_html": _detection_card_rules_html(
                "Stable Material Performer", thresholds
            ),
            "accent": COMBINED_CATEGORY_COLORS[POSITIVE_STABLE_MATERIAL],
        },
    ]
    _render_card_grid(cards)


def _detection_card_rules_html(category, thresholds):
    rule_values = _detection_card_rule_values(thresholds)
    groups = DETECTION_CARD_RULE_GROUPS.get(category, ())
    grouped_rules = []
    for group_label, rules in groups:
        visible_rules = [
            (label, rule_values.get(rule_key))
            for label, rule_key in rules
            if rule_values.get(rule_key) not in (None, "")
        ]
        if visible_rules:
            grouped_rules.append((group_label, visible_rules))
    return _rule_block_html(grouped_rules)


def _detection_card_rule_values(thresholds):
    return {
        "ulr_increase": f">= +{thresholds['min_ulr_deterioration_pts']:.1f} pts",
        "current_ulr_min": f">= {thresholds['min_current_ulr_pct']:.1f}%",
        "segment_share_increase": (
            f">= +{thresholds['min_segment_share_increase_pts']:.2f} pts"
        ),
        "current_segment_share": (
            f">= {thresholds['min_latest_segment_share_pct']:.2f}%"
        ),
        "current_gwp": f">= {format_currency(thresholds['min_latest_gwp'])}",
        "current_portfolio_share": (
            f">= {thresholds['min_latest_portfolio_share_pct']:.2f}%"
        ),
        "ulr_below_deterioration_threshold": (
            f"< +{thresholds['min_ulr_deterioration_pts']:.1f} pts"
        ),
        "current_ulr_controlled": f"<= {thresholds['controlled_ulr_pct']:.1f}%",
        "ulr_movement_band": f"within +/-{thresholds['stable_ulr_band_pts']:.1f} pts",
        "segment_share_band": (
            f"within +/-{thresholds['stable_segment_share_band_pts']:.2f} pts"
        ),
        "severe_current_ulr": (
            f">= {thresholds['severe_current_ulr_threshold_pct']:.1f}%"
        ),
        "severe_ulr_increase": (
            f">= +{thresholds['severe_ulr_deterioration_threshold_pts']:.1f} pts"
        ),
        "material_gwp_increase": (
            f">= {format_currency(thresholds['material_gwp_increase_threshold'])}"
        ),
        "material_gwp_growth": (
            f">= +{thresholds['material_gwp_growth_threshold_pct']:.1f}%"
        ),
        "share_reduction_not_meaningful": (
            "share reduction inside segment "
            f"< {thresholds['meaningful_share_reduction_abs_threshold_pts']:.2f} pts"
        ),
        "meaningful_share_reduction_definition": (
            f">= {thresholds['meaningful_share_reduction_abs_threshold_pts']:.2f} pts"
        ),
        "severe_override_false": "false",
        "method": thresholds.get("detection_method", "Selected ULR method"),
        "preset": thresholds.get("sensitivity_preset", "Custom"),
    }


def _rule_block_html(grouped_rules):
    rows = ["<div class='trend-rule-title'>Rules used</div>"]
    for group_label, rules in grouped_rules:
        rows.append(
            "<div class='trend-rule-group'>"
            f"{html.escape(str(group_label))}"
            "</div>"
        )
        for label, value in rules:
            rows.append(
                "<div class='trend-rule-row'>"
                f"<span>{html.escape(str(label))}</span>"
                f"<strong>{html.escape(str(value))}</strong>"
                "</div>"
            )
    return "".join(rows)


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
        "Detection category",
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
        else ULR_LABELS.get(selected_ulr_columns[0], selected_ulr_columns[0])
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

    rows = []
    for _, row in trend_df.iterrows():
        rows.append(
            {
                "Category": _headline_detection_category(row),
                "_reserving_segment": row.get(RESERVING_SEGMENT_COLUMN, "Unknown"),
                "_risk_code": row.get(RISK_CODE_COLUMN, ""),
                "_latest_ulr": row.get("TRIGGER_LATEST_ULR", np.nan),
            }
        )
    return _sort_evidence_options(pd.DataFrame(rows))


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
    return [
        "Priority Review",
        "Positive Discipline",
        "Controlled Growth",
        "Stable Material Performer",
        "Other",
    ]


def _evidence_category(row):
    if row is None:
        return "Other"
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
    baseline_gwp = format_currency(row.get("BASELINE_GWP"))
    latest_gwp = format_currency(row.get("LATEST_GWP"))
    gwp_change = _format_signed_currency(row.get("GWP_CHANGE"))
    category_reason = {
        "Positive Discipline": "ULR worsened, but share inside segment reduced meaningfully",
        "Controlled Growth": "share inside segment increased while ULR stayed controlled",
        "Stable Material Performer": "ULR and share movement stayed within the stable bands",
    }.get(category)
    if (
        category == "Priority Review"
        and row.get("PRIORITY_TRIGGER_TYPE") == "Severe deterioration override"
    ):
        category_reason = (
            "the severe deterioration override was met: ULR is very high, ULR "
            "deteriorated sharply, weighted GWP increased materially, and share "
            "reduction was not meaningful"
        )
    elif category == "Priority Review":
        category_reason = "the standard Priority Review trigger was met"

    base = (
        f"{risk_code} in {reserving_segment} was classified as {category} because "
    )
    if category_reason:
        base += f"{category_reason}: "
    return (
        f"{base}{trigger_type} moved from {baseline_ulr} to {latest_ulr} "
        f"({ulr_movement}), while share inside segment moved from {baseline_share} "
        f"to {latest_share} ({share_movement}) and weighted GWP moved from "
        f"{baseline_gwp} to {latest_gwp} ({gwp_change})."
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
        else ULR_LABELS.get(selected_ulr_columns[0], selected_ulr_columns[0])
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


def _render_dynamic_insights(
    trend_df,
    categorized_df,
    positive_df,
    displayed_df,
    thresholds,
    category_filter,
):
    insights = []
    priority_df = _sort_trend_rows(
        categorized_df[categorized_df["DETECTION_CATEGORY"] == CATEGORY_PRIORITY_REVIEW].copy()
    )
    priority_count = len(priority_df)
    insights.append(
        f"{priority_count:,} segment/risk-code pockets need Priority review because selected ULR deterioration is at least "
        f"{thresholds['min_ulr_deterioration_pts']:.1f} pts, segment share increased by at least "
        f"{thresholds['min_segment_share_increase_pts']:.2f} pts, and latest portfolio share meets "
        f"{thresholds['min_latest_portfolio_share_pct']:.2f}%."
    )
    if not priority_df.empty:
        top = priority_df.iloc[0]
        insights.append(
            f"{top.get(RISK_CODE_POCKET_COLUMN, top[RISK_CODE_COLUMN])} is the highest severity item: {top['TRIGGER_ULR_TYPE']} changed by "
            f"{_format_signed_pts(top['TRIGGER_ULR_CHANGE_PTS'])}, latest segment share is "
            f"{_format_pct(top['LATEST_SHARE'])}, and latest weighted GWP is {format_currency(top['LATEST_GWP'])}."
        )

    insights.append(
        f"{len(positive_df):,} segment/risk-code pockets show positive performance under the selected thresholds."
    )
    if not positive_df.empty:
        top_positive = _sort_positive_rows(positive_df).iloc[0]
        insights.append(
            f"{top_positive.get(RISK_CODE_POCKET_COLUMN, top_positive[RISK_CODE_COLUMN])} is the strongest positive performer by score: latest weighted GWP is "
            f"{format_currency(top_positive['LATEST_GWP'])}, latest segment share is "
            f"{_format_pct(top_positive['LATEST_SHARE'])}, and {top_positive['TRIGGER_ULR_TYPE']} is "
            f"{format_ulr(top_positive['TRIGGER_LATEST_ULR'])}."
        )
    positive_discipline_count = _positive_category_count(positive_df, POSITIVE_DISCIPLINE)
    if positive_discipline_count:
        insights.append(
            f"{positive_discipline_count:,} pockets show Positive Discipline because ULR worsened while segment share reduction was meaningful: "
            f"at least {thresholds['meaningful_share_reduction_abs_threshold_pts']:.2f} pts."
        )
    st.markdown(_bullet_text(insights[:5]))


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
    aggregated = _aggregate_weighted_metrics(scoped_source, group_columns)
    aggregated = _normalise_prepared_ulrs(aggregated)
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

    period_totals = (
        aggregated.groupby(
            period_columns,
            dropna=False,
            as_index=False,
        )[PREMIUM_COLUMN]
        .sum()
        .rename(columns={PREMIUM_COLUMN: "SCOPE_MAPPED_GWP"})
    )
    aggregated = aggregated.merge(
        period_totals,
        on=period_columns,
        how="left",
    )

    segment_totals = (
        aggregated.groupby(segment_period_columns, dropna=False, as_index=False)[
            PREMIUM_COLUMN
        ]
        .sum()
        .rename(columns={PREMIUM_COLUMN: SEGMENT_TOTAL_GWP_COLUMN})
    )
    aggregated = aggregated.merge(
        segment_totals,
        on=segment_period_columns,
        how="left",
    )

    portfolio_source = portfolio_source if portfolio_source is not None else scoped_source
    portfolio_period_totals = (
        portfolio_source.groupby(period_columns, dropna=False, as_index=False)[
            PREMIUM_COLUMN
        ]
        .sum()
        .rename(columns={PREMIUM_COLUMN: PORTFOLIO_TOTAL_GWP_COLUMN})
    )
    aggregated = aggregated.merge(
        portfolio_period_totals,
        on=period_columns,
        how="left",
    )
    aggregated[SEGMENT_RISK_CODE_SHARE_COLUMN] = (
        aggregated[PREMIUM_COLUMN]
        / aggregated[SEGMENT_TOTAL_GWP_COLUMN].replace({0: np.nan})
    )
    aggregated[PORTFOLIO_RISK_CODE_SHARE_COLUMN] = (
        aggregated[PREMIUM_COLUMN]
        / aggregated[PORTFOLIO_TOTAL_GWP_COLUMN].replace({0: np.nan})
    )
    aggregated["RISK_CODE_SHARE"] = aggregated[SEGMENT_RISK_CODE_SHARE_COLUMN]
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


def _selected_ulr_columns(df, selected_ulr_types):
    selected_labels = set(selected_ulr_types or [])
    return [
        col
        for col in ULR_COLUMNS
        if col in df.columns and ULR_LABELS.get(col, col) in selected_labels
    ]


def _select_trigger_ulr(baseline, latest, selected_ulr_columns, detection_method):
    available = []
    for col in selected_ulr_columns:
        if (
            col in baseline.index
            and col in latest.index
            and pd.notna(baseline[col])
            and pd.notna(latest[col])
        ):
            available.append(
                {
                    "column": col,
                    "label": ULR_LABELS.get(col, col),
                    "baseline": float(baseline[col]),
                    "latest": float(latest[col]),
                    "change": float(latest[col] - baseline[col]),
                }
            )
    if not available:
        return None

    if detection_method == "Average selected ULR deterioration" and len(available) > 1:
        baseline_value = float(np.mean([item["baseline"] for item in available]))
        latest_value = float(np.mean([item["latest"] for item in available]))
        return {
            "TRIGGER_ULR_COLUMN": AVERAGE_ULR_COLUMN,
            "TRIGGER_ULR_TYPE": "Average selected ULR",
            "BASELINE_ULR": baseline_value,
            "TRIGGER_BASELINE_ULR": baseline_value,
            "TRIGGER_LATEST_ULR": latest_value,
            "TRIGGER_ULR_CHANGE_PTS": latest_value - baseline_value,
        }

    if detection_method == "Specific selected ULR only":
        selected = available[0]
    else:
        selected = max(available, key=lambda item: item["change"])

    return {
        "TRIGGER_ULR_COLUMN": selected["column"],
        "TRIGGER_ULR_TYPE": selected["label"],
        "BASELINE_ULR": selected["baseline"],
        "TRIGGER_BASELINE_ULR": selected["baseline"],
        "TRIGGER_LATEST_ULR": selected["latest"],
        "TRIGGER_ULR_CHANGE_PTS": selected["change"],
    }


def _detection_category(row, thresholds):
    if _standard_priority_review(row, thresholds):
        return CATEGORY_PRIORITY_REVIEW
    if _severe_priority_override(row, thresholds):
        return CATEGORY_PRIORITY_REVIEW
    return None


def _standard_priority_review(row, thresholds):
    if not _material_pocket(row, thresholds):
        return False
    return (
        _ulr_deteriorated(row, thresholds)
        and row[SEGMENT_SHARE_CHANGE_COLUMN]
        >= thresholds["min_segment_share_increase"]
        and row["LATEST_PORTFOLIO_SHARE"]
        >= thresholds["min_latest_portfolio_share"]
    )


def _material_pocket(row, thresholds):
    return (
        row["LATEST_GWP"] >= thresholds["min_latest_gwp"]
        and row["LATEST_SEGMENT_SHARE"] >= thresholds["min_latest_segment_share"]
    )


def _ulr_deteriorated(row, thresholds):
    return (
        row["TRIGGER_ULR_CHANGE_PTS"] >= thresholds["min_ulr_deterioration"]
        and row["TRIGGER_LATEST_ULR"] >= thresholds["min_current_ulr"]
    )


def _share_reduction_abs(row):
    baseline_share = row.get("BASELINE_SEGMENT_SHARE", row.get("BASELINE_SHARE"))
    latest_share = row.get("LATEST_SEGMENT_SHARE", row.get("LATEST_SHARE"))
    if pd.isna(baseline_share) or pd.isna(latest_share):
        return np.nan
    return float(baseline_share) - float(latest_share)


def _meaningful_share_reduction(row, thresholds):
    reduction_abs = row.get("SHARE_REDUCTION_ABS")
    if pd.isna(reduction_abs):
        return False
    return bool(
        float(reduction_abs)
        >= thresholds["meaningful_share_reduction_abs_threshold"]
    )


def _severe_priority_override(row, thresholds):
    if not _material_pocket(row, thresholds):
        return False
    gwp_growth = row.get("GWP_GROWTH_PCT")
    return bool(
        row["TRIGGER_LATEST_ULR"] >= thresholds["severe_current_ulr_threshold"]
        and row["TRIGGER_ULR_CHANGE_PTS"]
        >= thresholds["severe_ulr_deterioration_threshold"]
        and row["LATEST_GWP"] >= thresholds["min_latest_gwp"]
        and row["GWP_CHANGE"] >= thresholds["material_gwp_increase_threshold"]
        and pd.notna(gwp_growth)
        and float(gwp_growth) >= thresholds["material_gwp_growth_threshold"]
        and not _meaningful_share_reduction(row, thresholds)
    )


def _priority_trigger_type(row, thresholds):
    if _standard_priority_review(row, thresholds):
        return "Standard Priority Review"
    if _severe_priority_override(row, thresholds):
        return "Severe deterioration override"
    return ""


def _severity(row):
    high = (
        row["TRIGGER_LATEST_ULR"] >= 0.80
        or row["TRIGGER_ULR_CHANGE_PTS"] >= 0.25
        or (
            row["TRIGGER_LATEST_ULR"] >= 0.70
            and row["LATEST_GWP"] >= 100_000_000
        )
        or bool(row.get("SEVERE_PRIORITY_OVERRIDE"))
    )
    if high:
        return "High"
    medium = (
        row["TRIGGER_LATEST_ULR"] >= 0.65
        or row["TRIGGER_ULR_CHANGE_PTS"] >= 0.10
        or row["LATEST_GWP"] >= 50_000_000
    )
    return "Medium" if medium else "Low"


def _trend_score(row):
    ulr_norm = np.clip(max(row["TRIGGER_ULR_CHANGE_PTS"], 0) / 0.25, 0, 1)
    share_norm = np.clip(max(row["SHARE_CHANGE_PTS"], 0) / 0.02, 0, 1)
    latest_share_norm = np.clip(max(row["LATEST_SHARE"], 0) / 0.05, 0, 1)
    return float((0.45 * ulr_norm + 0.35 * share_norm + 0.20 * latest_share_norm) * 100)


def _computed_reason(row, thresholds):
    code = row.get(RISK_CODE_POCKET_COLUMN, row[RISK_CODE_COLUMN])
    category = row.get("DETECTION_CATEGORY")
    display_category = _display_category(category) if category else "Other"
    ulr_part = (
        f"{row['TRIGGER_ULR_TYPE']} moved from {format_ulr(row['BASELINE_ULR'])} "
        f"to {format_ulr(row['TRIGGER_LATEST_ULR'])} "
        f"({_format_signed_pts(row['TRIGGER_ULR_CHANGE_PTS'])})"
    )
    share_part = (
        f"share inside segment moved from {_format_pct(row['BASELINE_SHARE'])} "
        f"to {_format_pct(row['LATEST_SHARE'])} "
        f"({_format_signed_pts(row['SHARE_CHANGE_PTS'])})"
    )
    portfolio_part = (
        f"current portfolio share is {_format_pct(row.get('LATEST_PORTFOLIO_SHARE'))}"
    )
    gwp_part = (
        f"weighted GWP moved from {format_currency(row.get('BASELINE_GWP'))} "
        f"to {format_currency(row.get('LATEST_GWP'))} "
        f"({_format_signed_currency(row.get('GWP_CHANGE'))})"
    )
    if category == CATEGORY_PRIORITY_REVIEW:
        if row.get("PRIORITY_TRIGGER_TYPE") == "Severe deterioration override":
            return (
                f"{code} flagged as Priority Review by the severe deterioration override "
                f"because {ulr_part}, {gwp_part}, and {share_part}; the share reduction "
                "inside segment was not meaningful."
            )
        return (
            f"{code} flagged as Priority Review by the standard trigger because "
            f"{ulr_part}, {share_part}, {portfolio_part}, and {gwp_part}."
        )
    return (
        f"{code} classified as {display_category}: {ulr_part}, {gwp_part}, "
        f"and {share_part}."
    )


def _positive_category(row, thresholds):
    if not _material_pocket(row, thresholds):
        return None

    latest_controlled = row["TRIGGER_LATEST_ULR"] <= thresholds["controlled_ulr"]
    share_increased = (
        row[SEGMENT_SHARE_CHANGE_COLUMN] >= thresholds["min_segment_share_increase"]
    )
    ulr_worsened = _ulr_deteriorated(row, thresholds)
    ulr_increase_below_deterioration = (
        row["TRIGGER_ULR_CHANGE_PTS"] < thresholds["min_ulr_deterioration"]
    )
    ulr_stable = abs(row["TRIGGER_ULR_CHANGE_PTS"]) <= thresholds["stable_ulr_band"]
    share_stable = (
        abs(row[SEGMENT_SHARE_CHANGE_COLUMN])
        <= thresholds["stable_segment_share_band"]
    )

    if (
        row.get("DETECTION_CATEGORY") != CATEGORY_PRIORITY_REVIEW
        and not row.get("SEVERE_PRIORITY_OVERRIDE")
        and ulr_worsened
        and bool(row.get("MEANINGFUL_SHARE_REDUCTION"))
    ):
        return POSITIVE_DISCIPLINE
    if share_increased and ulr_increase_below_deterioration and latest_controlled:
        return POSITIVE_CONTROLLED_GROWTH
    if latest_controlled and ulr_stable and share_stable:
        return POSITIVE_STABLE_MATERIAL
    return None


def _positive_score(row, thresholds):
    if not row.get("POSITIVE_CATEGORY"):
        return np.nan
    latest_share_norm = np.clip(max(row["LATEST_SHARE"], 0) / 0.05, 0, 1)
    latest_gwp_norm = np.clip(max(row["LATEST_GWP"], 0) / 1_000_000_000, 0, 1)
    improvement_norm = np.clip(max(-row["TRIGGER_ULR_CHANGE_PTS"], 0) / 0.20, 0, 1)
    if thresholds["controlled_ulr"] > 0:
        controlled_ulr_norm = np.clip(
            (thresholds["controlled_ulr"] - row["TRIGGER_LATEST_ULR"])
            / thresholds["controlled_ulr"],
            0,
            1,
        )
    else:
        controlled_ulr_norm = 1.0 if row["TRIGGER_LATEST_ULR"] <= thresholds["controlled_ulr"] else 0.0
    score = (
        0.35 * latest_share_norm
        + 0.25 * latest_gwp_norm
        + 0.25 * improvement_norm
        + 0.15 * controlled_ulr_norm
    )
    return float(score * 100)


def _positive_reason(row, thresholds):
    category = row.get("POSITIVE_CATEGORY")
    if not category:
        return ""

    code = row.get(RISK_CODE_POCKET_COLUMN, row[RISK_CODE_COLUMN])
    share_text = (
        f"share inside segment moved from {_format_pct(row['BASELINE_SHARE'])} "
        f"to {_format_pct(row['LATEST_SHARE'])} "
        f"({_format_signed_pts(row['SHARE_CHANGE_PTS'])})"
    )
    ulr_text = (
        f"{row['TRIGGER_ULR_TYPE']} moved from {format_ulr(row['BASELINE_ULR'])} "
        f"to {format_ulr(row['TRIGGER_LATEST_ULR'])} "
        f"({_format_signed_pts(row['TRIGGER_ULR_CHANGE_PTS'])})"
    )
    gwp_text = (
        f"weighted GWP moved from {format_currency(row.get('BASELINE_GWP'))} "
        f"to {format_currency(row.get('LATEST_GWP'))} "
        f"({_format_signed_currency(row.get('GWP_CHANGE'))})"
    )

    if category == POSITIVE_CONTROLLED_GROWTH:
        return (
            f"{code} classified as Controlled Growth because {share_text}, "
            f"{row['TRIGGER_ULR_TYPE']} stayed controlled at "
            f"{format_ulr(row['TRIGGER_LATEST_ULR'])}, and {gwp_text}."
        )
    if category == POSITIVE_DISCIPLINE:
        return (
            f"{code} classified as Positive Discipline because {ulr_text}, {share_text} "
            "was a meaningful reduction, the severe Priority Review override was false, "
            f"and {gwp_text}."
        )
    if category == POSITIVE_STABLE_MATERIAL:
        return (
            f"{code} classified as Stable Material Performer because {gwp_text}, "
            f"{row['TRIGGER_ULR_TYPE']} is {format_ulr(row['TRIGGER_LATEST_ULR'])}, "
            f"ULR movement stayed within +/-{thresholds['stable_ulr_band_pts']:.1f} pts, "
            f"and share movement stayed within +/-{thresholds['stable_segment_share_band_pts']:.2f} pts."
        )
    return ""


def _combined_category(row):
    if row.get("DETECTION_CATEGORY") == CATEGORY_PRIORITY_REVIEW:
        return row["DETECTION_CATEGORY"]
    if row.get("POSITIVE_CATEGORY"):
        return row["POSITIVE_CATEGORY"]
    return "Other"


def _with_display_columns(df):
    if df.empty:
        return df.copy()
    output = df.copy()
    output["BASELINE_ULR_LABEL"] = output["BASELINE_ULR"].map(format_ulr)
    output["LATEST_ULR_LABEL"] = output["TRIGGER_LATEST_ULR"].map(format_ulr)
    output["ULR_CHANGE_LABEL"] = output["TRIGGER_ULR_CHANGE_PTS"].map(_format_signed_pts)
    output["BASELINE_SHARE_LABEL"] = output.get(
        "BASELINE_SEGMENT_SHARE", output["BASELINE_SHARE"]
    ).map(_format_pct)
    output["LATEST_SHARE_LABEL"] = output.get(
        "LATEST_SEGMENT_SHARE", output["LATEST_SHARE"]
    ).map(_format_pct)
    output["SHARE_CHANGE_LABEL"] = output.get(
        SEGMENT_SHARE_CHANGE_COLUMN, output["SHARE_CHANGE_PTS"]
    ).map(_format_signed_pts)
    output["LATEST_PORTFOLIO_SHARE_LABEL"] = output.get(
        "LATEST_PORTFOLIO_SHARE", pd.Series(index=output.index, dtype=float)
    ).map(_format_pct)
    output["BASELINE_GWP_LABEL"] = output["BASELINE_GWP"].map(format_currency)
    output["LATEST_GWP_LABEL"] = output["LATEST_GWP"].map(format_currency)
    output["GWP_CHANGE_LABEL"] = output["GWP_CHANGE"].map(_format_signed_currency)
    output["GWP_GROWTH_LABEL"] = output.get(
        "GWP_GROWTH_PCT", pd.Series(index=output.index, dtype=float)
    ).map(_format_pct)
    output["PRIORITY_TRIGGER_TYPE_LABEL"] = output.get(
        "PRIORITY_TRIGGER_TYPE", pd.Series(index=output.index, dtype=object)
    ).fillna("")
    output["MEANINGFUL_SHARE_REDUCTION_LABEL"] = output.get(
        "MEANINGFUL_SHARE_REDUCTION", pd.Series(index=output.index, dtype=object)
    ).map(_format_bool_flag)
    return output


def _truncate_label(value, max_chars):
    text = str(value).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "..."


def _categorized_trends(trend_df):
    if trend_df.empty or "DETECTION_CATEGORY" not in trend_df.columns:
        return pd.DataFrame()
    return _sort_trend_rows(trend_df[trend_df["DETECTION_CATEGORY"].notna()].copy())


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
    category_filter,
    positive_filter,
    include_positive_performers,
):
    if trend_df.empty:
        return trend_df.copy()

    output = trend_df.copy()
    output["COMBINED_CATEGORY"] = output.apply(_combined_category, axis=1)
    allowed_categories = set(category_filter) | {"Other"}
    if include_positive_performers:
        allowed_categories |= set(positive_filter)
    return output[output["COMBINED_CATEGORY"].isin(allowed_categories)].copy()


def _sort_trend_rows(df):
    if df.empty:
        return df.copy()
    output = df.copy()
    output["_CATEGORY_SORT"] = output["DETECTION_CATEGORY"].map(CATEGORY_SORT).fillna(99)
    output["_SEVERITY_SORT"] = output["SEVERITY"].map(SEVERITY_ORDER).fillna(99)
    output = output.sort_values(
        ["_CATEGORY_SORT", "_SEVERITY_SORT", "TREND_SCORE", "LATEST_GWP"],
        ascending=[True, True, False, False],
    )
    return output.drop(columns=["_CATEGORY_SORT", "_SEVERITY_SORT"])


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
    if trigger_ulr_column == AVERAGE_ULR_COLUMN:
        return df[selected_ulr_columns].mean(axis=1, skipna=True)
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
    if trigger_ulr_column == AVERAGE_ULR_COLUMN:
        values = [row[col] for col in selected_ulr_columns if col in row.index and pd.notna(row[col])]
        return float(np.mean(values)) if values else np.nan
    if trigger_ulr_column in row.index:
        return row[trigger_ulr_column]
    return row[selected_ulr_columns[0]] if selected_ulr_columns[0] in row.index else np.nan


def _selected_ulr_text(row, selected_ulr_columns):
    parts = []
    for col in selected_ulr_columns:
        if col in row.index and pd.notna(row[col]):
            parts.append(f"{ULR_LABELS.get(col, col)} {format_ulr(row[col])}")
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
        text="<b>Priority Review:</b> standard trigger",
        xanchor="right",
        yanchor="top",
        **annotation_style,
    )
    fig.add_annotation(
        x=x_max,
        y=y_min,
        text="<b>Priority/Discipline:</b> severe override or meaningful reduction",
        xanchor="right",
        yanchor="bottom",
        **annotation_style,
    )
    fig.add_annotation(
        x=x_min,
        y=y_max,
        text="<b>Controlled Growth:</b> share higher, ULR controlled",
        xanchor="left",
        yanchor="top",
        **annotation_style,
    )
    fig.add_annotation(
        x=x_min,
        y=y_min,
        text="<b>Stable Material Performer / Other:</b> improving or stable",
        xanchor="left",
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
    return f"{sign}{float(value) * 100:.1f} pts"


def _format_signed_share_pts(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{float(value) * 100:.2f} pts"


def _format_abs_pts(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{abs(float(value)) * 100:.1f} pts"


def _format_signed_currency(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{format_currency(value)}"


def _bullet_text(items):
    safe_items = [f"- {item}" for item in items if item]
    return "\n".join(safe_items) if safe_items else "- No metric-driven insights are available."
