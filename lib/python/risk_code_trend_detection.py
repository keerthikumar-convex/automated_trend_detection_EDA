import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from risk_code import (
    BROKER_GROUP_COLUMN,
    BROKER_RISK_CODE_DATASET,
    PERIOD_DATE_COLUMN,
    PERIOD_LABEL_COLUMN,
    PERIOD_STR_COLUMN,
    PORTFOLIO_BASELINE_DATASET,
    PREMIUM_COLUMN,
    RESERVING_SEGMENT_COLUMN,
    RESERVING_SEGMENT_RISK_CODE_DATASET,
    RISK_CODE_COLUMN,
    RISK_CODE_DATASET,
    ULR_COLUMNS,
    ULR_LABELS,
    _aggregate_broker_risk_code_period_metrics,
    _aggregate_portfolio_baseline_period_metrics,
    _aggregate_risk_code_period_metrics,
    _filter_period,
    _filter_reserving_segment,
    _latest_period,
    _normalise_ulr_series,
    _period_options,
    _reserving_segment_options,
    _selected_ulr_columns,
    _selected_period_reconciliation,
    _top_risk_codes_for_period,
    create_risk_code_kpis,
    format_currency,
    format_percent,
    format_ulr,
    load_dataiku_dataset,
    plot_risk_code_ranking_bar_race,
    plot_risk_code_ulr_faceted_bubble,
    prepare_broker_risk_code_data,
    prepare_portfolio_baseline_data,
    prepare_risk_code_data,
    prepare_segment_risk_code_data,
)


CATEGORY_ORDER = {
    "Priority Review": 1,
    "Positive Discipline": 2,
    "Controlled Growth": 3,
    "Stable Material Performer": 4,
    "High-quality Growth": 5,
    "Watch Only": 6,
}
NEGATIVE_CATEGORIES = {"Priority Review", "Watch Only"}
POSITIVE_CATEGORIES = {
    "Positive Discipline",
    "Controlled Growth",
    "Stable Material Performer",
    "High-quality Growth",
}


def render_risk_code_trend_detection_page():
    st.title("Risk Code Trend Detection")
    st.caption(
        "Highlights material risk-code movements by comparing selected-period ULR "
        "and mapped GWP share against the lookback baseline."
    )

    portfolio_baseline_df = prepare_portfolio_baseline_data(
        load_dataiku_dataset(PORTFOLIO_BASELINE_DATASET)
    )
    risk_df = prepare_risk_code_data(load_dataiku_dataset(RISK_CODE_DATASET))
    broker_df = prepare_broker_risk_code_data(load_dataiku_dataset(BROKER_RISK_CODE_DATASET))
    segment_df = prepare_segment_risk_code_data(
        load_dataiku_dataset(RESERVING_SEGMENT_RISK_CODE_DATASET)
    )

    if portfolio_baseline_df.empty and risk_df.empty and broker_df.empty and segment_df.empty:
        st.error("No Risk Code Trend Detection datasets are available.")
        st.stop()

    st.sidebar.header("Risk Code Trend Filters")
    reserving_segment_options = _reserving_segment_options(risk_df)
    if not reserving_segment_options:
        reserving_segment_options = _reserving_segment_options(segment_df)
    selected_reserving_segment = None
    segment_label = "All reserving segments"
    if reserving_segment_options:
        segment_label = st.sidebar.selectbox(
            "Reserving segment",
            options=["All reserving segments", *reserving_segment_options],
            index=0,
            key="risk_code_trend_reserving_segment",
        )
        selected_reserving_segment = (
            None if segment_label == "All reserving segments" else segment_label
        )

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
    aggregated_segment_df = _aggregate_segment_risk_code_period_metrics(filtered_segment_df)

    period_options = _period_options(
        aggregated_portfolio_baseline_df,
        aggregated_risk_df,
        aggregated_broker_df,
        aggregated_segment_df,
    )
    period_labels = {period: label for period, label in period_options}
    selected_period = period_options[-1][0] if period_options else None
    baseline_period = period_options[0][0] if period_options else None
    if period_options:
        selected_period = st.sidebar.selectbox(
            "Accounting period",
            options=[period for period, _ in period_options],
            index=len(period_options) - 1,
            format_func=lambda period: period_labels.get(period, period),
            key="risk_code_trend_selected_period",
        )
        lookback_period_options = [
            period for period, _ in period_options if period <= selected_period
        ]
        baseline_period = st.sidebar.selectbox(
            "Lookback start period",
            options=lookback_period_options,
            index=0,
            format_func=lambda period: period_labels.get(period, period),
            key="risk_code_trend_baseline_period",
        )

    available_ulr_labels = [
        ULR_LABELS[col] for col in ULR_COLUMNS if col in aggregated_risk_df.columns
    ]
    selected_ulr_types = st.sidebar.multiselect(
        "ULR type",
        options=available_ulr_labels,
        default=available_ulr_labels,
        key="risk_code_trend_ulr_types",
    )

    top_n_risk_codes = st.sidebar.slider(
        "Top N risk codes",
        min_value=5,
        max_value=40,
        value=20,
        key="risk_code_trend_top_n_risk_codes",
    )
    st.sidebar.subheader("Detection sensitivity")
    ulr_threshold = (
        st.sidebar.number_input(
            "ULR deterioration threshold (pts)",
            min_value=0.0,
            max_value=50.0,
            value=5.0,
            step=0.5,
            key="risk_code_trend_ulr_threshold",
        )
        / 100
    )
    share_threshold = (
        st.sidebar.number_input(
            "Mapped share movement threshold (pts)",
            min_value=0.0,
            max_value=20.0,
            value=0.1,
            step=0.1,
            key="risk_code_trend_share_threshold",
        )
        / 100
    )
    controlled_ulr_threshold = (
        st.sidebar.number_input(
            "Controlled ULR threshold (%)",
            min_value=0.0,
            max_value=200.0,
            value=60.0,
            step=1.0,
            key="risk_code_trend_controlled_ulr_threshold",
        )
        / 100
    )
    material_share_threshold = (
        st.sidebar.number_input(
            "Material mapped share threshold (%)",
            min_value=0.0,
            max_value=50.0,
            value=1.0,
            step=0.25,
            key="risk_code_trend_material_share_threshold",
        )
        / 100
    )
    material_gwp_threshold = st.sidebar.number_input(
        "Material weighted GWP threshold",
        min_value=0.0,
        value=0.0,
        step=1_000_000.0,
        key="risk_code_trend_material_gwp_threshold",
    )

    selected_risk_codes = _risk_code_filter_control(
        aggregated_risk_df,
        selected_period,
        segment_label,
    )
    if selected_risk_codes:
        aggregated_risk_df = _filter_risk_codes(aggregated_risk_df, selected_risk_codes)
        aggregated_broker_df = _filter_risk_codes(aggregated_broker_df, selected_risk_codes)
        aggregated_segment_df = _filter_risk_codes(
            aggregated_segment_df, selected_risk_codes
        )

    with st.container():
        st.subheader("1. KPI Cards")
        create_risk_code_kpis(
            aggregated_portfolio_baseline_df,
            aggregated_risk_df,
            selected_period,
        )

    detection_df = _build_detection_dataframe(
        aggregated_risk_df,
        selected_period,
        baseline_period,
        selected_ulr_types,
        ulr_threshold,
        share_threshold,
        controlled_ulr_threshold,
        material_share_threshold,
        material_gwp_threshold,
    )

    with st.container():
        st.subheader("2. Risk Code Detection Summary")
        _render_detection_summary(
            detection_df,
            ulr_threshold,
            share_threshold,
            controlled_ulr_threshold,
            material_share_threshold,
            material_gwp_threshold,
        )

    with st.container():
        st.subheader("3. Combined Positive / Negative Portfolio Map")
        portfolio_fig = _plot_combined_portfolio_map(detection_df)
        if portfolio_fig:
            st.plotly_chart(portfolio_fig, use_container_width=True)
        else:
            st.info("No detection rows are available for the portfolio map.")

    with st.container():
        st.subheader("4. Risk Code ULR Diagnostic Bubble Chart")
        bubble_fig = plot_risk_code_ulr_faceted_bubble(
            aggregated_risk_df,
            top_n_risk_codes,
            selected_ulr_types,
            selected_period,
        )
        if bubble_fig:
            st.plotly_chart(bubble_fig, use_container_width=True)

    with st.container():
        st.subheader("5. Selected Risk Code Evidence")
        _render_selected_risk_code_evidence(detection_df, aggregated_risk_df, selected_period)

    with st.container():
        st.subheader("6. Broker and Reserving Segment Drilldown")
        _render_driver_drilldown(
            detection_df,
            aggregated_broker_df,
            aggregated_segment_df,
            selected_period,
            selected_ulr_types,
        )

    with st.container():
        st.subheader("7. Auto-generated Insight")
        st.info(_trend_detection_insight(detection_df, selected_reserving_segment))


def _aggregate_segment_risk_code_period_metrics(df):
    if df.empty:
        return df.copy()
    group_columns = [
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
    ]
    return _aggregate_weighted_metrics_for_page(df, group_columns)


def _aggregate_weighted_metrics_for_page(df, group_columns):
    grouped = (
        df.groupby(group_columns, dropna=False, as_index=False)
        .agg(**{PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum")})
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
    return grouped.sort_values([PERIOD_DATE_COLUMN, PREMIUM_COLUMN], ascending=[True, False])


def _risk_code_filter_control(risk_df, selected_period, segment_label):
    options = _risk_code_options_by_latest_gwp(risk_df, selected_period)
    if not options:
        return []

    if segment_label == "All reserving segments":
        with st.sidebar.expander("Optional: filter specific risk codes", expanded=False):
            st.caption("Leave blank to include all valid risk codes.")
            return st.multiselect(
                "Risk codes",
                options=options,
                default=[],
                key="risk_code_trend_custom_risk_codes_all_segments",
            )

    st.sidebar.caption("Leave blank to include all risk codes for this reserving segment.")
    return st.sidebar.multiselect(
        "Risk codes",
        options=options,
        default=[],
        key="risk_code_trend_custom_risk_codes_segment",
    )


def _risk_code_options_by_latest_gwp(risk_df, selected_period):
    if risk_df.empty or RISK_CODE_COLUMN not in risk_df.columns:
        return []
    period_df = _filter_period(risk_df, selected_period)
    if period_df.empty:
        period_df = _filter_period(risk_df, _latest_period(risk_df))
    if period_df.empty:
        period_df = risk_df.copy()
    return (
        period_df.groupby(RISK_CODE_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)[RISK_CODE_COLUMN]
        .astype(str)
        .tolist()
    )


def _filter_risk_codes(df, risk_codes):
    if df.empty or RISK_CODE_COLUMN not in df.columns or not risk_codes:
        return df.copy()
    selected = {str(code) for code in risk_codes}
    return df[df[RISK_CODE_COLUMN].astype(str).isin(selected)].copy()


def _build_detection_dataframe(
    risk_df,
    selected_period,
    baseline_period,
    selected_ulr_types,
    ulr_threshold,
    share_threshold,
    controlled_ulr_threshold,
    material_share_threshold,
    material_gwp_threshold,
):
    selected_ulr_columns = _selected_ulr_columns(risk_df, selected_ulr_types)
    if (
        risk_df.empty
        or not selected_period
        or not baseline_period
        or not selected_ulr_columns
    ):
        return pd.DataFrame()

    baseline_df = _period_risk_metrics(risk_df, baseline_period, selected_ulr_columns)
    latest_df = _period_risk_metrics(risk_df, selected_period, selected_ulr_columns)
    if baseline_df.empty or latest_df.empty:
        return pd.DataFrame()

    merged = baseline_df.merge(
        latest_df,
        on=RISK_CODE_COLUMN,
        how="inner",
        suffixes=("_BASELINE", "_LATEST"),
    )
    if merged.empty:
        return pd.DataFrame()

    rows = []
    for _, row in merged.iterrows():
        ulr_change = row["SELECTED_ULR_LATEST"] - row["SELECTED_ULR_BASELINE"]
        share_change = row["MAPPED_SHARE_LATEST"] - row["MAPPED_SHARE_BASELINE"]
        gwp_change = row[f"{PREMIUM_COLUMN}_LATEST"] - row[f"{PREMIUM_COLUMN}_BASELINE"]
        latest_ulr = row["SELECTED_ULR_LATEST"]
        latest_share = row["MAPPED_SHARE_LATEST"]
        latest_gwp = row[f"{PREMIUM_COLUMN}_LATEST"]
        trigger_label = _trigger_ulr_label(row, selected_ulr_columns)
        category = _classify_detection_row(
            ulr_change,
            share_change,
            latest_ulr,
            latest_share,
            ulr_threshold,
            share_threshold,
            controlled_ulr_threshold,
            material_share_threshold,
            material_gwp_threshold,
            latest_gwp,
        )
        if not category:
            continue

        trend_score = max(ulr_change, 0) * 100 + max(share_change, 0) * 100
        positive_score = _positive_detection_score(
            category,
            ulr_change,
            share_change,
            latest_ulr,
            latest_share,
            controlled_ulr_threshold,
        )
        severity = _severity_label(category, trend_score, positive_score)
        rows.append(
            {
                "Category": category,
                "Risk code": row[RISK_CODE_COLUMN],
                "Trigger ULR type": trigger_label,
                "ULR movement": _format_signed_points(ulr_change),
                "Share movement": _format_signed_points(share_change),
                "Latest weighted GWP": format_currency(latest_gwp),
                "Latest ULR": format_ulr(latest_ulr),
                "Computed reason": _computed_reason(
                    category,
                    row[RISK_CODE_COLUMN],
                    ulr_change,
                    share_change,
                    latest_ulr,
                    latest_gwp,
                ),
                "Baseline ULR": format_ulr(row["SELECTED_ULR_BASELINE"]),
                "Baseline mapped share": format_percent(row["MAPPED_SHARE_BASELINE"]),
                "Baseline weighted GWP": format_currency(row[f"{PREMIUM_COLUMN}_BASELINE"]),
                "Latest mapped share": format_percent(latest_share),
                "GWP change": _format_signed_currency(gwp_change),
                "Trend score": round(trend_score, 2),
                "Positive score": round(positive_score, 2),
                "Severity": severity,
                "_category_order": CATEGORY_ORDER.get(category, 99),
                "_sort_score": trend_score
                if category in NEGATIVE_CATEGORIES
                else positive_score,
                "_latest_gwp": latest_gwp,
                "_latest_ulr_raw": latest_ulr,
                "_share_change_raw": share_change,
                "_ulr_change_raw": ulr_change,
            }
        )

    output = pd.DataFrame(rows)
    if output.empty:
        return output
    return output.sort_values(
        ["_category_order", "_sort_score", "_latest_gwp"],
        ascending=[True, False, False],
    ).reset_index(drop=True)


def _period_risk_metrics(risk_df, period, selected_ulr_columns):
    period_df = _filter_period(risk_df, period)
    if period_df.empty:
        return pd.DataFrame()
    period_df = period_df.copy()
    total_gwp = period_df[PREMIUM_COLUMN].sum()
    rows = []
    for risk_code, group in period_df.groupby(RISK_CODE_COLUMN, dropna=False):
        latest_gwp = pd.to_numeric(group[PREMIUM_COLUMN], errors="coerce").fillna(0).sum()
        metric_row = {
            RISK_CODE_COLUMN: risk_code,
            PREMIUM_COLUMN: latest_gwp,
            "MAPPED_SHARE": latest_gwp / total_gwp if total_gwp > 0 else np.nan,
        }
        selected_values = []
        for ulr_col in selected_ulr_columns:
            if ulr_col not in group.columns:
                metric_row[ulr_col] = np.nan
                continue
            ulr_value = _weighted_average(group, ulr_col, PREMIUM_COLUMN)
            metric_row[ulr_col] = ulr_value
            if pd.notna(ulr_value):
                selected_values.append(ulr_value)
        metric_row["SELECTED_ULR"] = (
            float(np.mean(selected_values)) if selected_values else np.nan
        )
        rows.append(metric_row)
    return pd.DataFrame(rows).dropna(subset=["SELECTED_ULR"])


def _weighted_average(group, value_column, weight_column):
    values = _normalise_ulr_series(group[value_column])
    weights = pd.to_numeric(group[weight_column], errors="coerce")
    valid = values.notna() & weights.notna() & (weights > 0)
    denominator = weights[valid].sum()
    if denominator == 0:
        return np.nan
    return (values[valid] * weights[valid]).sum() / denominator


def _trigger_ulr_label(row, selected_ulr_columns):
    changes = {}
    for col in selected_ulr_columns:
        baseline = row.get(f"{col}_BASELINE")
        latest = row.get(f"{col}_LATEST")
        if pd.notna(baseline) and pd.notna(latest):
            changes[col] = latest - baseline
    if not changes:
        return "Selected ULR average"
    trigger_col = max(changes, key=changes.get)
    return ULR_LABELS.get(trigger_col, trigger_col)


def _classify_detection_row(
    ulr_change,
    share_change,
    latest_ulr,
    latest_share,
    ulr_threshold,
    share_threshold,
    controlled_ulr_threshold,
    material_share_threshold,
    material_gwp_threshold,
    latest_gwp,
):
    stable_ulr_band = max(ulr_threshold / 2, 0.01)
    stable_share_band = max(share_threshold, 0.001)
    is_controlled = pd.notna(latest_ulr) and latest_ulr <= controlled_ulr_threshold
    has_material_share = pd.notna(latest_share) and latest_share >= material_share_threshold
    has_material_gwp = pd.notna(latest_gwp) and latest_gwp >= material_gwp_threshold
    is_material = has_material_share and has_material_gwp

    if is_material and ulr_change >= ulr_threshold and share_change >= share_threshold:
        return "Priority Review"
    if ulr_change >= ulr_threshold and share_change <= -share_threshold:
        return "Positive Discipline"
    if share_change >= share_threshold and ulr_change < 0 and is_controlled:
        return "High-quality Growth"
    if share_change >= share_threshold and ulr_change < ulr_threshold and is_controlled:
        return "Controlled Growth"
    if (
        is_material
        and is_controlled
        and abs(ulr_change) <= stable_ulr_band
        and abs(share_change) <= stable_share_band
    ):
        return "Stable Material Performer"
    if ulr_change >= ulr_threshold:
        return "Watch Only"
    return None


def _severity_label(category, trend_score, positive_score):
    score = trend_score if category in NEGATIVE_CATEGORIES else positive_score
    if score >= 10:
        return "High"
    if score >= 5:
        return "Medium"
    return "Low"


def _positive_detection_score(
    category,
    ulr_change,
    share_change,
    latest_ulr,
    latest_share,
    controlled_ulr_threshold,
):
    controlled_margin = (
        max(controlled_ulr_threshold - latest_ulr, 0) * 100
        if pd.notna(latest_ulr)
        else 0
    )
    if category == "Positive Discipline":
        return max(ulr_change, 0) * 100 + max(-share_change, 0) * 100
    if category == "Controlled Growth":
        return max(share_change, 0) * 100 + controlled_margin
    if category == "Stable Material Performer":
        materiality = max(latest_share, 0) * 100 if pd.notna(latest_share) else 0
        stability = max(2 - abs(ulr_change) * 100 - abs(share_change) * 100, 0)
        return materiality + controlled_margin + stability
    if category == "High-quality Growth":
        return max(-ulr_change, 0) * 100 + max(share_change, 0) * 100 + controlled_margin
    return max(-ulr_change, 0) * 100 + max(abs(share_change), 0) * 100 + controlled_margin


def _computed_reason(category, risk_code, ulr_change, share_change, latest_ulr, latest_gwp):
    ulr_text = _format_signed_points(ulr_change)
    share_text = _format_signed_points(share_change)
    gwp_text = format_currency(latest_gwp)
    if category == "Priority Review":
        return (
            f"{risk_code} flagged because latest selected ULR worsened by "
            f"{ulr_text} and mapped GWP share increased by {share_text}."
        )
    if category == "Positive Discipline":
        return (
            f"{risk_code} classified as Positive Discipline because latest selected "
            f"ULR worsened by {ulr_text} while mapped GWP share decreased by "
            f"{share_text}."
        )
    if category == "Controlled Growth":
        return (
            f"{risk_code} classified as Controlled Growth because mapped GWP share "
            f"increased by {share_text} while latest selected ULR stayed controlled "
            f"at {format_ulr(latest_ulr)}."
        )
    if category == "Stable Material Performer":
        return (
            f"{risk_code} classified as Stable Material Performer because latest "
            f"GWP is {gwp_text} and ULR/mapped GWP share movement stayed within "
            f"the stable bands."
        )
    if category == "High-quality Growth":
        return (
            f"{risk_code} classified as High-quality Growth because mapped GWP "
            f"share increased by {share_text} and latest selected ULR improved by "
            f"{_format_abs_points(ulr_change)}."
        )
    return (
        f"{risk_code} flagged as Watch Only because latest selected ULR moved by "
        f"{ulr_text} and mapped GWP share moved by {share_text}."
    )


def _render_detection_summary(
    detection_df,
    ulr_threshold,
    share_threshold,
    controlled_ulr_threshold,
    material_share_threshold,
    material_gwp_threshold,
):
    card_categories = [
        "Priority Review",
        "Positive Discipline",
        "Controlled Growth",
        "Stable Material Performer",
    ]
    columns = st.columns(4)
    for column, category in zip(columns, card_categories):
        category_df = _category_rows(detection_df, category)
        _render_detection_card(
            column,
            category,
            len(category_df),
            _card_explanation(
                category,
                len(category_df),
                ulr_threshold,
                share_threshold,
                controlled_ulr_threshold,
                material_share_threshold,
                material_gwp_threshold,
            ),
        )

    compact_columns = [
        "Category",
        "Risk code",
        "Trigger ULR type",
        "ULR movement",
        "Share movement",
        "Latest weighted GWP",
        "Latest ULR",
        "Computed reason",
    ]
    detailed_columns = [
        "Baseline ULR",
        "Baseline mapped share",
        "Latest mapped share",
        "Baseline weighted GWP",
        "GWP change",
        "Trend score",
        "Positive score",
    ]
    if detection_df.empty:
        st.info("No risk-code movements met the selected detection thresholds.")
        return

    st.markdown("**Detection Results**")
    control_col1, control_col2, control_col3 = st.columns([1, 1, 2])
    with control_col1:
        row_limit_label = st.selectbox(
            "Rows to show",
            options=["10", "15", "25", "All"],
            index=1,
            key="risk_code_trend_rows_to_show",
        )
    with control_col2:
        show_detailed_columns = st.checkbox(
            "Show detailed columns",
            value=False,
            key="risk_code_trend_show_detailed_columns",
        )
    with control_col3:
        show_all_categories = st.checkbox(
            "Show all detection categories",
            value=False,
            key="risk_code_trend_show_all_categories",
        )

    table_df = detection_df.copy()
    if not show_all_categories:
        table_df = table_df[
            ~table_df["Category"].isin(["Watch Only", "Other"])
        ].copy()
    if row_limit_label != "All":
        table_df = table_df.head(int(row_limit_label))

    visible_columns = compact_columns.copy()
    if show_detailed_columns:
        visible_columns.extend(detailed_columns)
    st.dataframe(
        table_df[visible_columns],
        use_container_width=True,
        hide_index=True,
    )


def _render_detection_card(column, category, count, explanation):
    with column:
        st.markdown(
            f"""
            <div style="border:1px solid #e5e7eb;border-radius:8px;padding:0.75rem 0.85rem;margin-bottom:0.5rem;">
                <div style="font-size:0.84rem;color:#4b5563;font-weight:600;">{category}</div>
                <div style="font-size:1.55rem;line-height:1.8rem;font-weight:700;color:#111827;">{count:,}</div>
                <div style="font-size:0.82rem;line-height:1.15rem;color:#374151;">{explanation}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _card_explanation(
    category,
    count,
    ulr_threshold,
    share_threshold,
    controlled_ulr_threshold,
    material_share_threshold,
    material_gwp_threshold,
):
    noun = "risk code" if count == 1 else "risk codes"
    ulr_pts = ulr_threshold * 100
    share_pts = share_threshold * 100
    controlled_pct = controlled_ulr_threshold * 100
    material_share_pct = material_share_threshold * 100
    material_gwp_text = format_currency(material_gwp_threshold)
    stable_ulr_pts = max(ulr_threshold / 2, 0.01) * 100
    stable_share_pts = max(share_threshold, 0.001) * 100
    needs = "needs" if count == 1 else "need"
    shows = "shows" if count == 1 else "show"
    is_are = "is" if count == 1 else "are"

    if category == "Priority Review":
        return (
            f"{count:,} {noun} {needs} Priority Review: ULR worsened >= "
            f"{ulr_pts:.1f} pts, mapped GWP share rose >= {share_pts:.1f} pts, "
            f"GWP >= {material_gwp_text}, mapped share >= {material_share_pct:.1f}%."
        )
    if category == "Positive Discipline":
        return (
            f"{count:,} {noun} {shows} Positive Discipline: ULR worsened >= "
            f"{ulr_pts:.1f} pts while mapped GWP share fell >= {share_pts:.1f} pts."
        )
    if category == "Controlled Growth":
        return (
            f"{count:,} {noun} {shows} Controlled Growth: mapped GWP share rose >= "
            f"{share_pts:.1f} pts while latest selected ULR stayed <= "
            f"{controlled_pct:.1f}%."
        )
    return (
        f"{count:,} {noun} {is_are} stable and material: GWP >= "
        f"{material_gwp_text}, mapped GWP share >= {material_share_pct:.1f}%, "
        f"ULR <= {controlled_pct:.1f}%, movement within "
        f"{stable_ulr_pts:.1f}/{stable_share_pts:.1f} pts."
    )


def _category_rows(detection_df, category):
    if detection_df.empty or "Category" not in detection_df.columns:
        return pd.DataFrame()
    return detection_df[detection_df["Category"] == category].copy()


def _plot_combined_portfolio_map(detection_df):
    if detection_df.empty:
        return None
    plot_df = detection_df.copy()
    plot_df["ULR movement pts"] = plot_df["_ulr_change_raw"] * 100
    plot_df["Share movement pts"] = plot_df["_share_change_raw"] * 100
    plot_df["Latest weighted GWP raw"] = plot_df["_latest_gwp"].clip(lower=1)
    fig = px.scatter(
        plot_df,
        x="Share movement pts",
        y="ULR movement pts",
        size="Latest weighted GWP raw",
        color="Category",
        hover_name="Risk code",
        hover_data={
            "Trigger ULR type": True,
            "Latest weighted GWP": True,
            "Latest ULR": True,
            "Computed reason": True,
            "Latest weighted GWP raw": False,
        },
        category_orders={"Category": list(CATEGORY_ORDER)},
        title="Risk Code Movement Map",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#9ca3af")
    fig.add_vline(x=0, line_dash="dash", line_color="#9ca3af")
    fig.update_layout(
        template="plotly_white",
        height=620,
        xaxis_title="Mapped GWP share movement (pts)",
        yaxis_title="Latest selected ULR movement (pts)",
        legend_title="Detection category",
    )
    return fig


def _render_selected_risk_code_evidence(detection_df, risk_df, selected_period):
    if detection_df.empty:
        st.info("No selected risk-code evidence is available.")
        return
    default_code = detection_df.iloc[0]["Risk code"]
    selected_code = st.selectbox(
        "Selected risk code",
        options=detection_df["Risk code"].drop_duplicates().tolist(),
        index=0,
        key="risk_code_trend_evidence_code",
    )
    if not selected_code:
        selected_code = default_code

    evidence_df = risk_df[risk_df[RISK_CODE_COLUMN] == selected_code].copy()
    if evidence_df.empty:
        st.info("No period evidence is available for this risk code.")
        return
    display_columns = [
        col
        for col in [
            PERIOD_LABEL_COLUMN,
            PERIOD_STR_COLUMN,
            RISK_CODE_COLUMN,
            PREMIUM_COLUMN,
            *ULR_COLUMNS,
        ]
        if col in evidence_df.columns
    ]
    evidence_df = evidence_df.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    st.dataframe(
        _format_evidence_frame(evidence_df[display_columns]),
        use_container_width=True,
        hide_index=True,
    )


def _format_evidence_frame(df):
    output = df.copy()
    if PREMIUM_COLUMN in output.columns:
        output[PREMIUM_COLUMN] = output[PREMIUM_COLUMN].map(format_currency)
    for col in ULR_COLUMNS:
        if col in output.columns:
            output[col] = _normalise_ulr_series(output[col]).map(format_ulr)
    return output


def _render_driver_drilldown(
    detection_df,
    broker_df,
    segment_df,
    selected_period,
    selected_ulr_types,
):
    if detection_df.empty:
        st.info("No detection rows are available for broker or segment drilldown.")
        return
    selected_ulr_columns = _selected_ulr_columns(broker_df, selected_ulr_types)
    ulr_column = selected_ulr_columns[0] if selected_ulr_columns else None
    focus_codes = detection_df.head(5)["Risk code"].tolist()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Broker drivers**")
        st.dataframe(
            _driver_table(broker_df, selected_period, focus_codes, BROKER_GROUP_COLUMN, ulr_column),
            use_container_width=True,
            hide_index=True,
        )
    with col2:
        st.markdown("**Reserving segment drivers**")
        st.dataframe(
            _driver_table(
                segment_df,
                selected_period,
                focus_codes,
                RESERVING_SEGMENT_COLUMN,
                ulr_column,
            ),
            use_container_width=True,
            hide_index=True,
        )


def _driver_table(df, selected_period, focus_codes, driver_column, ulr_column):
    if (
        df.empty
        or not focus_codes
        or driver_column not in df.columns
        or RISK_CODE_COLUMN not in df.columns
    ):
        return pd.DataFrame(columns=["Risk code", "Driver", "Weighted GWP", "Selected ULR"])
    period_df = _filter_period(df, selected_period)
    period_df = period_df[period_df[RISK_CODE_COLUMN].isin(focus_codes)].copy()
    if period_df.empty:
        return pd.DataFrame(columns=["Risk code", "Driver", "Weighted GWP", "Selected ULR"])
    output = period_df.sort_values(PREMIUM_COLUMN, ascending=False).head(10)
    result = pd.DataFrame(
        {
            "Risk code": output[RISK_CODE_COLUMN],
            "Driver": output[driver_column],
            "Weighted GWP": output[PREMIUM_COLUMN].map(format_currency),
            "Selected ULR": output[ulr_column].map(format_ulr)
            if ulr_column and ulr_column in output.columns
            else "N/A",
        }
    )
    return result


def _trend_detection_insight(detection_df, selected_reserving_segment):
    segment_text = selected_reserving_segment or "all reserving segments"
    if detection_df.empty:
        return (
            f"No risk-code movements met the selected thresholds for {segment_text}. "
            "Review the sensitivity controls if the live portfolio should surface lower-band movements."
        )
    priority_count = len(_category_rows(detection_df, "Priority Review"))
    discipline_count = len(_category_rows(detection_df, "Positive Discipline"))
    controlled_count = len(_category_rows(detection_df, "Controlled Growth"))
    stable_count = len(_category_rows(detection_df, "Stable Material Performer"))
    top_reason = detection_df.iloc[0]["Computed reason"]
    return (
        f"For {segment_text}, the selected thresholds identify {priority_count} "
        f"Priority Review, {discipline_count} Positive Discipline, {controlled_count} "
        f"Controlled Growth, and {stable_count} Stable Material Performer risk codes. "
        f"Top item: {top_reason}"
    )


def _format_signed_points(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{value * 100:.1f} pts"


def _format_abs_points(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{abs(value) * 100:.1f} pts"


def _format_signed_currency(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{format_currency(value)}"
