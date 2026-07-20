"""Reserving KPI Analysis page and pure data-preparation helpers.

The prepared Dataiku KPI dataset is the source of truth for reserving amounts.
Ratios remain decimal ratios internally and are calculated from summed amounts.
"""

import html
import re

import numpy as np
import pandas as pd


RESERVING_KPI_DATASET = "RECON_ADS_RESERVING_RESULTS_RESERVING_KPIS"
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
RECONCILIATION_TOLERANCE = 1e-6


RESERVING_ULR_VIEW_OPTIONS = {
    "Gross Written ULR": {
        "prefix": "GW",
        "premium_col": "GWP",
        "ultimate_col": "GW Ult",
        "gibner_col": "GW IBNER + IBNYR",
        "non_major_specific_col": "GW SIBNER + GIBNER Non-ME",
        "sibner_col": "GW SIBNER + GIBNER Total",
        "major_event_col": "GW SIBNER + GIBNER ME",
    },
    "Gross Earned ULR": {
        "prefix": "GE",
        "premium_col": "GEP",
        "ultimate_col": "GE Ult",
        "gibner_col": "GE IBNER + IBNYR",
        "non_major_specific_col": "GE SIBNER + GIBNER Non-ME",
        "sibner_col": "GE SIBNER + GIBNER Total",
        "major_event_col": "GE SIBNER + GIBNER ME",
    },
    "Net Written ULR": {
        "prefix": "NW",
        "premium_col": "NWP",
        "ultimate_col": "NW Ult",
        "gibner_col": "NW IBNER + IBNYR",
        "non_major_specific_col": "NW SIBNER + GIBNER Non-ME",
        "sibner_col": "NW SIBNER + GIBNER Total",
        "major_event_col": "NW SIBNER + GIBNER ME",
    },
    "Net Earned ULR": {
        "prefix": "NE",
        "premium_col": "NEP",
        "ultimate_col": "NE Ult",
        "gibner_col": "NE IBNER + IBNYR",
        "non_major_specific_col": "NE SIBNER + GIBNER Non-ME",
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

ULR_COMPARISON_LINE_STYLES = {
    "Gross Written ULR": {"color": "#7c3aed", "width": 4},
    "Gross Earned ULR": {"color": "#db2777", "width": 4},
    "Net Written ULR": {"color": "#0891b2", "width": 4},
    "Net Earned ULR": {"color": "#475569", "width": 4},
}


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
    selected_ulr_comparison_views = st.multiselect(
        "Show ULR comparison lines",
        options=list(RESERVING_ULR_VIEW_OPTIONS),
        default=[],
        key="reserving_kpi_ulr_comparison_lines",
    )
    unreconciled = period_metrics.loc[
        period_metrics["specific_reconciliation_difference"].notna()
        & ~period_metrics["specific_reconciles"]
    ]
    if not unreconciled.empty:
        st.warning(
            "SIBNER does not reconcile to its underlying components for the selected scope. "
            "Please check the upstream prepared data."
        )
    ulr_comparison_metrics = aggregate_ulr_comparison_metrics(
        selected_scope_df, selected_ulr_comparison_views
    )
    st.plotly_chart(
        plot_reserving_kpi_trend(
            period_metrics,
            selected_ulr_view,
            ulr_comparison_metrics,
            selected_ulr_comparison_views,
        ),
        use_container_width=True,
        theme=None,
    )

    with st.expander("How these reserving KPIs are calculated"):
        st.markdown(
            """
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
            releases remain visible.
            """
        )


def load_reserving_kpi_dataset(dataset_name):
    """Load the live Dataiku dataset without creating a local substitute connection."""
    try:
        import dataiku

        return dataiku.Dataset(dataset_name).get_dataframe()
    except Exception:
        return pd.DataFrame()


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


def aggregate_period_metrics(df, view_config):
    """Sum amounts by period and derive ratios and reconciliation from those sums."""
    if df.empty:
        return pd.DataFrame()

    amount_columns = {
        "premium": view_config["premium_col"],
        "ultimate": view_config["ultimate_col"],
        "gibner_amount": view_config["gibner_col"],
        "non_major_specific_amount": view_config["non_major_specific_col"],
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
    grouped["non_major_specific_ratio"] = safe_ratio(
        grouped["non_major_specific_amount"], grouped["ultimate"]
    )
    grouped["sibner_ratio"] = safe_ratio(grouped["sibner_amount"], grouped["ultimate"])
    grouped["major_event_ratio"] = safe_ratio(grouped["major_event_amount"], grouped["ultimate"])
    grouped["specific_reconciliation_difference"] = (
        grouped["sibner_amount"]
        - grouped["non_major_specific_amount"]
        - grouped["major_event_amount"]
    )
    grouped["specific_reconciles"] = np.isclose(
        grouped["specific_reconciliation_difference"].fillna(np.inf),
        0,
        atol=RECONCILIATION_TOLERANCE,
        rtol=0,
    )
    return grouped.sort_values(PERIOD_SORT_COLUMN, kind="stable").reset_index(drop=True)


def aggregate_ulr_comparison_metrics(df, ulr_views):
    """Sum Ultimate and Premium amounts by period for optional ULR overlays."""
    if df.empty or not ulr_views:
        return pd.DataFrame()

    period_columns = [PERIOD_SORT_COLUMN, PERIOD_DISPLAY_COLUMN]
    metrics = df[period_columns].drop_duplicates().copy()
    for view_name in ulr_views:
        view_config = RESERVING_ULR_VIEW_OPTIONS[view_name]
        ultimate_column = view_config["ultimate_col"]
        premium_column = view_config["premium_col"]
        grouped = (
            df.groupby(period_columns, dropna=False)[[ultimate_column, premium_column]]
            .sum(min_count=1)
            .reset_index()
            .rename(
                columns={
                    ultimate_column: f"{view_name}__ultimate",
                    premium_column: f"{view_name}__premium",
                }
            )
        )
        grouped[f"{view_name}__ulr"] = safe_ratio(
            grouped[f"{view_name}__ultimate"], grouped[f"{view_name}__premium"]
        )
        metrics = metrics.merge(grouped, on=period_columns, how="left")
    return metrics.sort_values(PERIOD_SORT_COLUMN, kind="stable").reset_index(drop=True)


def build_reserving_kpi_detail_table(df, view_config):
    """Build row-level values using amount columns and calculated decimal ratios."""
    prefix = view_config["prefix"]
    ultimate = df[view_config["ultimate_col"]]
    output = pd.DataFrame(
        {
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
        output.sort_values("_period_sort", ascending=False, kind="stable")
        .drop(columns="_period_sort")
        .reset_index(drop=True)
    )


def render_reserving_kpi_detail_table(detail_df):
    """Render a light, scrollable, sticky-header diagnostic table."""
    import streamlit as st

    st.markdown(_reserving_kpi_table_html(detail_df), unsafe_allow_html=True)


def _reserving_kpi_table_html(detail_df):
    display_df = _format_reserving_kpi_detail_display(detail_df)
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
            align = "right"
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


def _reserving_kpi_table_column_widths(display_df):
    widths = {"Underwriting period": 132}
    for column in display_df.columns:
        widths.setdefault(column, 170 if "%" in column else 155)
    return widths


def plot_reserving_kpi_trend(
    period_metrics, selected_ulr_view, ulr_comparison_metrics=None, ulr_comparison_views=None
):
    """Create reserve-component traces with optional ULR comparison overlays."""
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
    if ulr_comparison_metrics is not None and ulr_comparison_views:
        for view_name in ulr_comparison_views:
            view_config = RESERVING_ULR_VIEW_OPTIONS[view_name]
            style = ULR_COMPARISON_LINE_STYLES[view_name]
            formula = _ulr_formula_label(view_config)
            customdata = np.column_stack(
                [
                    ulr_comparison_metrics[PERIOD_DISPLAY_COLUMN],
                    np.full(len(ulr_comparison_metrics), view_name, dtype=object),
                    np.full(len(ulr_comparison_metrics), formula, dtype=object),
                    ulr_comparison_metrics[f"{view_name}__ultimate"].map(format_hover_currency),
                    ulr_comparison_metrics[f"{view_name}__premium"].map(format_hover_currency),
                ]
            )
            figure.add_trace(
                go.Scatter(
                    x=ulr_comparison_metrics[PERIOD_DISPLAY_COLUMN],
                    y=ulr_comparison_metrics[f"{view_name}__ulr"],
                    name=view_name,
                    mode="lines",
                    line=style,
                    customdata=customdata,
                    hovertemplate=(
                        "<b>Underwriting period:</b> %{customdata[0]}<br>"
                        "<b>Metric:</b> %{customdata[1]}<br>"
                        "<b>Value:</b> %{y:.1%}<br>"
                        "<b>Formula:</b> %{customdata[2]}<br>"
                        "<b>Ultimate Claims:</b> %{customdata[3]}<br>"
                        "<b>Premium:</b> %{customdata[4]}<extra></extra>"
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
        view_config["non_major_specific_col"],
        view_config["sibner_col"],
        view_config["major_event_col"],
    ]


def _component_formula_label(view_config, component_label):
    return f"{view_config['prefix']} {component_label} / {view_config['prefix']} Ultimate"


def _ulr_formula_label(view_config):
    return f"{view_config['prefix']} Ultimate Claims / {view_config['premium_col']}"


def _canonicalise_expected_columns(df):
    expected_columns = set(DIMENSION_COLUMNS) | _expected_numeric_columns()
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
