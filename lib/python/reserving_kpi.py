"""Reserving KPI Analysis page and pure data-preparation helpers.

All ratios in this module are stored as decimal ratios: 0.25 represents 25%.
Aggregated ratios are always recalculated from summed amount columns, never from
an average of pre-calculated row percentages.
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

RESERVING_ULR_VIEW_OPTIONS = {
    "Gross Written ULR": {
        "prefix": "GW",
        "premium_column": "GWP",
        "ultimate_column": "GW Ult",
        "ulr_column": "GW ULR",
        "gibnr_amount_column": "GW GIBNR",
        "gibnr_ratio_column": "GW GIBNR % Ult",
        "sibnr_me_amount_column": "GW SIBNR + ME",
        "sibnr_me_ratio_column": "GW SIBNR + ME % Ult",
    },
    "Gross Earned ULR": {
        "prefix": "GE",
        "premium_column": "GEP",
        "ultimate_column": "GE Ult",
        "ulr_column": "GE ULR",
        "gibnr_amount_column": "GE GIBNR",
        "gibnr_ratio_column": "GE GIBNR % Ult",
        "sibnr_me_amount_column": "GE SIBNR + ME",
        "sibnr_me_ratio_column": "GE SIBNR + ME % Ult",
    },
    "Net Written ULR": {
        "prefix": "NW",
        "premium_column": "NWP",
        "ultimate_column": "NW Ult",
        "ulr_column": "NW ULR",
        "gibnr_amount_column": "NW GIBNR",
        "gibnr_ratio_column": "NW GIBNR % Ult",
        "sibnr_me_amount_column": "NW SIBNR + ME",
        "sibnr_me_ratio_column": "NW SIBNR + ME % Ult",
    },
    "Net Earned ULR": {
        "prefix": "NE",
        "premium_column": "NEP",
        "ultimate_column": "NE Ult",
        "ulr_column": "NE ULR",
        "gibnr_amount_column": "NE GIBNR",
        "gibnr_ratio_column": "NE GIBNR % Ult",
        "sibnr_me_amount_column": "NE SIBNR + ME",
        "sibnr_me_ratio_column": "NE SIBNR + ME % Ult",
    },
}

RESERVING_KPI_CHARTS = {
    "gibnr": {
        "label": "GIBNR % of Ultimate Claims",
        "amount_label": "GIBNR amount",
        "amount_key": "gibnr_amount_column",
        "amount_metric_column": "gibnr_amount",
        "metric_column": "gibnr_ratio",
        "line_color": "#d97706",
        "heading": "GIBNR % of Ultimate Claims Trend",
    },
    "sibnr_me": {
        "label": "SIBNR + ME % of Ultimate Claims",
        "amount_label": "SIBNR + ME amount",
        "amount_key": "sibnr_me_amount_column",
        "amount_metric_column": "sibnr_me_amount",
        "metric_column": "sibnr_me_ratio",
        "line_color": "#0f766e",
        "heading": "SIBNR + ME % of Ultimate Claims Trend",
    },
}


def render_reserving_kpi_page():
    """Render the dedicated reserving KPI trend and diagnostic page."""
    import streamlit as st

    from risk_code import _apply_page_style

    _apply_page_style()
    st.title("Reserving KPI Analysis")
    st.caption(
        "Analyse GIBNR and SIBNR + Major Event as a percentage of Ultimate "
        "Claims across underwriting periods and reserving segments."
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
    segment_options = reserving_segment_options(prepared_df)
    selected_segment = st.sidebar.selectbox(
        "Reserving segment",
        options=[ALL_RESERVING_SEGMENTS, *segment_options],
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
    selection_errors = validate_reserving_kpi_data(
        selected_scope_df, selected_ulr_view
    )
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
    cards = st.columns(5)
    cards[0].metric("Latest underwriting period", latest_metrics[PERIOD_DISPLAY_COLUMN])
    cards[1].metric("Selected Ultimate Claims", format_currency(latest_metrics["ultimate"]))
    cards[2].metric("Selected ULR", format_percent(latest_metrics["ulr"]))
    cards[3].metric(
        "GIBNR % of Ultimate Claims", format_percent(latest_metrics["gibnr_ratio"])
    )
    cards[4].metric(
        "SIBNR + ME % of Ultimate Claims",
        format_percent(latest_metrics["sibnr_me_ratio"]),
    )

    st.subheader("Reserving KPI Detail")
    detail_df = build_reserving_kpi_detail_table(selected_scope_df, view_config)
    render_reserving_kpi_detail_table(detail_df)

    for kpi_key in ("gibnr", "sibnr_me"):
        st.subheader(RESERVING_KPI_CHARTS[kpi_key]["heading"])
        trend_figure = plot_reserving_kpi_trend(
            period_metrics, selected_ulr_view, kpi_key
        )
        st.plotly_chart(trend_figure, use_container_width=True, theme=None)

    with st.expander("How these KPIs are calculated"):
        st.markdown(
            """
            - **GIBNR:** IBNER + IBNYR.
            - **SIBNR + ME:** SIBNER + GIBNER.
            - **ULR:** Ultimate Claims / Premium.
            - **GIBNR % Ultimate:** GIBNR / Ultimate Claims.
            - **SIBNR + ME % Ultimate:** SIBNR + ME / Ultimate Claims.

            Major Event rows are not separately added under this grouping. The upstream
            Dataiku dataset already calculates these fields. A higher GIBNR % of Ultimate
            may indicate greater reliance on general reserves and potentially weaker case
            reserves, but it should be interpreted alongside segment and underwriting-period
            context.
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
    """Prepare expected columns, numeric values, and sortable underwriting periods.

    This is the only function that normalises live dataset column spelling. Expected
    business names (including spaces and '+') are retained after preparation.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    prepared = df.copy()
    prepared = _canonicalise_expected_columns(prepared)
    numeric_columns = _expected_numeric_columns()
    for column in numeric_columns:
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    if UNDERWRITING_PERIOD_COLUMN in prepared.columns:
        period_info = prepared[UNDERWRITING_PERIOD_COLUMN].map(_underwriting_period_info)
        prepared[PERIOD_SORT_COLUMN] = period_info.map(lambda value: value[0])
        prepared[PERIOD_DISPLAY_COLUMN] = period_info.map(lambda value: value[1])
    return prepared


def validate_reserving_kpi_data(df, selected_ulr_view=None):
    """Return actionable validation messages for dimensions and a selected ULR view."""
    if df is None or df.empty:
        return ["No rows are available for the selected scope."]

    errors = []
    missing_dimensions = [column for column in DIMENSION_COLUMNS if column not in df.columns]
    if missing_dimensions:
        errors.append("Missing required dimension column(s): " + ", ".join(missing_dimensions) + ".")
    elif PERIOD_SORT_COLUMN not in df.columns or df[PERIOD_SORT_COLUMN].isna().all():
        errors.append("UNDERWRITING_PERIOD cannot be sorted.")

    if selected_ulr_view is None:
        return errors

    view_config = RESERVING_ULR_VIEW_OPTIONS[selected_ulr_view]
    required_columns = [
        view_config["premium_column"],
        view_config["ultimate_column"],
        view_config["gibnr_amount_column"],
        view_config["sibnr_me_amount_column"],
    ]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        errors.append(
            f"{selected_ulr_view} is missing required amount column(s): "
            + ", ".join(missing_columns)
            + "."
        )
        return errors

    unusable_columns = [
        column for column in required_columns if pd.to_numeric(df[column], errors="coerce").notna().sum() == 0
    ]
    if unusable_columns:
        errors.append("No numeric values are available for: " + ", ".join(unusable_columns) + ".")
        return errors
    if pd.to_numeric(df[view_config["premium_column"]], errors="coerce").replace(0, np.nan).notna().sum() == 0:
        errors.append("Selected premium denominator is zero or unavailable for every row.")
    if pd.to_numeric(df[view_config["ultimate_column"]], errors="coerce").replace(0, np.nan).notna().sum() == 0:
        errors.append("Selected Ultimate Claims denominator is zero or unavailable for every row.")
    return errors


def reserving_segment_options(df):
    """Return clean, sorted non-null reserving segment labels."""
    if RESERVING_SEGMENT_COLUMN not in df.columns:
        return []
    values = df[RESERVING_SEGMENT_COLUMN].dropna().astype(str).str.strip()
    return sorted(value for value in values.unique().tolist() if value)


def filter_reserving_segment(df, selected_segment):
    """Apply the single-select reserving segment filter without altering other rows."""
    if (
        selected_segment in (None, ALL_RESERVING_SEGMENTS)
        or RESERVING_SEGMENT_COLUMN not in df.columns
    ):
        return df.copy()
    return df[
        df[RESERVING_SEGMENT_COLUMN].astype(str).str.strip() == str(selected_segment)
    ].copy()


def aggregate_period_metrics(df, view_config):
    """Aggregate amount columns by period and derive every ratio from those sums."""
    if df.empty:
        return pd.DataFrame()

    amount_columns = {
        "premium": view_config["premium_column"],
        "ultimate": view_config["ultimate_column"],
        "gibnr_amount": view_config["gibnr_amount_column"],
        "sibnr_me_amount": view_config["sibnr_me_amount_column"],
    }
    grouped = (
        df.groupby([PERIOD_SORT_COLUMN, PERIOD_DISPLAY_COLUMN], dropna=False)[
            list(amount_columns.values())
        ]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={column: metric for metric, column in amount_columns.items()})
    )
    # Do not average the optional precomputed ratio columns: this amount/denominator
    # calculation is also the safe fallback when a live dataset omits those columns.
    grouped["ulr"] = safe_ratio(grouped["ultimate"], grouped["premium"])
    grouped["gibnr_ratio"] = safe_ratio(grouped["gibnr_amount"], grouped["ultimate"])
    grouped["sibnr_me_ratio"] = safe_ratio(
        grouped["sibnr_me_amount"], grouped["ultimate"]
    )
    return grouped.sort_values(PERIOD_SORT_COLUMN, kind="stable").reset_index(drop=True)


def build_reserving_kpi_detail_table(df, view_config):
    """Build row-level values for the diagnostic table using calculated decimal ratios."""
    output = pd.DataFrame(
        {
            "Entity": df[ENTITY_COLUMN],
            "Reserving segment": df[RESERVING_SEGMENT_COLUMN],
            "Underwriting period": df[PERIOD_DISPLAY_COLUMN],
            "_period_sort": df[PERIOD_SORT_COLUMN],
            view_config["premium_column"]: df[view_config["premium_column"]],
            f"{view_config['prefix']} Ultimate Claims": df[view_config["ultimate_column"]],
            f"{view_config['prefix']} ULR": safe_ratio(
                df[view_config["ultimate_column"]], df[view_config["premium_column"]]
            ),
            f"{view_config['prefix']} GIBNR": df[view_config["gibnr_amount_column"]],
            f"{view_config['prefix']} GIBNR % Ultimate": safe_ratio(
                df[view_config["gibnr_amount_column"]], df[view_config["ultimate_column"]]
            ),
            f"{view_config['prefix']} SIBNR + ME": df[view_config["sibnr_me_amount_column"]],
            f"{view_config['prefix']} SIBNR + ME % Ultimate": safe_ratio(
                df[view_config["sibnr_me_amount_column"]], df[view_config["ultimate_column"]]
            ),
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


def style_reserving_kpi_detail_table(detail_df):
    """Apply currency and percentage presentation for testable dataframe output."""
    percentage_columns = [column for column in detail_df.columns if "% Ultimate" in column or column.endswith(" ULR")]
    amount_columns = [
        column
        for column in detail_df.columns
        if column not in {"Entity", "Reserving segment", "Underwriting period", *percentage_columns}
    ]
    formatters = {column: format_percent for column in percentage_columns}
    formatters.update({column: format_currency for column in amount_columns})
    return detail_df.style.format(formatters, na_rep="N/A")


def render_reserving_kpi_detail_table(detail_df):
    """Render a light HTML detail table consistent with the premium/acq page."""
    import streamlit as st

    st.markdown(_reserving_kpi_table_html(detail_df), unsafe_allow_html=True)


def _reserving_kpi_table_html(detail_df):
    display_df = _format_reserving_kpi_detail_display(detail_df)
    column_widths = _reserving_kpi_table_column_widths(display_df)
    header_html = "".join(
        "<th style='width:{width}px;min-width:{width}px;max-width:{width}px' "
        "title='{title}'>{label}</th>".format(
            width=column_widths[column],
            title=html.escape(str(column)),
            label=html.escape(str(column)),
        )
        for column in display_df.columns
    )
    rows_html = []
    for _, row in display_df.iterrows():
        row_cells = []
        for column in display_df.columns:
            value = row[column]
            align = "left" if column in {"Entity", "Reserving segment"} else "right"
            if column == "Underwriting period":
                align = "center"
            row_cells.append(
                "<td style='text-align:{align};' title='{title}'>{value}</td>".format(
                    align=align,
                    title=html.escape(str(value)),
                    value=html.escape(str(value)),
                )
            )
        rows_html.append("<tr>" + "".join(row_cells) + "</tr>")

    table_width = sum(column_widths.values())
    visible_rows = min(max(len(display_df), 2), 14)
    table_height = 46 + visible_rows * 32
    return (
        "<style>"
        ".reserving-kpi-table-scroll{{overflow:auto;max-height:{height}px;"
        "border:1px solid #d9e2ec;border-radius:6px;background:#ffffff;margin-bottom:1rem;}}"
        ".reserving-kpi-table{{border-collapse:collapse;min-width:{width}px;width:100%;"
        "font-size:0.82rem;color:#111827;}}"
        ".reserving-kpi-table th{{position:sticky;top:0;background:#f8fafc;color:#111827;"
        "border-bottom:1px solid #cbd5e1;padding:0.55rem 0.65rem;text-align:left;"
        "font-weight:700;white-space:nowrap;z-index:1;}}"
        ".reserving-kpi-table td{{border-bottom:1px solid #e5e7eb;padding:0.48rem 0.65rem;"
        "white-space:nowrap;background:#ffffff;}}"
        ".reserving-kpi-table tbody tr:nth-child(even) td{{background:#f9fafb;}}"
        ".reserving-kpi-table tbody tr:hover td{{background:#eff6ff;}}"
        "</style>"
        "<div class='reserving-kpi-table-scroll'>"
        "<table class='reserving-kpi-table'>"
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


def _format_reserving_kpi_detail_display(detail_df):
    display_df = detail_df.copy()
    percentage_columns = [
        column for column in display_df.columns if "% Ultimate" in column or column.endswith(" ULR")
    ]
    amount_columns = [
        column
        for column in display_df.columns
        if column not in {"Entity", "Reserving segment", "Underwriting period", *percentage_columns}
    ]
    for column in percentage_columns:
        display_df[column] = display_df[column].map(format_percent)
    for column in amount_columns:
        display_df[column] = display_df[column].map(format_currency)
    display_df = display_df.fillna("N/A")
    return display_df


def _reserving_kpi_table_column_widths(display_df):
    widths = {
        "Entity": 84,
        "Reserving segment": 210,
        "Underwriting period": 132,
    }
    for column in display_df.columns:
        widths.setdefault(column, 150 if "%" in column else 135)
    return widths


def plot_reserving_kpi_trend(period_metrics, selected_ulr_view, kpi_key):
    """Create one static percentage trend chart for the selected ULR view and KPI."""
    import plotly.graph_objects as go

    if kpi_key not in RESERVING_KPI_CHARTS:
        raise ValueError(f"Unknown reserving KPI chart: {kpi_key}")

    kpi_config = RESERVING_KPI_CHARTS[kpi_key]
    ratio_column = kpi_config["metric_column"]
    amount_column = kpi_config["amount_metric_column"]
    kpi_label = kpi_config["label"]
    view_config = RESERVING_ULR_VIEW_OPTIONS[selected_ulr_view]
    ulr_formula = _ulr_formula_label(view_config)
    kpi_formula = _kpi_formula_label(view_config, kpi_key)
    metrics = period_metrics.copy()
    ulr_customdata = np.column_stack(
        [
            metrics[PERIOD_DISPLAY_COLUMN],
            np.full(len(metrics), selected_ulr_view, dtype=object),
            metrics["ulr"],
            np.full(len(metrics), ulr_formula, dtype=object),
            metrics["ultimate"].map(format_hover_currency),
            metrics["premium"].map(format_hover_currency),
        ]
    )
    kpi_customdata = np.column_stack(
        [
            metrics[PERIOD_DISPLAY_COLUMN],
            np.full(len(metrics), kpi_label, dtype=object),
            metrics[ratio_column],
            np.full(len(metrics), kpi_formula, dtype=object),
            metrics[amount_column].map(format_hover_currency),
            metrics["ultimate"].map(format_hover_currency),
        ]
    )
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=metrics[PERIOD_DISPLAY_COLUMN],
            y=metrics["ulr"],
            name=selected_ulr_view,
            mode="lines+markers",
            line=dict(color="#1f4e79", width=3),
            marker=dict(size=7),
            customdata=ulr_customdata,
            hovertemplate=(
                "<b>Underwriting period:</b> %{customdata[0]}<br>"
                "<b>Metric:</b> %{customdata[1]}<br>"
                "<b>Value:</b> %{y:.1%}<br>"
                "<b>Formula:</b> %{customdata[3]}<br>"
                "<b>Ultimate Claims:</b> %{customdata[4]}<br>"
                "<b>Premium:</b> %{customdata[5]}<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=metrics[PERIOD_DISPLAY_COLUMN],
            y=metrics[ratio_column],
            name=kpi_label,
            mode="lines+markers",
            line=dict(color=kpi_config["line_color"], width=3, dash="dash"),
            marker=dict(size=8, symbol="diamond"),
            customdata=kpi_customdata,
            hovertemplate=(
                "<b>Underwriting period:</b> %{customdata[0]}<br>"
                "<b>Metric:</b> %{customdata[1]}<br>"
                "<b>Value:</b> %{y:.1%}<br>"
                "<b>Formula:</b> %{customdata[3]}<br>"
                f"<b>{kpi_config['amount_label']}:</b> %{{customdata[4]}}<br>"
                "<b>Ultimate Claims:</b> %{customdata[5]}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=f"{kpi_label} vs {selected_ulr_view}",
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
            bgcolor="rgba(255,255,255,0.9)",
        ),
        margin=dict(l=70, r=25, t=85, b=70),
        font=dict(color="#111827", size=13),
        title_font=dict(color="#111827", size=18),
    )
    figure.update_xaxes(
        title=dict(text="Underwriting period", font=dict(color="#111827", size=13)),
        tickfont=dict(color="#111827", size=12),
        showgrid=False,
        linecolor="#94a3b8",
        tickcolor="#94a3b8",
        zerolinecolor="#94a3b8",
    )
    # 'tozero' includes zero while retaining negative values where they occur.
    figure.update_yaxes(
        title=dict(text="Percentage", font=dict(color="#111827", size=13)),
        tickfont=dict(color="#111827", size=12),
        tickformat=".0%",
        rangemode="tozero",
        showgrid=True,
        gridcolor="#dbe3ec",
        linecolor="#94a3b8",
        tickcolor="#94a3b8",
        zeroline=True,
        zerolinecolor="#6b7280",
    )
    return figure


def safe_ratio(numerator, denominator):
    """Return a decimal ratio, preserving missing/zero-denominator cases as NaN."""
    numerator_series = pd.to_numeric(numerator, errors="coerce")
    denominator_series = pd.to_numeric(denominator, errors="coerce")
    return numerator_series.divide(denominator_series.where(denominator_series != 0))


def format_currency(value):
    """Use the application's established compact currency display convention."""
    if value is None or pd.isna(value):
        return "N/A"
    value = float(value)
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}bn"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.0f}m"
    return f"${value:,.0f}"


def format_hover_currency(value):
    """Format chart hover money with one decimal in compact large-value units."""
    if value is None or pd.isna(value):
        return "N/A"
    value = float(value)
    sign = "-" if value < 0 else ""
    abs_value = abs(value)
    if abs_value >= 1_000_000_000:
        return f"{sign}${abs_value / 1_000_000_000:.1f}bn"
    if abs_value >= 1_000_000:
        return f"{sign}${abs_value / 1_000_000:.1f}m"
    return f"{sign}${abs_value:,.0f}"


def format_percent(value):
    """Format an internal decimal ratio once; 0.25 is displayed as 25.0%."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.1f}%"


def _ulr_formula_label(view_config):
    return f"{view_config['prefix']} Ultimate / {view_config['premium_column']}"


def _kpi_formula_label(view_config, kpi_key):
    component_label = "GIBNR" if kpi_key == "gibnr" else "SIBNR + ME"
    return f"{view_config['prefix']} {component_label} / {view_config['prefix']} Ultimate"


def _canonicalise_expected_columns(df):
    expected_columns = set(DIMENSION_COLUMNS) | _expected_numeric_columns()
    normalized_expected = {_normalise_column_name(column): column for column in expected_columns}
    rename_map = {}
    for column in df.columns:
        canonical_name = normalized_expected.get(_normalise_column_name(column))
        if canonical_name and column != canonical_name and canonical_name not in df.columns:
            rename_map[column] = canonical_name
    return df.rename(columns=rename_map)


def _expected_numeric_columns():
    columns = set()
    for config in RESERVING_ULR_VIEW_OPTIONS.values():
        columns.update(config.values())
    return columns


def _normalise_column_name(column):
    return re.sub(r"\s+", " ", str(column).strip()).upper()


def _underwriting_period_info(value):
    """Return sortable and clean display forms without applying monthly-period parsing."""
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
