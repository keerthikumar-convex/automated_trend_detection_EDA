try:
    import dataiku
except Exception:
    dataiku = None

import numpy as np
import pandas as pd
# Plotly is expected in the Dataiku Streamlit environment used by this dashboard.
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ACQ_COST_PORTFOLIO_DATASET = "ACQ_COST_PORTFOLIO_BY_PERIOD"
ACQ_COST_ULR_PORTFOLIO_DATASET = "ACQ_COST_ULR_PORTFOLIO_BY_PERIOD"
ACQ_COST_BY_PLACING_BASIS_DATASET = "ACQ_COST_BY_PLACING_BASIS_PERIOD"
ACQ_COST_BY_BROKER_PLACING_BASIS_DATASET = "ACQ_COST_BY_BROKER_PLACING_BASIS_PERIOD"
ACQ_COST_BY_BROKER_DATASET = "ACQ_COST_BY_BROKER_PERIOD"
ACQ_COST_BY_COUNTRY_DATASET = "ACQ_COST_BY_COUNTRY_PERIOD"
ACQ_COST_BY_RISK_CODE_DATASET = "ACQ_COST_BY_RISK_CODE_PERIOD"
PLACING_BASIS_LR_DATASET = "PLACING_BASIS_PREMIUM_LR_ANALYSIS"
RISK_CODE_ULR_DATASET = "RISK_CODE_ULR_DIAGNOSTIC_SUMMARY"
SEGMENT_RISK_CODE_ULR_DATASET = "RESERVING_SEGMENT_RISK_CODE_ULR_DIAGNOSTIC_SUMMARY"

DATASET_NAMES = [
    ACQ_COST_PORTFOLIO_DATASET,
    ACQ_COST_ULR_PORTFOLIO_DATASET,
    ACQ_COST_BY_PLACING_BASIS_DATASET,
    ACQ_COST_BY_BROKER_PLACING_BASIS_DATASET,
    ACQ_COST_BY_BROKER_DATASET,
    ACQ_COST_BY_COUNTRY_DATASET,
    ACQ_COST_BY_RISK_CODE_DATASET,
    PLACING_BASIS_LR_DATASET,
    RISK_CODE_ULR_DATASET,
    SEGMENT_RISK_CODE_ULR_DATASET,
]

PERIOD_COLUMN = "ACCOUNTING_PERIOD"
PERIOD_DATE_COLUMN = "ACCOUNTING_PERIOD_DATE"
PERIOD_LABEL_COLUMN = "ACCOUNTING_PERIOD_LABEL"
BROKER_GROUP_COLUMN = "BROKER_GROUP"
PLACING_BASIS_COLUMN = "PLACING_BASIS_INRISK"
RISK_CODE_COLUMN = "FINAL_RISK_CODE"
RESERVING_SEGMENT_COLUMN = "RESERVING_SEGMENT"
COUNTRY_COLUMN = "ASSURED_COUNTRY"

WEIGHTED_GW_ULR = "WEIGHTED_GW_ULR"
WEIGHTED_GE_ULR = "WEIGHTED_GE_ULR"
WEIGHTED_NW_ULR = "WEIGHTED_NW_ULR"
WEIGHTED_NE_ULR = "WEIGHTED_NE_ULR"
ULR_COLUMNS = [WEIGHTED_GW_ULR, WEIGHTED_GE_ULR, WEIGHTED_NW_ULR, WEIGHTED_NE_ULR]

GROSS_ACQ_COST_SPEND = "GROSS_ACQ_COST_SPEND"
ACQ_COST_RATIO = "ACQ_COST_RATIO"

GROSS_WRITTEN_PREMIUM = "GROSS_WRITTEN_PREMIUM"
TOTAL_PREMIUM = "TOTAL_PREMIUM"
WEIGHTED_GWP = "WEIGHTED_GWP"

ULR_LABELS = {
    WEIGHTED_GW_ULR: "Gross Written ULR",
    WEIGHTED_GE_ULR: "Gross Earned ULR",
    WEIGHTED_NW_ULR: "Net Written ULR",
    WEIGHTED_NE_ULR: "Net Earned ULR",
}

ULR_ALIAS_COLUMNS = {
    WEIGHTED_GW_ULR: ["GW_ULR_WEIGHTED"],
    WEIGHTED_GE_ULR: ["GE_ULR_WEIGHTED"],
    WEIGHTED_NW_ULR: ["NW_ULR_WEIGHTED"],
    WEIGHTED_NE_ULR: ["NE_ULR_WEIGHTED"],
}

MATERIAL_PREMIUM_SHARE = 0.01
HIGH_ACQ_COST_RATIO = 0.25
HIGH_ULR = 0.70
RISK_CODE_SEGMENT_MIN_WEIGHTED_GWP = 25_000_000
RISK_CODE_SEGMENT_TOP_GWP_FALLBACK = 30
RISK_CODE_SEGMENT_LABEL_COUNT = 12
TOP_RISK_CODES = 15
TOP_SEGMENTS = 10

INVALID_RISK_CODES = {"", "NAN", "NONE", "NULL", "UNKNOWN"}
UNMAPPED_RISK_CODES = {"UNMAPPED", "NO RISK CODE", "NO CODE", "NOT AVAILABLE"}
ALL_RESERVING_SEGMENTS = "All reserving segments"

CHART_TEMPLATE = "plotly_white"
PAGE_TEXT_COLOR = "#111827"
PLOT_BACKGROUND = "#f8fafc"
PAPER_BACKGROUND = "white"
GRID_COLOR = "#e5e7eb"


def load_dataset_safe(dataset_name):
    """Load a Dataiku dataset, uppercase columns, and return (df, warning_message)."""
    if dataiku is None:
        return pd.DataFrame(), "The dataiku package is not available in this environment."

    try:
        df = dataiku.Dataset(dataset_name).get_dataframe()
    except Exception as exc:
        return pd.DataFrame(), f"Unable to load dataset '{dataset_name}': {exc}"

    if df is None:
        return pd.DataFrame(), f"Dataset '{dataset_name}' returned no dataframe."

    df = df.copy()
    df.columns = [str(col).strip().upper() for col in df.columns]
    return df, None


def prepare_period_columns(df):
    """Create standard string, datetime, and display-label accounting period columns."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    prepared = df.copy()
    if PERIOD_COLUMN not in prepared.columns:
        return prepared

    period = prepared[PERIOD_COLUMN].astype("string").str.strip()
    period = period.str.replace(r"\.0$", "", regex=True)
    period = period.str.extract(r"(\d{6})", expand=False).fillna(period)

    prepared[PERIOD_COLUMN] = period
    prepared[PERIOD_DATE_COLUMN] = pd.to_datetime(period, format="%Y%m", errors="coerce")
    prepared[PERIOD_LABEL_COLUMN] = prepared[PERIOD_DATE_COLUMN].dt.strftime("%b %Y")
    missing_label = prepared[PERIOD_LABEL_COLUMN].isna()
    prepared.loc[missing_label, PERIOD_LABEL_COLUMN] = prepared.loc[missing_label, PERIOD_COLUMN]
    return prepared


def normalise_ratio_series(series):
    """Convert percent-looking values to decimal ratios and keep decimals as-is."""
    values = pd.to_numeric(series, errors="coerce")
    non_null = values.replace([np.inf, -np.inf], np.nan).dropna()
    if non_null.empty:
        return values
    if non_null.abs().max() > 3:
        return values / 100.0
    return values


def normalise_ratio_columns(df):
    """Normalise ratio and ULR value columns without touching ULR row-count columns."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    normalised = df.copy()
    for col in normalised.columns:
        col_upper = str(col).upper()
        is_ratio = "RATIO" in col_upper
        is_ulr_value = col_upper.endswith("ULR") or col_upper.endswith("ULR_WEIGHTED")
        is_count = col_upper.endswith("ROW_COUNT") or col_upper.endswith("_COUNT")
        if (is_ratio or is_ulr_value) and not is_count:
            normalised[col] = normalise_ratio_series(normalised[col])

    return normalised


def money_format(value):
    if value is None or pd.isna(value):
        return "n/a"

    value = float(value)
    sign = "-" if value < 0 else ""
    abs_value = abs(value)

    if abs_value >= 1_000_000_000:
        return f"{sign}${abs_value / 1_000_000_000:.2f}bn"
    if abs_value >= 1_000_000:
        return f"{sign}${abs_value / 1_000_000:.2f}m"
    if abs_value >= 1_000:
        return f"{sign}${abs_value / 1_000:.2f}k"
    return f"{sign}${abs_value:,.0f}"


def pct_format(value):
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def weighted_average(df, value_col, weight_col):
    if df is None or df.empty or value_col not in df.columns or weight_col not in df.columns:
        return np.nan

    values = pd.to_numeric(df[value_col], errors="coerce")
    weights = pd.to_numeric(df[weight_col], errors="coerce")
    valid = values.notna() & weights.notna() & (weights != 0)
    if not valid.any():
        return np.nan

    denominator = weights[valid].sum()
    if denominator == 0 or pd.isna(denominator):
        return np.nan
    return float((values[valid] * weights[valid]).sum() / denominator)


def latest_period(df):
    if df is None or df.empty or PERIOD_DATE_COLUMN not in df.columns:
        return None

    period_dates = df[PERIOD_DATE_COLUMN].dropna()
    if period_dates.empty:
        return None
    return period_dates.max()


def filter_latest_period(df, period):
    if df is None or df.empty or period is None or PERIOD_DATE_COLUMN not in df.columns:
        return pd.DataFrame()
    return df[df[PERIOD_DATE_COLUMN] == period].copy()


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


def _apply_light_chart_style(fig, height=650, margin=None, legend_orientation="h"):
    margin = margin or dict(l=80, r=80, t=95, b=95)
    fig.update_layout(
        template=CHART_TEMPLATE,
        autosize=True,
        height=height,
        font=dict(color=PAGE_TEXT_COLOR, size=13),
        plot_bgcolor=PLOT_BACKGROUND,
        paper_bgcolor=PAPER_BACKGROUND,
        margin=margin,
        legend=dict(
            orientation=legend_orientation,
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=13, color=PAGE_TEXT_COLOR),
            bgcolor="rgba(255,255,255,0.85)",
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        tickfont=dict(size=13, color=PAGE_TEXT_COLOR),
        title_font=dict(size=15, color=PAGE_TEXT_COLOR),
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        tickfont=dict(size=13, color=PAGE_TEXT_COLOR),
        title_font=dict(size=15, color=PAGE_TEXT_COLOR),
        zeroline=False,
    )
    return fig


def plot_portfolio_health_trend(acq_ulr_df, selected_ulr_col, trend_view="Absolute values"):
    required = [PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN, TOTAL_PREMIUM, GROSS_ACQ_COST_SPEND, ACQ_COST_RATIO]
    if acq_ulr_df is None or acq_ulr_df.empty or not _has_columns(acq_ulr_df, required):
        return None
    if selected_ulr_col not in acq_ulr_df.columns:
        return None

    chart_df = acq_ulr_df.sort_values(PERIOD_DATE_COLUMN).copy()
    chart_df[TOTAL_PREMIUM] = pd.to_numeric(chart_df[TOTAL_PREMIUM], errors="coerce")
    chart_df[GROSS_ACQ_COST_SPEND] = pd.to_numeric(chart_df[GROSS_ACQ_COST_SPEND], errors="coerce")
    chart_df[ACQ_COST_RATIO] = pd.to_numeric(chart_df[ACQ_COST_RATIO], errors="coerce")
    chart_df[selected_ulr_col] = pd.to_numeric(chart_df[selected_ulr_col], errors="coerce")

    if trend_view == "Indexed movement":
        return _plot_portfolio_health_indexed(chart_df, selected_ulr_col)
    return _plot_portfolio_health_absolute(chart_df, selected_ulr_col)


def _plot_portfolio_health_absolute(chart_df, selected_ulr_col):
    customdata = np.stack(
        [
            chart_df[PERIOD_LABEL_COLUMN],
            chart_df[GROSS_ACQ_COST_SPEND],
            chart_df[ACQ_COST_RATIO],
            chart_df[selected_ulr_col],
            chart_df[TOTAL_PREMIUM],
        ],
        axis=-1,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=chart_df[PERIOD_DATE_COLUMN],
            y=chart_df[TOTAL_PREMIUM],
            name="Total premium",
            text=[money_format(value) for value in chart_df[TOTAL_PREMIUM]],
            textposition="auto",
            textfont=dict(size=12, color=PAGE_TEXT_COLOR),
            marker=dict(opacity=0.76),
            customdata=customdata,
            hovertemplate=(
                "Period=%{customdata[0]}<br>"
                "Premium=%{customdata[4]:$,.0f}<br>"
                "Acq-cost spend=%{customdata[1]:$,.0f}<br>"
                "Acq-cost ratio=%{customdata[2]:.1%}<br>"
                f"{ULR_LABELS.get(selected_ulr_col, selected_ulr_col)}=%{{customdata[3]:.1%}}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df[PERIOD_DATE_COLUMN],
            y=chart_df[ACQ_COST_RATIO],
            name="Acquisition-cost ratio",
            mode="lines+markers",
            yaxis="y2",
            customdata=customdata,
            hovertemplate=(
                "Period=%{customdata[0]}<br>"
                "Premium=%{customdata[4]:$,.0f}<br>"
                "Acq-cost spend=%{customdata[1]:$,.0f}<br>"
                "Acq-cost ratio=%{customdata[2]:.1%}<br>"
                f"{ULR_LABELS.get(selected_ulr_col, selected_ulr_col)}=%{{customdata[3]:.1%}}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df[PERIOD_DATE_COLUMN],
            y=chart_df[selected_ulr_col],
            name=ULR_LABELS.get(selected_ulr_col, selected_ulr_col),
            mode="lines+markers",
            yaxis="y3",
            customdata=customdata,
            hovertemplate=(
                "Period=%{customdata[0]}<br>"
                "Premium=%{customdata[4]:$,.0f}<br>"
                "Acq-cost spend=%{customdata[1]:$,.0f}<br>"
                "Acq-cost ratio=%{customdata[2]:.1%}<br>"
                f"{ULR_LABELS.get(selected_ulr_col, selected_ulr_col)}=%{{customdata[3]:.1%}}"
                "<extra></extra>"
            ),
        )
    )
    _apply_light_chart_style(fig, height=620, margin=dict(l=95, r=105, t=95, b=95))
    fig.update_layout(
        title="Portfolio Health Trend - Absolute Values",
        xaxis_title="Accounting period",
        yaxis=dict(
            title="",
            range=[0, chart_df[TOTAL_PREMIUM].max() * 1.15],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            visible=False,
        ),
        yaxis2=dict(
            title="Acquisition-cost ratio",
            overlaying="y",
            side="left",
            range=_padded_numeric_range(chart_df[ACQ_COST_RATIO]),
            tickformat=".0%",
            tickfont=dict(size=13, color=PAGE_TEXT_COLOR),
            title_font=dict(size=15, color=PAGE_TEXT_COLOR),
            showgrid=True,
            gridcolor=GRID_COLOR,
            zeroline=False,
        ),
        yaxis3=dict(
            title=ULR_LABELS.get(selected_ulr_col, selected_ulr_col),
            overlaying="y",
            side="right",
            range=_padded_numeric_range(chart_df[selected_ulr_col]),
            tickformat=".0%",
            tickfont=dict(size=13, color=PAGE_TEXT_COLOR),
            title_font=dict(size=15, color=PAGE_TEXT_COLOR),
            showgrid=False,
            zeroline=False,
        ),
        bargap=0.25,
    )
    return fig


def _plot_portfolio_health_indexed(chart_df, selected_ulr_col):
    indexed_df = chart_df.copy()
    indexed_df["ACQ_COST_RATIO_INDEX"] = _index_series_from_first_valid(indexed_df[ACQ_COST_RATIO])
    indexed_df["ULR_INDEX"] = _index_series_from_first_valid(indexed_df[selected_ulr_col])

    customdata = np.stack(
        [
            indexed_df[PERIOD_LABEL_COLUMN],
            indexed_df[ACQ_COST_RATIO],
            indexed_df[selected_ulr_col],
            indexed_df["ACQ_COST_RATIO_INDEX"],
            indexed_df["ULR_INDEX"],
        ],
        axis=-1,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=indexed_df[PERIOD_DATE_COLUMN],
            y=indexed_df["ACQ_COST_RATIO_INDEX"],
            name="Acquisition-cost ratio index",
            mode="lines+markers",
            yaxis="y2",
            customdata=customdata,
            hovertemplate=(
                "Period=%{customdata[0]}<br>"
                "Original acq-cost ratio=%{customdata[1]:.1%}<br>"
                f"Original {ULR_LABELS.get(selected_ulr_col, selected_ulr_col)}=%{{customdata[2]:.1%}}<br>"
                "Acq-cost ratio index=%{customdata[3]:.1f}<br>"
                "ULR index=%{customdata[4]:.1f}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=indexed_df[PERIOD_DATE_COLUMN],
            y=indexed_df["ULR_INDEX"],
            name=f"{ULR_LABELS.get(selected_ulr_col, selected_ulr_col)} index",
            mode="lines+markers",
            yaxis="y2",
            customdata=customdata,
            hovertemplate=(
                "Period=%{customdata[0]}<br>"
                "Original acq-cost ratio=%{customdata[1]:.1%}<br>"
                f"Original {ULR_LABELS.get(selected_ulr_col, selected_ulr_col)}=%{{customdata[2]:.1%}}<br>"
                "Acq-cost ratio index=%{customdata[3]:.1f}<br>"
                "ULR index=%{customdata[4]:.1f}<extra></extra>"
            ),
        )
    )
    _apply_light_chart_style(fig, height=470, margin=dict(l=90, r=80, t=85, b=85))
    fig.update_layout(
        title="Indexed Movement from First Period",
        xaxis_title="Accounting period",
        yaxis=dict(
            title="Index (first available period = 100)",
            range=_padded_numeric_range(
                pd.concat([indexed_df["ACQ_COST_RATIO_INDEX"], indexed_df["ULR_INDEX"]]),
                floor=0,
            ),
        ),
    )
    return fig


def _index_series_from_first_valid(series):
    values = pd.to_numeric(series, errors="coerce")
    valid = values.replace([np.inf, -np.inf], np.nan).dropna()
    if valid.empty or valid.iloc[0] == 0:
        return pd.Series(np.nan, index=series.index)
    return values / valid.iloc[0] * 100


def _padded_numeric_range(series, floor=None):
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return None
    min_value = float(values.min())
    max_value = float(values.max())
    if min_value == max_value:
        padding = abs(min_value) * 0.1 if min_value else 0.05
    else:
        padding = (max_value - min_value) * 0.25
    lower = min_value - padding
    upper = max_value + padding
    if floor is not None:
        lower = max(lower, floor)
    return [lower, upper]


def plot_placing_basis_decision_matrix(acq_placing_df, placing_lr_df, selected_period, selected_ulr_col):
    if placing_lr_df is None or placing_lr_df.empty:
        st.warning(
            f"{PLACING_BASIS_LR_DATASET} is unavailable. Showing acquisition-cost visuals only; "
            "placing-basis ULR decision matrix is skipped."
        )
        return None

    if acq_placing_df is None or acq_placing_df.empty:
        return None

    acq_period = filter_latest_period(acq_placing_df, selected_period)
    lr_period = filter_latest_period(placing_lr_df, selected_period)
    if acq_period.empty or lr_period.empty:
        return None

    placing_col = _first_existing_column(acq_placing_df, [PLACING_BASIS_COLUMN, "PLACING_BASIS", "PLACING_BASIS_GROUP"])
    lr_placing_col = _first_existing_column(placing_lr_df, [PLACING_BASIS_COLUMN, "PLACING_BASIS", "PLACING_BASIS_GROUP"])
    if not placing_col or not lr_placing_col or selected_ulr_col not in placing_lr_df.columns:
        return None

    selected_frame = _placing_basis_decision_matrix_frame(
        acq_period,
        lr_period,
        placing_col,
        lr_placing_col,
        selected_ulr_col,
    )
    if selected_frame.empty:
        return None

    matrix_frames = []
    for period, label in _period_options(acq_placing_df, placing_lr_df):
        acq_frame = filter_latest_period(acq_placing_df, period)
        lr_frame = filter_latest_period(placing_lr_df, period)
        frame_df = _placing_basis_decision_matrix_frame(
            acq_frame,
            lr_frame,
            placing_col,
            lr_placing_col,
            selected_ulr_col,
        )
        if frame_df.empty:
            continue
        frame_df[PERIOD_DATE_COLUMN] = period
        frame_df[PERIOD_LABEL_COLUMN] = label
        matrix_frames.append(frame_df)

    if matrix_frames:
        matrix_df = pd.concat(matrix_frames, ignore_index=True)
    else:
        matrix_df = selected_frame.copy()
        matrix_df[PERIOD_DATE_COLUMN] = selected_period
        matrix_df[PERIOD_LABEL_COLUMN] = selected_period.strftime("%b %Y") if selected_period is not None else ""

    period_labels = [label for _, label in _period_options(acq_placing_df, placing_lr_df)]
    selected_label = selected_period.strftime("%b %Y") if selected_period is not None else ""
    selected_display_df = matrix_df[matrix_df[PERIOD_DATE_COLUMN] == selected_period]
    if selected_display_df.empty:
        selected_display_df = selected_frame
    portfolio_ratio = selected_display_df["acq_cost_spend"].sum() / selected_display_df["premium"].sum()

    animation_frame = PERIOD_LABEL_COLUMN if matrix_df[PERIOD_LABEL_COLUMN].nunique() > 1 else None
    acq_grouped = (
        matrix_df.groupby(PLACING_BASIS_COLUMN, dropna=False)["premium"]
        .sum()
        .sort_values(ascending=False)
        .head(12)
        .index
    )
    matrix_df = matrix_df[matrix_df[PLACING_BASIS_COLUMN].isin(acq_grouped)].copy()
    fig = px.scatter(
        matrix_df,
        x=selected_ulr_col,
        y=ACQ_COST_RATIO,
        size="premium",
        color="acq_cost_spend",
        text=PLACING_BASIS_COLUMN,
        animation_frame=animation_frame,
        category_orders={PERIOD_LABEL_COLUMN: period_labels},
        hover_data={
            PLACING_BASIS_COLUMN: True,
            "premium": ":$,.0f",
            "acq_cost_spend": ":$,.0f",
            ACQ_COST_RATIO: ":.1%",
            selected_ulr_col: ":.1%",
        },
        labels={
            selected_ulr_col: ULR_LABELS.get(selected_ulr_col, selected_ulr_col),
            ACQ_COST_RATIO: "Acquisition-cost ratio",
            "premium": "Premium",
            "acq_cost_spend": "Acq-cost spend",
            PLACING_BASIS_COLUMN: "Placing basis",
        },
        title=(
            "Placing Basis ULR vs Acquisition-Cost Decision Matrix"
            + (f" - {selected_label}" if selected_label else "")
        ),
    )
    fig.update_traces(textposition="top center", textfont=dict(size=12, color=PAGE_TEXT_COLOR))
    fig.add_vline(x=HIGH_ULR, line_dash="dash", annotation_text="70% ULR", annotation_position="top")
    fig.add_hline(
        y=portfolio_ratio,
        line_dash="dash",
        annotation_text="Portfolio acq-cost ratio",
        annotation_position="right",
    )
    fig.add_annotation(x=0.35, y=max(portfolio_ratio * 0.55, 0.01), text="Controlled", showarrow=False)
    fig.add_annotation(
        x=0.35,
        y=min(max(matrix_df[ACQ_COST_RATIO].max(), portfolio_ratio) * 0.95, 1),
        text="Commercial cost review",
        showarrow=False,
    )
    fig.add_annotation(x=0.88, y=max(portfolio_ratio * 0.55, 0.01), text="Underwriting review", showarrow=False)
    fig.add_annotation(
        x=0.88,
        y=min(max(matrix_df[ACQ_COST_RATIO].max(), portfolio_ratio) * 0.95, 1),
        text="Priority review",
        showarrow=False,
    )
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    _apply_light_chart_style(fig, height=720, margin=dict(l=90, r=90, t=105, b=110))
    return fig


def _placing_basis_decision_matrix_frame(acq_period, lr_period, placing_col, lr_placing_col, selected_ulr_col):
    if acq_period.empty or lr_period.empty:
        return pd.DataFrame()

    required = [placing_col, GROSS_WRITTEN_PREMIUM, GROSS_ACQ_COST_SPEND]
    if not _has_columns(acq_period, required):
        return pd.DataFrame()

    acq_grouped = (
        acq_period.groupby(placing_col, dropna=False)
        .agg(
            premium=(GROSS_WRITTEN_PREMIUM, "sum"),
            acq_cost_spend=(GROSS_ACQ_COST_SPEND, "sum"),
        )
        .reset_index()
        .rename(columns={placing_col: PLACING_BASIS_COLUMN})
    )
    acq_grouped[ACQ_COST_RATIO] = acq_grouped["acq_cost_spend"] / acq_grouped["premium"].replace({0: np.nan})

    lr_premium_col = _first_existing_column(lr_period, [TOTAL_PREMIUM, GROSS_WRITTEN_PREMIUM, WEIGHTED_GWP])
    if not lr_premium_col or selected_ulr_col not in lr_period.columns:
        return pd.DataFrame()

    lr_rows = []
    for placing_basis, frame in lr_period.groupby(lr_placing_col, dropna=False):
        lr_rows.append(
            {
                PLACING_BASIS_COLUMN: placing_basis,
                "lr_premium": pd.to_numeric(frame[lr_premium_col], errors="coerce").sum(),
                selected_ulr_col: weighted_average(frame, selected_ulr_col, lr_premium_col),
            }
        )
    lr_grouped = pd.DataFrame(lr_rows)

    matrix_df = acq_grouped.merge(lr_grouped, on=PLACING_BASIS_COLUMN, how="left")
    matrix_df = matrix_df.dropna(subset=[ACQ_COST_RATIO, selected_ulr_col, "premium"])
    return matrix_df[matrix_df["premium"] > 0].copy()


def plot_risk_code_segment_priority_matrix(
    segment_risk_df,
    risk_acq_df,
    portfolio_df,
    selected_period,
    selected_ulr_col,
    selected_segment,
    include_unmapped=False,
):
    if segment_risk_df is None or segment_risk_df.empty:
        st.warning("The risk-code/reserving-segment ULR diagnostic dataset is unavailable.")
        return None

    if risk_acq_df is None or risk_acq_df.empty:
        st.warning("Acquisition-cost by risk code is unavailable.")
        return None

    join_keys = [PERIOD_COLUMN, RISK_CODE_COLUMN, RESERVING_SEGMENT_COLUMN]
    segment_required = join_keys + [WEIGHTED_GWP, selected_ulr_col]
    acq_required = join_keys + ["WEIGHTED_ACQ_COST_SPEND", ACQ_COST_RATIO]
    if not _has_columns(segment_risk_df, segment_required):
        st.warning("The risk-code/reserving-segment ULR diagnostic dataset is unavailable.")
        return None
    if not _has_columns(risk_acq_df, acq_required):
        st.warning("Acquisition-cost by risk code is unavailable.")
        return None

    segment_period = filter_latest_period(segment_risk_df, selected_period)
    acq_period = filter_latest_period(risk_acq_df, selected_period)
    if segment_period.empty:
        st.warning("The risk-code/reserving-segment ULR diagnostic dataset is unavailable for the selected period.")
        return None
    if acq_period.empty:
        st.warning("Acquisition-cost by risk code is unavailable for the selected period.")
        return None

    segment_period = _filter_priority_matrix_segment(segment_period, selected_segment)
    acq_period = _filter_priority_matrix_segment(acq_period, selected_segment)
    if segment_period.empty or acq_period.empty:
        return None

    segment_period = _normalise_priority_matrix_keys(segment_period, include_unmapped)
    acq_period = _normalise_priority_matrix_keys(acq_period, include_unmapped)
    if segment_period.empty or acq_period.empty:
        return None

    segment_agg = _aggregate_segment_risk_priority_source(segment_period, selected_ulr_col)
    acq_agg = _aggregate_risk_acq_priority_source(acq_period)
    if segment_agg.empty or acq_agg.empty:
        return None

    matrix_df = segment_agg.merge(acq_agg, on=join_keys, how="inner")
    if matrix_df.empty:
        return None

    matrix_df[WEIGHTED_GWP] = pd.to_numeric(matrix_df[WEIGHTED_GWP], errors="coerce")
    matrix_df["WEIGHTED_ACQ_COST_SPEND"] = pd.to_numeric(matrix_df["WEIGHTED_ACQ_COST_SPEND"], errors="coerce")
    matrix_df[ACQ_COST_RATIO] = pd.to_numeric(matrix_df[ACQ_COST_RATIO], errors="coerce")
    matrix_df[selected_ulr_col] = pd.to_numeric(matrix_df[selected_ulr_col], errors="coerce")
    for col in ULR_COLUMNS:
        if col in matrix_df.columns:
            matrix_df[col] = pd.to_numeric(matrix_df[col], errors="coerce")
        else:
            matrix_df[col] = np.nan

    matrix_df = matrix_df[
        (matrix_df[WEIGHTED_GWP] > 0)
        & matrix_df[selected_ulr_col].notna()
        & matrix_df[ACQ_COST_RATIO].notna()
    ].copy()
    if matrix_df.empty:
        return None

    top_gwp_index = matrix_df[WEIGHTED_GWP].nlargest(RISK_CODE_SEGMENT_TOP_GWP_FALLBACK).index
    material_mask = matrix_df[WEIGHTED_GWP] >= RISK_CODE_SEGMENT_MIN_WEIGHTED_GWP
    matrix_df = matrix_df[material_mask | matrix_df.index.isin(top_gwp_index)].copy()
    if matrix_df.empty:
        return None

    portfolio_ratio = _portfolio_acq_cost_ratio(portfolio_df, selected_period)
    if pd.isna(portfolio_ratio):
        portfolio_ratio = weighted_average(matrix_df, ACQ_COST_RATIO, WEIGHTED_GWP)
    if pd.isna(portfolio_ratio):
        return None

    matrix_df[PERIOD_LABEL_COLUMN] = _selected_period_label(segment_period, selected_period)
    matrix_df["PRIORITY_CATEGORY"] = np.select(
        [
            (matrix_df[selected_ulr_col] >= HIGH_ULR) & (matrix_df[ACQ_COST_RATIO] > portfolio_ratio),
            (matrix_df[selected_ulr_col] >= HIGH_ULR) & (matrix_df[ACQ_COST_RATIO] <= portfolio_ratio),
            (matrix_df[selected_ulr_col] < HIGH_ULR) & (matrix_df[ACQ_COST_RATIO] > portfolio_ratio),
        ],
        ["Priority review", "Underwriting review", "Commercial cost review"],
        default="Controlled",
    )

    priority_order = {
        "Priority review": 1,
        "Underwriting review": 2,
        "Commercial cost review": 3,
        "Controlled": 4,
    }
    matrix_df["_PRIORITY_ORDER"] = matrix_df["PRIORITY_CATEGORY"].map(priority_order)
    matrix_df = matrix_df.sort_values(
        ["_PRIORITY_ORDER", WEIGHTED_GWP, selected_ulr_col, ACQ_COST_RATIO],
        ascending=[True, False, False, False],
    )
    label_index = matrix_df.head(RISK_CODE_SEGMENT_LABEL_COUNT).index
    matrix_df["BUBBLE_LABEL"] = ""
    matrix_df.loc[label_index, "BUBBLE_LABEL"] = (
        matrix_df.loc[label_index, RISK_CODE_COLUMN].astype(str)
        + " / "
        + matrix_df.loc[label_index, RESERVING_SEGMENT_COLUMN].astype(str)
    )
    summary = _risk_code_segment_priority_summary(matrix_df, selected_ulr_col)

    period_label = _selected_period_label(matrix_df, selected_period)
    title = "Risk Code x Reserving Segment Priority Matrix"
    if period_label:
        title += f" - {period_label}"

    fig = go.Figure()
    color_map = {
        "Priority review": "#b91c1c",
        "Underwriting review": "#d97706",
        "Commercial cost review": "#2563eb",
        "Controlled": "#047857",
    }
    category_order = ["Priority review", "Underwriting review", "Commercial cost review", "Controlled"]
    max_gwp = matrix_df[WEIGHTED_GWP].max()
    sizeref = 2.0 * max_gwp / (58.0**2) if pd.notna(max_gwp) and max_gwp > 0 else 1
    hover_cols = [
        PERIOD_LABEL_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        RISK_CODE_COLUMN,
        WEIGHTED_GWP,
        "WEIGHTED_ACQ_COST_SPEND",
        ACQ_COST_RATIO,
        WEIGHTED_GW_ULR,
        WEIGHTED_GE_ULR,
        WEIGHTED_NW_ULR,
        WEIGHTED_NE_ULR,
    ]

    for category in category_order:
        category_df = matrix_df[matrix_df["PRIORITY_CATEGORY"] == category]
        if category_df.empty:
            continue
        customdata = category_df[hover_cols].to_numpy()
        fig.add_trace(
            go.Scatter(
                x=category_df[selected_ulr_col],
                y=category_df[ACQ_COST_RATIO],
                mode="markers+text",
                name=category,
                text=category_df["BUBBLE_LABEL"],
                textposition="top center",
                textfont=dict(size=11, color=PAGE_TEXT_COLOR),
                marker=dict(
                    size=category_df[WEIGHTED_GWP],
                    sizemode="area",
                    sizeref=sizeref,
                    sizemin=8,
                    color=color_map[category],
                    opacity=0.72,
                    line=dict(width=1, color="white"),
                ),
                customdata=customdata,
                hovertemplate=(
                    "Accounting period=%{customdata[0]}<br>"
                    "Reserving segment=%{customdata[1]}<br>"
                    "Final risk code=%{customdata[2]}<br>"
                    "Weighted GWP=%{customdata[3]:$,.0f}<br>"
                    "Acq-cost spend=%{customdata[4]:$,.0f}<br>"
                    "Acq-cost ratio=%{customdata[5]:.1%}<br>"
                    "GW ULR=%{customdata[6]:.1%}<br>"
                    "GE ULR=%{customdata[7]:.1%}<br>"
                    "NW ULR=%{customdata[8]:.1%}<br>"
                    "NE ULR=%{customdata[9]:.1%}<extra></extra>"
                ),
            )
        )

    x_range = _padded_numeric_range(pd.concat([matrix_df[selected_ulr_col], pd.Series([HIGH_ULR])]), floor=0)
    y_range = _padded_numeric_range(pd.concat([matrix_df[ACQ_COST_RATIO], pd.Series([portfolio_ratio])]), floor=0)
    fig.add_vline(x=HIGH_ULR, line_dash="dash", annotation_text="70% ULR", annotation_position="top")
    fig.add_hline(
        y=portfolio_ratio,
        line_dash="dash",
        annotation_text="Portfolio acq-cost ratio",
        annotation_position="right",
    )
    _add_priority_matrix_quadrant_labels(fig, x_range, y_range, portfolio_ratio)

    fig.update_layout(
        title=title,
        xaxis_title=ULR_LABELS.get(selected_ulr_col, selected_ulr_col),
        yaxis_title="Acquisition-cost ratio",
        meta={"priority_matrix_summary": summary},
    )
    fig.update_xaxes(tickformat=".0%", range=x_range)
    fig.update_yaxes(tickformat=".0%", range=y_range)
    _apply_light_chart_style(fig, height=720, margin=dict(l=90, r=90, t=105, b=110))
    return fig


def _filter_priority_matrix_segment(df, selected_segment):
    if (
        df is None
        or df.empty
        or not selected_segment
        or selected_segment == ALL_RESERVING_SEGMENTS
        or RESERVING_SEGMENT_COLUMN not in df.columns
    ):
        return pd.DataFrame() if df is None else df.copy()

    segment_values = df[RESERVING_SEGMENT_COLUMN].astype("string").str.strip()
    return df[segment_values == str(selected_segment).strip()].copy()


def _normalise_priority_matrix_keys(df, include_unmapped):
    normalised = df.copy()
    normalised[RISK_CODE_COLUMN] = normalised[RISK_CODE_COLUMN].astype("string").str.strip().str.upper()
    normalised[RESERVING_SEGMENT_COLUMN] = normalised[RESERVING_SEGMENT_COLUMN].astype("string").str.strip()

    invalid_codes = INVALID_RISK_CODES.copy()
    if not include_unmapped:
        invalid_codes = invalid_codes | UNMAPPED_RISK_CODES
    normalised = normalised[~normalised[RISK_CODE_COLUMN].fillna("").isin(invalid_codes)].copy()
    normalised = normalised[normalised[RESERVING_SEGMENT_COLUMN].fillna("").ne("")]
    return normalised


def _aggregate_segment_risk_priority_source(segment_period, selected_ulr_col):
    group_cols = [PERIOD_COLUMN, RISK_CODE_COLUMN, RESERVING_SEGMENT_COLUMN]
    rows = []
    for group_values, frame in segment_period.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, group_values))
        row[WEIGHTED_GWP] = pd.to_numeric(frame[WEIGHTED_GWP], errors="coerce").sum()
        for col in ULR_COLUMNS:
            if col in frame.columns:
                row[col] = weighted_average(frame, col, WEIGHTED_GWP)
        if selected_ulr_col not in row:
            row[selected_ulr_col] = weighted_average(frame, selected_ulr_col, WEIGHTED_GWP)
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_risk_acq_priority_source(acq_period):
    group_cols = [PERIOD_COLUMN, RISK_CODE_COLUMN, RESERVING_SEGMENT_COLUMN]
    rows = []
    for group_values, frame in acq_period.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, group_values))
        row["WEIGHTED_ACQ_COST_SPEND"] = pd.to_numeric(frame["WEIGHTED_ACQ_COST_SPEND"], errors="coerce").sum()
        if WEIGHTED_GWP in frame.columns:
            row[ACQ_COST_RATIO] = weighted_average(frame, ACQ_COST_RATIO, WEIGHTED_GWP)
        else:
            row[ACQ_COST_RATIO] = weighted_average(frame, ACQ_COST_RATIO, "WEIGHTED_ACQ_COST_SPEND")
        if pd.isna(row[ACQ_COST_RATIO]):
            row[ACQ_COST_RATIO] = pd.to_numeric(frame[ACQ_COST_RATIO], errors="coerce").mean()
        rows.append(row)
    return pd.DataFrame(rows)


def _portfolio_acq_cost_ratio(portfolio_df, selected_period):
    period_df = filter_latest_period(portfolio_df, selected_period)
    if period_df.empty:
        return np.nan

    if ACQ_COST_RATIO in period_df.columns:
        premium_col = _first_existing_column(period_df, [TOTAL_PREMIUM, GROSS_WRITTEN_PREMIUM, WEIGHTED_GWP])
        if premium_col:
            return weighted_average(period_df, ACQ_COST_RATIO, premium_col)
        return pd.to_numeric(period_df[ACQ_COST_RATIO], errors="coerce").mean()

    premium = _sum_first_available(period_df, [TOTAL_PREMIUM, GROSS_WRITTEN_PREMIUM, WEIGHTED_GWP])
    spend = _sum_first_available(period_df, [GROSS_ACQ_COST_SPEND, "WEIGHTED_ACQ_COST_SPEND"])
    if premium and pd.notna(premium) and pd.notna(spend):
        return spend / premium
    return np.nan


def _selected_period_label(df, selected_period):
    if df is not None and not df.empty and PERIOD_LABEL_COLUMN in df.columns:
        labels = df[PERIOD_LABEL_COLUMN].dropna().astype(str).unique()
        if len(labels):
            return labels[0]
    if selected_period is not None and hasattr(selected_period, "strftime"):
        return selected_period.strftime("%b %Y")
    return ""


def _add_priority_matrix_quadrant_labels(fig, x_range, y_range, portfolio_ratio):
    if not x_range or not y_range or pd.isna(portfolio_ratio):
        return

    x_low = (x_range[0] + min(HIGH_ULR, x_range[1])) / 2
    x_high = (max(HIGH_ULR, x_range[0]) + x_range[1]) / 2
    y_low = (y_range[0] + min(portfolio_ratio, y_range[1])) / 2
    y_high = (max(portfolio_ratio, y_range[0]) + y_range[1]) / 2
    annotations = [
        (x_low, y_low, "Controlled"),
        (x_low, y_high, "Commercial cost review"),
        (x_high, y_low, "Underwriting review"),
        (x_high, y_high, "Priority review"),
    ]
    for x_value, y_value, label in annotations:
        fig.add_annotation(
            x=x_value,
            y=y_value,
            text=label,
            showarrow=False,
            font=dict(size=13, color=PAGE_TEXT_COLOR),
            bgcolor="rgba(255,255,255,0.72)",
            bordercolor="#d1d5db",
            borderwidth=1,
        )


def _risk_code_segment_priority_summary(matrix_df, selected_ulr_col):
    review_df = matrix_df[matrix_df["PRIORITY_CATEGORY"] != "Controlled"]
    controlled_df = matrix_df[matrix_df["PRIORITY_CATEGORY"] == "Controlled"]

    total_premium = pd.to_numeric(matrix_df[WEIGHTED_GWP], errors="coerce").sum()
    review_premium = pd.to_numeric(review_df[WEIGHTED_GWP], errors="coerce").sum()
    total_spend = pd.to_numeric(matrix_df["WEIGHTED_ACQ_COST_SPEND"], errors="coerce").sum()
    review_spend = pd.to_numeric(review_df["WEIGHTED_ACQ_COST_SPEND"], errors="coerce").sum()

    category_rows = []
    category_order = ["Priority review", "Underwriting review", "Commercial cost review", "Controlled"]
    for category in category_order:
        category_df = matrix_df[matrix_df["PRIORITY_CATEGORY"] == category]
        if category_df.empty:
            category_rows.append(
                {
                    "PRIORITY_CATEGORY": category,
                    "POCKETS": 0,
                    "RISK_CODES": 0,
                    "WEIGHTED_GWP": 0.0,
                    "WEIGHTED_ACQ_COST_SPEND": 0.0,
                    "ACQ_COST_RATIO": np.nan,
                    "ULR": np.nan,
                }
            )
            continue
        category_rows.append(
            {
                "PRIORITY_CATEGORY": category,
                "POCKETS": int(len(category_df)),
                "RISK_CODES": int(category_df[RISK_CODE_COLUMN].nunique()),
                "WEIGHTED_GWP": float(pd.to_numeric(category_df[WEIGHTED_GWP], errors="coerce").sum()),
                "WEIGHTED_ACQ_COST_SPEND": float(
                    pd.to_numeric(category_df["WEIGHTED_ACQ_COST_SPEND"], errors="coerce").sum()
                ),
                "ACQ_COST_RATIO": weighted_average(category_df, ACQ_COST_RATIO, WEIGHTED_GWP),
                "ULR": weighted_average(category_df, selected_ulr_col, WEIGHTED_GWP),
            }
        )

    return {
        "total_pockets": int(len(matrix_df)),
        "total_risk_codes": int(matrix_df[RISK_CODE_COLUMN].nunique()),
        "controlled_pockets": int(len(controlled_df)),
        "controlled_risk_codes": int(controlled_df[RISK_CODE_COLUMN].nunique()),
        "review_pockets": int(len(review_df)),
        "review_risk_codes": int(review_df[RISK_CODE_COLUMN].nunique()),
        "priority_review_pockets": int((matrix_df["PRIORITY_CATEGORY"] == "Priority review").sum()),
        "review_premium": float(review_premium),
        "review_premium_share": float(review_premium / total_premium) if total_premium else np.nan,
        "review_spend": float(review_spend),
        "review_spend_share": float(review_spend / total_spend) if total_spend else np.nan,
        "category_rows": category_rows,
    }


def _render_priority_matrix_summary(matrix_fig):
    if matrix_fig is None:
        return

    meta = getattr(getattr(matrix_fig, "layout", None), "meta", None)
    if not isinstance(meta, dict):
        return
    summary = meta.get("priority_matrix_summary")
    if not isinstance(summary, dict):
        return

    metric_cols = st.columns(5)
    metric_cols[0].metric("Pockets shown", f"{summary.get('total_pockets', 0):,}")
    metric_cols[1].metric("Risk codes shown", f"{summary.get('total_risk_codes', 0):,}")
    metric_cols[2].metric(
        "Controlled pockets",
        f"{summary.get('controlled_pockets', 0):,}",
        delta=f"{summary.get('controlled_risk_codes', 0):,} risk codes",
        delta_color="off",
    )
    metric_cols[3].metric(
        "Review pockets",
        f"{summary.get('review_pockets', 0):,}",
        delta=f"{summary.get('review_risk_codes', 0):,} risk codes",
        delta_color="off",
    )
    metric_cols[4].metric(
        "Review premium",
        money_format(summary.get("review_premium")),
        delta=f"{pct_format(summary.get('review_premium_share'))} of shown GWP",
        delta_color="off",
    )

    category_rows = summary.get("category_rows", [])
    if not category_rows:
        return

    display_df = pd.DataFrame(category_rows).rename(
        columns={
            "PRIORITY_CATEGORY": "Category",
            "POCKETS": "Pockets",
            "RISK_CODES": "Risk codes",
            "WEIGHTED_GWP": "Weighted GWP",
            "WEIGHTED_ACQ_COST_SPEND": "Acq-cost spend",
            "ACQ_COST_RATIO": "Avg acq-cost ratio",
            "ULR": "Avg selected ULR",
        }
    )
    display_df["Weighted GWP"] = display_df["Weighted GWP"].apply(money_format)
    display_df["Acq-cost spend"] = display_df["Acq-cost spend"].apply(money_format)
    display_df["Avg acq-cost ratio"] = display_df["Avg acq-cost ratio"].apply(pct_format)
    display_df["Avg selected ULR"] = display_df["Avg selected ULR"].apply(pct_format)
    st.dataframe(display_df, use_container_width=True, hide_index=True)


def plot_broker_placing_basis_heatmap(bp_df, selected_period, top_n=10):
    if bp_df is None or bp_df.empty:
        return None

    period_df = filter_latest_period(bp_df, selected_period)
    required = [BROKER_GROUP_COLUMN, PLACING_BASIS_COLUMN, GROSS_ACQ_COST_SPEND, GROSS_WRITTEN_PREMIUM]
    if period_df.empty or not _has_columns(period_df, required):
        return None

    period_df = period_df.copy()
    period_df[GROSS_ACQ_COST_SPEND] = pd.to_numeric(period_df[GROSS_ACQ_COST_SPEND], errors="coerce")
    period_df[GROSS_WRITTEN_PREMIUM] = pd.to_numeric(period_df[GROSS_WRITTEN_PREMIUM], errors="coerce")

    top_brokers = (
        period_df.groupby(BROKER_GROUP_COLUMN)[GROSS_ACQ_COST_SPEND]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    top_placing = (
        period_df.groupby(PLACING_BASIS_COLUMN)[GROSS_ACQ_COST_SPEND]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    heat_df = period_df[
        period_df[BROKER_GROUP_COLUMN].isin(top_brokers)
        & period_df[PLACING_BASIS_COLUMN].isin(top_placing)
    ].copy()
    if heat_df.empty:
        return None

    grouped = (
        heat_df.groupby([BROKER_GROUP_COLUMN, PLACING_BASIS_COLUMN], dropna=False)
        .agg(
            premium=(GROSS_WRITTEN_PREMIUM, "sum"),
            spend=(GROSS_ACQ_COST_SPEND, "sum"),
        )
        .reset_index()
    )
    grouped[ACQ_COST_RATIO] = grouped["spend"] / grouped["premium"].replace({0: np.nan})

    ratio_pivot = grouped.pivot(index=BROKER_GROUP_COLUMN, columns=PLACING_BASIS_COLUMN, values=ACQ_COST_RATIO)
    premium_pivot = grouped.pivot(index=BROKER_GROUP_COLUMN, columns=PLACING_BASIS_COLUMN, values="premium")
    spend_pivot = grouped.pivot(index=BROKER_GROUP_COLUMN, columns=PLACING_BASIS_COLUMN, values="spend")

    customdata = np.dstack(
        [
            premium_pivot.reindex_like(ratio_pivot).fillna(0).to_numpy(),
            spend_pivot.reindex_like(ratio_pivot).fillna(0).to_numpy(),
        ]
    )
    fig = go.Figure(
        data=go.Heatmap(
            z=ratio_pivot.to_numpy(),
            x=ratio_pivot.columns,
            y=ratio_pivot.index,
            customdata=customdata,
            colorbar=dict(title="Acq-cost ratio", tickformat=".0%"),
            hovertemplate=(
                "Broker=%{y}<br>"
                "Placing basis=%{x}<br>"
                "Premium=%{customdata[0]:$,.0f}<br>"
                "Acq-cost spend=%{customdata[1]:$,.0f}<br>"
                "Acq-cost ratio=%{z:.1%}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Broker x Placing Basis Cost Heatmap",
        xaxis_title="Placing basis",
        yaxis_title="Broker group",
    )
    _apply_light_chart_style(
        fig,
        height=max(560, 120 + 38 * len(ratio_pivot.index)),
        margin=dict(l=150, r=90, t=95, b=150),
    )
    fig.update_xaxes(tickangle=30)
    return fig


def plot_risk_code_segment_hotspot_matrix(segment_risk_df, selected_period, selected_ulr_col, include_unmapped=False):
    if segment_risk_df is None or segment_risk_df.empty:
        return None

    period_df = filter_latest_period(segment_risk_df, selected_period)
    required = [RISK_CODE_COLUMN, RESERVING_SEGMENT_COLUMN, WEIGHTED_GWP, selected_ulr_col]
    if period_df.empty or not _has_columns(period_df, required):
        return None

    period_df = period_df.copy()
    period_df[RISK_CODE_COLUMN] = period_df[RISK_CODE_COLUMN].astype("string").str.strip().str.upper()
    invalid_codes = INVALID_RISK_CODES.copy()
    if not include_unmapped:
        invalid_codes = invalid_codes | UNMAPPED_RISK_CODES
    period_df = period_df[~period_df[RISK_CODE_COLUMN].fillna("").isin(invalid_codes)].copy()
    if period_df.empty:
        return None

    period_df[WEIGHTED_GWP] = pd.to_numeric(period_df[WEIGHTED_GWP], errors="coerce")
    period_df[selected_ulr_col] = pd.to_numeric(period_df[selected_ulr_col], errors="coerce")
    top_risks = period_df.groupby(RISK_CODE_COLUMN)[WEIGHTED_GWP].sum().nlargest(TOP_RISK_CODES).index
    top_segments = period_df.groupby(RESERVING_SEGMENT_COLUMN)[WEIGHTED_GWP].sum().nlargest(TOP_SEGMENTS).index
    plot_df = period_df[
        period_df[RISK_CODE_COLUMN].isin(top_risks)
        & period_df[RESERVING_SEGMENT_COLUMN].isin(top_segments)
    ].copy()
    if plot_df.empty:
        return None

    hover_cols = [col for col in ULR_COLUMNS if col in plot_df.columns]
    fig = px.scatter(
        plot_df,
        x=RESERVING_SEGMENT_COLUMN,
        y=RISK_CODE_COLUMN,
        size=WEIGHTED_GWP,
        color=selected_ulr_col,
        hover_data={WEIGHTED_GWP: ":$,.0f", **{col: ":.1%" for col in hover_cols}},
        labels={
            RESERVING_SEGMENT_COLUMN: "Reserving segment",
            RISK_CODE_COLUMN: "Final risk code",
            WEIGHTED_GWP: "Weighted GWP",
            selected_ulr_col: ULR_LABELS.get(selected_ulr_col, selected_ulr_col),
        },
        title="Risk Code x Reserving Segment ULR Hotspot Matrix",
    )
    _apply_light_chart_style(
        fig,
        height=max(620, 160 + 32 * plot_df[RISK_CODE_COLUMN].nunique()),
        margin=dict(l=120, r=90, t=95, b=140),
    )
    fig.update_xaxes(tickangle=25)
    return fig


def build_executive_action_queue(
    acq_placing_df,
    bp_df,
    country_acq_df,
    risk_acq_df,
    placing_lr_df,
    risk_ulr_df,
    segment_risk_df,
    selected_period,
    selected_ulr_col,
    include_unmapped=False,
):
    rows = []
    portfolio_premium = _period_total_premium(acq_placing_df, selected_period)
    material_threshold = portfolio_premium * MATERIAL_PREMIUM_SHARE if portfolio_premium else 0

    rows.extend(
        _placing_basis_watchlist(
            acq_placing_df,
            placing_lr_df,
            selected_period,
            selected_ulr_col,
            material_threshold,
        )
    )
    rows.extend(_broker_placing_basis_watchlist(bp_df, selected_period, material_threshold))
    rows.extend(
        _risk_code_watchlist(
            risk_acq_df,
            risk_ulr_df,
            segment_risk_df,
            selected_period,
            selected_ulr_col,
            material_threshold,
            include_unmapped,
        )
    )
    rows.extend(
        _country_and_mapping_caveats(
            country_acq_df,
            risk_acq_df,
            selected_period,
            material_threshold,
        )
    )

    if not rows:
        return pd.DataFrame(
            columns=[
                "PRIORITY",
                "CATEGORY",
                "ITEM",
                "PREMIUM",
                "ACQ_COST_SPEND",
                "ACQ_COST_RATIO",
                "ULR",
                "REASON",
                "RECOMMENDED_ACTION",
            ]
        )

    queue = pd.DataFrame(rows)
    priority_order = {"Priority 1": 1, "Priority 2": 2, "Priority 3": 3, "Monitor": 4}
    queue["_ORDER"] = queue["PRIORITY"].map(priority_order).fillna(99)
    queue = queue.sort_values(["_ORDER", "ACQ_COST_SPEND", "PREMIUM"], ascending=[True, False, False])
    queue = queue.drop(columns="_ORDER")
    return queue[
        [
            "PRIORITY",
            "CATEGORY",
            "ITEM",
            "PREMIUM",
            "ACQ_COST_SPEND",
            "ACQ_COST_RATIO",
            "ULR",
            "REASON",
            "RECOMMENDED_ACTION",
        ]
    ].head(25)


def render_executive_insights_page():
    _apply_page_style()

    st.title("Executive Insights")
    st.caption(
        "Portfolio premium, acquisition-cost pressure, ULR diagnostics, placing-basis pockets, "
        "broker-placement pockets, and a compact action queue."
    )

    with st.spinner("Loading executive insight datasets..."):
        datasets = {}
        warnings = {}
        for dataset_name in DATASET_NAMES:
            df, warning_message = load_dataset_safe(dataset_name)
            df = _prepare_dataset(df)
            datasets[dataset_name] = df
            if warning_message:
                warnings[dataset_name] = warning_message

    for dataset_name, warning_message in warnings.items():
        st.warning(warning_message)

    portfolio_df = datasets[ACQ_COST_PORTFOLIO_DATASET]
    acq_ulr_df = datasets[ACQ_COST_ULR_PORTFOLIO_DATASET]
    acq_placing_df = datasets[ACQ_COST_BY_PLACING_BASIS_DATASET]
    bp_df = datasets[ACQ_COST_BY_BROKER_PLACING_BASIS_DATASET]
    broker_df = datasets[ACQ_COST_BY_BROKER_DATASET]
    country_acq_df = datasets[ACQ_COST_BY_COUNTRY_DATASET]
    risk_acq_df = datasets[ACQ_COST_BY_RISK_CODE_DATASET]
    placing_lr_df = datasets[PLACING_BASIS_LR_DATASET]
    risk_ulr_df = datasets[RISK_CODE_ULR_DATASET]
    segment_risk_df = datasets[SEGMENT_RISK_CODE_ULR_DATASET]

    if portfolio_df.empty and acq_ulr_df.empty and acq_placing_df.empty and bp_df.empty:
        st.error("No acquisition-cost datasets are available. The executive dashboard cannot render.")
        return

    selected_default_period = latest_period(portfolio_df)
    if selected_default_period is None:
        selected_default_period = latest_period(acq_ulr_df)

    period_options = _period_options(portfolio_df, acq_ulr_df, acq_placing_df, bp_df, risk_acq_df)
    if not period_options:
        st.error("No usable ACCOUNTING_PERIOD values were found.")
        return

    default_index = _default_period_index(period_options, selected_default_period)
    st.sidebar.header("Executive insight filters")
    reserving_segment_options = _reserving_segment_options(
        acq_placing_df,
        bp_df,
        broker_df,
        risk_acq_df,
        risk_ulr_df,
        segment_risk_df,
        placing_lr_df,
    )
    selected_reserving_segment = None
    if reserving_segment_options:
        selected_reserving_segment = st.sidebar.selectbox(
            "Reserving segment",
            options=[ALL_RESERVING_SEGMENTS, *reserving_segment_options],
            index=0,
            key="executive_insights_reserving_segment",
        )
        if selected_reserving_segment == ALL_RESERVING_SEGMENTS:
            selected_reserving_segment = None

    filtered_acq_placing_df = _filter_reserving_segment(acq_placing_df, selected_reserving_segment)
    filtered_bp_df = _filter_reserving_segment(bp_df, selected_reserving_segment)
    filtered_broker_df = _filter_reserving_segment(broker_df, selected_reserving_segment)
    filtered_risk_acq_df = _filter_reserving_segment(risk_acq_df, selected_reserving_segment)
    filtered_risk_ulr_df = _filter_reserving_segment(risk_ulr_df, selected_reserving_segment)
    filtered_segment_risk_df = _filter_reserving_segment(segment_risk_df, selected_reserving_segment)
    filtered_placing_lr_df = _filter_reserving_segment(placing_lr_df, selected_reserving_segment)
    filtered_country_acq_df = _filter_reserving_segment(country_acq_df, selected_reserving_segment)

    if selected_reserving_segment:
        period_options = _period_options(
            filtered_acq_placing_df,
            filtered_bp_df,
            filtered_risk_acq_df,
            filtered_segment_risk_df,
            filtered_placing_lr_df,
        )
        if not period_options:
            st.warning("No data is available for the selected reserving segment.")
            return
        default_index = _default_period_index(period_options, selected_default_period)

    selected_period = st.sidebar.selectbox(
        "Accounting period",
        options=[period for period, _ in period_options],
        index=default_index,
        format_func=lambda period: dict(period_options).get(period, str(period)),
        key="executive_insights_accounting_period",
    )
    selected_ulr_col = st.sidebar.selectbox(
        "ULR type",
        options=ULR_COLUMNS,
        index=0,
        format_func=lambda col: ULR_LABELS.get(col, col),
        key="executive_insights_ulr_type",
    )
    portfolio_trend_view = st.sidebar.radio(
        "Portfolio trend view",
        options=["Absolute values", "Indexed movement"],
        index=0,
        key="executive_insights_portfolio_trend_view",
    )
    top_n = st.sidebar.slider(
        "Top N broker x placing-basis pockets",
        min_value=5,
        max_value=25,
        value=10,
        step=1,
        key="executive_insights_top_n",
    )
    include_unmapped = st.sidebar.checkbox(
        "Include UNMAPPED risk code in tables",
        value=False,
        key="executive_insights_include_unmapped",
    )

    action_queue = build_executive_action_queue(
        acq_placing_df=filtered_acq_placing_df,
        bp_df=filtered_bp_df,
        country_acq_df=filtered_country_acq_df,
        risk_acq_df=filtered_risk_acq_df,
        placing_lr_df=filtered_placing_lr_df,
        risk_ulr_df=filtered_risk_ulr_df,
        segment_risk_df=filtered_segment_risk_df,
        selected_period=selected_period,
        selected_ulr_col=selected_ulr_col,
        include_unmapped=include_unmapped,
    )

    with st.container():
        st.subheader("Key Metrics")
        _render_kpi_row(
            acq_ulr_df,
            filtered_acq_placing_df,
            filtered_bp_df,
            action_queue,
            selected_period,
            selected_ulr_col,
        )

    with st.container():
        st.subheader("Portfolio Health Trend")
        trend_fig = plot_portfolio_health_trend(acq_ulr_df, selected_ulr_col, portfolio_trend_view)
        if trend_fig is not None:
            if isinstance(trend_fig, (list, tuple)):
                for fig in trend_fig:
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.plotly_chart(trend_fig, use_container_width=True)
        else:
            st.warning("Portfolio health trend cannot render because required portfolio ULR columns are missing.")
        st.caption("Shows whether portfolio growth is happening with stable acquisition-cost ratio and stable ULR.")

    with st.container():
        st.subheader("Risk Code x Reserving Segment Priority Matrix")
        matrix_fig = plot_risk_code_segment_priority_matrix(
            filtered_segment_risk_df,
            filtered_risk_acq_df,
            portfolio_df,
            selected_period,
            selected_ulr_col,
            selected_reserving_segment,
            include_unmapped=include_unmapped,
        )
        if matrix_fig is not None:
            st.plotly_chart(matrix_fig, use_container_width=True)
            _render_priority_matrix_summary(matrix_fig)
        st.caption(
            "Shows whether each material risk-code/reserving-segment pocket is controlled, "
            "a commercial cost review, an underwriting review, or a priority review."
        )

    with st.container():
        st.subheader("Broker x Placing Basis Cost Pockets")
        heatmap_fig = plot_broker_placing_basis_heatmap(filtered_bp_df, selected_period, top_n=top_n)
        if heatmap_fig is not None:
            st.plotly_chart(heatmap_fig, use_container_width=True)
        else:
            st.warning("Broker x placing-basis heatmap cannot render because required acquisition-cost columns are missing.")
        st.caption("Shows the most actionable broker-placement cost pockets for the selected accounting period.")

    with st.container():
        st.subheader("Risk Code x Reserving Segment Hotspots")
        hotspot_fig = plot_risk_code_segment_hotspot_matrix(
            filtered_segment_risk_df,
            selected_period,
            selected_ulr_col,
            include_unmapped=include_unmapped,
        )
        if hotspot_fig is not None:
            st.plotly_chart(hotspot_fig, use_container_width=True)
        elif not filtered_segment_risk_df.empty:
            st.warning("Risk code x reserving segment hotspot matrix cannot render for the selected filters.")
        st.caption("Shows technical ULR hotspots that may need underwriting review.")

    st.subheader("Executive Action Queue")
    st.dataframe(_format_action_queue_for_display(action_queue), use_container_width=True, hide_index=True)

    st.info(
        "Executive readout: portfolio acquisition-cost ratio should be assessed for stability over time; "
        "cost pressure is diagnostic rather than assumed to be broad across the whole portfolio. "
        "Current acquisition-cost pressure is expected to concentrate in Proportional Treaty, Binder, "
        "and broker-placement pockets where spend and ratio are both material. Risk-code views can highlight "
        "TR and other high-ratio codes for underwriting context. Country and risk-code mapping outputs should "
        "remain caveated where Unknown country or UNMAPPED risk code is material. ULR correlation is diagnostic "
        "only and is not proof of causation."
    )


def _prepare_dataset(df):
    df = prepare_period_columns(df)
    df = normalise_ratio_columns(df)
    return _apply_ulr_aliases(df)


def _apply_ulr_aliases(df):
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    aliased = df.copy()
    for canonical_col, aliases in ULR_ALIAS_COLUMNS.items():
        if canonical_col not in aliased.columns:
            alias_col = _first_existing_column(aliased, aliases)
            if alias_col:
                aliased[canonical_col] = aliased[alias_col]
    return aliased


def _has_columns(df, columns):
    return all(col in df.columns for col in columns)


def _first_existing_column(df, candidates):
    if df is None or df.empty:
        return None
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _reserving_segment_options(*dfs):
    values = []
    for df in dfs:
        if df is None or df.empty or RESERVING_SEGMENT_COLUMN not in df.columns:
            continue
        segment_values = (
            df[RESERVING_SEGMENT_COLUMN]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
            .dropna()
            .unique()
            .tolist()
        )
        values.extend(segment_values)
    return sorted({str(value) for value in values if str(value).strip()})


def _filter_reserving_segment(df, reserving_segment):
    if df is None:
        return pd.DataFrame()
    if df.empty or not reserving_segment or RESERVING_SEGMENT_COLUMN not in df.columns:
        return df.copy()

    segment_values = df[RESERVING_SEGMENT_COLUMN].astype("string").str.strip()
    return df[segment_values == str(reserving_segment).strip()].copy()


def _period_options(*dfs):
    periods = []
    for df in dfs:
        if df is None or df.empty or PERIOD_DATE_COLUMN not in df.columns:
            continue
        cols = [PERIOD_DATE_COLUMN]
        if PERIOD_LABEL_COLUMN in df.columns:
            cols.append(PERIOD_LABEL_COLUMN)
        period_df = df[cols].dropna(subset=[PERIOD_DATE_COLUMN]).drop_duplicates()
        if PERIOD_LABEL_COLUMN not in period_df.columns:
            period_df[PERIOD_LABEL_COLUMN] = period_df[PERIOD_DATE_COLUMN].dt.strftime("%b %Y")
        periods.append(period_df)

    if not periods:
        return []

    combined = pd.concat(periods, ignore_index=True).drop_duplicates(subset=[PERIOD_DATE_COLUMN])
    combined = combined.sort_values(PERIOD_DATE_COLUMN)
    return list(combined[[PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]].itertuples(index=False, name=None))


def _default_period_index(period_options, selected_default_period):
    if selected_default_period is None:
        return len(period_options) - 1
    for index, (period, _) in enumerate(period_options):
        if period == selected_default_period:
            return index
    return len(period_options) - 1


def _render_kpi_row(acq_ulr_df, acq_placing_df, bp_df, action_queue, selected_period, selected_ulr_col):
    portfolio_period = filter_latest_period(acq_ulr_df, selected_period)
    if portfolio_period.empty:
        portfolio_period = filter_latest_period(acq_placing_df, selected_period)

    premium = _sum_first_available(portfolio_period, [TOTAL_PREMIUM, GROSS_WRITTEN_PREMIUM, WEIGHTED_GWP])
    spend = _sum_first_available(portfolio_period, [GROSS_ACQ_COST_SPEND])
    ratio = spend / premium if premium and not pd.isna(premium) else np.nan

    if selected_ulr_col in portfolio_period.columns:
        ulr_weight_col = _first_existing_column(portfolio_period, [TOTAL_PREMIUM, GROSS_WRITTEN_PREMIUM, WEIGHTED_GWP])
        selected_ulr = weighted_average(portfolio_period, selected_ulr_col, ulr_weight_col) if ulr_weight_col else np.nan
    else:
        selected_ulr = np.nan

    priority_pocket = _highest_priority_pocket(action_queue, bp_df, selected_period)

    kpi_cols = st.columns(5)
    kpi_cols[0].metric("Total premium", money_format(premium))
    kpi_cols[1].metric("Acq-cost spend", money_format(spend))
    kpi_cols[2].metric("Acq-cost ratio", pct_format(ratio))
    kpi_cols[3].metric(ULR_LABELS.get(selected_ulr_col, selected_ulr_col), pct_format(selected_ulr))
    kpi_cols[4].metric("Highest priority pocket", priority_pocket)


def _sum_first_available(df, columns):
    if df is None or df.empty:
        return np.nan
    col = _first_existing_column(df, columns)
    if not col:
        return np.nan
    return pd.to_numeric(df[col], errors="coerce").sum()


def _highest_priority_pocket(action_queue, bp_df, selected_period):
    queue_item = _highest_priority_queue_item(action_queue)
    if queue_item:
        return queue_item

    if bp_df is None or bp_df.empty:
        return "n/a"
    period_df = filter_latest_period(bp_df, selected_period)
    required = [BROKER_GROUP_COLUMN, PLACING_BASIS_COLUMN, GROSS_ACQ_COST_SPEND, ACQ_COST_RATIO]
    if period_df.empty or not _has_columns(period_df, required):
        return "n/a"
    period_df = period_df.copy()
    period_df[GROSS_ACQ_COST_SPEND] = pd.to_numeric(period_df[GROSS_ACQ_COST_SPEND], errors="coerce")
    period_df[ACQ_COST_RATIO] = pd.to_numeric(period_df[ACQ_COST_RATIO], errors="coerce")
    period_df = period_df.sort_values([ACQ_COST_RATIO, GROSS_ACQ_COST_SPEND], ascending=False)
    if period_df.empty:
        return "n/a"
    row = period_df.iloc[0]
    return f"{row[BROKER_GROUP_COLUMN]} / {row[PLACING_BASIS_COLUMN]}"


def _highest_priority_queue_item(action_queue):
    if action_queue is None or action_queue.empty:
        return None

    queue = action_queue.copy()
    non_caveat = queue[~queue["CATEGORY"].astype("string").str.contains("caveat", case=False, na=False)].copy()
    if non_caveat.empty:
        return None

    preferred_patterns = [
        ("GUY CARPENTER", "PROPORTIONAL"),
        ("AON", "PROPORTIONAL"),
        ("DIRECT NON BUREAU", "BINDER"),
        ("PROPORTIONAL",),
        ("BINDER",),
        ("TR",),
    ]

    def preferred_rank(item):
        text = str(item).upper()
        for index, terms in enumerate(preferred_patterns):
            if all(term in text for term in terms):
                return index
        return len(preferred_patterns)

    priority_order = {"Priority 1": 1, "Priority 2": 2, "Priority 3": 3, "Monitor": 4}
    non_caveat["_PRIORITY_ORDER"] = non_caveat["PRIORITY"].map(priority_order).fillna(99)
    non_caveat["_PREFERRED_ORDER"] = non_caveat["ITEM"].apply(preferred_rank)
    non_caveat["_SPEND"] = pd.to_numeric(non_caveat["ACQ_COST_SPEND"], errors="coerce").fillna(0)
    non_caveat["_PREMIUM"] = pd.to_numeric(non_caveat["PREMIUM"], errors="coerce").fillna(0)
    non_caveat["_RATIO"] = pd.to_numeric(non_caveat["ACQ_COST_RATIO"], errors="coerce").fillna(0)
    non_caveat = non_caveat.sort_values(
        ["_PRIORITY_ORDER", "_PREFERRED_ORDER", "_SPEND", "_PREMIUM", "_RATIO"],
        ascending=[True, True, False, False, False],
    )
    return str(non_caveat.iloc[0]["ITEM"])


def _period_total_premium(df, selected_period):
    period_df = filter_latest_period(df, selected_period)
    return _sum_first_available(period_df, [GROSS_WRITTEN_PREMIUM, TOTAL_PREMIUM, WEIGHTED_GWP])


def _placing_basis_watchlist(acq_placing_df, placing_lr_df, selected_period, selected_ulr_col, material_threshold):
    period_df = filter_latest_period(acq_placing_df, selected_period)
    required = [PLACING_BASIS_COLUMN, GROSS_WRITTEN_PREMIUM, GROSS_ACQ_COST_SPEND]
    if period_df.empty or not _has_columns(period_df, required):
        return []

    ulr_lookup = _placing_basis_ulr_lookup(placing_lr_df, selected_period, selected_ulr_col)
    grouped = (
        period_df.groupby(PLACING_BASIS_COLUMN, dropna=False)
        .agg(
            premium=(GROSS_WRITTEN_PREMIUM, "sum"),
            acq_cost_spend=(GROSS_ACQ_COST_SPEND, "sum"),
        )
        .reset_index()
    )
    grouped[ACQ_COST_RATIO] = grouped["acq_cost_spend"] / grouped["premium"].replace({0: np.nan})
    grouped["ULR"] = grouped[PLACING_BASIS_COLUMN].map(ulr_lookup)
    candidates = grouped[
        (grouped["premium"] >= material_threshold)
        & (grouped[ACQ_COST_RATIO] >= HIGH_ACQ_COST_RATIO)
    ].sort_values("acq_cost_spend", ascending=False)

    rows = []
    for _, row in candidates.head(5).iterrows():
        placing_basis = str(row[PLACING_BASIS_COLUMN])
        is_high_ulr = pd.notna(row["ULR"]) and row["ULR"] >= HIGH_ULR
        priority = "Priority 1" if is_high_ulr else "Priority 2"
        recommended = "Commercial cost review"
        if "BINDER" in placing_basis.upper() or "PROPORTIONAL" in placing_basis.upper():
            recommended = f"{placing_basis}: Commercial cost review"
        rows.append(
            _action_row(
                priority=priority,
                category="Placing-basis cost watchlist",
                item=placing_basis,
                premium=row["premium"],
                acq_cost_spend=row["acq_cost_spend"],
                acq_cost_ratio=row[ACQ_COST_RATIO],
                ulr=row["ULR"],
                reason="Material placing basis with elevated acquisition-cost ratio"
                + (" and high selected ULR." if is_high_ulr else "."),
                recommended_action=recommended,
            )
        )
    return rows


def _placing_basis_ulr_lookup(placing_lr_df, selected_period, selected_ulr_col):
    period_df = filter_latest_period(placing_lr_df, selected_period)
    if period_df.empty or selected_ulr_col not in period_df.columns:
        return {}

    placing_col = _first_existing_column(period_df, [PLACING_BASIS_COLUMN, "PLACING_BASIS", "PLACING_BASIS_GROUP"])
    premium_col = _first_existing_column(period_df, [TOTAL_PREMIUM, GROSS_WRITTEN_PREMIUM, WEIGHTED_GWP])
    if not placing_col or not premium_col:
        return {}

    return _weighted_lookup_by_group(period_df, placing_col, selected_ulr_col, premium_col)


def _broker_placing_basis_watchlist(bp_df, selected_period, material_threshold):
    period_df = filter_latest_period(bp_df, selected_period)
    required = [BROKER_GROUP_COLUMN, PLACING_BASIS_COLUMN, GROSS_WRITTEN_PREMIUM, GROSS_ACQ_COST_SPEND]
    if period_df.empty or not _has_columns(period_df, required):
        return []

    grouped = (
        period_df.groupby([BROKER_GROUP_COLUMN, PLACING_BASIS_COLUMN], dropna=False)
        .agg(
            premium=(GROSS_WRITTEN_PREMIUM, "sum"),
            acq_cost_spend=(GROSS_ACQ_COST_SPEND, "sum"),
        )
        .reset_index()
    )
    grouped[ACQ_COST_RATIO] = grouped["acq_cost_spend"] / grouped["premium"].replace({0: np.nan})
    candidates = grouped[
        (grouped["premium"] >= material_threshold)
        & (grouped[ACQ_COST_RATIO] >= HIGH_ACQ_COST_RATIO)
    ].sort_values("acq_cost_spend", ascending=False)

    rows = []
    for _, row in candidates.head(8).iterrows():
        item = f"{row[BROKER_GROUP_COLUMN]} / {row[PLACING_BASIS_COLUMN]}"
        rows.append(
            _action_row(
                priority="Priority 2",
                category="Broker x placing-basis pocket",
                item=item,
                premium=row["premium"],
                acq_cost_spend=row["acq_cost_spend"],
                acq_cost_ratio=row[ACQ_COST_RATIO],
                ulr=np.nan,
                reason="Material broker-placement pocket with elevated acquisition-cost ratio.",
                recommended_action="Broker-placement review",
            )
        )
    return rows


def _risk_code_watchlist(
    risk_acq_df,
    risk_ulr_df,
    segment_risk_df,
    selected_period,
    selected_ulr_col,
    material_threshold,
    include_unmapped,
):
    period_df = filter_latest_period(risk_acq_df, selected_period)
    required = [RISK_CODE_COLUMN, WEIGHTED_GWP, "WEIGHTED_ACQ_COST_SPEND", ACQ_COST_RATIO]
    if period_df.empty or not _has_columns(period_df, required):
        return []

    period_df = period_df.copy()
    period_df[RISK_CODE_COLUMN] = period_df[RISK_CODE_COLUMN].astype("string").str.strip().str.upper()
    invalid_codes = INVALID_RISK_CODES.copy()
    if not include_unmapped:
        invalid_codes = invalid_codes | UNMAPPED_RISK_CODES
    period_df = period_df[~period_df[RISK_CODE_COLUMN].fillna("").isin(invalid_codes)].copy()
    if period_df.empty:
        return []

    ulr_lookup = _risk_ulr_lookup(risk_ulr_df, segment_risk_df, selected_period, selected_ulr_col)
    grouped = (
        period_df.groupby(RISK_CODE_COLUMN, dropna=False)
        .agg(
            premium=(WEIGHTED_GWP, "sum"),
            acq_cost_spend=("WEIGHTED_ACQ_COST_SPEND", "sum"),
        )
        .reset_index()
    )
    grouped[ACQ_COST_RATIO] = grouped["acq_cost_spend"] / grouped["premium"].replace({0: np.nan})
    grouped["ULR"] = grouped[RISK_CODE_COLUMN].map(ulr_lookup)
    candidates = grouped[
        (grouped["premium"] >= material_threshold)
        & (grouped[ACQ_COST_RATIO] >= HIGH_ACQ_COST_RATIO)
    ].sort_values("acq_cost_spend", ascending=False)

    rows = []
    for _, row in candidates.head(8).iterrows():
        is_high_ulr = pd.notna(row["ULR"]) and row["ULR"] >= HIGH_ULR
        priority = "Priority 1" if is_high_ulr else "Priority 2"
        reason = "Material high-ratio risk code"
        if is_high_ulr:
            reason += " with high selected ULR."
        else:
            reason += "; ULR is either lower or unavailable."
        rows.append(
            _action_row(
                priority=priority,
                category="Risk-code acquisition-cost watchlist",
                item=row[RISK_CODE_COLUMN],
                premium=row["premium"],
                acq_cost_spend=row["acq_cost_spend"],
                acq_cost_ratio=row[ACQ_COST_RATIO],
                ulr=row["ULR"],
                reason=reason,
                recommended_action="Review cost intensity and underwriting context",
            )
        )
    return rows


def _risk_ulr_lookup(risk_ulr_df, segment_risk_df, selected_period, selected_ulr_col):
    source_df = risk_ulr_df if risk_ulr_df is not None and not risk_ulr_df.empty else segment_risk_df
    period_df = filter_latest_period(source_df, selected_period)
    if period_df.empty or not _has_columns(period_df, [RISK_CODE_COLUMN, selected_ulr_col, WEIGHTED_GWP]):
        return {}

    period_df = period_df.copy()
    period_df[RISK_CODE_COLUMN] = period_df[RISK_CODE_COLUMN].astype("string").str.strip().str.upper()
    return _weighted_lookup_by_group(period_df, RISK_CODE_COLUMN, selected_ulr_col, WEIGHTED_GWP)


def _weighted_lookup_by_group(df, group_col, value_col, weight_col):
    lookup = {}
    if df is None or df.empty or not _has_columns(df, [group_col, value_col, weight_col]):
        return lookup
    for group_value, frame in df.groupby(group_col, dropna=False):
        lookup[group_value] = weighted_average(frame, value_col, weight_col)
    return lookup


def _country_and_mapping_caveats(country_acq_df, risk_acq_df, selected_period, material_threshold):
    rows = []
    rows.extend(_unknown_country_caveat(country_acq_df, selected_period, material_threshold))
    rows.extend(_unmapped_risk_code_caveat(risk_acq_df, selected_period, material_threshold))
    return _dedupe_action_rows(rows)


def _unknown_country_caveat(country_acq_df, selected_period, material_threshold):
    period_df = filter_latest_period(country_acq_df, selected_period)
    required = [COUNTRY_COLUMN, GROSS_WRITTEN_PREMIUM, GROSS_ACQ_COST_SPEND]
    if period_df.empty or not _has_columns(period_df, required):
        return []

    period_df = period_df.copy()
    period_df[GROSS_WRITTEN_PREMIUM] = pd.to_numeric(period_df[GROSS_WRITTEN_PREMIUM], errors="coerce")
    period_df[GROSS_ACQ_COST_SPEND] = pd.to_numeric(period_df[GROSS_ACQ_COST_SPEND], errors="coerce")

    total_premium = period_df[GROSS_WRITTEN_PREMIUM].sum()
    total_spend = period_df[GROSS_ACQ_COST_SPEND].sum()
    country_values = period_df[COUNTRY_COLUMN].astype("string").str.strip().str.upper()
    unknown_country = period_df[country_values == "UNKNOWN"]
    if unknown_country.empty:
        return []

    unknown_premium = unknown_country[GROSS_WRITTEN_PREMIUM].sum()
    unknown_spend = unknown_country[GROSS_ACQ_COST_SPEND].sum()
    premium_share = unknown_premium / total_premium if total_premium else 0
    spend_share = unknown_spend / total_spend if total_spend else 0
    is_material = (
        unknown_premium >= material_threshold
        or unknown_spend >= material_threshold
        or premium_share >= MATERIAL_PREMIUM_SHARE
        or spend_share >= MATERIAL_PREMIUM_SHARE
    )
    if not is_material:
        return []

    return [
        _action_row(
            priority="Priority 3",
            category="Country caveat",
            item="Unknown country",
            premium=unknown_premium,
            acq_cost_spend=unknown_spend,
            acq_cost_ratio=unknown_spend / unknown_premium if unknown_premium else np.nan,
            ulr=np.nan,
            reason="Unknown country is material enough to caveat country-level acquisition-cost conclusions.",
            recommended_action="Improve country mapping / caveat country-level acquisition-cost conclusions",
        )
    ]


def _unmapped_risk_code_caveat(risk_acq_df, selected_period, material_threshold):
    period_df = filter_latest_period(risk_acq_df, selected_period)
    if period_df.empty or RISK_CODE_COLUMN not in period_df.columns:
        return []

    rows = []
    period_df = period_df.copy()
    premium_col = _first_existing_column(period_df, [WEIGHTED_GWP, GROSS_WRITTEN_PREMIUM, TOTAL_PREMIUM])
    spend_col = _first_existing_column(period_df, ["WEIGHTED_ACQ_COST_SPEND", GROSS_ACQ_COST_SPEND])
    if premium_col:
        period_df[premium_col] = pd.to_numeric(period_df[premium_col], errors="coerce")

    unmapped = period_df[period_df[RISK_CODE_COLUMN].astype("string").str.strip().str.upper().isin(UNMAPPED_RISK_CODES)]
    unmapped_premium = pd.to_numeric(unmapped[premium_col], errors="coerce").sum() if premium_col and not unmapped.empty else 0
    unmapped_spend = pd.to_numeric(unmapped[spend_col], errors="coerce").sum() if spend_col and not unmapped.empty else np.nan
    if unmapped_premium >= material_threshold and unmapped_premium > 0:
        rows.append(
            _action_row(
                priority="Priority 3",
                category="Risk-code mapping caveat",
                item="UNMAPPED risk code",
                premium=unmapped_premium,
                acq_cost_spend=unmapped_spend,
                acq_cost_ratio=unmapped_spend / unmapped_premium if pd.notna(unmapped_spend) else np.nan,
                ulr=np.nan,
                reason="UNMAPPED risk code is material enough to caveat risk-code analysis.",
                recommended_action="Improve mapping / keep reconciliation caveat",
            )
        )

    return rows


def _dedupe_action_rows(rows):
    deduped = []
    seen = set()
    for row in rows:
        key = (row.get("CATEGORY"), row.get("ITEM"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def _action_row(priority, category, item, premium, acq_cost_spend, acq_cost_ratio, ulr, reason, recommended_action):
    return {
        "PRIORITY": priority,
        "CATEGORY": category,
        "ITEM": item,
        "PREMIUM": premium,
        "ACQ_COST_SPEND": acq_cost_spend,
        "ACQ_COST_RATIO": acq_cost_ratio,
        "ULR": ulr,
        "REASON": reason,
        "RECOMMENDED_ACTION": recommended_action,
    }


def _format_action_queue_for_display(action_queue):
    if action_queue is None or action_queue.empty:
        return pd.DataFrame(
            [
                {
                    "PRIORITY": "Monitor",
                    "CATEGORY": "No material watchlist rows",
                    "ITEM": "Selected period",
                    "PREMIUM": "n/a",
                    "ACQ_COST_SPEND": "n/a",
                    "ACQ_COST_RATIO": "n/a",
                    "ULR": "n/a",
                    "REASON": "No rows met the materiality and ratio thresholds.",
                    "RECOMMENDED_ACTION": "Continue monitoring",
                }
            ]
        )

    display_df = action_queue.copy()
    display_df["PREMIUM"] = display_df["PREMIUM"].apply(money_format)
    display_df["ACQ_COST_SPEND"] = display_df["ACQ_COST_SPEND"].apply(money_format)
    display_df["ACQ_COST_RATIO"] = display_df["ACQ_COST_RATIO"].apply(pct_format)
    display_df["ULR"] = display_df["ULR"].apply(pct_format)
    return display_df


if __name__ == "__main__":
    render_executive_insights_page()
