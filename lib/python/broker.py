import re
import unicodedata

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


BROKER_PREMIUM_DATASET = "AUTO_TREND_BROKER_PREMIUM_BY_PERIOD"
BROKER_LR_DATASET = "BROKER_PREMIUM_LR_ANALYSIS"

BROKER_COLUMN = "BROKER_NAME"
BROKER_GROUP_COLUMN = "BROKER_GROUP"
PERIOD_COLUMN = "ACCOUNTING_PERIOD"
PERIOD_STR_COLUMN = "ACCOUNTING_PERIOD_STR"
PERIOD_DATE_COLUMN = "ACCOUNTING_PERIOD_DATE"
PERIOD_LABEL_COLUMN = "ACCOUNTING_PERIOD_LABEL"
PREMIUM_COLUMN = "GROSS_WRITTEN_PREMIUM"
LR_PREMIUM_COLUMN = "TOTAL_PREMIUM"
POLICY_COUNT_COLUMN = "POLICY_COUNT"
ROW_COUNT_COLUMN = "ROW_COUNT"

ULR_COLUMNS = [
    "WEIGHTED_GW_ULR",
    "WEIGHTED_GE_ULR",
    "WEIGHTED_NW_ULR",
    "WEIGHTED_NE_ULR",
]

ULR_LABELS = {
    "WEIGHTED_GW_ULR": "Gross Written ULR",
    "WEIGHTED_GE_ULR": "Gross Earned ULR",
    "WEIGHTED_NW_ULR": "Net Written ULR",
    "WEIGHTED_NE_ULR": "Net Earned ULR",
}

BROKER_RULES = [
    ("Others / Unknown", [r"^OTHERS?$", r"^UNKNOWN$", r"NOT AVAILABLE"]),
    ("Direct Non Bureau", [r"^DIRECT NON BUREAU$", r"DIRECT SCOR FRONTED BUSINESS"]),
    ("Guy Carpenter", [r"\bGUY CARPENTER\b"]),
    ("Aon", [r"\bAON\b", r"\bBENFIELD\b"]),
    (
        "Marsh",
        [
            r"\bMARSH\b",
            r"MARSH MCLENNAN",
            r"MARSH AND MCLENNAN",
            r"\bJLT\b",
            r"BOWRING MARSH",
        ],
    ),
    (
        "Willis Towers Watson",
        [
            r"\bWTW\b",
            r"\bWILLIS\b",
            r"WILLIS TOWER WATSON",
            r"WILLIS TOWERS WATSON",
            r"\bTOWERS WATSON\b",
        ],
    ),
    (
        "Gallagher",
        [
            r"\bGALLAGHER\b",
            r"\bGALLAGHERS\b",
            r"\bGALLAHER\b",
            r"\bAJG\b",
            r"AJ GALLAGHER",
            r"ARTHUR J GALLAGHER",
            r"ARTHUR GALLAGHER",
            r"\bCAPSICUM\b",
        ],
    ),
    ("Howden", [r"\bHOWDEN\b", r"\bTIGERRISK\b", r"TIGER RISK", r"\bHYPERION\b", r"\bHWI\b"]),
    ("Lockton", [r"\bLOCKTON\b"]),
    (
        "Miller",
        [
            r"^MILLER$",
            r"\bMILLER LONDON\b",
            r"MILLER INSURANCE SERVICES",
            r"MILLER EUROPE",
            r"MILLER INSURANCE HOLDINGS",
        ],
    ),
    ("BMS", [r"\bBMS\b"]),
    ("Tysers", [r"\bTYSER\b", r"\bTYSERS\b", r"\bRFIB\b"]),
    ("McGill and Partners", [r"\bMCGILL\b", r"MGP MCGILL"]),
    ("ED Broking", [r"\bED BROKING\b", r"\bED\b BROKING"]),
    ("Amwins", [r"\bAMWINS\b"]),
    ("Acrisure", [r"\bACRISURE\b"]),
    ("All Risks", [r"\bALL RISKS\b", r"\bALLRISKS\b"]),
    ("CRC", [r"\bCRC\b", r"CRUMP RISK"]),
    ("RT Specialty", [r"\bRT SPECIALTY\b", r"\bR T SPECIALTY\b"]),
    ("Brown & Brown", [r"\bBROWN AND BROWN\b", r"\bBROWN BROWN\b"]),
    ("Price Forbes", [r"PRICE FORBES"]),
    ("OneGlobal", [r"\bONEGLOBAL\b", r"\bONE GLOBAL\b"]),
    ("Besso", [r"\bBESSO\b"]),
    ("Alesco", [r"\bALESCO\b"]),
    ("Ardonagh", [r"\bARDONAGH\b"]),
    ("Ryan Specialty", [r"RYAN SPECIALTY"]),
    ("Specialist Risk Group", [r"SPECIALIST RISK", r"\bSRG\b"]),
    ("UIB", [r"\bUIB\b", r"UNITED INSURANCE BROKERS"]),
]


def load_dataiku_dataset(dataset_name):
    """Read a Dataiku dataset and standardise column names."""
    try:
        import dataiku

        ds = dataiku.Dataset(dataset_name)
        df = ds.get_dataframe()
        df.columns = [str(col).upper().strip() for col in df.columns]
        return df
    except Exception as exc:
        st.error(f"Unable to load Dataiku dataset '{dataset_name}': {exc}")
        return pd.DataFrame()


def clean_accounting_period(df):
    """Create period string, datetime, and display label columns."""
    if df.empty:
        return df.copy()

    if PERIOD_COLUMN not in df.columns:
        st.error(f"Missing required column: {PERIOD_COLUMN}")
        return df.copy()

    cleaned = df.copy()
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


def standardise_broker_name(name):
    """Map raw broker names to stakeholder-friendly broker groups."""
    cleaned_name = _clean_broker_text(name)
    if cleaned_name in [
        "",
        "NAN",
        "NONE",
        "UNKNOWN",
        "NOT AVAILABLE",
        "ANONYMOUS BROKER",
        "BROKER PENDING COMPLIANCE APPROVAL",
    ]:
        return "Others / Unknown"

    for group_name, patterns in BROKER_RULES:
        if any(re.search(pattern, cleaned_name) for pattern in patterns):
            return group_name

    return _fallback_broker_name(name)


def prepare_broker_premium_data(df):
    """Clean and aggregate broker premium data for EDA charts."""
    if df.empty:
        return df.copy()

    cleaned = _uppercase_columns(df)
    cleaned = clean_accounting_period(cleaned)
    broker_source = _broker_source_column(cleaned)
    if not broker_source:
        return pd.DataFrame()

    missing = _missing_columns(
        cleaned,
        [broker_source, PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PREMIUM_COLUMN],
    )
    if missing:
        st.error(
            "Broker premium dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    cleaned[BROKER_GROUP_COLUMN] = cleaned[broker_source].apply(standardise_broker_name)
    cleaned[PREMIUM_COLUMN] = pd.to_numeric(cleaned[PREMIUM_COLUMN], errors="coerce")
    _ensure_count_columns(cleaned)

    cleaned = cleaned.dropna(
        subset=[BROKER_GROUP_COLUMN, PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PREMIUM_COLUMN]
    )
    cleaned = cleaned[
        (cleaned[BROKER_GROUP_COLUMN].astype("string").str.strip() != "")
        & (cleaned[PREMIUM_COLUMN] > 0)
    ].copy()
    if cleaned.empty:
        return cleaned

    return _aggregate_broker_premium_period_metrics(cleaned)


def prepare_broker_lr_data(df):
    """Clean broker LR data and recalculate weighted ULRs after broker grouping."""
    if df.empty:
        return df.copy()

    cleaned = _uppercase_columns(df)
    cleaned = clean_accounting_period(cleaned)
    broker_source = _broker_source_column(cleaned)
    if not broker_source:
        return pd.DataFrame()

    if LR_PREMIUM_COLUMN not in cleaned.columns and PREMIUM_COLUMN in cleaned.columns:
        cleaned[LR_PREMIUM_COLUMN] = cleaned[PREMIUM_COLUMN]

    missing = _missing_columns(
        cleaned,
        [broker_source, PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, LR_PREMIUM_COLUMN],
    )
    if missing:
        st.error(
            "Broker loss ratio dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    available_ulrs = [col for col in ULR_COLUMNS if col in cleaned.columns]
    if not available_ulrs:
        st.error(
            "Broker loss ratio dataset does not contain any expected weighted ULR columns."
        )
        return pd.DataFrame()

    cleaned[BROKER_GROUP_COLUMN] = cleaned[broker_source].apply(standardise_broker_name)
    cleaned[LR_PREMIUM_COLUMN] = pd.to_numeric(cleaned[LR_PREMIUM_COLUMN], errors="coerce")
    for col in available_ulrs:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    _ensure_count_columns(cleaned)

    cleaned = cleaned.dropna(
        subset=[BROKER_GROUP_COLUMN, PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, LR_PREMIUM_COLUMN]
    )
    cleaned = cleaned[
        (cleaned[BROKER_GROUP_COLUMN].astype("string").str.strip() != "")
        & (cleaned[LR_PREMIUM_COLUMN] > 0)
    ].copy()
    if cleaned.empty:
        return cleaned

    group_columns = [
        BROKER_GROUP_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
    ]
    grouped = (
        cleaned.groupby(group_columns, dropna=False, as_index=False)
        .agg(
            **{
                LR_PREMIUM_COLUMN: (LR_PREMIUM_COLUMN, "sum"),
                POLICY_COUNT_COLUMN: (POLICY_COUNT_COLUMN, "sum"),
                ROW_COUNT_COLUMN: (ROW_COUNT_COLUMN, "sum"),
            }
        )
        .copy()
    )

    for col in available_ulrs:
        valid = cleaned[cleaned[col].notna() & (cleaned[LR_PREMIUM_COLUMN] > 0)].copy()
        if valid.empty:
            grouped[col] = np.nan
            continue

        valid[f"{col}_NUMERATOR"] = valid[LR_PREMIUM_COLUMN] * valid[col]
        ulr_grouped = (
            valid.groupby(group_columns, dropna=False, as_index=False)
            .agg(
                ULR_NUMERATOR=(f"{col}_NUMERATOR", "sum"),
                ULR_DENOMINATOR=(LR_PREMIUM_COLUMN, "sum"),
            )
            .copy()
        )
        ulr_grouped[col] = ulr_grouped["ULR_NUMERATOR"] / ulr_grouped["ULR_DENOMINATOR"]
        grouped = grouped.merge(
            ulr_grouped[group_columns + [col]],
            on=group_columns,
            how="left",
        )

    for col in ULR_COLUMNS:
        if col not in grouped.columns:
            grouped[col] = np.nan

    return grouped.sort_values([PERIOD_DATE_COLUMN, LR_PREMIUM_COLUMN], ascending=[True, False])


def create_broker_kpis(premium_df, lr_df, selected_period=None):
    """Render KPI cards for the selected or latest accounting period."""
    period = selected_period or _latest_period(premium_df)
    premium_period_df = _filter_period(premium_df, period)
    lr_period_df = _filter_period(lr_df, period)

    total_gwp = (
        premium_period_df[PREMIUM_COLUMN].sum() if not premium_period_df.empty else 0
    )
    broker_count = (
        premium_period_df[BROKER_GROUP_COLUMN].nunique()
        if not premium_period_df.empty
        else 0
    )

    top_broker = "N/A"
    if not premium_period_df.empty:
        top_row = (
            premium_period_df.groupby(BROKER_GROUP_COLUMN, as_index=False)[PREMIUM_COLUMN]
            .sum()
            .sort_values(PREMIUM_COLUMN, ascending=False)
            .iloc[0]
        )
        top_broker = top_row[BROKER_GROUP_COLUMN]

    highest_ulr_broker = "N/A"
    highest_ulr_value = None
    if (
        not lr_period_df.empty
        and "WEIGHTED_GW_ULR" in lr_period_df.columns
        and LR_PREMIUM_COLUMN in lr_period_df.columns
    ):
        ulr_rows = lr_period_df[
            (lr_period_df[LR_PREMIUM_COLUMN] > 0)
            & lr_period_df["WEIGHTED_GW_ULR"].notna()
        ].copy()
        if not ulr_rows.empty:
            ulr_rows["WEIGHTED_GW_ULR_NORMALISED"] = _normalise_ulr_series(
                ulr_rows["WEIGHTED_GW_ULR"]
            )
            highest_row = ulr_rows.sort_values(
                "WEIGHTED_GW_ULR_NORMALISED", ascending=False
            ).iloc[0]
            highest_ulr_broker = highest_row[BROKER_GROUP_COLUMN]
            highest_ulr_value = highest_row["WEIGHTED_GW_ULR_NORMALISED"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Broker Gross Written Premium", format_currency(total_gwp))
    col2.metric("Number of Broker Groups", f"{broker_count:,}")
    col3.metric("Top Broker by Premium", top_broker)
    col4.metric(
        "Highest Weighted GW ULR Broker",
        highest_ulr_broker,
        delta=format_ulr(highest_ulr_value) if highest_ulr_value is not None else None,
    )


def plot_broker_ranking_bar_race(premium_df, top_n):
    """Create an animated horizontal broker premium ranking chart."""
    if premium_df.empty:
        return None

    top_brokers = _top_brokers(premium_df, PREMIUM_COLUMN, top_n)
    df = premium_df[premium_df[BROKER_GROUP_COLUMN].isin(top_brokers)].copy()
    df_period = _aggregate_broker_premium_period_metrics(df)
    if df_period.empty:
        st.warning("No broker premium ranking data is available for the selected filters.")
        return None

    periods = _period_lookup_frame(df_period)
    brokers = top_brokers
    display_n = len(brokers)
    full_grid = (
        periods.assign(KEY=1)
        .merge(pd.DataFrame({BROKER_GROUP_COLUMN: brokers, "KEY": 1}), on="KEY")
        .drop(columns="KEY")
    )

    df_full = full_grid.merge(
        df_period,
        on=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PERIOD_LABEL_COLUMN,
            BROKER_GROUP_COLUMN,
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

    period_list = periods[PERIOD_STR_COLUMN].tolist()
    if not period_list:
        return None

    date_lookup = dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))
    frames_data = _build_interpolated_bar_frames(
        df_full, period_list, date_lookup, brokers, steps_between_periods=12
    )
    race_df = pd.concat(frames_data, ignore_index=True)
    race_df = race_df[race_df["Y_POS"] > 0].copy()
    if race_df.empty:
        st.warning("No positive premium values are available for the ranking chart.")
        return None

    broker_colors = _broker_color_map(brokers)
    max_x = max(race_df[PREMIUM_COLUMN].max() * 1.25, 1)
    tick_vals = _premium_tick_values(max_x)
    tick_text = ["0" if v == 0 else format_currency(v) for v in tick_vals]
    frame_ids = race_df["FRAME_ID"].drop_duplicates().tolist()
    period_frame_map = {period: f"{period}_00" for period in period_list}

    initial_frame = frame_ids[0]
    initial_df = race_df[race_df["FRAME_ID"] == initial_frame].sort_values("Y_POS")
    fig = go.Figure()
    fig.add_trace(_bar_race_trace(initial_df, broker_colors))

    frames = []
    for frame_id in frame_ids:
        temp = race_df[race_df["FRAME_ID"] == frame_id].sort_values("Y_POS")
        period_label = temp[PERIOD_LABEL_COLUMN].iloc[0]
        frames.append(
            go.Frame(
                name=frame_id,
                data=[_bar_race_trace(temp, broker_colors)],
                layout=go.Layout(
                    annotations=[_period_watermark(period_label, x=0.84, y=0.13, size=72)],
                    title_text=(
                        "Broker Gross Written Premium Ranking Over Time"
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

    initial_period_label = initial_df[PERIOD_LABEL_COLUMN].iloc[0]
    fig.update_layout(
        title=f"Broker Gross Written Premium Ranking Over Time - {initial_period_label}",
        template="plotly_white",
        autosize=True,
        height=900,
        font=dict(color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=80, r=80, t=95, b=125),
        xaxis=dict(
            title=dict(text="Gross Written Premium USD", font=dict(size=16, color="#111827")),
            range=[0, max_x],
            tickvals=tick_vals,
            ticktext=tick_text,
            showgrid=True,
            gridcolor="#e5e7eb",
            gridwidth=1,
            zeroline=False,
            domain=[0.04, 0.98],
            tickfont=dict(size=14, color="#111827"),
            ticks="outside",
            ticklen=8,
            tickwidth=1,
            tickcolor="#6b7280",
        ),
        yaxis=dict(
            title="",
            range=[0.3, display_n + 0.8],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
        ),
        annotations=[_period_watermark(initial_period_label, x=0.84, y=0.13, size=72)],
        updatemenus=[_animation_buttons(frame_ids, y=-0.11, frame_duration=150)],
        sliders=[_period_slider(slider_steps)],
        showlegend=False,
    )
    return fig


def plot_broker_premium_trend(premium_df, top_n):
    """Create the animated Top N broker premium trend chart."""
    if premium_df.empty:
        return None

    brokers = _top_brokers(premium_df, PREMIUM_COLUMN, top_n)
    df = premium_df[premium_df[BROKER_GROUP_COLUMN].isin(brokers)].copy()
    df_period = _aggregate_broker_premium_period_metrics(df)
    df_period = df_period.sort_values([PERIOD_DATE_COLUMN, BROKER_GROUP_COLUMN])
    if df_period.empty:
        st.warning("No premium trend data is available for the selected Top N brokers.")
        return None

    periods = _period_lookup_frame(df_period)
    period_list = periods[PERIOD_STR_COLUMN].tolist()
    if not period_list:
        return None

    date_lookup = dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))
    broker_colors = _broker_color_map(brokers)
    initial_period = period_list[0]
    initial_date = date_lookup[initial_period]
    initial_label = pd.to_datetime(initial_date).strftime("%b %Y")
    initial_df = df_period[df_period[PERIOD_DATE_COLUMN] <= initial_date].copy()

    fig = go.Figure()
    for broker in brokers:
        temp = initial_df[initial_df[BROKER_GROUP_COLUMN] == broker].copy()
        fig.add_trace(_premium_line_trace(temp, broker, broker_colors))

    frames = []
    for period in period_list:
        current_date = date_lookup[period]
        period_label = pd.to_datetime(current_date).strftime("%b %Y")
        frame_traces = []
        for broker in brokers:
            temp = df_period[
                (df_period[BROKER_GROUP_COLUMN] == broker)
                & (df_period[PERIOD_DATE_COLUMN] <= current_date)
            ].copy()
            frame_traces.append(_premium_line_trace(temp, broker, broker_colors))

        frames.append(
            go.Frame(
                name=period,
                data=frame_traces,
                layout=go.Layout(
                    title_text=(
                        f"Top {len(brokers)} Broker Group Gross Written Premium Trend"
                        f" - {period_label}"
                    ),
                    annotations=[_period_watermark(period_label, x=0.82, y=0.15, size=70)],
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
                    [period],
                    {
                        "frame": {"duration": 500, "redraw": True},
                        "mode": "immediate",
                        "transition": {"duration": 500},
                    },
                ],
            }
        )

    min_y = df_period[PREMIUM_COLUMN].min()
    max_y = df_period[PREMIUM_COLUMN].max()
    y_tick_vals = [
        1_000,
        5_000,
        10_000,
        25_000,
        50_000,
        100_000,
        250_000,
        500_000,
        1_000_000,
        5_000_000,
        10_000_000,
        25_000_000,
        50_000_000,
        100_000_000,
        250_000_000,
        500_000_000,
        1_000_000_000,
        2_000_000_000,
        3_000_000_000,
        4_000_000_000,
        5_000_000_000,
    ]
    y_tick_vals = [v for v in y_tick_vals if min_y * 0.5 <= v <= max_y * 1.3]
    if not y_tick_vals:
        y_tick_vals = _premium_tick_values(max_y * 1.25)[1:]
    y_tick_text = [format_currency(v) for v in y_tick_vals]

    fig.update_layout(
        title=f"Top {len(brokers)} Broker Group Gross Written Premium Trend - {initial_label}",
        template="plotly_white",
        autosize=True,
        height=850,
        font=dict(color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=110, r=220, t=95, b=130),
        xaxis=dict(
            title=dict(text="Accounting Period", font=dict(size=16, color="#111827")),
            range=[df_period[PERIOD_DATE_COLUMN].min(), df_period[PERIOD_DATE_COLUMN].max()],
            tickmode="array",
            tickvals=periods[PERIOD_DATE_COLUMN],
            ticktext=[
                pd.to_datetime(date_value).strftime("%b %Y")
                for date_value in periods[PERIOD_DATE_COLUMN]
            ],
            tickangle=0,
            showgrid=True,
            gridcolor="#e5e7eb",
            gridwidth=1,
            tickfont=dict(size=13, color="#111827"),
        ),
        yaxis=dict(
            title=dict(text="Gross Written Premium USD", font=dict(size=16, color="#111827")),
            type="log",
            range=[np.log10(max(min_y * 0.8, 1)), np.log10(max_y * 1.25)],
            tickmode="array",
            tickvals=y_tick_vals,
            ticktext=y_tick_text,
            showgrid=True,
            gridcolor="#e5e7eb",
            gridwidth=1,
            tickfont=dict(size=14, color="#111827"),
        ),
        annotations=[_period_watermark(initial_label, x=0.82, y=0.15, size=70)],
        legend=dict(
            title=dict(text="Broker Group", font=dict(size=14, color="#111827")),
            x=1.02,
            y=1,
            font=dict(size=13, color="#111827"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#e5e7eb",
            borderwidth=1,
        ),
        updatemenus=[_animation_buttons(period_list, y=-0.13, frame_duration=700)],
        sliders=[_period_slider(slider_steps)],
    )
    return fig


def plot_broker_lr_faceted_bubble(lr_df, top_n, selected_ulr_types):
    """Create one combined faceted bubble chart for all selected weighted ULR types."""
    if lr_df.empty:
        return None

    available_ulrs = [col for col in ULR_COLUMNS if col in lr_df.columns]
    if not available_ulrs:
        st.warning("No weighted ULR columns are available for the bubble chart.")
        return None

    selected_labels = selected_ulr_types or [ULR_LABELS[col] for col in available_ulrs]
    selected_ulr_columns = [
        col for col in available_ulrs if ULR_LABELS.get(col, col) in selected_labels
    ]
    if not selected_ulr_columns:
        st.warning("Select at least one ULR type to display.")
        return None

    top_brokers = _top_brokers(lr_df, LR_PREMIUM_COLUMN, top_n)
    chart_df = lr_df[lr_df[BROKER_GROUP_COLUMN].isin(top_brokers)].copy()
    if chart_df.empty:
        st.warning("No broker loss ratio data is available for the selected filters.")
        return None

    long_df = chart_df.melt(
        id_vars=[
            BROKER_GROUP_COLUMN,
            PERIOD_STR_COLUMN,
            PERIOD_LABEL_COLUMN,
            PERIOD_DATE_COLUMN,
            LR_PREMIUM_COLUMN,
        ],
        value_vars=selected_ulr_columns,
        var_name="ULR_TYPE",
        value_name="WEIGHTED_ULR",
    )
    long_df["ULR_TYPE"] = long_df["ULR_TYPE"].map(ULR_LABELS).fillna(long_df["ULR_TYPE"])
    long_df = long_df.dropna(subset=["WEIGHTED_ULR"])
    if long_df.empty:
        st.warning("No loss ratio data is available for the selected ULR filters.")
        return None

    long_df["WEIGHTED_ULR"] = _normalise_ulr_series(long_df["WEIGHTED_ULR"])
    long_df["ULR_DISPLAY"] = long_df["WEIGHTED_ULR"].map(format_ulr)
    long_df["PREMIUM_DISPLAY"] = long_df[LR_PREMIUM_COLUMN].map(format_currency)
    long_df, period_order = _add_ordered_animation_period(long_df)

    lr_type_order = [label for label in ULR_LABELS.values() if label in selected_labels]
    broker_order = (
        chart_df.groupby(BROKER_GROUP_COLUMN)[LR_PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=False)
        .index
        .tolist()
    )

    fig = px.scatter(
        long_df,
        x="WEIGHTED_ULR",
        y=BROKER_GROUP_COLUMN,
        size=LR_PREMIUM_COLUMN,
        color=LR_PREMIUM_COLUMN,
        facet_col="ULR_TYPE",
        facet_col_wrap=2,
        animation_frame=PERIOD_STR_COLUMN,
        animation_group=BROKER_GROUP_COLUMN,
        size_max=52,
        color_continuous_scale="Viridis",
        hover_name=BROKER_GROUP_COLUMN,
        hover_data={
            PERIOD_LABEL_COLUMN: True,
            "ULR_TYPE": True,
            "ULR_DISPLAY": True,
            "PREMIUM_DISPLAY": True,
            "WEIGHTED_ULR": False,
            LR_PREMIUM_COLUMN: False,
            "ANIMATION_PERIOD": False,
        },
        category_orders={
            BROKER_GROUP_COLUMN: broker_order,
            "ULR_TYPE": lr_type_order,
            PERIOD_STR_COLUMN: sorted(long_df[PERIOD_STR_COLUMN].unique()),
        },
        title="Broker Premium Analysis by All Four Weighted Loss Ratios Over Time",
    )
    fig.update_layout(
        template="plotly_white",
        height=850,
        xaxis_title="Weighted ULR",
        yaxis_title="Broker Group",
        coloraxis_colorbar_title="Premium",
        font=dict(size=14, color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=260, r=80, t=95, b=90),
    )
    fig.for_each_xaxis(
        lambda axis: axis.update(
            tickformat=".0%",
            title_font=dict(size=16, color="#111827"),
            tickfont=dict(size=13, color="#111827"),
            gridcolor="#e5e7eb",
            zerolinecolor="#d1d5db",
        )
    )
    fig.for_each_yaxis(
        lambda axis: axis.update(
            title_font=dict(size=16, color="#111827"),
            tickfont=dict(size=12, color="#111827"),
            gridcolor="#e5e7eb",
            zerolinecolor="#d1d5db",
            categoryorder="array",
            categoryarray=broker_order,
            automargin=True,
        )
    )
    fig.for_each_annotation(
        lambda annotation: annotation.update(
            text=annotation.text.split("=")[-1],
            font=dict(size=14, color="#111827"),
        )
    )
    fig.update_coloraxes(
        colorbar=dict(
            title=dict(text="Premium", font=dict(size=14, color="#111827")),
            tickfont=dict(size=13, color="#111827"),
        )
    )
    if fig.layout.sliders:
        fig.layout.sliders[0].currentvalue = {
            "prefix": "Accounting Period: ",
            "font": {"size": 15, "color": "#1f2937"},
        }
        fig.layout.sliders[0].pad = {"t": 60}
    return fig


def render_broker_page():
    _apply_page_style()

    st.title("Broker Analysis")
    st.caption(
        "Monitor broker-level premium movement and weighted loss ratio behaviour over accounting periods."
    )

    premium_df = prepare_broker_premium_data(
        load_dataiku_dataset(BROKER_PREMIUM_DATASET)
    )
    lr_df = prepare_broker_lr_data(load_dataiku_dataset(BROKER_LR_DATASET))

    if premium_df.empty and lr_df.empty:
        st.stop()

    period_options = _period_options(premium_df, lr_df)
    latest_period = period_options[-1][0] if period_options else None
    period_labels = {period: label for period, label in period_options}

    st.sidebar.header("Broker Filters")
    top_n = st.sidebar.slider("Top N broker groups", min_value=5, max_value=25, value=10)

    selected_period = latest_period
    if period_options:
        selected_period = st.sidebar.selectbox(
            "Accounting period",
            options=[period for period, _ in period_options],
            index=len(period_options) - 1,
            format_func=lambda period: period_labels.get(period, period),
        )

    available_ulr_labels = [
        ULR_LABELS[col] for col in ULR_COLUMNS if col in lr_df.columns
    ]
    selected_ulr_types = st.sidebar.multiselect(
        "ULR types for bubble chart",
        options=available_ulr_labels,
        default=available_ulr_labels,
    )

    with st.container():
        st.subheader("Key Metrics")
        create_broker_kpis(premium_df, lr_df, selected_period)

    with st.container():
        st.subheader("Broker Gross Written Premium Ranking Over Time")
        ranking_fig = plot_broker_ranking_bar_race(premium_df, top_n)
        if ranking_fig:
            st.plotly_chart(ranking_fig, use_container_width=True)
        st.caption("Shows which broker groups dominate premium over time.")

    with st.container():
        st.subheader("Broker Gross Written Premium Trend Over Time")
        trend_fig = plot_broker_premium_trend(premium_df, top_n)
        if trend_fig:
            st.plotly_chart(trend_fig, use_container_width=True)
        st.caption(
            "Shows how gross written premium changes across the top broker groups over accounting periods."
        )

    with st.container():
        st.subheader("Broker Loss Ratio Diagnostic")
        lr_fig = plot_broker_lr_faceted_bubble(lr_df, top_n, selected_ulr_types)
        if lr_fig:
            st.plotly_chart(lr_fig, use_container_width=True)
        st.caption(
            "Shows whether high-premium broker groups also have high or low weighted loss ratios."
        )

    with st.container():
        st.subheader("Broker Insights")
        st.info(_broker_insight_text(premium_df, lr_df, selected_period))
        broker_manual_notes = st.text_area(
            "Add broker notes",
            value="",
            placeholder="Add any manual notes, stakeholder comments, or investigation points here...",
            height=120,
            key="broker_manual_notes",
        )
        if broker_manual_notes.strip():
            st.info(broker_manual_notes)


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


def _uppercase_columns(df):
    cleaned = df.copy()
    cleaned.columns = [str(col).upper().strip() for col in cleaned.columns]
    if "UNNAMED: 0" in cleaned.columns:
        cleaned = cleaned.drop(columns=["UNNAMED: 0"])
    return cleaned


def _clean_broker_text(value):
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text == "":
        return ""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.upper().replace("&", " AND ")
    text = re.sub(r"\bT\s*/\s*A\b", " TRADING AS ", text)
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _fallback_broker_name(raw_name):
    name = _clean_broker_text(raw_name)
    if name in ["", "NAN", "NONE", "UNKNOWN", "NOT AVAILABLE"]:
        return "Others / Unknown"

    name = re.sub(
        r"\b("
        r"LIMITED|LTD|LLP|LLC|INCORPORATED|INC|PLC|P L C|"
        r"CORPORATION|CORPERATION|CORP|COMPANY|CO|"
        r"GROUP|HOLDINGS?|"
        r"BV|B V|NV|N V|SA|S A|SAS|S A S|SRL|S R L|"
        r"SPRL|S P R L|SPA|S P A|GMBH|G M B H|AG|A G|"
        r"AS|A S|AB|A B|APS|A P S|PTE|P T E|PTY|P T Y|"
        r"DAC|UADBB|SARL|S A R L"
        r")\b",
        " ",
        name,
    )
    name = re.sub(r"\b(UK BRANCH|LONDON BRANCH)\b", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    if name == "":
        return "Others / Unknown"

    output = name.title()
    acronym_fixes = {
        "Bms": "BMS",
        "Uib": "UIB",
        "Ajg": "AJG",
        "Jlt": "JLT",
        "Crc": "CRC",
        "Rt": "RT",
        "Wtw": "WTW",
        "Bdb": "BDB",
        "Psc": "PSC",
        "Hwi": "HWI",
        "Lpr": "LPR",
    }
    for wrong, correct in acronym_fixes.items():
        output = re.sub(rf"\b{wrong}\b", correct, output)
    return output


def _broker_source_column(df):
    if BROKER_COLUMN in df.columns:
        return BROKER_COLUMN
    if BROKER_GROUP_COLUMN in df.columns:
        return BROKER_GROUP_COLUMN
    st.error(f"Missing required broker column: {BROKER_COLUMN}")
    return None


def _missing_columns(df, required_columns):
    return [col for col in required_columns if col not in df.columns]


def _ensure_count_columns(df):
    for count_column in [POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        if count_column in df.columns:
            df[count_column] = pd.to_numeric(df[count_column], errors="coerce").fillna(0)
        else:
            df[count_column] = 0


def _aggregate_broker_premium_period_metrics(df):
    if df.empty:
        return df.copy()
    group_columns = [
        BROKER_GROUP_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
    ]
    return (
        df.groupby(group_columns, dropna=False, as_index=False)
        .agg(
            **{
                PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum"),
                POLICY_COUNT_COLUMN: (POLICY_COUNT_COLUMN, "sum"),
                ROW_COUNT_COLUMN: (ROW_COUNT_COLUMN, "sum"),
            }
        )
        .sort_values([PERIOD_DATE_COLUMN, PREMIUM_COLUMN], ascending=[True, False])
    )


def _top_brokers(df, premium_column, top_n):
    if df.empty or premium_column not in df.columns or BROKER_GROUP_COLUMN not in df.columns:
        return []
    return (
        df.groupby(BROKER_GROUP_COLUMN, as_index=False)[premium_column]
        .sum()
        .sort_values(premium_column, ascending=False)
        .head(top_n)[BROKER_GROUP_COLUMN]
        .tolist()
    )


def _period_lookup_frame(df):
    return (
        df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .drop_duplicates()
        .sort_values(PERIOD_DATE_COLUMN)
    )


def _add_ordered_animation_period(df):
    ordered_periods = (
        df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN]]
        .drop_duplicates()
        .sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    )
    period_order = ordered_periods[PERIOD_LABEL_COLUMN].tolist()
    cleaned = df.copy()
    cleaned["ANIMATION_PERIOD"] = pd.Categorical(
        cleaned[PERIOD_LABEL_COLUMN],
        categories=period_order,
        ordered=True,
    )
    cleaned = cleaned.sort_values(["ANIMATION_PERIOD", PERIOD_DATE_COLUMN])
    return cleaned, period_order


def _build_interpolated_bar_frames(
    df_full, period_list, date_lookup, brokers, steps_between_periods
):
    frames_data = []

    for i in range(len(period_list) - 1):
        p1 = period_list[i]
        p2 = period_list[i + 1]

        d1 = df_full[df_full[PERIOD_STR_COLUMN] == p1].set_index(BROKER_GROUP_COLUMN)
        d2 = df_full[df_full[PERIOD_STR_COLUMN] == p2].set_index(BROKER_GROUP_COLUMN)
        d1 = d1.reindex(brokers).fillna(0)
        d2 = d2.reindex(brokers).fillna(0)

        for step in range(steps_between_periods):
            t = step / steps_between_periods
            temp = pd.DataFrame(
                {
                    BROKER_GROUP_COLUMN: brokers,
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
            temp[PERIOD_LABEL_COLUMN] = pd.to_datetime(date_lookup[p1]).strftime("%b %Y")
            frames_data.append(temp)

    last_period = period_list[-1]
    last_temp = df_full[df_full[PERIOD_STR_COLUMN] == last_period].copy()
    last_temp = last_temp.set_index(BROKER_GROUP_COLUMN).reindex(brokers).fillna(0).reset_index()
    last_temp["FRAME_ID"] = f"{last_period}_00"
    last_temp[PERIOD_LABEL_COLUMN] = pd.to_datetime(date_lookup[last_period]).strftime(
        "%b %Y"
    )
    frames_data.append(
        last_temp[
            [
                BROKER_GROUP_COLUMN,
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


def _broker_color_map(brokers):
    palette = (
        px.colors.qualitative.Bold
        + px.colors.qualitative.Set3
        + px.colors.qualitative.Pastel
        + px.colors.qualitative.Safe
    )
    return {broker: palette[i % len(palette)] for i, broker in enumerate(brokers)}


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


def _bar_race_trace(df, broker_colors):
    return go.Bar(
        x=df[PREMIUM_COLUMN],
        y=df["Y_POS"],
        orientation="h",
        marker=dict(
            color=[broker_colors[broker] for broker in df[BROKER_GROUP_COLUMN]],
            line=dict(color="rgba(255,255,255,0.9)", width=1),
        ),
        width=0.78,
        text=[
            f"<b>{broker}</b>  {format_currency(value)}"
            for broker, value in zip(df[BROKER_GROUP_COLUMN], df[PREMIUM_COLUMN])
        ],
        textposition="outside",
        textfont=dict(size=13, color="#12304f"),
        cliponaxis=False,
        customdata=np.stack(
            [
                df[BROKER_GROUP_COLUMN],
                df[POLICY_COUNT_COLUMN],
                df[ROW_COUNT_COLUMN],
                df[PERIOD_LABEL_COLUMN],
            ],
            axis=-1,
        ),
        hovertemplate=(
            "Broker Group: %{customdata[0]}<br>"
            "Period: %{customdata[3]}<br>"
            "Gross Written Premium USD: $%{x:,.0f}<br>"
            "Policy Count: %{customdata[1]:,.0f}<br>"
            "Row Count: %{customdata[2]:,.0f}"
            "<extra></extra>"
        ),
    )


def _premium_line_trace(df, broker, broker_colors):
    return go.Scatter(
        x=df[PERIOD_DATE_COLUMN],
        y=df[PREMIUM_COLUMN],
        mode="lines+markers",
        name=broker,
        line=dict(color=broker_colors[broker], width=3),
        marker=dict(size=8, color=broker_colors[broker]),
        customdata=df[
            [
                PERIOD_STR_COLUMN,
                PREMIUM_COLUMN,
                POLICY_COUNT_COLUMN,
                ROW_COUNT_COLUMN,
            ]
        ],
        hovertemplate=(
            "<b>%{fullData.name}</b><br>"
            "Accounting Period: %{customdata[0]}<br>"
            "Gross Written Premium USD: $%{customdata[1]:,.0f}<br>"
            "Policy Count: %{customdata[2]:,.0f}<br>"
            "Row Count: %{customdata[3]:,.0f}"
            "<extra></extra>"
        ),
    )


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
            "font": {"size": 15, "color": "#1f2937"},
        },
        "pad": {"t": 60},
        "x": 0.08,
        "len": 0.86,
        "font": {"size": 12, "color": "#111827"},
        "steps": slider_steps,
    }


def _normalise_ulr_value(value):
    value = float(value)
    return value / 100 if abs(value) > 3 else value


def _normalise_ulr_series(series):
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.where(numeric.abs() <= 3, numeric / 100)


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

    periods = pd.concat(period_frames, ignore_index=True).dropna(subset=[PERIOD_STR_COLUMN])
    periods = periods.drop_duplicates(subset=[PERIOD_STR_COLUMN])
    periods = periods.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
    return list(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_LABEL_COLUMN]))


def _insight_bullets(items):
    escaped_items = [item.replace("$", "\\$") for item in items]
    return "\n\n".join(f"- {item}" for item in escaped_items)


def _broker_insight_text(premium_df, lr_df, selected_period):
    period = selected_period or _latest_period(premium_df)
    period_premium_df = _filter_period(premium_df, period)
    period_lr_df = _filter_period(lr_df, period)

    if period_premium_df.empty:
        return "Broker insights are not available for the selected accounting period."

    period_display = (
        period_premium_df[PERIOD_LABEL_COLUMN].iloc[0]
        if PERIOD_LABEL_COLUMN in period_premium_df.columns
        else period
    )
    broker_totals = (
        period_premium_df.groupby(BROKER_GROUP_COLUMN, as_index=False)[PREMIUM_COLUMN]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)
    )
    top_row = broker_totals.iloc[0]
    top_broker = top_row[BROKER_GROUP_COLUMN]
    top_premium = top_row[PREMIUM_COLUMN]
    total_premium = broker_totals[PREMIUM_COLUMN].sum()
    top_five_share = (
        broker_totals.head(5)[PREMIUM_COLUMN].sum() / total_premium
        if total_premium > 0
        else 0
    )

    highest_ulr_text = "Highest weighted GW ULR: not available for the selected period"
    if not period_lr_df.empty and "WEIGHTED_GW_ULR" in period_lr_df.columns:
        ulr_rows = period_lr_df[
            (period_lr_df[LR_PREMIUM_COLUMN] > 0)
            & period_lr_df["WEIGHTED_GW_ULR"].notna()
        ].copy()
        if not ulr_rows.empty:
            ulr_rows["WEIGHTED_GW_ULR_NORMALISED"] = _normalise_ulr_series(
                ulr_rows["WEIGHTED_GW_ULR"]
            )
            highest = ulr_rows.sort_values(
                "WEIGHTED_GW_ULR_NORMALISED", ascending=False
            ).iloc[0]
            highest_ulr_text = (
                f"Highest weighted GW ULR: {highest[BROKER_GROUP_COLUMN]} "
                f"at {format_ulr(highest['WEIGHTED_GW_ULR_NORMALISED'])}"
            )

    if top_five_share >= 0.70:
        concentration_interpretation = (
            "premium is highly concentrated across the largest broker groups"
        )
    elif top_five_share >= 0.50:
        concentration_interpretation = (
            "premium is moderately concentrated across the largest broker groups"
        )
    else:
        concentration_interpretation = (
            "premium is less concentrated across the largest broker groups"
        )

    return _insight_bullets(
        [
            f"Period: {period_display}",
            (
                f"Largest broker group by premium: {top_broker} "
                f"with {format_currency(top_premium)}"
            ),
            highest_ulr_text,
            (
                f"Top five broker group share: {top_five_share:.1%} of premium, "
                f"suggesting {concentration_interpretation}"
            ),
            (
                "Smaller broker groups may show more volatile ULRs because individual "
                "movements have a larger proportional effect"
            ),
        ]
    )
