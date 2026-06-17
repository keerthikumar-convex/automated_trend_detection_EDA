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
RESERVING_SEGMENT_COLUMN = "RESERVING_SEGMENT"
PERIOD_COLUMN = "ACCOUNTING_PERIOD"
PERIOD_STR_COLUMN = "ACCOUNTING_PERIOD_STR"
PERIOD_DATE_COLUMN = "ACCOUNTING_PERIOD_DATE"
PERIOD_LABEL_COLUMN = "ACCOUNTING_PERIOD_LABEL"
PREMIUM_COLUMN = "GROSS_WRITTEN_PREMIUM"
LR_PREMIUM_COLUMN = "TOTAL_PREMIUM"
POLICY_COUNT_COLUMN = "POLICY_COUNT"
ROW_COUNT_COLUMN = "ROW_COUNT"
RAW_BROKER_NAME_COUNT_COLUMN = "RAW_BROKER_NAME_COUNT"
RAW_BROKER_NAME_EXAMPLES_COLUMN = "RAW_BROKER_NAME_EXAMPLES"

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

ULR_SHORT_LABELS = {
    "WEIGHTED_GW_ULR": "GW",
    "WEIGHTED_GE_ULR": "GE",
    "WEIGHTED_NW_ULR": "NW",
    "WEIGHTED_NE_ULR": "NE",
}

SEGMENT_STACK_BUCKETS = [
    "Top 1 Segment",
    "Top 2 Segment",
    "Top 3 Segment",
    "Remaining",
]

INSIGHT_MATERIALITY_SHARE = 0.01
INSIGHT_HIGH_ULR = 0.70
INSIGHT_MONITOR_ULR = 0.60
INSIGHT_LOW_ULR = 0.60
INSIGHT_VERY_HIGH_ULR = 1.00
INSIGHT_LOW_PREMIUM_SHARE = 0.005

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


def _standardise_broker_series(series):
    names = series.astype("string").str.strip()
    unique_names = names.dropna().drop_duplicates()
    broker_group_lookup = {
        raw_name: standardise_broker_name(raw_name) for raw_name in unique_names
    }
    return names.map(broker_group_lookup).fillna("Others / Unknown")


def _normalise_broker_group_series(series):
    groups = series.astype("string").str.strip()
    missing_group = (
        groups.fillna("")
        .str.strip()
        .str.upper()
        .isin(["", "NAN", "NONE", "UNKNOWN", "NOT AVAILABLE", "<NA>"])
    )
    return groups.mask(missing_group, "Others / Unknown").fillna("Others / Unknown")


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

    if BROKER_COLUMN in cleaned.columns:
        cleaned[BROKER_COLUMN] = cleaned[BROKER_COLUMN].astype("string").str.strip()

    if BROKER_GROUP_COLUMN in cleaned.columns:
        cleaned[BROKER_GROUP_COLUMN] = _normalise_broker_group_series(
            cleaned[BROKER_GROUP_COLUMN]
        )
    else:
        cleaned[BROKER_GROUP_COLUMN] = _standardise_broker_series(cleaned[broker_source])
    _normalise_reserving_segment_column(cleaned)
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

    return _aggregate_broker_premium_period_metrics(
        cleaned, include_reserving_segment=True
    )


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

    if BROKER_COLUMN in cleaned.columns:
        cleaned[BROKER_COLUMN] = cleaned[BROKER_COLUMN].astype("string").str.strip()

    if BROKER_GROUP_COLUMN in cleaned.columns:
        cleaned[BROKER_GROUP_COLUMN] = _normalise_broker_group_series(
            cleaned[BROKER_GROUP_COLUMN]
        )
    else:
        cleaned[BROKER_GROUP_COLUMN] = _standardise_broker_series(cleaned[broker_source])
    _normalise_reserving_segment_column(cleaned)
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
    if RESERVING_SEGMENT_COLUMN in cleaned.columns:
        group_columns.append(RESERVING_SEGMENT_COLUMN)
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


@_cache_data_decorator
def load_prepared_broker_premium_data():
    return prepare_broker_premium_data(load_dataiku_dataset(BROKER_PREMIUM_DATASET))


@_cache_data_decorator
def load_prepared_broker_lr_data():
    return prepare_broker_lr_data(load_dataiku_dataset(BROKER_LR_DATASET))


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


@_cache_data_decorator
def plot_broker_ranking_bar_race(premium_df, top_n, selected_period=None):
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
        df_full, period_list, date_lookup, brokers, steps_between_periods=6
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

    initial_period = _initial_animation_period(period_list, selected_period)
    initial_frame = period_frame_map.get(initial_period, frame_ids[0])
    active_period_index = period_list.index(initial_period)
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
        sliders=[_period_slider(slider_steps, active=active_period_index)],
        showlegend=False,
    )
    return fig


@_cache_data_decorator
def plot_broker_segment_stacked_ranking(premium_df, top_n, selected_period=None):
    """Create an animated broker ranking chart stacked by reserving segment."""
    if premium_df.empty or RESERVING_SEGMENT_COLUMN not in premium_df.columns:
        return None

    stack_df, brokers = _prepare_broker_segment_stack_data(premium_df, top_n)
    if stack_df.empty or not brokers:
        st.warning("No broker segment premium data is available for the ranking chart.")
        return None

    periods = _period_lookup_frame(stack_df)
    period_list = periods[PERIOD_STR_COLUMN].tolist()
    if not period_list:
        return None

    display_n = len(brokers)
    bucket_order = [
        bucket
        for bucket in SEGMENT_STACK_BUCKETS
        if bucket in stack_df["SEGMENT_STACK_BUCKET"].unique()
    ]
    if not bucket_order:
        return None

    broker_colors = _broker_color_map(brokers)
    broker_stack_colors = {
        broker: _broker_stack_shades(base_color)
        for broker, base_color in broker_colors.items()
    }

    broker_period_totals = (
        stack_df.groupby(
            [
                BROKER_GROUP_COLUMN,
                PERIOD_STR_COLUMN,
                PERIOD_DATE_COLUMN,
                PERIOD_LABEL_COLUMN,
            ],
            as_index=False,
        )[PREMIUM_COLUMN]
        .sum()
        .rename(columns={PREMIUM_COLUMN: "BROKER_PERIOD_PREMIUM"})
    )
    full_totals = (
        periods.assign(KEY=1)
        .merge(pd.DataFrame({BROKER_GROUP_COLUMN: brokers, "KEY": 1}), on="KEY")
        .drop(columns="KEY")
        .merge(
            broker_period_totals,
            on=[
                BROKER_GROUP_COLUMN,
                PERIOD_STR_COLUMN,
                PERIOD_DATE_COLUMN,
                PERIOD_LABEL_COLUMN,
            ],
            how="left",
        )
    )
    full_totals["BROKER_PERIOD_PREMIUM"] = full_totals[
        "BROKER_PERIOD_PREMIUM"
    ].fillna(0)
    full_totals["RANK"] = full_totals.groupby(PERIOD_STR_COLUMN)[
        "BROKER_PERIOD_PREMIUM"
    ].rank(method="first", ascending=False)
    full_totals["Y_POS"] = display_n + 1 - full_totals["RANK"]
    full_totals = full_totals[full_totals["RANK"] <= display_n].copy()

    bucket_segment_lookup = (
        stack_df.sort_values(["SEGMENT_STACK_ORDER", "RESERVING_SEGMENT_DISPLAY"])
        .drop_duplicates([BROKER_GROUP_COLUMN, "SEGMENT_STACK_BUCKET"])
        .set_index([BROKER_GROUP_COLUMN, "SEGMENT_STACK_BUCKET"])[
            "RESERVING_SEGMENT_DISPLAY"
        ]
        .to_dict()
    )
    segment_lookup_rows = [
        {
            BROKER_GROUP_COLUMN: broker,
            "SEGMENT_STACK_BUCKET": bucket,
            "RESERVING_SEGMENT_DISPLAY": bucket_segment_lookup.get(
                (broker, bucket),
                "Remaining reserving segments"
                if bucket == "Remaining"
                else "No premium in this bucket",
            ),
        }
        for broker in brokers
        for bucket in bucket_order
    ]
    segment_lookup = pd.DataFrame(segment_lookup_rows)

    full_grid = (
        full_totals.assign(KEY=1)
        .merge(pd.DataFrame({"SEGMENT_STACK_BUCKET": bucket_order, "KEY": 1}), on="KEY")
        .drop(columns="KEY")
        .merge(segment_lookup, on=[BROKER_GROUP_COLUMN, "SEGMENT_STACK_BUCKET"], how="left")
    )
    plot_df = full_grid.merge(
        stack_df[
            [
                BROKER_GROUP_COLUMN,
                PERIOD_STR_COLUMN,
                PERIOD_DATE_COLUMN,
                PERIOD_LABEL_COLUMN,
                "SEGMENT_STACK_BUCKET",
                PREMIUM_COLUMN,
                POLICY_COUNT_COLUMN,
                ROW_COUNT_COLUMN,
            ]
        ],
        on=[
            BROKER_GROUP_COLUMN,
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PERIOD_LABEL_COLUMN,
            "SEGMENT_STACK_BUCKET",
        ],
        how="left",
    )
    for col in [PREMIUM_COLUMN, POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        plot_df[col] = plot_df[col].fillna(0)
    plot_df["BROKER_PERIOD_SHARE"] = np.where(
        plot_df["BROKER_PERIOD_PREMIUM"] > 0,
        plot_df[PREMIUM_COLUMN] / plot_df["BROKER_PERIOD_PREMIUM"],
        0,
    )
    plot_df["BROKER_PERIOD_SHARE_DISPLAY"] = plot_df["BROKER_PERIOD_SHARE"].map(
        _format_share
    )
    plot_df["SEGMENT_STACK_ORDER"] = plot_df["SEGMENT_STACK_BUCKET"].map(
        {bucket: i for i, bucket in enumerate(SEGMENT_STACK_BUCKETS)}
    )
    plot_df = plot_df.sort_values(
        [PERIOD_DATE_COLUMN, "Y_POS", "SEGMENT_STACK_ORDER"]
    )

    max_x = max(full_totals["BROKER_PERIOD_PREMIUM"].max() * 1.25, 1)
    tick_vals = _premium_tick_values(max_x)
    tick_text = ["0" if v == 0 else format_currency(v) for v in tick_vals]
    date_lookup = dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))
    frame_ids = period_list

    initial_period = _initial_animation_period(period_list, selected_period)
    active_period_index = period_list.index(initial_period)
    initial_df = plot_df[plot_df[PERIOD_STR_COLUMN] == initial_period].copy()
    initial_totals = full_totals[
        full_totals[PERIOD_STR_COLUMN] == initial_period
    ].copy()
    initial_period_label = pd.to_datetime(date_lookup[initial_period]).strftime(
        "%b %Y"
    )

    fig = go.Figure()
    for bucket in bucket_order:
        temp = initial_df[initial_df["SEGMENT_STACK_BUCKET"] == bucket].sort_values(
            "Y_POS"
        )
        fig.add_trace(
            _broker_segment_stack_trace(
                temp,
                bucket,
                broker_stack_colors,
            )
        )

    frames = []
    for period in period_list:
        period_label = pd.to_datetime(date_lookup[period]).strftime("%b %Y")
        period_df = plot_df[plot_df[PERIOD_STR_COLUMN] == period].copy()
        period_totals = full_totals[full_totals[PERIOD_STR_COLUMN] == period].copy()
        frame_traces = []
        for bucket in bucket_order:
            temp = period_df[period_df["SEGMENT_STACK_BUCKET"] == bucket].sort_values(
                "Y_POS"
            )
            frame_traces.append(
                _broker_segment_stack_trace(
                    temp,
                    bucket,
                    broker_stack_colors,
                )
            )
        frames.append(
            go.Frame(
                name=period,
                data=frame_traces,
                layout=go.Layout(
                    annotations=_broker_segment_stack_annotations(
                        period_totals, period_label, max_x
                    ),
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
                    [period],
                    {
                        "frame": {"duration": 0, "redraw": True},
                        "mode": "immediate",
                        "transition": {"duration": 0},
                    },
                ],
            }
        )

    fig.update_layout(
        title=(
            "Broker Gross Written Premium Ranking Over Time"
            f" - {initial_period_label}"
        ),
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
        barmode="stack",
        annotations=_broker_segment_stack_annotations(
            initial_totals, initial_period_label, max_x
        ),
        updatemenus=[_animation_buttons(frame_ids, y=-0.11, frame_duration=200)],
        sliders=[_period_slider(slider_steps, active=active_period_index)],
        showlegend=False,
    )
    return fig


@_cache_data_decorator
def plot_broker_premium_trend(premium_df, top_n, selected_period=None):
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
    initial_period = _initial_animation_period(period_list, selected_period)
    active_period_index = period_list.index(initial_period)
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
        sliders=[_period_slider(slider_steps, active=active_period_index)],
    )
    return fig


@_cache_data_decorator
def plot_broker_lr_faceted_bubble(
    lr_df, top_n, selected_ulr_types, selected_period=None
):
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
    period_values = sorted(long_df[PERIOD_STR_COLUMN].unique())
    initial_period = _initial_animation_period(period_values, selected_period)
    active_period_index = period_values.index(initial_period)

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
            PERIOD_STR_COLUMN: period_values,
        },
        title="Broker Premium Analysis by All Four Weighted Loss Ratios Over Time",
    )
    fig = _figure_with_initial_animation_frame(fig, initial_period)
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
        fig.layout.sliders[0].active = active_period_index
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

    premium_df = load_prepared_broker_premium_data()
    lr_df = load_prepared_broker_lr_data()

    if premium_df.empty and lr_df.empty:
        st.stop()

    st.sidebar.header("Broker Filters")

    reserving_segment_options = _reserving_segment_options(premium_df)
    selected_reserving_segment = None
    if reserving_segment_options:
        selected_reserving_segment = st.sidebar.selectbox(
            "Reserving segment",
            options=["All reserving segments", *reserving_segment_options],
            index=0,
            key="broker_reserving_segment",
            help="Open the dropdown and type to search the available reserving segments.",
        )
        if selected_reserving_segment == "All reserving segments":
            selected_reserving_segment = None

    filtered_premium_df = _filter_reserving_segment(
        premium_df, selected_reserving_segment
    )
    filtered_lr_df = _filter_reserving_segment(lr_df, selected_reserving_segment)
    aggregated_premium_df = _aggregate_broker_premium_period_metrics(
        filtered_premium_df
    )
    aggregated_lr_df = _aggregate_broker_lr_period_metrics(filtered_lr_df)

    period_options = _period_options(aggregated_premium_df, aggregated_lr_df)
    latest_period = period_options[-1][0] if period_options else None
    period_labels = {period: label for period, label in period_options}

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
        create_broker_kpis(aggregated_premium_df, aggregated_lr_df, selected_period)

    with st.container():
        st.subheader("Broker Gross Written Premium Ranking Over Time")
        if (
            selected_reserving_segment is None
            and RESERVING_SEGMENT_COLUMN in filtered_premium_df.columns
        ):
            ranking_fig = plot_broker_segment_stacked_ranking(
                filtered_premium_df, top_n, selected_period
            )
            if ranking_fig is None:
                ranking_fig = plot_broker_ranking_bar_race(
                    aggregated_premium_df, top_n, selected_period
                )
        else:
            ranking_fig = plot_broker_ranking_bar_race(
                aggregated_premium_df, top_n, selected_period
            )
        if ranking_fig:
            st.plotly_chart(ranking_fig, use_container_width=True)
        st.caption("Shows which broker groups dominate premium over time.")

    with st.container():
        st.subheader("Broker Gross Written Premium Trend Over Time")
        trend_fig = plot_broker_premium_trend(
            aggregated_premium_df, top_n, selected_period
        )
        if trend_fig:
            st.plotly_chart(trend_fig, use_container_width=True)
        st.caption(
            "Shows how gross written premium changes across the top broker groups over accounting periods."
        )

    with st.container():
        st.subheader("Broker Loss Ratio Diagnostic")
        lr_fig = plot_broker_lr_faceted_bubble(
            aggregated_lr_df, top_n, selected_ulr_types, selected_period
        )
        if lr_fig:
            st.plotly_chart(lr_fig, use_container_width=True)
        st.caption(
            "Shows whether high-premium broker groups also have high or low weighted loss ratios."
        )

    with st.container():
        st.subheader("Broker Insights")
        st.info(
            _broker_insight_text(
                aggregated_premium_df,
                aggregated_lr_df,
                selected_period,
                selected_reserving_segment,
            )
        )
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
        div[data-baseweb="popover"] div,
        div[data-baseweb="popover"] ul,
        div[data-baseweb="menu"] div {
            background: #ffffff !important;
            color: #111827 !important;
        }
        div[data-baseweb="popover"] input,
        div[data-baseweb="select"] input {
            background: #ffffff !important;
            color: #111827 !important;
            caret-color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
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


def _normalise_reserving_segment_column(df):
    if RESERVING_SEGMENT_COLUMN not in df.columns:
        return
    df[RESERVING_SEGMENT_COLUMN] = (
        df[RESERVING_SEGMENT_COLUMN].astype("string").str.strip()
    )
    missing_segment = (
        df[RESERVING_SEGMENT_COLUMN]
        .fillna("")
        .str.strip()
        .str.upper()
        .isin(["UNKNOWN", "UNK", "NONE", "NULL", "N/A", "NA", "", "NAN", "<NA>", "MISSING"])
    )
    df.loc[missing_segment, RESERVING_SEGMENT_COLUMN] = "Unknown"


def _raw_broker_name_count(series):
    values = series.astype("string").str.strip()
    values = values[values.notna() & (values != "")]
    return values.nunique()


def _raw_broker_name_examples(series, limit=3):
    values = series.astype("string").str.strip()
    values = values[values.notna() & (values != "")]
    unique_values = sorted(values.unique().tolist())
    return ", ".join(unique_values[:limit])


def _aggregate_broker_premium_period_metrics(df, include_reserving_segment=False):
    if df.empty:
        return df.copy()
    group_columns = [
        BROKER_GROUP_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
    ]
    if include_reserving_segment and RESERVING_SEGMENT_COLUMN in df.columns:
        group_columns.append(RESERVING_SEGMENT_COLUMN)
    aggregations = {
        PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum"),
        POLICY_COUNT_COLUMN: (POLICY_COUNT_COLUMN, "sum"),
        ROW_COUNT_COLUMN: (ROW_COUNT_COLUMN, "sum"),
    }
    if BROKER_COLUMN in df.columns:
        aggregations[RAW_BROKER_NAME_COUNT_COLUMN] = (
            BROKER_COLUMN,
            _raw_broker_name_count,
        )
        aggregations[RAW_BROKER_NAME_EXAMPLES_COLUMN] = (
            BROKER_COLUMN,
            _raw_broker_name_examples,
        )
    elif RAW_BROKER_NAME_COUNT_COLUMN in df.columns:
        aggregations[RAW_BROKER_NAME_COUNT_COLUMN] = (
            RAW_BROKER_NAME_COUNT_COLUMN,
            "max",
        )
        if RAW_BROKER_NAME_EXAMPLES_COLUMN in df.columns:
            aggregations[RAW_BROKER_NAME_EXAMPLES_COLUMN] = (
                RAW_BROKER_NAME_EXAMPLES_COLUMN,
                "first",
            )

    return (
        df.groupby(group_columns, dropna=False, as_index=False)
        .agg(**aggregations)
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


def _reserving_segment_options(df):
    if df.empty or RESERVING_SEGMENT_COLUMN not in df.columns:
        return []
    return (
        df[RESERVING_SEGMENT_COLUMN]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )


def _filter_reserving_segment(df, reserving_segment):
    if (
        df.empty
        or not reserving_segment
        or RESERVING_SEGMENT_COLUMN not in df.columns
    ):
        return df.copy()
    return df[df[RESERVING_SEGMENT_COLUMN] == reserving_segment].copy()


@_cache_data_decorator
def _aggregate_broker_lr_period_metrics(df):
    if df.empty:
        return df.copy()

    group_columns = [
        BROKER_GROUP_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
    ]
    available_ulrs = [col for col in ULR_COLUMNS if col in df.columns]
    if not available_ulrs or LR_PREMIUM_COLUMN not in df.columns:
        return df.copy()

    work_df = df.copy()
    work_df[LR_PREMIUM_COLUMN] = pd.to_numeric(
        work_df[LR_PREMIUM_COLUMN], errors="coerce"
    ).fillna(0)
    for count_column in [POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        if count_column in work_df.columns:
            work_df[count_column] = pd.to_numeric(
                work_df[count_column], errors="coerce"
            ).fillna(0)

    aggregations = {LR_PREMIUM_COLUMN: (LR_PREMIUM_COLUMN, "sum")}
    for count_column in [POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        if count_column in work_df.columns:
            aggregations[count_column] = (count_column, "sum")

    grouped = work_df.groupby(group_columns, dropna=False, as_index=False).agg(
        **aggregations
    )

    for col in available_ulrs:
        numeric_ulr = pd.to_numeric(work_df[col], errors="coerce")
        valid = work_df[numeric_ulr.notna() & (work_df[LR_PREMIUM_COLUMN] > 0)].copy()
        if valid.empty:
            grouped[col] = np.nan
            continue

        valid[col] = numeric_ulr.loc[valid.index]
        valid[f"{col}_NUMERATOR"] = valid[LR_PREMIUM_COLUMN] * valid[col]
        ulr_grouped = (
            valid.groupby(group_columns, dropna=False, as_index=False)
            .agg(
                ULR_NUMERATOR=(f"{col}_NUMERATOR", "sum"),
                ULR_DENOMINATOR=(LR_PREMIUM_COLUMN, "sum"),
            )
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

    return grouped.sort_values(
        [PERIOD_DATE_COLUMN, LR_PREMIUM_COLUMN], ascending=[True, False]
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


def _broker_stack_shades(base_color):
    rgb = _parse_plotly_color(base_color)
    if rgb is None:
        return {bucket: base_color for bucket in SEGMENT_STACK_BUCKETS}

    return {
        "Top 1 Segment": _format_rgb(rgb),
        "Top 2 Segment": _format_rgb(_blend_rgb(rgb, (255, 255, 255), 0.28)),
        "Top 3 Segment": _format_rgb(_blend_rgb(rgb, (255, 255, 255), 0.52)),
        "Remaining": _format_rgb(_blend_rgb(rgb, (245, 247, 250), 0.74)),
    }


def _parse_plotly_color(color):
    if not isinstance(color, str):
        return None

    text = color.strip()
    if text.startswith("#"):
        hex_value = text.lstrip("#")
        if len(hex_value) == 3:
            hex_value = "".join(char * 2 for char in hex_value)
        if len(hex_value) != 6:
            return None
        try:
            return tuple(int(hex_value[i : i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            return None

    match = re.match(
        r"rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)",
        text,
    )
    if match:
        return tuple(
            max(0, min(255, int(float(channel))))
            for channel in match.groups()
        )

    return None


def _blend_rgb(rgb, target_rgb, amount):
    return tuple(
        int(round(channel * (1 - amount) + target * amount))
        for channel, target in zip(rgb, target_rgb)
    )


def _format_rgb(rgb):
    return f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"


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


def _prepare_broker_segment_stack_data(premium_df, top_n, top_segments_per_broker=3):
    required_columns = [
        BROKER_GROUP_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        PREMIUM_COLUMN,
    ]
    if premium_df.empty or _missing_columns(premium_df, required_columns):
        return pd.DataFrame(), []

    top_brokers = _top_brokers(premium_df, PREMIUM_COLUMN, top_n)
    if not top_brokers:
        return pd.DataFrame(), []

    df = premium_df[premium_df[BROKER_GROUP_COLUMN].isin(top_brokers)].copy()
    _normalise_reserving_segment_column(df)
    df[PREMIUM_COLUMN] = pd.to_numeric(df[PREMIUM_COLUMN], errors="coerce")
    _ensure_count_columns(df)
    df = df.dropna(
        subset=[
            BROKER_GROUP_COLUMN,
            RESERVING_SEGMENT_COLUMN,
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PREMIUM_COLUMN,
        ]
    )
    df = df[df[PREMIUM_COLUMN] > 0].copy()
    if df.empty:
        return pd.DataFrame(), []

    segment_period = (
        df.groupby(
            [
                BROKER_GROUP_COLUMN,
                PERIOD_STR_COLUMN,
                PERIOD_DATE_COLUMN,
                PERIOD_LABEL_COLUMN,
                RESERVING_SEGMENT_COLUMN,
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            **{
                PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum"),
                POLICY_COUNT_COLUMN: (POLICY_COUNT_COLUMN, "sum"),
                ROW_COUNT_COLUMN: (ROW_COUNT_COLUMN, "sum"),
            }
        )
        .copy()
    )

    segment_totals = (
        segment_period.groupby(
            [BROKER_GROUP_COLUMN, RESERVING_SEGMENT_COLUMN],
            as_index=False,
        )[PREMIUM_COLUMN]
        .sum()
        .sort_values(
            [BROKER_GROUP_COLUMN, PREMIUM_COLUMN, RESERVING_SEGMENT_COLUMN],
            ascending=[True, False, True],
        )
    )
    segment_totals["SEGMENT_RANK"] = (
        segment_totals.groupby(BROKER_GROUP_COLUMN).cumcount() + 1
    )
    top_segment_lookup = {
        (row[BROKER_GROUP_COLUMN], row[RESERVING_SEGMENT_COLUMN]): int(
            row["SEGMENT_RANK"]
        )
        for _, row in segment_totals[
            segment_totals["SEGMENT_RANK"] <= top_segments_per_broker
        ].iterrows()
    }

    def segment_stack_bucket(row):
        rank = top_segment_lookup.get(
            (row[BROKER_GROUP_COLUMN], row[RESERVING_SEGMENT_COLUMN])
        )
        if rank is None:
            return "Remaining"
        return f"Top {rank} Segment"

    segment_period["SEGMENT_STACK_BUCKET"] = segment_period.apply(
        segment_stack_bucket, axis=1
    )
    segment_period["RESERVING_SEGMENT_DISPLAY"] = segment_period[
        RESERVING_SEGMENT_COLUMN
    ].where(
        segment_period["SEGMENT_STACK_BUCKET"] != "Remaining",
        "Remaining reserving segments",
    )
    segment_period["SEGMENT_STACK_ORDER"] = segment_period[
        "SEGMENT_STACK_BUCKET"
    ].map({bucket: i for i, bucket in enumerate(SEGMENT_STACK_BUCKETS)})

    stack_df = (
        segment_period.groupby(
            [
                BROKER_GROUP_COLUMN,
                PERIOD_STR_COLUMN,
                PERIOD_DATE_COLUMN,
                PERIOD_LABEL_COLUMN,
                "SEGMENT_STACK_BUCKET",
                "SEGMENT_STACK_ORDER",
                "RESERVING_SEGMENT_DISPLAY",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            **{
                PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum"),
                POLICY_COUNT_COLUMN: (POLICY_COUNT_COLUMN, "sum"),
                ROW_COUNT_COLUMN: (ROW_COUNT_COLUMN, "sum"),
            }
        )
        .sort_values(
            [PERIOD_DATE_COLUMN, BROKER_GROUP_COLUMN, "SEGMENT_STACK_ORDER"]
        )
    )
    return stack_df, top_brokers


def _broker_segment_stack_trace(df, bucket, broker_stack_colors):
    fallback_color = "#9ca3af"
    marker_colors = [
        broker_stack_colors.get(broker, {}).get(bucket, fallback_color)
        for broker in df[BROKER_GROUP_COLUMN]
    ]

    return go.Bar(
        name=bucket,
        x=df[PREMIUM_COLUMN],
        y=df["Y_POS"],
        orientation="h",
        marker=dict(
            color=marker_colors,
            line=dict(color="rgba(255,255,255,0.9)", width=1),
        ),
        width=0.78,
        customdata=df[
            [
                BROKER_GROUP_COLUMN,
                "RESERVING_SEGMENT_DISPLAY",
                "SEGMENT_STACK_BUCKET",
                PERIOD_LABEL_COLUMN,
                "BROKER_PERIOD_SHARE_DISPLAY",
            ]
        ].to_numpy(),
        hovertemplate=(
            "Broker Group: %{customdata[0]}<br>"
            "Reserving Segment: %{customdata[1]}<br>"
            "Stack Bucket: %{customdata[2]}<br>"
            "Gross Written Premium USD: $%{x:,.0f}<br>"
            "Share of Broker Premium: %{customdata[4]}<br>"
            "Accounting Period: %{customdata[3]}"
            "<extra></extra>"
        ),
    )


def _broker_segment_stack_annotations(total_df, period_label, max_x):
    annotations = [_period_watermark(period_label, x=0.84, y=0.13, size=72)]
    if total_df.empty:
        return annotations

    labels_df = total_df[total_df["BROKER_PERIOD_PREMIUM"] > 0].sort_values("Y_POS")
    for _, row in labels_df.iterrows():
        annotations.append(
            dict(
                text=(
                    f"<b>{row[BROKER_GROUP_COLUMN]}</b>  "
                    f"{format_currency(row['BROKER_PERIOD_PREMIUM'])}"
                ),
                x=row["BROKER_PERIOD_PREMIUM"] + max_x * 0.012,
                y=row["Y_POS"],
                xref="x",
                yref="y",
                showarrow=False,
                xanchor="left",
                yanchor="middle",
                align="left",
                font=dict(size=13, color="#12304f"),
            )
        )
    return annotations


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


def _period_slider(slider_steps, active=0):
    return {
        "active": active,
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


def _initial_animation_period(period_list, selected_period=None):
    if not period_list:
        return None
    if selected_period in period_list:
        return selected_period
    return period_list[-1]


def _figure_with_initial_animation_frame(fig, initial_frame_name):
    if not initial_frame_name or not fig.frames:
        return fig

    for frame in fig.frames:
        if frame.name == initial_frame_name:
            return go.Figure(data=frame.data, layout=fig.layout, frames=fig.frames)
    return fig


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


def _insight_markdown(text):
    return text.replace("$", "\\$")


def _format_share(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.1%}"


def _format_signed_currency(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{format_currency(value)}"


def _format_signed_points(value):
    if value is None or pd.isna(value):
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{value * 100:.1f} pts"


def _normalised_ulr_frame(df):
    output = df.copy()
    for col in ULR_COLUMNS:
        if col in output.columns:
            output[col] = _normalise_ulr_series(output[col])
    return output


def _weighted_average(group, value_column, weight_column):
    values = pd.to_numeric(group[value_column], errors="coerce")
    weights = pd.to_numeric(group[weight_column], errors="coerce")
    valid = values.notna() & weights.notna() & (weights > 0)
    denominator = weights[valid].sum()
    if denominator == 0:
        return np.nan
    return (values[valid] * weights[valid]).sum() / denominator


def _ulr_text(row):
    parts = []
    for col in ULR_COLUMNS:
        if col in row.index and pd.notna(row[col]):
            parts.append(f"{ULR_SHORT_LABELS[col]}: {format_ulr(row[col])}")
    return ", ".join(parts) if parts else "ULRs not available"


def _ulr_change_text(row):
    parts = []
    for col in ULR_COLUMNS:
        change_col = f"{col}_CHANGE"
        if change_col in row.index and pd.notna(row[change_col]):
            parts.append(f"{ULR_SHORT_LABELS[col]} {_format_signed_points(row[change_col])}")
    return ", ".join(parts) if parts else "ULR movement not available"


def _max_ulr_label(row):
    available = {
        col: row[col]
        for col in ULR_COLUMNS
        if col in row.index and pd.notna(row[col])
    }
    if not available:
        return "ULR"
    highest_col = max(available, key=available.get)
    return ULR_LABELS.get(highest_col, highest_col)


def _broker_premium_totals(period_premium_df):
    if period_premium_df.empty:
        return pd.DataFrame(
            columns=[BROKER_GROUP_COLUMN, PREMIUM_COLUMN, "PREMIUM_SHARE"]
        )

    aggregations = {PREMIUM_COLUMN: (PREMIUM_COLUMN, "sum")}
    if RAW_BROKER_NAME_COUNT_COLUMN in period_premium_df.columns:
        aggregations[RAW_BROKER_NAME_COUNT_COLUMN] = (
            RAW_BROKER_NAME_COUNT_COLUMN,
            "max",
        )
    if RAW_BROKER_NAME_EXAMPLES_COLUMN in period_premium_df.columns:
        aggregations[RAW_BROKER_NAME_EXAMPLES_COLUMN] = (
            RAW_BROKER_NAME_EXAMPLES_COLUMN,
            "first",
        )

    totals = period_premium_df.groupby(
        BROKER_GROUP_COLUMN, as_index=False
    ).agg(**aggregations)
    totals = totals.sort_values(PREMIUM_COLUMN, ascending=False)
    total_premium = totals[PREMIUM_COLUMN].sum()
    totals["PREMIUM_SHARE"] = (
        totals[PREMIUM_COLUMN] / total_premium if total_premium > 0 else np.nan
    )
    return totals


def _broker_lr_summary(period_lr_df, premium_totals):
    broker_lr = _normalised_ulr_frame(period_lr_df)
    if (
        broker_lr.empty
        or BROKER_GROUP_COLUMN not in broker_lr.columns
        or LR_PREMIUM_COLUMN not in broker_lr.columns
    ):
        return pd.DataFrame()

    available_ulrs = [col for col in ULR_COLUMNS if col in broker_lr.columns]
    if not available_ulrs:
        return pd.DataFrame()

    rows = []
    for broker, group in broker_lr.groupby(BROKER_GROUP_COLUMN, dropna=False):
        row = {BROKER_GROUP_COLUMN: broker}
        row[LR_PREMIUM_COLUMN] = pd.to_numeric(
            group[LR_PREMIUM_COLUMN], errors="coerce"
        ).fillna(0).sum()
        row[POLICY_COUNT_COLUMN] = (
            pd.to_numeric(group[POLICY_COUNT_COLUMN], errors="coerce").fillna(0).sum()
            if POLICY_COUNT_COLUMN in group.columns
            else 0
        )
        row[ROW_COUNT_COLUMN] = (
            pd.to_numeric(group[ROW_COUNT_COLUMN], errors="coerce").fillna(0).sum()
            if ROW_COUNT_COLUMN in group.columns
            else 0
        )
        for col in available_ulrs:
            row[col] = _weighted_average(group, col, LR_PREMIUM_COLUMN)
        rows.append(row)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    if not premium_totals.empty:
        summary = summary.merge(
            premium_totals[[BROKER_GROUP_COLUMN, PREMIUM_COLUMN, "PREMIUM_SHARE"]],
            on=BROKER_GROUP_COLUMN,
            how="left",
        )
    else:
        summary[PREMIUM_COLUMN] = np.nan
        summary["PREMIUM_SHARE"] = np.nan

    lr_total = summary[LR_PREMIUM_COLUMN].sum()
    summary["DISPLAY_PREMIUM"] = summary[PREMIUM_COLUMN].fillna(summary[LR_PREMIUM_COLUMN])
    fallback_share = (
        summary["DISPLAY_PREMIUM"] / lr_total if lr_total > 0 else np.nan
    )
    summary["DISPLAY_SHARE"] = summary["PREMIUM_SHARE"].fillna(fallback_share)
    summary["AVERAGE_ULR"] = summary[available_ulrs].mean(axis=1, skipna=True)
    summary["MAX_ULR"] = summary[available_ulrs].max(axis=1, skipna=True)
    summary["HIGH_ULR_COUNT"] = (summary[available_ulrs] >= INSIGHT_HIGH_ULR).sum(axis=1)
    summary["ALL_LOW_ULR"] = summary[available_ulrs].apply(
        lambda row: row.dropna().lt(INSIGHT_LOW_ULR).all() and row.notna().any(),
        axis=1,
    )
    return summary


def _broker_detail(broker, broker_summary):
    rows = broker_summary[broker_summary[BROKER_GROUP_COLUMN] == broker]
    if rows.empty:
        return f"**{broker}**: ULR detail not available."

    row = rows.iloc[0]
    return (
        f"**{broker}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
        f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}."
    )


def _broker_group_breakdown_lines(broker_totals, limit=6):
    if (
        broker_totals.empty
        or RAW_BROKER_NAME_COUNT_COLUMN not in broker_totals.columns
    ):
        return [
            "- Raw broker-name breakdown is not available in the grouped page data."
        ]

    grouped = broker_totals[
        broker_totals[RAW_BROKER_NAME_COUNT_COLUMN].fillna(0) > 1
    ].copy()
    if grouped.empty:
        return ["- Each broker group maps to one raw broker name in the loaded page data."]

    grouped = grouped.sort_values(
        [RAW_BROKER_NAME_COUNT_COLUMN, PREMIUM_COLUMN],
        ascending=[False, False],
    ).head(limit)
    lines = [
        "- These grouped broker names combine multiple raw broker records, so they should be kept in the mapping audit."
    ]
    for _, row in grouped.iterrows():
        examples = row.get(RAW_BROKER_NAME_EXAMPLES_COLUMN, "")
        example_text = f"; examples: {examples}" if examples else ""
        lines.append(
            f"- **{row[BROKER_GROUP_COLUMN]}**: {row[RAW_BROKER_NAME_COUNT_COLUMN]:,.0f} raw names, "
            f"premium {format_currency(row[PREMIUM_COLUMN])} "
            f"({_format_share(row['PREMIUM_SHARE'])} share){example_text}."
        )
    return lines


def _material_broker_watchlist(broker_summary, limit=5):
    if broker_summary.empty:
        return pd.DataFrame()
    watchlist = broker_summary[
        (broker_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (broker_summary["MAX_ULR"] >= INSIGHT_HIGH_ULR)
    ].copy()
    return watchlist.sort_values(
        ["HIGH_ULR_COUNT", "MAX_ULR", "DISPLAY_PREMIUM"],
        ascending=[False, False, False],
    ).head(limit)


def _monitor_brokers(broker_summary, limit=6):
    if broker_summary.empty:
        return pd.DataFrame()
    monitor = broker_summary[
        (broker_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (broker_summary["MAX_ULR"] >= INSIGHT_MONITOR_ULR)
        & (broker_summary["MAX_ULR"] < INSIGHT_HIGH_ULR)
    ].copy()
    return monitor.sort_values(
        ["MAX_ULR", "DISPLAY_PREMIUM"], ascending=[False, False]
    ).head(limit)


def _strong_broker_performers(broker_summary, limit=5):
    if broker_summary.empty:
        return pd.DataFrame()
    strong = broker_summary[
        (broker_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & broker_summary["ALL_LOW_ULR"]
    ].copy()
    return strong.sort_values(
        ["AVERAGE_ULR", "DISPLAY_PREMIUM"], ascending=[True, False]
    ).head(limit)


def _low_premium_broker_outliers(broker_summary, limit=5):
    if broker_summary.empty:
        return pd.DataFrame()
    outliers = broker_summary[
        (broker_summary["DISPLAY_SHARE"] < INSIGHT_LOW_PREMIUM_SHARE)
        & (broker_summary["MAX_ULR"] >= INSIGHT_VERY_HIGH_ULR)
    ].copy()
    return outliers.sort_values(
        ["MAX_ULR", "DISPLAY_PREMIUM"], ascending=[False, False]
    ).head(limit)


def _highest_ulr_brokers(broker_summary):
    if broker_summary.empty:
        return []

    lines = []
    for col in ULR_COLUMNS:
        if col not in broker_summary.columns:
            continue
        rows = broker_summary[
            broker_summary[col].notna() & (broker_summary["DISPLAY_PREMIUM"] > 0)
        ].copy()
        if rows.empty:
            continue
        row = rows.sort_values(
            [col, "DISPLAY_PREMIUM"], ascending=[False, False]
        ).iloc[0]
        lines.append(
            f"- Highest {ULR_LABELS.get(col, col)}: **{row[BROKER_GROUP_COLUMN]}** "
            f"at {format_ulr(row[col])}, premium {format_currency(row['DISPLAY_PREMIUM'])}."
        )
    return lines or ["- Highest broker ULR views are not available for this period."]


def _broker_growth_summary(lr_df, selected_period, broker_summary):
    trend_source = _normalised_ulr_frame(lr_df)
    available_ulrs = [col for col in ULR_COLUMNS if col in trend_source.columns]
    if (
        trend_source.empty
        or not selected_period
        or not available_ulrs
        or BROKER_GROUP_COLUMN not in trend_source.columns
        or PERIOD_STR_COLUMN not in trend_source.columns
        or PERIOD_DATE_COLUMN not in trend_source.columns
        or LR_PREMIUM_COLUMN not in trend_source.columns
    ):
        return pd.DataFrame()

    selected_dates = trend_source.loc[
        trend_source[PERIOD_STR_COLUMN] == selected_period, PERIOD_DATE_COLUMN
    ].dropna()
    if not selected_dates.empty:
        trend_source = trend_source[
            trend_source[PERIOD_DATE_COLUMN] <= selected_dates.max()
        ].copy()

    rows = []
    for broker, group in trend_source.groupby(BROKER_GROUP_COLUMN, dropna=False):
        ordered = group.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
        selected_rows = ordered[ordered[PERIOD_STR_COLUMN] == selected_period]
        if selected_rows.empty:
            continue
        first = ordered.iloc[0]
        selected = selected_rows.iloc[-1]
        first_premium = first[LR_PREMIUM_COLUMN]
        selected_premium = selected[LR_PREMIUM_COLUMN]
        movements = [
            selected[col] - first[col]
            for col in available_ulrs
            if pd.notna(first[col]) and pd.notna(selected[col])
        ]
        selected_ulrs = [
            selected[col] for col in available_ulrs if pd.notna(selected[col])
        ]
        if not selected_ulrs:
            continue
        summary_rows = broker_summary[broker_summary[BROKER_GROUP_COLUMN] == broker]
        if summary_rows.empty:
            display_share = np.nan
            display_premium = selected_premium
            summary_ulrs = {}
        else:
            summary = summary_rows.iloc[0]
            display_share = summary["DISPLAY_SHARE"]
            display_premium = summary["DISPLAY_PREMIUM"]
            summary_ulrs = {
                col: summary[col]
                for col in available_ulrs
                if col in summary.index and pd.notna(summary[col])
            }
        ulr_changes = {
            f"{col}_CHANGE": selected[col] - first[col]
            for col in available_ulrs
            if pd.notna(first[col]) and pd.notna(selected[col])
        }
        rows.append(
            {
                BROKER_GROUP_COLUMN: broker,
                "FIRST_PERIOD": first[PERIOD_STR_COLUMN],
                "SELECTED_PERIOD": selected[PERIOD_STR_COLUMN],
                "PREMIUM_CHANGE": selected_premium - first_premium,
                "PREMIUM_GROWTH": (
                    (selected_premium - first_premium) / first_premium
                    if first_premium > 0
                    else np.nan
                ),
                "MAX_SELECTED_ULR": max(selected_ulrs),
                "MAX_ULR_DETERIORATION": max(movements) if movements else np.nan,
                "DISPLAY_PREMIUM": display_premium,
                "DISPLAY_SHARE": display_share,
                **summary_ulrs,
                **ulr_changes,
            }
        )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def _largest_growth_brokers(growth_summary, limit=5):
    if growth_summary.empty:
        return pd.DataFrame()
    growers = growth_summary[growth_summary["PREMIUM_CHANGE"] > 0].copy()
    return growers.sort_values("PREMIUM_CHANGE", ascending=False).head(limit)


def _growth_watchlist_brokers(growth_summary, limit=5):
    if growth_summary.empty:
        return pd.DataFrame()
    watchlist = growth_summary[
        (growth_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (growth_summary["PREMIUM_CHANGE"] > 0)
        & (growth_summary["MAX_ULR_DETERIORATION"] > 0)
        & (growth_summary["MAX_SELECTED_ULR"] >= INSIGHT_LOW_ULR)
    ].copy()
    return watchlist.sort_values(
        ["MAX_ULR_DETERIORATION", "PREMIUM_CHANGE"], ascending=[False, False]
    ).head(limit)


def _broker_insight_text(
    premium_df, lr_df, selected_period, selected_reserving_segment=None
):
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

    broker_totals = _broker_premium_totals(period_premium_df)
    broker_summary = _broker_lr_summary(period_lr_df, broker_totals)
    total_premium = (
        broker_totals[PREMIUM_COLUMN].sum() if not broker_totals.empty else 0
    )
    broker_count = (
        broker_totals[BROKER_GROUP_COLUMN].nunique()
        if not broker_totals.empty
        else 0
    )
    top_three_share = (
        broker_totals.head(3)["PREMIUM_SHARE"].sum()
        if not broker_totals.empty
        else 0
    )
    top_five_share = (
        broker_totals.head(5)["PREMIUM_SHARE"].sum()
        if not broker_totals.empty
        else 0
    )
    top_ten_share = (
        broker_totals.head(10)["PREMIUM_SHARE"].sum()
        if not broker_totals.empty
        else 0
    )

    if broker_totals.empty:
        concentration_lines = [
            "- Broker premium concentration cannot be calculated for this period."
        ]
        largest_lines = ["- Largest-broker ULR detail is not available."]
    else:
        top_row = broker_totals.iloc[0]
        top_broker = top_row[BROKER_GROUP_COLUMN]
        top_five_names = broker_totals.head(5)[BROKER_GROUP_COLUMN].tolist()
        concentration_lines = [
            f"- Total broker premium for {period_display}: {format_currency(total_premium)}.",
            (
                f"- Reserving segment: {selected_reserving_segment}."
                if selected_reserving_segment
                else "- Reserving segment: All reserving segments."
            ),
            f"- Number of broker groups: {broker_count:,}.",
            f"- Largest broker group: **{top_broker}** with {format_currency(top_row[PREMIUM_COLUMN])}, {_format_share(top_row['PREMIUM_SHARE'])} of premium.",
            f"- Top 3 share: {_format_share(top_three_share)}; top 5 share: {_format_share(top_five_share)}; top 10 share: {_format_share(top_ten_share)}.",
            f"- Key broker relationships by premium: {', '.join(top_five_names)}.",
        ]
        if top_five_share >= 0.70:
            concentration_lines.append(
                "- Premium is highly concentrated across the largest broker groups."
            )
        elif top_five_share >= 0.50:
            concentration_lines.append(
                "- Premium is moderately concentrated across the largest broker groups."
            )
        else:
            concentration_lines.append(
                "- Premium is less concentrated across the largest broker groups."
            )

        largest_lines = [
            f"- {_broker_detail(broker, broker_summary)}"
            for broker in broker_totals.head(5)[BROKER_GROUP_COLUMN].tolist()
        ]
        largest_lines.append(
            "- These are important because of premium size, but the main review list is driven by material premium plus elevated ULR."
        )

    grouped_breakdown_lines = _broker_group_breakdown_lines(broker_totals)

    watchlist = _material_broker_watchlist(broker_summary)
    if not watchlist.empty:
        watchlist_lines = [
            "- These broker groups have enough premium to matter and at least one ULR at or above the watchlist threshold."
        ]
        for _, row in watchlist.iterrows():
            watchlist_lines.append(
                f"- **{row[BROKER_GROUP_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}. "
                f"Highest view: {_max_ulr_label(row)} at {format_ulr(row['MAX_ULR'])}."
            )
        watchlist_lines.append(
            f"- Conclusion: {', '.join(watchlist[BROKER_GROUP_COLUMN].tolist())} are the main material broker review list."
        )
    else:
        watchlist_lines = [
            "- No material broker group has a ULR at or above the watchlist threshold for this period."
        ]

    monitor = _monitor_brokers(broker_summary)
    if not monitor.empty:
        monitor_lines = [
            "- These are not red flags, but they are material and sit closer to the monitor range."
        ]
        for _, row in monitor.iterrows():
            monitor_lines.append(
                f"- **{row[BROKER_GROUP_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}. "
                f"Monitor: {_max_ulr_label(row)} is {format_ulr(row['MAX_ULR'])}."
            )
    else:
        monitor_lines = [
            "- No material broker group sits in the monitor range below the high-ULR threshold."
        ]

    strong = _strong_broker_performers(broker_summary)
    if not strong.empty:
        strong_lines = [
            "- These material broker groups are below the good-performance threshold across all available ULR views."
        ]
        for _, row in strong.iterrows():
            strong_lines.append(
                f"- **{row[BROKER_GROUP_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}; "
                f"average ULR {format_ulr(row['AVERAGE_ULR'])}."
            )
    else:
        strong_lines = [
            "- No material broker group is below the good-performance threshold across all available ULR views."
        ]

    outliers = _low_premium_broker_outliers(broker_summary)
    if not outliers.empty:
        outlier_lines = [
            "- These broker groups show very high ULR, but premium share is small, so treat them as volatility or data-review items before prioritising."
        ]
        for _, row in outliers.iterrows():
            outlier_lines.append(
                f"- **{row[BROKER_GROUP_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}."
            )
    else:
        outlier_lines = [
            "- No low-premium broker group has very high ULR for this period."
        ]

    highest_ulr_lines = _highest_ulr_brokers(broker_summary)

    growth_summary = _broker_growth_summary(lr_df, period, broker_summary)
    largest_growth = _largest_growth_brokers(growth_summary)
    if not largest_growth.empty:
        first_period = largest_growth["FIRST_PERIOD"].iloc[0]
        growth_lines = [
            f"- Largest premium growth is measured from {first_period} to {period}."
        ]
        for _, row in largest_growth.iterrows():
            growth_lines.append(
                f"- **{row[BROKER_GROUP_COLUMN]}**: premium change {_format_signed_currency(row['PREMIUM_CHANGE'])} "
                f"({_format_share(row['PREMIUM_GROWTH'])}); current premium {format_currency(row['DISPLAY_PREMIUM'])}; "
                f"current ULRs: {_ulr_text(row)}."
            )
    else:
        growth_lines = [
            "- Premium growth detail is not available for the selected period."
        ]

    growth_watchlist = _growth_watchlist_brokers(growth_summary)
    if not growth_watchlist.empty:
        trend_lines = [
            "- These broker groups are growing while one or more ULR views are moving upward."
        ]
        for _, row in growth_watchlist.iterrows():
            trend_lines.append(
                f"- **{row[BROKER_GROUP_COLUMN]}**: premium change {_format_signed_currency(row['PREMIUM_CHANGE'])} "
                f"({_format_share(row['PREMIUM_GROWTH'])}); max ULR deterioration "
                f"{_format_signed_points(row['MAX_ULR_DETERIORATION'])}; "
                f"movement: {_ulr_change_text(row)}."
            )
    else:
        trend_lines = [
            "- No material growth-watchlist broker stands out for this period."
        ]

    unknown_share = 0
    unknown_premium = 0
    if not broker_totals.empty:
        unknown_premium = broker_totals.loc[
            broker_totals[BROKER_GROUP_COLUMN] == "Others / Unknown",
            PREMIUM_COLUMN,
        ].sum()
        unknown_share = unknown_premium / total_premium if total_premium > 0 else 0
    data_quality_lines = [
        f"- Others / Unknown broker premium: {format_currency(unknown_premium)} ({_format_share(unknown_share)} of total).",
        "- Smaller broker groups may show volatile ULRs because individual movements have a larger proportional effect.",
        "- Broker grouping looks business-usable when Others / Unknown is immaterial, but large grouped brokers should still be kept in the mapping audit.",
    ]

    sections = [
        "### Broker Insights - Clean Business Takeaways",
        f"**Period:** {period_display}",
        "GW = Gross Written, GE = Gross Earned, NW = Net Written, NE = Net Earned",
        "**1. Broker premium concentration**",
        *concentration_lines,
        "**2. Grouped broker breakdown**",
        *grouped_breakdown_lines,
        "**3. Largest brokers and ULR context**",
        *largest_lines,
        "**4. Main material broker watchlist**",
        *watchlist_lines,
        "**5. Strong broker performers**",
        *strong_lines,
        "**6. Brokers to monitor, but not urgent issues**",
        *monitor_lines,
        "**7. Low-premium high-ULR outliers**",
        *outlier_lines,
        "**8. Highest ULR views**",
        *highest_ulr_lines,
        "**9. Premium growth is mainly coming from broker groups**",
        *growth_lines,
        "**10. Growth watchlist brokers**",
        *trend_lines,
        "**11. Data-quality caveats**",
        *data_quality_lines,
    ]
    return _insight_markdown("\n\n".join(sections))
