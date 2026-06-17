import re
import unicodedata

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PLACING_BASIS_PREMIUM_DATASET = "AUTO_TREND_PLACING_BASIS_PREMIUM_BY_PERIOD"
PLACING_BASIS_LR_DATASET = "PLACING_BASIS_PREMIUM_LR_ANALYSIS"

PLACING_BASIS_COLUMN = "PLACING_BASIS_INRISK"
PLACING_BASIS_FALLBACK_COLUMN = "PLACING_BASIS"
PLACING_BASIS_GROUP_COLUMN = "PLACING_BASIS_GROUP"
RESERVING_SEGMENT_COLUMN = "RESERVING_SEGMENT"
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
INSIGHT_LOW_PREMIUM_SHARE = 0.005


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


def clean_placing_basis(value):
    """Clean placing basis text without aggressively regrouping categories."""
    if pd.isna(value):
        return "Unknown"

    text = str(value).strip()
    if text == "" or text.upper() in {"NAN", "NONE", "NULL", "MISSING"}:
        return "Unknown"

    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.replace("_", " ").replace("/", " / ")
    text = re.sub(r"[;:|]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.title()

    acronym_fixes = {
        "Ri": "RI",
        "Gwp": "GWP",
        "Ulr": "ULR",
        "Inrisk": "InRisk",
        "Non-Prop": "Non-Prop",
        "Non-Proportional": "Non-Proportional",
    }
    for wrong, correct in acronym_fixes.items():
        text = re.sub(rf"\b{re.escape(wrong)}\b", correct, text)
    return text or "Unknown"


def prepare_placing_basis_premium_data(df):
    """Clean and aggregate placing basis premium data for EDA charts."""
    if df.empty:
        return df.copy()

    cleaned = clean_accounting_period(_uppercase_columns(df))
    source_column = _placing_basis_source_column(cleaned)
    if not source_column:
        return pd.DataFrame()

    missing = _missing_columns(
        cleaned,
        [source_column, PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PREMIUM_COLUMN],
    )
    if missing:
        st.error(
            "Placing basis premium dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    cleaned[PLACING_BASIS_GROUP_COLUMN] = cleaned[source_column].apply(clean_placing_basis)
    _normalise_reserving_segment_column(cleaned)
    cleaned[PREMIUM_COLUMN] = pd.to_numeric(cleaned[PREMIUM_COLUMN], errors="coerce")
    _ensure_count_columns(cleaned)

    cleaned = cleaned.dropna(
        subset=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PLACING_BASIS_GROUP_COLUMN,
            PREMIUM_COLUMN,
        ]
    )
    cleaned = cleaned[
        (cleaned[PLACING_BASIS_GROUP_COLUMN].astype("string").str.strip() != "")
        & (cleaned[PREMIUM_COLUMN] > 0)
    ].copy()
    if cleaned.empty:
        return cleaned

    return _aggregate_placing_basis_premium_period_metrics(
        cleaned, include_reserving_segment=True
    )


def prepare_placing_basis_lr_data(df):
    """Clean LR data and recalculate weighted ULRs after placing basis grouping."""
    if df.empty:
        return df.copy()

    cleaned = clean_accounting_period(_uppercase_columns(df))
    source_column = _placing_basis_source_column(cleaned)
    if not source_column:
        return pd.DataFrame()

    if LR_PREMIUM_COLUMN not in cleaned.columns and PREMIUM_COLUMN in cleaned.columns:
        cleaned[LR_PREMIUM_COLUMN] = cleaned[PREMIUM_COLUMN]

    missing = _missing_columns(
        cleaned,
        [source_column, PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, LR_PREMIUM_COLUMN],
    )
    if missing:
        st.error(
            "Placing basis loss ratio dataset is missing required column(s): "
            + ", ".join(missing)
        )
        return pd.DataFrame()

    available_ulrs = [col for col in ULR_COLUMNS if col in cleaned.columns]
    if not available_ulrs:
        st.error(
            "Placing basis loss ratio dataset does not contain any expected weighted ULR columns."
        )
        return pd.DataFrame()

    cleaned[PLACING_BASIS_GROUP_COLUMN] = cleaned[source_column].apply(clean_placing_basis)
    _normalise_reserving_segment_column(cleaned)
    cleaned[LR_PREMIUM_COLUMN] = pd.to_numeric(cleaned[LR_PREMIUM_COLUMN], errors="coerce")
    for col in available_ulrs:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    _ensure_count_columns(cleaned)

    cleaned = cleaned.dropna(
        subset=[
            PLACING_BASIS_GROUP_COLUMN,
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            LR_PREMIUM_COLUMN,
        ]
    )
    cleaned = cleaned[
        (cleaned[PLACING_BASIS_GROUP_COLUMN].astype("string").str.strip() != "")
        & (cleaned[LR_PREMIUM_COLUMN] > 0)
    ].copy()
    if cleaned.empty:
        return cleaned

    group_columns = [
        PLACING_BASIS_GROUP_COLUMN,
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

    return grouped.sort_values(
        [PERIOD_DATE_COLUMN, LR_PREMIUM_COLUMN], ascending=[True, False]
    )


def create_placing_basis_kpis(premium_df, lr_df, selected_period=None):
    """Render KPI cards for the selected or latest accounting period."""
    period = selected_period or _latest_period(premium_df)
    premium_period_df = _filter_period(premium_df, period)
    lr_period_df = _filter_period(lr_df, period)

    total_gwp = (
        premium_period_df[PREMIUM_COLUMN].sum() if not premium_period_df.empty else 0
    )
    placing_basis_count = (
        premium_period_df[PLACING_BASIS_GROUP_COLUMN].nunique()
        if not premium_period_df.empty
        else 0
    )

    top_placing_basis = "N/A"
    if not premium_period_df.empty:
        top_row = (
            premium_period_df.groupby(PLACING_BASIS_GROUP_COLUMN, as_index=False)[
                PREMIUM_COLUMN
            ]
            .sum()
            .sort_values(PREMIUM_COLUMN, ascending=False)
            .iloc[0]
        )
        top_placing_basis = top_row[PLACING_BASIS_GROUP_COLUMN]

    highest_ulr_basis = "N/A"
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
            highest_ulr_basis = highest_row[PLACING_BASIS_GROUP_COLUMN]
            highest_ulr_value = highest_row["WEIGHTED_GW_ULR_NORMALISED"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Gross Written Premium", format_currency(total_gwp))
    col2.metric("Number of Placing Basis Groups", f"{placing_basis_count:,}")
    col3.metric("Top Placing Basis by Premium", top_placing_basis)
    col4.metric(
        "Highest Weighted GW ULR Placing Basis",
        highest_ulr_basis,
        delta=format_ulr(highest_ulr_value) if highest_ulr_value is not None else None,
    )


def plot_placing_basis_ranking_bar_race(premium_df, top_n, selected_period=None):
    """Create an animated horizontal placing basis premium ranking chart."""
    if premium_df.empty:
        return None

    placing_basis_groups = _top_placing_basis(premium_df, PREMIUM_COLUMN, top_n)
    df = premium_df[
        premium_df[PLACING_BASIS_GROUP_COLUMN].isin(placing_basis_groups)
    ].copy()
    df_period = _aggregate_placing_basis_premium_period_metrics(df)
    if df_period.empty:
        st.warning("No placing basis premium ranking data is available.")
        return None

    periods = _period_lookup_frame(df_period)
    display_n = len(placing_basis_groups)
    full_grid = (
        periods.assign(KEY=1)
        .merge(
            pd.DataFrame({PLACING_BASIS_GROUP_COLUMN: placing_basis_groups, "KEY": 1}),
            on="KEY",
        )
        .drop(columns="KEY")
    )

    df_full = full_grid.merge(
        df_period,
        on=[
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PERIOD_LABEL_COLUMN,
            PLACING_BASIS_GROUP_COLUMN,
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
        df_full,
        period_list,
        date_lookup,
        placing_basis_groups,
        steps_between_periods=12,
    )
    race_df = pd.concat(frames_data, ignore_index=True)
    race_df = race_df[race_df["Y_POS"] > 0].copy()
    if race_df.empty:
        st.warning("No positive premium values are available for the ranking chart.")
        return None

    basis_colors = _placing_basis_color_map(placing_basis_groups)
    max_x = max(race_df[PREMIUM_COLUMN].max() * 1.35, 1)
    tick_vals = _premium_tick_values(max_x)
    tick_text = ["0" if value == 0 else format_currency(value) for value in tick_vals]
    frame_ids = race_df["FRAME_ID"].drop_duplicates().tolist()
    period_frame_map = {period: f"{period}_00" for period in period_list}

    initial_period = _initial_animation_period(period_list, selected_period)
    initial_frame = period_frame_map.get(initial_period, frame_ids[0])
    active_period_index = period_list.index(initial_period)
    initial_df = race_df[race_df["FRAME_ID"] == initial_frame].sort_values("Y_POS")
    fig = go.Figure()
    fig.add_trace(_bar_race_trace(initial_df, basis_colors))

    frames = []
    for frame_id in frame_ids:
        temp = race_df[race_df["FRAME_ID"] == frame_id].sort_values("Y_POS")
        period_label = temp[PERIOD_LABEL_COLUMN].iloc[0]
        frames.append(
            go.Frame(
                name=frame_id,
                data=[_bar_race_trace(temp, basis_colors)],
                layout=go.Layout(
                    annotations=[_period_watermark(period_label, x=0.84, y=0.13, size=72)],
                    title_text=(
                        "Placing Basis Gross Written Premium Ranking Over Time"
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
        title=f"Placing Basis Gross Written Premium Ranking Over Time - {initial_period_label}",
        template="plotly_white",
        autosize=True,
        height=820,
        font=dict(color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=80, r=160, t=80, b=125),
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
        updatemenus=[_animation_buttons(frame_ids, y=-0.13, frame_duration=150)],
        sliders=[_period_slider(slider_steps, active=active_period_index)],
        showlegend=False,
    )
    return fig


def plot_placing_basis_segment_stacked_ranking(
    premium_df, top_n, selected_period=None
):
    """Create an animated placing-basis ranking chart stacked by reserving segment."""
    if premium_df.empty or RESERVING_SEGMENT_COLUMN not in premium_df.columns:
        return None

    stack_df, placing_basis_groups = _prepare_placing_basis_segment_stack_data(
        premium_df, top_n
    )
    if stack_df.empty or not placing_basis_groups:
        st.warning("No placing basis segment premium data is available for the ranking chart.")
        return None

    periods = _period_lookup_frame(stack_df)
    period_list = periods[PERIOD_STR_COLUMN].tolist()
    if not period_list:
        return None

    display_n = len(placing_basis_groups)
    bucket_order = [
        bucket
        for bucket in SEGMENT_STACK_BUCKETS
        if bucket in stack_df["SEGMENT_STACK_BUCKET"].unique()
    ]
    if not bucket_order:
        return None

    basis_colors = _placing_basis_color_map(placing_basis_groups)
    basis_stack_colors = {
        placing_basis: _placing_basis_stack_shades(base_color)
        for placing_basis, base_color in basis_colors.items()
    }

    basis_period_totals = (
        stack_df.groupby(
            [
                PLACING_BASIS_GROUP_COLUMN,
                PERIOD_STR_COLUMN,
                PERIOD_DATE_COLUMN,
                PERIOD_LABEL_COLUMN,
            ],
            as_index=False,
        )[PREMIUM_COLUMN]
        .sum()
        .rename(columns={PREMIUM_COLUMN: "PLACING_BASIS_PERIOD_PREMIUM"})
    )
    full_totals = (
        periods.assign(KEY=1)
        .merge(
            pd.DataFrame({PLACING_BASIS_GROUP_COLUMN: placing_basis_groups, "KEY": 1}),
            on="KEY",
        )
        .drop(columns="KEY")
        .merge(
            basis_period_totals,
            on=[
                PLACING_BASIS_GROUP_COLUMN,
                PERIOD_STR_COLUMN,
                PERIOD_DATE_COLUMN,
                PERIOD_LABEL_COLUMN,
            ],
            how="left",
        )
    )
    full_totals["PLACING_BASIS_PERIOD_PREMIUM"] = full_totals[
        "PLACING_BASIS_PERIOD_PREMIUM"
    ].fillna(0)
    full_totals["RANK"] = full_totals.groupby(PERIOD_STR_COLUMN)[
        "PLACING_BASIS_PERIOD_PREMIUM"
    ].rank(method="first", ascending=False)
    full_totals["Y_POS"] = display_n + 1 - full_totals["RANK"]
    full_totals = full_totals[full_totals["RANK"] <= display_n].copy()

    bucket_segment_lookup = (
        stack_df.sort_values(["SEGMENT_STACK_ORDER", "RESERVING_SEGMENT_DISPLAY"])
        .drop_duplicates([PLACING_BASIS_GROUP_COLUMN, "SEGMENT_STACK_BUCKET"])
        .set_index([PLACING_BASIS_GROUP_COLUMN, "SEGMENT_STACK_BUCKET"])[
            "RESERVING_SEGMENT_DISPLAY"
        ]
        .to_dict()
    )
    segment_lookup_rows = [
        {
            PLACING_BASIS_GROUP_COLUMN: placing_basis,
            "SEGMENT_STACK_BUCKET": bucket,
            "RESERVING_SEGMENT_DISPLAY": bucket_segment_lookup.get(
                (placing_basis, bucket),
                "Remaining reserving segments"
                if bucket == "Remaining"
                else "No premium in this bucket",
            ),
        }
        for placing_basis in placing_basis_groups
        for bucket in bucket_order
    ]
    segment_lookup = pd.DataFrame(segment_lookup_rows)

    full_grid = (
        full_totals.assign(KEY=1)
        .merge(pd.DataFrame({"SEGMENT_STACK_BUCKET": bucket_order, "KEY": 1}), on="KEY")
        .drop(columns="KEY")
        .merge(
            segment_lookup,
            on=[PLACING_BASIS_GROUP_COLUMN, "SEGMENT_STACK_BUCKET"],
            how="left",
        )
    )
    plot_df = full_grid.merge(
        stack_df[
            [
                PLACING_BASIS_GROUP_COLUMN,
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
            PLACING_BASIS_GROUP_COLUMN,
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            PERIOD_LABEL_COLUMN,
            "SEGMENT_STACK_BUCKET",
        ],
        how="left",
    )
    for col in [PREMIUM_COLUMN, POLICY_COUNT_COLUMN, ROW_COUNT_COLUMN]:
        plot_df[col] = plot_df[col].fillna(0)
    plot_df["PLACING_BASIS_PERIOD_SHARE"] = np.where(
        plot_df["PLACING_BASIS_PERIOD_PREMIUM"] > 0,
        plot_df[PREMIUM_COLUMN] / plot_df["PLACING_BASIS_PERIOD_PREMIUM"],
        0,
    )
    plot_df["PLACING_BASIS_PERIOD_SHARE_DISPLAY"] = plot_df[
        "PLACING_BASIS_PERIOD_SHARE"
    ].map(_format_share)
    plot_df["SEGMENT_STACK_ORDER"] = plot_df["SEGMENT_STACK_BUCKET"].map(
        {bucket: i for i, bucket in enumerate(SEGMENT_STACK_BUCKETS)}
    )
    plot_df = plot_df.sort_values(
        [PERIOD_DATE_COLUMN, "Y_POS", "SEGMENT_STACK_ORDER"]
    )

    max_x = max(full_totals["PLACING_BASIS_PERIOD_PREMIUM"].max() * 1.35, 1)
    tick_vals = _premium_tick_values(max_x)
    tick_text = ["0" if value == 0 else format_currency(value) for value in tick_vals]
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
            _placing_basis_segment_stack_trace(
                temp,
                bucket,
                basis_stack_colors,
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
                _placing_basis_segment_stack_trace(
                    temp,
                    bucket,
                    basis_stack_colors,
                )
            )
        frames.append(
            go.Frame(
                name=period,
                data=frame_traces,
                layout=go.Layout(
                    annotations=_placing_basis_segment_stack_annotations(
                        period_totals, period_label, max_x
                    ),
                    title_text=(
                        "Placing Basis Gross Written Premium Ranking Over Time"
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
            "Placing Basis Gross Written Premium Ranking Over Time"
            f" - {initial_period_label}"
        ),
        template="plotly_white",
        autosize=True,
        height=820,
        font=dict(color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=80, r=160, t=80, b=125),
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
        annotations=_placing_basis_segment_stack_annotations(
            initial_totals, initial_period_label, max_x
        ),
        updatemenus=[_animation_buttons(frame_ids, y=-0.13, frame_duration=200)],
        sliders=[_period_slider(slider_steps, active=active_period_index)],
        showlegend=False,
    )
    return fig


def plot_placing_basis_premium_trend(premium_df, top_n, selected_period=None):
    """Create the animated Top N placing basis premium trend chart."""
    if premium_df.empty:
        return None

    placing_basis_groups = _top_placing_basis(premium_df, PREMIUM_COLUMN, top_n)
    df = premium_df[
        premium_df[PLACING_BASIS_GROUP_COLUMN].isin(placing_basis_groups)
    ].copy()
    df_period = _aggregate_placing_basis_premium_period_metrics(df)
    df_period = df_period.sort_values([PERIOD_DATE_COLUMN, PLACING_BASIS_GROUP_COLUMN])
    if df_period.empty:
        st.warning("No premium trend data is available for the selected Top N groups.")
        return None

    periods = _period_lookup_frame(df_period)
    period_list = periods[PERIOD_STR_COLUMN].tolist()
    if not period_list:
        return None

    date_lookup = dict(zip(periods[PERIOD_STR_COLUMN], periods[PERIOD_DATE_COLUMN]))
    basis_colors = _placing_basis_color_map(placing_basis_groups)
    initial_period = _initial_animation_period(period_list, selected_period)
    active_period_index = period_list.index(initial_period)
    initial_date = date_lookup[initial_period]
    initial_label = pd.to_datetime(initial_date).strftime("%b %Y")
    initial_df = df_period[df_period[PERIOD_DATE_COLUMN] <= initial_date].copy()

    fig = go.Figure()
    for placing_basis in placing_basis_groups:
        temp = initial_df[
            initial_df[PLACING_BASIS_GROUP_COLUMN] == placing_basis
        ].copy()
        fig.add_trace(_premium_line_trace(temp, placing_basis, basis_colors))

    frames = []
    for period in period_list:
        current_date = date_lookup[period]
        period_label = pd.to_datetime(current_date).strftime("%b %Y")
        frame_traces = []
        for placing_basis in placing_basis_groups:
            temp = df_period[
                (df_period[PLACING_BASIS_GROUP_COLUMN] == placing_basis)
                & (df_period[PERIOD_DATE_COLUMN] <= current_date)
            ].copy()
            frame_traces.append(_premium_line_trace(temp, placing_basis, basis_colors))

        frames.append(
            go.Frame(
                name=period,
                data=frame_traces,
                layout=go.Layout(
                    title_text=(
                        f"Top {len(placing_basis_groups)} Placing Basis Gross Written Premium Trend"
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

    min_y = max(df_period[PREMIUM_COLUMN].min(), 1)
    max_y = max(df_period[PREMIUM_COLUMN].max(), 1)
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
        2_000_000,
        5_000_000,
        10_000_000,
        25_000_000,
        50_000_000,
        100_000_000,
        250_000_000,
        500_000_000,
        1_000_000_000,
        2_000_000_000,
        5_000_000_000,
        10_000_000_000,
    ]
    y_tick_vals = [value for value in y_tick_vals if min_y * 0.5 <= value <= max_y * 1.3]
    if not y_tick_vals:
        y_tick_vals = _premium_tick_values(max_y * 1.25)[1:]
    y_tick_text = [format_currency(value) for value in y_tick_vals]

    fig.update_layout(
        title=f"Top {len(placing_basis_groups)} Placing Basis Gross Written Premium Trend - {initial_label}",
        template="plotly_white",
        autosize=True,
        height=850,
        font=dict(color="#111827"),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        margin=dict(l=110, r=300, t=80, b=130),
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
            title=dict(text="Placing Basis", font=dict(size=14, color="#111827")),
            x=1.01,
            y=1,
            font=dict(size=12, color="#111827"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#e5e7eb",
            borderwidth=1,
        ),
        updatemenus=[_animation_buttons(period_list, y=-0.13, frame_duration=700)],
        sliders=[_period_slider(slider_steps, active=active_period_index)],
    )
    return fig


def plot_placing_basis_lr_faceted_bubble(
    lr_df, top_n, selected_ulr_types, selected_period=None
):
    """Create one combined faceted bubble chart for selected weighted ULR types."""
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

    top_groups = _top_placing_basis(lr_df, LR_PREMIUM_COLUMN, top_n)
    chart_df = lr_df[lr_df[PLACING_BASIS_GROUP_COLUMN].isin(top_groups)].copy()
    if chart_df.empty:
        st.warning("No placing basis loss ratio data is available for the selected filters.")
        return None

    long_df = chart_df.melt(
        id_vars=[
            PLACING_BASIS_GROUP_COLUMN,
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
    placing_basis_order = (
        chart_df.groupby(PLACING_BASIS_GROUP_COLUMN)[LR_PREMIUM_COLUMN]
        .sum()
        .sort_values(ascending=False)
        .index
        .tolist()
    )

    fig = px.scatter(
        long_df,
        x="WEIGHTED_ULR",
        y=PLACING_BASIS_GROUP_COLUMN,
        size=LR_PREMIUM_COLUMN,
        color=LR_PREMIUM_COLUMN,
        facet_col="ULR_TYPE",
        facet_col_wrap=2,
        animation_frame=PERIOD_STR_COLUMN,
        animation_group=PLACING_BASIS_GROUP_COLUMN,
        size_max=52,
        color_continuous_scale="Viridis",
        hover_name=PLACING_BASIS_GROUP_COLUMN,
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
            PLACING_BASIS_GROUP_COLUMN: placing_basis_order,
            "ULR_TYPE": lr_type_order,
            PERIOD_STR_COLUMN: sorted(long_df[PERIOD_STR_COLUMN].unique()),
        },
        title="Placing Basis Premium Analysis by All Four Weighted Loss Ratios Over Time",
    )
    fig = _figure_with_initial_animation_frame(fig, initial_period)
    fig.update_layout(
        template="plotly_white",
        height=850,
        xaxis_title="Weighted ULR",
        yaxis_title="Placing Basis",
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
            categoryarray=placing_basis_order,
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


def render_placing_basis_page():
    _apply_page_style()

    st.title("Placing Basis Analysis")
    st.caption(
        "Monitor placing-basis-level premium movement and weighted loss ratio behaviour over accounting periods."
    )

    premium_df = prepare_placing_basis_premium_data(
        load_dataiku_dataset(PLACING_BASIS_PREMIUM_DATASET)
    )
    lr_df = prepare_placing_basis_lr_data(load_dataiku_dataset(PLACING_BASIS_LR_DATASET))

    if premium_df.empty and lr_df.empty:
        st.stop()

    st.sidebar.header("Placing Basis Filters")

    reserving_segment_options = _reserving_segment_options(premium_df)
    if not reserving_segment_options:
        reserving_segment_options = _reserving_segment_options(lr_df)
    selected_reserving_segment = None
    if reserving_segment_options:
        selected_reserving_segment = st.sidebar.selectbox(
            "Reserving segment",
            options=["All reserving segments", *reserving_segment_options],
            index=0,
            key="placing_basis_reserving_segment",
            help="Open the dropdown and type to search the available reserving segments.",
        )
        if selected_reserving_segment == "All reserving segments":
            selected_reserving_segment = None

    filtered_premium_df = _filter_reserving_segment(
        premium_df, selected_reserving_segment
    )
    filtered_lr_df = _filter_reserving_segment(lr_df, selected_reserving_segment)
    aggregated_premium_df = _aggregate_placing_basis_premium_period_metrics(
        filtered_premium_df
    )
    aggregated_lr_df = _aggregate_placing_basis_lr_period_metrics(filtered_lr_df)

    period_options = _period_options(aggregated_premium_df, aggregated_lr_df)
    latest_period = period_options[-1][0] if period_options else None
    period_labels = {period: label for period, label in period_options}

    top_n = st.sidebar.slider(
        "Top N placing basis groups", min_value=5, max_value=25, value=10
    )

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
        create_placing_basis_kpis(aggregated_premium_df, aggregated_lr_df, selected_period)

    with st.container():
        st.subheader("Placing Basis Premium Ranking Over Time")
        if (
            selected_reserving_segment is None
            and RESERVING_SEGMENT_COLUMN in filtered_premium_df.columns
        ):
            ranking_fig = plot_placing_basis_segment_stacked_ranking(
                filtered_premium_df, top_n, selected_period
            )
            if ranking_fig is None:
                ranking_fig = plot_placing_basis_ranking_bar_race(
                    aggregated_premium_df, top_n, selected_period
                )
        else:
            ranking_fig = plot_placing_basis_ranking_bar_race(
                aggregated_premium_df, top_n, selected_period
            )
        if ranking_fig:
            st.plotly_chart(ranking_fig, use_container_width=True)
        st.caption("Shows which placing basis groups dominate premium over time.")

    with st.container():
        st.subheader("Placing Basis Premium Trend Over Time")
        trend_fig = plot_placing_basis_premium_trend(
            aggregated_premium_df, top_n, selected_period
        )
        if trend_fig:
            st.plotly_chart(trend_fig, use_container_width=True)
        st.caption(
            "Shows how gross written premium changes across the top placing basis groups over accounting periods."
        )

    with st.container():
        st.subheader("Placing Basis Loss Ratio Diagnostic")
        lr_fig = plot_placing_basis_lr_faceted_bubble(
            aggregated_lr_df, top_n, selected_ulr_types, selected_period
        )
        if lr_fig:
            st.plotly_chart(lr_fig, use_container_width=True)
        st.caption(
            "Shows whether high-premium placing basis groups also have high or low weighted loss ratios."
        )

    with st.container():
        st.subheader("Placing Basis Insights")
        st.info(
            _placing_basis_insight_text(
                aggregated_premium_df,
                aggregated_lr_df,
                selected_period,
                selected_reserving_segment,
            )
        )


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


def _placing_basis_source_column(df):
    if PLACING_BASIS_COLUMN in df.columns:
        return PLACING_BASIS_COLUMN
    if PLACING_BASIS_FALLBACK_COLUMN in df.columns:
        return PLACING_BASIS_FALLBACK_COLUMN
    st.error(
        f"Missing required placing basis column: {PLACING_BASIS_COLUMN}"
    )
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


def _aggregate_placing_basis_premium_period_metrics(df, include_reserving_segment=False):
    if df.empty:
        return df.copy()

    group_columns = [
        PLACING_BASIS_GROUP_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
    ]
    if include_reserving_segment and RESERVING_SEGMENT_COLUMN in df.columns:
        group_columns.append(RESERVING_SEGMENT_COLUMN)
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


def _aggregate_placing_basis_lr_period_metrics(df):
    if df.empty:
        return df.copy()

    group_columns = [
        PLACING_BASIS_GROUP_COLUMN,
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


def _top_placing_basis(df, premium_column, top_n):
    if (
        df.empty
        or premium_column not in df.columns
        or PLACING_BASIS_GROUP_COLUMN not in df.columns
    ):
        return []
    return (
        df.groupby(PLACING_BASIS_GROUP_COLUMN, as_index=False)[premium_column]
        .sum()
        .sort_values(premium_column, ascending=False)
        .head(top_n)[PLACING_BASIS_GROUP_COLUMN]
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
    df_full, period_list, date_lookup, placing_basis_groups, steps_between_periods
):
    frames_data = []

    for i in range(len(period_list) - 1):
        p1 = period_list[i]
        p2 = period_list[i + 1]

        d1 = df_full[df_full[PERIOD_STR_COLUMN] == p1].set_index(
            PLACING_BASIS_GROUP_COLUMN
        )
        d2 = df_full[df_full[PERIOD_STR_COLUMN] == p2].set_index(
            PLACING_BASIS_GROUP_COLUMN
        )
        d1 = d1.reindex(placing_basis_groups).fillna(0)
        d2 = d2.reindex(placing_basis_groups).fillna(0)

        for step in range(steps_between_periods):
            t = step / steps_between_periods
            temp = pd.DataFrame(
                {
                    PLACING_BASIS_GROUP_COLUMN: placing_basis_groups,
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
    last_temp = (
        last_temp.set_index(PLACING_BASIS_GROUP_COLUMN)
        .reindex(placing_basis_groups)
        .fillna(0)
        .reset_index()
    )
    last_temp["FRAME_ID"] = f"{last_period}_00"
    last_temp[PERIOD_LABEL_COLUMN] = pd.to_datetime(date_lookup[last_period]).strftime(
        "%b %Y"
    )
    frames_data.append(
        last_temp[
            [
                PLACING_BASIS_GROUP_COLUMN,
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


def _placing_basis_color_map(placing_basis_groups):
    palette = (
        px.colors.qualitative.Bold
        + px.colors.qualitative.Set3
        + px.colors.qualitative.Pastel
        + px.colors.qualitative.Safe
    )
    return {
        placing_basis: palette[i % len(palette)]
        for i, placing_basis in enumerate(placing_basis_groups)
    }


def _placing_basis_stack_shades(base_color):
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
            max(0, min(255, int(float(channel)))) for channel in match.groups()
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


def _prepare_placing_basis_segment_stack_data(
    premium_df, top_n, top_segments_per_basis=3
):
    required_columns = [
        PLACING_BASIS_GROUP_COLUMN,
        RESERVING_SEGMENT_COLUMN,
        PERIOD_STR_COLUMN,
        PERIOD_DATE_COLUMN,
        PERIOD_LABEL_COLUMN,
        PREMIUM_COLUMN,
    ]
    if premium_df.empty or _missing_columns(premium_df, required_columns):
        return pd.DataFrame(), []

    top_placing_basis = _top_placing_basis(premium_df, PREMIUM_COLUMN, top_n)
    if not top_placing_basis:
        return pd.DataFrame(), []

    df = premium_df[
        premium_df[PLACING_BASIS_GROUP_COLUMN].isin(top_placing_basis)
    ].copy()
    _normalise_reserving_segment_column(df)
    df[PREMIUM_COLUMN] = pd.to_numeric(df[PREMIUM_COLUMN], errors="coerce")
    _ensure_count_columns(df)
    df = df.dropna(
        subset=[
            PLACING_BASIS_GROUP_COLUMN,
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
                PLACING_BASIS_GROUP_COLUMN,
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
            [PLACING_BASIS_GROUP_COLUMN, RESERVING_SEGMENT_COLUMN],
            as_index=False,
        )[PREMIUM_COLUMN]
        .sum()
        .sort_values(
            [PLACING_BASIS_GROUP_COLUMN, PREMIUM_COLUMN, RESERVING_SEGMENT_COLUMN],
            ascending=[True, False, True],
        )
    )
    segment_totals["SEGMENT_RANK"] = (
        segment_totals.groupby(PLACING_BASIS_GROUP_COLUMN).cumcount() + 1
    )
    top_segment_lookup = {
        (row[PLACING_BASIS_GROUP_COLUMN], row[RESERVING_SEGMENT_COLUMN]): int(
            row["SEGMENT_RANK"]
        )
        for _, row in segment_totals[
            segment_totals["SEGMENT_RANK"] <= top_segments_per_basis
        ].iterrows()
    }

    def segment_stack_bucket(row):
        rank = top_segment_lookup.get(
            (row[PLACING_BASIS_GROUP_COLUMN], row[RESERVING_SEGMENT_COLUMN])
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
                PLACING_BASIS_GROUP_COLUMN,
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
            [PERIOD_DATE_COLUMN, PLACING_BASIS_GROUP_COLUMN, "SEGMENT_STACK_ORDER"]
        )
    )
    return stack_df, top_placing_basis


def _bar_race_trace(df, basis_colors):
    return go.Bar(
        x=df[PREMIUM_COLUMN],
        y=df["Y_POS"],
        orientation="h",
        marker=dict(
            color=[
                basis_colors[placing_basis]
                for placing_basis in df[PLACING_BASIS_GROUP_COLUMN]
            ],
            line=dict(color="rgba(255,255,255,0.9)", width=1),
        ),
        width=0.78,
        text=[
            f"<b>{placing_basis}</b>  {format_currency(value)}"
            for placing_basis, value in zip(
                df[PLACING_BASIS_GROUP_COLUMN], df[PREMIUM_COLUMN]
            )
        ],
        textposition="outside",
        textfont=dict(size=13, color="#12304f"),
        cliponaxis=False,
        customdata=np.stack(
            [
                df[PLACING_BASIS_GROUP_COLUMN],
                df[POLICY_COUNT_COLUMN],
                df[ROW_COUNT_COLUMN],
                df[PERIOD_LABEL_COLUMN],
            ],
            axis=-1,
        ),
        hovertemplate=(
            "Placing Basis: %{customdata[0]}<br>"
            "Period: %{customdata[3]}<br>"
            "Gross Written Premium USD: $%{x:,.0f}<br>"
            "Policy Count: %{customdata[1]:,.0f}<br>"
            "Row Count: %{customdata[2]:,.0f}"
            "<extra></extra>"
        ),
    )


def _placing_basis_segment_stack_trace(df, bucket, basis_stack_colors):
    fallback_color = "#9ca3af"
    marker_colors = [
        basis_stack_colors.get(placing_basis, {}).get(bucket, fallback_color)
        for placing_basis in df[PLACING_BASIS_GROUP_COLUMN]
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
                PLACING_BASIS_GROUP_COLUMN,
                "RESERVING_SEGMENT_DISPLAY",
                "SEGMENT_STACK_BUCKET",
                PERIOD_LABEL_COLUMN,
                "PLACING_BASIS_PERIOD_SHARE_DISPLAY",
            ]
        ].to_numpy(),
        hovertemplate=(
            "Placing Basis: %{customdata[0]}<br>"
            "Reserving Segment: %{customdata[1]}<br>"
            "Stack Rank: %{customdata[2]}<br>"
            "Gross Written Premium USD: $%{x:,.0f}<br>"
            "Share of Placing Basis Premium: %{customdata[4]}<br>"
            "Accounting Period: %{customdata[3]}"
            "<extra></extra>"
        ),
    )


def _placing_basis_segment_stack_annotations(total_df, period_label, max_x):
    annotations = [_period_watermark(period_label, x=0.84, y=0.13, size=72)]
    if total_df.empty:
        return annotations

    labels_df = total_df[
        total_df["PLACING_BASIS_PERIOD_PREMIUM"] > 0
    ].sort_values("Y_POS")
    for _, row in labels_df.iterrows():
        annotations.append(
            dict(
                text=(
                    f"<b>{row[PLACING_BASIS_GROUP_COLUMN]}</b>  "
                    f"{format_currency(row['PLACING_BASIS_PERIOD_PREMIUM'])}"
                ),
                x=row["PLACING_BASIS_PERIOD_PREMIUM"] + max_x * 0.012,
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


def _premium_line_trace(df, placing_basis, basis_colors):
    return go.Scatter(
        x=df[PERIOD_DATE_COLUMN],
        y=df[PREMIUM_COLUMN],
        mode="lines+markers",
        name=placing_basis,
        line=dict(color=basis_colors[placing_basis], width=3),
        marker=dict(size=8, color=basis_colors[placing_basis]),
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
            parts.append(
                f"{ULR_SHORT_LABELS[col]} {_format_signed_points(row[change_col])}"
            )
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


def _placing_basis_premium_totals(period_premium_df):
    if period_premium_df.empty:
        return pd.DataFrame(
            columns=[PLACING_BASIS_GROUP_COLUMN, PREMIUM_COLUMN, "PREMIUM_SHARE"]
        )

    totals = (
        period_premium_df.groupby(PLACING_BASIS_GROUP_COLUMN, as_index=False)[
            PREMIUM_COLUMN
        ]
        .sum()
        .sort_values(PREMIUM_COLUMN, ascending=False)
    )
    total_premium = totals[PREMIUM_COLUMN].sum()
    totals["PREMIUM_SHARE"] = (
        totals[PREMIUM_COLUMN] / total_premium if total_premium > 0 else np.nan
    )
    return totals


def _placing_basis_lr_summary(period_lr_df, premium_totals):
    basis_lr = _normalised_ulr_frame(period_lr_df)
    if (
        basis_lr.empty
        or PLACING_BASIS_GROUP_COLUMN not in basis_lr.columns
        or LR_PREMIUM_COLUMN not in basis_lr.columns
    ):
        return pd.DataFrame()

    available_ulrs = [col for col in ULR_COLUMNS if col in basis_lr.columns]
    if not available_ulrs:
        return pd.DataFrame()

    rows = []
    for basis, group in basis_lr.groupby(PLACING_BASIS_GROUP_COLUMN, dropna=False):
        row = {PLACING_BASIS_GROUP_COLUMN: basis}
        row[LR_PREMIUM_COLUMN] = pd.to_numeric(
            group[LR_PREMIUM_COLUMN], errors="coerce"
        ).fillna(0).sum()
        for col in available_ulrs:
            row[col] = _weighted_average(group, col, LR_PREMIUM_COLUMN)
        rows.append(row)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    if not premium_totals.empty:
        summary = summary.merge(
            premium_totals[
                [PLACING_BASIS_GROUP_COLUMN, PREMIUM_COLUMN, "PREMIUM_SHARE"]
            ],
            on=PLACING_BASIS_GROUP_COLUMN,
            how="left",
        )
    else:
        summary[PREMIUM_COLUMN] = np.nan
        summary["PREMIUM_SHARE"] = np.nan

    lr_total = summary[LR_PREMIUM_COLUMN].sum()
    summary["DISPLAY_PREMIUM"] = summary[PREMIUM_COLUMN].fillna(
        summary[LR_PREMIUM_COLUMN]
    )
    fallback_share = (
        summary["DISPLAY_PREMIUM"] / lr_total if lr_total > 0 else np.nan
    )
    summary["DISPLAY_SHARE"] = summary["PREMIUM_SHARE"].fillna(fallback_share)
    summary["AVERAGE_ULR"] = summary[available_ulrs].mean(axis=1, skipna=True)
    summary["MAX_ULR"] = summary[available_ulrs].max(axis=1, skipna=True)
    summary["ALL_LOW_ULR"] = summary[available_ulrs].apply(
        lambda row: row.dropna().lt(INSIGHT_LOW_ULR).all() and row.notna().any(),
        axis=1,
    )
    return summary


def _placing_basis_detail(basis, basis_summary):
    rows = basis_summary[basis_summary[PLACING_BASIS_GROUP_COLUMN] == basis]
    if rows.empty:
        return f"**{basis}**: ULR detail not available."

    row = rows.iloc[0]
    return (
        f"**{basis}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
        f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}."
    )


def _material_high_ulr_basis(basis_summary, limit=4):
    if basis_summary.empty:
        return pd.DataFrame()
    high = basis_summary[
        (basis_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (basis_summary["MAX_ULR"] >= INSIGHT_HIGH_ULR)
    ].copy()
    return high.sort_values(
        ["MAX_ULR", "DISPLAY_PREMIUM"], ascending=[False, False]
    ).head(limit)


def _monitor_basis(basis_summary, limit=4):
    if basis_summary.empty:
        return pd.DataFrame()
    monitor = basis_summary[
        (basis_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (basis_summary["MAX_ULR"] >= INSIGHT_MONITOR_ULR)
        & (basis_summary["MAX_ULR"] < INSIGHT_HIGH_ULR)
    ].copy()
    return monitor.sort_values(
        ["MAX_ULR", "DISPLAY_PREMIUM"], ascending=[False, False]
    ).head(limit)


def _strong_basis_performers(basis_summary, limit=4):
    if basis_summary.empty:
        return pd.DataFrame()
    strong = basis_summary[
        (basis_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & basis_summary["ALL_LOW_ULR"]
    ].copy()
    return strong.sort_values(
        ["AVERAGE_ULR", "DISPLAY_PREMIUM"], ascending=[True, False]
    ).head(limit)


def _low_premium_data_quality_basis(basis_summary, limit=3):
    if basis_summary.empty:
        return pd.DataFrame()
    low = basis_summary[
        (basis_summary["DISPLAY_SHARE"] < INSIGHT_LOW_PREMIUM_SHARE)
        | basis_summary[PLACING_BASIS_GROUP_COLUMN]
        .astype("string")
        .str.contains("Unknown|No InRisk", case=False, regex=True)
    ].copy()
    return low.sort_values(
        ["DISPLAY_PREMIUM", "MAX_ULR"], ascending=[False, False]
    ).head(limit)


def _placing_basis_growth_summary(lr_df, selected_period, basis_summary):
    trend_source = _normalised_ulr_frame(lr_df)
    available_ulrs = [col for col in ULR_COLUMNS if col in trend_source.columns]
    if (
        trend_source.empty
        or not selected_period
        or not available_ulrs
        or PLACING_BASIS_GROUP_COLUMN not in trend_source.columns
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
    for basis, group in trend_source.groupby(PLACING_BASIS_GROUP_COLUMN, dropna=False):
        ordered = group.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
        selected_rows = ordered[ordered[PERIOD_STR_COLUMN] == selected_period]
        if selected_rows.empty:
            continue
        first = ordered.iloc[0]
        selected = selected_rows.iloc[-1]
        first_premium = first[LR_PREMIUM_COLUMN]
        selected_premium = selected[LR_PREMIUM_COLUMN]
        selected_ulrs = [
            selected[col] for col in available_ulrs if pd.notna(selected[col])
        ]
        if not selected_ulrs:
            continue

        summary_rows = basis_summary[basis_summary[PLACING_BASIS_GROUP_COLUMN] == basis]
        if summary_rows.empty:
            display_premium = selected_premium
            display_share = np.nan
            summary_ulrs = {}
        else:
            summary = summary_rows.iloc[0]
            display_premium = summary["DISPLAY_PREMIUM"]
            display_share = summary["DISPLAY_SHARE"]
            summary_ulrs = {
                col: summary[col]
                for col in available_ulrs
                if col in summary.index and pd.notna(summary[col])
            }

        movements = [
            selected[col] - first[col]
            for col in available_ulrs
            if pd.notna(first[col]) and pd.notna(selected[col])
        ]
        ulr_changes = {
            f"{col}_CHANGE": selected[col] - first[col]
            for col in available_ulrs
            if pd.notna(first[col]) and pd.notna(selected[col])
        }
        rows.append(
            {
                PLACING_BASIS_GROUP_COLUMN: basis,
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

    return pd.DataFrame(rows)


def _largest_growth_basis(growth_summary, limit=5):
    if growth_summary.empty:
        return pd.DataFrame()
    growers = growth_summary[growth_summary["PREMIUM_CHANGE"] > 0].copy()
    return growers.sort_values("PREMIUM_CHANGE", ascending=False).head(limit)


def _growth_watchlist_basis(growth_summary, limit=4):
    if growth_summary.empty:
        return pd.DataFrame()
    watchlist = growth_summary[
        (growth_summary["DISPLAY_SHARE"] >= INSIGHT_MATERIALITY_SHARE)
        & (growth_summary["PREMIUM_CHANGE"] > 0)
        & (growth_summary["MAX_ULR_DETERIORATION"] > 0)
        & (growth_summary["MAX_SELECTED_ULR"] >= INSIGHT_MONITOR_ULR)
    ].copy()
    return watchlist.sort_values(
        ["MAX_ULR_DETERIORATION", "PREMIUM_CHANGE"], ascending=[False, False]
    ).head(limit)


def _placing_basis_insight_text(
    premium_df, lr_df, selected_period, selected_reserving_segment=None
):
    period = selected_period or _latest_period(premium_df)
    period_premium_df = _filter_period(premium_df, period)
    period_lr_df = _filter_period(lr_df, period)

    if period_premium_df.empty:
        return "Placing basis insights are not available for the selected accounting period."

    period_display = (
        period_premium_df[PERIOD_LABEL_COLUMN].iloc[0]
        if PERIOD_LABEL_COLUMN in period_premium_df.columns
        else period
    )

    basis_totals = _placing_basis_premium_totals(period_premium_df)
    basis_summary = _placing_basis_lr_summary(period_lr_df, basis_totals)
    total_premium = (
        basis_totals[PREMIUM_COLUMN].sum() if not basis_totals.empty else 0
    )
    basis_count = (
        basis_totals[PLACING_BASIS_GROUP_COLUMN].nunique()
        if not basis_totals.empty
        else 0
    )
    top_three_share = (
        basis_totals.head(3)["PREMIUM_SHARE"].sum()
        if not basis_totals.empty
        else 0
    )
    top_five_share = (
        basis_totals.head(5)["PREMIUM_SHARE"].sum()
        if not basis_totals.empty
        else 0
    )

    if basis_totals.empty:
        concentration_lines = [
            "- Placing basis premium concentration cannot be calculated for this period."
        ]
        largest_lines = ["- Largest placing-basis ULR detail is not available."]
    else:
        top_row = basis_totals.iloc[0]
        top_five_names = basis_totals.head(5)[PLACING_BASIS_GROUP_COLUMN].tolist()
        concentration_lines = [
            f"- Total placing basis premium for {period_display}: {format_currency(total_premium)} across {basis_count:,} groups.",
            f"- Largest group: **{top_row[PLACING_BASIS_GROUP_COLUMN]}** with {format_currency(top_row[PREMIUM_COLUMN])}, {_format_share(top_row['PREMIUM_SHARE'])} of premium.",
            f"- Top 3 share: {_format_share(top_three_share)}; top 5 share: {_format_share(top_five_share)}.",
            f"- Key groups by premium: {', '.join(top_five_names)}.",
        ]
        if top_five_share >= 0.80:
            concentration_lines.append(
                "- Premium is highly concentrated; most movement will come from these largest groups."
            )
        else:
            concentration_lines.append(
                "- Premium is less concentrated than expected across placing basis groups."
            )

        largest_lines = [
            f"- {_placing_basis_detail(basis, basis_summary)}"
            for basis in basis_totals.head(3)[PLACING_BASIS_GROUP_COLUMN].tolist()
        ]
        largest_lines.append(
            "- These groups matter commercially because of size, but the main review list is driven by material premium plus elevated ULR."
        )

    high = _material_high_ulr_basis(basis_summary)
    if high.empty:
        high_lines = [
            "- No material placing basis group has a ULR at or above the 70% high-ULR threshold.",
            "- This is the main positive message: premium is concentrated, but there is no severe placing-basis-level ULR stress.",
        ]
    else:
        high_lines = [
            "- These groups have material premium and at least one ULR above the high threshold."
        ]
        for _, row in high.iterrows():
            high_lines.append(
                f"- **{row[PLACING_BASIS_GROUP_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}. "
                f"Highest view: {_max_ulr_label(row)} at {format_ulr(row['MAX_ULR'])}."
            )

    monitor = _monitor_basis(basis_summary)
    if monitor.empty:
        monitor_lines = [
            "- No material placing basis group sits in the 60%-70% monitor range."
        ]
    else:
        monitor_lines = [
            "- These are not severe red flags, but they are the most useful placing-basis monitoring list."
        ]
        for _, row in monitor.iterrows():
            monitor_lines.append(
                f"- **{row[PLACING_BASIS_GROUP_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}; "
                f"average ULR {format_ulr(row['AVERAGE_ULR'])}. "
                f"Monitor: {_max_ulr_label(row)} is {format_ulr(row['MAX_ULR'])}."
            )

    strong = _strong_basis_performers(basis_summary)
    if strong.empty:
        strong_lines = [
            "- No material placing basis group is below 60% across all available ULR views."
        ]
    else:
        strong_lines = [
            "- These material groups have all available ULR views below 60%."
        ]
        for _, row in strong.iterrows():
            strong_lines.append(
                f"- **{row[PLACING_BASIS_GROUP_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}; "
                f"average ULR {format_ulr(row['AVERAGE_ULR'])}."
            )

    low_quality = _low_premium_data_quality_basis(basis_summary)
    if low_quality.empty:
        low_quality_lines = [
            "- No low-premium placing basis category stands out as a portfolio priority."
        ]
    else:
        low_quality_lines = [
            "- These categories should be treated as data-quality checks or small exposures, not portfolio-level priorities."
        ]
        for _, row in low_quality.iterrows():
            low_quality_lines.append(
                f"- **{row[PLACING_BASIS_GROUP_COLUMN]}**: premium {format_currency(row['DISPLAY_PREMIUM'])} "
                f"({_format_share(row['DISPLAY_SHARE'])} share); {_ulr_text(row)}."
            )

    growth_summary = _placing_basis_growth_summary(lr_df, period, basis_summary)
    largest_growth = _largest_growth_basis(growth_summary)
    if largest_growth.empty:
        growth_lines = [
            "- Premium growth detail is not available for the selected period."
        ]
    else:
        first_period = largest_growth["FIRST_PERIOD"].iloc[0]
        growth_lines = [
            f"- Largest growth is measured from {first_period} to {period}."
        ]
        for _, row in largest_growth.iterrows():
            growth_lines.append(
                f"- **{row[PLACING_BASIS_GROUP_COLUMN]}**: premium change {_format_signed_currency(row['PREMIUM_CHANGE'])} "
                f"({_format_share(row['PREMIUM_GROWTH'])}); current premium {format_currency(row['DISPLAY_PREMIUM'])}; "
                f"current ULRs: {_ulr_text(row)}."
            )

    growth_watchlist = _growth_watchlist_basis(growth_summary)
    if growth_watchlist.empty:
        trend_lines = [
            "- No material growth-plus-worsening-ULR placing basis item stands out for this period."
        ]
    else:
        trend_lines = [
            "- These groups are growing while at least one ULR view is moving upward."
        ]
        for _, row in growth_watchlist.iterrows():
            trend_lines.append(
                f"- **{row[PLACING_BASIS_GROUP_COLUMN]}**: premium change {_format_signed_currency(row['PREMIUM_CHANGE'])}; "
                f"max ULR deterioration {_format_signed_points(row['MAX_ULR_DETERIORATION'])}; "
                f"movement: {_ulr_change_text(row)}."
            )

    conclusion = (
        "Overall: placing basis shows high premium concentration, no severe ULR stress, "
        "and a focused monitoring list driven by material groups closest to the 70% threshold."
    )

    sections = [
        "### Placing Basis Insights - Clean Business Takeaways",
        f"**Period:** {period_display}",
        f"**Reserving segment:** {selected_reserving_segment or 'All reserving segments'}",
        "GW = Gross Written, GE = Gross Earned, NW = Net Written, NE = Net Earned",
        "**1. Premium concentration**",
        *concentration_lines,
        "**2. Largest groups are not severe ULR concerns**",
        *largest_lines,
        "**3. Material high-ULR red flags**",
        *high_lines,
        "**4. Main monitoring groups**",
        *monitor_lines,
        "**5. Strong material performers**",
        *strong_lines,
        "**6. Low-premium and data-quality categories**",
        *low_quality_lines,
        "**7. Premium growth**",
        *growth_lines,
        "**8. Growth plus worsening ULR watchlist**",
        *trend_lines,
        "**9. Final stakeholder message**",
        f"- {conclusion}",
    ]
    return _insight_markdown("\n\n".join(sections))
