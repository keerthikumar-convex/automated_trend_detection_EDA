"""
Country Loss Ratio Diagnostic business insight tables.

Copy this script into a Dataiku Python notebook and run top to bottom.
It reads live Dataiku datasets, creates numeric country-level diagnostic tables,
and does not write back to any Dataiku dataset.
"""

import warnings

import numpy as np
import pandas as pd

try:
    import dataiku
except ImportError:
    dataiku = None

try:
    import plotly.express as px
except ImportError:
    px = None

try:
    display
except NameError:
    def display(obj):
        print(obj)


# ---------------------------------------------------------------------------
# User controls
# ---------------------------------------------------------------------------

PRIMARY_DATASET = "COUNTRY_PREMIUM_LR_ANALYSIS"
OPTIONAL_PREMIUM_DATASET = "AUTO_TREND_COUNTRY_PREMIUM_BY_PERIOD"
OPTIONAL_RISK_COUNTRY_DATASET = "RISK_COUNTRY_PREMIUM_LR_ANALYSIS"

LOAD_OPTIONAL_DATASETS = True
CREATE_PLOTS = True

SELECTED_PERIOD = None  # None = latest available period, or set a string like "202412"
SELECTED_SEGMENT = "All"  # "All" or a specific reserving segment
TOP_N = 20
MATERIALITY_PREMIUM_SHARE = 0.01
HIGH_ULR_THRESHOLD = 75
LOW_ULR_THRESHOLD = 55
VERY_HIGH_ULR_THRESHOLD = 100
SIMILAR_GAP_POINTS = 5
MATERIAL_GAP_POINTS = 10
STABLE_TREND_POINTS = 2
TOP_PRIORITY_COUNTRY_COUNT_FOR_TREND_CHART = 10


PERIOD_COL = "ACCOUNTING_PERIOD"
PERIOD_DATE_COL = "ACCOUNTING_DATE"
COUNTRY_COL = "COUNTRY"
SEGMENT_COL = "RESERVING_SEGMENT"
PREMIUM_COL = "TOTAL_PREMIUM"
POLICY_COUNT_COL = "POLICY_COUNT"
ROW_COUNT_COL = "ROW_COUNT"

ULR_COLUMNS = [
    "WEIGHTED_GW_ULR",
    "WEIGHTED_GE_ULR",
    "WEIGHTED_NW_ULR",
    "WEIGHTED_NE_ULR",
]

ULR_SHORT_NAMES = {
    "WEIGHTED_GW_ULR": "GW",
    "WEIGHTED_GE_ULR": "GE",
    "WEIGHTED_NW_ULR": "NW",
    "WEIGHTED_NE_ULR": "NE",
}

ULR_FRIENDLY_LABELS = {
    "WEIGHTED_GW_ULR": "Gross Written ULR",
    "WEIGHTED_GE_ULR": "Gross Earned ULR",
    "WEIGHTED_NW_ULR": "Net Written ULR",
    "WEIGHTED_NE_ULR": "Net Earned ULR",
}

NULL_COUNT_COLUMNS = {
    "WEIGHTED_GW_ULR": "NULL_GW_ULR_ROW_COUNT",
    "WEIGHTED_GE_ULR": "NULL_GE_ULR_ROW_COUNT",
    "WEIGHTED_NW_ULR": "NULL_NW_ULR_ROW_COUNT",
    "WEIGHTED_NE_ULR": "NULL_NE_ULR_ROW_COUNT",
}


# ---------------------------------------------------------------------------
# Helpers requested for notebook use
# ---------------------------------------------------------------------------

def safe_display(title, df, n=20, note=None):
    """Print a title, display a table safely, and show a short business note."""
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)

    if df is None or len(df) == 0:
        print("No rows available for this table.")
    else:
        display(df.head(n).copy())

    if note:
        print("\nBusiness interpretation: " + note)


def normalize_ulr_columns(df):
    """
    Create normalized percentage ULR columns ending in _PCT.

    If a ULR column is mostly decimal-style values, for example 0.65,
    the normalized percentage column is multiplied by 100. If values already
    look like percentages, for example 65, values are kept as-is.
    """
    cleaned = df.copy()
    for col in [c for c in ULR_COLUMNS if c in cleaned.columns]:
        numeric = pd.to_numeric(cleaned[col], errors="coerce")
        non_null_abs = numeric.dropna().abs()
        mostly_decimal = (
            len(non_null_abs) > 0
            and (non_null_abs <= 3).mean() >= 0.80
        )
        cleaned[col] = numeric
        cleaned[pct_col(col)] = numeric * 100 if mostly_decimal else numeric
    return cleaned


def weighted_average_ulr(group, ulr_col, premium_col):
    """Premium-weighted ULR average, excluding rows where premium or ULR is null."""
    if ulr_col not in group.columns or premium_col not in group.columns:
        return np.nan

    values = pd.to_numeric(group[ulr_col], errors="coerce")
    weights = pd.to_numeric(group[premium_col], errors="coerce")
    valid = values.notna() & weights.notna() & (weights > 0)

    denominator = weights[valid].sum()
    if denominator == 0:
        return np.nan
    return (values[valid] * weights[valid]).sum() / denominator


def classify_materiality(premium, total_premium, threshold):
    """Classify a premium amount as material or low premium."""
    if pd.isna(premium) or pd.isna(total_premium) or total_premium <= 0:
        return "Unknown premium"
    premium_share = premium / total_premium
    if premium_share >= threshold:
        return "Material"
    return "Low premium"


def classify_ulr(ulr_pct):
    """Classify a normalized ULR percentage into business-friendly buckets."""
    if pd.isna(ulr_pct):
        return "No ULR data"
    if ulr_pct >= VERY_HIGH_ULR_THRESHOLD:
        return "Very high ULR"
    if ulr_pct >= HIGH_ULR_THRESHOLD:
        return "High ULR"
    if ulr_pct <= LOW_ULR_THRESHOLD:
        return "Low / good ULR"
    return "Moderate ULR"


# ---------------------------------------------------------------------------
# General utility functions
# ---------------------------------------------------------------------------

def pct_col(ulr_col):
    return f"{ulr_col}_PCT"


def ulr_pct_cols():
    return [pct_col(col) for col in ULR_COLUMNS]


def pretty_ulr_name(ulr_col):
    return ULR_FRIENDLY_LABELS.get(ulr_col, ulr_col)


def pretty_pct_name(ulr_col):
    return f"{ULR_SHORT_NAMES.get(ulr_col, ulr_col)} %"


def load_dataiku_dataframe(dataset_name, required=True):
    """Read a Dataiku dataset and uppercase column names."""
    if dataiku is None:
        message = (
            "The dataiku package is not available in this Python environment. "
            "Run this script inside a Dataiku Python notebook."
        )
        if required:
            raise RuntimeError(message)
        warnings.warn(message)
        return pd.DataFrame()

    try:
        df = dataiku.Dataset(dataset_name).get_dataframe()
    except Exception as exc:
        if required:
            raise RuntimeError(f"Unable to load required dataset {dataset_name}: {exc}")
        warnings.warn(f"Optional dataset {dataset_name} was not loaded: {exc}")
        return pd.DataFrame()

    df = df.copy()
    df.columns = [str(col).strip().upper() for col in df.columns]
    return df


def clean_text_dimension(series, unknown_value="Unknown"):
    cleaned = series.astype("string").str.strip()
    unknown = cleaned.isna() | (cleaned == "") | (cleaned.str.lower() == "nan")
    cleaned = cleaned.mask(unknown, unknown_value)
    return cleaned


def clean_accounting_period(df):
    """Clean ACCOUNTING_PERIOD as YYYYMM string and create ACCOUNTING_DATE."""
    cleaned = df.copy()
    if PERIOD_COL not in cleaned.columns:
        raise ValueError(f"Required column missing: {PERIOD_COL}")

    period = (
        cleaned[PERIOD_COL]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    parsed_period = period.str.extract(r"(\d{6})", expand=False)
    cleaned[PERIOD_COL] = parsed_period.fillna(period)
    cleaned[PERIOD_DATE_COL] = pd.to_datetime(
        cleaned[PERIOD_COL], format="%Y%m", errors="coerce"
    )
    return cleaned


def prepare_primary_dataset(df):
    """Standardize and type the main country loss-ratio dataset."""
    cleaned = clean_accounting_period(df)

    required_columns = [COUNTRY_COL, SEGMENT_COL, PREMIUM_COL]
    missing = [col for col in required_columns if col not in cleaned.columns]
    if missing:
        raise ValueError(f"Required column(s) missing from primary dataset: {missing}")

    cleaned[COUNTRY_COL] = clean_text_dimension(cleaned[COUNTRY_COL])
    cleaned[SEGMENT_COL] = clean_text_dimension(cleaned[SEGMENT_COL])
    cleaned[PREMIUM_COL] = pd.to_numeric(cleaned[PREMIUM_COL], errors="coerce")

    for count_col in [POLICY_COUNT_COL, ROW_COUNT_COL] + list(NULL_COUNT_COLUMNS.values()):
        if count_col in cleaned.columns:
            cleaned[count_col] = pd.to_numeric(cleaned[count_col], errors="coerce").fillna(0)

    cleaned = normalize_ulr_columns(cleaned)
    cleaned = cleaned.dropna(subset=[PERIOD_COL, PERIOD_DATE_COL, PREMIUM_COL])
    cleaned = cleaned[cleaned[PREMIUM_COL].notna()].copy()
    return cleaned


def prepare_optional_premium_dataset(df):
    """Clean optional country premium dataset for policy-count enrichment."""
    if df.empty:
        return df

    cleaned = clean_accounting_period(df)
    if "ASSURED_COUNTRY" in cleaned.columns and COUNTRY_COL not in cleaned.columns:
        cleaned[COUNTRY_COL] = cleaned["ASSURED_COUNTRY"]
    if "GROSS_WRITTEN_PREMIUM" in cleaned.columns and PREMIUM_COL not in cleaned.columns:
        cleaned[PREMIUM_COL] = cleaned["GROSS_WRITTEN_PREMIUM"]

    required = [PERIOD_COL, COUNTRY_COL, SEGMENT_COL]
    if any(col not in cleaned.columns for col in required):
        return pd.DataFrame()

    cleaned[COUNTRY_COL] = clean_text_dimension(cleaned[COUNTRY_COL])
    cleaned[SEGMENT_COL] = clean_text_dimension(cleaned[SEGMENT_COL])

    for numeric_col in [PREMIUM_COL, POLICY_COUNT_COL, ROW_COUNT_COL]:
        if numeric_col in cleaned.columns:
            cleaned[numeric_col] = pd.to_numeric(cleaned[numeric_col], errors="coerce").fillna(0)

    keep = [
        col for col in [
            PERIOD_COL,
            PERIOD_DATE_COL,
            COUNTRY_COL,
            SEGMENT_COL,
            PREMIUM_COL,
            POLICY_COUNT_COL,
            ROW_COUNT_COL,
        ] if col in cleaned.columns
    ]
    return cleaned[keep].copy()


def aggregate_country_period(df):
    """
    Aggregate to country-period rows.

    Segment-level weighted ULRs are re-weighted by TOTAL_PREMIUM. Rows with null
    ULR for a specific ULR type are excluded from that ULR denominator.
    """
    group_cols = [PERIOD_COL, PERIOD_DATE_COL, COUNTRY_COL]
    available_null_cols = [col for col in NULL_COUNT_COLUMNS.values() if col in df.columns]
    available_count_cols = [col for col in [POLICY_COUNT_COL, ROW_COUNT_COL] if col in df.columns]

    rows = []
    for keys, group in df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row[PREMIUM_COL] = pd.to_numeric(group[PREMIUM_COL], errors="coerce").sum()

        for count_col in available_count_cols:
            row[count_col] = pd.to_numeric(group[count_col], errors="coerce").fillna(0).sum()
        for null_col in available_null_cols:
            row[null_col] = pd.to_numeric(group[null_col], errors="coerce").fillna(0).sum()
        for ulr_col in ULR_COLUMNS:
            normalized_col = pct_col(ulr_col)
            if normalized_col in group.columns:
                row[normalized_col] = weighted_average_ulr(group, normalized_col, PREMIUM_COL)
        rows.append(row)

    aggregated = pd.DataFrame(rows)
    if not aggregated.empty:
        aggregated = aggregated.sort_values([PERIOD_DATE_COL, PREMIUM_COL], ascending=[True, False])
    return aggregated


def aggregate_segment_driver_frame(df):
    """Aggregate selected-period rows to country, segment rows."""
    group_cols = [PERIOD_COL, PERIOD_DATE_COL, COUNTRY_COL, SEGMENT_COL]
    available_null_cols = [col for col in NULL_COUNT_COLUMNS.values() if col in df.columns]
    available_count_cols = [col for col in [POLICY_COUNT_COL, ROW_COUNT_COL] if col in df.columns]

    rows = []
    for keys, group in df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row[PREMIUM_COL] = pd.to_numeric(group[PREMIUM_COL], errors="coerce").sum()
        for count_col in available_count_cols:
            row[count_col] = pd.to_numeric(group[count_col], errors="coerce").fillna(0).sum()
        for null_col in available_null_cols:
            row[null_col] = pd.to_numeric(group[null_col], errors="coerce").fillna(0).sum()
        for ulr_col in ULR_COLUMNS:
            normalized_col = pct_col(ulr_col)
            if normalized_col in group.columns:
                row[normalized_col] = weighted_average_ulr(group, normalized_col, PREMIUM_COL)
        rows.append(row)
    return pd.DataFrame(rows)


def enrich_counts_from_optional_premium(primary_df, optional_premium_df):
    """Add policy count from the optional premium dataset when primary lacks it."""
    if optional_premium_df.empty:
        return primary_df
    if POLICY_COUNT_COL in primary_df.columns:
        return primary_df
    if POLICY_COUNT_COL not in optional_premium_df.columns:
        return primary_df

    counts = (
        optional_premium_df
        .groupby([PERIOD_COL, COUNTRY_COL, SEGMENT_COL], dropna=False)[POLICY_COUNT_COL]
        .sum()
        .reset_index()
    )
    enriched = primary_df.merge(
        counts,
        on=[PERIOD_COL, COUNTRY_COL, SEGMENT_COL],
        how="left",
    )
    enriched[POLICY_COUNT_COL] = enriched[POLICY_COUNT_COL].fillna(0)
    return enriched


def add_selected_period_metrics(df):
    """Add premium share and ULR summary columns to a selected-period frame."""
    enriched = df.copy()
    total_premium = enriched[PREMIUM_COL].sum()
    enriched["PREMIUM_SHARE_PCT"] = np.where(
        total_premium > 0,
        enriched[PREMIUM_COL] / total_premium * 100,
        np.nan,
    )
    available_ulrs = [col for col in ulr_pct_cols() if col in enriched.columns]
    enriched["AVERAGE_ULR_PCT"] = enriched[available_ulrs].mean(axis=1, skipna=True)
    enriched["MAX_ULR_PCT"] = enriched[available_ulrs].max(axis=1, skipna=True)
    enriched["MIN_ULR_PCT"] = enriched[available_ulrs].min(axis=1, skipna=True)
    enriched["AVAILABLE_ULR_TYPES"] = enriched[available_ulrs].notna().sum(axis=1)
    enriched["ULR_TYPES_ABOVE_THRESHOLD"] = (
        enriched[available_ulrs] >= HIGH_ULR_THRESHOLD
    ).sum(axis=1)
    enriched["ULR_TYPES_BELOW_THRESHOLD"] = (
        enriched[available_ulrs] <= LOW_ULR_THRESHOLD
    ).sum(axis=1)
    enriched["ULR_SPREAD"] = enriched["MAX_ULR_PCT"] - enriched["MIN_ULR_PCT"]
    enriched["MATERIALITY_FLAG"] = enriched.apply(
        lambda row: classify_materiality(
            row[PREMIUM_COL],
            total_premium,
            MATERIALITY_PREMIUM_SHARE,
        ),
        axis=1,
    )
    return enriched


def rename_output_columns(df):
    """Return a display copy with business-friendly column names."""
    output = df.copy()
    rename_map = {
        COUNTRY_COL: "Country",
        SEGMENT_COL: "Reserving Segment",
        PERIOD_COL: "Accounting Period",
        "PRIOR_PERIOD": "Prior Period",
        PREMIUM_COL: "Total Premium",
        "PREMIUM_SHARE_PCT": "Premium Share %",
        POLICY_COUNT_COL: "Policy Count",
        ROW_COUNT_COL: "Row Count",
        "RANK": "Rank",
        "MATERIALITY_FLAG": "Materiality Flag",
        "ULR_CLASSIFICATION": "ULR Classification",
        "MAX_ULR_PCT": "Max ULR %",
        "AVERAGE_ULR_PCT": "Average ULR %",
        "MIN_ULR_PCT": "Min ULR %",
        "AVAILABLE_ULR_TYPES": "Available ULR Types",
        "ULR_TYPES_ABOVE_THRESHOLD": "ULR Types Above Threshold",
        "ULR_TYPES_BELOW_THRESHOLD": "ULR Types Below Threshold",
        "ULR_SPREAD": "ULR Spread",
        "PRIOR_ULR_PCT": "Prior ULR %",
        "CURRENT_ULR_PCT": "Current ULR %",
        "CHANGE_POINTS": "Change Points",
        "MOVEMENT_DIRECTION": "Movement Direction",
        "SELECTED_ULR_PCT": "Selected ULR %",
        "ULR_TYPE": "ULR Type",
        "PRIORITY_LABEL": "Priority Label",
        "STRENGTH_LABEL": "Strength Label",
        "NOTE": "Note",
        "ISSUE_ULR_TYPE": "ULR Type Causing Issue",
        "INTERPRETATION": "Interpretation",
        "OVERALL_CLASSIFICATION": "Overall Classification",
        "FIRST_PERIOD": "First Period",
        "LATEST_PERIOD": "Latest Period",
        "FIRST_PREMIUM": "First Premium",
        "LATEST_PREMIUM": "Latest Premium",
        "PREMIUM_CHANGE": "Premium Change",
        "PREMIUM_CHANGE_PCT": "Premium Change %",
        "FIRST_AVERAGE_ULR_PCT": "First Average ULR %",
        "LATEST_AVERAGE_ULR_PCT": "Latest Average ULR %",
        "ULR_CHANGE_POINTS": "ULR Change Points",
        "TREND_CLASSIFICATION": "Trend Classification",
        "SEGMENT_PREMIUM_SHARE_WITHIN_COUNTRY_PCT": "Segment Premium Share Within Country %",
        "TOP_SEGMENT_DRIVER": "Top Segment Driver",
        "PRIORITY_RANK": "Priority Rank",
        "REVIEW_PRIORITY": "Review Priority",
        "REVIEW_SCORE": "Review Score",
        "NULL_ULR_ROW_COUNT_TOTAL": "Null ULR Row Count Total",
        "DATA_QUALITY_FLAG": "Data Quality Flag",
    }
    for ulr_col in ULR_COLUMNS:
        rename_map[pct_col(ulr_col)] = pretty_pct_name(ulr_col)
        rename_map[f"{ULR_SHORT_NAMES[ulr_col]}_MINUS_NET"] = f"{ULR_SHORT_NAMES[ulr_col]} Minus Net"
    output = output.rename(columns=rename_map)
    return format_numeric_columns(output)


def format_numeric_columns(df):
    """Round percentages and premium amounts for display without changing calculations."""
    output = df.copy()
    for col in output.columns:
        if output[col].dtype.kind not in "biufc":
            continue
        if "%" in col or "Share" in col or "ULR" in col or "Change Points" in col or "Spread" in col:
            output[col] = output[col].round(2)
        elif "Premium" in col:
            output[col] = output[col].round(0)
    return output


def selected_ulr_columns_present(df):
    return [col for col in ulr_pct_cols() if col in df.columns]


def add_null_total(df):
    output = df.copy()
    null_cols = [col for col in NULL_COUNT_COLUMNS.values() if col in output.columns]
    if null_cols:
        output["NULL_ULR_ROW_COUNT_TOTAL"] = output[null_cols].sum(axis=1)
    else:
        output["NULL_ULR_ROW_COUNT_TOTAL"] = 0
    return output


def high_ulr_count(df, ulr_cols):
    return (df[ulr_cols] >= HIGH_ULR_THRESHOLD).sum(axis=1)


def all_available_ulrs_lte(row, ulr_cols, threshold):
    available = row[ulr_cols].dropna()
    return len(available) > 0 and (available <= threshold).all()


def any_available_ulr_gte(row, ulr_cols, threshold):
    available = row[ulr_cols].dropna()
    return len(available) > 0 and (available >= threshold).any()


def max_ulr_type(row):
    values = row[[col for col in ulr_pct_cols() if col in row.index]].dropna()
    if values.empty:
        return "No ULR data"
    max_col = values.idxmax().replace("_PCT", "")
    return pretty_ulr_name(max_col)


def classify_net_gap(value):
    if pd.isna(value) or abs(value) < SIMILAR_GAP_POINTS:
        return "Similar"
    if value > 0:
        return "Net better than gross"
    return "Net worse than gross"


def classify_written_earned_gap(gw_minus_ge, nw_minus_ne):
    gaps = [x for x in [gw_minus_ge, nw_minus_ne] if pd.notna(x)]
    if not gaps or max(abs(x) for x in gaps) < SIMILAR_GAP_POINTS:
        return "Similar"
    avg_gap = np.nanmean(gaps)
    if avg_gap > 0:
        return "Earned better than written"
    return "Earned worse than written"


def classify_consistency(row):
    if row["AVAILABLE_ULR_TYPES"] == 0:
        return "Insufficient ULR data"
    if row["ULR_TYPES_ABOVE_THRESHOLD"] == row["AVAILABLE_ULR_TYPES"]:
        return "Weak across ULRs"
    if row["ULR_TYPES_BELOW_THRESHOLD"] == row["AVAILABLE_ULR_TYPES"]:
        return "Strong across ULRs"
    return "Mixed"


def classify_trend(premium_change, ulr_change_points):
    if pd.isna(premium_change) or pd.isna(ulr_change_points):
        return "Stable/mixed"
    growing = premium_change > 0
    shrinking = premium_change < 0
    worsening = ulr_change_points > STABLE_TREND_POINTS
    improving = ulr_change_points < -STABLE_TREND_POINTS
    stable_or_improving = ulr_change_points <= STABLE_TREND_POINTS

    if growing and worsening:
        return "Growing premium + worsening ULR"
    if growing and stable_or_improving:
        return "Growing premium + improving/stable ULR"
    if shrinking and worsening:
        return "Shrinking premium + worsening ULR"
    if shrinking and improving:
        return "Shrinking premium + improving ULR"
    return "Stable/mixed"


def classify_review_priority(row):
    if (
        row.get("PREMIUM_SHARE_PCT", 0) >= MATERIALITY_PREMIUM_SHARE * 100
        and row.get("MAX_ULR_PCT", -np.inf) >= HIGH_ULR_THRESHOLD
    ):
        return "Priority 1 - material and high ULR"
    if (
        row.get("PREMIUM_SHARE_PCT", 0) >= MATERIALITY_PREMIUM_SHARE * 100
        or row.get("TREND_CLASSIFICATION") in [
            "Growing premium + worsening ULR",
            "Shrinking premium + worsening ULR",
        ]
    ):
        return "Priority 2 - material or worsening"
    if row.get("MAX_ULR_PCT", -np.inf) >= VERY_HIGH_ULR_THRESHOLD:
        return "Monitor - high ULR but low premium"
    if row.get("DATA_QUALITY_FLAG") == "Data quality review":
        return "Data quality review"
    if row.get("OVERALL_CLASSIFICATION") == "Strong across ULRs":
        return "Performing well"
    return "Priority 2 - material or worsening"


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------

def build_data_quality_summary(primary_df, filtered_segment_df, country_period_df, selected_period):
    total_premium_including_unknown = filtered_segment_df[PREMIUM_COL].sum()
    known_mask = filtered_segment_df[COUNTRY_COL] != "Unknown"
    known_premium = filtered_segment_df.loc[known_mask, PREMIUM_COL].sum()
    unknown_premium = filtered_segment_df.loc[~known_mask, PREMIUM_COL].sum()
    unknown_pct = (
        unknown_premium / total_premium_including_unknown * 100
        if total_premium_including_unknown > 0 else np.nan
    )

    null_summary = {}
    for ulr_col, null_col in NULL_COUNT_COLUMNS.items():
        null_summary[f"{ULR_SHORT_NAMES[ulr_col]} null ULR row count"] = (
            filtered_segment_df[null_col].sum() if null_col in filtered_segment_df.columns else np.nan
        )

    summary = {
        "total premium including Unknown": total_premium_including_unknown,
        "known-country premium": known_premium,
        "unknown-country premium": unknown_premium,
        "unknown-country percentage": unknown_pct,
        "number of countries": country_period_df[COUNTRY_COL].nunique(),
        "latest period": primary_df.sort_values(PERIOD_DATE_COL)[PERIOD_COL].iloc[-1],
        "selected period": selected_period,
        "selected segment": SELECTED_SEGMENT,
    }
    summary.update(null_summary)
    return format_numeric_columns(pd.DataFrame([summary]))


def build_premium_ranking(selected_df):
    ranking = selected_df.sort_values(PREMIUM_COL, ascending=False).copy()
    ranking["RANK"] = np.arange(1, len(ranking) + 1)
    cols = [COUNTRY_COL, PREMIUM_COL, "PREMIUM_SHARE_PCT"]
    for optional_col in [POLICY_COUNT_COL, ROW_COUNT_COL]:
        if optional_col in ranking.columns:
            cols.append(optional_col)
    cols.append("RANK")
    return rename_output_columns(ranking[cols])


def build_highest_ulr_table(selected_df, ulr_col):
    normalized_col = pct_col(ulr_col)
    if normalized_col not in selected_df.columns:
        return pd.DataFrame()

    output = selected_df[selected_df[normalized_col].notna()].copy()
    output["SELECTED_ULR_PCT"] = output[normalized_col]
    output["ULR_CLASSIFICATION"] = output["SELECTED_ULR_PCT"].apply(classify_ulr)
    output = output.sort_values("SELECTED_ULR_PCT", ascending=False)
    return rename_output_columns(
        output[
            [
                COUNTRY_COL,
                PREMIUM_COL,
                "PREMIUM_SHARE_PCT",
                "SELECTED_ULR_PCT",
                "MATERIALITY_FLAG",
                "ULR_CLASSIFICATION",
            ]
        ]
    )


def build_lowest_ulr_table(selected_df, ulr_col):
    normalized_col = pct_col(ulr_col)
    if normalized_col not in selected_df.columns:
        return pd.DataFrame()

    output = selected_df[
        selected_df[normalized_col].notna()
        & (selected_df["PREMIUM_SHARE_PCT"] >= MATERIALITY_PREMIUM_SHARE * 100)
    ].copy()
    output["SELECTED_ULR_PCT"] = output[normalized_col]
    output["ULR_CLASSIFICATION"] = output["SELECTED_ULR_PCT"].apply(classify_ulr)
    output = output.sort_values("SELECTED_ULR_PCT", ascending=True)
    return rename_output_columns(
        output[
            [
                COUNTRY_COL,
                PREMIUM_COL,
                "PREMIUM_SHARE_PCT",
                "SELECTED_ULR_PCT",
                "MATERIALITY_FLAG",
                "ULR_CLASSIFICATION",
            ]
        ]
    )


def build_high_premium_high_ulr_watchlist(selected_df, ulr_cols):
    if not ulr_cols:
        return pd.DataFrame()

    mask = (
        selected_df["PREMIUM_SHARE_PCT"] >= MATERIALITY_PREMIUM_SHARE * 100
    ) & selected_df.apply(lambda row: any_available_ulr_gte(row, ulr_cols, HIGH_ULR_THRESHOLD), axis=1)

    output = selected_df.loc[mask].copy()
    output["MAX_ULR_PCT"] = output[ulr_cols].max(axis=1, skipna=True)
    output["ULR_TYPES_ABOVE_THRESHOLD"] = high_ulr_count(output, ulr_cols)
    output["PRIORITY_LABEL"] = np.where(
        output["MAX_ULR_PCT"] >= VERY_HIGH_ULR_THRESHOLD,
        "Critical underwriting review",
        "Underwriting review",
    )
    output = output.sort_values(
        ["ULR_TYPES_ABOVE_THRESHOLD", "MAX_ULR_PCT", PREMIUM_COL],
        ascending=[False, False, False],
    )
    return rename_output_columns(
        output[
            [COUNTRY_COL, PREMIUM_COL, "PREMIUM_SHARE_PCT"]
            + ulr_cols
            + ["MAX_ULR_PCT", "ULR_TYPES_ABOVE_THRESHOLD", "PRIORITY_LABEL"]
        ]
    )


def build_strong_performer_list(selected_df, ulr_cols):
    if not ulr_cols:
        return pd.DataFrame()

    mask = (
        selected_df["PREMIUM_SHARE_PCT"] >= MATERIALITY_PREMIUM_SHARE * 100
    ) & selected_df.apply(lambda row: all_available_ulrs_lte(row, ulr_cols, LOW_ULR_THRESHOLD), axis=1)

    output = selected_df.loc[mask].copy()
    output["AVERAGE_ULR_PCT"] = output[ulr_cols].mean(axis=1, skipna=True)
    output["STRENGTH_LABEL"] = "High premium + low/good ULR"
    output = output.sort_values(["AVERAGE_ULR_PCT", PREMIUM_COL], ascending=[True, False])
    return rename_output_columns(
        output[
            [COUNTRY_COL, PREMIUM_COL, "PREMIUM_SHARE_PCT"]
            + ulr_cols
            + ["AVERAGE_ULR_PCT", "STRENGTH_LABEL"]
        ]
    )


def build_low_premium_high_ulr_outliers(selected_df, ulr_cols):
    if not ulr_cols:
        return pd.DataFrame()

    mask = (
        selected_df["PREMIUM_SHARE_PCT"] < MATERIALITY_PREMIUM_SHARE * 100
    ) & selected_df.apply(lambda row: any_available_ulr_gte(row, ulr_cols, VERY_HIGH_ULR_THRESHOLD), axis=1)

    output = selected_df.loc[mask].copy()
    output["MAX_ULR_PCT"] = output[ulr_cols].max(axis=1, skipna=True)
    output["ISSUE_ULR_TYPE"] = output.apply(max_ulr_type, axis=1)
    output["NOTE"] = "high ULR but low premium: monitor, do not over-prioritise"
    output = output.sort_values("MAX_ULR_PCT", ascending=False)
    return rename_output_columns(
        output[
            [
                COUNTRY_COL,
                PREMIUM_COL,
                "PREMIUM_SHARE_PCT",
                "MAX_ULR_PCT",
                "ISSUE_ULR_TYPE",
                "NOTE",
            ]
        ]
    )


def build_gross_net_comparison(selected_df):
    required = [
        pct_col("WEIGHTED_GW_ULR"),
        pct_col("WEIGHTED_NW_ULR"),
        pct_col("WEIGHTED_GE_ULR"),
        pct_col("WEIGHTED_NE_ULR"),
    ]
    output = selected_df.copy()
    for col in required:
        if col not in output.columns:
            output[col] = np.nan

    output["GW_MINUS_NW"] = output[pct_col("WEIGHTED_GW_ULR")] - output[pct_col("WEIGHTED_NW_ULR")]
    output["GE_MINUS_NE"] = output[pct_col("WEIGHTED_GE_ULR")] - output[pct_col("WEIGHTED_NE_ULR")]
    output["MAX_ABS_GROSS_NET_GAP"] = output[["GW_MINUS_NW", "GE_MINUS_NE"]].abs().max(axis=1)
    output["INTERPRETATION"] = output[["GW_MINUS_NW", "GE_MINUS_NE"]].mean(axis=1).apply(classify_net_gap)
    output = output.sort_values("MAX_ABS_GROSS_NET_GAP", ascending=False)
    return rename_output_columns(
        output[
            [
                COUNTRY_COL,
                pct_col("WEIGHTED_GW_ULR"),
                pct_col("WEIGHTED_NW_ULR"),
                pct_col("WEIGHTED_GE_ULR"),
                pct_col("WEIGHTED_NE_ULR"),
                "GW_MINUS_NW",
                "GE_MINUS_NE",
                "INTERPRETATION",
            ]
        ].rename(columns={
            "GW_MINUS_NW": "GW minus NW",
            "GE_MINUS_NE": "GE minus NE",
        })
    )


def build_written_earned_comparison(selected_df):
    required = [
        pct_col("WEIGHTED_GW_ULR"),
        pct_col("WEIGHTED_GE_ULR"),
        pct_col("WEIGHTED_NW_ULR"),
        pct_col("WEIGHTED_NE_ULR"),
    ]
    output = selected_df.copy()
    for col in required:
        if col not in output.columns:
            output[col] = np.nan

    output["GW_MINUS_GE"] = output[pct_col("WEIGHTED_GW_ULR")] - output[pct_col("WEIGHTED_GE_ULR")]
    output["NW_MINUS_NE"] = output[pct_col("WEIGHTED_NW_ULR")] - output[pct_col("WEIGHTED_NE_ULR")]
    output["MAX_ABS_WRITTEN_EARNED_GAP"] = output[["GW_MINUS_GE", "NW_MINUS_NE"]].abs().max(axis=1)
    output["INTERPRETATION"] = output.apply(
        lambda row: classify_written_earned_gap(row["GW_MINUS_GE"], row["NW_MINUS_NE"]),
        axis=1,
    )
    output = output.sort_values("MAX_ABS_WRITTEN_EARNED_GAP", ascending=False)
    return rename_output_columns(
        output[
            [
                COUNTRY_COL,
                pct_col("WEIGHTED_GW_ULR"),
                pct_col("WEIGHTED_GE_ULR"),
                pct_col("WEIGHTED_NW_ULR"),
                pct_col("WEIGHTED_NE_ULR"),
                "GW_MINUS_GE",
                "NW_MINUS_NE",
                "INTERPRETATION",
            ]
        ].rename(columns={
            "GW_MINUS_GE": "GW minus GE",
            "NW_MINUS_NE": "NW minus NE",
        })
    )


def build_consistency_score(selected_df):
    output = selected_df.copy()
    output["OVERALL_CLASSIFICATION"] = output.apply(classify_consistency, axis=1)
    output = output.sort_values(
        ["ULR_TYPES_ABOVE_THRESHOLD", "MAX_ULR_PCT", "PREMIUM_SHARE_PCT"],
        ascending=[False, False, False],
    )
    return rename_output_columns(
        output[
            [
                COUNTRY_COL,
                PREMIUM_COL,
                "PREMIUM_SHARE_PCT",
                "AVAILABLE_ULR_TYPES",
                "AVERAGE_ULR_PCT",
                "MAX_ULR_PCT",
                "MIN_ULR_PCT",
                "ULR_SPREAD",
                "ULR_TYPES_ABOVE_THRESHOLD",
                "ULR_TYPES_BELOW_THRESHOLD",
                "OVERALL_CLASSIFICATION",
            ]
        ]
    )


def build_trend_analysis(country_period_df):
    output_rows = []
    ulr_cols = selected_ulr_columns_present(country_period_df)
    trend_source = country_period_df.copy()
    trend_source["AVERAGE_ULR_PCT"] = trend_source[ulr_cols].mean(axis=1, skipna=True)

    for country, group in trend_source.groupby(COUNTRY_COL, dropna=False):
        ordered = group.sort_values(PERIOD_DATE_COL)
        valid_periods = ordered[ordered["AVERAGE_ULR_PCT"].notna()]
        if len(ordered) == 0:
            continue

        first = ordered.iloc[0]
        latest = ordered.iloc[-1]
        if len(valid_periods) > 0:
            first_ulr = valid_periods.iloc[0]["AVERAGE_ULR_PCT"]
            latest_ulr = valid_periods.iloc[-1]["AVERAGE_ULR_PCT"]
        else:
            first_ulr = np.nan
            latest_ulr = np.nan

        premium_change = latest[PREMIUM_COL] - first[PREMIUM_COL]
        premium_change_pct = (
            premium_change / first[PREMIUM_COL] * 100
            if pd.notna(first[PREMIUM_COL]) and first[PREMIUM_COL] != 0 else np.nan
        )
        ulr_change_points = latest_ulr - first_ulr if pd.notna(first_ulr) and pd.notna(latest_ulr) else np.nan

        output_rows.append({
            COUNTRY_COL: country,
            "FIRST_PERIOD": first[PERIOD_COL],
            "LATEST_PERIOD": latest[PERIOD_COL],
            "FIRST_PREMIUM": first[PREMIUM_COL],
            "LATEST_PREMIUM": latest[PREMIUM_COL],
            "PREMIUM_CHANGE": premium_change,
            "PREMIUM_CHANGE_PCT": premium_change_pct,
            "FIRST_AVERAGE_ULR_PCT": first_ulr,
            "LATEST_AVERAGE_ULR_PCT": latest_ulr,
            "ULR_CHANGE_POINTS": ulr_change_points,
            "TREND_CLASSIFICATION": classify_trend(premium_change, ulr_change_points),
        })

    output = pd.DataFrame(output_rows)
    if output.empty:
        return output

    output = output.sort_values(
        ["ULR_CHANGE_POINTS", "LATEST_PREMIUM"],
        ascending=[False, False],
    )
    return rename_output_columns(output)


def build_period_on_period_movements(country_period_df):
    rows = []
    for ulr_col in ULR_COLUMNS:
        normalized_col = pct_col(ulr_col)
        if normalized_col not in country_period_df.columns:
            continue

        ordered = country_period_df.sort_values([COUNTRY_COL, PERIOD_DATE_COL]).copy()
        ordered["PRIOR_ULR_PCT"] = ordered.groupby(COUNTRY_COL)[normalized_col].shift(1)
        ordered["PRIOR_PERIOD"] = ordered.groupby(COUNTRY_COL)[PERIOD_COL].shift(1)
        ordered["CURRENT_ULR_PCT"] = ordered[normalized_col]
        ordered["CHANGE_POINTS"] = ordered["CURRENT_ULR_PCT"] - ordered["PRIOR_ULR_PCT"]
        movement = ordered[ordered["CHANGE_POINTS"].notna()].copy()
        movement["ULR_TYPE"] = pretty_ulr_name(ulr_col)
        movement["MOVEMENT_DIRECTION"] = np.where(
            movement["CHANGE_POINTS"] >= 0,
            "Increase",
            "Decrease",
        )
        rows.append(movement)

    if not rows:
        return pd.DataFrame()

    output = pd.concat(rows, ignore_index=True)
    largest_increases = (
        output[output["CHANGE_POINTS"] > 0]
        .sort_values("CHANGE_POINTS", ascending=False)
        .head(TOP_N)
    )
    largest_decreases = (
        output[output["CHANGE_POINTS"] < 0]
        .sort_values("CHANGE_POINTS", ascending=True)
        .head(TOP_N)
    )
    combined = pd.concat([largest_increases, largest_decreases], ignore_index=True)
    return rename_output_columns(
        combined[
            [
                "ULR_TYPE",
                COUNTRY_COL,
                PERIOD_COL,
                "PRIOR_PERIOD",
                "CURRENT_ULR_PCT",
                "PRIOR_ULR_PCT",
                "CHANGE_POINTS",
                PREMIUM_COL,
                "PREMIUM_SHARE_PCT",
                "MOVEMENT_DIRECTION",
            ]
        ]
    )


def build_segment_driver_table(segment_df, watchlist_countries):
    if segment_df.empty:
        return pd.DataFrame()

    segment_agg = aggregate_segment_driver_frame(segment_df)
    segment_agg = segment_agg[segment_agg[COUNTRY_COL] != "Unknown"].copy()
    if len(watchlist_countries) > 0:
        segment_agg = segment_agg[segment_agg[COUNTRY_COL].isin(watchlist_countries)].copy()

    if segment_agg.empty:
        return pd.DataFrame()

    ulr_cols = selected_ulr_columns_present(segment_agg)
    segment_agg["COUNTRY_PERIOD_PREMIUM"] = segment_agg.groupby(
        [PERIOD_COL, COUNTRY_COL], dropna=False
    )[PREMIUM_COL].transform("sum")
    segment_agg["SEGMENT_PREMIUM_SHARE_WITHIN_COUNTRY_PCT"] = np.where(
        segment_agg["COUNTRY_PERIOD_PREMIUM"] > 0,
        segment_agg[PREMIUM_COL] / segment_agg["COUNTRY_PERIOD_PREMIUM"] * 100,
        np.nan,
    )
    segment_agg["MAX_ULR_PCT"] = segment_agg[ulr_cols].max(axis=1, skipna=True)
    segment_agg["DRIVER_SCORE"] = (
        segment_agg["SEGMENT_PREMIUM_SHARE_WITHIN_COUNTRY_PCT"].fillna(0)
        * segment_agg["MAX_ULR_PCT"].fillna(0)
    )
    segment_agg["DRIVER_RANK"] = segment_agg.groupby(COUNTRY_COL)["DRIVER_SCORE"].rank(
        method="first",
        ascending=False,
    )
    segment_agg["TOP_SEGMENT_DRIVER"] = np.where(
        segment_agg["DRIVER_RANK"] == 1,
        "Top segment driving ULR issue",
        "",
    )
    segment_agg = segment_agg.sort_values(
        [COUNTRY_COL, "DRIVER_RANK", "MAX_ULR_PCT"],
        ascending=[True, True, False],
    )
    return rename_output_columns(
        segment_agg[
            [
                PERIOD_COL,
                COUNTRY_COL,
                SEGMENT_COL,
                PREMIUM_COL,
                "SEGMENT_PREMIUM_SHARE_WITHIN_COUNTRY_PCT",
            ]
            + ulr_cols
            + ["MAX_ULR_PCT", "TOP_SEGMENT_DRIVER"]
        ]
    )


def build_priority_ranking(selected_df, trend_table_display):
    output = add_null_total(selected_df)

    if trend_table_display is not None and not trend_table_display.empty:
        trend_lookup = trend_table_display.rename(columns={
            "Country": COUNTRY_COL,
            "Trend Classification": "TREND_CLASSIFICATION",
        })
        output = output.merge(
            trend_lookup[[COUNTRY_COL, "TREND_CLASSIFICATION"]],
            on=COUNTRY_COL,
            how="left",
        )
    else:
        output["TREND_CLASSIFICATION"] = "Stable/mixed"

    max_null = output["NULL_ULR_ROW_COUNT_TOTAL"].max()
    output["NULL_ULR_SHARE_OF_MAX"] = np.where(
        max_null > 0,
        output["NULL_ULR_ROW_COUNT_TOTAL"] / max_null,
        0,
    )
    output["DATA_QUALITY_FLAG"] = np.where(
        output["NULL_ULR_ROW_COUNT_TOTAL"] > 0,
        "Data quality review",
        "OK",
    )

    output["PREMIUM_MATERIALITY_SCORE"] = np.minimum(
        output["PREMIUM_SHARE_PCT"] / (MATERIALITY_PREMIUM_SHARE * 100),
        5,
    )
    output["ULR_SEVERITY_SCORE"] = (
        output["MAX_ULR_PCT"].fillna(0) / HIGH_ULR_THRESHOLD * 5
    ).clip(0, 8)
    output["CONSISTENCY_SCORE"] = output["ULR_TYPES_ABOVE_THRESHOLD"].fillna(0) * 2
    output["TREND_PENALTY"] = output["TREND_CLASSIFICATION"].isin([
        "Growing premium + worsening ULR",
        "Shrinking premium + worsening ULR",
    ]).astype(int) * 3
    output["DATA_QUALITY_PENALTY"] = output["NULL_ULR_SHARE_OF_MAX"] * 2
    output["REVIEW_SCORE"] = (
        output["PREMIUM_MATERIALITY_SCORE"]
        + output["ULR_SEVERITY_SCORE"]
        + output["CONSISTENCY_SCORE"]
        + output["TREND_PENALTY"]
        + output["DATA_QUALITY_PENALTY"]
    )
    output["OVERALL_CLASSIFICATION"] = output.apply(classify_consistency, axis=1)
    output["REVIEW_PRIORITY"] = output.apply(classify_review_priority, axis=1)
    output = output.sort_values(["REVIEW_SCORE", PREMIUM_COL], ascending=[False, False])
    output["PRIORITY_RANK"] = np.arange(1, len(output) + 1)

    ulr_cols = selected_ulr_columns_present(output)
    return rename_output_columns(
        output[
            [
                "PRIORITY_RANK",
                COUNTRY_COL,
                PREMIUM_COL,
                "PREMIUM_SHARE_PCT",
            ]
            + ulr_cols
            + [
                "MAX_ULR_PCT",
                "AVERAGE_ULR_PCT",
                "ULR_TYPES_ABOVE_THRESHOLD",
                "TREND_CLASSIFICATION",
                "REVIEW_PRIORITY",
                "REVIEW_SCORE",
                "NULL_ULR_ROW_COUNT_TOTAL",
            ]
        ]
    )


# ---------------------------------------------------------------------------
# Optional charts and executive narrative
# ---------------------------------------------------------------------------

def create_optional_plots(selected_df, watchlist_display, priority_display, trend_source):
    if not CREATE_PLOTS:
        return
    if px is None:
        print("\nPlotly is not installed in this environment, so optional charts were skipped.")
        return

    print("\n" + "=" * 110)
    print("Optional Visualizations")
    print("=" * 110)

    if not selected_df.empty:
        scatter = px.scatter(
            selected_df.sort_values("AVERAGE_ULR_PCT"),
            x="AVERAGE_ULR_PCT",
            y=COUNTRY_COL,
            size=PREMIUM_COL,
            color="PREMIUM_SHARE_PCT",
            hover_data=[PREMIUM_COL, "MAX_ULR_PCT", "ULR_TYPES_ABOVE_THRESHOLD"],
            labels={
                "AVERAGE_ULR_PCT": "Average ULR %",
                COUNTRY_COL: "Country",
                PREMIUM_COL: "Total Premium",
                "PREMIUM_SHARE_PCT": "Premium Share %",
            },
            title="Selected Period Country Average ULR vs Premium Size",
        )
        scatter.show()

    if watchlist_display is not None and not watchlist_display.empty:
        watchlist_plot = watchlist_display.copy()
        bar = px.bar(
            watchlist_plot.head(TOP_N),
            x="Max ULR %",
            y="Country",
            color="Premium Share %",
            orientation="h",
            title="High Premium + High ULR Watchlist",
        )
        bar.update_layout(yaxis={"categoryorder": "total ascending"})
        bar.show()

    if priority_display is not None and not priority_display.empty and not trend_source.empty:
        top_countries = priority_display["Country"].head(TOP_PRIORITY_COUNTRY_COUNT_FOR_TREND_CHART).tolist()
        trend_plot_source = trend_source[trend_source[COUNTRY_COL].isin(top_countries)].copy()
        ulr_cols = selected_ulr_columns_present(trend_plot_source)
        if ulr_cols:
            trend_plot_source["AVERAGE_ULR_PCT"] = trend_plot_source[ulr_cols].mean(axis=1, skipna=True)
            line = px.line(
                trend_plot_source.sort_values(PERIOD_DATE_COL),
                x=PERIOD_DATE_COL,
                y="AVERAGE_ULR_PCT",
                color=COUNTRY_COL,
                markers=True,
                title="Average ULR Trend for Top Priority Countries",
                labels={PERIOD_DATE_COL: "Accounting Date", "AVERAGE_ULR_PCT": "Average ULR %"},
            )
            line.show()


def join_country_list(values, limit=5):
    values = [str(value) for value in values if pd.notna(value)]
    if not values:
        return "none"
    visible = values[:limit]
    suffix = "" if len(values) <= limit else f" and {len(values) - limit} more"
    return ", ".join(visible) + suffix


def print_executive_narrative(
    selected_df,
    watchlist_display,
    strong_display,
    outlier_display,
    gross_net_display,
    trend_display,
    priority_display,
):
    print("\n" + "=" * 110)
    print("Executive Narrative")
    print("=" * 110)

    top_country = "none"
    if not selected_df.empty:
        top = selected_df.sort_values(PREMIUM_COL, ascending=False).iloc[0]
        top_country = (
            f"{top[COUNTRY_COL]} with total premium {top[PREMIUM_COL]:,.0f} "
            f"and premium share {top['PREMIUM_SHARE_PCT']:.2f}%"
        )

    priority_countries = []
    if priority_display is not None and not priority_display.empty:
        priority_countries = priority_display[
            priority_display["Review Priority"].isin([
                "Priority 1 - material and high ULR",
                "Priority 2 - material or worsening",
            ])
        ]["Country"].head(10).tolist()

    performing_well = (
        strong_display["Country"].head(10).tolist()
        if strong_display is not None and not strong_display.empty
        else []
    )
    low_premium_outliers = (
        outlier_display["Country"].head(10).tolist()
        if outlier_display is not None and not outlier_display.empty
        else []
    )

    gross_net_gaps = []
    if gross_net_display is not None and not gross_net_display.empty:
        gap_cols = [col for col in ["GW minus NW", "GE minus NE"] if col in gross_net_display.columns]
        gap_mask = gross_net_display[gap_cols].abs().max(axis=1) >= MATERIAL_GAP_POINTS
        gross_net_gaps = gross_net_display.loc[gap_mask, "Country"].head(10).tolist()

    worsening_trends = []
    if trend_display is not None and not trend_display.empty:
        worsening_trends = trend_display[
            trend_display["Trend Classification"].isin([
                "Growing premium + worsening ULR",
                "Shrinking premium + worsening ULR",
            ])
        ]["Country"].head(10).tolist()

    missing_ulr_countries = []
    if priority_display is not None and not priority_display.empty and "Null ULR Row Count Total" in priority_display.columns:
        missing_ulr_countries = priority_display[
            priority_display["Null ULR Row Count Total"] > 0
        ]["Country"].head(10).tolist()

    print(f"Top known country by premium: {top_country}.")
    print(f"Countries needing priority review: {join_country_list(priority_countries)}.")
    print(f"Countries performing well: {join_country_list(performing_well)}.")
    print(f"Low-premium high-ULR outlier countries: {join_country_list(low_premium_outliers)}.")
    print(f"Countries where net ULR differs materially from gross ULR: {join_country_list(gross_net_gaps)}.")
    print(f"Countries with worsening trend: {join_country_list(worsening_trends)}.")
    print(f"Countries affected by missing ULR data: {join_country_list(missing_ulr_countries)}.")


# ---------------------------------------------------------------------------
# Main notebook flow
# ---------------------------------------------------------------------------

primary_raw = load_dataiku_dataframe(PRIMARY_DATASET, required=True)
primary = prepare_primary_dataset(primary_raw)

if LOAD_OPTIONAL_DATASETS:
    optional_premium_raw = load_dataiku_dataframe(OPTIONAL_PREMIUM_DATASET, required=False)
    optional_premium = prepare_optional_premium_dataset(optional_premium_raw)
    primary = enrich_counts_from_optional_premium(primary, optional_premium)

    # Loaded only to make it easy to extend the notebook later; country-level
    # tables below use the primary country dataset by design.
    optional_risk_country = load_dataiku_dataframe(OPTIONAL_RISK_COUNTRY_DATASET, required=False)
else:
    optional_premium = pd.DataFrame()
    optional_risk_country = pd.DataFrame()

if SELECTED_SEGMENT != "All":
    segment_filtered = primary[primary[SEGMENT_COL] == SELECTED_SEGMENT].copy()
else:
    segment_filtered = primary.copy()

if segment_filtered.empty:
    raise ValueError(
        f"No rows available after applying SELECTED_SEGMENT={SELECTED_SEGMENT!r}."
    )

all_country_period = aggregate_country_period(segment_filtered)

latest_period = (
    all_country_period
    .sort_values(PERIOD_DATE_COL)
    [PERIOD_COL]
    .dropna()
    .iloc[-1]
)
selected_period = str(SELECTED_PERIOD) if SELECTED_PERIOD is not None else latest_period

selected_country_period_all = all_country_period[
    all_country_period[PERIOD_COL] == selected_period
].copy()

selected_segment_rows = segment_filtered[
    segment_filtered[PERIOD_COL] == selected_period
].copy()

if selected_country_period_all.empty:
    raise ValueError(
        f"No rows available for selected accounting period {selected_period}."
    )

data_quality_summary = build_data_quality_summary(
    primary,
    selected_segment_rows,
    selected_country_period_all,
    selected_period,
)

known_country_period = all_country_period[all_country_period[COUNTRY_COL] != "Unknown"].copy()
selected_known = selected_country_period_all[
    selected_country_period_all[COUNTRY_COL] != "Unknown"
].copy()
selected_known = add_selected_period_metrics(selected_known)
selected_known = add_null_total(selected_known)
ulr_cols_present = selected_ulr_columns_present(selected_known)

safe_display(
    "A. Data Quality Summary",
    data_quality_summary,
    n=TOP_N,
    note=(
        "Use this table to size Unknown-country premium and missing ULR rows "
        "before interpreting country performance."
    ),
)

premium_ranking = build_premium_ranking(selected_known)
safe_display(
    "B. Selected Period Country Premium Ranking",
    premium_ranking,
    n=TOP_N,
    note="Use this table to identify countries that are materially important because they have large premium.",
)

highest_ulr_tables = {}
for ulr_col in ULR_COLUMNS:
    table = build_highest_ulr_table(selected_known, ulr_col)
    highest_ulr_tables[ulr_col] = table
    safe_display(
        f"C. Highest ULR Countries - {pretty_ulr_name(ulr_col)}",
        table,
        n=TOP_N,
        note="Use this table to identify countries requiring underwriting review for elevated ULR.",
    )

lowest_ulr_tables = {}
for ulr_col in ULR_COLUMNS:
    table = build_lowest_ulr_table(selected_known, ulr_col)
    lowest_ulr_tables[ulr_col] = table
    safe_display(
        f"D. Lowest / Best ULR Countries - {pretty_ulr_name(ulr_col)}",
        table,
        n=TOP_N,
        note="Use this table to identify material countries with comparatively good ULR performance.",
    )

watchlist = build_high_premium_high_ulr_watchlist(selected_known, ulr_cols_present)
safe_display(
    "E. High Premium + High ULR Watchlist",
    watchlist,
    n=TOP_N,
    note="Use this table to identify countries that combine material premium with high ULR and need priority review.",
)

strong_performers = build_strong_performer_list(selected_known, ulr_cols_present)
safe_display(
    "F. High Premium + Low ULR / Strong Performer List",
    strong_performers,
    n=TOP_N,
    note="Use this table to identify countries doing well across available ULR views.",
)

low_premium_outliers = build_low_premium_high_ulr_outliers(selected_known, ulr_cols_present)
safe_display(
    "G. Low Premium + High ULR Outlier List",
    low_premium_outliers,
    n=TOP_N,
    note="High ULR on low premium should be monitored but not over-prioritised.",
)

gross_net_comparison = build_gross_net_comparison(selected_known)
safe_display(
    "H. Gross vs Net Comparison",
    gross_net_comparison,
    n=TOP_N,
    note="Large gross-net gaps may indicate reinsurance impact or retained exposure differences.",
)

written_earned_comparison = build_written_earned_comparison(selected_known)
safe_display(
    "I. Written vs Earned Comparison",
    written_earned_comparison,
    n=TOP_N,
    note="Large written-earned gaps may indicate earning pattern, exposure timing, or reserve emergence differences.",
)

consistency_score = build_consistency_score(selected_known)
safe_display(
    "J. Country ULR Consistency Score",
    consistency_score,
    n=TOP_N,
    note="Use this table to separate consistently strong, consistently weak, mixed, and insufficient-data countries.",
)

trend_analysis = build_trend_analysis(known_country_period)
safe_display(
    "K. Trend Analysis by Country",
    trend_analysis,
    n=TOP_N,
    note="Use this table to identify countries improving or worsening across accounting periods.",
)

country_period_with_share = known_country_period.copy()
period_premium_totals = country_period_with_share.groupby(PERIOD_COL)[PREMIUM_COL].transform("sum")
country_period_with_share["PREMIUM_SHARE_PCT"] = np.where(
    period_premium_totals > 0,
    country_period_with_share[PREMIUM_COL] / period_premium_totals * 100,
    np.nan,
)
pop_movements = build_period_on_period_movements(country_period_with_share)
safe_display(
    "L. Largest Period-on-Period ULR Movements",
    pop_movements,
    n=TOP_N * 2,
    note="Use this table to find countries with the largest ULR increases or decreases from the prior period.",
)

watchlist_countries = []
if watchlist is not None and not watchlist.empty:
    watchlist_countries = watchlist["Country"].tolist()
segment_drivers = build_segment_driver_table(
    selected_segment_rows,
    watchlist_countries,
)
safe_display(
    "M. Reserving Segment Driver Table",
    segment_drivers,
    n=TOP_N * 5,
    note="Use this table to identify reserving segments driving each watchlist country's ULR issue.",
)

priority_ranking = build_priority_ranking(selected_known, trend_analysis)
safe_display(
    "N. Final Executive Priority Ranking",
    priority_ranking,
    n=TOP_N,
    note="Use this table as the final ranked business review queue for country-level ULR diagnostics.",
)

create_optional_plots(
    selected_known,
    watchlist,
    priority_ranking,
    known_country_period,
)

print_executive_narrative(
    selected_known,
    watchlist,
    strong_performers,
    low_premium_outliers,
    gross_net_comparison,
    trend_analysis,
    priority_ranking,
)
