"""
Risk Country Loss Ratio Diagnostic business insight tables.

Copy this script into a Dataiku Python notebook and run top to bottom.
It reads live Dataiku datasets, creates numeric risk-country diagnostic tables,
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
    display
except NameError:
    def display(obj):
        print(obj)


# ---------------------------------------------------------------------------
# User controls
# ---------------------------------------------------------------------------

PRIMARY_DATASET = "RISK_COUNTRY_PREMIUM_LR_ANALYSIS"
OPTIONAL_ASSURED_COUNTRY_DATASET = "COUNTRY_PREMIUM_LR_ANALYSIS"
OPTIONAL_FINANCE_WITH_LOSS_RATIOS_DATASET = "AUTOMATEDTRENDDETECTION_1_FINANCE_WITH_LOSS_RATIOS"
OPTIONAL_PREMIUM_DATASET = "AUTO_TREND_COUNTRY_PREMIUM_BY_PERIOD"

LOAD_OPTIONAL_DATASETS = True

SELECTED_PERIOD = None  # use latest period automatically if None
TOP_N = 20
MATERIALITY_PREMIUM_SHARE = 0.01
HIGH_ULR_THRESHOLD = 75
LOW_ULR_THRESHOLD = 55
VERY_HIGH_ULR_THRESHOLD = 100
COUNTRY_COL = "RISK_COUNTRY"

PERIOD_COL = "ACCOUNTING_PERIOD"
PERIOD_DATE_COL = "ACCOUNTING_DATE"
ASSURED_COUNTRY_COL = "COUNTRY"
PREMIUM_COL = "TOTAL_PREMIUM"
POLICY_COUNT_COL = "POLICY_COUNT"
ROW_COUNT_COL = "ROW_COUNT"

SIMILAR_GAP_POINTS = 5
MATERIAL_GAP_POINTS = 10
STABLE_TREND_POINTS = 2
TOP_DRIVER_ROWS_PER_BREAKDOWN = 5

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

RAW_ULR_ALIASES = {
    "GW_ULR": "WEIGHTED_GW_ULR",
    "GE_ULR": "WEIGHTED_GE_ULR",
    "NW_ULR": "WEIGHTED_NW_ULR",
    "NE_ULR": "WEIGHTED_NE_ULR",
}

NULL_COUNT_COLUMNS = {
    "WEIGHTED_GW_ULR": "NULL_GW_ULR_ROW_COUNT",
    "WEIGHTED_GE_ULR": "NULL_GE_ULR_ROW_COUNT",
    "WEIGHTED_NW_ULR": "NULL_NW_ULR_ROW_COUNT",
    "WEIGHTED_NE_ULR": "NULL_NE_ULR_ROW_COUNT",
}


# ---------------------------------------------------------------------------
# Display and general helpers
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


def unavailable_table(reason):
    return pd.DataFrame({"Status": ["Unavailable"], "Reason": [reason]})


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
    return cleaned.mask(unknown, unknown_value)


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


def normalize_ulr_columns(df):
    """
    Create normalized percentage ULR columns ending in _PCT.

    If a ULR column is mostly decimal-style values, for example 0.65,
    the normalized percentage column is multiplied by 100. If values already
    look like percentages, for example 65, values are kept as-is.
    """
    cleaned = df.copy()
    for raw_col, target_col in RAW_ULR_ALIASES.items():
        if raw_col in cleaned.columns and target_col not in cleaned.columns:
            cleaned[target_col] = cleaned[raw_col]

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


def classify_materiality(premium_share_pct):
    if pd.isna(premium_share_pct):
        return "Unknown premium"
    if premium_share_pct >= MATERIALITY_PREMIUM_SHARE * 100:
        return "Material"
    return "Low premium"


def classify_ulr(ulr_pct):
    if pd.isna(ulr_pct):
        return "No ULR data"
    if ulr_pct >= VERY_HIGH_ULR_THRESHOLD:
        return "Very high ULR"
    if ulr_pct >= HIGH_ULR_THRESHOLD:
        return "High ULR"
    if ulr_pct <= LOW_ULR_THRESHOLD:
        return "Low / good ULR"
    return "Moderate ULR"


def selected_ulr_columns_present(df):
    return [col for col in ulr_pct_cols() if col in df.columns]


def add_null_total(df):
    output = df.copy()
    null_cols = [col for col in NULL_COUNT_COLUMNS.values() if col in output.columns]
    output["NULL_ULR_ROW_COUNT_TOTAL"] = output[null_cols].sum(axis=1) if null_cols else 0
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


def format_numeric_columns(df):
    """Round percentages and premium amounts for display without changing calculations."""
    output = df.copy()
    for col in output.columns:
        if output[col].dtype.kind not in "biufc":
            continue
        if "%" in col or "ULR" in col or "Change Points" in col or "Spread" in col or "Score" in col:
            output[col] = output[col].round(2)
        elif "Premium" in col or "Count" in col or "Rank" in col:
            output[col] = output[col].round(0)
    return output


def rename_output_columns(df, country_label="Risk Country"):
    """Return a display copy with business-friendly column names."""
    output = df.copy()
    rename_map = {
        COUNTRY_COL: country_label,
        ASSURED_COUNTRY_COL: "Country",
        PERIOD_COL: "Accounting Period",
        "PRIOR_PERIOD": "Prior Period",
        PREMIUM_COL: "Total Premium",
        "PREMIUM_SHARE_PCT": "Premium Share %",
        POLICY_COUNT_COL: "Policy Count",
        ROW_COUNT_COL: "Row Count",
        "RANK": "Rank",
        "MATERIALITY_FLAG": "Materiality Flag",
        "ULR_CLASSIFICATION": "ULR Classification",
        "SELECTED_ULR_PCT": "Selected ULR %",
        "HIGHEST_ULR_TYPE": "Highest ULR Type",
        "HIGHEST_ULR_PCT": "Highest ULR %",
        "MAX_ULR_PCT": "Max ULR %",
        "AVERAGE_ULR_PCT": "Average ULR %",
        "ULR_TYPES_ABOVE_THRESHOLD": "ULR Types Above Threshold",
        "KEY_CONCERN": "Key Concern",
        "STRENGTH_LABEL": "Strength Label",
        "NOTE": "Note",
        "INTERPRETATION": "Interpretation",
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
        "PRIOR_ULR_PCT": "Prior ULR %",
        "CURRENT_ULR_PCT": "Current ULR %",
        "CHANGE_POINTS": "Change Points",
        "MOVEMENT_DIRECTION": "Movement Direction",
        "ULR_TYPE": "ULR Type",
        "PRIORITY_RANK": "Priority Rank",
        "REVIEW_PRIORITY": "Review Priority",
        "REVIEW_SCORE": "Review Score",
        "NULL_ULR_ROW_COUNT_TOTAL": "Null ULR Row Count Total",
        "DRIVER_TYPE": "Driver Type",
        "DRIVER_VALUE": "Driver Value",
        "SHARE_WITHIN_RISK_COUNTRY_PCT": "Share Within Risk Country %",
        "TOP_DRIVER_FLAG": "Top Driver Flag",
        "ASSURED_PREMIUM": "Assured Premium",
        "RISK_PREMIUM": "Risk Premium",
        "ASSURED_AVERAGE_ULR_PCT": "Assured Average ULR %",
        "RISK_AVERAGE_ULR_PCT": "Risk Average ULR %",
        "DIFFERENCE_IN_PREMIUM": "Difference in Premium",
        "DIFFERENCE_IN_AVERAGE_ULR": "Difference in Average ULR",
    }
    for ulr_col in ULR_COLUMNS:
        rename_map[pct_col(ulr_col)] = pretty_pct_name(ulr_col)
    output = output.rename(columns=rename_map)
    return format_numeric_columns(output)


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def prepare_risk_country_dataset(df):
    """Standardize and type the primary risk-country loss-ratio dataset."""
    cleaned = clean_accounting_period(df)
    required_columns = [COUNTRY_COL, PREMIUM_COL]
    missing = [col for col in required_columns if col not in cleaned.columns]
    if missing:
        raise ValueError(f"Required column(s) missing from primary dataset: {missing}")

    cleaned[COUNTRY_COL] = clean_text_dimension(cleaned[COUNTRY_COL])
    cleaned[PREMIUM_COL] = pd.to_numeric(cleaned[PREMIUM_COL], errors="coerce")
    for count_col in [POLICY_COUNT_COL, ROW_COUNT_COL] + list(NULL_COUNT_COLUMNS.values()):
        if count_col in cleaned.columns:
            cleaned[count_col] = pd.to_numeric(cleaned[count_col], errors="coerce").fillna(0)

    cleaned = normalize_ulr_columns(cleaned)
    cleaned = cleaned.dropna(subset=[PERIOD_COL, PERIOD_DATE_COL, PREMIUM_COL])
    return cleaned.copy()


def aggregate_period_country(df, country_col):
    """Aggregate rows to one period-country row with premium-weighted ULRs."""
    group_cols = [PERIOD_COL, PERIOD_DATE_COL, country_col]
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

    output = pd.DataFrame(rows)
    if not output.empty:
        output = output.sort_values([PERIOD_DATE_COL, PREMIUM_COL], ascending=[True, False])
    return output


def prepare_assured_country_dataset(df):
    """Clean optional assured-country data for risk vs assured comparison."""
    if df.empty:
        return df
    cleaned = clean_accounting_period(df)
    if "ASSURED_COUNTRY" in cleaned.columns and ASSURED_COUNTRY_COL not in cleaned.columns:
        cleaned[ASSURED_COUNTRY_COL] = cleaned["ASSURED_COUNTRY"]
    if ASSURED_COUNTRY_COL not in cleaned.columns or PREMIUM_COL not in cleaned.columns:
        return pd.DataFrame()

    cleaned[ASSURED_COUNTRY_COL] = clean_text_dimension(cleaned[ASSURED_COUNTRY_COL])
    cleaned[PREMIUM_COL] = pd.to_numeric(cleaned[PREMIUM_COL], errors="coerce")
    for count_col in [POLICY_COUNT_COL, ROW_COUNT_COL] + list(NULL_COUNT_COLUMNS.values()):
        if count_col in cleaned.columns:
            cleaned[count_col] = pd.to_numeric(cleaned[count_col], errors="coerce").fillna(0)

    cleaned = normalize_ulr_columns(cleaned)
    cleaned = cleaned.dropna(subset=[PERIOD_COL, PERIOD_DATE_COL, PREMIUM_COL])
    return aggregate_period_country(cleaned, ASSURED_COUNTRY_COL)


def prepare_finance_driver_dataset(df):
    """Clean row-level finance data used to explain possible high-ULR drivers."""
    if df.empty:
        return df
    cleaned = clean_accounting_period(df)
    if "LOCATION_OF_RISK_COUNTRY" not in cleaned.columns:
        return pd.DataFrame()
    if "GROSS_WRITTEN_PREMIUM_ITD_BC" not in cleaned.columns:
        return pd.DataFrame()

    cleaned[COUNTRY_COL] = clean_text_dimension(cleaned["LOCATION_OF_RISK_COUNTRY"])
    cleaned[PREMIUM_COL] = pd.to_numeric(cleaned["GROSS_WRITTEN_PREMIUM_ITD_BC"], errors="coerce")
    for dim in ["RESERVING_SEGMENT", "BROKER_NAME", "PLACING_BASIS_INRISK", "ASSURED_COUNTRY", "EXPOSURE_REGION"]:
        if dim in cleaned.columns:
            cleaned[dim] = clean_text_dimension(cleaned[dim])
    cleaned = normalize_ulr_columns(cleaned)
    cleaned = cleaned.dropna(subset=[PERIOD_COL, PERIOD_DATE_COL, PREMIUM_COL])
    return cleaned.copy()


def add_selected_period_metrics(df):
    """Add premium share and summary ULR columns to the selected-period frame."""
    output = df.copy()
    total_premium = output[PREMIUM_COL].sum()
    output["PREMIUM_SHARE_PCT"] = np.where(
        total_premium > 0,
        output[PREMIUM_COL] / total_premium * 100,
        np.nan,
    )
    ulr_cols = selected_ulr_columns_present(output)
    output["AVERAGE_ULR_PCT"] = output[ulr_cols].mean(axis=1, skipna=True) if ulr_cols else np.nan
    output["MAX_ULR_PCT"] = output[ulr_cols].max(axis=1, skipna=True) if ulr_cols else np.nan
    output["ULR_TYPES_ABOVE_THRESHOLD"] = (
        output[ulr_cols] >= HIGH_ULR_THRESHOLD
    ).sum(axis=1) if ulr_cols else 0
    output["MATERIALITY_FLAG"] = output["PREMIUM_SHARE_PCT"].apply(classify_materiality)
    return output


def make_selected_ulr_long(selected_df):
    """Create selected-period long-form ULR table for flexible notebook filtering."""
    rows = []
    for ulr_col in ULR_COLUMNS:
        normalized_col = pct_col(ulr_col)
        if normalized_col not in selected_df.columns:
            continue
        temp = selected_df[[COUNTRY_COL, PREMIUM_COL, "PREMIUM_SHARE_PCT", normalized_col]].copy()
        temp["ULR_TYPE"] = pretty_ulr_name(ulr_col)
        temp["SELECTED_ULR_PCT"] = temp[normalized_col]
        temp["ULR_CLASSIFICATION"] = temp["SELECTED_ULR_PCT"].apply(classify_ulr)
        rows.append(temp[[COUNTRY_COL, PREMIUM_COL, "PREMIUM_SHARE_PCT", "ULR_TYPE", "SELECTED_ULR_PCT", "ULR_CLASSIFICATION"]])
    if not rows:
        return pd.DataFrame()
    output = pd.concat(rows, ignore_index=True)
    output = output.sort_values(["SELECTED_ULR_PCT", PREMIUM_COL], ascending=[False, False])
    return rename_output_columns(output)


# ---------------------------------------------------------------------------
# Table builders A to M
# ---------------------------------------------------------------------------

def build_data_quality_summary(primary_df, selected_all_df, selected_period):
    total_premium = selected_all_df[PREMIUM_COL].sum()
    known_mask = selected_all_df[COUNTRY_COL] != "Unknown"
    known_premium = selected_all_df.loc[known_mask, PREMIUM_COL].sum()
    unknown_premium = selected_all_df.loc[~known_mask, PREMIUM_COL].sum()
    unknown_pct = unknown_premium / total_premium * 100 if total_premium > 0 else np.nan

    summary = {
        "selected period": selected_period,
        "total risk-country premium including Unknown": total_premium,
        "known risk-country premium": known_premium,
        "unknown risk-country premium": unknown_premium,
        "unknown percentage": unknown_pct,
        "number of risk countries": selected_all_df.loc[known_mask, COUNTRY_COL].nunique(),
    }
    for ulr_col, null_col in NULL_COUNT_COLUMNS.items():
        label = f"{ULR_SHORT_NAMES[ulr_col]} null ULR row count"
        summary[label] = selected_all_df[null_col].sum() if null_col in selected_all_df.columns else np.nan
    summary["latest period in primary dataset"] = primary_df.sort_values(PERIOD_DATE_COL)[PERIOD_COL].iloc[-1]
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
        output[[COUNTRY_COL, PREMIUM_COL, "PREMIUM_SHARE_PCT", "SELECTED_ULR_PCT", "MATERIALITY_FLAG", "ULR_CLASSIFICATION"]]
    )


def build_material_high_ulr_watchlist(selected_df, ulr_cols):
    if not ulr_cols:
        return pd.DataFrame()
    mask = (
        selected_df["PREMIUM_SHARE_PCT"] >= MATERIALITY_PREMIUM_SHARE * 100
    ) & selected_df.apply(lambda row: any_available_ulr_gte(row, ulr_cols, HIGH_ULR_THRESHOLD), axis=1)
    output = selected_df.loc[mask].copy()
    output["MAX_ULR_PCT"] = output[ulr_cols].max(axis=1, skipna=True)
    output["ULR_TYPES_ABOVE_THRESHOLD"] = high_ulr_count(output, ulr_cols)
    output["KEY_CONCERN"] = np.where(
        output["MAX_ULR_PCT"] >= VERY_HIGH_ULR_THRESHOLD,
        "Very high ULR on material premium",
        "High ULR on material premium",
    )
    output = output.sort_values(["ULR_TYPES_ABOVE_THRESHOLD", "MAX_ULR_PCT", PREMIUM_COL], ascending=[False, False, False])
    return rename_output_columns(
        output[[COUNTRY_COL, PREMIUM_COL, "PREMIUM_SHARE_PCT"] + ulr_cols + ["ULR_TYPES_ABOVE_THRESHOLD", "KEY_CONCERN"]]
    )


def build_low_premium_high_ulr_outliers(selected_df, ulr_cols):
    if not ulr_cols:
        return pd.DataFrame()
    mask = (
        selected_df["PREMIUM_SHARE_PCT"] < MATERIALITY_PREMIUM_SHARE * 100
    ) & selected_df.apply(lambda row: any_available_ulr_gte(row, ulr_cols, VERY_HIGH_ULR_THRESHOLD), axis=1)
    output = selected_df.loc[mask].copy()
    output["HIGHEST_ULR_TYPE"] = output.apply(max_ulr_type, axis=1)
    output["HIGHEST_ULR_PCT"] = output[ulr_cols].max(axis=1, skipna=True)
    output["NOTE"] = "high ULR but low premium: monitor, do not over-prioritise"
    output = output.sort_values("HIGHEST_ULR_PCT", ascending=False)
    return rename_output_columns(
        output[[COUNTRY_COL, PREMIUM_COL, "PREMIUM_SHARE_PCT", "HIGHEST_ULR_TYPE", "HIGHEST_ULR_PCT", "NOTE"]]
    )


def build_strong_performers(selected_df, ulr_cols):
    if not ulr_cols:
        return pd.DataFrame()
    mask = (
        selected_df["PREMIUM_SHARE_PCT"] >= MATERIALITY_PREMIUM_SHARE * 100
    ) & selected_df.apply(lambda row: all_available_ulrs_lte(row, ulr_cols, LOW_ULR_THRESHOLD), axis=1)
    output = selected_df.loc[mask].copy()
    output["AVERAGE_ULR_PCT"] = output[ulr_cols].mean(axis=1, skipna=True)
    output["STRENGTH_LABEL"] = "Material premium + low/good ULR"
    output = output.sort_values(["AVERAGE_ULR_PCT", PREMIUM_COL], ascending=[True, False])
    return rename_output_columns(
        output[[COUNTRY_COL, PREMIUM_COL, "PREMIUM_SHARE_PCT"] + ulr_cols + ["AVERAGE_ULR_PCT", "STRENGTH_LABEL"]]
    )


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


def build_gross_net_comparison(selected_df):
    output = selected_df.copy()
    required = [pct_col(col) for col in ULR_COLUMNS]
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
        ].rename(columns={"GW_MINUS_NW": "GW minus NW", "GE_MINUS_NE": "GE minus NE"})
    )


def build_written_earned_comparison(selected_df):
    output = selected_df.copy()
    required = [pct_col(col) for col in ULR_COLUMNS]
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
        ].rename(columns={"GW_MINUS_GE": "GW minus GE", "NW_MINUS_NE": "NW minus NE"})
    )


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


def build_trend_analysis(country_period_df):
    output_rows = []
    ulr_cols = selected_ulr_columns_present(country_period_df)
    trend_source = country_period_df.copy()
    trend_source["AVERAGE_ULR_PCT"] = trend_source[ulr_cols].mean(axis=1, skipna=True) if ulr_cols else np.nan

    for country, group in trend_source.groupby(COUNTRY_COL, dropna=False):
        ordered = group.sort_values(PERIOD_DATE_COL)
        if len(ordered) == 0:
            continue
        valid_periods = ordered[ordered["AVERAGE_ULR_PCT"].notna()]
        first = ordered.iloc[0]
        latest = ordered.iloc[-1]
        first_ulr = valid_periods.iloc[0]["AVERAGE_ULR_PCT"] if len(valid_periods) > 0 else np.nan
        latest_ulr = valid_periods.iloc[-1]["AVERAGE_ULR_PCT"] if len(valid_periods) > 0 else np.nan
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
    output = output.sort_values(["ULR_CHANGE_POINTS", "LATEST_PREMIUM"], ascending=[False, False])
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
        movement["MOVEMENT_DIRECTION"] = np.where(movement["CHANGE_POINTS"] >= 0, "Increase", "Decrease")
        rows.append(movement)
    if not rows:
        return pd.DataFrame()
    output = pd.concat(rows, ignore_index=True)
    largest_increases = output[output["CHANGE_POINTS"] > 0].sort_values("CHANGE_POINTS", ascending=False).head(TOP_N)
    largest_decreases = output[output["CHANGE_POINTS"] < 0].sort_values("CHANGE_POINTS", ascending=True).head(TOP_N)
    combined = pd.concat([largest_increases, largest_decreases], ignore_index=True)
    return rename_output_columns(
        combined[["ULR_TYPE", COUNTRY_COL, PERIOD_COL, "PRIOR_PERIOD", "CURRENT_ULR_PCT", "PRIOR_ULR_PCT", "CHANGE_POINTS", PREMIUM_COL, "PREMIUM_SHARE_PCT", "MOVEMENT_DIRECTION"]]
    )


def build_risk_vs_assured_comparison(risk_selected_df, assured_country_period_df, selected_period):
    if assured_country_period_df.empty:
        return unavailable_table(f"Optional dataset {OPTIONAL_ASSURED_COUNTRY_DATASET} was not available or did not contain usable country ULR columns.")

    assured_selected = assured_country_period_df[
        (assured_country_period_df[PERIOD_COL] == selected_period)
        & (assured_country_period_df[ASSURED_COUNTRY_COL] != "Unknown")
    ].copy()
    if assured_selected.empty:
        return unavailable_table(f"No assured-country rows were available for selected period {selected_period}.")

    assured_selected = add_selected_period_metrics(assured_selected)
    risk = risk_selected_df[[COUNTRY_COL, PREMIUM_COL, "AVERAGE_ULR_PCT"]].rename(
        columns={
            COUNTRY_COL: "COUNTRY_KEY",
            PREMIUM_COL: "RISK_PREMIUM",
            "AVERAGE_ULR_PCT": "RISK_AVERAGE_ULR_PCT",
        }
    )
    assured = assured_selected[[ASSURED_COUNTRY_COL, PREMIUM_COL, "AVERAGE_ULR_PCT"]].rename(
        columns={
            ASSURED_COUNTRY_COL: "COUNTRY_KEY",
            PREMIUM_COL: "ASSURED_PREMIUM",
            "AVERAGE_ULR_PCT": "ASSURED_AVERAGE_ULR_PCT",
        }
    )
    comparison = assured.merge(risk, on="COUNTRY_KEY", how="outer")
    comparison["ASSURED_PREMIUM"] = comparison["ASSURED_PREMIUM"].fillna(0)
    comparison["RISK_PREMIUM"] = comparison["RISK_PREMIUM"].fillna(0)
    comparison["DIFFERENCE_IN_PREMIUM"] = comparison["RISK_PREMIUM"] - comparison["ASSURED_PREMIUM"]
    comparison["DIFFERENCE_IN_AVERAGE_ULR"] = comparison["RISK_AVERAGE_ULR_PCT"] - comparison["ASSURED_AVERAGE_ULR_PCT"]

    top_assured = set(assured.sort_values("ASSURED_PREMIUM", ascending=False).head(TOP_N)["COUNTRY_KEY"])
    top_risk = set(risk.sort_values("RISK_PREMIUM", ascending=False).head(TOP_N)["COUNTRY_KEY"])

    def interpret(row):
        country = row["COUNTRY_KEY"]
        diff = row["DIFFERENCE_IN_AVERAGE_ULR"]
        if country in top_assured and country not in top_risk:
            return "Top assured country but not top risk country"
        if country in top_risk and country not in top_assured:
            return "Top risk country but not top assured country"
        if pd.notna(diff) and diff >= MATERIAL_GAP_POINTS:
            return "Risk-country ULR materially higher"
        if pd.notna(diff) and diff <= -MATERIAL_GAP_POINTS:
            return "Assured-country ULR materially higher"
        if abs(row["DIFFERENCE_IN_PREMIUM"]) >= max(row["ASSURED_PREMIUM"], row["RISK_PREMIUM"]) * MATERIALITY_PREMIUM_SHARE:
            return "Premium differs between views"
        return "Similar views"

    comparison["INTERPRETATION"] = comparison.apply(interpret, axis=1)
    keep_mask = (
        comparison["COUNTRY_KEY"].isin(top_assured.symmetric_difference(top_risk))
        | (comparison["DIFFERENCE_IN_AVERAGE_ULR"].abs() >= MATERIAL_GAP_POINTS)
    )
    output = comparison.loc[keep_mask].copy()
    if output.empty:
        output = comparison.sort_values(["RISK_PREMIUM", "ASSURED_PREMIUM"], ascending=[False, False]).head(TOP_N).copy()
    output = output.sort_values(["DIFFERENCE_IN_AVERAGE_ULR", "RISK_PREMIUM"], ascending=[False, False])
    output = output.rename(columns={"COUNTRY_KEY": "Country"})
    return rename_output_columns(
        output[["Country", "ASSURED_PREMIUM", "RISK_PREMIUM", "ASSURED_AVERAGE_ULR_PCT", "RISK_AVERAGE_ULR_PCT", "DIFFERENCE_IN_PREMIUM", "DIFFERENCE_IN_AVERAGE_ULR", "INTERPRETATION"]]
    )


def aggregate_driver_breakdown(source, driver_col):
    group_cols = [COUNTRY_COL, driver_col]
    rows = []
    for keys, group in source.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row[PREMIUM_COL] = pd.to_numeric(group[PREMIUM_COL], errors="coerce").sum()
        for ulr_col in ULR_COLUMNS:
            normalized_col = pct_col(ulr_col)
            if normalized_col in group.columns:
                row[normalized_col] = weighted_average_ulr(group, normalized_col, PREMIUM_COL)
        rows.append(row)
    return pd.DataFrame(rows)


def build_possible_driver_table(finance_df, selected_period, watchlist_display):
    if finance_df.empty:
        return unavailable_table(f"Optional dataset {OPTIONAL_FINANCE_WITH_LOSS_RATIOS_DATASET} was not available or did not contain usable driver columns.")
    if watchlist_display is None or watchlist_display.empty or "Risk Country" not in watchlist_display.columns:
        return unavailable_table("No material high-ULR watchlist countries were available to profile.")

    watchlist_countries = watchlist_display["Risk Country"].dropna().astype(str).tolist()
    selected = finance_df[
        (finance_df[PERIOD_COL] == selected_period)
        & (finance_df[COUNTRY_COL].isin(watchlist_countries))
        & (finance_df[COUNTRY_COL] != "Unknown")
    ].copy()
    if selected.empty:
        return unavailable_table(f"No row-level finance records were available for watchlist countries in selected period {selected_period}.")

    driver_candidates = [
        ("RESERVING_SEGMENT", "Risk country x reserving segment"),
        ("ASSURED_COUNTRY", "Risk country x assured country"),
        ("BROKER_NAME", "Risk country x broker"),
        ("PLACING_BASIS_INRISK", "Risk country x placing basis"),
        ("EXPOSURE_REGION", "Risk country x exposure region"),
    ]
    rows = []
    for driver_col, driver_type in driver_candidates:
        if driver_col not in selected.columns:
            continue
        breakdown = aggregate_driver_breakdown(selected, driver_col)
        if breakdown.empty:
            continue
        ulr_cols = selected_ulr_columns_present(breakdown)
        breakdown["RISK_COUNTRY_PREMIUM"] = breakdown.groupby(COUNTRY_COL)[PREMIUM_COL].transform("sum")
        breakdown["SHARE_WITHIN_RISK_COUNTRY_PCT"] = np.where(
            breakdown["RISK_COUNTRY_PREMIUM"] > 0,
            breakdown[PREMIUM_COL] / breakdown["RISK_COUNTRY_PREMIUM"] * 100,
            np.nan,
        )
        breakdown["MAX_ULR_PCT"] = breakdown[ulr_cols].max(axis=1, skipna=True) if ulr_cols else np.nan
        breakdown["DRIVER_SCORE"] = (
            breakdown["SHARE_WITHIN_RISK_COUNTRY_PCT"].fillna(0)
            * np.maximum(breakdown["MAX_ULR_PCT"].fillna(0), 0)
        )
        breakdown["DRIVER_RANK"] = breakdown.groupby(COUNTRY_COL)["DRIVER_SCORE"].rank(method="first", ascending=False)
        breakdown["TOP_DRIVER_FLAG"] = np.where(breakdown["DRIVER_RANK"] == 1, "Top driver for this breakdown", "")
        breakdown["DRIVER_TYPE"] = driver_type
        breakdown["DRIVER_VALUE"] = breakdown[driver_col]
        top_rows = breakdown[breakdown["DRIVER_RANK"] <= TOP_DRIVER_ROWS_PER_BREAKDOWN].copy()
        rows.append(top_rows)

    if not rows:
        return unavailable_table("No supported driver columns were available in the row-level finance dataset.")

    output = pd.concat(rows, ignore_index=True)
    ulr_cols = selected_ulr_columns_present(output)
    output = output.sort_values([COUNTRY_COL, "DRIVER_TYPE", "DRIVER_RANK"])
    return rename_output_columns(
        output[[COUNTRY_COL, "DRIVER_TYPE", "DRIVER_VALUE", PREMIUM_COL, "SHARE_WITHIN_RISK_COUNTRY_PCT"] + ulr_cols + ["MAX_ULR_PCT", "TOP_DRIVER_FLAG"]]
    )


def classify_review_priority(row):
    if row.get("NULL_ULR_ROW_COUNT_TOTAL", 0) > 0 and row.get("MAX_ULR_PCT", 0) <= 0:
        return "Data quality review"
    if (
        row.get("PREMIUM_SHARE_PCT", 0) >= MATERIALITY_PREMIUM_SHARE * 100
        and row.get("MAX_ULR_PCT", -np.inf) >= HIGH_ULR_THRESHOLD
    ):
        return "Priority 1 - material and high ULR"
    if row.get("TREND_CLASSIFICATION") in [
        "Growing premium + worsening ULR",
        "Shrinking premium + worsening ULR",
    ] or row.get("PREMIUM_SHARE_PCT", 0) >= MATERIALITY_PREMIUM_SHARE * 100:
        return "Priority 2 - worsening or moderate materiality"
    if row.get("MAX_ULR_PCT", -np.inf) >= VERY_HIGH_ULR_THRESHOLD:
        return "Monitor - high ULR but low premium"
    if row.get("MAX_ULR_PCT", np.inf) <= LOW_ULR_THRESHOLD:
        return "Performing well"
    if row.get("NULL_ULR_ROW_COUNT_TOTAL", 0) > 0:
        return "Data quality review"
    return "Priority 2 - worsening or moderate materiality"


def build_priority_ranking(selected_df, trend_display):
    output = add_null_total(selected_df)
    if trend_display is not None and not trend_display.empty and "Risk Country" in trend_display.columns:
        trend_lookup = trend_display.rename(columns={"Risk Country": COUNTRY_COL, "Trend Classification": "TREND_CLASSIFICATION"})
        output = output.merge(trend_lookup[[COUNTRY_COL, "TREND_CLASSIFICATION"]], on=COUNTRY_COL, how="left")
    else:
        output["TREND_CLASSIFICATION"] = "Stable/mixed"
    output["TREND_CLASSIFICATION"] = output["TREND_CLASSIFICATION"].fillna("Stable/mixed")

    max_null = output["NULL_ULR_ROW_COUNT_TOTAL"].max()
    output["NULL_ULR_SHARE_OF_MAX"] = np.where(max_null > 0, output["NULL_ULR_ROW_COUNT_TOTAL"] / max_null, 0)
    output["PREMIUM_MATERIALITY_SCORE"] = np.minimum(output["PREMIUM_SHARE_PCT"] / (MATERIALITY_PREMIUM_SHARE * 100), 5)
    output["ULR_SEVERITY_SCORE"] = (output["MAX_ULR_PCT"].fillna(0) / HIGH_ULR_THRESHOLD * 5).clip(0, 8)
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
    output["REVIEW_PRIORITY"] = output.apply(classify_review_priority, axis=1)
    output = output.sort_values(["REVIEW_SCORE", PREMIUM_COL], ascending=[False, False])
    output["PRIORITY_RANK"] = np.arange(1, len(output) + 1)
    ulr_cols = selected_ulr_columns_present(output)
    return rename_output_columns(
        output[["PRIORITY_RANK", COUNTRY_COL, PREMIUM_COL, "PREMIUM_SHARE_PCT"] + ulr_cols + ["MAX_ULR_PCT", "AVERAGE_ULR_PCT", "ULR_TYPES_ABOVE_THRESHOLD", "TREND_CLASSIFICATION", "REVIEW_PRIORITY", "REVIEW_SCORE"]]
    )


# ---------------------------------------------------------------------------
# Executive narrative
# ---------------------------------------------------------------------------

def join_country_list(values, limit=5):
    values = [str(value) for value in values if pd.notna(value)]
    if not values:
        return "none"
    visible = values[:limit]
    suffix = "" if len(values) <= limit else f" and {len(values) - limit} more"
    return ", ".join(visible) + suffix


def print_executive_narrative(
    premium_ranking,
    watchlist,
    strong_performers,
    outliers,
    gross_net_comparison,
    written_earned_comparison,
    risk_vs_assured,
    driver_table,
):
    print("\n" + "=" * 110)
    print("Executive Narrative")
    print("=" * 110)

    top_premium = premium_ranking["Risk Country"].head(5).tolist() if premium_ranking is not None and not premium_ranking.empty else []
    material_elevated = watchlist["Risk Country"].head(10).tolist() if watchlist is not None and not watchlist.empty and "Risk Country" in watchlist.columns else []
    strong = strong_performers["Risk Country"].head(10).tolist() if strong_performers is not None and not strong_performers.empty else []
    low_premium = outliers["Risk Country"].head(10).tolist() if outliers is not None and not outliers.empty else []

    gross_net_gap_countries = []
    if gross_net_comparison is not None and not gross_net_comparison.empty:
        gap_cols = [col for col in ["GW minus NW", "GE minus NE"] if col in gross_net_comparison.columns]
        if gap_cols:
            gross_net_gap_countries = gross_net_comparison.loc[gross_net_comparison[gap_cols].abs().max(axis=1) >= MATERIAL_GAP_POINTS, "Risk Country"].head(10).tolist()

    written_earned_gap_countries = []
    if written_earned_comparison is not None and not written_earned_comparison.empty:
        gap_cols = [col for col in ["GW minus GE", "NW minus NE"] if col in written_earned_comparison.columns]
        if gap_cols:
            written_earned_gap_countries = written_earned_comparison.loc[written_earned_comparison[gap_cols].abs().max(axis=1) >= MATERIAL_GAP_POINTS, "Risk Country"].head(10).tolist()

    differing_views = []
    if risk_vs_assured is not None and not risk_vs_assured.empty and "Status" not in risk_vs_assured.columns:
        differing_views = risk_vs_assured["Country"].head(10).tolist()

    likely_drivers = []
    if driver_table is not None and not driver_table.empty and "Status" not in driver_table.columns:
        top_drivers = driver_table[driver_table["Top Driver Flag"] != ""].head(10)
        likely_drivers = [
            f"{row['Risk Country']} - {row['Driver Type']}: {row['Driver Value']}"
            for _, row in top_drivers.iterrows()
        ]

    print(f"Top risk countries by premium: {join_country_list(top_premium)}.")
    print(f"Material risk countries with elevated ULR: {join_country_list(material_elevated)}.")
    print(f"Strong performing risk countries: {join_country_list(strong)}.")
    print(f"Low-premium high-ULR outlier risk countries: {join_country_list(low_premium)}.")
    print(f"Gross/net differences worth investigating: {join_country_list(gross_net_gap_countries)}.")
    print(f"Written/earned differences worth investigating: {join_country_list(written_earned_gap_countries)}.")
    print(f"Assured-country and risk-country views differ for: {join_country_list(differing_views)}.")
    print(f"Likely drivers of high ULR from optional row-level data: {join_country_list(likely_drivers, limit=8)}.")


# ---------------------------------------------------------------------------
# Main notebook flow
# ---------------------------------------------------------------------------

primary_raw = load_dataiku_dataframe(PRIMARY_DATASET, required=True)
primary = prepare_risk_country_dataset(primary_raw)
all_risk_country_period = aggregate_period_country(primary, COUNTRY_COL)

if all_risk_country_period.empty:
    raise ValueError("No usable rows were available in the primary risk-country dataset.")

latest_period = (
    all_risk_country_period
    .sort_values(PERIOD_DATE_COL)
    [PERIOD_COL]
    .dropna()
    .iloc[-1]
)
selected_period = str(SELECTED_PERIOD) if SELECTED_PERIOD is not None else latest_period

selected_risk_country_all = all_risk_country_period[
    all_risk_country_period[PERIOD_COL] == selected_period
].copy()
if selected_risk_country_all.empty:
    raise ValueError(f"No rows available for selected accounting period {selected_period}.")

known_risk_country_period = all_risk_country_period[all_risk_country_period[COUNTRY_COL] != "Unknown"].copy()
selected_known = selected_risk_country_all[selected_risk_country_all[COUNTRY_COL] != "Unknown"].copy()
selected_known = add_selected_period_metrics(selected_known)
selected_known = add_null_total(selected_known)
ulr_cols_present = selected_ulr_columns_present(selected_known)

if LOAD_OPTIONAL_DATASETS:
    assured_raw = load_dataiku_dataframe(OPTIONAL_ASSURED_COUNTRY_DATASET, required=False)
    assured_country_period = prepare_assured_country_dataset(assured_raw)

    finance_raw = load_dataiku_dataframe(OPTIONAL_FINANCE_WITH_LOSS_RATIOS_DATASET, required=False)
    finance_driver_source = prepare_finance_driver_dataset(finance_raw)

    # Loaded for future notebook enrichment. This script does not require it.
    optional_premium = load_dataiku_dataframe(OPTIONAL_PREMIUM_DATASET, required=False)
else:
    assured_country_period = pd.DataFrame()
    finance_driver_source = pd.DataFrame()
    optional_premium = pd.DataFrame()

data_quality_summary = build_data_quality_summary(primary, selected_risk_country_all, selected_period)
safe_display(
    "A. Risk Country Data Quality Summary",
    data_quality_summary,
    n=TOP_N,
    note="Use this table to size Unknown risk-country premium and missing ULR rows before interpreting performance.",
)

premium_ranking = build_premium_ranking(selected_known)
safe_display(
    "B. Top Risk Countries by Premium",
    premium_ranking,
    n=TOP_N,
    note="Use this table to identify risk countries that are material because they carry the largest premium.",
)

selected_ulr_long = make_selected_ulr_long(selected_known)
safe_display(
    "B2. Selected Period Long-Form Risk Country ULR Table",
    selected_ulr_long,
    n=TOP_N * 4,
    note="Use this long-form table to filter or pivot one ULR view at a time in the notebook.",
)

highest_ulr_tables = {}
for ulr_col in ULR_COLUMNS:
    table = build_highest_ulr_table(selected_known, ulr_col)
    highest_ulr_tables[ulr_col] = table
    safe_display(
        f"C. Highest ULR Risk Countries - {pretty_ulr_name(ulr_col)}",
        table,
        n=TOP_N,
        note="Use this table to identify risk countries requiring underwriting review for elevated ULR.",
    )

watchlist = build_material_high_ulr_watchlist(selected_known, ulr_cols_present)
safe_display(
    "D. Material High ULR Risk Country Watchlist",
    watchlist,
    n=TOP_N,
    note="Use this table to focus on risk countries where high ULR is attached to material premium.",
)

low_premium_outliers = build_low_premium_high_ulr_outliers(selected_known, ulr_cols_present)
safe_display(
    "E. Low Premium High ULR Risk Country Outliers",
    low_premium_outliers,
    n=TOP_N,
    note="High ULR on low premium should be monitored but should not dominate the review queue.",
)

strong_performers = build_strong_performers(selected_known, ulr_cols_present)
safe_display(
    "F. Strong Performing Risk Countries",
    strong_performers,
    n=TOP_N,
    note="Use this table to identify material risk countries doing well across all available ULR views.",
)

gross_net_comparison = build_gross_net_comparison(selected_known)
safe_display(
    "G. Gross vs Net Risk Country Comparison",
    gross_net_comparison,
    n=TOP_N,
    note="Large gross-net gaps may indicate reinsurance impact or retained exposure differences by risk location.",
)

written_earned_comparison = build_written_earned_comparison(selected_known)
safe_display(
    "H. Written vs Earned Risk Country Comparison",
    written_earned_comparison,
    n=TOP_N,
    note="Large written-earned gaps may indicate earning pattern, exposure timing, or reserve emergence differences.",
)

trend_analysis = build_trend_analysis(known_risk_country_period)
safe_display(
    "I. Risk Country Trend Analysis",
    trend_analysis,
    n=TOP_N,
    note="Use this table to identify risk countries with worsening ULR, especially where premium is also growing.",
)

country_period_with_share = known_risk_country_period.copy()
period_premium_totals = country_period_with_share.groupby(PERIOD_COL)[PREMIUM_COL].transform("sum")
country_period_with_share["PREMIUM_SHARE_PCT"] = np.where(
    period_premium_totals > 0,
    country_period_with_share[PREMIUM_COL] / period_premium_totals * 100,
    np.nan,
)
period_movements = build_period_on_period_movements(country_period_with_share)
safe_display(
    "J. Largest Period-on-Period Risk Country ULR Movements",
    period_movements,
    n=TOP_N * 2,
    note="Use this table to find the largest ULR increases or decreases from the prior accounting period.",
)

risk_vs_assured = build_risk_vs_assured_comparison(selected_known, assured_country_period, selected_period)
safe_display(
    "K. Risk Country vs Assured Country Comparison",
    risk_vs_assured,
    n=TOP_N,
    note="Use this table to see whether conclusions change when the same country is viewed as client location versus risk location.",
)

possible_drivers = build_possible_driver_table(finance_driver_source, selected_period, watchlist)
safe_display(
    "L. Possible Drivers of High Risk-Country ULR",
    possible_drivers,
    n=TOP_N * TOP_DRIVER_ROWS_PER_BREAKDOWN,
    note="Use this table to explain why high-ULR risk countries may be elevated by segment, assured country, broker, placing basis, or region.",
)

priority_ranking = build_priority_ranking(selected_known, trend_analysis)
safe_display(
    "M. Final Executive Risk Country Priority Ranking",
    priority_ranking,
    n=TOP_N,
    note="Use this ranked queue as the final underwriting review list for risk-country ULR diagnostics.",
)

print_executive_narrative(
    premium_ranking,
    watchlist,
    strong_performers,
    low_premium_outliers,
    gross_net_comparison,
    written_earned_comparison,
    risk_vs_assured,
    possible_drivers,
)
