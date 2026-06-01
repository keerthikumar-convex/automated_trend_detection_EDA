"""
Standalone Country premium reconciliation diagnostic.

Run this inside the Dataiku-connected Python environment:

    python country_reconciliation_check.py

The script reads Dataiku datasets directly, compares the premium totals and
period logic used by the Country, Broker, Placing Basis, and Currency pages,
and prints evidence for the most likely Country reconciliation issue.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PERIOD_COLUMN = "ACCOUNTING_PERIOD"
PERIOD_STR_COLUMN = "ACCOUNTING_PERIOD_STR"
PERIOD_DATE_COLUMN = "ACCOUNTING_PERIOD_DATE"
PERIOD_LABEL_COLUMN = "ACCOUNTING_PERIOD_LABEL"

PREMIUM_PRIORITY = [
    "GROSS_WRITTEN_PREMIUM_ITD_BC",
    "GROSS_WRITTEN_PREMIUM",
    "TOTAL_PREMIUM",
    "PREMIUM_USD",
]

COUNTRY_PREMIUM_COLUMNS_TO_CHECK = [
    "GROSS_WRITTEN_PREMIUM",
    "GROSS_WRITTEN_PREMIUM_ITD_BC",
    "TOTAL_PREMIUM",
    "PREMIUM_USD",
]

REQUESTED_DATASETS = [
    {
        "name": "AUTO_TREND_COUNTRY_PREMIUM_BY_PERIOD",
        "dimension_candidates": ["ASSURED_COUNTRY", "COUNTRY"],
        "page": "Country",
        "kind": "premium",
    },
    {
        "name": "COUNTRY_PREMIUM_LR_ANALYSIS",
        "dimension_candidates": ["ASSURED_COUNTRY", "COUNTRY"],
        "page": "Country",
        "kind": "loss_ratio",
    },
    {
        "name": "AUTO_TREND_BROKER_PREMIUM_BY_PERIOD",
        "dimension_candidates": ["BROKER_NAME", "BROKER_GROUP", "BROKER"],
        "page": "Broker",
        "kind": "premium",
    },
    {
        "name": "BROKER_PREMIUM_LR_ANALYSIS",
        "dimension_candidates": ["BROKER_NAME", "BROKER_GROUP", "BROKER"],
        "page": "Broker",
        "kind": "loss_ratio",
    },
    {
        "name": "AUTO_TREND_PLACING_BASIS_PREMIUM_BY_PERIOD",
        "dimension_candidates": [
            "PLACING_BASIS_INRISK",
            "PLACING_BASIS",
            "PLACING_BASIS_GROUP",
        ],
        "page": "Placing Basis",
        "kind": "premium",
    },
    {
        "name": "PLACING_BASIS_PREMIUM_LR_ANALYSIS",
        "dimension_candidates": [
            "PLACING_BASIS_INRISK",
            "PLACING_BASIS",
            "PLACING_BASIS_GROUP",
        ],
        "page": "Placing Basis",
        "kind": "loss_ratio",
    },
    {
        "name": "FINANCE_CONTRACT_FULL_ATTRIBUTES_CURRENCY",
        "dimension_candidates": ["CURRENCY"],
        "page": "Currency",
        "kind": "base_finance",
    },
    {
        "name": "CURRENCY_PREMIUM_LR_ANALYSIS",
        "dimension_candidates": ["CURRENCY"],
        "page": "Currency",
        "kind": "loss_ratio",
    },
]

# The current Streamlit currency page uses this dataset name, even though the
# requested comparison list includes FINANCE_CONTRACT_FULL_ATTRIBUTES_CURRENCY.
CURRENCY_APP_PREMIUM_DATASET = "CURRENCY_PREMIUM_BY_PERIOD"

NOTEBOOKS_TO_INSPECT = [
    "BY_COUNTRY_EDA.ipynb",
    "BY_COUNTRY_LOSSRATIO.ipynb",
]

NOTEBOOK_SEARCH_TERMS = [
    "USD",
    "CURRENCY",
    "checking2",
    "AUTO_TREND_COUNTRY_PREMIUM_BY_PERIOD",
    "dropna",
    "GROSS_WRITTEN_PREMIUM",
    "ASSURED_COUNTRY",
]


def main() -> None:
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print_header("COUNTRY RECONCILIATION DIAGNOSTIC")
    print("This script does not modify Streamlit app files or Dataiku datasets.")
    print("Premium column detection priority for generic dataset checks:")
    print("  " + " -> ".join(PREMIUM_PRIORITY))

    loaded: dict[str, pd.DataFrame] = {}
    summaries: dict[str, dict[str, Any]] = {}

    datasets_to_load = list(REQUESTED_DATASETS)
    datasets_to_load.append(
        {
            "name": CURRENCY_APP_PREMIUM_DATASET,
            "dimension_candidates": ["CURRENCY"],
            "page": "Currency",
            "kind": "streamlit_premium",
        }
    )

    for config in datasets_to_load:
        name = config["name"]
        df = load_dataiku_dataset(name)
        loaded[name] = df
        summaries[name] = summarize_dataset(
            name=name,
            df=df,
            dimension_candidates=config["dimension_candidates"],
        )

    print_header("COUNTRY DEEP CHECKS")
    for dataset_name in [
        "AUTO_TREND_COUNTRY_PREMIUM_BY_PERIOD",
        "COUNTRY_PREMIUM_LR_ANALYSIS",
    ]:
        country_deep_checks(dataset_name, loaded.get(dataset_name, pd.DataFrame()))

    print_header("CURRENT STREAMLIT APP LOGIC COMPARISON")
    app_results = current_app_logic_comparison(loaded)

    print_header("NOTEBOOK SUSPICIOUS CELLS")
    notebook_findings = inspect_country_notebooks()

    print_reconciliation_summary(app_results, loaded, summaries, notebook_findings)


def load_dataiku_dataset(dataset_name: str) -> pd.DataFrame:
    print_header(f"LOAD DATASET: {dataset_name}")
    try:
        import dataiku  # type: ignore

        ds = dataiku.Dataset(dataset_name)
        df = ds.get_dataframe()
        df.columns = [str(col).upper().strip() for col in df.columns]
        print(f"Loaded {dataset_name}: {len(df):,} rows, {len(df.columns):,} columns")
        return df
    except Exception as exc:
        print(f"ERROR loading {dataset_name}: {exc}")
        return pd.DataFrame()


def summarize_dataset(
    name: str,
    df: pd.DataFrame,
    dimension_candidates: list[str],
) -> dict[str, Any]:
    print_header(f"DATASET SUMMARY: {name}")
    summary: dict[str, Any] = {
        "dataset": name,
        "row_count": len(df),
        "premium_column": None,
        "latest_period": None,
        "latest_total_all_signs": math.nan,
        "latest_total_positive": math.nan,
    }

    print(f"Dataset name: {name}")
    print(f"Row count: {len(df):,}")
    print("Column names:")
    print_columns(df)

    if df.empty:
        print("Dataset is empty or could not be loaded.")
        return summary

    cleaned = clean_accounting_period(df)
    period_min, period_max = period_min_max(cleaned)
    print(f"Accounting period min/max: {period_min} / {period_max}")

    available_premium_columns = [col for col in PREMIUM_PRIORITY if col in cleaned.columns]
    premium_col = detect_premium_column(cleaned)
    summary["premium_column"] = premium_col
    print(f"Available premium columns: {available_premium_columns or 'NONE'}")
    print(f"Premium column used for this dataset: {premium_col or 'NONE'}")

    dimension_col = detect_dimension_column(cleaned, dimension_candidates)
    print(f"Dimension column used for null checks: {dimension_col or 'NONE'}")

    if premium_col is None:
        print("Cannot calculate premium diagnostics because no premium column was found.")
        return summary

    working = cleaned.copy()
    working[premium_col] = pd.to_numeric(working[premium_col], errors="coerce")
    latest_period = latest_period_value(working)
    summary["latest_period"] = latest_period

    print(f"Latest accounting period detected: {latest_period or 'NONE'}")
    if latest_period:
        latest_df = filter_period(working, latest_period)
        latest_total_all = safe_sum(latest_df[premium_col])
        latest_total_positive = safe_sum(latest_df.loc[latest_df[premium_col] > 0, premium_col])
        summary["latest_total_all_signs"] = latest_total_all
        summary["latest_total_positive"] = latest_total_positive
        print(f"Total premium by latest accounting period, all signs: {fmt_money(latest_total_all)}")
        print(f"Total premium by latest accounting period, positive only: {fmt_money(latest_total_positive)}")

    print("Total premium by each accounting period:")
    print(period_total_table(working, premium_col).to_string(index=False))

    print_sign_distribution(working, premium_col)

    if dimension_col:
        print_dimension_null_diagnostics(working, dimension_col, premium_col)
    else:
        print("Null dimension values: no applicable dimension column found.")
        print("Total premium after dropping null dimension values: not applicable.")
        print("Total premium after filling null dimension values as Unknown: not applicable.")

    print_policy_ref_diagnostic(working)
    return summary


def country_deep_checks(dataset_name: str, df: pd.DataFrame) -> None:
    print_subheader(f"Country checks for {dataset_name}")
    if df.empty:
        print("Dataset is empty or unavailable.")
        return

    cleaned = clean_accounting_period(df)
    country_col = detect_dimension_column(cleaned, ["ASSURED_COUNTRY", "COUNTRY"])
    if not country_col:
        print("No ASSURED_COUNTRY or COUNTRY column found.")
    else:
        premium_col = detect_premium_column(cleaned)
        if premium_col:
            print("A. Missing ASSURED_COUNTRY impact")
            print_dimension_null_diagnostics(cleaned, country_col, premium_col)
        else:
            print("A. Missing ASSURED_COUNTRY impact: no premium column found.")

    premium_col = detect_premium_column(cleaned)
    if premium_col and "CURRENCY" in cleaned.columns:
        print("B. USD-only filter impact")
        currency = cleaned["CURRENCY"].astype("string").str.strip().str.upper()
        premium = pd.to_numeric(cleaned[premium_col], errors="coerce")
        all_total = safe_sum(premium)
        usd_total = safe_sum(premium[currency == "USD"])
        non_usd_total = safe_sum(premium[currency != "USD"])
        print(f"Premium column used: {premium_col}")
        print(f"Total all currencies: {fmt_money(all_total)}")
        print(f"Total where CURRENCY == USD: {fmt_money(usd_total)}")
        print(f"Total where CURRENCY != USD: {fmt_money(non_usd_total)}")
        print(f"Difference all currencies minus USD: {fmt_money(all_total - usd_total)}")
        if latest := latest_period_value(cleaned):
            latest_df = filter_period(cleaned, latest)
            latest_currency = latest_df["CURRENCY"].astype("string").str.strip().str.upper()
            latest_premium = pd.to_numeric(latest_df[premium_col], errors="coerce")
            print(f"Latest period {latest} all currencies: {fmt_money(safe_sum(latest_premium))}")
            print(
                f"Latest period {latest} USD only: "
                f"{fmt_money(safe_sum(latest_premium[latest_currency == 'USD']))}"
            )
            print(
                f"Latest period {latest} non-USD: "
                f"{fmt_money(safe_sum(latest_premium[latest_currency != 'USD']))}"
            )
    else:
        print("B. USD-only filter impact: CURRENCY column not found or no premium column found.")

    print("D. Country premium column totals")
    any_col = False
    for col in COUNTRY_PREMIUM_COLUMNS_TO_CHECK:
        if col in cleaned.columns:
            any_col = True
            values = pd.to_numeric(cleaned[col], errors="coerce")
            print(f"{col}: all signs {fmt_money(safe_sum(values))}, positive only {fmt_money(safe_sum(values[values > 0]))}")
            if latest := latest_period_value(cleaned):
                latest_df = filter_period(cleaned, latest)
                latest_values = pd.to_numeric(latest_df[col], errors="coerce")
                print(
                    f"  latest period {latest}: all signs {fmt_money(safe_sum(latest_values))}, "
                    f"positive only {fmt_money(safe_sum(latest_values[latest_values > 0]))}"
                )
    if not any_col:
        print("No requested premium columns found.")

    print("E. Policy-level completeness")
    print_policy_ref_diagnostic(cleaned)


def current_app_logic_comparison(loaded: dict[str, pd.DataFrame]) -> dict[str, Any]:
    country = prepare_country_current_app(
        loaded.get("AUTO_TREND_COUNTRY_PREMIUM_BY_PERIOD", pd.DataFrame())
    )
    broker = prepare_broker_current_app(
        loaded.get("AUTO_TREND_BROKER_PREMIUM_BY_PERIOD", pd.DataFrame())
    )
    placing = prepare_placing_basis_current_app(
        loaded.get("AUTO_TREND_PLACING_BASIS_PREMIUM_BY_PERIOD", pd.DataFrame())
    )

    currency_source_name = CURRENCY_APP_PREMIUM_DATASET
    currency_source = loaded.get(CURRENCY_APP_PREMIUM_DATASET, pd.DataFrame())
    if currency_source.empty:
        currency_source_name = "FINANCE_CONTRACT_FULL_ATTRIBUTES_CURRENCY"
        currency_source = loaded.get(currency_source_name, pd.DataFrame())
    currency = prepare_currency_current_app(currency_source)

    latest_periods = {
        "country": latest_period_value(country),
        "broker": latest_period_value(broker),
        "placing_basis": latest_period_value(placing),
        "currency": latest_period_value(currency),
    }
    print("Latest period used by each current Streamlit preparation path:")
    for key, value in latest_periods.items():
        print(f"  {key}: {value or 'NONE'}")

    comparison_period = latest_periods["country"]
    if comparison_period is None:
        comparison_period = most_common_latest_period(latest_periods.values())
    print(f"Comparison period anchored to Country latest period: {comparison_period or 'NONE'}")
    if comparison_period and len(set(p for p in latest_periods.values() if p)) > 1:
        print("WARNING: latest app periods are not aligned across pages.")

    results = {
        "comparison_period": comparison_period,
        "currency_source_name": currency_source_name,
        "country": total_for_period(country, "GROSS_WRITTEN_PREMIUM", comparison_period),
        "broker": total_for_period(broker, "GROSS_WRITTEN_PREMIUM", comparison_period),
        "placing_basis": total_for_period(placing, "GROSS_WRITTEN_PREMIUM", comparison_period),
        "currency": total_for_period(currency, "PREMIUM_USD", comparison_period),
        "latest_periods": latest_periods,
    }

    print("C. Latest period totals using current Streamlit app logic")
    print(f"Country total: {fmt_money(results['country'])}")
    print(f"Broker total: {fmt_money(results['broker'])}")
    print(f"Placing basis total: {fmt_money(results['placing_basis'])}")
    print(f"Currency total ({currency_source_name}): {fmt_money(results['currency'])}")
    print(f"Difference Country minus Broker: {fmt_money(results['country'] - results['broker'])}")
    print(f"Difference Broker minus Country: {fmt_money(results['broker'] - results['country'])}")

    return results


def prepare_country_current_app(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    cleaned = clean_accounting_period(df)
    if "ASSURED_COUNTRY" in cleaned.columns:
        cleaned["COUNTRY"] = cleaned["ASSURED_COUNTRY"]
    elif "COUNTRY" not in cleaned.columns:
        return pd.DataFrame()

    required = ["COUNTRY", PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, "GROSS_WRITTEN_PREMIUM"]
    if missing_columns(cleaned, required):
        return pd.DataFrame()

    cleaned["COUNTRY"] = cleaned["COUNTRY"].fillna("MISSING")
    cleaned["COUNTRY"] = cleaned["COUNTRY"].astype("string").str.strip().replace("", "MISSING")

    if "CURRENCY" in cleaned.columns:
        cleaned["CURRENCY"] = cleaned["CURRENCY"].astype("string").str.strip().str.upper()
        cleaned = cleaned[cleaned["CURRENCY"] == "USD"].copy()

    cleaned["GROSS_WRITTEN_PREMIUM"] = pd.to_numeric(
        cleaned["GROSS_WRITTEN_PREMIUM"], errors="coerce"
    )
    cleaned = cleaned.dropna(
        subset=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, "GROSS_WRITTEN_PREMIUM"]
    )
    cleaned = cleaned[
        (cleaned["COUNTRY"].astype("string").str.strip() != "")
        & (cleaned["GROSS_WRITTEN_PREMIUM"] > 0)
    ].copy()
    if cleaned.empty:
        return cleaned

    return (
        cleaned.groupby(["COUNTRY", PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN], dropna=False, as_index=False)
        .agg(GROSS_WRITTEN_PREMIUM=("GROSS_WRITTEN_PREMIUM", "sum"))
        .sort_values([PERIOD_DATE_COLUMN, "GROSS_WRITTEN_PREMIUM"], ascending=[True, False])
    )


def prepare_broker_current_app(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    cleaned = clean_accounting_period(df)
    source = detect_dimension_column(cleaned, ["BROKER_NAME", "BROKER_GROUP", "BROKER"])
    if not source or "GROSS_WRITTEN_PREMIUM" not in cleaned.columns:
        return pd.DataFrame()

    cleaned["BROKER_GROUP"] = cleaned[source].apply(standardise_broker_name)
    cleaned["GROSS_WRITTEN_PREMIUM"] = pd.to_numeric(
        cleaned["GROSS_WRITTEN_PREMIUM"], errors="coerce"
    )
    cleaned = cleaned.dropna(
        subset=["BROKER_GROUP", PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, "GROSS_WRITTEN_PREMIUM"]
    )
    cleaned = cleaned[
        (cleaned["BROKER_GROUP"].astype("string").str.strip() != "")
        & (cleaned["GROSS_WRITTEN_PREMIUM"] > 0)
    ].copy()
    if cleaned.empty:
        return cleaned

    return (
        cleaned.groupby(["BROKER_GROUP", PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN], dropna=False, as_index=False)
        .agg(GROSS_WRITTEN_PREMIUM=("GROSS_WRITTEN_PREMIUM", "sum"))
        .sort_values([PERIOD_DATE_COLUMN, "GROSS_WRITTEN_PREMIUM"], ascending=[True, False])
    )


def prepare_placing_basis_current_app(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    cleaned = clean_accounting_period(df)
    source = detect_dimension_column(
        cleaned, ["PLACING_BASIS_INRISK", "PLACING_BASIS", "PLACING_BASIS_GROUP"]
    )
    if not source or "GROSS_WRITTEN_PREMIUM" not in cleaned.columns:
        return pd.DataFrame()

    cleaned["PLACING_BASIS_GROUP"] = cleaned[source].apply(clean_placing_basis)
    cleaned["GROSS_WRITTEN_PREMIUM"] = pd.to_numeric(
        cleaned["GROSS_WRITTEN_PREMIUM"], errors="coerce"
    )
    cleaned = cleaned.dropna(
        subset=[
            "PLACING_BASIS_GROUP",
            PERIOD_STR_COLUMN,
            PERIOD_DATE_COLUMN,
            "GROSS_WRITTEN_PREMIUM",
        ]
    )
    cleaned = cleaned[
        (cleaned["PLACING_BASIS_GROUP"].astype("string").str.strip() != "")
        & (cleaned["GROSS_WRITTEN_PREMIUM"] > 0)
    ].copy()
    if cleaned.empty:
        return cleaned

    return (
        cleaned.groupby(["PLACING_BASIS_GROUP", PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN], dropna=False, as_index=False)
        .agg(GROSS_WRITTEN_PREMIUM=("GROSS_WRITTEN_PREMIUM", "sum"))
        .sort_values([PERIOD_DATE_COLUMN, "GROSS_WRITTEN_PREMIUM"], ascending=[True, False])
    )


def prepare_currency_current_app(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    cleaned = clean_accounting_period(df)
    premium_source = None
    for col in [
        "PREMIUM_USD",
        "GROSS_WRITTEN_PREMIUM_ITD_BC",
        "GROSS_WRITTEN_PREMIUM",
        "TOTAL_PREMIUM",
    ]:
        if col in cleaned.columns:
            premium_source = col
            break
    if not premium_source or "CURRENCY" not in cleaned.columns:
        return pd.DataFrame()

    cleaned["CURRENCY"] = cleaned["CURRENCY"].apply(clean_currency)
    cleaned["PREMIUM_USD"] = pd.to_numeric(cleaned[premium_source], errors="coerce")
    cleaned = cleaned.dropna(
        subset=[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, "CURRENCY", "PREMIUM_USD"]
    )
    cleaned = cleaned[
        (cleaned["CURRENCY"].astype("string").str.strip() != "")
        & (cleaned["PREMIUM_USD"] > 0)
    ].copy()
    if cleaned.empty:
        return cleaned

    return (
        cleaned.groupby(["CURRENCY", PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN, PERIOD_LABEL_COLUMN], dropna=False, as_index=False)
        .agg(PREMIUM_USD=("PREMIUM_USD", "sum"))
        .sort_values([PERIOD_DATE_COLUMN, "PREMIUM_USD"], ascending=[True, False])
    )


def inspect_country_notebooks() -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for notebook_path in NOTEBOOKS_TO_INSPECT:
        path = Path(notebook_path)
        print_subheader(notebook_path)
        if not path.exists():
            print(f"Notebook not found: {notebook_path}")
            continue

        try:
            notebook = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"Could not read notebook {notebook_path}: {exc}")
            continue

        for cell_index, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            hits = [term for term in NOTEBOOK_SEARCH_TERMS if term in source]
            if not hits:
                continue

            suspicious_lines = []
            for line_no, line in enumerate(source.splitlines(), start=1):
                if any(term in line for term in NOTEBOOK_SEARCH_TERMS):
                    suspicious_lines.append((line_no, line.rstrip()))

            if suspicious_lines:
                finding = {
                    "notebook": notebook_path,
                    "cell": cell_index,
                    "hits": hits,
                    "lines": suspicious_lines,
                }
                findings.append(finding)
                print(f"Cell {cell_index}; hits: {', '.join(hits)}")
                for line_no, line in suspicious_lines[:30]:
                    print(f"  L{line_no}: {line[:220]}")
                if len(suspicious_lines) > 30:
                    print(f"  ... {len(suspicious_lines) - 30} more matching lines")

    if not findings:
        print("No suspicious notebook cells found for the requested search terms.")
    return findings


def print_reconciliation_summary(
    app_results: dict[str, Any],
    loaded: dict[str, pd.DataFrame],
    summaries: dict[str, dict[str, Any]],
    notebook_findings: list[dict[str, Any]],
) -> None:
    print_header("COUNTRY RECONCILIATION SUMMARY")
    country_total = app_results.get("country", math.nan)
    broker_total = app_results.get("broker", math.nan)
    placing_total = app_results.get("placing_basis", math.nan)
    currency_total = app_results.get("currency", math.nan)

    print(f"1. Country total using current app logic: {fmt_money(country_total)}")
    print(f"2. Broker total using current app logic: {fmt_money(broker_total)}")
    print(f"3. Placing basis total using current app logic: {fmt_money(placing_total)}")
    print(f"4. Currency total using current app logic: {fmt_money(currency_total)}")
    print(f"5. Difference between Country and Broker: {fmt_money(country_total - broker_total)}")

    cause, recommendation = infer_likely_cause(app_results, loaded, summaries, notebook_findings)
    print(f"6. Most likely cause: {cause}")
    print(f"7. Recommended fix: {recommendation}")


def infer_likely_cause(
    app_results: dict[str, Any],
    loaded: dict[str, pd.DataFrame],
    summaries: dict[str, dict[str, Any]],
    notebook_findings: list[dict[str, Any]],
) -> tuple[str, str]:
    country_total = app_results.get("country", math.nan)
    broker_total = app_results.get("broker", math.nan)
    period = app_results.get("comparison_period")

    country_df = loaded.get("AUTO_TREND_COUNTRY_PREMIUM_BY_PERIOD", pd.DataFrame())
    if not country_df.empty and period:
        cleaned = clean_accounting_period(country_df)
        if "GROSS_WRITTEN_PREMIUM" in cleaned.columns:
            values = pd.to_numeric(cleaned["GROSS_WRITTEN_PREMIUM"], errors="coerce")
            period_df = filter_period(cleaned, period)
            period_values = pd.to_numeric(period_df["GROSS_WRITTEN_PREMIUM"], errors="coerce")

            if "CURRENCY" in cleaned.columns:
                currency = period_df["CURRENCY"].astype("string").str.strip().str.upper()
                all_positive = safe_sum(period_values[period_values > 0])
                usd_positive = safe_sum(period_values[(currency == "USD") & (period_values > 0)])
                non_usd_positive = safe_sum(period_values[(currency != "USD") & (period_values > 0)])
                usd_filter_matches_country = is_close_amount(usd_positive, country_total)
                all_currencies_closer_to_broker = abs(all_positive - broker_total) < abs(country_total - broker_total)
                if usd_filter_matches_country and all_currencies_closer_to_broker and non_usd_positive > 0:
                    return (
                        "Country premium preparation filters AUTO_TREND_COUNTRY_PREMIUM_BY_PERIOD to CURRENCY == USD before summing. "
                        f"For the comparison period, non-USD positive premium is {fmt_money(non_usd_positive)}, which is excluded from the Country KPI.",
                        "Remove the USD-only filter in Country premium preparation, or rebuild the country aggregation so GROSS_WRITTEN_PREMIUM is already the same base-currency premium measure used by Broker, Placing Basis, and Currency.",
                    )

            country_col = detect_dimension_column(cleaned, ["ASSURED_COUNTRY", "COUNTRY"])
            if country_col:
                missing_mask = dimension_missing_mask(period_df[country_col])
                missing_positive = safe_sum(period_values[missing_mask & (period_values > 0)])
                if missing_positive > 0 and abs((country_total + missing_positive) - broker_total) < abs(country_total - broker_total):
                    return (
                        f"Rows with missing {country_col} appear to account for a material part of the gap.",
                        f"Fill missing {country_col} as Unknown before filtering and aggregation so missing-country premium remains in the Country page.",
                    )

    country_summary = summaries.get("AUTO_TREND_COUNTRY_PREMIUM_BY_PERIOD", {})
    broker_summary = summaries.get("AUTO_TREND_BROKER_PREMIUM_BY_PERIOD", {})
    if country_summary.get("latest_period") != broker_summary.get("latest_period"):
        return (
            "Country and Broker latest accounting periods are not aligned.",
            "Align the latest snapshot/accounting period selection across pages before comparing KPI totals.",
        )

    if any("USD" in finding.get("hits", []) for finding in notebook_findings):
        return (
            "Country EDA notebook contains USD-only experimental logic that may have been copied into the Streamlit page.",
            "Remove the USD-only Country filter unless the source dataset explicitly contains one row per country and currency and the page is intended to show USD currency only.",
        )

    return (
        "The script did not find a single dominant cause from the available checks. The remaining likely causes are dataset mismatch or pre-aggregation differences.",
        "Compare Country against a country aggregation rebuilt from the same base finance table and premium column used by Broker, Placing Basis, and Currency.",
    )


def clean_accounting_period(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(col).upper().strip() for col in cleaned.columns]
    if PERIOD_COLUMN not in cleaned.columns:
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
    cleaned.loc[cleaned[PERIOD_LABEL_COLUMN].isna(), PERIOD_LABEL_COLUMN] = cleaned.loc[
        cleaned[PERIOD_LABEL_COLUMN].isna(), PERIOD_STR_COLUMN
    ]
    return cleaned


def detect_premium_column(df: pd.DataFrame) -> str | None:
    for col in PREMIUM_PRIORITY:
        if col in df.columns:
            return col
    return None


def detect_dimension_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def period_min_max(df: pd.DataFrame) -> tuple[str, str]:
    if PERIOD_STR_COLUMN in df.columns:
        periods = df[PERIOD_STR_COLUMN].dropna().astype(str)
    elif PERIOD_COLUMN in df.columns:
        periods = df[PERIOD_COLUMN].dropna().astype(str)
    else:
        return "NO ACCOUNTING_PERIOD COLUMN", "NO ACCOUNTING_PERIOD COLUMN"

    if periods.empty:
        return "NO NON-NULL PERIODS", "NO NON-NULL PERIODS"
    return periods.min(), periods.max()


def latest_period_value(df: pd.DataFrame) -> str | None:
    if df.empty:
        return None
    if PERIOD_DATE_COLUMN in df.columns:
        valid = df[[PERIOD_STR_COLUMN, PERIOD_DATE_COLUMN]].dropna(subset=[PERIOD_STR_COLUMN])
        valid = valid.sort_values([PERIOD_DATE_COLUMN, PERIOD_STR_COLUMN])
        if not valid.empty:
            return str(valid.iloc[-1][PERIOD_STR_COLUMN])
    if PERIOD_STR_COLUMN in df.columns:
        periods = df[PERIOD_STR_COLUMN].dropna().astype(str)
        if not periods.empty:
            return periods.max()
    return None


def filter_period(df: pd.DataFrame, period: str | None) -> pd.DataFrame:
    if period is None or PERIOD_STR_COLUMN not in df.columns:
        return pd.DataFrame(columns=df.columns)
    return df[df[PERIOD_STR_COLUMN].astype("string") == str(period)].copy()


def period_total_table(df: pd.DataFrame, premium_col: str) -> pd.DataFrame:
    if PERIOD_STR_COLUMN not in df.columns:
        return pd.DataFrame({"message": ["No ACCOUNTING_PERIOD column found"]})

    working = df[[PERIOD_STR_COLUMN, premium_col]].copy()
    working[premium_col] = pd.to_numeric(working[premium_col], errors="coerce")
    working["POSITIVE_PREMIUM"] = working[premium_col].where(working[premium_col] > 0, 0)
    table = (
        working.groupby(PERIOD_STR_COLUMN, dropna=False)
        .agg(
            ROW_COUNT=(premium_col, "size"),
            TOTAL_PREMIUM_ALL_SIGNS=(premium_col, "sum"),
            TOTAL_POSITIVE_PREMIUM=("POSITIVE_PREMIUM", "sum"),
        )
        .reset_index()
        .sort_values(PERIOD_STR_COLUMN)
    )
    table["TOTAL_PREMIUM_ALL_SIGNS_FMT"] = table["TOTAL_PREMIUM_ALL_SIGNS"].apply(fmt_money)
    table["TOTAL_POSITIVE_PREMIUM_FMT"] = table["TOTAL_POSITIVE_PREMIUM"].apply(fmt_money)
    return table


def print_sign_distribution(df: pd.DataFrame, premium_col: str) -> None:
    values = pd.to_numeric(df[premium_col], errors="coerce")
    positive = values > 0
    zero = values == 0
    negative = values < 0
    print("Premium sign distribution:")
    print(f"  Positive rows: {int(positive.sum()):,}")
    print(f"  Zero rows: {int(zero.sum()):,}")
    print(f"  Negative rows: {int(negative.sum()):,}")
    print(f"  Null/non-numeric premium rows: {int(values.isna().sum()):,}")
    print(f"  Total positive premium: {fmt_money(safe_sum(values[positive]))}")
    print(f"  Total negative premium: {fmt_money(safe_sum(values[negative]))}")
    print(f"  Total premium including all signs: {fmt_money(safe_sum(values))}")


def print_dimension_null_diagnostics(
    df: pd.DataFrame,
    dimension_col: str,
    premium_col: str,
) -> None:
    working = df.copy()
    working[premium_col] = pd.to_numeric(working[premium_col], errors="coerce")
    missing = dimension_missing_mask(working[dimension_col])
    filled_dimension = working[dimension_col].where(~missing, "Unknown")

    print(f"Dimension column: {dimension_col}")
    print(f"Null/blank dimension rows: {int(missing.sum()):,}")
    print(f"Total premium including all rows: {fmt_money(safe_sum(working[premium_col]))}")
    print(
        f"Total premium after dropping null dimension values: "
        f"{fmt_money(safe_sum(working.loc[~missing, premium_col]))}"
    )
    filled_working = working.copy()
    filled_working[dimension_col] = filled_dimension
    print(
        f"Total premium after filling null dimension values as Unknown: "
        f"{fmt_money(safe_sum(filled_working[premium_col]))}"
    )
    print(
        f"Premium attached to null/blank dimension rows: "
        f"{fmt_money(safe_sum(working.loc[missing, premium_col]))}"
    )


def print_policy_ref_diagnostic(df: pd.DataFrame) -> None:
    if "POLICY_REF" in df.columns:
        unique_policy_refs = df["POLICY_REF"].dropna().astype(str).str.strip()
        unique_policy_refs = unique_policy_refs[unique_policy_refs != ""].nunique()
        print(f"Unique POLICY_REF count: {unique_policy_refs:,}")
    else:
        print("POLICY_REF does not exist; dataset is already aggregated or cannot be checked at policy level.")


def print_columns(df: pd.DataFrame) -> None:
    if df.empty:
        print("  []")
        return
    for col in df.columns:
        print(f"  - {col}")


def total_for_period(df: pd.DataFrame, premium_col: str, period: str | None) -> float:
    if df.empty or premium_col not in df.columns:
        return 0.0
    period_df = filter_period(df, period)
    if period_df.empty:
        return 0.0
    return safe_sum(pd.to_numeric(period_df[premium_col], errors="coerce"))


def most_common_latest_period(periods: Any) -> str | None:
    values = [str(period) for period in periods if period]
    if not values:
        return None
    return sorted(values)[-1]


def safe_sum(series: pd.Series) -> float:
    if series is None:
        return 0.0
    return float(pd.to_numeric(series, errors="coerce").sum(skipna=True))


def fmt_money(value: Any) -> str:
    try:
        numeric = float(value)
    except Exception:
        return "$nan"
    if math.isnan(numeric):
        return "$nan"
    return f"${numeric:,.2f}"


def dimension_missing_mask(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return series.isna() | text.isna() | (text == "") | text.str.upper().isin(
        {"NAN", "NONE", "NULL", "MISSING", "NOT AVAILABLE"}
    )


def missing_columns(df: pd.DataFrame, required_columns: list[str]) -> list[str]:
    return [col for col in required_columns if col not in df.columns]


def clean_currency(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip()
    if text == "" or text.upper() in {"NAN", "NONE", "NULL", "MISSING"}:
        return "Unknown"
    return text.upper()


def clean_placing_basis(value: Any) -> str:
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
    return text or "Unknown"


BROKER_RULES = [
    ("Others / Unknown", [r"^OTHERS?$", r"^UNKNOWN$", r"NOT AVAILABLE"]),
    ("Direct Non Bureau", [r"^DIRECT NON BUREAU$", r"DIRECT SCOR FRONTED BUSINESS"]),
    ("Guy Carpenter", [r"\bGUY CARPENTER\b"]),
    ("Aon", [r"\bAON\b", r"\bBENFIELD\b"]),
    ("Marsh", [r"\bMARSH\b", r"MARSH MCLENNAN", r"MARSH AND MCLENNAN", r"\bJLT\b", r"BOWRING MARSH"]),
    ("Willis Towers Watson", [r"\bWTW\b", r"\bWILLIS\b", r"WILLIS TOWER WATSON", r"WILLIS TOWERS WATSON", r"\bTOWERS WATSON\b"]),
    ("Gallagher", [r"\bGALLAGHER\b", r"\bGALLAGHERS\b", r"\bGALLAHER\b", r"\bAJG\b", r"AJ GALLAGHER", r"ARTHUR J GALLAGHER", r"ARTHUR GALLAGHER", r"\bCAPSICUM\b"]),
    ("Howden", [r"\bHOWDEN\b", r"\bTIGERRISK\b", r"TIGER RISK", r"\bHYPERION\b", r"\bHWI\b"]),
    ("Lockton", [r"\bLOCKTON\b"]),
    ("Miller", [r"^MILLER$", r"\bMILLER LONDON\b", r"MILLER INSURANCE SERVICES", r"MILLER EUROPE", r"MILLER INSURANCE HOLDINGS"]),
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


def standardise_broker_name(name: Any) -> str:
    cleaned_name = clean_broker_text(name)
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

    return fallback_broker_name(name)


def clean_broker_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().upper()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.replace("&", " AND ")
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fallback_broker_name(value: Any) -> str:
    if pd.isna(value):
        return "Others / Unknown"
    text = str(value).strip()
    if text == "":
        return "Others / Unknown"
    return re.sub(r"\s+", " ", text).strip().title()


def is_close_amount(left: float, right: float, tolerance_ratio: float = 0.001) -> bool:
    scale = max(abs(left), abs(right), 1.0)
    return abs(left - right) <= scale * tolerance_ratio


def print_header(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def print_subheader(title: str) -> None:
    print("\n" + "-" * 100)
    print(title)
    print("-" * 100)


if __name__ == "__main__":
    main()
