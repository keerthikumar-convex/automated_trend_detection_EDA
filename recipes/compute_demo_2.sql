WITH run_values AS (

    SELECT
        "processing_run_id",
        MAX("SNAPSHOT_DATE") AS "SNAPSHOT_DATE",
        "ENTITY",
        "RESERVING_SEGMENT",
        "UNDERWRITING_PERIOD",

        /* Gross Earned */
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'premium' AND LOWER(TRIM("EARNED_STATUS")) = 'earned' THEN "VALUE_USD" ELSE 0 END) AS "GEP",
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) IN ('ibner','ibnyr','sibner','gibner','incurred_claims','enid_loading') AND LOWER(TRIM("EARNED_STATUS")) = 'earned' AND LOWER(TRIM("CLAIM_SIZE")) IN ('at','ll','me') THEN "VALUE_USD" ELSE 0 END) AS "GE_ULTIMATE_CLAIMS",

        /* Net Earned */
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) = 'premium' AND LOWER(TRIM("EARNED_STATUS")) = 'earned' THEN "VALUE_USD" ELSE 0 END) AS "NEP",
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) IN ('ibner','ibnyr','sibner','gibner','incurred_claims','enid_loading') AND LOWER(TRIM("EARNED_STATUS")) = 'earned' AND LOWER(TRIM("CLAIM_SIZE")) IN ('at','ll','me') THEN "VALUE_USD" ELSE 0 END) AS "NE_ULTIMATE_CLAIMS",

        /* Validation counts */
        COUNT_IF(LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'premium' AND LOWER(TRIM("EARNED_STATUS")) = 'earned') AS "GEP_ROW_COUNT",
        COUNT_IF(LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) IN ('ibner','ibnyr','sibner','gibner','incurred_claims','enid_loading') AND LOWER(TRIM("EARNED_STATUS")) = 'earned' AND LOWER(TRIM("CLAIM_SIZE")) IN ('at','ll','me')) AS "GE_ULTIMATE_ROW_COUNT",
        COUNT_IF(LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) = 'premium' AND LOWER(TRIM("EARNED_STATUS")) = 'earned') AS "NEP_ROW_COUNT",
        COUNT_IF(LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) IN ('ibner','ibnyr','sibner','gibner','incurred_claims','enid_loading') AND LOWER(TRIM("EARNED_STATUS")) = 'earned' AND LOWER(TRIM("CLAIM_SIZE")) IN ('at','ll','me')) AS "NE_ULTIMATE_ROW_COUNT"

    FROM ACTUARIAL_ODS_DB.ODS_PROD.RECON_ADS_RESERVING_RESULTS_VERSIONED

    WHERE "processing_run_id" IN (
        1767955815771,  /* 2025 Q4: t */
        1775652534584,  /* 2026 Q1: t+1 */
        1783345265448   /* 2026 Q2: t+2 */
    )

      AND LOWER(TRIM("OBJECT")) IN ('premium','ibner','ibnyr','sibner','gibner','incurred_claims','enid_loading')
      AND LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg')
      AND LOWER(TRIM("EARNED_STATUS")) = 'earned'

    GROUP BY
        "processing_run_id",
        "ENTITY",
        "RESERVING_SEGMENT",
        "UNDERWRITING_PERIOD"
),

t_run AS (

    SELECT *
    FROM run_values
    WHERE "processing_run_id" = 1767955815771

),

t_plus_1_run AS (

    SELECT *
    FROM run_values
    WHERE "processing_run_id" = 1775652534584

),

t_plus_2_run AS (

    SELECT *
    FROM run_values
    WHERE "processing_run_id" = 1783345265448

),

paired_values AS (

    SELECT
        t_run."ENTITY",
        t_run."RESERVING_SEGMENT",
        t_run."UNDERWRITING_PERIOD",

        t_run."processing_run_id" AS "T_PROCESSING_RUN_ID",
        t_run."SNAPSHOT_DATE" AS "T_SNAPSHOT_DATE",
        t_plus_1_run."processing_run_id" AS "T_PLUS_1_PROCESSING_RUN_ID",
        t_plus_1_run."SNAPSHOT_DATE" AS "T_PLUS_1_SNAPSHOT_DATE",
        t_plus_2_run."processing_run_id" AS "T_PLUS_2_PROCESSING_RUN_ID",
        t_plus_2_run."SNAPSHOT_DATE" AS "T_PLUS_2_SNAPSHOT_DATE",

        /* Gross Earned values */
        t_run."GE_ULTIMATE_CLAIMS" AS "GE_ULTIMATE_CLAIMS_T",
        t_run."GEP" AS "GEP_T",
        t_plus_1_run."GE_ULTIMATE_CLAIMS" AS "GE_ULTIMATE_CLAIMS_T_PLUS_1",
        t_plus_1_run."GEP" AS "GEP_T_PLUS_1",
        t_plus_2_run."GE_ULTIMATE_CLAIMS" AS "GE_ULTIMATE_CLAIMS_T_PLUS_2",
        t_plus_2_run."GEP" AS "GEP_T_PLUS_2",

        /* Net Earned values */
        t_run."NE_ULTIMATE_CLAIMS" AS "NE_ULTIMATE_CLAIMS_T",
        t_run."NEP" AS "NEP_T",
        t_plus_1_run."NE_ULTIMATE_CLAIMS" AS "NE_ULTIMATE_CLAIMS_T_PLUS_1",
        t_plus_1_run."NEP" AS "NEP_T_PLUS_1",
        t_plus_2_run."NE_ULTIMATE_CLAIMS" AS "NE_ULTIMATE_CLAIMS_T_PLUS_2",
        t_plus_2_run."NEP" AS "NEP_T_PLUS_2",

        /* Validation counts */
        t_run."GEP_ROW_COUNT" AS "GEP_T_ROW_COUNT",
        t_run."GE_ULTIMATE_ROW_COUNT" AS "GE_ULTIMATE_T_ROW_COUNT",
        t_plus_1_run."GEP_ROW_COUNT" AS "GEP_T_PLUS_1_ROW_COUNT",
        t_plus_1_run."GE_ULTIMATE_ROW_COUNT" AS "GE_ULTIMATE_T_PLUS_1_ROW_COUNT",
        t_plus_2_run."GEP_ROW_COUNT" AS "GEP_T_PLUS_2_ROW_COUNT",
        t_plus_2_run."GE_ULTIMATE_ROW_COUNT" AS "GE_ULTIMATE_T_PLUS_2_ROW_COUNT",

        t_run."NEP_ROW_COUNT" AS "NEP_T_ROW_COUNT",
        t_run."NE_ULTIMATE_ROW_COUNT" AS "NE_ULTIMATE_T_ROW_COUNT",
        t_plus_1_run."NEP_ROW_COUNT" AS "NEP_T_PLUS_1_ROW_COUNT",
        t_plus_1_run."NE_ULTIMATE_ROW_COUNT" AS "NE_ULTIMATE_T_PLUS_1_ROW_COUNT",
        t_plus_2_run."NEP_ROW_COUNT" AS "NEP_T_PLUS_2_ROW_COUNT",
        t_plus_2_run."NE_ULTIMATE_ROW_COUNT" AS "NE_ULTIMATE_T_PLUS_2_ROW_COUNT"

    FROM t_run

    LEFT JOIN t_plus_1_run
        ON t_run."ENTITY" = t_plus_1_run."ENTITY"
       AND t_run."RESERVING_SEGMENT" = t_plus_1_run."RESERVING_SEGMENT"
       AND t_run."UNDERWRITING_PERIOD" = t_plus_1_run."UNDERWRITING_PERIOD"

    LEFT JOIN t_plus_2_run
        ON t_run."ENTITY" = t_plus_2_run."ENTITY"
       AND t_run."RESERVING_SEGMENT" = t_plus_2_run."RESERVING_SEGMENT"
       AND t_run."UNDERWRITING_PERIOD" = t_plus_2_run."UNDERWRITING_PERIOD"
),

calculated_ulrs AS (

    SELECT
        paired_values.*,

        "GE_ULTIMATE_CLAIMS_T" / NULLIF("GEP_T", 0) AS "GE_ULR_T",
        "GE_ULTIMATE_CLAIMS_T_PLUS_1" / NULLIF("GEP_T_PLUS_1", 0) AS "GE_ULR_T_PLUS_1",
        "GE_ULTIMATE_CLAIMS_T_PLUS_2" / NULLIF("GEP_T_PLUS_2", 0) AS "GE_ULR_T_PLUS_2",

        "NE_ULTIMATE_CLAIMS_T" / NULLIF("NEP_T", 0) AS "NE_ULR_T",
        "NE_ULTIMATE_CLAIMS_T_PLUS_1" / NULLIF("NEP_T_PLUS_1", 0) AS "NE_ULR_T_PLUS_1",
        "NE_ULTIMATE_CLAIMS_T_PLUS_2" / NULLIF("NEP_T_PLUS_2", 0) AS "NE_ULR_T_PLUS_2"

    FROM paired_values
)

SELECT
    "ENTITY",
    "RESERVING_SEGMENT",
    "UNDERWRITING_PERIOD",

    "T_PROCESSING_RUN_ID",
    "T_SNAPSHOT_DATE",
    "T_PLUS_1_PROCESSING_RUN_ID",
    "T_PLUS_1_SNAPSHOT_DATE",
    "T_PLUS_2_PROCESSING_RUN_ID",
    "T_PLUS_2_SNAPSHOT_DATE",

    /* Gross Earned */
    "GE_ULTIMATE_CLAIMS_T",
    "GEP_T",
    "GE_ULR_T",
    "GE_ULTIMATE_CLAIMS_T_PLUS_1",
    "GEP_T_PLUS_1",
    "GE_ULR_T_PLUS_1",
    "GE_ULTIMATE_CLAIMS_T_PLUS_2",
    "GEP_T_PLUS_2",
    "GE_ULR_T_PLUS_2",

    "GE_ULR_T" / NULLIF("GE_ULR_T_PLUS_1", 0) AS "GE_RESERVE_OVER_TIME_T_VS_T_PLUS_1",
    "GE_ULR_T" / NULLIF("GE_ULR_T_PLUS_2", 0) AS "GE_RESERVE_OVER_TIME_T_VS_T_PLUS_2",

    /* Net Earned */
    "NE_ULTIMATE_CLAIMS_T",
    "NEP_T",
    "NE_ULR_T",
    "NE_ULTIMATE_CLAIMS_T_PLUS_1",
    "NEP_T_PLUS_1",
    "NE_ULR_T_PLUS_1",
    "NE_ULTIMATE_CLAIMS_T_PLUS_2",
    "NEP_T_PLUS_2",
    "NE_ULR_T_PLUS_2",

    "NE_ULR_T" / NULLIF("NE_ULR_T_PLUS_1", 0) AS "NE_RESERVE_OVER_TIME_T_VS_T_PLUS_1",
    "NE_ULR_T" / NULLIF("NE_ULR_T_PLUS_2", 0) AS "NE_RESERVE_OVER_TIME_T_VS_T_PLUS_2",

    /* Validation counts */
    "GEP_T_ROW_COUNT",
    "GE_ULTIMATE_T_ROW_COUNT",
    "GEP_T_PLUS_1_ROW_COUNT",
    "GE_ULTIMATE_T_PLUS_1_ROW_COUNT",
    "GEP_T_PLUS_2_ROW_COUNT",
    "GE_ULTIMATE_T_PLUS_2_ROW_COUNT",

    "NEP_T_ROW_COUNT",
    "NE_ULTIMATE_T_ROW_COUNT",
    "NEP_T_PLUS_1_ROW_COUNT",
    "NE_ULTIMATE_T_PLUS_1_ROW_COUNT",
    "NEP_T_PLUS_2_ROW_COUNT",
    "NE_ULTIMATE_T_PLUS_2_ROW_COUNT"

FROM calculated_ulrs

ORDER BY
    "ENTITY",
    "RESERVING_SEGMENT",
    "UNDERWRITING_PERIOD";