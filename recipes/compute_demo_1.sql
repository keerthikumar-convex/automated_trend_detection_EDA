WITH run_values AS (

    SELECT
        "processing_run_id",
        MAX("SNAPSHOT_DATE") AS "SNAPSHOT_DATE",
        "ENTITY",
        "RESERVING_SEGMENT",
        "UNDERWRITING_PERIOD",

        /* Gross Written: gross, earned + unearned */
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'incurred_claims' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned') THEN "VALUE_USD" ELSE 0 END) AS "GW_INCURRED_CLAIMS",
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'total_ibnr' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned') THEN "VALUE_USD" ELSE 0 END) AS "GW_TOTAL_IBNR",

        /* Gross Earned: gross, earned only */
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'incurred_claims' AND LOWER(TRIM("EARNED_STATUS")) = 'earned' THEN "VALUE_USD" ELSE 0 END) AS "GE_INCURRED_CLAIMS",
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'total_ibnr' AND LOWER(TRIM("EARNED_STATUS")) = 'earned' THEN "VALUE_USD" ELSE 0 END) AS "GE_TOTAL_IBNR",

        /* Net Written: gross + ceded, earned + unearned */
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) = 'incurred_claims' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned') THEN "VALUE_USD" ELSE 0 END) AS "NW_INCURRED_CLAIMS",
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) = 'total_ibnr' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned') THEN "VALUE_USD" ELSE 0 END) AS "NW_TOTAL_IBNR",

        /* Net Earned: gross + ceded, earned only */
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) = 'incurred_claims' AND LOWER(TRIM("EARNED_STATUS")) = 'earned' THEN "VALUE_USD" ELSE 0 END) AS "NE_INCURRED_CLAIMS",
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) = 'total_ibnr' AND LOWER(TRIM("EARNED_STATUS")) = 'earned' THEN "VALUE_USD" ELSE 0 END) AS "NE_TOTAL_IBNR",

        /* Gross Written validation counts */
        COUNT_IF(LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'incurred_claims' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned')) AS "GW_INCURRED_CLAIMS_ROW_COUNT",
        COUNT_IF(LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'total_ibnr' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned')) AS "GW_TOTAL_IBNR_ROW_COUNT",

        /* Gross Earned validation counts */
        COUNT_IF(LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'incurred_claims' AND LOWER(TRIM("EARNED_STATUS")) = 'earned') AS "GE_INCURRED_CLAIMS_ROW_COUNT",
        COUNT_IF(LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'total_ibnr' AND LOWER(TRIM("EARNED_STATUS")) = 'earned') AS "GE_TOTAL_IBNR_ROW_COUNT",

        /* Net Written validation counts */
        COUNT_IF(LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) = 'incurred_claims' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned')) AS "NW_INCURRED_CLAIMS_ROW_COUNT",
        COUNT_IF(LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) = 'total_ibnr' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned')) AS "NW_TOTAL_IBNR_ROW_COUNT",

        /* Net Earned validation counts */
        COUNT_IF(LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) = 'incurred_claims' AND LOWER(TRIM("EARNED_STATUS")) = 'earned') AS "NE_INCURRED_CLAIMS_ROW_COUNT",
        COUNT_IF(LOWER(TRIM("RI_TYPE")) IN ('gross','ceded_qs','ceded_waqs','ceded_fac','ceded_xol','ceded_xol_agg') AND LOWER(TRIM("OBJECT")) = 'total_ibnr' AND LOWER(TRIM("EARNED_STATUS")) = 'earned') AS "NE_TOTAL_IBNR_ROW_COUNT"

    FROM ACTUARIAL_ODS_DB.ODS_PROD.RECON_ADS_RESERVING_RESULTS_VERSIONED

    WHERE "processing_run_id" IN (
        1783345265448,  /* 2026 Q2: t */
        1767955815771   /* 2025 Q4: t-1 */
    )

      AND LOWER(TRIM("OBJECT")) IN ('incurred_claims','total_ibnr')

      AND LOWER(TRIM("RI_TYPE")) IN (
          'gross',
          'ceded_qs',
          'ceded_waqs',
          'ceded_fac',
          'ceded_xol',
          'ceded_xol_agg'
      )

      AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned')

    GROUP BY
        "processing_run_id",
        "ENTITY",
        "RESERVING_SEGMENT",
        "UNDERWRITING_PERIOD"
),

current_run AS (

    SELECT *
    FROM run_values
    WHERE "processing_run_id" = 1783345265448

),

previous_run AS (

    SELECT *
    FROM run_values
    WHERE "processing_run_id" = 1767955815771

)

SELECT
    current_run."ENTITY",
    current_run."RESERVING_SEGMENT",
    current_run."UNDERWRITING_PERIOD",

    current_run."processing_run_id" AS "CURRENT_PROCESSING_RUN_ID",
    current_run."SNAPSHOT_DATE" AS "CURRENT_SNAPSHOT_DATE",
    previous_run."processing_run_id" AS "PREVIOUS_PROCESSING_RUN_ID",
    previous_run."SNAPSHOT_DATE" AS "PREVIOUS_SNAPSHOT_DATE",

    /* =========================================================
       GROSS WRITTEN
       ========================================================= */

    current_run."GW_INCURRED_CLAIMS" AS "GW_INCURRED_CLAIMS_T",
    previous_run."GW_INCURRED_CLAIMS" AS "GW_INCURRED_CLAIMS_T_MINUS_1",
    previous_run."GW_TOTAL_IBNR" AS "GW_TOTAL_IBNR_T_MINUS_1",

    current_run."GW_INCURRED_CLAIMS" - previous_run."GW_INCURRED_CLAIMS" AS "GW_INCURRED_CLAIMS_MOVEMENT",

    (current_run."GW_INCURRED_CLAIMS" - previous_run."GW_INCURRED_CLAIMS")
        / NULLIF(previous_run."GW_TOTAL_IBNR", 0) AS "GW_IBNR_BURN_RATE",

    100 * (current_run."GW_INCURRED_CLAIMS" - previous_run."GW_INCURRED_CLAIMS")
        / NULLIF(previous_run."GW_TOTAL_IBNR", 0) AS "GW_IBNR_BURN_RATE_PCT",

    /* =========================================================
       GROSS EARNED
       ========================================================= */

    current_run."GE_INCURRED_CLAIMS" AS "GE_INCURRED_CLAIMS_T",
    previous_run."GE_INCURRED_CLAIMS" AS "GE_INCURRED_CLAIMS_T_MINUS_1",
    previous_run."GE_TOTAL_IBNR" AS "GE_TOTAL_IBNR_T_MINUS_1",

    current_run."GE_INCURRED_CLAIMS" - previous_run."GE_INCURRED_CLAIMS" AS "GE_INCURRED_CLAIMS_MOVEMENT",

    (current_run."GE_INCURRED_CLAIMS" - previous_run."GE_INCURRED_CLAIMS")
        / NULLIF(previous_run."GE_TOTAL_IBNR", 0) AS "GE_IBNR_BURN_RATE",

    100 * (current_run."GE_INCURRED_CLAIMS" - previous_run."GE_INCURRED_CLAIMS")
        / NULLIF(previous_run."GE_TOTAL_IBNR", 0) AS "GE_IBNR_BURN_RATE_PCT",

    /* =========================================================
       NET WRITTEN
       ========================================================= */

    current_run."NW_INCURRED_CLAIMS" AS "NW_INCURRED_CLAIMS_T",
    previous_run."NW_INCURRED_CLAIMS" AS "NW_INCURRED_CLAIMS_T_MINUS_1",
    previous_run."NW_TOTAL_IBNR" AS "NW_TOTAL_IBNR_T_MINUS_1",

    current_run."NW_INCURRED_CLAIMS" - previous_run."NW_INCURRED_CLAIMS" AS "NW_INCURRED_CLAIMS_MOVEMENT",

    (current_run."NW_INCURRED_CLAIMS" - previous_run."NW_INCURRED_CLAIMS")
        / NULLIF(previous_run."NW_TOTAL_IBNR", 0) AS "NW_IBNR_BURN_RATE",

    100 * (current_run."NW_INCURRED_CLAIMS" - previous_run."NW_INCURRED_CLAIMS")
        / NULLIF(previous_run."NW_TOTAL_IBNR", 0) AS "NW_IBNR_BURN_RATE_PCT",

    /* =========================================================
       NET EARNED
       ========================================================= */

    current_run."NE_INCURRED_CLAIMS" AS "NE_INCURRED_CLAIMS_T",
    previous_run."NE_INCURRED_CLAIMS" AS "NE_INCURRED_CLAIMS_T_MINUS_1",
    previous_run."NE_TOTAL_IBNR" AS "NE_TOTAL_IBNR_T_MINUS_1",

    current_run."NE_INCURRED_CLAIMS" - previous_run."NE_INCURRED_CLAIMS" AS "NE_INCURRED_CLAIMS_MOVEMENT",

    (current_run."NE_INCURRED_CLAIMS" - previous_run."NE_INCURRED_CLAIMS")
        / NULLIF(previous_run."NE_TOTAL_IBNR", 0) AS "NE_IBNR_BURN_RATE",

    100 * (current_run."NE_INCURRED_CLAIMS" - previous_run."NE_INCURRED_CLAIMS")
        / NULLIF(previous_run."NE_TOTAL_IBNR", 0) AS "NE_IBNR_BURN_RATE_PCT",

    /* =========================================================
       VALIDATION COUNTS
       ========================================================= */

    current_run."GW_INCURRED_CLAIMS_ROW_COUNT" AS "GW_CURRENT_INCURRED_ROW_COUNT",
    previous_run."GW_INCURRED_CLAIMS_ROW_COUNT" AS "GW_PREVIOUS_INCURRED_ROW_COUNT",
    previous_run."GW_TOTAL_IBNR_ROW_COUNT" AS "GW_PREVIOUS_TOTAL_IBNR_ROW_COUNT",

    current_run."GE_INCURRED_CLAIMS_ROW_COUNT" AS "GE_CURRENT_INCURRED_ROW_COUNT",
    previous_run."GE_INCURRED_CLAIMS_ROW_COUNT" AS "GE_PREVIOUS_INCURRED_ROW_COUNT",
    previous_run."GE_TOTAL_IBNR_ROW_COUNT" AS "GE_PREVIOUS_TOTAL_IBNR_ROW_COUNT",

    current_run."NW_INCURRED_CLAIMS_ROW_COUNT" AS "NW_CURRENT_INCURRED_ROW_COUNT",
    previous_run."NW_INCURRED_CLAIMS_ROW_COUNT" AS "NW_PREVIOUS_INCURRED_ROW_COUNT",
    previous_run."NW_TOTAL_IBNR_ROW_COUNT" AS "NW_PREVIOUS_TOTAL_IBNR_ROW_COUNT",

    current_run."NE_INCURRED_CLAIMS_ROW_COUNT" AS "NE_CURRENT_INCURRED_ROW_COUNT",
    previous_run."NE_INCURRED_CLAIMS_ROW_COUNT" AS "NE_PREVIOUS_INCURRED_ROW_COUNT",
    previous_run."NE_TOTAL_IBNR_ROW_COUNT" AS "NE_PREVIOUS_TOTAL_IBNR_ROW_COUNT"

FROM current_run

LEFT JOIN previous_run
    ON current_run."ENTITY" = previous_run."ENTITY"
   AND current_run."RESERVING_SEGMENT" = previous_run."RESERVING_SEGMENT"
   AND current_run."UNDERWRITING_PERIOD" = previous_run."UNDERWRITING_PERIOD"

ORDER BY
    current_run."ENTITY",
    current_run."RESERVING_SEGMENT",
    current_run."UNDERWRITING_PERIOD";