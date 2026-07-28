WITH run_values AS (

    SELECT
        "processing_run_id",
        MAX("SNAPSHOT_DATE") AS "SNAPSHOT_DATE",
        "ENTITY",
        "RESERVING_SEGMENT",
        "UNDERWRITING_PERIOD",

        /* Gross Written total IBNR */
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'total_ibnr' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned') THEN "VALUE_USD" ELSE 0 END) AS "GW_TOTAL_IBNR",

        /* Gross Written cumulative paid claims */
        SUM(CASE WHEN LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'paid_claims' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned') THEN "VALUE_USD" ELSE 0 END) AS "GW_PAID_CLAIMS",

        /* Validation counts */
        COUNT_IF(LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'total_ibnr' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned')) AS "GW_TOTAL_IBNR_ROW_COUNT",
        COUNT_IF(LOWER(TRIM("RI_TYPE")) = 'gross' AND LOWER(TRIM("OBJECT")) = 'paid_claims' AND LOWER(TRIM("EARNED_STATUS")) IN ('earned','unearned')) AS "GW_PAID_CLAIMS_ROW_COUNT"

    FROM ACTUARIAL_ODS_DB.ODS_PROD.RECON_ADS_RESERVING_RESULTS_VERSIONED

    WHERE "processing_run_id" IN (
        1783345265448,  /* 2026 Q2: t */
        1767955815771   /* 2025 Q4: t-1 */
    )

      AND LOWER(TRIM("RI_TYPE")) = 'gross'
      AND LOWER(TRIM("OBJECT")) IN ('total_ibnr','paid_claims')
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

    /* Reserve at t */
    current_run."GW_TOTAL_IBNR" AS "GW_TOTAL_IBNR_T",

    /* Cumulative paid claims at t and t-1 */
    current_run."GW_PAID_CLAIMS" AS "GW_PAID_CLAIMS_T",
    previous_run."GW_PAID_CLAIMS" AS "GW_PAID_CLAIMS_T_MINUS_1",

    /* Paid claims movement */
    current_run."GW_PAID_CLAIMS"
        - previous_run."GW_PAID_CLAIMS"
        AS "GW_PAID_CLAIMS_MOVEMENT",

    /* Survival ratio */
    current_run."GW_TOTAL_IBNR"
        / NULLIF(
            current_run."GW_PAID_CLAIMS"
            - previous_run."GW_PAID_CLAIMS",
            0
        )
        AS "GW_SURVIVAL_RATIO",

    /* Validation counts */
    current_run."GW_TOTAL_IBNR_ROW_COUNT" AS "CURRENT_TOTAL_IBNR_ROW_COUNT",
    current_run."GW_PAID_CLAIMS_ROW_COUNT" AS "CURRENT_PAID_CLAIMS_ROW_COUNT",
    previous_run."GW_PAID_CLAIMS_ROW_COUNT" AS "PREVIOUS_PAID_CLAIMS_ROW_COUNT"

FROM current_run

LEFT JOIN previous_run
    ON current_run."ENTITY" = previous_run."ENTITY"
   AND current_run."RESERVING_SEGMENT" = previous_run."RESERVING_SEGMENT"
   AND current_run."UNDERWRITING_PERIOD" = previous_run."UNDERWRITING_PERIOD"

ORDER BY
    current_run."ENTITY",
    current_run."RESERVING_SEGMENT",
    current_run."UNDERWRITING_PERIOD";