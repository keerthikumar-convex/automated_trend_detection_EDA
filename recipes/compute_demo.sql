WITH run_values AS (

    SELECT
        "processing_run_id",
        MAX("SNAPSHOT_DATE") AS "SNAPSHOT_DATE",
        "ENTITY",
        "RESERVING_SEGMENT",
        "UNDERWRITING_PERIOD",

        /* Gross Written cumulative incurred claims */
        SUM(
            CASE
                WHEN "OBJECT" = 'incurred_claims'
                THEN "VALUE_USD"
                ELSE 0
            END
        ) AS "GW_INCURRED_CLAIMS",

        /* Gross Written total IBNR */
        SUM(
            CASE
                WHEN "OBJECT" = 'total_IBNR'
                THEN "VALUE_USD"
                ELSE 0
            END
        ) AS "GW_TOTAL_IBNR"

    FROM ACTUARIAL_ODS_DB.ODS_PROD.RECON_ADS_RESERVING_RESULTS_VERSIONED

    WHERE "processing_run_id" IN (
        1783341546392,  /* 2026 Q2: t */
        1767952896526   /* 2025 Q4: t-1 */
    )

      /* Gross Written basis */
      AND "RI_TYPE" = 'gross'
      AND "EARNED_STATUS" IN ('earned', 'unearned')

      /* Only the objects needed for this KPI */
      AND "OBJECT" IN (
          'incurred_claims',
          'total_IBNR'
      )

      /* Keep the same claim-size scope used in the reserving analysis */
      AND "CLAIM_SIZE" IN ('AT', 'LL', 'ME')

    GROUP BY
        "processing_run_id",
        "ENTITY",
        "RESERVING_SEGMENT",
        "UNDERWRITING_PERIOD"
),


current_run AS (

    SELECT
        *
    FROM run_values
    WHERE "processing_run_id" = 1783341546392
),


previous_run AS (

    SELECT
        *
    FROM run_values
    WHERE "processing_run_id" = 1767952896526
)


SELECT
    current_run."ENTITY",
    current_run."RESERVING_SEGMENT",
    current_run."UNDERWRITING_PERIOD",

    /* Run information */
    current_run."processing_run_id"
        AS "CURRENT_PROCESSING_RUN_ID",

    current_run."SNAPSHOT_DATE"
        AS "CURRENT_SNAPSHOT_DATE",

    previous_run."processing_run_id"
        AS "PREVIOUS_PROCESSING_RUN_ID",

    previous_run."SNAPSHOT_DATE"
        AS "PREVIOUS_SNAPSHOT_DATE",

    /* Values used in the calculation */
    current_run."GW_INCURRED_CLAIMS"
        AS "GW_INCURRED_CLAIMS_T",

    previous_run."GW_INCURRED_CLAIMS"
        AS "GW_INCURRED_CLAIMS_T_MINUS_1",

    previous_run."GW_TOTAL_IBNR"
        AS "GW_TOTAL_IBNR_T_MINUS_1",

    /* Change in cumulative incurred claims */
    current_run."GW_INCURRED_CLAIMS"
        - previous_run."GW_INCURRED_CLAIMS"
        AS "GW_INCURRED_CLAIMS_MOVEMENT",

    /* IBNR burn rate */
    (
        current_run."GW_INCURRED_CLAIMS"
        - previous_run."GW_INCURRED_CLAIMS"
    )
    / NULLIF(previous_run."GW_TOTAL_IBNR", 0)
        AS "GW_IBNR_BURN_RATE"

FROM current_run

LEFT JOIN previous_run
    ON current_run."ENTITY" = previous_run."ENTITY"
   AND current_run."RESERVING_SEGMENT"
       = previous_run."RESERVING_SEGMENT"
   AND current_run."UNDERWRITING_PERIOD"
       = previous_run."UNDERWRITING_PERIOD"

ORDER BY
    current_run."ENTITY",
    current_run."RESERVING_SEGMENT",
    current_run."UNDERWRITING_PERIOD";