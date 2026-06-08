SELECT
    ACCOUNTING_PERIOD,
    CURRENCY,
    COALESCE(NULLIF(TRIM(RESERVING_SEGMENT), ''), 'Unknown') AS RESERVING_SEGMENT,

    SUM(GROSS_WRITTEN_PREMIUM_ITD_BC) AS TOTAL_PREMIUM,

    /* Gross Written ULR */
    SUM(
        CASE 
            WHEN GW_ULR IS NOT NULL 
            THEN GROSS_WRITTEN_PREMIUM_ITD_BC * GW_ULR
            ELSE 0
        END
    )
    /
    NULLIF(
        SUM(
            CASE 
                WHEN GW_ULR IS NOT NULL 
                THEN GROSS_WRITTEN_PREMIUM_ITD_BC
                ELSE 0
            END
        ),
        0
    ) AS WEIGHTED_GW_ULR,

    /* Gross Earned ULR */
    SUM(
        CASE 
            WHEN GE_ULR IS NOT NULL 
            THEN GROSS_WRITTEN_PREMIUM_ITD_BC * GE_ULR
            ELSE 0
        END
    )
    /
    NULLIF(
        SUM(
            CASE 
                WHEN GE_ULR IS NOT NULL 
                THEN GROSS_WRITTEN_PREMIUM_ITD_BC
                ELSE 0
            END
        ),
        0
    ) AS WEIGHTED_GE_ULR,

    /* Net Written ULR */
    SUM(
        CASE 
            WHEN NW_ULR IS NOT NULL 
            THEN GROSS_WRITTEN_PREMIUM_ITD_BC * NW_ULR
            ELSE 0
        END
    )
    /
    NULLIF(
        SUM(
            CASE 
                WHEN NW_ULR IS NOT NULL 
                THEN GROSS_WRITTEN_PREMIUM_ITD_BC
                ELSE 0
            END
        ),
        0
    ) AS WEIGHTED_NW_ULR,

    /* Net Earned ULR */
    SUM(
        CASE 
            WHEN NE_ULR IS NOT NULL 
            THEN GROSS_WRITTEN_PREMIUM_ITD_BC * NE_ULR
            ELSE 0
        END
    )
    /
    NULLIF(
        SUM(
            CASE 
                WHEN NE_ULR IS NOT NULL 
                THEN GROSS_WRITTEN_PREMIUM_ITD_BC
                ELSE 0
            END
        ),
        0
    ) AS WEIGHTED_NE_ULR,

    COUNT(*) AS ROW_COUNT,

    SUM(CASE WHEN GW_ULR IS NULL THEN 1 ELSE 0 END) AS NULL_GW_ULR_ROW_COUNT,
    SUM(CASE WHEN GE_ULR IS NULL THEN 1 ELSE 0 END) AS NULL_GE_ULR_ROW_COUNT,
    SUM(CASE WHEN NW_ULR IS NULL THEN 1 ELSE 0 END) AS NULL_NW_ULR_ROW_COUNT,
    SUM(CASE WHEN NE_ULR IS NULL THEN 1 ELSE 0 END) AS NULL_NE_ULR_ROW_COUNT

FROM "ACTUARIAL_ODS_DB"."COMPUTATION_DEV"."AUTOMATEDTRENDDETECTION_1_FINANCE_CURRENCY_WITH_LOSS_RATIOS"

WHERE
    ACCOUNTING_PERIOD IS NOT NULL
    AND CURRENCY IS NOT NULL
    AND GROSS_WRITTEN_PREMIUM_ITD_BC IS NOT NULL

GROUP BY
    ACCOUNTING_PERIOD,
    CURRENCY,
    COALESCE(NULLIF(TRIM(RESERVING_SEGMENT), ''), 'Unknown')

ORDER BY
    ACCOUNTING_PERIOD,
    CURRENCY,
    TOTAL_PREMIUM DESC;
