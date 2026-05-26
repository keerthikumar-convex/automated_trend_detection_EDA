CREATE OR REPLACE TABLE "ACTUARIAL_ODS_DB"."COMPUTATION_DEV"."AUTOMATEDTRENDDETECTION_1_FINANCE_WITH_LOSS_RATIOS" AS

WITH finance_base AS (
    SELECT
        f.*,

        /* Extract entity from reserving_mapping:
           Example: CIL_Prop Ins US D&F -> CIL
                    CRL_Prop Re Int Cat XL -> CRL
        */
        SPLIT_PART(f.RESERVING_MAPPING, '_', 1) AS ENTITY_FOR_JOIN

    FROM "ACTUARIAL_ODS_DB"."COMPUTATION_DEV"."AUTOMATEDTRENDDETECTION_1_FINANCE_CONTRACT_FULL_ATTRIBUTES_FILTERED_LATEST_SNAPSHOT_LATEST_ACC_PRD" f
),

loss_ratio_clean AS (
    SELECT
        ENTITY,
        RESERVING_SEGMENT,
        UNDERWRITING_PERIOD,

        "GW ULR" AS GW_ULR,
        "GE ULR" AS GE_ULR,
        "NW ULR" AS NW_ULR,
        "NE ULR" AS NE_ULR

    FROM "ACTUARIAL_ODS_DB"."COMPUTATION_DEV"."AUTOMATEDTRENDDETECTION_1_RECON_ADS_RESERVING_RESULTS_LOSSRATIOS"

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY
            ENTITY,
            RESERVING_SEGMENT,
            UNDERWRITING_PERIOD
        ORDER BY
            CASE
                WHEN "GW ULR" IS NOT NULL
                  OR "GE ULR" IS NOT NULL
                  OR "NW ULR" IS NOT NULL
                  OR "NE ULR" IS NOT NULL
                THEN 1
                ELSE 2
            END
    ) = 1
)

SELECT
    f.*,

    lr.GW_ULR,
    lr.GE_ULR,
    lr.NW_ULR,
    lr.NE_ULR

FROM finance_base f

LEFT JOIN loss_ratio_clean lr
    ON f.ENTITY_FOR_JOIN = lr.ENTITY
    AND f.RESERVING_SEGMENT = lr.RESERVING_SEGMENT
    AND f.YOA = lr.UNDERWRITING_PERIOD;