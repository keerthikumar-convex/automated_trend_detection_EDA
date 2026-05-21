WITH riskcode_clean AS (

    SELECT *
    FROM (

        SELECT
            r.*,

            ROW_NUMBER() OVER (
                PARTITION BY
                    POLICY_LINE_REF,
                    "Final_risk_code"
                ORDER BY
                    processing_run_id DESC
            ) AS RN

        FROM "ACTUARIAL_ODS_DB"."COMPUTATION_DEV"."AUTOMATEDTRENDDETECTION_1_RISKCODE_MAPPING" r

    )

    WHERE RN = 1
),

finance_clean AS (

    SELECT *
    FROM "ACTUARIAL_ODS_DB"."COMPUTATION_DEV"."AUTOMATEDTRENDDETECTION_1_FINANCE_CONTRACT_FULL_ATTRIBUTES_FILTERED_LATEST_SNAPSHOT_LATEST_ACC_PRD"

    WHERE GROSS_WRITTEN_PREMIUM_ITD_BC <> 0
)

SELECT
    f.*,

    r."Final_risk_code",
    r.PCT,

    f.GROSS_WRITTEN_PREMIUM_ITD_BC * r.PCT
        AS GROSS_WRITTEN_PREMIUM_ITD_BC_WEIGHTED

FROM finance_clean f

LEFT JOIN riskcode_clean r
    ON f.POLICY_REF = r.POLICY_LINE_REF;