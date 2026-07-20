WITH base_calc AS (

    SELECT
        entity,
        reserving_segment,
        underwriting_period,

        /* =========================================================
           EXISTING PREMIUM CALCULATIONS
           ========================================================= */

        /* Gross written premium: earned + unearned gross premium */
        SUM(CASE
            WHEN ri_type = 'gross'
             AND object = 'premium'
             AND earned_status IN ('earned', 'unearned')
            THEN value_usd
            ELSE 0
        END) AS "GWP",

        /* Gross earned premium: earned gross premium only */
        SUM(CASE
            WHEN ri_type = 'gross'
             AND object = 'premium'
             AND earned_status = 'earned'
            THEN value_usd
            ELSE 0
        END) AS "GEP",

        /* Net written premium: gross + ceded, earned + unearned */
        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object = 'premium'
             AND earned_status IN ('earned', 'unearned')
            THEN value_usd
            ELSE 0
        END) AS "NWP",

        /* Net earned premium: gross + ceded, earned only */
        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object = 'premium'
             AND earned_status = 'earned'
            THEN value_usd
            ELSE 0
        END) AS "NEP",


        /* =========================================================
           EXISTING ULTIMATE CLAIMS CALCULATIONS

           These remain unchanged and are used as the denominator.
           SPECIFIC_IBNR_FLAG is not applied to Ultimate Claims.
           ========================================================= */

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN (
                'IBNER',
                'IBNYR',
                'SIBNER',
                'GIBNER',
                'incurred_claims',
                'ENID_loading'
            )
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "GW Ult",

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN (
                'IBNER',
                'IBNYR',
                'SIBNER',
                'GIBNER',
                'incurred_claims',
                'ENID_loading'
            )
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "GE Ult",

        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object IN (
                'IBNER',
                'IBNYR',
                'SIBNER',
                'GIBNER',
                'incurred_claims',
                'ENID_loading'
            )
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "NW Ult",

        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object IN (
                'IBNER',
                'IBNYR',
                'SIBNER',
                'GIBNER',
                'incurred_claims',
                'ENID_loading'
            )
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "NE Ult",


        /* =========================================================
           IBNER + IBNYR

           Keep the original object names in the output.

           Business interpretation:
           Normal / non-specific IBNR.

           Filter:
           SPECIFIC_IBNR_FLAG = 0.
           ========================================================= */

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('IBNER', 'IBNYR')
             AND specific_ibnr_flag = 0
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "GW IBNER + IBNYR",

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('IBNER', 'IBNYR')
             AND specific_ibnr_flag = 0
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "GE IBNER + IBNYR",

        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object IN ('IBNER', 'IBNYR')
             AND specific_ibnr_flag = 0
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "NW IBNER + IBNYR",

        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object IN ('IBNER', 'IBNYR')
             AND specific_ibnr_flag = 0
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "NE IBNER + IBNYR",


        /* =========================================================
           SIBNER + GIBNER: NON-MAJOR COMPONENT

           Keep both original object names in the output.

           Filter:
           SPECIFIC_IBNR_FLAG = 1
           CLAIM_SIZE = AT or LL.
           ========================================================= */

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL')
            THEN value_usd
            ELSE 0
        END) AS "GW SIBNER + GIBNER Non-ME",

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL')
            THEN value_usd
            ELSE 0
        END) AS "GE SIBNER + GIBNER Non-ME",

        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL')
            THEN value_usd
            ELSE 0
        END) AS "NW SIBNER + GIBNER Non-ME",

        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL')
            THEN value_usd
            ELSE 0
        END) AS "NE SIBNER + GIBNER Non-ME",


        /* =========================================================
           SIBNER + GIBNER: MAJOR EVENT COMPONENT

           Major Event remains separate.

           Filter:
           SPECIFIC_IBNR_FLAG = 1
           CLAIM_SIZE = ME.
           ========================================================= */

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status IN ('earned', 'unearned')
             AND claim_size = 'ME'
            THEN value_usd
            ELSE 0
        END) AS "GW SIBNER + GIBNER ME",

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status = 'earned'
             AND claim_size = 'ME'
            THEN value_usd
            ELSE 0
        END) AS "GE SIBNER + GIBNER ME",

        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status IN ('earned', 'unearned')
             AND claim_size = 'ME'
            THEN value_usd
            ELSE 0
        END) AS "NW SIBNER + GIBNER ME",

        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status = 'earned'
             AND claim_size = 'ME'
            THEN value_usd
            ELSE 0
        END) AS "NE SIBNER + GIBNER ME",


        /* =========================================================
           SIBNER + GIBNER: TOTAL

           This is the total specific IBNR.

           It includes:
           - Non-major rows: AT and LL
           - Major Event rows: ME

           Each row is included once.
           ========================================================= */

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "GW SIBNER + GIBNER Total",

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "GE SIBNER + GIBNER Total",

        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "NW SIBNER + GIBNER Total",

        SUM(CASE
            WHEN ri_type IN (
                'gross',
                'ceded_QS',
                'ceded_WAQS',
                'ceded_FAC',
                'ceded_XoL',
                'ceded_XoL_Agg'
            )
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "NE SIBNER + GIBNER Total"

    FROM ${tbl:RECON_ADS_RESERVING_RESULTS_VERSIONED_FULL}

    GROUP BY
        entity,
        reserving_segment,
        underwriting_period
)


SELECT
    entity,
    reserving_segment,
    underwriting_period,

    /* Premium */
    "GWP",
    "GEP",
    "NWP",
    "NEP",

    /* Ultimate Claims */
    "GW Ult",
    "GE Ult",
    "NW Ult",
    "NE Ult",

    /* Ultimate Loss Ratios */
    "GW Ult" / NULLIF("GWP", 0) AS "GW ULR",
    "GE Ult" / NULLIF("GEP", 0) AS "GE ULR",
    "NW Ult" / NULLIF("NWP", 0) AS "NW ULR",
    "NE Ult" / NULLIF("NEP", 0) AS "NE ULR",

    /* IBNER + IBNYR amounts */
    "GW IBNER + IBNYR",
    "GE IBNER + IBNYR",
    "NW IBNER + IBNYR",
    "NE IBNER + IBNYR",

    /* SIBNER + GIBNER non-major amounts */
    "GW SIBNER + GIBNER Non-ME",
    "GE SIBNER + GIBNER Non-ME",
    "NW SIBNER + GIBNER Non-ME",
    "NE SIBNER + GIBNER Non-ME",

    /* SIBNER + GIBNER Major Event amounts */
    "GW SIBNER + GIBNER ME",
    "GE SIBNER + GIBNER ME",
    "NW SIBNER + GIBNER ME",
    "NE SIBNER + GIBNER ME",

    /* SIBNER + GIBNER total amounts */
    "GW SIBNER + GIBNER Total",
    "GE SIBNER + GIBNER Total",
    "NW SIBNER + GIBNER Total",
    "NE SIBNER + GIBNER Total",

    /* IBNER + IBNYR % Ultimate */
    "GW IBNER + IBNYR" / NULLIF("GW Ult", 0)
        AS "GW IBNER + IBNYR % Ult",

    "GE IBNER + IBNYR" / NULLIF("GE Ult", 0)
        AS "GE IBNER + IBNYR % Ult",

    "NW IBNER + IBNYR" / NULLIF("NW Ult", 0)
        AS "NW IBNER + IBNYR % Ult",

    "NE IBNER + IBNYR" / NULLIF("NE Ult", 0)
        AS "NE IBNER + IBNYR % Ult",

    /* SIBNER + GIBNER non-major % Ultimate */
    "GW SIBNER + GIBNER Non-ME" / NULLIF("GW Ult", 0)
        AS "GW SIBNER + GIBNER Non-ME % Ult",

    "GE SIBNER + GIBNER Non-ME" / NULLIF("GE Ult", 0)
        AS "GE SIBNER + GIBNER Non-ME % Ult",

    "NW SIBNER + GIBNER Non-ME" / NULLIF("NW Ult", 0)
        AS "NW SIBNER + GIBNER Non-ME % Ult",

    "NE SIBNER + GIBNER Non-ME" / NULLIF("NE Ult", 0)
        AS "NE SIBNER + GIBNER Non-ME % Ult",

    /* SIBNER + GIBNER Major Event % Ultimate */
    "GW SIBNER + GIBNER ME" / NULLIF("GW Ult", 0)
        AS "GW SIBNER + GIBNER ME % Ult",

    "GE SIBNER + GIBNER ME" / NULLIF("GE Ult", 0)
        AS "GE SIBNER + GIBNER ME % Ult",

    "NW SIBNER + GIBNER ME" / NULLIF("NW Ult", 0)
        AS "NW SIBNER + GIBNER ME % Ult",

    "NE SIBNER + GIBNER ME" / NULLIF("NE Ult", 0)
        AS "NE SIBNER + GIBNER ME % Ult",

    /* SIBNER + GIBNER total % Ultimate */
    "GW SIBNER + GIBNER Total" / NULLIF("GW Ult", 0)
        AS "GW SIBNER + GIBNER Total % Ult",

    "GE SIBNER + GIBNER Total" / NULLIF("GE Ult", 0)
        AS "GE SIBNER + GIBNER Total % Ult",

    "NW SIBNER + GIBNER Total" / NULLIF("NW Ult", 0)
        AS "NW SIBNER + GIBNER Total % Ult",

    "NE SIBNER + GIBNER Total" / NULLIF("NE Ult", 0)
        AS "NE SIBNER + GIBNER Total % Ult"

FROM base_calc

ORDER BY
    entity,
    reserving_segment,
    underwriting_period;