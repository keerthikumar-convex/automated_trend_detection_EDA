/* SELECT
    entity,
    reserving_segment,
    underwriting_period,

    /* Existing premium fields */
    SUM(CASE
        WHEN ri_type IN ('gross')
         AND object IN ('premium')
         AND earned_status IN ('earned','unearned')
        THEN value_usd
    END) AS "GWP",

    SUM(CASE
        WHEN ri_type IN ('gross')
         AND object IN ('premium')
         AND earned_status IN ('earned')
        THEN value_usd
    END) AS "GEP",

    SUM(CASE
        WHEN ri_type IN ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg')
         AND object IN ('premium')
         AND earned_status IN ('earned','unearned')
        THEN value_usd
    END) AS "NWP",

    SUM(CASE
        WHEN ri_type IN ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg')
         AND object IN ('premium')
         AND earned_status IN ('earned')
        THEN value_usd
    END) AS "NEP",

    /* Existing ultimate claims fields - same denominator Patricia referred to */
    SUM(CASE
        WHEN ri_type IN ('gross')
         AND object IN ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading')
         AND earned_status IN ('earned','unearned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "GW Ult",

    SUM(CASE
        WHEN ri_type IN ('gross')
         AND object IN ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading')
         AND earned_status IN ('earned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "GE Ult",

    SUM(CASE
        WHEN ri_type IN ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg')
         AND object IN ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading')
         AND earned_status IN ('earned','unearned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "NW Ult",

    SUM(CASE
        WHEN ri_type IN ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg')
         AND object IN ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading')
         AND earned_status IN ('earned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "NE Ult",

    /* New GIBNR fields */
    SUM(CASE
        WHEN ri_type IN ('gross')
         AND object = 'GIBNER'
         AND earned_status IN ('earned','unearned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "GW GIBNR",

    SUM(CASE
        WHEN ri_type IN ('gross')
         AND object = 'GIBNER'
         AND earned_status IN ('earned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "GE GIBNR",

    SUM(CASE
        WHEN ri_type IN ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg')
         AND object = 'GIBNER'
         AND earned_status IN ('earned','unearned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "NW GIBNR",

    SUM(CASE
        WHEN ri_type IN ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg')
         AND object = 'GIBNER'
         AND earned_status IN ('earned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "NE GIBNR",

    /* New SIBNR fields */
    SUM(CASE
        WHEN ri_type IN ('gross')
         AND object = 'SIBNER'
         AND earned_status IN ('earned','unearned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "GW SIBNR",

    SUM(CASE
        WHEN ri_type IN ('gross')
         AND object = 'SIBNER'
         AND earned_status IN ('earned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "GE SIBNR",

    SUM(CASE
        WHEN ri_type IN ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg')
         AND object = 'SIBNER'
         AND earned_status IN ('earned','unearned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "NW SIBNR",

    SUM(CASE
        WHEN ri_type IN ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg')
         AND object = 'SIBNER'
         AND earned_status IN ('earned')
         AND claim_size IN ('AT','LL','ME')
        THEN value_usd
    END) AS "NE SIBNR",

    /* New Major Event reserve fields: ME is identified by claim_size = 'ME' */
    SUM(CASE
        WHEN ri_type IN ('gross')
         AND object IN ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading')
         AND earned_status IN ('earned','unearned')
         AND claim_size = 'ME'
        THEN value_usd
    END) AS "GW Major Event",

    SUM(CASE
        WHEN ri_type IN ('gross')
         AND object IN ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading')
         AND earned_status IN ('earned')
         AND claim_size = 'ME'
        THEN value_usd
    END) AS "GE Major Event",

    SUM(CASE
        WHEN ri_type IN ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg')
         AND object IN ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading')
         AND earned_status IN ('earned','unearned')
         AND claim_size = 'ME'
        THEN value_usd
    END) AS "NW Major Event",

    SUM(CASE
        WHEN ri_type IN ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg')
         AND object IN ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading')
         AND earned_status IN ('earned')
         AND claim_size = 'ME'
        THEN value_usd
    END) AS "NE Major Event",

    /* Existing ULRs */
    "GW Ult" / NULLIF("GWP", 0) AS "GW ULR",
    "GE Ult" / NULLIF("GEP", 0) AS "GE ULR",
    "NW Ult" / NULLIF("NWP", 0) AS "NW ULR",
    "NE Ult" / NULLIF("NEP", 0) AS "NE ULR",

    /* New KPIs */
    "GW GIBNR" / NULLIF("GW Ult", 0) AS "GW GIBNR % Ult",
    "GE GIBNR" / NULLIF("GE Ult", 0) AS "GE GIBNR % Ult",
    "NW GIBNR" / NULLIF("NW Ult", 0) AS "NW GIBNR % Ult",
    "NE GIBNR" / NULLIF("NE Ult", 0) AS "NE GIBNR % Ult",

    ("GW SIBNR" + "GW Major Event") / NULLIF("GW Ult", 0) AS "GW SIBNR + ME % Ult",
    ("GE SIBNR" + "GE Major Event") / NULLIF("GE Ult", 0) AS "GE SIBNR + ME % Ult",
    ("NW SIBNR" + "NW Major Event") / NULLIF("NW Ult", 0) AS "NW SIBNR + ME % Ult",
    ("NE SIBNR" + "NE Major Event") / NULLIF("NE Ult", 0) AS "NE SIBNR + ME % Ult"

FROM ${tbl:RECON_ADS_RESERVING_RESULTS_VERSIONED_FULL}

GROUP BY
    entity,
    reserving_segment,
    underwriting_period

ORDER BY
    entity,
    reserving_segment,
    underwriting_period; */
    
    
    
    
    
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
           The SPECIFIC_IBNR_FLAG is not applied here.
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
           GIBNR / NORMAL OR NON-SPECIFIC IBNR

           GIBNR = IBNER + IBNYR
           Only where SPECIFIC_IBNR_FLAG = 0.
           ========================================================= */

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('IBNER', 'IBNYR')
             AND specific_ibnr_flag = 0
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "GW GIBNR",

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('IBNER', 'IBNYR')
             AND specific_ibnr_flag = 0
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "GE GIBNR",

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
        END) AS "NW GIBNR",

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
        END) AS "NE GIBNR",


        /* =========================================================
           SIBNR EXCLUDING MAJOR EVENT

           SIBNR = SIBNER + GIBNER
           Only where SPECIFIC_IBNR_FLAG = 1.

           AT and LL are included here.
           ME is calculated separately below.
           ========================================================= */

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL')
            THEN value_usd
            ELSE 0
        END) AS "GW SIBNR",

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL')
            THEN value_usd
            ELSE 0
        END) AS "GE SIBNR",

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
        END) AS "NW SIBNR",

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
        END) AS "NE SIBNR",


        /* =========================================================
           MAJOR EVENT

           Major Event = SIBNER + GIBNER
           Only where SPECIFIC_IBNR_FLAG = 1
           and CLAIM_SIZE = ME.
           ========================================================= */

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status IN ('earned', 'unearned')
             AND claim_size = 'ME'
            THEN value_usd
            ELSE 0
        END) AS "GW Major Event",

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status = 'earned'
             AND claim_size = 'ME'
            THEN value_usd
            ELSE 0
        END) AS "GE Major Event",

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
        END) AS "NW Major Event",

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
        END) AS "NE Major Event",


        /* =========================================================
           COMBINED SIBNR + ME

           This is the total Specific IBNR:
           SIBNER + GIBNER where SPECIFIC_IBNR_FLAG = 1.

           AT, LL and ME are included once.
           ========================================================= */

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status IN ('earned', 'unearned')
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "GW SIBNR + ME",

        SUM(CASE
            WHEN ri_type = 'gross'
             AND object IN ('SIBNER', 'GIBNER')
             AND specific_ibnr_flag = 1
             AND earned_status = 'earned'
             AND claim_size IN ('AT', 'LL', 'ME')
            THEN value_usd
            ELSE 0
        END) AS "GE SIBNR + ME",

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
        END) AS "NW SIBNR + ME",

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
        END) AS "NE SIBNR + ME"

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

    /* =========================================================
       PREMIUM
       ========================================================= */

    "GWP",
    "GEP",
    "NWP",
    "NEP",


    /* =========================================================
       ULTIMATE CLAIMS
       ========================================================= */

    "GW Ult",
    "GE Ult",
    "NW Ult",
    "NE Ult",


    /* =========================================================
       ULTIMATE LOSS RATIOS
       ========================================================= */

    "GW Ult" / NULLIF("GWP", 0) AS "GW ULR",
    "GE Ult" / NULLIF("GEP", 0) AS "GE ULR",
    "NW Ult" / NULLIF("NWP", 0) AS "NW ULR",
    "NE Ult" / NULLIF("NEP", 0) AS "NE ULR",


    /* =========================================================
       GIBNR / NORMAL IBNR AMOUNTS
       ========================================================= */

    "GW GIBNR",
    "GE GIBNR",
    "NW GIBNR",
    "NE GIBNR",


    /* =========================================================
       SIBNR AMOUNTS EXCLUDING MAJOR EVENT
       ========================================================= */

    "GW SIBNR",
    "GE SIBNR",
    "NW SIBNR",
    "NE SIBNR",


    /* =========================================================
       MAJOR EVENT AMOUNTS
       ========================================================= */

    "GW Major Event",
    "GE Major Event",
    "NW Major Event",
    "NE Major Event",


    /* =========================================================
       COMBINED SIBNR + ME AMOUNTS
       ========================================================= */

    "GW SIBNR + ME",
    "GE SIBNR + ME",
    "NW SIBNR + ME",
    "NE SIBNR + ME",


    /* =========================================================
       GIBNR % OF ULTIMATE CLAIMS
       ========================================================= */

    "GW GIBNR" / NULLIF("GW Ult", 0)
        AS "GW GIBNR % Ult",

    "GE GIBNR" / NULLIF("GE Ult", 0)
        AS "GE GIBNR % Ult",

    "NW GIBNR" / NULLIF("NW Ult", 0)
        AS "NW GIBNR % Ult",

    "NE GIBNR" / NULLIF("NE Ult", 0)
        AS "NE GIBNR % Ult",


    /* =========================================================
       SIBNR % OF ULTIMATE CLAIMS, EXCLUDING MAJOR EVENT
       ========================================================= */

    "GW SIBNR" / NULLIF("GW Ult", 0)
        AS "GW SIBNR % Ult",

    "GE SIBNR" / NULLIF("GE Ult", 0)
        AS "GE SIBNR % Ult",

    "NW SIBNR" / NULLIF("NW Ult", 0)
        AS "NW SIBNR % Ult",

    "NE SIBNR" / NULLIF("NE Ult", 0)
        AS "NE SIBNR % Ult",


    /* =========================================================
       MAJOR EVENT % OF ULTIMATE CLAIMS
       ========================================================= */

    "GW Major Event" / NULLIF("GW Ult", 0)
        AS "GW Major Event % Ult",

    "GE Major Event" / NULLIF("GE Ult", 0)
        AS "GE Major Event % Ult",

    "NW Major Event" / NULLIF("NW Ult", 0)
        AS "NW Major Event % Ult",

    "NE Major Event" / NULLIF("NE Ult", 0)
        AS "NE Major Event % Ult",


    /* =========================================================
       COMBINED SIBNR + ME % OF ULTIMATE CLAIMS
       ========================================================= */

    "GW SIBNR + ME" / NULLIF("GW Ult", 0)
        AS "GW SIBNR + ME % Ult",

    "GE SIBNR + ME" / NULLIF("GE Ult", 0)
        AS "GE SIBNR + ME % Ult",

    "NW SIBNR + ME" / NULLIF("NW Ult", 0)
        AS "NW SIBNR + ME % Ult",

    "NE SIBNR + ME" / NULLIF("NE Ult", 0)
        AS "NE SIBNR + ME % Ult"

FROM base_calc

ORDER BY
    entity,
    reserving_segment,
    underwriting_period;