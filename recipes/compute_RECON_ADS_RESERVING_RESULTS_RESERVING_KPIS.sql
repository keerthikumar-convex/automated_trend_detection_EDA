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
    END) AS "GWP",

    /* Gross earned premium: earned gross premium only */
    SUM(CASE
        WHEN ri_type = 'gross'
         AND object = 'premium'
         AND earned_status = 'earned'
        THEN value_usd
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
    END) AS "NEP",


    /* =========================================================
       EXISTING ULTIMATE CLAIMS CALCULATIONS
       These remain unchanged and are used as the denominator.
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
    END) AS "NE Ult",


    /* =========================================================
       NEW GIBNR CALCULATION

       Business grouping:
       GIBNR = IBNER + IBNYR
       ========================================================= */

    SUM(CASE
        WHEN ri_type = 'gross'
         AND object IN ('IBNER', 'IBNYR')
         AND earned_status IN ('earned', 'unearned')
         AND claim_size IN ('AT', 'LL', 'ME')
        THEN value_usd
    END) AS "GW GIBNR",

    SUM(CASE
        WHEN ri_type = 'gross'
         AND object IN ('IBNER', 'IBNYR')
         AND earned_status = 'earned'
         AND claim_size IN ('AT', 'LL', 'ME')
        THEN value_usd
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
         AND earned_status IN ('earned', 'unearned')
         AND claim_size IN ('AT', 'LL', 'ME')
        THEN value_usd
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
         AND earned_status = 'earned'
         AND claim_size IN ('AT', 'LL', 'ME')
        THEN value_usd
    END) AS "NE GIBNR",


    /* =========================================================
       NEW SIBNR + ME CALCULATION

       Business grouping:
       SIBNR + ME = SIBNER + GIBNER

       We do not separately add claim_size = 'ME' rows.
       ========================================================= */

    SUM(CASE
        WHEN ri_type = 'gross'
         AND object IN ('SIBNER', 'GIBNER')
         AND earned_status IN ('earned', 'unearned')
         AND claim_size IN ('AT', 'LL', 'ME')
        THEN value_usd
    END) AS "GW SIBNR + ME",

    SUM(CASE
        WHEN ri_type = 'gross'
         AND object IN ('SIBNER', 'GIBNER')
         AND earned_status = 'earned'
         AND claim_size IN ('AT', 'LL', 'ME')
        THEN value_usd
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
         AND earned_status IN ('earned', 'unearned')
         AND claim_size IN ('AT', 'LL', 'ME')
        THEN value_usd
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
         AND earned_status = 'earned'
         AND claim_size IN ('AT', 'LL', 'ME')
        THEN value_usd
    END) AS "NE SIBNR + ME",


    /* =========================================================
       EXISTING ULTIMATE LOSS RATIOS
       ========================================================= */

    "GW Ult" / NULLIF("GWP", 0) AS "GW ULR",
    "GE Ult" / NULLIF("GEP", 0) AS "GE ULR",
    "NW Ult" / NULLIF("NWP", 0) AS "NW ULR",
    "NE Ult" / NULLIF("NEP", 0) AS "NE ULR",


    /* =========================================================
       NEW KPI PERCENTAGES
       Each reserve grouping is divided by the same Ultimate.
       ========================================================= */

    "GW GIBNR" / NULLIF("GW Ult", 0)
        AS "GW GIBNR % Ult",

    "GE GIBNR" / NULLIF("GE Ult", 0)
        AS "GE GIBNR % Ult",

    "NW GIBNR" / NULLIF("NW Ult", 0)
        AS "NW GIBNR % Ult",

    "NE GIBNR" / NULLIF("NE Ult", 0)
        AS "NE GIBNR % Ult",

    "GW SIBNR + ME" / NULLIF("GW Ult", 0)
        AS "GW SIBNR + ME % Ult",

    "GE SIBNR + ME" / NULLIF("GE Ult", 0)
        AS "GE SIBNR + ME % Ult",

    "NW SIBNR + ME" / NULLIF("NW Ult", 0)
        AS "NW SIBNR + ME % Ult",

    "NE SIBNR + ME" / NULLIF("NE Ult", 0)
        AS "NE SIBNR + ME % Ult"

FROM ${tbl:RECON_ADS_RESERVING_RESULTS_VERSIONED_FULL}

GROUP BY
    entity,
    reserving_segment,
    underwriting_period

ORDER BY
    entity,
    reserving_segment,
    underwriting_period;