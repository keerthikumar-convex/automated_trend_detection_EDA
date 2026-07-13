SELECT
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

FROM "ACTUARIAL_ODS_DB"."COMPUTATION_DEV"."AUTOMATEDTRENDDETECTION_1_RECON_ADS_RESERVING_RESULTS_VERSIONED_FULL"

GROUP BY
    entity,
    reserving_segment,
    underwriting_period

ORDER BY
    entity,
    reserving_segment,
    underwriting_period;