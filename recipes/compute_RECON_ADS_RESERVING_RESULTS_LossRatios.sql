select entity, reserving_segment, underwriting_period,

    sum(case when ri_type in ('gross') and object in ('premium') and earned_status in ('earned','unearned') then value_usd end) as "GWP",
    sum(case when ri_type in ('gross') and object in ('premium') and earned_status in ('earned') then value_usd end) as "GEP",
    sum(case when ri_type in ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg') and object in ('premium') and earned_status in ('earned','unearned') then value_usd end) as "NWP",
    sum(case when ri_type in ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg') and object in ('premium') and earned_status in ('earned') then value_usd end) as "NEP",

    sum(case when ri_type in ('gross') and object in ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading') and earned_status in ('earned','unearned') and claim_size in ('AT','LL','ME') then value_usd end) as "GW Ult",
    sum(case when ri_type in ('gross') and object in ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading') and earned_status in ('earned') and claim_size in ('AT','LL','ME') then value_usd end) as "GE Ult",
    sum(case when ri_type in ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg') and object in ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading') and earned_status in ('earned','unearned') and claim_size in ('AT','LL','ME') then value_usd end) as "NW Ult",
    sum(case when ri_type in ('gross','ceded_QS','ceded_WAQS','ceded_FAC','ceded_XoL','ceded_XoL_Agg') and object in ('IBNER','IBNYR','SIBNER','GIBNER','incurred_claims','ENID_loading') and earned_status in ('earned') and claim_size in ('AT','LL','ME') then value_usd end) as "NE Ult",

    "GW Ult"/"GWP" as "GW ULR",
    "GE Ult"/"GEP" as "GE ULR",
    "NW Ult"/"NWP" as "NW ULR",
    "NE Ult"/"NEP" as "NE ULR",

from ACTUARIAL_ODS_DB.ODS_PROD.RECON_ADS_RESERVING_RESULTS_VERSIONED
where "processing_run_id" = 1775652534584

group by entity, reserving_segment, underwriting_period
order by entity, reserving_segment, underwriting_period
;