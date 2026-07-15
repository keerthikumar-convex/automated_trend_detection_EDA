import streamlit as st

from acq_cost import render_acq_cost_page
from broker import render_broker_page
from country import render_country_page
from executive_insights import render_executive_insights_page
from placing_basis import render_placing_basis_page
from reserve_segment import render_reserve_segment_page
from reserving_kpi import render_reserving_kpi_page
from risk_code import render_risk_code_page
from risk_code_trend_detection import render_risk_code_trend_detection_page


st.set_page_config(
    page_title="Insurance Trend Analysis",
    layout="wide",
)

st.sidebar.title("Insurance Trend Analysis")
page = st.sidebar.radio(
    "Select analysis",
    [
        "Country & Currency Analysis",
        "Broker Analysis",
        "Placing Basis Analysis",
        "Risk Code Analysis",
        "Premium and Acquisition Cost Analysis",
        "Reserving KPI Analysis",
        "Acquisition Cost Analysis",
       # "Executive Insights",
       # "Reserving Segment Analysis",
    ],
)

if page == "Country & Currency Analysis":
    render_country_page()
elif page == "Broker Analysis":
    render_broker_page()
elif page == "Placing Basis Analysis":
    render_placing_basis_page()
elif page == "Risk Code Analysis":
    render_risk_code_page()
elif page == "Premium and Acquisition Cost Analysis":
    render_risk_code_trend_detection_page()
elif page == "Reserving KPI Analysis":
    render_reserving_kpi_page()
elif page == "Acquisition Cost Analysis":
    render_acq_cost_page()
# elif page == "Executive Insights":
#     render_executive_insights_page()
# elif page == "Reserving Segment Analysis":
#     render_reserve_segment_page()
