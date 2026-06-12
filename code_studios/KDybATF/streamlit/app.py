import streamlit as st

from acq_cost import render_acq_cost_page
from broker import render_broker_page
from country import render_country_page
from currency import render_currency_page
from executive_insights import render_executive_insights_page
from placing_basis import render_placing_basis_page
from reserve_segment import render_reserve_segment_page
from risk_code import render_risk_code_page


st.set_page_config(
    page_title="Insurance Trend Analysis",
    layout="wide",
)

st.sidebar.title("Insurance Trend Analysis")
page = st.sidebar.radio(
    "Select analysis",
    [
        "Country Analysis",
        "Broker Analysis",
        "Placing Basis Analysis",
        "Currency Analysis",
        "Risk Code Analysis",
        "Reserving Segment Analysis",
        "Acquisition Cost Analysis",
        "Executive Insights",
    ],
)

if page == "Country Analysis":
    render_country_page()
elif page == "Broker Analysis":
    render_broker_page()
elif page == "Placing Basis Analysis":
    render_placing_basis_page()
elif page == "Currency Analysis":
    render_currency_page()
elif page == "Risk Code Analysis":
    render_risk_code_page()
elif page == "Reserving Segment Analysis":
    render_reserve_segment_page()
elif page == "Acquisition Cost Analysis":
    render_acq_cost_page()
elif page == "Executive Insights":
    render_executive_insights_page()
