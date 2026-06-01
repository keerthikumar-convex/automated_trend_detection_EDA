import streamlit as st

from broker import render_broker_page
from country import render_country_page


st.set_page_config(
    page_title="Insurance Trend Analysis",
    layout="wide",
)

st.sidebar.title("Insurance Trend Analysis")
page = st.sidebar.radio(
    "Select analysis",
    ["Country Analysis", "Broker Analysis"]
)

if page == "Country Analysis":
    render_country_page()
elif page == "Broker Analysis":
    render_broker_page()
