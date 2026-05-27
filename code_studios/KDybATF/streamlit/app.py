import streamlit as st

from country import render_country_page



st.set_page_config(
    page_title="Insurance Trend Analysis",
    layout="wide",
)

st.sidebar.title("Insurance Trend Analysis")
page = st.sidebar.radio("Select analysis", ["Country Analysis"])

if page == "Country Analysis":
    render_country_page()
