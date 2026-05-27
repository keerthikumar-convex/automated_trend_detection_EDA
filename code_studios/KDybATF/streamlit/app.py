import sys
from pathlib import Path

import streamlit as st

PROJECT_LIB = Path(__file__).resolve().parents[2] / "project-lib-versioned" / "python"
sys.path.append(str(PROJECT_LIB))

from country import render_country_page


st.set_page_config(
    page_title="Insurance Trend Analysis",
    layout="wide",
)

st.sidebar.title("Insurance Trend Analysis")
page = st.sidebar.radio("Select analysis", ["Country Analysis"])

if page == "Country Analysis":
    render_country_page()
