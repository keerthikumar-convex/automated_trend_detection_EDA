import sys
from pathlib import Path

import streamlit as st

PROJECT_LIB = Path("/home/dataiku/workspace/project-lib-versioned/python")
if str(PROJECT_LIB) not in sys.path:
    sys.path.insert(0, str(PROJECT_LIB))

from country import render_country_page


st.set_page_config(
    page_title="Insurance Trend Analysis",
    layout="wide",
)

st.sidebar.title("Insurance Trend Analysis")
page = st.sidebar.radio("Select analysis", ["Country Analysis"])

if page == "Country Analysis":
    render_country_page()