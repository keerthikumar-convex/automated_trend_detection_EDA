# -*- coding: utf-8 -*-
import dataiku
import pandas as pd, numpy as np
from dataiku import pandasutils as pdu

# Read recipe inputs
FINANCE_CONTRACT_FULL_ATTRIBUTES_filtered = dataiku.Dataset("FINANCE_CONTRACT_FULL_ATTRIBUTES_filtered")
FINANCE_CONTRACT_FULL_ATTRIBUTES_filtered_df = FINANCE_CONTRACT_FULL_ATTRIBUTES_filtered.get_dataframe()


# Compute recipe outputs from inputs
# TODO: Replace this part by your actual code that computes the output, as a Pandas dataframe
# NB: DSS also supports other kinds of APIs for reading and writing data. Please see doc.

ENU_TEST_df = FINANCE_CONTRACT_FULL_ATTRIBUTES_filtered_df # For this sample code, simply copy input to output


# Write recipe outputs
ENU_TEST = dataiku.Dataset("ENU_TEST")
ENU_TEST.write_with_schema(ENU_TEST_df)
