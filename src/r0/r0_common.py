"""Shared constants and loaders for the R0 shift pipeline.
"""
import numpy as np
import pandas as pd

KEL_PER_DEVPCT = 2.5587
NOMINALS = [100.0, 500.0, 1000.0]
TOL_DEVPCT = 0.1
SLOPE = 1.007
MISSING = {"", "null", "NULL", "nan", "NaN", "None"}

def clean(s):
    return s.where(~s.astype(str).str.strip().isin(MISSING))

def num(s):
    return pd.to_numeric(clean(s), errors="coerce")

def dt(s):
    return pd.to_datetime(clean(s), errors="coerce", dayfirst=True)