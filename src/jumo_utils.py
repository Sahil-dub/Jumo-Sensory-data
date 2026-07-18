"""Shared helpers used across all pipeline steps. Keep generic; no step-specific logic here."""
import pandas as pd

# Missing values arrive in several disguises (Postgres 'null' export, blanks, etc.)
MISSING = {"", "null", "NULL", "nan", "NaN", "None"}

def clean(series: pd.Series) -> pd.Series:
    """Replace every 'missing' encoding with a real NaN."""
    return series.where(~series.astype(str).str.strip().isin(MISSING))

def num(series: pd.Series) -> pd.Series:
    """Clean, then coerce to numeric (non-numeric -> NaN)."""
    return pd.to_numeric(clean(series), errors="coerce")

def load_table(path: str) -> pd.DataFrame:
    """Always read as strings so IDs and German decimals are never mangled."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)
