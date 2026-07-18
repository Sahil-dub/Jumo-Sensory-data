import os
import warnings
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

warnings.filterwarnings("ignore")

# Load environment variables from the .env file
load_dotenv()

# Safely fetch the DB_URL from environment variables
DB_URL = os.getenv("DB_URL")

if not DB_URL:
    raise ValueError(
        "CRITICAL ERROR: 'DB_URL' not found in environment variables. Check your .env file."
    )

# Establish connection using the secured URL
engine = create_engine(DB_URL)

Datasets = "Datasets"

files = {
    "fertigungsauftrag": ("Fertigungsauftrag.xls", "xlrd"),
    "laser": ("Laser.xlsx", "openpyxl"),
    "selektion": ("Selektion.xls", "xlrd"),
    "siebdruck": ("Siebdruck.xls", "xlrd"),
    "sputtern": ("Sputtern.xls", "xlrd"),
    "substrate": ("Substrate.xls", "xlrd"),
    "teilenummer": ("Teilenummer.xls", "xlrd"),
}

for table_name, (fname, eng) in files.items():

    file_path = f"{Datasets}/{fname}"
    df = pd.read_excel(file_path, engine=eng)

    # Sanitise column names for PostgreSQL
    df.columns = (
        df.columns.str.lower()
        .str.strip()
        .str.replace(" ", "_", regex=False)
        .str.replace(r"[^a-z0-9_]", "", regex=True)
    )

    # Find any columns pandas classified as unsigned integers
    uint_cols = df.select_dtypes(include=["uint64"]).columns
    for col in uint_cols:
        try:
            # Convert to standard signed 64-bit integers
            df[col] = df[col].astype("int64")
        except OverflowError:
            # If the number is incredibly huge (like a massive barcode ID), cast to string instead
            df[col] = df[col].astype(str)

    # Write data cleanly to Supabase
    df.to_sql(
        table_name,
        con=engine,
        if_exists="fail",
        index=False,
        chunksize=500,
        method="multi",
    )

    print(f"Uploaded: {table_name} → {len(df)} rows, {len(df.columns)} cols")