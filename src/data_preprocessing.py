"""Data loading and cleaning utilities for the RetailMind project."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


COLUMN_MAPPING = {
    "Invoice": "InvoiceNo",
    "Price": "UnitPrice",
    "Customer ID": "CustomerID",
}


def load_raw_data(file_path: str | Path) -> pd.DataFrame:
    """Load a raw retail dataset from Excel or CSV."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path)

    raise ValueError(f"Unsupported file format: {path.suffix}")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw columns into a stable schema used across the project."""
    return df.rename(columns=COLUMN_MAPPING)


def clean_retail_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook cleaning rules to the retail transaction data."""
    cleaned = standardize_columns(df).copy()

    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"], errors="coerce")
    cleaned["CustomerID"] = cleaned["CustomerID"].astype("string")
    cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype("string")

    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.dropna(subset=["CustomerID", "Description", "InvoiceDate"])
    cleaned = cleaned[~cleaned["InvoiceNo"].str.startswith("C", na=False)]
    cleaned = cleaned[cleaned["Quantity"] > 0]
    cleaned = cleaned[cleaned["UnitPrice"] > 0]
    cleaned["TotalAmount"] = cleaned["Quantity"] * cleaned["UnitPrice"]

    return cleaned.reset_index(drop=True)


def summarize_cleaning(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Create a compact before/after summary for reporting or logging."""
    summary = {
        "raw_rows": len(raw_df),
        "cleaned_rows": len(cleaned_df),
        "dropped_rows": len(raw_df) - len(cleaned_df),
        "raw_customers": raw_df.rename(columns=COLUMN_MAPPING)["CustomerID"].nunique(dropna=True),
        "cleaned_customers": cleaned_df["CustomerID"].nunique(),
        "cleaned_orders": cleaned_df["InvoiceNo"].nunique(),
        "cleaned_revenue": cleaned_df["TotalAmount"].sum(),
    }
    return pd.DataFrame([summary])


def save_cleaned_data(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Persist cleaned transaction data to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
