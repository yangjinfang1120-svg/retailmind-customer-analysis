"""Feature engineering helpers for customer-level analytics."""

from __future__ import annotations

import pandas as pd


def infer_snapshot_date(
    df: pd.DataFrame, date_col: str = "InvoiceDate", offset_days: int = 1
) -> pd.Timestamp:
    """Use the day after the latest transaction as the snapshot date."""
    return pd.to_datetime(df[date_col]).max() + pd.Timedelta(days=offset_days)


def build_rfm_features(
    df: pd.DataFrame,
    customer_col: str = "CustomerID",
    order_col: str = "InvoiceNo",
    date_col: str = "InvoiceDate",
    amount_col: str = "TotalAmount",
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build the customer-level RFM table used in segmentation."""
    working = df.copy()
    working[date_col] = pd.to_datetime(working[date_col])

    if reference_date is None:
        reference_date = infer_snapshot_date(working, date_col=date_col)

    grouped = working.groupby(customer_col).agg(
        recency=(date_col, lambda x: (reference_date - x.max()).days),
        frequency=(order_col, "nunique"),
        monetary=(amount_col, "sum"),
    )
    return grouped.reset_index()


def build_customer_features(
    df: pd.DataFrame,
    customer_col: str = "CustomerID",
) -> pd.DataFrame:
    """Create customer-level behavior features used in the prediction notebook."""
    grouped = df.groupby(customer_col).agg(
        total_orders=("InvoiceNo", "nunique"),
        total_items=("Quantity", "sum"),
        avg_quantity=("Quantity", "mean"),
        avg_unit_price=("UnitPrice", "mean"),
        avg_order_value=("TotalAmount", "mean"),
        max_order_value=("TotalAmount", "max"),
        distinct_products=("StockCode", "nunique"),
        distinct_countries=("Country", "nunique"),
        primary_country=("Country", lambda x: x.mode().iloc[0]),
    )
    return grouped.reset_index()


def build_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction data into a month-level business view."""
    working = df.copy()
    working["InvoiceMonth"] = pd.to_datetime(working["InvoiceDate"]).dt.to_period("M").astype(str)
    return (
        working.groupby("InvoiceMonth")
        .agg(
            revenue=("TotalAmount", "sum"),
            orders=("InvoiceNo", "nunique"),
            customers=("CustomerID", "nunique"),
        )
        .reset_index()
        .sort_values("InvoiceMonth")
    )
