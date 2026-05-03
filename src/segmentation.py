"""Customer segmentation utilities aligned with the project notebooks."""

from __future__ import annotations

import pandas as pd


def score_rfm(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Score recency, frequency, and monetary values into 1-5 buckets."""
    scored = rfm_df.copy()
    scored["R_score"] = pd.qcut(scored["recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    scored["F_score"] = pd.qcut(
        scored["frequency"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5],
    ).astype(int)
    scored["M_score"] = pd.qcut(scored["monetary"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    scored["RFM_score"] = (
        scored["R_score"].astype(str)
        + scored["F_score"].astype(str)
        + scored["M_score"].astype(str)
    )
    return scored


def segment_customer(row: pd.Series) -> str:
    """Assign a business-readable segment from RFM scores."""
    r = row["R_score"]
    f = row["F_score"]
    m = row["M_score"]

    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if f >= 4 and m >= 3:
        return "Loyal Customers"
    if r >= 4 and f >= 2:
        return "Potential Loyalists"
    if r <= 2 and f >= 3 and m >= 3:
        return "At Risk"
    if r <= 2 and f <= 2 and m <= 2:
        return "Lost"
    if m >= 4:
        return "Big Spenders"
    return "Others"


def assign_segments(scored_rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Apply rule-based customer segmentation to a scored RFM table."""
    segmented = scored_rfm_df.copy()
    segmented["segment"] = segmented.apply(segment_customer, axis=1)
    return segmented


def summarize_segments(segmented_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate segment-level counts, averages, and revenue shares."""
    summary = (
        segmented_df.groupby("segment")
        .agg(
            customers=("CustomerID", "nunique"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
        .reset_index()
        .sort_values("total_revenue", ascending=False)
    )
    summary["customer_ratio"] = summary["customers"] / summary["customers"].sum()
    summary["revenue_ratio"] = summary["total_revenue"] / summary["total_revenue"].sum()
    return summary
