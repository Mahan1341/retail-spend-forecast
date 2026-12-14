"""All cutoffs are start-of-day. The model never sees a partial current day."""

from datetime import date, timedelta

import polars as pl

MONTH = timedelta(days=30)
END = date(2011, 12, 9)  # Final day in the workbook is incomplete.
ORIGINS = tuple(END - i * MONTH for i in range(10, 0, -1))
EVALUATE = ORIGINS[-5:]
RFM = ("recency", "orders", "spent")


def features(orders: pl.DataFrame, start: date) -> pl.DataFrame:
    past = (
        orders.filter(pl.col("day") < start)
        .with_columns((pl.lit(start) - pl.col("day")).dt.total_days().alias("ago"))
        .sort("customer", "day", "invoice")
    )
    age = pl.col("ago")
    paid = pl.col("value") / 100
    return (
        past.group_by("customer")
        .agg(
            age.min().alias("recency"),
            age.max().alias("tenure"),
            pl.len().alias("orders"),
            paid.sum().alias("spent"),
            paid.mean().alias("basket_mean"),
            paid.last().alias("basket_last"),
            paid.max().alias("basket_max"),
            pl.col("units").median().alias("typical_units"),
            pl.col("day").n_unique().alias("shopping_days"),
            (age <= 30).sum().alias("recent_orders"),
            paid.filter(age <= 30).sum().alias("last_30"),
            paid.filter(age.is_between(31, 60)).sum().alias("prior_30"),
            paid.filter(age.is_between(61, 90)).sum().alias("earlier_30"),
        )
        .with_columns(
            (pl.col("orders") / (pl.col("tenure") + 30)).alias("order_rate"),
            (pl.col("tenure") - pl.col("recency")).alias("active_span"),
        )
        .sort("customer")
    )


def labelled(orders: pl.DataFrame, start: date, observed_until: date) -> pl.DataFrame:
    """Customer eligibility is fixed before the target window is opened."""
    if start + MONTH > observed_until:
        raise ValueError("Incomplete target window.")
    future = (
        orders.filter(pl.col("day").is_between(start, start + MONTH, closed="left"))
        .group_by("customer")
        .agg((pl.col("value").sum() / 100).alias("target"))
    )
    return (
        features(orders, start)
        .join(future, on="customer", how="left", validate="1:1")
        .with_columns(pl.col("target").fill_null(0.0))
        .sort("customer")
    )


def training(snapshots: dict[date, pl.DataFrame], start: date) -> pl.DataFrame:
    available = [snapshots[d] for d in sorted(snapshots) if d + MONTH <= start]
    if not available:
        raise ValueError("No complete training labels available.")
    return pl.concat(available)
