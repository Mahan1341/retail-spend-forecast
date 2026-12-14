"""SKU-level repeat frequencies, computed anew at every origin."""

import numpy as np
import polars as pl

HORIZONS = (7, 14, 30, 60)


def product_state(past, day):
    if past["day"].max() >= day:
        raise ValueError("The history includes the forecast day")
    x = (
        past.sort("customer", "sku", "day")
        .group_by("customer", "sku")
        .agg(
            pl.col("day").min().alias("first"),
            pl.col("day").max().alias("last"),
            pl.col("day").get(1, null_on_oob=True).alias("second"),
            pl.col("day").diff().dt.total_days().median().alias("gap"),
            pl.col("holiday").any(),
            pl.col("qty").last().alias("qty"),
            pl.col("qty").median().alias("usual"),
            pl.col("value").median().alias("cost"),
            pl.len().alias("visits"),
        )
        .sort("customer", "sku")
        .with_columns(
            (pl.lit(day) - pl.col("last")).dt.total_days().alias("age"),
            (pl.lit(day) - pl.col("first")).dt.total_days().alias("observed"),
            (pl.col("second") - pl.col("first")).dt.total_days().alias("wait"),
            pl.len().over("sku").cast(pl.Int64).alias("buyers"),
            pl.col("qty").median().over("sku").clip(1).alias("typical"),
            pl.col("gap").median().over("sku").fill_null(35).alias("sku_gap"),
        )
    )
    terms = []
    for h in HORIZONS:
        mature = (pl.col("observed") > h).cast(pl.Int64)
        hit = (pl.col("wait") <= h).fill_null(False).cast(pl.Int64) * mature
        # Both numerator and denominator exclude the scored customer, even when mature.
        r = hit.sum().over("sku") - hit
        n = mature.sum().over("sku") - mature
        terms.append(((r + 1) / (n + 20)).alias(f"repeat_{h}"))
    return x.with_columns(terms)


def customer_profile(state):
    due = pl.col("age") / pl.col("gap").fill_null(pl.col("sku_gap")).clip(3, 180)
    refill = pl.col("repeat_30")
    recent = pl.col("age") <= 60
    # Guard high-volume single invoices. Unit counts here never use the forecast period.
    relative = (pl.col("qty") / pl.col("typical")).clip(0.1, 10)
    return (
        state.group_by("customer")
        .agg(
            pl.len().alias("catalog_width"),
            (pl.col("visits") >= 2).mean().alias("returning_share"),
            pl.col("visits").max().alias("max_visits"),
            pl.col("buyers").log1p().mean().alias("reach"),
            pl.col("sku_gap").median().alias("cycle"),
            pl.col("gap").median().alias("personal_cycle"),
            *[pl.col(f"repeat_{h}").mean().alias(f"peer_{h}") for h in HORIZONS],
            refill.filter(recent).mean().alias("recent_refill"),
            refill.filter(~pl.col("holiday")).mean().alias("ordinary_refill"),
            pl.col("holiday").mean().alias("holiday_fraction"),
            pl.col("holiday").filter(recent).mean().alias("holiday_recent"),
            refill.quantile(0.9).alias("high_refill"),
            (refill * (1 / (1 + (due - 1) ** 2))).sum().log1p().alias("due_mass"),
            ((due >= 0.7) & (due <= 1.5) & (pl.col("visits") > 1)).sum().alias("due_items"),
            relative.log().mean().alias("qty_relative"),
            (pl.col("qty") / pl.col("usual")).log().mean().alias("qty_personal"),
            (refill / (1 + (due / relative.sqrt() - 1) ** 2)).sum().log1p().alias("qty_due"),
        )
        .sort("customer")
    )


def matched_permutation(base, profile):
    """Shuffle complete profiles among peers with similar recency and frequency."""
    joined = (
        base.select("customer", "orders", "recency")
        .join(profile, on="customer", how="inner")
        .sort("customer")
    )
    parts = []
    for _, g in joined.with_columns(
        pl.col("orders").cut([1, 3, 7]).alias("freq"),
        pl.col("recency").cut([14, 30, 60, 90, 180]).alias("rec"),
    ).group_by(["freq", "rec"]):
        keys = g["customer"].to_numpy()
        perm = np.random.default_rng(413).permutation(len(keys))
        replaced = keys.copy()
        replaced[perm] = keys[np.roll(perm, 1)]
        parts.append(g.select(profile.columns).with_columns(pl.Series("customer", replaced)))
    return pl.concat(parts).sort("customer")


def quantity_check(items):
    """Contrast mature high vs low replenishments within a fixed customer/SKU."""
    history = (
        items.sort("customer", "sku", "day")
        .with_columns(pl.col("day").shift(-1).over("customer", "sku").alias("next"))
        .filter((pl.lit(items["day"].max()) - pl.col("day")).dt.total_days() >= 30)
        .with_columns(
            ((pl.col("next") - pl.col("day")).dt.total_days() <= 30)
            .fill_null(False)
            .alias("repeated")
        )
        .with_columns(pl.col("qty").median().over("customer", "sku").alias("mid"))
    )
    pairs = (
        history.group_by("customer", "sku")
        .agg(
            pl.col("repeated").filter(pl.col("qty") > pl.col("mid")).mean().alias("large"),
            pl.col("repeated").filter(pl.col("qty") <= pl.col("mid")).mean().alias("small"),
        )
        .drop_nulls()
        .sort("customer", "sku")
    )
    return {
        "pairs": pairs.height,
        "customers": pairs["customer"].n_unique(),
        "large": pairs["large"].mean(),
        "small": pairs["small"].mean(),
    }
