"""Strictly disjoint source periods and per-origin customer/product histories."""

from datetime import date
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import polars as pl

from retail.source import fetch, invoices
from retail.windows import END, MONTH

II = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
II_HASH = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
ENDS = {2011: END, 2010: date(2010, 12, 1)}
HOLIDAY = "CHRISTMAS|XMAS|SANTA|REINDEER|ADVENT|SNOWMAN"


def origins(year):
    return [ENDS[year] - i * MONTH for i in range(10, 0, -1)]


def read_source(year: int, root=Path("data")):
    root.mkdir(exist_ok=True, parents=True)
    if year == 2011:
        archive = root / "online-retail.zip"
        fetch(archive)
        filename = "Online Retail.xlsx"
        names = {}
    elif year == 2010:
        archive = root / "online-retail-ii.zip"
        if archive.exists():
            payload = archive.read_bytes()
        else:
            with urlopen(II, timeout=120) as resp:
                payload = resp.read()
        if sha256(payload).hexdigest() != II_HASH:
            raise ValueError("Check Online Retail II archive digest")
        if not archive.exists():
            archive.write_bytes(payload)
        filename = "online_retail_II.xlsx"
        names = {"Price": "UnitPrice", "Customer ID": "CustomerID", "Invoice": "InvoiceNo"}
    else:
        raise ValueError("Unknown year")
    with ZipFile(archive) as zipfile:
        raw = pl.read_excel(
            zipfile.read(filename),
            sheet_id=1,
            infer_schema_length=None,
            schema_overrides={
                "StockCode": pl.String,
                "InvoiceNo" if year == 2011 else "Invoice": pl.String,
            },
        )
    raw = raw.rename(names).with_columns(pl.col("InvoiceDate").cast(pl.Date).alias("day"))
    start = date(year - 1, 12, 1)
    if raw["day"].min() > start or raw["day"].max() < ENDS[year] - MONTH / 30:
        raise ValueError("Incomplete source coverage")
    raw = raw.filter(pl.col("day").is_between(start, ENDS[year], closed="left"))
    orders = invoices(raw)
    items = (
        raw.filter(
            pl.col("CustomerID").is_not_null(),
            ~pl.col("InvoiceNo").str.to_uppercase().str.starts_with("C"),
            pl.col("Quantity") > 0,
            pl.col("UnitPrice") > 0,
            pl.col("StockCode").str.contains(r"^\d{5}"),
        )
        .group_by(
            pl.col("CustomerID").cast(pl.Int64).alias("customer"),
            pl.col("StockCode").alias("sku"),
            "day",
        )
        .agg(
            pl.col("Quantity").sum().alias("qty"),
            ((pl.col("UnitPrice") * 100).round(0).cast(pl.Int64) * pl.col("Quantity"))
            .sum()
            .alias("value"),
            pl.col("Description")
            .str.to_uppercase()
            .str.contains(HOLIDAY)
            .fill_null(False)
            .any()
            .alias("holiday"),
        )
        .sort("customer", "sku", "day")
    )
    return orders, items


def history(items, day, permute=False):
    past = items.filter(pl.col("day") < day).sort("customer", "sku", "day")
    if permute:
        past = past.with_columns(pl.col("qty").shuffle(seed=71).over("sku"))
    return past
