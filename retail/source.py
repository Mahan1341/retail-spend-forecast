"""Import the UCI Online Retail workbook, keeping one row per paid invoice."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import polars as pl

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"


def fetch(path: Path) -> None:
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            payload = response.read()
    if sha256(payload).hexdigest() != SHA256:
        raise ValueError(f"{path}: unexpected archive. Verify the source before continuing.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def invoices(lines: pl.DataFrame) -> pl.DataFrame:
    """Keep booked purchases without offsetting later credits against past labels."""
    orders = (
        lines.select(
            pl.col("CustomerID").cast(pl.Int64).alias("customer"),
            pl.col("InvoiceNo").cast(pl.String).alias("invoice"),
            pl.col("InvoiceDate").cast(pl.Date).alias("day"),
            pl.col("Quantity").cast(pl.Int64).alias("units"),
            pl.col("UnitPrice").cast(pl.Float64).alias("price"),
        )
        .drop_nulls()
        .filter(
            ~pl.col("invoice").str.to_uppercase().str.starts_with("C"),
            pl.col("units") > 0,
            pl.col("price").is_finite(),
            pl.col("price") > 0,
        )
        .with_columns((pl.col("price") * 100).round(0).cast(pl.Int64).alias("pence"))
        .group_by("customer", "day", "invoice")
        .agg(
            (pl.col("units") * pl.col("pence")).sum().alias("value"),
            pl.col("units").sum(),
        )
        .sort("day", "customer", "invoice")
    )
    if orders.is_empty():
        raise ValueError("No identifiable purchases found.")
    return orders


def prepare(folder: Path) -> pl.DataFrame:
    archive = folder / "online-retail.zip"
    fetch(archive)
    with ZipFile(archive) as source:
        workbook = source.read("Online Retail.xlsx")
    lines = pl.read_excel(
        workbook,
        engine="calamine",
        columns=["InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "CustomerID"],
        schema_overrides={"InvoiceNo": pl.String},
    )
    orders = invoices(lines)
    print(
        f"{lines.height:,} lines, {orders.height:,} invoices, "
        f"{orders['customer'].n_unique():,} customers"
    )
    orders.write_parquet(folder / "invoices.parquet")
    return orders
