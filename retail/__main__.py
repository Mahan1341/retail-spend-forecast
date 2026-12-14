"""Run as python -m retail [prepare|backtest|predict]."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from .evaluation import backtest
from .models import forecast
from .source import prepare
from .windows import END, MONTH, ORIGINS, features, labelled, training


def main():
    parser = argparse.ArgumentParser(description="30-day spend forecasts from UCI Online Retail")
    parser.add_argument(
        "command", choices=["prepare", "backtest", "predict", "all"], nargs="?", default="all"
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.data / "invoices.parquet"
    if args.command in ("prepare", "all") or not file.exists():
        orders = prepare(args.data)
    else:
        orders = pl.read_parquet(file)
    if args.command == "prepare":
        return
    if orders["day"].max() < END:
        raise ValueError("The invoice file ends before the fixed evaluation schedule.")
    snapshots = {day: labelled(orders, day, END) for day in ORIGINS}
    results = args.out / "metrics.json"
    if args.command in ("backtest", "all"):
        backtest(snapshots, results)
    if args.command in ("predict", "all"):
        if not results.exists():
            parser.error("Run backtest first or use the all command.")
        model = json.loads(results.read_text(encoding="utf-8"))["selected"]
        now = features(orders, END)
        estimates = forecast(training(snapshots, END), now, only=model)[model]
        if not np.isfinite(estimates).all() or (estimates < 0).any():
            raise ValueError("Invalid forecast.")
        output = args.out / "predictions.csv"
        now.select("customer").with_columns(pl.Series("predicted_gbp", estimates)).write_csv(output)
        print(f"Wrote {now.height} forecasts for [{END}, {END + MONTH}) to {output}")


if __name__ == "__main__":
    main()
