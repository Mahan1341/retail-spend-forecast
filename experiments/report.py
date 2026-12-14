"""Export recomputed metrics. The reference files in results/ remain unchanged."""

import csv
from pathlib import Path

from .analysis import analyze


def write_csv(data, output):
    with output.open("w", encoding="utf-8", newline="") as fp:
        log = csv.writer(fp)
        log.writerow(
            [
                "year",
                "start",
                "customers",
                "model",
                "rmsle",
                "delta_vs_base",
                "brier",
                "mean_probability",
                "observed_rate",
            ]
        )
        for year, result in data.items():
            for n, (day, scores) in zip(result["counts"], result["metrics"].items(), strict=True):
                for name, row in scores.items():
                    log.writerow(
                        [
                            year,
                            day,
                            n,
                            name,
                            row["rmsle"],
                            row["rmsle"] - scores["base"]["rmsle"],
                            row["brier"],
                            row["rate"],
                            row["actual_rate"],
                        ]
                    )


def run():
    data = analyze()
    output = Path("artifacts/rolling_metrics.csv")
    write_csv(data, output)
    print(output)
    for year, result in data.items():
        scores = result["averages"]
        for key in ["base", "sku", "no_qty", "hazard", "stock"]:
            print(year, key, f"{scores[key]['mean']:.5f}", "RMSLE")
