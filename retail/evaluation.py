"""Evaluate against earlier data and reserve a final month for reporting."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from .models import forecast, rmsle
from .windows import EVALUATE, MONTH, training

CANDIDATES = ("rfm", "direct", "hurdle")


def select_model(development: list[dict]) -> tuple[str, dict[str, float]]:
    means = {
        key: float(np.mean([row["rmsle"][key] for row in development]))
        for key in development[0]["rmsle"]
    }
    return min(CANDIDATES, key=means.get), means


def paired_interval(actual, model, reference) -> list[float]:
    """Percentile interval for ΔRMSLE on one fixed period, resampling customers."""
    observed = np.log1p(actual)
    left = (np.log1p(model) - observed) ** 2
    right = (np.log1p(reference) - observed) ** 2
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(20):
        index = rng.integers(len(observed), size=(100, len(observed)))
        deltas.extend(np.sqrt(left[index].mean(axis=1)) - np.sqrt(right[index].mean(axis=1)))
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def backtest(snapshots: dict[date, pl.DataFrame], output: Path) -> dict:
    rows = []
    for day in EVALUATE:
        final = day == EVALUATE[-1]
        if final:
            selected, means = select_model(rows)

        train = training(snapshots, day)
        test = snapshots[day]
        target = test["target"].to_numpy()
        predictions = forecast(train, test.drop("target"))
        scores = {name: rmsle(target, p) for name, p in predictions.items()}
        rows.append(
            dict(
                start=day.isoformat(),
                end_exclusive=(day + MONTH).isoformat(),
                train_rows=train.height,
                customers=test.height,
                buyers=int((target > 0).sum()),
                rmsle=scores,
            )
        )
        print(day, " ".join(f"{key}={value:.5f}" for key, value in scores.items()))
        if final:
            intervals = {
                name: paired_interval(target, predictions[selected], predictions[name])
                for name in CANDIDATES
                if name != selected
            }
    result = {
        "folds": rows,
        "development_mean": means,
        "selected": selected,
        "holdout_delta_rmsle_95pct_vs": intervals,
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Selected on first four periods:", selected)
    return result
