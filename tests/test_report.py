"""Audit the aggregate reference report without downloading customer data."""

import csv
import json
from pathlib import Path
from statistics import mean

import pytest

from experiments.report import write_csv

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_export_matches_reference(tmp_path):
    reference = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    path = tmp_path / "report.csv"
    write_csv(reference, path)
    assert path.read_text() == (RESULTS / "rolling_metrics.csv").read_text()


@pytest.mark.parametrize("year", ["2011", "2010"])
def test_periods_and_averages(year):
    data = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))[year]
    with (RESULTS / "rolling_metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["year"] == year]
    assert len(rows) == 60
    assert len({(r["start"], r["model"]) for r in rows}) == len(rows)
    for name, result in data["averages"].items():
        group = [r for r in rows if r["model"] == name]
        assert [int(r["customers"]) for r in group] == data["counts"]
        assert [r["start"] for r in group] == list(data["metrics"])
        errors = [float(r["rmsle"]) for r in group]
        deltas = [float(r["delta_vs_base"]) for r in group]
        assert mean(errors) == pytest.approx(result["mean"])
        assert mean(deltas) == pytest.approx(result["delta"])
        assert sum(d < 0 for d in deltas) == result["wins"]
