import numpy as np
import pytest

from retail.evaluation import paired_interval, select_model


def test_select_model_averages_periods_equally():
    rows = [
        {"customers": 1, "rmsle": {"rfm": 0.1, "direct": 0.5, "hurdle": 0.6}},
        {"customers": 1000, "rmsle": {"rfm": 0.7, "direct": 0.4, "hurdle": 0.8}},
    ]
    name, means = select_model(rows)
    assert name == "rfm"
    assert means["rfm"] == pytest.approx(0.4)


def test_paired_bootstrap_keeps_rows_aligned():
    actual = np.array([10, 0, 27, 4])
    a = np.array([0, 0, 31, 98])
    assert paired_interval(actual, a, a) == [0, 0]
    assert paired_interval(actual, actual, actual + 1)[1] < 0
