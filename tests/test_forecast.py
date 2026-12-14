from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from retail.models import blend_parts, forecast, rmsle
from retail.source import fetch, invoices
from retail.windows import END, EVALUATE, MONTH, ORIGINS, features, labelled, training

DAY = date(2021, 3, 5)


def orders(*items):
    return pl.DataFrame(
        {
            "customer": [c for c, _, _ in items],
            "invoice": [str(i) for i in range(len(items))],
            "day": [DAY + timedelta(days=d) for _, d, _ in items],
            "value": [100 * value for _, _, value in items],
            "units": [1] * len(items),
        }
    )


def test_cleaning_preserves_real_lines_and_excludes_credits():
    rows = pl.DataFrame(
        {
            "CustomerID": [1, 1, 2, 3, 4, 5, None],
            "InvoiceDate": [DAY] * 7,
            "InvoiceNo": ["A", "A", "C1", "D", "E", "F", "G"],
            "Quantity": [2, 3, 4, -1, 1, 0, 7],
            "UnitPrice": [1.01, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        }
    )
    bill = invoices(rows)
    assert bill.height == 1
    assert bill["value"].item() == 502
    assert bill["units"].item() == 5


def test_changed_future_does_not_change_features_or_population():
    past = orders((1, -3, 10), (2, -1, 4))
    future = orders((1, 0, 999), (3, 1, 3))
    assert_frame_equal(features(past, DAY), features(pl.concat([past, future]), DAY))


def test_window_includes_first_day_excludes_day_30_and_keeps_nonbuyers():
    data = orders((1, -1, 50), (2, -2, 5), (1, 0, 2), (1, 29, 3), (1, 30, 70), (3, 4, 41))
    sample = labelled(data, DAY, DAY + MONTH)
    assert sample["customer"].to_list() == [1, 2]
    assert sample["target"].to_list() == [5, 0]
    assert sample["last_30"].to_list() == [50, 5]


def test_monthly_features_have_disjoint_intervals():
    data = orders(
        (1, -91, 128),
        (1, -90, 64),
        (1, -61, 32),
        (1, -60, 16),
        (1, -31, 8),
        (1, -30, 4),
        (1, -1, 2),
        (1, 0, 1),
    )
    row = features(data, DAY).row(0, named=True)
    assert (row["last_30"], row["prior_30"], row["earlier_30"]) == (6, 24, 96)


def test_partial_window_rejected():
    with pytest.raises(ValueError, match="Incomplete"):
        labelled(orders((1, -5, 2)), DAY, DAY + timedelta(days=29))


def test_only_mature_labels_used():
    frames = {DAY - timedelta(days=i): pl.DataFrame({"age": [i]}) for i in (0, 29, 30, 60)}
    assert training(frames, DAY)["age"].to_list() == [60, 30]


def test_evaluation_calendar():
    assert all(a + MONTH == b for a, b in zip(ORIGINS[:-1], ORIGINS[1:], strict=True))
    assert len(EVALUATE) == 5 and EVALUATE[-1] + MONTH == END


@pytest.mark.parametrize("bad", [[-1.0], [np.nan], [np.inf], [], [4, 3]])
def test_invalid_predictions(bad):
    with pytest.raises(ValueError):
        rmsle([1], bad)


def test_hurdle_combines_in_log_space():
    assert blend_parts(0.5, np.log(9)) == pytest.approx(2)
    assert rmsle([0, 3], [0, 0]) == pytest.approx(np.log(4) / np.sqrt(2))


def test_digest_check_offline(tmp_path):
    cached = tmp_path / "online-retail.zip"
    cached.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="unexpected archive"):
        fetch(cached)


def test_training_and_prediction_use_numeric_features_only():
    sample = [(i, -1 - i, i + 1) for i in range(1, 40)]
    sample.extend((i, 1, i + 2) for i in range(1, 40, 2))
    table = labelled(orders(*sample), DAY, DAY + MONTH)
    output = forecast(table, table.drop("target"))
    assert set(output) == {"constant", "repeat", "direct", "hurdle", "rfm"}
    for pred in output.values():
        assert pred.shape == (39,)
        assert np.isfinite(pred).all() and (pred >= 0).all()
