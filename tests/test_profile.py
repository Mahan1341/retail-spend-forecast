from datetime import date, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from research.profile import refill_features


def test_reorder_score_excludes_self_future_and_immature_customers():
    day = date(2020, 3, 10)
    ids = [1, 1, 2, 2, 3, 4, 4, 5]
    offsets = [-60, -55, -31, -1, -45, -30, -5, 0]
    items = pl.DataFrame(
        {
            "sku": ["12345"] * len(ids),
            "customer": ids,
            "day": [day + timedelta(days=n) for n in offsets],
        }
    )
    scores = refill_features(items, day).sort("customer")
    assert scores["customer"].to_list() == [1, 2, 3, 4]
    # Customers 1 and 2 have an observed repeat within 30 days.
    # Customer 4 is still inside the observation window.
    assert scores["score"].to_list() == pytest.approx([2 / 22, 2 / 22, 3 / 22, 3 / 23])
    assert_frame_equal(scores, refill_features(items.head(7), day).sort("customer"))
