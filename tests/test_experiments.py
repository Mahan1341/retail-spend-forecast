from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from experiments.analysis import bootstrap, gate
from experiments.data import ENDS, history, origins
from experiments.products import customer_profile, matched_permutation, product_state
from experiments.stage4 import COVARIATES, daily_design, distribution, event_rows, risk_set
from experiments.stock import bundles, conditional_risk, neighbours, simulate

D = date(2020, 7, 1)


def lines():
    # Buyer 1 repeats in 20 days, buyer 2 never repeats, 3 is too recent.
    rows = [
        (1, "a", -61, 2),
        (1, "a", -41, 3),
        (1, "b", -41, 4),
        (2, "a", -31, 6),
        (3, "a", -30, 7),
        (3, "b", -9, 3),
        (2, "a", 0, 20),
        (9, "b", 1, 500),
    ]
    return pl.DataFrame(
        {
            "customer": [v[0] for v in rows],
            "sku": [v[1] for v in rows],
            "day": [D + timedelta(days=v[2]) for v in rows],
            "qty": [v[3] for v in rows],
            "value": [v[3] * 100 for v in rows],
            "holiday": [False] * len(rows),
        }
    )


def profiles():
    return product_state(history(lines(), D), D)


def test_disjoint_calendar():
    assert ENDS[2010] <= date(2010, 12, 1) < origins(2011)[0]
    for year in ENDS:
        dates = origins(year) + [ENDS[year]]
        assert len(dates) == 11
        assert all((b - a).days == 30 for a, b in zip(dates[:-1], dates[1:], strict=True))


def test_repeat_rates_exclude_self_and_incomplete_windows():
    s = profiles().filter(pl.col("sku") == "a")
    assert s["repeat_30"].to_list() == pytest.approx([1 / 21, 2 / 21, 2 / 22])
    assert s["repeat_14"].to_list() == pytest.approx([1 / 22] * 3)


def test_future_purchase_cannot_change_features_or_graph():
    a = profiles()
    b = product_state(lines().head(6), D)
    assert_frame_equal(a, b)
    assert_frame_equal(customer_profile(a), customer_profile(b))
    np.testing.assert_allclose(neighbours(a), neighbours(b))
    with pytest.raises(ValueError):
        product_state(lines(), D)


def test_quantity_permutation_preserves_marginals_and_dates():
    a, b = history(lines(), D), history(lines(), D, True)
    assert_frame_equal(a.drop("qty"), b.drop("qty"))
    assert_frame_equal(
        a.select("sku", "qty").sort("sku", "qty"), b.select("sku", "qty").sort("sku", "qty")
    )


def test_swap_moves_profiles_and_preserves_cohort():
    frame = pl.DataFrame(dict(customer=[1, 2, 3], recency=[2, 2, 2], orders=[4, 5, 6]))
    profile = pl.DataFrame(dict(customer=[1, 2, 3], f=[2, 4, 6]))
    got = matched_permutation(frame, profile)
    assert sorted(got["f"]) == [2, 4, 6]
    assert (got["f"] != profile["f"]).all()


def test_discrete_risk_set_stops_after_first_order():
    orders = pl.DataFrame(
        {
            "customer": [1, 1, 2, 3, 4],
            "day": [
                D,
                D + timedelta(days=2),
                D + timedelta(days=29),
                D + timedelta(days=30),
                D - timedelta(days=1),
            ],
        }
    )
    times = risk_set(orders, pl.DataFrame({"customer": [1, 2, 3, 4]}), D)
    np.testing.assert_array_equal(times, [0, 29, 30, 30])
    x, y = event_rows(np.arange(120)[:, None], times)
    assert len(x) == 91 and y.sum() == 2
    assert x[y == 1].ravel().tolist() == [0, 59]


def test_no_future_or_target_in_day_matrix():
    orders = lines()
    frame = pl.DataFrame(
        {"customer": [1, 2, 3], "target": [2, 1, 0], **{c: [1, 1, 1] for c in COVARIATES}}
    )
    x = daily_design(orders, frame, D)
    y = daily_design(orders.head(6), frame.with_columns(pl.lit(999).alias("target")), D)
    np.testing.assert_allclose(x, y)
    assert x.shape[0] == 90


def test_probability_conservation():
    h = np.array([[0.2, 0.3, 0.5], [1.0, 0.0, 1.0], [0, 0, 0]])
    mass, none = distribution(h)
    np.testing.assert_allclose(none, [0.28, 0, 1])
    np.testing.assert_allclose(mass[0], [0.2, 0.24, 0.28])
    np.testing.assert_allclose(mass.sum(axis=1) + none, 1.0)
    with pytest.raises(ValueError):
        distribution(np.array([[np.inf]]))


def test_conditional_reorder():
    assert conditional_risk(10, 25, 0, 30) == 0
    assert conditional_risk(20, 35, 0.6, 0) == 0
    assert 0 < conditional_risk(20, 35, 0.6, 14) < conditional_risk(20, 35, 0.6, 30) < 1


def test_basket_shares_and_paths():
    s = profiles()
    groups = bundles(s, neighbours(s))
    assert groups.filter(pl.col("customer") == 1).height == 1
    mc = simulate(groups, draws=111)
    assert_frame_equal(mc, simulate(groups, draws=111))
    assert (mc["risk7"] <= mc["risk14"]).all() and (mc["risk14"] <= mc["risk30"]).all()
    assert (mc["early_value"] <= mc["mid_value"]).all()
    assert np.isfinite(mc.to_numpy()).all()
    assert mc.filter(pl.col("customer") == 1)["mc_multi"].item() == 0


def test_zero_hazard_means_no_simulated_spend():
    g = bundles(profiles(), neighbours(profiles())).with_columns(
        pl.lit(0.0).alias(c) for c in ("h7", "h14", "h30")
    )
    mc = simulate(g)
    assert (mc["mc_log"] == 0).all() and (mc["risk30"] == 0).all()


def test_cluster_bootstrap_preserves_paired_predictions():
    block = (np.arange(12), np.tile(np.arange(12)[:, None], (1, 2)))
    draws = bootstrap([block, block])
    np.testing.assert_allclose(draws[:, 0], draws[:, 1])
    assert np.std(draws[:, 0]) > 0


def test_selection_rule():
    assert gate(np.array([-0.008] * 4 + [0.0]))
    assert not gate(np.array([-0.008] * 4 + [0.0001]))
    assert not gate(np.array([-0.004] * 5))
