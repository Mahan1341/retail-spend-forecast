"""Fit all alternatives through 8 Dec 2011. Export point forecasts locally only."""

import numpy as np
import polars as pl

from retail.models import blend_parts
from retail.windows import END, features

from .common import add, folder, panels, predict_parts, read_panels
from .data import history
from .products import customer_profile, product_state
from .stability import stock_panel
from .stage4 import daily_design, event_rows, fit_daily, risk_set
from .stage5 import QUANTITIES, correct_size, simulated
from .stock import neighbours


def run():
    orders, items, base = panels(2011)
    sku = read_panels(2011, base, "sku")
    neutral = {t: f.drop(QUANTITIES) for t, f in sku.items()}
    mc = stock_panel(2011, neutral)
    examples = [
        event_rows(daily_design(orders, f, t), risk_set(orders, f, t)) for t, f in sku.items()
    ]
    today = features(orders, END).with_columns(pl.lit(None, dtype=pl.Float64).alias("target"))
    base[END] = today
    state = product_state(history(items, END), END)
    sku[END] = add(today, customer_profile(state))
    neutral[END] = sku[END].drop(QUANTITIES)
    paths = simulated(state, neighbours(state), True, 700 + END.toordinal())
    mc[END] = add(neutral[END], paths).with_columns(
        pl.col(c).clip(0) for c in paths.columns if c != "customer"
    )
    p, z = predict_parts(base, END)
    p3, _ = predict_parts(sku, END, z)
    p3n, _ = predict_parts(neutral, END, z)
    _, survival = fit_daily(examples, daily_design(orders, sku[END], END), True)
    p5, _ = predict_parts(mc, END, z)
    z5 = correct_size(mc, END)
    result = today.select("customer")
    for name, pred, amount in [
        ("base", p, z),
        ("sku", p3, z),
        ("no_qty", p3n, z),
        ("hazard", 1 - survival, z),
        ("stock", p5, z5),
    ]:
        result = result.with_columns(
            pl.Series(name + "_probability", pred),
            pl.Series(name + "_gbp", blend_parts(pred, amount)),
        )
    vals = result.drop("customer").to_numpy()
    if (
        not np.isfinite(vals).all()
        or vals.min() < 0
        or result["customer"].n_unique() != len(result)
    ):
        raise ValueError("Invalid forecast")
    path = folder(2011) / "forecast_2011-12-09.csv"
    result.write_csv(path)
    print(path, len(result))
