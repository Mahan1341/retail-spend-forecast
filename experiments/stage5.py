"""Compare raw simulated spend and an out-of-time calibration of the same scenarios."""

import numpy as np
import polars as pl
from catboost import CatBoostRegressor

from retail.models import PARAMS
from retail.windows import training

from .common import add, folder, panels, predict_parts, read_panels, record, save, size_at
from .data import history, origins
from .products import product_state
from .stock import bundles, neighbours, simulate

QUANTITIES = ["qty_relative", "qty_personal", "qty_due"]


def simulated(state, peer_gap, quantity, seed):
    return simulate(bundles(state, peer_gap, quantity), seed=seed)


def correct_size(frames, d):
    """Residual to the simulated conditional log amount, fitted on matured positives."""
    train = training(frames, d).filter(pl.col("target") > 0)
    cols = train.drop("customer", "target").columns
    target = np.log1p(train["target"].to_numpy()) - train["mc_positive"].to_numpy()
    model = CatBoostRegressor(**PARAMS).fit(train.select(cols).to_numpy(order="c"), target)
    now = frames[d]
    return np.maximum(
        0, now["mc_positive"].to_numpy() + model.predict(now.select(cols).to_numpy(order="c"))
    )


def run(year, controls=True):
    _, items, base = panels(year)
    profiles = read_panels(year, base, "sku")
    variants = {"stock": {}}
    if controls:
        variants.update({"stock_flat": {}, "stock_perm": {}})
    for d, frame in profiles.items():
        state = pl.read_parquet(folder(year) / f"state-{d}.parquet")
        peer_gap = neighbours(state)
        seed = 700 + d.toordinal()
        # Keep unit counts out of the added SKU block so only the simulated
        # inventory component changes when quantities are switched or shuffled.
        customer = frame.drop(QUANTITIES)
        for key, panel in variants.items():
            this = state
            if key == "stock_perm":
                this = product_state(history(items, d, permute=True), d)
                assert this.select("customer", "sku").equals(state.select("customer", "sku"))
            mc = simulated(this, peer_gap, key != "stock_flat", seed)
            joined = add(customer, mc)
            # No SKU history means an empty stock forecast, keep the customer.
            joined = joined.with_columns(pl.col(c).clip(0) for c in mc.columns if c != "customer")
            panel[d] = joined
            if key == "stock":
                mc.write_parquet(folder(year) / f"mc-{d}.parquet")
        print("simulated", d, flush=True)
    results = {}
    for d in origins(year)[-5:]:
        size = size_at(year, d, base[d])
        result = {}
        for key, panel in variants.items():
            frame = panel[d]
            p, _ = predict_parts(panel, d, size)
            q = correct_size(panel, d)
            result[key] = record(frame, p, q)
            if key == "stock":
                result["stock_raw"] = record(
                    frame,
                    frame["risk30"].to_numpy(),
                    frame["mc_positive"].to_numpy(),
                    np.expm1(frame["mc_log"].to_numpy()),
                )
                result["stock_prob"] = record(frame, p, size)
        results[d] = result
        print("stage 5", d, flush=True)
    save(year, "stage5", results)
