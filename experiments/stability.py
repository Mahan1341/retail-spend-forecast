"""Sensitivity to classifier seed. Conditional amount models, graphs and paths stay fixed."""

import json

import numpy as np
import polars as pl

from retail.models import blend_parts, rmsle

from .common import add, folder, panels, predict_parts, read_oof, read_panels, size_at
from .data import origins
from .stage5 import QUANTITIES


def stock_panel(year, sku):
    inventory = {}
    for d, frame in sku.items():
        mc = pl.read_parquet(folder(year) / f"mc-{d}.parquet")
        temp = add(frame, mc)
        inventory[d] = temp.with_columns(pl.col(c).clip(0) for c in mc.columns if c != "customer")
    return inventory


def run(year):
    _, _, base = panels(year)
    sku = read_panels(year, base, "sku")
    neutral = {d: f.drop(QUANTITIES) for d, f in sku.items()}
    curves = {
        "base": base,
        "sku": sku,
        "no_qty": neutral,
        "no_holiday": {
            d: f.drop("holiday_fraction", "holiday_recent", "ordinary_refill")
            for d, f in neutral.items()
        },
        "stock": stock_panel(year, neutral),
    }
    out = {}
    for d in origins(year)[-5:]:
        ref = size_at(year, d, base[d])
        mc_amount = read_oof(year, d, "stock")["amount"].to_numpy()
        data = {}
        for seed in [17, 37, 57, 77, 97]:
            row = {}
            for name, panel in curves.items():
                amount = mc_amount if name == "stock" else ref
                if seed == 17 and name != "no_holiday":
                    p = read_oof(year, d, name)["p"].to_numpy()
                else:
                    p, _ = predict_parts(panel, d, amount, seed)
                y = base[d]["target"].to_numpy()
                row[name] = rmsle(y, blend_parts(p, amount))
            data[str(seed)] = row
        print("sensitivity", d, flush=True)
        out[str(d)] = data
    (folder(year) / "sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for key in curves:
        print(key, np.mean([r[key] for f in out.values() for r in f.values()]))
