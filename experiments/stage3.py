import json

import numpy as np

from .common import add, folder, panels, predict_parts, record, save
from .data import history, origins
from .products import customer_profile, matched_permutation, product_state, quantity_check


def run(year, controls=True):
    _, items, frames = panels(year)
    root = folder(year)
    check = quantity_check(items)
    print("Quantity and 30-day repeats", check, flush=True)
    (root / "quantity.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    enriched = {}
    neutral = {}
    shuffled = {}
    basic = {}
    for day, base in frames.items():
        state = product_state(history(items, day), day)
        state.write_parquet(root / f"state-{day}.parquet")
        sku = customer_profile(state)
        sku.write_parquet(root / f"sku-{day}.parquet")
        enriched[day] = add(base, sku)
        if controls:
            basic[day] = add(
                base,
                sku.select("customer", "catalog_width", "returning_share", "max_visits", "reach"),
            )
            neutral[day] = add(base, sku.drop("qty_relative", "qty_personal", "qty_due"))
            shuffled[day] = add(base, matched_permutation(base, sku))
    all_folds = {}
    for d in origins(year)[-5:]:
        prob, size = predict_parts(frames, d)
        frame = frames[d]
        models = {"base": record(frame, prob, size)}
        variants = {"sku": enriched}
        if controls:
            variants.update({"no_qty": neutral, "shuffled": shuffled, "breadth": basic})
        for name, panel in variants.items():
            p, _ = predict_parts(panel, d, size)
            models[name] = record(frame, p, size)
        all_folds[d] = models
        print("stage 3", d, flush=True)
    save(year, "stage3", all_folds)
    if year == 2011:
        from pathlib import Path

        file = Path("artifacts/metrics.json")
        if file.exists():
            ref = json.loads(file.read_text())["folds"]
            got = json.loads((root / "stage3.json").read_text())
            assert np.allclose(
                [v["rmsle"]["hurdle"] for v in ref],
                [v["base"]["rmsle"] for v in got.values()],
                atol=1e-6,
                rtol=0,
            )
