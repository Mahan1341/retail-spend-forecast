"""Every fit returns a paired, out-of-time prediction for every eligible customer."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRegressor

from retail.models import PARAMS, blend_parts, rmsle
from retail.windows import labelled, training

from .data import ENDS, origins, read_source


def folder(year):
    root = Path("artifacts") / f"study-{year}"
    root.mkdir(exist_ok=True, parents=True)
    return root


def prepare(year):
    root = folder(year)
    orders, items = read_source(year)
    orders.write_parquet(root / "orders.parquet")
    items.write_parquet(root / "items.parquet")
    print(year, orders.height, "orders,", orders["customer"].n_unique(), "customers", flush=True)


def panels(year):
    root = folder(year)
    orders = pl.read_parquet(root / "orders.parquet")
    items = pl.read_parquet(root / "items.parquet")
    frames = {t: labelled(orders, t, ENDS[year]) for t in origins(year)}
    return orders, items, frames


def add(frame, profile):
    result = frame.join(profile, on="customer", how="left", validate="1:1").sort("customer")
    return result.with_columns(pl.col(c).fill_null(-1) for c in profile.columns if c != "customer")


def read_panels(year, frames, key):
    return {
        d: add(f, pl.read_parquet(folder(year) / f"{key}-{d}.parquet")) for d, f in frames.items()
    }


def model_arrays(frames, d):
    train = training(frames, d)
    cols = frames[d].drop("customer", "target").columns
    x = train.select(cols).to_numpy(order="c")
    xp = frames[d].select(cols).to_numpy(order="c")
    return x, xp, train["target"].to_numpy()


def predict_parts(frames, day, size=None, seed=17):
    x, xp, y = model_arrays(frames, day)
    active = y > 0
    prob = (
        CatBoostClassifier(**{**PARAMS, "random_seed": seed})
        .fit(x, active.astype(int))
        .predict_proba(xp)[:, 1]
    )
    if size is None:
        size = CatBoostRegressor(**PARAMS).fit(x[active], np.log1p(y[active])).predict(xp)
    return prob, size


def score(table, name, prob, pred):
    y = table["target"].to_numpy()
    if not (np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()):
        raise ValueError(f"{name}: invalid probability")
    return {
        "rmsle": rmsle(y, pred),
        "brier": float(np.mean((prob - (y > 0)) ** 2)),
        "rate": float(prob.mean()),
        "actual_rate": float(np.mean(y > 0)),
    }


def record(frame, prob, amount, pred=None):
    if pred is None:
        pred = blend_parts(prob, amount)
    return frame.select("customer", "target").with_columns(
        pl.Series("p", prob), pl.Series("amount", amount), pl.Series("pred", pred)
    )


def save(year, stage, all_folds):
    root = folder(year)
    metrics = {}
    for day, models in all_folds.items():
        metrics[str(day)] = {}
        for name, table in models.items():
            metrics[str(day)][name] = score(
                table, name, table["p"].to_numpy(), table["pred"].to_numpy()
            )
            table.write_parquet(root / f"oof-{name}-{day}.parquet")
        print(
            day, " ".join(f"{n}={v['rmsle']:.6f}" for n, v in metrics[str(day)].items()), flush=True
        )
    (root / f"{stage}.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )


def read_oof(year, day, name="base"):
    return pl.read_parquet(folder(year) / f"oof-{name}-{day}.parquet")


def size_at(year, d, frame):
    ref = read_oof(year, d)
    assert ref.select("customer", "target").equals(frame.select("customer", "target"))
    return ref["amount"].to_numpy()
