"""Discrete time to the next active day. Stop a training spell after its first event."""

import numpy as np
import polars as pl
from catboost import CatBoostClassifier

from retail.models import PARAMS
from retail.windows import MONTH

from .common import panels, read_panels, record, save, size_at
from .data import origins

DAYS = MONTH.days
# Day-of-week effects shared by both variants. The full model also learns individual habits.
COVARIATES = [
    "recency",
    "orders",
    "spent",
    "shopping_days",
    "tenure",
    "basket_mean",
    "last_30",
    "prior_30",
    "earlier_30",
    "order_rate",
    "catalog_width",
    "peer_30",
    "personal_cycle",
    "returning_share",
    "reach",
    "qty_relative",
    "holiday_recent",
    "due_mass",
]


def risk_set(orders, customers, day):
    first = (
        orders.filter(pl.col("day").is_between(day, day + MONTH, closed="left"))
        .group_by("customer")
        .agg((pl.col("day").min() - day).dt.total_days().alias("time"))
    )
    times = (
        customers.select("customer")
        .join(first, on="customer", how="left", maintain_order="left")["time"]
        .fill_null(DAYS)
        .to_numpy()
    )
    return times


def daily_design(orders, frame, day):
    # No future labels are inspected even for the construction of the at-risk matrices.
    hist = (
        orders.filter(pl.col("day") < day)
        .select("customer", "day")
        .unique()
        .sort("customer", "day")
    )
    index = frame["customer"].to_numpy()
    if not np.all(np.diff(index) > 0):
        raise ValueError("Expected strictly ordered customer identifiers.")
    person = np.searchsorted(index, hist["customer"].to_numpy())
    dow = hist["day"].dt.weekday().to_numpy().astype(int) - 1
    counts = np.zeros((len(index), 7))
    np.add.at(counts, (person, dow), 1)
    shop = (counts.sum(axis=0) + 1) / (len(hist) + 7)
    pref = (counts + 4 * shop[None, :]) / (counts.sum(axis=1, keepdims=True) + 4)
    offset = np.arange(DAYS)
    weekdays = (day.weekday() + offset) % 7
    cols = frame.select(COVARIATES).to_numpy().astype("float32")
    dense = np.repeat(cols, DAYS, axis=0)

    def repeat(a):
        return np.tile(a, len(frame))

    elapsed = (frame["recency"].to_numpy()[:, None] + offset[None, :]).ravel()
    cycles = frame["personal_cycle"].to_numpy()
    cycle = np.where(cycles > 0, cycles, 30)
    relative = elapsed / np.repeat(cycle, DAYS)
    shared = np.column_stack(
        (dense, repeat(offset), repeat(weekdays), repeat(shop[weekdays]), elapsed)
    )
    personal = np.column_stack(
        (
            elapsed % 7,
            relative,
            pref[:, weekdays].ravel(),
            (pref[:, weekdays] / shop[weekdays]).ravel(),
        )
    )
    return np.column_stack((shared, personal)).astype("float32")


def event_rows(design, times):
    if design.shape[0] != len(times) * DAYS:
        raise ValueError("Inconsistent daily design")
    follow = np.arange(DAYS)[None, :]
    observed = follow <= times[:, None]
    return design[observed.ravel()], (follow == times[:, None])[observed].astype("int8")


def distribution(hazard):
    """First-event mass for days 0..29 and probability of reaching day 30."""
    if np.any(~np.isfinite(hazard)) or np.min(hazard) < 0 or np.max(hazard) > 1:
        raise ValueError("Invalid daily risk")
    survival = np.cumprod(1 - hazard, axis=1)
    mass = np.column_stack((np.ones(len(hazard)), survival[:, :-1])) * hazard
    return mass, survival[:, -1]


def fit_daily(train, now, personal):
    start = 0 if personal else 4
    x = np.concatenate([t[0] for t in train])
    y = np.concatenate([t[1] for t in train])
    options = {
        **PARAMS,
        "iterations": 100,
        "depth": 5,
        "learning_rate": 0.09,
        "thread_count": 5,
        "border_count": 48,
    }
    model = CatBoostClassifier(**options)
    model.fit(np.ascontiguousarray(x[:, : x.shape[1] - start]), y)
    daily = model.predict_proba(now[:, : now.shape[1] - start])[:, 1].reshape(-1, DAYS)
    return distribution(daily)


def run(year, controls=True):
    orders, _, frames = panels(year)
    frames = read_panels(year, frames, "sku")
    result = {}
    dates = origins(year)
    examples = []
    for d, frame in frames.items():
        design = daily_design(orders, frame, d)
        if d in dates[-5:]:
            size = size_at(year, d, frame)
            result[d] = {}
            for personal, name in (
                [(True, "hazard"), (False, "calendar")] if controls else [(True, "hazard")]
            ):
                mass, none = fit_daily(examples, design, personal)
                assert np.allclose(mass.sum(axis=1) + none, 1.0)
                table = record(frame, 1 - none, size)
                table = table.with_columns(
                    pl.Series(
                        "day_given_return",
                        mass @ np.arange(1, DAYS + 1) / np.maximum(1 - none, 1e-12),
                    )
                )
                result[d][name] = table
                print("stage 4", d, name, flush=True)
        # Consecutive origins exactly 30 days apart. Labels enter only the next fit.
        examples.append(event_rows(design, risk_set(orders, frame, d)))
    save(year, "stage4", result)
