"""Predictions are in pounds. The training objective is squared error on log1p."""

from collections.abc import Sequence

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRegressor

from .windows import RFM

PARAMS = dict(
    iterations=130,
    depth=5,
    learning_rate=0.055,
    l2_leaf_reg=6,
    random_seed=17,
    verbose=False,
    thread_count=2,
    allow_writing_files=False,
)


def rmsle(actual, estimate) -> float:
    actual, estimate = np.asarray(actual, dtype=float), np.asarray(estimate, dtype=float)
    if actual.ndim != 1 or actual.shape != estimate.shape or not len(actual):
        raise ValueError("Expected two nonempty vectors of equal length.")
    if any(not np.isfinite(x).all() or x.min() < 0 for x in (actual, estimate)):
        raise ValueError("Amounts must be nonnegative and finite.")
    return float(np.mean((np.log1p(actual) - np.log1p(estimate)) ** 2) ** 0.5)


def blend_parts(probability, conditional_log):
    """E[log(1+Y)] = P(Y>0) * E[log(1+Y) | Y>0]."""
    return np.expm1(np.maximum(0, probability * conditional_log))


def forecast(
    history: pl.DataFrame, now: pl.DataFrame, *, only: str | None = None
) -> dict[str, np.ndarray]:
    """Fit fresh estimators at a single date. IDs and outcomes are always excluded."""
    fields = [x for x in now.columns if x not in ("customer", "target")]
    y = np.log1p(history["target"].to_numpy())
    positive = y > 0
    if not positive.any() or positive.all():
        raise ValueError("Training must contain both purchases and inactive customers.")

    def matrices(columns: Sequence[str]):
        return tuple(df.select(columns).to_numpy(order="c") for df in (history, now))

    def direct(x, current):
        model = CatBoostRegressor(**PARAMS).fit(x, y)
        return np.expm1(np.maximum(model.predict(current), 0))

    if only not in {None, "rfm", "direct", "hurdle"}:
        raise ValueError(f"Unknown estimator: {only}")
    output = {}
    if only is None:
        output["repeat"] = now["last_30"].to_numpy()
        output["constant"] = np.full(now.height, np.expm1(y.mean()))
    if only in (None, "rfm"):
        output["rfm"] = direct(*matrices(RFM))
    if only in (None, "direct", "hurdle"):
        x, current = matrices(fields)
        if only in (None, "direct"):
            output["direct"] = direct(x, current)
        if only in (None, "hurdle"):
            buyer = CatBoostClassifier(**PARAMS).fit(x, positive.astype(int))
            size = CatBoostRegressor(**PARAMS).fit(x[positive], y[positive])
            probability = buyer.predict_proba(current)[:, 1]
            output["hurdle"] = blend_parts(probability, size.predict(current))
    return output
