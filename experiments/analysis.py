"""Compare models with paired customer-level resampling across all five dates."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .common import folder, panels, read_oof
from .data import origins

NBOOT = 2000


def bootstrap(blocks, seed=152):
    """Fixed calendar. Resample unique shoppers once per draw, keeping their full histories."""
    keys = np.unique(np.concatenate([ids for ids, _ in blocks]))
    n, m = len(keys), blocks[0][1].shape[1]
    bank = np.zeros((n, len(blocks), m + 1))
    for j, (ids, losses) in enumerate(blocks):
        index = np.searchsorted(keys, ids)
        if len(np.unique(index)) != len(index):
            raise ValueError("Repeated shopper within fold")
        bank[index, j, 0] = 1
        bank[index, j, 1:] = losses
    bank = bank.reshape(n, -1)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(NBOOT // 100):
        indices = rng.integers(n, size=(100, n))
        w = np.array([np.bincount(r, minlength=n) for r in indices], dtype=float)
        sampled = (w @ bank).reshape(100, len(blocks), m + 1)
        scores.append(np.sqrt(sampled[:, :, 1:] / sampled[:, :, :1]).mean(axis=1))
    return np.vstack(scores)


def gate(delta):
    return bool(delta.mean() <= -0.005 and (delta < 0).sum() >= 4 and delta[-1] <= 0)


def summary(year):
    root = folder(year)

    def load(f):
        return json.loads((root / (f + ".json")).read_text())

    metrics = {str(d): {} for d in origins(year)[-5:]}
    for stage in ("stage3", "stage4", "stage5"):
        for d, row in load(stage).items():
            metrics[d].update(row)
    keys = list(next(iter(metrics.values())))
    blocks = []
    cohorts = {key: [] for key in ["single", "many", "lapsed", "active"]}
    _, _, base = panels(year)
    counts = []
    for d in origins(year)[-5:]:
        frame = base[d]
        y = frame["target"].to_numpy()
        predictions = []
        for key in keys:
            oof = read_oof(year, d, key)
            assert oof.select("customer", "target").equals(frame.select("customer", "target"))
            predictions.append(oof["pred"].to_numpy())
        losses = (np.log1p(y[:, None]) - np.log1p(np.column_stack(predictions))) ** 2
        scores = np.sqrt(losses.mean(axis=0))
        assert np.allclose(scores, [metrics[str(d)][key]["rmsle"] for key in keys])
        blocks.append((frame["customer"].to_numpy(), losses))
        masks = [
            frame["orders"] == 1,
            frame["orders"] > 1,
            frame["recency"] > 90,
            frame["recency"] <= 90,
        ]
        for name, mask in zip(cohorts, masks, strict=True):
            cohorts[name].append(np.sqrt(losses[mask.to_numpy()].mean(axis=0)))
        counts.append(len(frame))
    draws = bootstrap(blocks)
    averages = {}
    for i, k in enumerate(keys):
        raw = np.array([row[k]["rmsle"] for row in metrics.values()])
        delta = raw - np.array([row["base"]["rmsle"] for row in metrics.values()])
        bound = np.quantile(draws[:, i] - draws[:, 0], [0.025, 0.975])
        averages[k] = dict(
            mean=raw.mean(),
            delta=delta.mean(),
            wins=int((delta < 0).sum()),
            low=bound[0],
            high=bound[1],
            passed=gate(delta),
            brier=np.mean([row[k]["brier"] for row in metrics.values()]),
            segments={s: np.mean(values, axis=0)[i] for s, values in cohorts.items()},
        )
    contrasts = {}
    for new, ref in [
        ("stock", "no_qty"),
        ("stock", "stock_perm"),
        ("stock", "stock_flat"),
        ("sku", "no_qty"),
        ("sku", "shuffled"),
        ("hazard", "calendar"),
        ("stock", "sku"),
    ]:
        diff = draws[:, keys.index(new)] - draws[:, keys.index(ref)]
        contrasts[new + "-" + ref] = [
            averages[new]["mean"] - averages[ref]["mean"],
            *np.quantile(diff, [0.025, 0.975]).tolist(),
        ]
    seeds = load("sensitivity")
    scores = {
        name: [
            np.mean([fold[s][name] for fold in seeds.values()])
            for s in ("17", "37", "57", "77", "97")
        ]
        for name in ("base", "sku", "no_qty", "no_holiday", "stock")
    }
    return dict(
        year=year,
        counts=counts,
        metrics=metrics,
        averages=averages,
        contrasts=contrasts,
        seed_means=scores,
        quantity=load("quantity"),
    )


def analyze():
    all_results = {}
    for year in [2011, 2010]:
        all_results[str(year)] = summary(year)
    frozen = Path("artifacts/frozen.json")
    if frozen.exists():
        for path, expected in json.loads(frozen.read_text()).items():
            assert sha256(Path(path).read_bytes()).hexdigest() == expected, path
    (Path("artifacts") / "evaluation.json").write_text(
        json.dumps(all_results, indent=2, allow_nan=False), encoding="utf-8"
    )
    return all_results


if __name__ == "__main__":
    analyze()
