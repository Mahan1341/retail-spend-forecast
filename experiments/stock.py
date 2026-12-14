"""Virtual stock experiment. No physical inventory is observed.

Group SKUs by the last day on which they were replenished together. Model each
group's first depletion time conditional on surviving up to a forecast origin.
Different groups can reorder within the same month.
"""

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix


def neighbours(state, k=16):
    """Cosine similarity on a time-local, inverse-popularity weighted bipartite graph.

    A row receives gap information from nearby customers only for shared SKUs.
    Sparse blocks bound peak memory, including at the later origins.
    """
    _, row = np.unique(state["customer"].to_numpy(), return_inverse=True)
    _, col = np.unique(state["sku"].to_numpy(), return_inverse=True)
    n, m = int(row.max() + 1), int(col.max() + 1)
    if n == 1:
        return state["sku_gap"].to_numpy()
    weight = np.log1p(n / state["buyers"].to_numpy()) * np.sqrt(state["visits"].to_numpy())
    scale = np.sqrt(np.bincount(row, weights=weight**2))
    graph = csr_matrix(((weight / scale[row]).astype("float32"), (row, col)), shape=(n, m))
    k = min(k, n - 1)
    values = []
    ids = []
    for a in range(0, n, 256):
        block = (graph[a : a + 256] @ graph.T).toarray()
        j = np.arange(len(block))
        block[j, a + j] = 0
        top = np.argpartition(-block, k - 1, axis=1)[:, :k]
        values.append(np.take_along_axis(block, top, axis=1))
        ids.append(top)
    adjacent = csr_matrix(
        (np.vstack(values).ravel(), (np.repeat(np.arange(n), k), np.vstack(ids).ravel())),
        shape=(n, n),
    )
    gap = state["gap"].to_numpy()
    known = np.isfinite(gap)
    gaps = csr_matrix((gap[known], (row[known], col[known])), shape=(n, m))

    def on_edges(matrix):
        return np.asarray(matrix[row, col]).ravel()

    total = on_edges(adjacent @ gaps)
    evidence = on_edges(adjacent @ gaps.sign())
    return (total + 0.4 * state["sku_gap"].to_numpy()) / (evidence + 0.4)


def conditional_risk(age, cycle, repeat, horizon):
    """Defective log-logistic renewal law. Some SKUs will never be purchased again."""

    def survival(t):
        return 1 - repeat + repeat / (1 + (t / cycle) ** 1.65)

    return 1 - survival(age + horizon) / survival(age)


def bundles(state, peer_gap, quantity=True):
    """Approximate latent stock cover with historical order intervals and batch size."""
    if len(peer_gap) != len(state):
        raise ValueError("Missing neighbour intervals")
    own = state["gap"].to_numpy()
    visits = state["visits"].to_numpy().astype(float)
    repeat = (np.clip(2 * state["repeat_60"].to_numpy(), 0.02, 0.85) * 2 + visits - 1) / (
        visits + 1
    )
    scale = (2 * peer_gap + (visits - 1) * np.nan_to_num(own)) / (visits + 1)
    if quantity:
        # Typical replenishment quantity blends individual and market information.
        typical = np.sqrt(state["usual"].to_numpy() * state["typical"].to_numpy())
        scale = scale * np.sqrt(np.clip(state["qty"].to_numpy() / typical, 0.16, 6.25))
    scale = np.clip(scale, 3, 200)
    age = state["age"].to_numpy()
    horizons = [7, 14, 30]
    risks = {f"h{h}": -np.log1p(-conditional_risk(age, scale, repeat, h)) for h in horizons}
    lines = state.select("customer", "last", "cost").with_columns(
        *[pl.Series(k, v) for k, v in risks.items()], pl.Series("relative_age", age / scale)
    )
    # Pool joint restocks between perfectly coupled and independent depletion.
    return (
        lines.group_by("customer", "last")
        .agg(
            *[(0.70 * pl.col(k).max() + 0.30 * pl.col(k).sum()).alias(k) for k in risks],
            (pl.col("cost").sum() / 100).alias("pounds"),
            pl.col("relative_age").median().alias("age_ratio"),
        )
        .sort("customer", "last")
    )


def simulate(groups, draws=384, seed=711):
    """Simulate shared basket shocks. Each bundle can be replenished once in 30 days.

    Uniform thresholds on the cumulative incidence curve couple 7, 14 and 30 day
    events. The same thresholds and price shocks are reused across ablations.
    """
    if draws < 2:
        raise ValueError("At least two paths required")
    customers, starts = np.unique(groups["customer"].to_numpy(), return_index=True)
    if not groups["customer"].is_sorted():
        raise ValueError("Bundles must be sorted by shopper")
    hazards = groups.select("h7", "h14", "h30").to_numpy()
    if (hazards < 0).any() or (np.diff(hazards, axis=1) < -1e-10).any():
        raise ValueError("Cumulative risk cannot decrease")
    chance = -np.expm1(-hazards)
    costs = groups["pounds"].to_numpy()
    exact = -np.expm1(-np.add.reduceat(hazards, starts, axis=0))
    rng = np.random.default_rng(seed)
    sums = np.zeros((len(starts), draws))
    counts = np.zeros_like(sums)
    early = np.zeros(len(starts))
    middle = np.zeros(len(starts))
    for a in range(0, draws, 48):
        b = min(draws, a + 48)
        u = rng.random((len(groups), b - a))
        trigger = u < chance[:, 2:3]
        # Joint bundle cost fluctuates around the historical per-SKU basket estimate.
        shock = rng.lognormal(-0.5 * 0.45**2, 0.45, size=trigger.shape)
        amount = shock * costs[:, None]
        early += np.add.reduceat((amount * (u < chance[:, 0:1])).sum(axis=1), starts)
        middle += np.add.reduceat((amount * (u < chance[:, 1:2])).sum(axis=1), starts)
        sums[:, a:b] = np.add.reduceat(trigger * amount, starts, axis=0)
        counts[:, a:b] = np.add.reduceat(trigger, starts, axis=0, dtype=np.int32)
    logs = np.log1p(sums)
    hits = (counts > 0).sum(axis=1)
    fallback = np.log1p(np.maximum.reduceat(costs, starts))
    positive_log = np.divide(logs.sum(axis=1), hits, out=fallback.copy(), where=hits > 0)
    return pl.DataFrame(
        {
            "customer": customers,
            "risk7": exact[:, 0],
            "risk14": exact[:, 1],
            "risk30": exact[:, 2],
            "mc_log": logs.mean(axis=1),
            "mc_sd": logs.std(axis=1),
            "early_value": np.log1p(early / draws),
            "mid_value": np.log1p(middle / draws),
            "mc_positive": positive_log,
            "mc_count": counts.mean(axis=1),
            "mc_multi": (counts >= 2).mean(axis=1),
            "cover": np.maximum.reduceat(groups["age_ratio"].to_numpy(), starts),
        }
    )
