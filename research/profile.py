"""Reproduce the aggregate exploration. Run from the project root after python -m retail."""

import json
from datetime import timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRegressor

from retail.models import PARAMS, blend_parts, rmsle
from retail.source import fetch, invoices
from retail.windows import END, EVALUATE, MONTH, ORIGINS, labelled, training

OUT = Path("artifacts")
ARCHIVE = Path("data/online-retail.zip")
CUT = EVALUATE[-1]


def quantiles(x):
    return np.quantile(x, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1]).tolist()


def clean():
    fetch(ARCHIVE)
    with ZipFile(ARCHIVE) as src:
        raw = pl.read_excel(
            src.read("Online Retail.xlsx"),
            infer_schema_length=None,
            schema_overrides={"StockCode": pl.String, "InvoiceNo": pl.String},
        )
    raw = raw.with_columns(
        pl.col("InvoiceDate").dt.date().alias("day"),
        (pl.col("Quantity") * (pl.col("UnitPrice") * 100).round(0).cast(pl.Int64)).alias("pence"),
    )
    identified = raw.drop_nulls("CustomerID")
    cancel = identified.filter(pl.col("InvoiceNo").str.starts_with("C"))
    sales = identified.filter(
        ~pl.col("InvoiceNo").str.starts_with("C"), pl.col("Quantity") > 0, pl.col("UnitPrice") > 0
    )
    analyzed = sales.filter(pl.col("day") < END)
    purchases = invoices(raw)
    orders = purchases.filter(pl.col("day") < END)
    pos = raw.filter(
        ~pl.col("InvoiceNo").str.starts_with("C"), pl.col("Quantity") > 0, pl.col("UnitPrice") > 0
    )
    # Sensitivity only, not a reconstruction of actual return links.
    keys = ["CustomerID", "day", "StockCode", "UnitPrice", "abs_qty"]
    q = pl.col("Quantity").abs().alias("abs_qty")
    opposite = cancel.filter(pl.col("day") < END).with_columns(q).select(keys).unique()
    paired = analyzed.with_columns(q).join(opposite, on=keys, how="semi")
    dup = analyzed.unique()
    total = analyzed["pence"].sum()
    cdays = orders.group_by("customer").agg(
        pl.len().alias("n"),
        pl.col("day").n_unique().alias("days"),
        pl.col("value").sum().alias("total"),
    )
    visits = orders.select("customer", "day").unique().sort("customer", "day")
    gaps = visits.with_columns(
        pl.col("day").diff().over("customer").dt.total_days().alias("gap")
    ).drop_nulls()
    weeks = gaps.filter(pl.col("gap") <= 90)["gap"].to_numpy()
    # Keep every gap inside its original calendar week bucket (1..7, 8..14, ...).
    # Compare multiples of seven to the actual popularity of that weekday
    # in the feasible seven-day interval for all OTHER customers combined.
    daily = dict(visits.group_by("day").len().iter_rows())
    seen = set(visits.iter_rows())
    base = []
    actual = []
    for who, day, span in gaps.filter(pl.col("gap") <= 84).iter_rows():
        week_end = day + timedelta(days=(-span) % 7)
        if week_end >= END:
            continue
        window = [week_end - timedelta(days=i) for i in range(7)]
        week = [daily.get(d, 0) - int((who, d) in seen) for d in window]
        if sum(week) > 0:
            base.append(week[0] / sum(week))
            actual.append(int(span % 7 == 0))
    days = visits.group_by(pl.col("day").dt.weekday()).len().sort("day")
    # Define a holiday product proxy using only the description of each transaction.
    holiday = (
        pl.col("Description")
        .str.to_uppercase()
        .str.contains(r"CHRISTMAS|XMAS|SANTA|REINDEER|ADVENT|SNOWMAN")
        .fill_null(False)
    )
    items = analyzed.with_columns(holiday.alias("holiday")).rename(
        {"CustomerID": "customer", "StockCode": "sku"}
    )
    timeline = []
    for period, group in items.group_by(pl.col("day").dt.strftime("%Y-%m").alias("period")):
        timeline.append(
            dict(
                month=period[0],
                days=group["day"].n_unique(),
                buyers=group["customer"].n_unique(),
                invoices=group["InvoiceNo"].n_unique(),
                revenue=group["pence"].sum() / 100,
                holiday=group.filter(pl.col("holiday"))["pence"].sum() / group["pence"].sum(),
            )
        )
    result = dict(
        start=str(raw["InvoiceDate"].min()),
        end=str(raw["InvoiceDate"].max()),
        rows=raw.height,
        exact_dups=raw.height - raw.n_unique(),
        null=raw["CustomerID"].null_count(),
        unknown_sales_share=1 - sales["pence"].sum() / pos["pence"].sum(),
        customers=identified["CustomerID"].n_unique(),
        cancel_rows=raw.filter(pl.col("InvoiceNo").str.starts_with("C")).height,
        cancellations=cancel["InvoiceNo"].n_unique(),
        negatives=raw.filter(pl.col("Quantity") < 0).height,
        cheap=raw.filter(pl.col("UnitPrice") <= 0).height,
        missing_desc=raw["Description"].null_count(),
        allpaid=sales.height,
        allorders=purchases.height,
        allusers=purchases["customer"].n_unique(),
        rows_used=analyzed.height,
        orders=orders.height,
        users=cdays.height,
        items=analyzed["StockCode"].n_unique(),
        countries=analyzed["Country"].n_unique(),
        uk=analyzed.filter(pl.col("Country") == "United Kingdom").height / analyzed.height,
        gross=total / 100,
        duplicate_lines=analyzed.height - dup.height,
        dup_sensitivity=1 - dup["pence"].sum() / total,
        pair_n=paired.height,
        pair_gross=paired["pence"].sum() / 100,
        pair_share=paired["pence"].sum() / total,
        max_invoice=orders["value"].max() / 100,
        invoice_q=quantiles(orders["value"].to_numpy() / 100),
        cust_q=quantiles(cdays["total"].to_numpy() / 100),
        n_q=quantiles(cdays["n"].to_numpy()),
        one_order=cdays.filter(pl.col("n") == 1).height,
        one_visit=cdays.filter(pl.col("days") == 1).height,
        weekly_actual=np.mean(actual),
        weekly_ref=np.mean(base),
        weekly_n=len(actual),
        gap_q=quantiles(gaps["gap"].to_numpy()),
        gap_n=len(gaps),
        weekday=days.to_dicts(),
        week90=[int((weeks % 7 == r).sum()) for r in range(7)],
        gap_hist=np.histogram(weeks, bins=np.arange(1, 92))[0].tolist(),
        cust_top=cdays.sort("total", descending=True)
        .head(int(np.ceil(cdays.height * 0.01)))["total"]
        .sum()
        / total,
        months=sorted(timeline, key=lambda r: r["month"]),
    )
    return result, items, orders, paired


def fit(train, frame, expected):
    y = np.log1p(train["target"].to_numpy())
    positive = y > 0
    fields = frame.drop("customer", "target").columns
    x = train.select(fields).to_numpy(order="c")
    now = frame.select(fields).to_numpy(order="c")
    p = CatBoostClassifier(**PARAMS).fit(x, positive.astype(int)).predict_proba(now)[:, 1]
    z = CatBoostRegressor(**PARAMS).fit(x[positive], y[positive]).predict(now)
    actual = frame["target"].to_numpy()
    pred = blend_parts(p, z)
    score = rmsle(actual, pred)
    if abs(score - expected) > 1e-5:
        raise RuntimeError(f"Different fitted score {score} vs {expected}")
    err = (np.log1p(actual) - np.log1p(pred)) ** 2
    return frame.with_columns(
        pl.Series("p", p),
        pl.Series("z", z),
        pl.Series("msle", err),
        pl.Series("pred", pred),
        (pl.col("target") > 0).alias("bought"),
    )


def summarize(g, full):
    a = g["target"].to_numpy()
    return dict(
        n=len(g),
        buyers=int((a > 0).sum()),
        rate=np.mean(a > 0),
        p=g["p"].mean(),
        rmsle=np.sqrt(g["msle"].mean()),
        share=g["msle"].sum() / full["msle"].sum(),
        gross_share=g["target"].sum() / full["target"].sum(),
    )


def groups(df, field, bounds):
    out = []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        g = df.filter(pl.col(field).is_between(lo, hi, closed="left"))
        out.append(summarize(g, df) if len(g) else None)
    return out


def overlap_control(past, future, frame):
    """Keep actual future baskets fixed. Rotate histories among similar buyers.

    All evaluation labels here are strictly diagnostic. Matching uses UK status,
    historical assortment size and recency. Ignore tiny strata in both arms.
    """
    from scipy.sparse import csr_matrix

    buyers = (
        frame.filter(pl.col("bought"))
        .join(
            past.group_by("customer").agg(
                pl.col("sku").n_unique().alias("width"),
                (pl.col("Country").sort_by("day").last() == "United Kingdom").alias("uk"),
            ),
            on="customer",
            how="inner",
        )
        .sort("customer")
        .with_columns(
            pl.col("width").cut([10, 25, 50, 100, 200, 400]).alias("size"),
            pl.col("recency").cut([30, 90]).alias("age"),
        )
        .with_columns(pl.len().over("uk", "size", "age").alias("k"))
        .filter(pl.col("k") >= 5)
        .with_row_index("index")
    )
    index = buyers.select("customer", "index")
    catalogue = (
        pl.concat([past["sku"], future["sku"]]).unique().sort().to_frame().with_row_index("j")
    )

    def matrix(data):
        x = (
            data.join(index, on="customer", how="inner")
            .join(catalogue, on="sku", how="inner")
            .group_by("index", "j")
            .agg(pl.col("pence").sum())
        )
        return csr_matrix(
            (x["pence"].to_numpy(), (x["index"].to_numpy(), x["j"].to_numpy())),
            shape=(buyers.height, catalogue.height),
        )

    historical = matrix(past).sign()
    targets = matrix(future)
    denom = float(targets.sum())

    def compare(prior):
        shared = targets.multiply(prior)
        return [float((shared.getnnz(axis=1) > 0).mean()), float(shared.sum() / denom)]

    true = compare(historical)
    groups = sorted(
        [g["index"].to_numpy() for _, g in buyers.group_by("uk", "size", "age")], key=lambda a: a[0]
    )
    rng = np.random.default_rng(413)
    samples = []
    for _ in range(100):
        swap = np.arange(buyers.height)
        for g in groups:
            ids = rng.permutation(g)
            swap[ids] = np.roll(ids, 1)
        samples.append(compare(historical[swap]))
    return dict(
        n=len(buyers),
        actual=true,
        control=np.mean(samples, axis=0).tolist(),
        control_range=np.quantile(samples, [0.025, 0.975], axis=0).tolist(),
    )


def refill_features(past, day):
    """Past-only score: did peers re-buy this SKU within 30 days of first observing it?"""
    past = past.filter(pl.col("day") < day, pl.col("sku").str.contains(r"^\d{5}"))
    pairs = (
        past.select("customer", "sku", "day")
        .unique()
        .group_by("customer", "sku")
        .agg(
            pl.col("day").min().alias("first"),
            pl.col("day").sort().get(1, null_on_oob=True).alias("second"),
        )
        .with_columns((pl.col("first") < day - MONTH).cast(pl.Int64).alias("mature"))
        .with_columns(
            (
                ((pl.col("second") - pl.col("first")).dt.total_days() <= 30)
                .fill_null(False)
                .cast(pl.Int64)
                * pl.col("mature")
            ).alias("again")
        )
    )
    signals = (
        pairs.with_columns(
            (pl.col("mature").sum().over("sku") - pl.col("mature")).alias("n"),
            (pl.col("again").sum().over("sku") - pl.col("again")).alias("r"),
        )
        .with_columns(((pl.col("r") + 1) / (pl.col("n") + 20)).alias("smoothed"))
        .group_by("customer")
        .agg(pl.col("smoothed").mean().alias("score"))
    )
    return signals


def refill_probe(past, frame, day):
    signals = refill_features(past, day)
    data = frame.join(signals, on="customer").with_columns(
        pl.col("recency").cut([14, 30, 60, 90, 180]).alias("r"),
        pl.col("orders").cut([1, 3, 7]).alias("f"),
    )
    rows = []
    for _, g in data.group_by(["r", "f"]):
        if len(g) < 24:
            continue
        q1, q3 = np.quantile(g["score"], [0.25, 0.75])
        if q1 >= q3:
            continue
        lo, hi = g.filter(pl.col("score") <= q1), g.filter(pl.col("score") >= q3)
        rows.append(
            [len(g), lo["bought"].mean(), hi["bought"].mean(), lo["p"].mean(), hi["p"].mean()]
        )
    arr = np.array(rows)
    low, high, plow, phigh = np.average(arr[:, 1:], weights=arr[:, 0], axis=0)
    return dict(
        n=int(arr[:, 0].sum()),
        low=low,
        high=high,
        plow=plow,
        phigh=phigh,
        gap=high - low - phigh + plow,
    )


def products(items, frame, day):
    # For each item in a shopper's last basket day, how many *other* customers
    # bought it recently? Count each shopper once per SKU and time block.
    past = items.filter(pl.col("day") < day)
    basket = (
        past.filter(pl.col("day") == pl.col("day").max().over("customer"))
        .select("customer", "sku")
        .unique()
    )
    for name, lo, hi in [("recent", 0, 14), ("prior", 14, 42)]:
        touched = (
            past.filter(
                pl.col("day").is_between(
                    day - timedelta(days=hi), day - timedelta(days=lo), closed="left"
                )
            )
            .select("customer", "sku")
            .unique()
        )
        others = touched.group_by("sku").len(name=name)
        basket = (
            basket.join(others, on="sku", how="left")
            .join(touched.with_columns(pl.lit(1).alias("self")), on=["customer", "sku"], how="left")
            .with_columns(
                (
                    (pl.col(name).fill_null(0).cast(pl.Int32) - pl.col("self").fill_null(0))
                    / (touched["customer"].n_unique() - pl.col("self").fill_null(0))
                ).alias(name)
            )
            .drop("self")
        )
    social = (
        basket.with_columns(
            ((pl.col("recent") + 0.003) / (pl.col("prior") + 0.003)).log().alias("lift")
        )
        .group_by("customer")
        .agg(pl.col("lift").mean())
    )
    compare = frame.join(social, on="customer")
    # Compare upper/lower quartiles inside cohorts matched on recency and invoice count.
    compare = compare.with_columns(
        pl.col("recency").cut([14, 30, 60, 90, 180]).alias("r"),
        pl.col("orders").cut([1, 3, 7]).alias("f"),
    )
    part = []
    for _, g in compare.group_by(["r", "f"]):
        if len(g) < 24:
            continue
        lo, hi = np.quantile(g["lift"], [0.25, 0.75])
        if lo >= hi:
            continue
        cold = g.filter(pl.col("lift") <= lo)
        hot = g.filter(pl.col("lift") >= hi)

        def res(a):
            return a["bought"].mean() - a["p"].mean()

        part.append([len(g), cold["bought"].mean(), hot["bought"].mean(), res(cold), res(hot)])
    arr = np.array(part)
    a = np.average(arr[:, 1:], weights=arr[:, 0], axis=0)
    future = items.filter(pl.col("day").is_between(day, day + MONTH, closed="left")).join(
        frame.select("customer"), on="customer", how="semi"
    )
    # Exclude non-product accounting codes (postage, manual fees, etc.) from this probe.
    physical = pl.col("sku").str.contains(r"^\d{5}")
    prior = (
        past.filter(physical)
        .group_by("customer", "sku")
        .agg(pl.col("day").n_unique().alias("visits"))
    )
    repeated = future.join(prior, on=["customer", "sku"], how="inner")
    recur = repeated.filter(pl.col("visits") >= 2)
    return dict(
        matched=int(arr[:, 0].sum()),
        control=overlap_control(past.filter(physical), future.filter(physical), frame),
        refill=refill_probe(past.filter(physical), frame, day),
        groups=len(arr),
        low=a[0],
        high=a[1],
        residual_gap=a[3] - a[2],
        repeat_sku=repeated["pence"].sum() / future["pence"].sum(),
        repeat_people=repeated["customer"].n_unique() / future["customer"].n_unique(),
        twice_sku=recur["pence"].sum() / future["pence"].sum(),
        twice_people=recur["customer"].n_unique() / future["customer"].n_unique(),
        recurrence_loss=frame.join(repeated.select("customer"), on="customer", how="semi")[
            "msle"
        ].sum()
        / frame["msle"].sum(),
        holiday=future.filter(pl.col("holiday"))["pence"].sum() / future["pence"].sum(),
    )


def describe(items, orders, paired, frame, day):
    y = frame["target"].to_numpy()
    a = y[y > 0]
    p = frame["p"].to_numpy()
    z = frame["z"].to_numpy()
    # Only for error attribution. These values cannot be used for validation or prediction.
    log_y = np.log1p(y)
    best_log_shift = np.mean(log_y - p * z)
    k = int(np.ceil(len(a) * 0.01))
    top = frame.sort("target", descending=True).head(k)
    boundary = day + MONTH
    future = orders.filter(pl.col("day").is_between(day, boundary, closed="left"))
    known = future.join(frame.select("customer"), on="customer", how="semi")
    stats = products(items, frame, day)
    stats.update(summarize(frame, frame))
    stats.update(
        dict(
            start=str(day),
            best_log_shift=best_log_shift,
            oracle_shift=rmsle(y, np.expm1(np.maximum(0, p * z + best_log_shift))),
            n_low_p_buyers=len(frame.filter(pl.col("bought"), pl.col("p") < 0.3)),
            low_prob_buy=summarize(frame.filter(pl.col("bought"), pl.col("p") < 0.3), frame),
            end=str(boundary - timedelta(days=1)),
            positive_q=quantiles(a),
            positive_avg=a.mean(),
            positive_sum=a.sum(),
            p0=(y == 0).mean(),
            brier=np.mean((p - (y > 0)) ** 2),
            oracle=rmsle(y, blend_parts(y > 0, z)),
            hist=np.histogram(a, bins=[0, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, np.inf])[
                0
            ].tolist(),
            top=summarize(top, frame),
            no_buy=summarize(frame.filter(~pl.col("bought")), frame),
            cold=1 - known["value"].sum() / future["value"].sum(),
            cold_n=future["customer"].n_unique() - known["customer"].n_unique(),
            recency=groups(frame, "recency", [1, 8, 15, 31, 61, 91, 181, 1000]),
            frequency=groups(frame, "orders", [1, 2, 4, 8, 16, 10000]),
            prob=groups(frame, "p", [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]),
            single_buy=summarize(frame.filter(pl.col("orders") == 1, pl.col("bought")), frame),
            long_buy=summarize(frame.filter(pl.col("recency") > 90, pl.col("bought")), frame),
            same_day_reversed=paired.filter(pl.col("day").is_between(day, boundary, closed="left"))
            .join(frame.select("customer"), left_on="CustomerID", right_on="customer", how="semi")[
                "pence"
            ]
            .sum()
            / 100,
        )
    )
    return stats


def main():
    report, items, orders, paired = clean()
    models = json.loads((OUT / "metrics.json").read_text())
    frames = {t: labelled(orders, t, END) for t in ORIGINS}
    augmented = {
        t: df.join(refill_features(items, t), on="customer", how="left", validate="1:1")
        .with_columns(pl.col("score").fill_null(0.05))
        .sort("customer")
        for t, df in frames.items()
    }
    diags = []
    for day, metric in zip(EVALUATE, models["folds"], strict=True):
        table = fit(training(frames, day), frames[day], metric["rmsle"]["hurdle"])
        diag = describe(items, orders, paired, table, day)
        # Single feature sensitivity check only. Freeze the conditional amount model.
        train = training(augmented, day)
        cols = train.drop("customer", "target").columns
        x = train.select(cols).to_numpy(order="c")
        labels = (train["target"].to_numpy() > 0).astype(int)
        xp = augmented[day].select(cols).to_numpy(order="c")
        observed = table["target"].to_numpy()
        assert cols[-1] == "score"
        scores = []
        for seed in [17, 37, 57, 77, 97]:
            pair = {}
            for name, end in [("base", -1), ("extra", None)]:
                options = {**PARAMS, "random_seed": seed}
                model = CatBoostClassifier(**options).fit(x[:, :end], labels)
                p = model.predict_proba(xp[:, :end])[:, 1]
                pair[name] = rmsle(observed, blend_parts(p, table["z"].to_numpy()))
                pair[name + "_brier"] = np.mean((p - (observed > 0)) ** 2)
            scores.append({"seed": seed, **pair})
        assert abs(scores[0]["base"] - diag["rmsle"]) < 1e-6
        diag["probe"] = scores
        print(day, round(diag["rate"], 4), round(diag["p"], 4), round(diag["rmsle"], 5))
        diags.append(diag)
    report.update(periods=diags, models=models)
    (OUT / "profile.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
