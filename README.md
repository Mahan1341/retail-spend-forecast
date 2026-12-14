# Forecasting 30-day customer spend

[По-русски](README.ru.md) · [Explore the interactive comparison](https://mahan1341.github.io/retail-spend-forecast/?lang=en) · [Results by date](results/rolling_metrics.csv) · [Model comparisons](results/evaluation.json)

![Change in RMSLE for each 30-day period. Nine decreases and one small increase.](figures/comparison-en.svg)

**Does knowing what a customer bought help predict what they’ll spend next month?** Two customers can have similar order histories while only one keeps coming back for the same items. Adding product-level features to a CatBoost classifier reduced mean RMSLE by **0.22% in 2011** and **0.29% in 2010**.

The most informative check was to shuffle those features among customers with similar order counts and recency. The advantage disappeared in both years.

## The prediction

At the start of each period, predict gross spend in GBP over the next 30 days for each customer with at least one previous purchase. Customers who place no orders get a target of zero. Only 23–34% ordered again in any one evaluation period.

The 2011 sample contains 18,491 eligible invoices from 4,337 customers. Of those customers, 1,494 placed just one order in the full sample. The median invoice was £303.04 and the 99th percentile was £3,845.45. These [distributions](research/profile.py) motivate a model that handles zeros separately and scores errors on a log scale.

1. A [CatBoost classifier](experiments/common.py) estimates purchase probability `p`. The baseline uses order frequency, recency, basket size and spend history.
2. A separate regressor estimates `m = E[log(1 + spend) | spend > 0, history]` on customers who ordered.
3. The prediction is `expm1(max(0, p × m))`. It targets squared log error. Summing these individual forecasts would generally underestimate expected gross revenue.

The [SKU variant](experiments/products.py) adds product histories **only to the classifier**. Features include personal reorder intervals, product reach and the fraction of other buyers who reorder within 7, 14, 30 or 60 days. Each rate excludes the customer being scored and buyers without enough follow-up time. Customer IDs are join keys only.

## Which changes helped?

Mean RMSLE over five dates per year, with equal weight per date. Lower is better. Wins count periods with lower error than the baseline.

| Model | 2011 | 2010 | Wins |
|:--|--:|--:|--:|
| Order history, baseline | 2.39358 | 2.43050 | — |
| **Product history (SKU)** | **2.38830** | **2.42335** | **9/10** |
| SKU without three added quantity features | 2.38540 | 2.42332 | 8/10 |
| Shuffled product profiles | 2.39560 | 2.43099 | 4/10 |
| Daily purchase hazard | 2.39358 | 2.43200 | 4/10 |
| Calibrated stock simulation | 2.38641 | 2.42461 | 9/10 |
| Raw stock simulation | 2.69074 | 2.74894 | 0/10 |

The SKU model missed once, by 0.00058 RMSLE in the period starting 2 October 2010. The comparison rule required an average reduction of at least 0.005, wins on four of five dates and no loss on the last date in **each** year. Dropping the three quantity features lowered the mean slightly in 2010 but won only three periods that year.

The [daily hazard model](experiments/stage4.py) follows each shopper until the first purchase or day 30. Its estimates of purchase timing did little for monthly spend.

The [simulation](experiments/stock.py) borrows information about reorder intervals from up to 16 shoppers with similar baskets and draws 384 scenarios per customer. Inventory levels are unobserved. [Calibration](experiments/stage5.py) helped, but the difference from SKU changed sign across years. Both paired intervals for that difference include zero. **SKU is the simpler choice** for these data.

## How much confidence to place in the result

| Period | Mean change in RMSLE, SKU minus baseline | 95% paired interval |
|:--|--:|--:|
| 2011, development | −0.00528 | [−0.01038, −0.00033] |
| 2010, retrospective check | −0.00715 | [−0.01184, −0.00266] |

- Each run uses ten [cutoffs](experiments/data.py) 30 days apart. The first five provide initial training examples. Before each of the next five predictions, training expands to include only [completed target periods](retail/windows.py).
- The first run uses 1 December 2010 through 8 December 2011. The last, incomplete day is excluded. The earlier run uses 1 December 2009 through 30 November 2010 with the [same modelling code](results/frozen.json). Both samples come from one retailer. Dates are disjoint, though customers can recur.
- The [paired bootstrap](experiments/analysis.py) resamples customers 2,000 times within each year, keeping all dates for each shopper together. It holds the calendar and fitted predictions fixed. The intervals do not account for model selection, retraining or future seasonality.
- The table uses classifier seed 17. Across [five classifier seeds](experiments/stability.py), SKU had lower mean RMSLE than the baseline in both years. Those runs reuse the same customers and dates.

## Reproduce the study

Run from the repository root in an activated Python 3.10–3.12 virtual environment. The first run downloads two UCI archives and verifies their SHA-256 digests.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m experiments all --year 2011
python -m experiments all --year 2010
python -m experiments report
```

Compare `artifacts/rolling_metrics.csv` with the [120 reference rows](results/rolling_metrics.csv). The [JSON report](results/evaluation.json) also contains confidence intervals, customer segments and seed checks. The final unscored forecast starts on 9 December 2011 and stays local in `artifacts/study-2011/forecast_2011-12-09.csv`.

For the initial benchmarks and exploratory distributions, run `python -m retail` and then `python -m research.profile`. These produce separate local files. The test suite runs without downloading the data.

## Data

Daqing Chen, UCI Machine Learning Repository. [Online Retail](https://doi.org/10.24432/C5BW33) (2015) and [Online Retail II](https://doi.org/10.24432/C5CG6D) (2012), both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pipeline filters transactions to identified customers and positive quantities and prices, excludes cancellations and aggregates lines into purchases. Returns do not offset earlier spend. The repository includes aggregate results only.
