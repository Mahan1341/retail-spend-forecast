"""Usage: python -m experiments [all|3|4|5|stability|predict|report] --year 2011"""

import argparse
import os

for key in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "5" if key == "POLARS_MAX_THREADS" else "1")


def main():
    from . import common, stability, stage3, stage4, stage5

    p = argparse.ArgumentParser(description="Temporal evaluation on UCI Online Retail")
    p.add_argument(
        "step",
        choices=["all", "3", "4", "5", "stability", "predict", "report"],
        nargs="?",
        default="all",
    )
    p.add_argument("--year", type=int, choices=[2011, 2010], default=2011)
    args = p.parse_args()
    y = args.year
    if args.step in ("all", "3"):
        common.prepare(y)
        stage3.run(y)
    if args.step in ("all", "4"):
        stage4.run(y)
    if args.step in ("all", "5"):
        stage5.run(y)
    if args.step in ("all", "stability"):
        stability.run(y)
    if args.step in ("all", "predict") and y == 2011:
        from .predict import run

        run()
    if args.step == "report":
        from .report import run

        run()


if __name__ == "__main__":
    main()
