"""Generate paired QuantLib Heston put prices and check grid convergence."""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import QuantLib as ql

FEATURES = ("K", "T", "r", "v0", "sigma", "rho")
LOW = np.array([80, 30 / 365, .01, .01, .10, -.8])
HIGH = np.array([120, 1, .08, .09, .35, -.2])
GRID = (100, 100, 50)
FINE = (160, 160, 80)
REFERENCE = (240, 240, 120)
DATE = ql.Date(16, 11, 2026)
DAY_COUNT = ql.Actual365Fixed()


def market(x):
    strike, maturity, rate, v0, sigma, rho = map(float, x)
    ql.Settings.instance().evaluationDate = DATE
    expiry = DATE + int(round(365 * maturity))
    risk_free = ql.YieldTermStructureHandle(ql.FlatForward(DATE, rate, DAY_COUNT))
    dividend = ql.YieldTermStructureHandle(ql.FlatForward(DATE, 0., DAY_COUNT))
    spot = ql.QuoteHandle(ql.SimpleQuote(100.))
    process = ql.HestonProcess(risk_free, dividend, spot, v0, 2., .04, sigma, rho)
    return ql.HestonModel(process), ql.PlainVanillaPayoff(ql.Option.Put, strike), expiry


def european(model, payoff, expiry):
    option = ql.VanillaOption(payoff, ql.EuropeanExercise(expiry))
    option.setPricingEngine(ql.AnalyticHestonEngine(model))
    return option.NPV()


def american(model, payoff, expiry, grid):
    option = ql.VanillaOption(payoff, ql.AmericanExercise(DATE, expiry))
    option.setPricingEngine(ql.FdHestonVanillaEngine(model, *grid))
    return option.NPV()


def european_price(x):
    return european(*market(x))


def price(task):
    x, grids = task
    model, payoff, expiry = market(x)
    e = european(model, payoff, expiry)
    return [e, *(american(model, payoff, expiry, grid) for grid in grids)]


def sample(n, rng):
    raw = rng.uniform(LOW, HIGH, (n, len(FEATURES)))
    raw[:, 1] = np.rint(raw[:, 1] * 365) / 365
    return raw


def save_csv(path, names, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(517)
    pilot = np.vstack([sample(48, rng), np.array([
        [k, t, r, v, sig, rho]
        for k in (80, 100, 120)
        for t in (30 / 365, 1.)
        for r, v, sig, rho in ((.01, .01, .35, -.8), (.08, .09, .1, -.2))
    ])])
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        prices = np.array(list(pool.map(price, [(x, (GRID, FINE, REFERENCE)) for x in pilot], chunksize=1)))
        save_csv(args.out / "grid_check.csv", (*FEATURES, "european", "grid", "fine", "reference"), np.c_[pilot, prices])
        production_grid = None
        for column, grid in ((1, GRID), (2, FINE)):
            diff = np.abs(prices[:, column] - prices[:, 3])
            if np.quantile(diff, .95) <= .02 and diff.max() <= .06:
                production_grid = grid
                break
        if production_grid is None:
            production_grid = REFERENCE
        print(f"Grid {production_grid}, pilot {len(pilot)} rows in {perf_counter()-start:.1f}s", flush=True)
        x = sample(10_000, np.random.default_rng(2026))
        rows = []
        for i, pair in enumerate(pool.map(price, [(row, (production_grid,)) for row in x], chunksize=8), 1):
            rows.append(pair)
            if i % 1000 == 0:
                print(f"{i:,} rows in {perf_counter()-start:.1f}s", flush=True)
    prices = np.array(rows)
    lower_bound = np.maximum(prices[:, 0], np.maximum(x[:, 0] - 100, 0))
    american_raw = prices[:, 1]
    # Restore a known lower bound when the FD approximation undershoots it.
    american_label = np.maximum(american_raw, lower_bound)
    save_csv(args.out / "heston_puts.csv", ("row_id", *FEATURES, "european", "american_fd", "american", "premium"),
             zip(range(len(x)), *x.T, prices[:, 0], american_raw, american_label, american_label - prices[:, 0]))
    metadata = dict(
        quantlib=ql.__version__, date=DATE.ISO(), grid=production_grid, fine_grid=FINE, reference_grid=REFERENCE,
        pilot_size=len(pilot), pilot_seed=517, data_seed=2026, workers=args.workers,
        production_rows=len(x), seconds=perf_counter()-start,
        negative_raw_premiums=int(np.sum(american_raw < prices[:, 0])),
        raw_below_intrinsic=int(np.sum(american_raw < np.maximum(x[:, 0]-100, 0))),
        corrected_labels=int(np.sum(american_raw < lower_bound)),
        max_correction=float(np.max(american_label-american_raw)),
    )
    (args.out / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
