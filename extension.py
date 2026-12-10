"""Compare a fixed premium model with numerical and learned European inputs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import QuantLib as ql
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from experiment import FAMILIES, bootstrap, fit, grid, metrics, rmse
from generate import FEATURES, REFERENCE, american, european, european_price, market

ROUTES = ("A", "B", "C")
SEED = 42


def fit_european(family, x, eu, train, val):
    records = []
    best = (np.inf, None)
    for trial, config in enumerate(grid(family), 1):
        predict, elapsed, epoch = fit(family, config, SEED, x[train], eu[train], x[val], eu[val])
        score = rmse(predict(x[val]) - eu[val])
        records.append(dict(model=family, trial=trial, validation_eu_rmse=score, fit_seconds=elapsed,
                            best_epoch=epoch, parameters=json.dumps(config)))
        if score < best[0]:
            best = score, predict
    winner = min(records, key=lambda row: (row["validation_eu_rmse"], row["trial"]))
    print(f"{family} European trial {winner['trial']}, validation RMSE {best[0]:.5f}", flush=True)
    return best[1], records, winner


def latency(direct, premium, learned_eu, x, eu):
    def live():
        prices = np.fromiter(map(european_price, x), dtype=float, count=len(x))
        return prices + premium(x)

    operations = {
        "A": lambda: direct(x),
        "B_cached": lambda: eu + premium(x),
        "B_live": live,
        "C": lambda: learned_eu(x).astype(np.float64, copy=False) + premium(x),
    }
    warm = {name: operation() for name, operation in operations.items()}
    np.testing.assert_allclose(warm["B_cached"], warm["B_live"], atol=1e-10, rtol=1e-10)
    names = list(operations)
    results = {name: [] for name in names}
    for repeat in range(12):
        offset = repeat % len(names)
        for name in names[offset:] + names[:offset]:
            start = perf_counter()
            operations[name]()
            results[name].append(1000 * (perf_counter() - start))
    return [
        dict(scenario=name, n=len(x), repeats=len(times), median_ms=np.median(times),
             p25_ms=np.quantile(times, .25), p75_ms=np.quantile(times, .75))
        for name, times in results.items()
    ]


def numerical_checks(data_path, test_frame, result, out):
    european_checks = []
    for row in pd.read_csv(data_path / "grid_check.csv").itertuples(index=False):
        model, payoff, expiry = market([getattr(row, key) for key in FEATURES])
        default = european(model, payoff, expiry)
        option = ql.VanillaOption(payoff, ql.EuropeanExercise(expiry))
        option.setPricingEngine(ql.AnalyticHestonEngine(model, 1e-10, 20000))
        adaptive = option.NPV()
        option.setPricingEngine(ql.COSHestonEngine(model, 20, 1024))
        european_checks.append(dict(default=default, adaptive=adaptive, cos=option.NPV()))
    pd.DataFrame(european_checks).to_csv(out / "european_numerics.csv", index=False)

    # Stratified diagnostics on a fresh finer grid for randomly selected test rows.
    rng = np.random.default_rng(20261203)
    fine_rows = []
    for group, rows in result.groupby("premium_group", sort=False):
        selected = rng.choice(rows.index.to_numpy(), size=20, replace=False)
        for index in selected:
            row = test_frame.iloc[index]
            model, payoff, expiry = market(row[list(FEATURES)].to_numpy())
            raw = american(model, payoff, expiry, REFERENCE)
            fine = max(raw, row.european, row.K - 100, 0)
            fine_rows.append(dict(index=index, row_id=int(row.row_id), premium_group=group,
                                  production=row.american, fine=fine, fine_raw=raw))
    fine = pd.DataFrame(fine_rows)
    fine.drop(columns="index").to_csv(out / "american_fine_grid.csv", index=False)
    rows = []
    for family in FAMILIES:
        for route in ROUTES:
            estimate = result.loc[fine["index"].to_numpy(), f"{family}_{route}"].to_numpy()
            rows.append(dict(model=family, route=route, n=len(fine),
                             production_rmse=rmse(estimate - fine.production.to_numpy()),
                             fine_rmse=rmse(estimate - fine.fine.to_numpy())))
    pd.DataFrame(rows).to_csv(out / "american_fine_grid_metrics.csv", index=False)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    data_path = args.base / "data"
    original = args.base / "results"
    df = pd.read_csv(data_path / "heston_puts.csv", float_precision="round_trip")
    previous = pd.read_csv(original / "test_predictions.csv", float_precision="round_trip")
    choices = json.loads((original / "experiment.json").read_text())["choices"]
    x = df[list(FEATURES)].to_numpy()
    y = df.american.to_numpy()
    eu = df.european.to_numpy()
    p = df.premium.to_numpy()
    development, test = train_test_split(np.arange(len(df)), test_size=2000, random_state=42)
    train, val = train_test_split(development, test_size=2000, random_state=43)
    assignments = pd.read_csv(original / "split.csv").set_index("row_id").split
    for indices, name in ((train, "train"), (val, "validation"), (test, "test")):
        assert (assignments.loc[df.row_id.iloc[indices]].to_numpy() == name).all()
    np.testing.assert_array_equal(df.row_id.iloc[test], previous.row_id)
    np.testing.assert_allclose(y[test], previous.actual, atol=1e-12, rtol=1e-12)
    predictions = previous[["row_id", "actual", "european", "premium_group"]].copy()
    absolute, segments, components, trials, selection, timings, pairs = [], [], [], [], [], [], []
    rng = np.random.default_rng(107)
    models = {}
    for family in FAMILIES:
        trained = []
        for target_name, target in (("Direct", y), ("Premium", p)):
            config = choices[f"{family} / {target_name}"]["parameters"]
            predictor, _, _ = fit(family, config, SEED, x[train], target[train], x[val], target[val])
            trained.append(predictor)
        direct, premium = trained
        learned_eu, records, winner = fit_european(family, x, eu, train, val)
        models[family] = (direct, premium, learned_eu)
        trials.extend(records)
        selection.append(winner)
        direct_test = direct(x[test]).astype(np.float64, copy=False)
        premium_test = premium(x[test]).astype(np.float64, copy=False)
        # Sum at reference-price precision, including XGBoost float32 predictions.
        eu_test = learned_eu(x[test]).astype(np.float64, copy=False)
        base = {"A": direct_test, "B": eu[test] + premium_test, "C": eu_test + premium_test}
        np.testing.assert_allclose(base["A"], previous[f"{family} / Direct"], atol=2e-7, rtol=2e-7)
        np.testing.assert_allclose(base["B"], previous[f"{family} / Premium"], atol=2e-7, rtol=2e-7)
        predictions[f"{family}_learned_european"] = eu_test
        predictions[f"{family}_learned_premium"] = premium_test
        errors = {route: pred - y[test] for route, pred in base.items()}
        for route, pred in base.items():
            predictions[f"{family}_{route}"] = pred
            error = errors[route]
            intrinsic = np.maximum(x[test, 0] - 100, 0)
            absolute.append(dict(model=family, route=route, n=len(test), **metrics(error),
                                 below_european=int(np.sum(pred < eu[test])),
                                 below_intrinsic=int(np.sum(pred < intrinsic))))
            for group in ("Low", "Middle", "High"):
                mask = predictions.premium_group.eq(group).to_numpy()
                segments.append(dict(model=family, route=route, group=group, n=mask.sum(),
                                     **metrics(error[mask])))
        err_eu = eu_test - eu[test]
        err_p = premium_test - p[test]
        np.testing.assert_allclose(errors["C"], err_eu + err_p, atol=1e-12, rtol=1e-12)
        eu_mse, p_mse = np.mean(err_eu**2), np.mean(err_p**2)
        cross = 2 * np.mean(err_eu * err_p)
        components.append(dict(model=family, eu_rmse=rmse(err_eu), premium_rmse=rmse(err_p),
                               eu_mae=np.mean(np.abs(err_eu)), premium_mae=np.mean(np.abs(err_p)),
                               eu_mse=eu_mse, premium_mse=p_mse, cross_term=cross,
                               combined_mse=eu_mse + p_mse + cross,
                               opposite_sign_pct=100 * np.mean(err_eu * err_p < 0)))
        for base_route, alternative in (("A", "B"), ("A", "C"), ("B", "C")):
            left, right = errors[base_route], errors[alternative]
            lo, hi = bootstrap(left, right, rng)
            pairs.append(dict(model=family, base=base_route, alternative=alternative,
                              rmse_reduction_pct=100*(1-rmse(right)/rmse(left)), ci95_low=lo, ci95_high=hi))
    print("Accuracy done. Benchmarking four inference paths.", flush=True)
    for family, predictors in models.items():
        timings.extend(dict(model=family, **row) for row in latency(*predictors, x[test[:1000]], eu[test[:1000]]))
    for name, rows in (("accuracy", absolute), ("groups", segments), ("components", components),
                       ("european_validation", trials), ("european_selected", selection),
                       ("timing", timings), ("paired_intervals", pairs)):
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)
    predictions.to_csv(args.out / "predictions.csv", index=False)
    print("Benchmark done. Checking both QuantLib reference prices.", flush=True)
    numerical_checks(data_path, df.iloc[test].reset_index(drop=True), predictions, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path("extension_results"))
    with threadpool_limits(1):
        run(parser.parse_args())
