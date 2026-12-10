"""Compare direct and residual Heston put regressors on one held-out split."""
import argparse
import itertools
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import scipy
import joblib
import xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from generate import FEATURES, european_price

SEEDS = (42, 101, 517)
FAMILIES = ("MLP", "Random Forest", "XGBoost")


def grid(family):
    if family == "MLP":
        return [dict(hidden_layer_sizes=(width, width), learning_rate_init=lr, alpha=alpha)
                for width, lr, alpha in itertools.product((64, 128), (.001, .003), (.0001, .001))]
    if family == "Random Forest":
        return [dict(n_estimators=trees, max_depth=depth, min_samples_leaf=leaf)
                for trees, depth, leaf in itertools.product((120, 240), (12, None), (1, 4))]
    return [dict(n_estimators=trees, max_depth=depth, learning_rate=lr)
            for trees, depth, lr in itertools.product((350, 650), (3, 6), (.05, .10))]


def prediction(model, x, eu, target):
    estimate = model(x)
    return estimate + eu if target == "Premium" else estimate


def fit(family, config, seed, x, y, xv, yv):
    start = perf_counter()
    if family == "MLP":
        input_scale = StandardScaler().fit(x)
        target_scale = StandardScaler().fit(y[:, None])
        train = input_scale.transform(x)
        val = input_scale.transform(xv)
        label = target_scale.transform(y[:, None]).ravel()
        model = MLPRegressor(**config, random_state=seed, solver="adam", batch_size=128)
        best_score, best_model, best_epoch = np.inf, None, 0
        # Keep the weights from the best validation epoch.
        for epoch in range(1, 301):
            model.partial_fit(train, label)
            raw = target_scale.inverse_transform(model.predict(val)[:, None]).ravel()
            score = rmse(raw - yv)
            if score < best_score - 1e-6:
                best_score, best_epoch = score, epoch
                best_model = ([w.copy() for w in model.coefs_], [b.copy() for b in model.intercepts_])
            if epoch - best_epoch >= 30:
                break
        model.coefs_, model.intercepts_ = best_model

        def predict(values):
            scaled = model.predict(input_scale.transform(values))
            return target_scale.inverse_transform(scaled[:, None]).ravel()
    else:
        best_epoch = None
        if family == "Random Forest":
            model = RandomForestRegressor(**config, random_state=seed, n_jobs=1)
        else:
            model = xgboost.XGBRegressor(**config, random_state=seed, tree_method="hist", n_jobs=1,
                                         objective="reg:squarederror", verbosity=0)
        model.fit(x, y)
        predict = model.predict
    return predict, perf_counter() - start, best_epoch


def rmse(error):
    return float(np.sqrt(np.mean(error**2)))


def metrics(error):
    return dict(rmse=rmse(error), mae=float(np.mean(np.abs(error))),
                bias=float(error.mean()), p95_abs=float(np.quantile(np.abs(error), .95)))


def timed(predict, x, eu, target):
    # Benchmark the same 1,000 contracts for both paths on a single core.
    x, eu = x[:1000], eu[:1000]

    def run(cached):
        base = eu
        if target == "Premium" and not cached:
            base = np.fromiter(map(european_price, x), float, count=len(x))
        return prediction(predict, x, base, target)

    benchmark = run(False)
    if not np.allclose(benchmark, run(True), atol=1e-10, rtol=1e-10):
        raise ValueError("Live European pricing disagrees with stored values")
    result = {}
    for cached in (True, False):
        elapsed = []
        for _ in range(7):
            start = perf_counter()
            run(cached)
            elapsed.append(1000 * (perf_counter() - start))
        label = "cached" if cached else "end_to_end"
        result[f"{label}_ms"] = float(np.median(elapsed))
        result[f"{label}_iqr_ms"] = float(np.subtract(*np.quantile(elapsed, [.75, .25])))
    return result


def bootstrap(direct, premium, rng):
    idx = rng.integers(0, len(direct), size=(2000, len(direct)))
    improvement = 1 - np.sqrt(np.mean(premium[idx]**2, axis=1) / np.mean(direct[idx]**2, axis=1))
    return [float(v) for v in 100 * np.quantile(improvement, [.025, .975])]


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data / "heston_puts.csv", float_precision="round_trip")
    x = df[list(FEATURES)].to_numpy()
    eu = df.european.to_numpy()
    y = df.american.to_numpy()
    premium = df.premium.to_numpy()
    intrinsic = np.maximum(x[:, 0] - 100, 0)
    assert len(df) == 10_000 and df.row_id.is_unique and np.isfinite(df.to_numpy()).all()
    assert not df.duplicated(list(FEATURES)).any() and (eu >= 0).all()
    assert (y >= np.maximum(eu, intrinsic)).all() and (y <= x[:, 0]).all()
    assert np.allclose(eu + premium, y)
    development, test = train_test_split(np.arange(len(df)), test_size=2000, random_state=42)
    train, val = train_test_split(development, test_size=2000, random_state=43)
    splits = np.full(len(df), "train", dtype=object)
    splits[val], splits[test] = "validation", "test"
    pd.DataFrame({"row_id": df.row_id, "split": splits}).to_csv(args.out / "split.csv", index=False)
    cutoffs = np.quantile(premium[train], [1 / 3, 2 / 3])
    groups = np.searchsorted(cutoffs, premium[test], side="left")
    labels = ("Low", "Middle", "High")
    validation, summary, grouped = [], [], []
    pr = pd.DataFrame({"row_id": df.row_id.iloc[test], "actual": y[test], "european": eu[test],
                       "premium_group": np.asarray(labels)[groups]})
    choices = {}
    for family in FAMILIES:
        for target in ("Direct", "Premium"):
            key = f"{family} / {target}"
            dest = y if target == "Direct" else premium
            trials = []
            for trial, spec in enumerate(grid(family), 1):
                model, seconds, epoch = fit(family, spec, 42, x[train], dest[train], x[val], dest[val])
                score = rmse(prediction(model, x[val], eu[val], target) - y[val])
                trials.append((score, trial, spec, model, seconds, epoch))
                validation.append(dict(model=family, target=target, trial=trial, validation_rmse=score,
                                       seconds=seconds, best_epoch=epoch, parameters=json.dumps(spec)))
            score, trial, spec, model, seconds, epoch = min(trials, key=lambda row: row[:2])
            choices[key] = dict(trial=trial, parameters=spec, validation_rmse=score, best_epoch=epoch)
            print(f"{key}: validation RMSE {score:.5f}, trial {trial}", flush=True)
            for seed in SEEDS:
                if seed != 42:
                    model, seconds, epoch = fit(family, spec, seed, x[train], dest[train], x[val], dest[val])
                pred = prediction(model, x[test], eu[test], target)
                err = pred - y[test]
                timing = timed(model, x[test], eu[test], target) if seed == 42 else {}
                summary.append(dict(model=family, target=target, seed=seed, fit_seconds=seconds,
                                    best_epoch=epoch, below_eu=int((pred < eu[test]).sum()),
                                    below_intrinsic=int((pred < intrinsic[test]).sum()), **metrics(err), **timing))
                if seed == 42:
                    pr[key] = pred
                    grouped.extend(dict(model=family, target=target, group=name, n=int((groups == i).sum()),
                                        **metrics(err[groups == i])) for i, name in enumerate(labels))
    for label, pred in (("European", eu[test]), ("European or intrinsic", np.maximum(eu[test], intrinsic[test]))):
        summary.append(dict(model=label, target="Baseline", seed=42, **metrics(pred - y[test])))
    rng = np.random.default_rng(110)
    comparisons = []
    for family in FAMILIES:
        direct, residual = (pr[f"{family} / {t}"].to_numpy() - y[test] for t in ("Direct", "Premium"))
        comparisons.append(dict(model=family, rmse_reduction_pct=100 * (1 - rmse(residual) / rmse(direct)),
                                ci95=bootstrap(direct, residual, rng)))
    xtrain = df.iloc[train]
    eda = xtrain[[*FEATURES, "american", "european", "premium"]].describe(percentiles=[.01, .25, .5, .75, .99]).T
    eda.to_csv(args.out / "training_summary.csv")
    xtrain[[*FEATURES, "premium", "american"]].corr(method="spearman").to_csv(args.out / "training_spearman.csv")
    for name, rows in (("validation", validation), ("metrics", summary), ("groups", grouped)):
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)
    pr.to_csv(args.out / "test_predictions.csv", index=False)
    hardware = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            details = subprocess.check_output(["system_profiler", "SPHardwareDataType", "-json"],
                                              text=True, stderr=subprocess.DEVNULL, timeout=10)
            host = json.loads(details)["SPHardwareDataType"][0]
            hardware = host.get("chip_type") or host.get("cpu_type") or hardware
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
            pass
    (args.out / "experiment.json").write_text(json.dumps(dict(
        choices=choices, comparisons=comparisons, cutoffs=cutoffs.tolist(), train_zero_premium=int((premium[train] == 0).sum()),
        train_near_zero=int((premium[train] <= .01).sum()), feller_violations=int((x[:, 4]**2 >= .16).sum()),
        exact_input_duplicates=0, split_sizes=[len(train), len(val), len(test)], seeds=SEEDS,
        tuning_trials_per_arm=8, timing_batch=1000, timing_repeats=7,
        hardware=hardware, platform=platform.platform(), python=platform.python_version(),
        versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__, joblib=joblib.__version__,
                      xgboost=xgboost.__version__),
    ), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args)
