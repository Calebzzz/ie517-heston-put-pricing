# Learning the Early Exercise Premium for American Put Pricing under the Heston Model

IE 517 research code and synthetic data. The experiment uses 10,000 matched American and European put prices. All three pricing routes are evaluated on the same 2,000 held-out contracts.

| Route | American price estimate |
| --- | --- |
| A (Direct) | A single machine learning model predicts the American price. |
| B (Premium) | The QuantLib European reference price plus a machine learning premium estimate. |
| C (Two Models) | A machine learning European price estimate plus the shared premium estimate used in B. |

A and B reuse the selected configurations and model seed from the original run. The script reconstructs the initial training and validation order and checks its predictions against the archive. C tunes the second model on the 2,000-row validation set, with eight candidates per family and European price RMSE as the criterion. Both C components fit only the training set. All American accuracy comparisons use the same 2,000 contracts and model-based American price labels.

## Reproduction

Use Python 3.13 and run these commands from the repository root. The first workflow uses the archived synthetic prices and Direct/Premium selections, refits the selected models, tunes the European component, and reproduces the three-route analysis. The supplied CSVs record the original run.

```bash
python -m pip install -r requirements.txt
python extension.py --out rerun/extension_results
python premium_figure.py --out rerun/training_premiums.png
```

To regenerate prices and repeat all tuning from scratch, use a separate output directory:

```bash
python generate.py --out rerun/full/data
python experiment.py --data rerun/full/data --out rerun/full/results
python extension.py --base rerun/full --out rerun/full/extension_results
python premium_figure.py --base rerun/full --out rerun/full/training_premiums.png
```

The recorded run used Python 3.13.13 on Apple M1. On Apple Silicon, XGBoost needs an OpenMP runtime. If your Conda environment supplies it and the XGBoost wheel cannot find it, set `DYLD_FALLBACK_LIBRARY_PATH` to the environment’s `lib` directory. Use `generate.py --workers N` to adjust pricing parallelism. For comparable timings, run the benchmark in isolation. Timing depends on platform and workload.

## Data and initial fits

- `data/heston_puts.csv` contains the row ID, six model inputs, matched European price, raw finite-difference American price, bound-corrected American price, and premium. Strike and prices are in dollars per underlying unit. Maturity is in years and rates are decimals. The input order is `K, T, r, v0, sigma, rho`.
- `data/grid_check.csv` records the 60 pilot contracts and prices from three American grids. `data/generation.json` records the settings, seeds, and bound corrections.
- `results/split.csv` records the 6,000/2,000/2,000 split. `results/validation.csv` reports the 48 initial trials and `results/experiment.json` gives the selected settings and premium tercile cutoffs.
- `results/test_predictions.csv` stores the original seed-42 Direct and Premium predictions. `results/metrics.csv` includes the additional-seed runs and exercise-value baselines. Its timing columns are from the initial two-route benchmark. The paper uses the later timings in `extension_results/timing.csv` for all routes.
- `results/training_summary.csv` and `results/training_spearman.csv` describe the training sample.

## Output files

| File in `extension_results/` | What it measures |
| --- | --- |
| `accuracy.csv` | American pricing errors in dollars, plus counts below the European price and immediate exercise value |
| `groups.csv` | Errors within premium groups, using the original training-set thresholds |
| `paired_intervals.csv` | Relative RMSE reductions and paired percentile intervals from 2,000 test-row resamples. Positive means the alternative reduces RMSE |
| `components.csv` | The two component errors for C and their cross term |
| `timing.csv` | Median and interquartile range in milliseconds for the same 1,000 contracts. Each path is warmed up and timed 12 times in rotating order on one thread |
| `european_validation.csv` and `european_selected.csv` | The 24 validation trials for the European component, plus the three selected configurations |
| `predictions.csv` | Reference prices and all individual test-set predictions |
| `european_numerics.csv` | Default integration, adaptive integration, and COS calculations on the 60 original pilot contracts in the same row order as `data/grid_check.csv` |
| `american_fine_grid.csv` and `american_fine_grid_metrics.csv` | Original and finer-grid American prices on 20 test contracts per premium group, with comparisons based on frozen predictions |

Cached timing assumes the matching European price array is already in memory. The live path includes serial QuantLib calls and model inference. C runs both model components. All four paths exclude training time, external data access and I/O.

In C, the row-level American pricing error is the sum of the European and premium errors. Accordingly, the combined MSE is the European MSE plus the premium MSE plus twice the average product of the two errors. A negative cross term indicates partial cancellation in aggregate. A has only one output, so the same attribution is unavailable for A. The paired intervals assess test-contract variation under fixed models and a fixed synthetic sampling process. The finer-grid comparison uses only 60 revalued contracts and both grid calculations are numerical approximations.

## Results from this run

### Held-out American put pricing

RMSE is in cents per unit of the underlying. Each percentage compares the alternative with A within the same model family.

| Model | A RMSE (¢) | B RMSE (¢) | C RMSE (¢) | B reduction vs A | C increase vs A |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 3.32 | 1.84 | 3.70 | 44.7% | 11.4% |
| Random Forest | 22.24 | 8.32 | 24.59 | 62.6% | 10.6% |
| XGBoost | 13.01 | 5.94 | 14.62 | 54.4% | 12.4% |

### Inference timing on Apple M1

| Model | A (ms) | B with European prices in memory (ms) | B computing European prices live (ms) | C (ms) |
| --- | ---: | ---: | ---: | ---: |
| MLP | 0.82 | 1.99 | 1,453.58 | 2.78 |
| Random Forest | 66.02 | 65.05 | 1,518.08 | 130.95 |
| XGBoost | 4.58 | 9.45 | 1,449.32 | 13.82 |

B is most attractive when a matching European estimate is already available. Direct MLP gives the lowest latency and the lowest error among the three direct models. C is much faster than B live and materially less accurate than B. Each C implementation also had greater overall RMSE and latency than its corresponding A implementation.

For C, European component RMSE was greater than premium component RMSE for all three models. The MLP component RMSEs were 3.40 and 1.84 cents. The aggregate cross term was negative for all three models, indicating some cancellation, although the American RMSE still increased when the learned European component replaced the QuantLib reference. This describes the two fitted components in C. A predicts the total price in one output.

The comparison measures approximation to numerical Heston prices in the original synthetic domain. A market data study would address a different question.

On the supplementary 60-contract test subset (20 per premium group), the 95th percentile absolute difference between production and finer American prices was 0.85 cents. Relative to the finer prices, B continued to beat A for all three families. On this small subset, the C vs A ordering was different from the full test set for Random Forest and XGBoost, even under the production grid. The full 2,000-contract comparison is the basis for the overall C vs A result.
