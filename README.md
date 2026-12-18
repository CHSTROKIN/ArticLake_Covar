# ArticLake Covar

Forecast base-metal correlation and covariance matrices from LME Arrow ticks.
The pipeline reconstructs outright legs from liquid spreads, computes
Hayashi–Yoshida targets and compares graph models with econometric baselines
using minimum-variance portfolios.

## Environment

### Prerequisites
- Python 3.10 or higher
- PyTorch 2.0+

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/CHSTROKIN/ArticLake_Covar.git
   cd ArticLake_Covar
   ```

2. Set up the backtest environment with Miniconda.

   ```bash
   conda create -n artic_lake_env -c conda-forge python=3.11 pip r-base r-forecast r-sandwich r-lmtest
   conda activate artic_lake_env
   Rscript -e 'install.packages("MCS", repos="https://cloud.r-project.org")'
   python -m pip install -e ".[dev]"
   ```

Run `python -m pytest -q` from the repository root. R and MCS are needed
for the default statistical backend. Python-only runs can omit the R packages.

## Reusable Arrow cache

See the [Colab guide](docs/colab_cache.md) for staging a single raw file at a
time, choosing dates, restarting an interrupted build and running backtests.
From the repository root, with data covering the configured dates:

```bash
python scripts/prepare_cache.py --arrow_path 'dataset/*.arrow' --output .cache/prepared
python scripts/prepare_cache.py --output .cache/prepared --verify_only
python scripts/train.py --prepared_cache .cache/prepared --no-wandb --no-plot
```

The same `--prepared_cache` option works with `train_variance.py`,
`backtest_portfolio.py` and `backtest_variance.py`. The raw Arrow path is
unnecessary after preparation. Omitting the option keeps the streaming workflow.

## Training

Supply local Arrow files. The repository does not include the market dataset.
Use dates covered by your data. These examples use the final walk-forward fold.

```bash
conda activate artic_lake_env
python scripts/train.py --arrow_path 'dataset/*.arrow' --model GraphTransformer \
  --train_start 2025-04-01 --train_end 2025-12-01 \
  --test_start 2025-12-02 --test_end 2026-03-01 \
  --n_splits 10 --fold_idx -1 --no-wandb
python scripts/train_variance.py --arrow_path 'dataset/*.arrow' \
  --n_splits 10 --fold_idx -1 --no-wandb
```

Both trainers select by validation loss and restore the selected weights before
reporting test metrics. Each invocation trains one fold. Keep the test interval
independent of model and hyperparameter choices. Omit `--no-wandb` to log runs.

### Portfolio backtests

Run `python scripts/backtest_portfolio.py --help` for model flags and checkpoint
paths. Use `python scripts/backtest_variance.py --help` for volatility comparisons.
Match the asset universe, window, horizon, bar size and feature depth of the
checkpoint. Historical volatility is the default. Oracle volatility uses future
data and is only an upper-bound reference.

R handles Diebold–Mariano and Model Confidence Set tests by default. Use
`--stat_backend python` for CVXPY weights, NumPy losses and Python tests, or
`--skip_stat_tests` to skip statistical evaluation. Both backends use common
successful samples for summary tables and statistical comparisons.

## Repository guide

- `src/artic_lake/data/` reads Arrow data, reconstructs assets and caches windows.
- `src/artic_lake/models/` contains graph, volatility and econometric models.
- `src/artic_lake/training/` contains the correlation trainer and losses.
- `src/artic_lake/evaluation/` provides portfolio, volatility and statistical tools.
- `scripts/` contains runnable training, backtest and diagnostic commands.
- `tests/` covers forecast alignment, selection and benchmark calculations.
- `notebook/` and `design/` contain exploratory work and architecture notes.

See [pipeline and backtest notes](docs/pipeline_and_backtest.md) for units,
cache migration and the experiment protocol. Rebuild forecasts and retrain
before comparing against results produced with the old target boundaries.
