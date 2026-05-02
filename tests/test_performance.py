import time
import numpy as np
import pandas as pd
from artic_lake.data.processor import HayashiYoshidaEstimator


def generate_async_hf_data(n_assets=30, n_ticks=3000, missing_rate=0.6):
    """
    Generate simulated asynchronous high-frequency price data.

    Args:
        n_assets: Number of assets
        n_ticks: Total number of time ticks
        missing_rate: Data missing rate (simulates asynchrony; higher means more non-simultaneous trading)
    """
    print(f"Generating simulated data: {n_assets} assets, {n_ticks} ticks (Missing rate: {missing_rate*100}%)")
    np.random.seed(42)

    timestamps = pd.date_range('2023-01-01', periods=n_ticks, freq='S')
    returns = np.random.normal(0, 0.0005, size=(n_ticks, n_assets))
    prices = 100 * np.exp(np.cumsum(returns, axis=0))

    df = pd.DataFrame(prices, index=timestamps, columns=[f'Asset_{i}' for i in range(n_assets)])

    mask = np.random.rand(n_ticks, n_assets) < missing_rate
    df = df.mask(mask)

    df.iloc[0] = 100.0

    return df


def _df_to_long_arrays(df: pd.DataFrame):
    """Convert a wide price DataFrame into the long-form numpy arrays expected
    by HayashiYoshidaEstimator.compute_covariance."""
    long = df.stack().rename("mid_price").reset_index()
    long.columns = ["time", "asset_name", "mid_price"]
    long = long.sort_values("time").reset_index(drop=True)
    times = long["time"].values.astype("datetime64[ns]").astype(np.int64)
    asset_names = long["asset_name"].values
    mid_prices = long["mid_price"].values.astype(np.float64)
    assets = list(df.columns)
    return times, asset_names, mid_prices, assets


def run_benchmark():
    test_df = generate_async_hf_data(n_assets=50, n_ticks=50000, missing_rate=0.8)
    times, asset_names, mid_prices, assets = _df_to_long_arrays(test_df)

    print("\n" + "=" * 50)
    print("1. Numba JIT Warm-up (Compiling...)")
    print("=" * 50)
    warmup_start = time.perf_counter()
    _ = HayashiYoshidaEstimator.compute_covariance(
        times[:100], asset_names[:100], mid_prices[:100], assets[:5]
    )
    print(f"Warm-up completed in {time.perf_counter() - warmup_start:.4f} seconds.")

    print("\n" + "=" * 50)
    print("2. Benchmarking Parallel Estimator")
    print("=" * 50)
    start_new = time.perf_counter()
    cov_new = HayashiYoshidaEstimator.compute_covariance(times, asset_names, mid_prices, assets)
    time_new = time.perf_counter() - start_new
    print(f"Execution Time:  {time_new:.4f} seconds")

    print("\n" + "=" * 50)
    print("3. Sanity Checks")
    print("=" * 50)
    print(f"Shape: {cov_new.shape}")
    print(f"Symmetric: {np.allclose(cov_new, cov_new.T)}")
    print(f"Diagonal non-negative: {bool(np.all(np.diag(cov_new) >= 0))}")


if __name__ == "__main__":
    run_benchmark()
