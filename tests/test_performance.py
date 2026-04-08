import time
import numpy as np
import pandas as pd
from src.data.processor import  (HayashiYoshidaEstimator, HayashiYoshidaEstimatorLegacy)
def generate_async_hf_data(n_assets=30, n_ticks=3000, missing_rate=0.6):
    """
    生成模拟的非同步高频价格数据。
    
    Args:
        n_assets: 资产数量
        n_ticks: 总时间刻度数量
        missing_rate: 数据缺失率（模拟异步，数值越大表示不同时交易的情况越严重）
    """
    print(f"Generating simulated data: {n_assets} assets, {n_ticks} ticks (Missing rate: {missing_rate*100}%)")
    np.random.seed(42)
    
    # 1. 生成连续的时间戳 (例如 1秒一个 tick)
    timestamps = pd.date_range('2023-01-01', periods=n_ticks, freq='S')
    
    # 2. 生成随机游走的价格数据
    returns = np.random.normal(0, 0.0005, size=(n_ticks, n_assets))
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    
    df = pd.DataFrame(prices, index=timestamps, columns=[f'Asset_{i}' for i in range(n_assets)])
    
    # 3. 随机丢弃数据以模拟高频异步交易
    mask = np.random.rand(n_ticks, n_assets) < missing_rate
    df = df.mask(mask)
    
    # 确保第一行有数据，作为基准价格
    df.iloc[0] = 100.0
    
    return df

def run_benchmark():
    # 生成测试数据 (你可以尝试增加 n_assets 或 n_ticks 来查看 O(n^2) 复杂度下的加速比)
    test_df = generate_async_hf_data(n_assets=50, n_ticks=50000, missing_rate=0.8)
    
    print("\n" + "="*50)
    print("1. Numba JIT Warm-up (Compiling...)")
    print("="*50)
    # 预热 Numba：传入一小块数据，触发 JIT 编译。这一步的耗时包含编译时间。
    warmup_start = time.perf_counter()
    _ = HayashiYoshidaEstimator.compute_covariance(test_df.iloc[:100, :5])
    print(f"Warm-up completed in {time.perf_counter() - warmup_start:.4f} seconds.")

    print("\n" + "="*50)
    print("2. Benchmarking Legacy Serial Estimator")
    print("="*50)
    start_legacy = time.perf_counter()
    cov_legacy = HayashiYoshidaEstimatorLegacy.compute_covariance(test_df)
    time_legacy = time.perf_counter() - start_legacy
    print(f"Legacy Execution Time: {time_legacy:.4f} seconds")

    print("\n" + "="*50)
    print("3. Benchmarking New Parallel Estimator")
    print("="*50)
    start_new = time.perf_counter()
    cov_new = HayashiYoshidaEstimator.compute_covariance(test_df)
    time_new = time.perf_counter() - start_new
    print(f"New Execution Time:  {time_new:.4f} seconds")

    print("\n" + "="*50)
    print("4. Verification & Results")
    print("="*50)
    # 验证新算法的数学结果是否与旧算法完全一致
    is_correct = np.allclose(cov_legacy, cov_new)
    speedup = time_legacy / time_new
    
    print(f"Mathematical equivalence verified: {is_correct}")
    if is_correct:
        print(f"Performance Speedup: {speedup:.2f}x faster!")
    else:
        print("WARNING: Matrix results do not match!")

if __name__ == "__main__":
    # 假设 HayashiYoshidaEstimatorLegacy 和 HayashiYoshidaEstimator 已经在上下文中定义
    run_benchmark()