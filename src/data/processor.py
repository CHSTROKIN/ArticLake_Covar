"""Data processor module with Hayashi-Yoshida correlation estimator.

This module provides classes for processing financial time series data and computing
correlation matrices using the Hayashi-Yoshida estimator for asynchronous data.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List
import logging
from numba import njit, prange
from typing import Tuple, Optional, List, Iterator, Dict, Any

logger = logging.getLogger(__name__)

# Mapping from Arrow symbol labels to the generic metal names
SYMBOL_MAP = {
    "AH": "Aluminum (Al)",
    "CA": "Copper (Cu)",
    "NI": "Nickel (Ni)",
    "PB": "Lead (Pb)",
    "ZS": "Zinc (Zn)",
}


class HayashiYoshidaEstimatorLegacy:
    """Hayashi-Yoshida estimator for asynchronous correlation estimation.
    
    Implements the Hayashi-Yoshida estimator for computing correlation matrices
    from asynchronous high-frequency financial data. The estimator is designed
    to handle non-synchronous trading times by considering overlapping return
    intervals.
    
    Attributes:
        None (all methods are static or class methods)
        
    Example:
        >>> estimator = HayashiYoshidaEstimator()
        >>> price_df = pd.DataFrame({
        ...     'AAPL': [150.0, 152.0, 151.0, 153.0],
        ...     'MSFT': [250.0, 251.0, 252.0, 253.0]
        ... }, index=pd.date_range('2023-01-01', periods=4, freq='D'))
        >>> corr_matrix = estimator.compute_correlation(price_df)
        >>> corr_matrix.shape
        (2, 2)
    """

    @staticmethod
    def compute_covariance_pandas(price_df: pd.DataFrame) -> np.ndarray:
        """Compute Hayashi-Yoshida covariance matrix for asynchronous tick data.

        Computes the covariance matrix using the Hayashi-Yoshida estimator, which
        is specifically designed for asynchronous high-frequency data. The algorithm
        handles non-synchronous trading times by considering overlapping return intervals.

        Args:
            price_df (pd.DataFrame): Time series of asset prices with potential NaN values
                - Shape: (n_timestamps, n_assets)
                - Content: Price series for each asset, NaN indicates missing data
                - Index: Timestamp index (datetime64 type)
                - Columns: Asset names
                - Example:
                    ```
                                AAPL      MSFT      GOOG
                    2023-01-01  150.0    250.0    2800.0
                    2023-01-02  152.0    251.0    2810.0
                    ```

        Returns:
            np.ndarray: Hayashi-Yoshida covariance matrix
                - Shape: (n_assets, n_assets)
                - Content: Symmetric covariance matrix, diagonal elements are variances,
                  off-diagonal elements are covariances
                - dtype: np.float64
                - Example:
                    ```
                    [[0.04, 0.02, 0.01],
                     [0.02, 0.03, 0.015],
                     [0.01, 0.015, 0.05]]
                    ```

        Raises:
            ValueError: If input DataFrame is empty or has insufficient assets
            TypeError: If input is not a pandas DataFrame

        Example:
            >>> estimator = HayashiYoshidaEstimator()
            >>> price_data = pd.DataFrame({
            ...     'AAPL': [150.0, 152.0, 151.0, 153.0],
            ...     'MSFT': [250.0, 251.0, 252.0, 253.0]
            ... }, index=pd.date_range('2023-01-01', periods=4, freq='D'))
            >>> cov_matrix = HayashiYoshidaEstimator.compute_covariance(price_data)
            >>> cov_matrix.shape
            (2, 2)
            >>> np.allclose(cov_matrix, cov_matrix.T)  # Should be symmetric
            True

        Note:
            - The algorithm is robust to missing data (NaN values are automatically skipped)
            - Time complexity is O(n_assets² * n_returns), suitable for moderate asset counts
            - Returns are computed as log returns: log(p_t / p_{t-1})
        """
        assets = price_df.columns
        n = len(assets)
        cov_mat = np.zeros((n, n))

        asset_data = []
        for col in assets:
            series = price_df[col].dropna()
            if len(series) < 2:
                asset_data.append(None)
                continue
            
            times = series.index.values # datetime64
            returns = np.log(series.values[1:] / series.values[:-1])
            starts = times[:-1]
            ends = times[1:]
            asset_data.append((starts, ends, returns))

        for i in range(n):
            for j in range(i, n):
                if asset_data[i] is None or asset_data[j] is None:
                    continue
                
                if i == j:
                    cov_mat[i, j] = np.sum(asset_data[i][2] ** 2)
                else:
                    S_i, E_i, R_i = asset_data[i]
                    S_j, E_j, R_j = asset_data[j]
                    
                    cov = 0.0
                    start_indices = np.searchsorted(E_j, S_i, side='right')
                    end_indices = np.searchsorted(S_j, E_i, side='left')
                    
                    for k in range(len(S_i)):
                        s_idx = start_indices[k]
                        e_idx = end_indices[k]
                        if s_idx < e_idx:
                            cov += R_i[k] * np.sum(R_j[s_idx:e_idx])
                            
                    cov_mat[i, j] = cov
                    cov_mat[j, i] = cov

        return cov_mat

    @staticmethod
    def covariance_to_correlation(cov_mat: np.ndarray) -> np.ndarray:
        """Convert covariance matrix to correlation matrix.

        Transforms a covariance matrix into a correlation matrix by normalizing
        with standard deviations. Handles numerical edge cases (zero variance,
        infinite values) gracefully.

        Args:
            cov_mat (np.ndarray): Covariance matrix
                - Shape: (n_assets, n_assets)
                - Content: Symmetric covariance matrix
                - dtype: np.float64
                - Example:
                    ```
                    [[0.04, 0.02, 0.01],
                     [0.02, 0.03, 0.015],
                     [0.01, 0.015, 0.05]]
                    ```

        Returns:
            np.ndarray: Correlation matrix
                - Shape: (n_assets, n_assets)
                - Content: Symmetric correlation matrix with values in [-1, 1],
                  diagonal elements are 1.0
                - dtype: np.float64
                - Example:
                    ```
                    [[1.0, 0.577, 0.224],
                     [0.577, 1.0, 0.387],
                     [0.224, 0.387, 1.0]]
                    ```

        Raises:
            ValueError: If covariance matrix is not square or not symmetric
            ValueError: If all diagonal elements are zero (no variance)

        Example:
            >>> cov_matrix = np.array([[0.04, 0.02], [0.02, 0.03]])
            >>> corr_matrix = HayashiYoshidaEstimator.covariance_to_correlation(cov_matrix)
            >>> corr_matrix.shape
            (2, 2)
            >>> np.allclose(np.diag(corr_matrix), 1.0)  # Diagonal should be 1
            True
            >>> np.all(corr_matrix >= -1) and np.all(corr_matrix <= 1)  # Bounded
            True

        Note:
            - Zero variance assets result in zero correlation (handled gracefully)
            - Small regularization is applied to avoid division by zero
            - The transformation is: corr_ij = cov_ij / (std_i * std_j)
        """
        diag = np.diag(cov_mat)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_std = 1.0 / np.sqrt(diag)

        inv_std[np.isinf(inv_std)] = 0
        inv_std[np.isnan(inv_std)] = 0

        D_inv = np.diag(inv_std)
        return D_inv @ cov_mat @ D_inv
    
    @staticmethod
    def compute_covariance(times: np.ndarray, asset_names: np.ndarray, mid_prices: np.ndarray, assets: List[str]) -> np.ndarray:
        n = len(assets)
        if len(times) == 0 or n < 2:
            return np.zeros((n, n), dtype=np.float64)

        valid_series = []
        max_len = 0
        
        for col in assets:
            mask = asset_names == col
            prices = mid_prices[mask]
            times_masked = times[mask]
            
            # Filter valid prices (> 0 and not NaN)
            valid_mask = (prices > 0.0) & ~np.isnan(prices)
            clean_prices = prices[valid_mask]
            clean_times = times_masked[valid_mask]
            
            # 直接存取 Numpy 数组，完全干掉 pd.Series 实例化
            length = len(clean_prices) - 1 if len(clean_prices) >= 2 else 0
            valid_series.append((clean_times, clean_prices, length))
            
            if length > max_len:
                max_len = length
            
        starts = np.zeros((n, max_len), dtype=np.int64)
        ends = np.zeros((n, max_len), dtype=np.int64)
        returns = np.zeros((n, max_len), dtype=np.float64)
        lengths = np.zeros(n, dtype=np.int64)
        
        for i, (clean_times, clean_prices, length) in enumerate(valid_series):
            if length > 0:
                rets = np.log(clean_prices[1:] / clean_prices[:-1])
                starts[i, :length] = clean_times[:-1]
                ends[i, :length] = clean_times[1:]
                returns[i, :length] = rets
                lengths[i] = length
                
        # Numba 多核计算：这才是真正的性能核心
        return _compute_hy_matrix_numba(starts, ends, returns, lengths)

    @classmethod
    def compute_correlation(cls, times: np.ndarray, asset_names: np.ndarray, mid_prices: np.ndarray, assets: List[str]) -> np.ndarray:
        cov_mat = cls.compute_covariance(times, asset_names, mid_prices, assets)
        cov_mat = cls.make_psd(cov_mat)
        return cls.covariance_to_correlation(cov_mat)
    
    @classmethod
    def compute_correlation_pandas(cls, price_df: pd.DataFrame) -> np.ndarray:
        """Compute Hayashi-Yoshida correlation matrix from price data.

        End-to-end computation of correlation matrix using the Hayashi-Yoshida
        estimator. First computes the covariance matrix, then converts to
        correlation matrix with numerical regularization.

        Args:
            price_df (pd.DataFrame): Time series of asset prices
                - Shape: (n_timestamps, n_assets)
                - Content: Price series for each asset
                - Index: Timestamp index
                - Columns: Asset names
                - Example:
                    ```
                                AAPL      MSFT
                    2023-01-01  150.0    250.0
                    2023-01-02  152.0    251.0
                    ```

        Returns:
            np.ndarray: Hayashi-Yoshida correlation matrix
                - Shape: (n_assets, n_assets)
                - Content: Symmetric correlation matrix with values in [-1, 1]
                - dtype: np.float64
                - Example:
                    ```
                    [[1.0, 0.85],
                     [0.85, 1.0]]
                    ```

        Raises:
            ValueError: If input DataFrame is empty or has insufficient data
            TypeError: If input is not a pandas DataFrame

        Example:
            >>> estimator = HayashiYoshidaEstimator()
            >>> price_data = pd.DataFrame({
            ...     'AAPL': [150.0, 152.0, 151.0, 153.0],
            ...     'MSFT': [250.0, 251.0, 252.0, 253.0]
            ... }, index=pd.date_range('2023-01-01', periods=4, freq='D'))
            >>> corr_matrix = estimator.compute_correlation(price_data)
            >>> corr_matrix.shape
            (2, 2)
            >>> np.allclose(corr_matrix, corr_matrix.T)  # Symmetric
            True
            >>> np.allclose(np.diag(corr_matrix), 1.0)  # Diagonal is 1
            True

        Note:
            - Applies small regularization (1e-6) to diagonal for numerical stability
            - Suitable for asynchronous high-frequency data
            - Returns are computed as log returns
        """
        cov_mat = cls.compute_covariance(price_df)

        # Add small regularization for numerical stability
        cov_mat += np.eye(len(cov_mat)) * 1e-6

        return cls.covariance_to_correlation(cov_mat)


@njit(parallel=True, fastmath=True)
def _compute_hy_matrix_numba(starts, ends, returns, lengths):
    """
    Core Numba JIT-compiled function to compute the Hayashi-Yoshida covariance 
    matrix in parallel. Placed outside the class for optimal Numba compilation.
    """
    n = starts.shape[0]
    cov_mat = np.zeros((n, n), dtype=np.float64)

    # prange distributes the outer loop across available CPU cores
    for i in prange(n):
        len_i = lengths[i]
        if len_i == 0:
            continue
            
        S_i = starts[i, :len_i]
        E_i = ends[i, :len_i]
        R_i = returns[i, :len_i]
        
        # Calculate diagonal (variance)
        cov_mat[i, i] = np.sum(R_i ** 2)
        
        # Calculate off-diagonals
        for j in range(i + 1, n):
            len_j = lengths[j]
            if len_j == 0:
                continue
                
            S_j = starts[j, :len_j]
            E_j = ends[j, :len_j]
            R_j = returns[j, :len_j]
            
            start_indices = np.searchsorted(E_j, S_i, side='right')
            end_indices = np.searchsorted(S_j, E_i, side='left')
            
            cov = 0.0
            for k in range(len_i):
                s_idx = start_indices[k]
                e_idx = end_indices[k]
                if s_idx < e_idx:
                    cov += R_i[k] * np.sum(R_j[s_idx:e_idx])
                    
            cov_mat[i, j] = cov
            cov_mat[j, i] = cov
            
    return cov_mat


class HayashiYoshidaEstimator:
    # Cache for asset set lookup to avoid repeated DataFrame filtering
    _asset_to_indices = None  # Cache: {asset_name: numpy array of indices}

    @staticmethod
    def compute_covariance_pandas(price_df: pd.DataFrame, assets: List[str]) -> np.ndarray:
        if not isinstance(price_df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
            
        n = len(assets)
        if price_df.empty or n < 2:
            return np.zeros((n, n), dtype=np.float64)

        valid_series = []
        max_len = 0
        
        # 1. 从长表中提取各资产的独立异步事件流，并寻找最大长度用于矩阵填充
        # Optimized: pre-compute asset_name as numpy array for fast comparison
        asset_names = price_df["asset_name"].values
        mid_prices = price_df["mid_price"].values
        times = price_df.index.values.astype(np.int64)
        
        for col in assets:
            # Use numpy boolean mask instead of pandas filter (much faster)
            mask = asset_names == col
            prices = mid_prices[mask]
            times_masked = times[mask]
            
            # Filter valid prices (> 0 and not NaN)
            valid_mask = (prices > 0.0) & ~np.isnan(prices)
            clean_prices = prices[valid_mask]
            clean_times = times_masked[valid_mask]
            
            # Calculate returns need at least 2 points
            length = len(clean_prices) - 1 if len(clean_prices) >= 2 else 0
            if length > 0:
                series = pd.Series(clean_prices, 
                                   index=pd.DatetimeIndex(clean_times, name='time'),
                                   name='mid_price')
            else:
                series = pd.Series([], dtype=np.float64)
            valid_series.append((series, length))
            if length > max_len:
                max_len = length
            
        # 2. 预分配连续的 numpy 内存块供 Numba 高效计算
        starts = np.zeros((n, max_len), dtype=np.int64)
        ends = np.zeros((n, max_len), dtype=np.int64)
        returns = np.zeros((n, max_len), dtype=np.float64)
        lengths = np.zeros(n, dtype=np.int64)
        
        # 3. 填充 Numba 数组
        for i, (series, length) in enumerate(valid_series):
            if length > 0:
                # 提取底层 numpy 数组，时间戳转为 int64 以极速计算重叠区间
                times = series.index.values.astype(np.int64) 
                rets = np.log(series.values[1:] / series.values[:-1])
                
                starts[i, :length] = times[:-1]
                ends[i, :length] = times[1:]
                returns[i, :length] = rets
                lengths[i] = length
                
        # 4. 执行 Numba 并行 JIT 编译计算
        # 注意：外部的 _compute_hy_matrix_numba 函数无需任何修改
        return _compute_hy_matrix_numba(starts, ends, returns, lengths)

    @staticmethod
    def compute_covariance(times: np.ndarray, asset_names: np.ndarray, mid_prices: np.ndarray, assets: List[str]) -> np.ndarray:
        n = len(assets)
        if len(times) == 0 or n < 2:
            return np.zeros((n, n), dtype=np.float64)

        valid_series = []
        max_len = 0
        
        for col in assets:
            mask = asset_names == col
            prices = mid_prices[mask]
            times_masked = times[mask]
            
            # Filter valid prices (> 0 and not NaN)
            valid_mask = (prices > 0.0) & ~np.isnan(prices)
            clean_prices = prices[valid_mask]
            clean_times = times_masked[valid_mask]
            
            # 直接存取 Numpy 数组，完全干掉 pd.Series 实例化
            length = len(clean_prices) - 1 if len(clean_prices) >= 2 else 0
            valid_series.append((clean_times, clean_prices, length))
            
            if length > max_len:
                max_len = length
            
        starts = np.zeros((n, max_len), dtype=np.int64)
        ends = np.zeros((n, max_len), dtype=np.int64)
        returns = np.zeros((n, max_len), dtype=np.float64)
        lengths = np.zeros(n, dtype=np.int64)
        
        for i, (clean_times, clean_prices, length) in enumerate(valid_series):
            if length > 0:
                rets = np.log(clean_prices[1:] / clean_prices[:-1])
                starts[i, :length] = clean_times[:-1]
                ends[i, :length] = clean_times[1:]
                returns[i, :length] = rets
                lengths[i] = length
                
        # Numba 多核计算：这才是真正的性能核心
        return _compute_hy_matrix_numba(starts, ends, returns, lengths)

    @classmethod
    def compute_correlation_pandas(cls, price_df: pd.DataFrame, assets: List[str]) -> np.ndarray:
        """Compute Hayashi-Yoshida correlation matrix from price data.

        End-to-end computation of correlation matrix using the Hayashi-Yoshida
        estimator. First computes the covariance matrix, then converts to
        correlation matrix with numerical regularization.

        Args:
            price_df (pd.DataFrame): Time series of asset prices
                - Shape: (n_timestamps, n_assets)
                - Content: Price series for each asset
                - Index: Timestamp index
                - Columns: Asset names
                - Example:
                    ```
                                AAPL      MSFT
                    2023-01-01  150.0    250.0
                    2023-01-02  152.0    251.0
                    ```

        Returns:
            np.ndarray: Hayashi-Yoshida correlation matrix
                - Shape: (n_assets, n_assets)
                - Content: Symmetric correlation matrix with values in [-1, 1]
                - dtype: np.float64
                - Example:
                    ```
                    [[1.0, 0.85],
                     [0.85, 1.0]]
                    ```

        Raises:
            ValueError: If input DataFrame is empty or has insufficient data
            TypeError: If input is not a pandas DataFrame

        Example:
            >>> estimator = HayashiYoshidaEstimator()
            >>> price_data = pd.DataFrame({
            ...     'AAPL': [150.0, 152.0, 151.0, 153.0],
            ...     'MSFT': [250.0, 251.0, 252.0, 253.0]
            ... }, index=pd.date_range('2023-01-01', periods=4, freq='D'))
            >>> corr_matrix = estimator.compute_correlation(price_data)
            >>> corr_matrix.shape
            (2, 2)
            >>> np.allclose(corr_matrix, corr_matrix.T)  # Symmetric
            True
            >>> np.allclose(np.diag(corr_matrix), 1.0)  # Diagonal is 1
            True

        Note:
            - Applies small regularization (1e-6) to diagonal for numerical stability
            - Suitable for asynchronous high-frequency data
            - Returns are computed as log returns
        """
        cov_mat = cls.compute_covariance(price_df, assets)
        cov_mat = cls.make_psd(cov_mat)
        return cls.covariance_to_correlation(cov_mat)
    
    @classmethod
    def compute_correlation(cls, times: np.ndarray, asset_names: np.ndarray, mid_prices: np.ndarray, assets: List[str]) -> np.ndarray:
        cov_mat = cls.compute_covariance(times, asset_names, mid_prices, assets)
        cov_mat = cls.make_psd(cov_mat)
        return cls.covariance_to_correlation(cov_mat)
    
    @staticmethod
    def covariance_to_correlation(cov_mat: np.ndarray) -> np.ndarray:
        """Convert covariance matrix to correlation matrix.

        Transforms a covariance matrix into a correlation matrix by normalizing
        with standard deviations. Handles numerical edge cases (zero variance,
        infinite values) gracefully.

        Args:
            cov_mat (np.ndarray): Covariance matrix
                - Shape: (n_assets, n_assets)
                - Content: Symmetric covariance matrix
                - dtype: np.float64
                - Example:
                    ```
                    [[0.04, 0.02, 0.01],
                     [0.02, 0.03, 0.015],
                     [0.01, 0.015, 0.05]]
                    ```

        Returns:
            np.ndarray: Correlation matrix
                - Shape: (n_assets, n_assets)
                - Content: Symmetric correlation matrix with values in [-1, 1],
                  diagonal elements are 1.0
                - dtype: np.float64
                - Example:
                    ```
                    [[1.0, 0.577, 0.224],
                     [0.577, 1.0, 0.387],
                     [0.224, 0.387, 1.0]]
                    ```

        Raises:
            ValueError: If covariance matrix is not square or not symmetric
            ValueError: If all diagonal elements are zero (no variance)

        Example:
            >>> cov_matrix = np.array([[0.04, 0.02], [0.02, 0.03]])
            >>> corr_matrix = HayashiYoshidaEstimator.covariance_to_correlation(cov_matrix)
            >>> corr_matrix.shape
            (2, 2)
            >>> np.allclose(np.diag(corr_matrix), 1.0)  # Diagonal should be 1
            True
            >>> np.all(corr_matrix >= -1) and np.all(corr_matrix <= 1)  # Bounded
            True

        Note:
            - Zero variance assets result in zero correlation (handled gracefully)
            - Small regularization is applied to avoid division by zero
            - The transformation is: corr_ij = cov_ij / (std_i * std_j)
        """
        diag = np.diag(cov_mat)
        
        if np.all(diag == 0):
            return np.eye(len(cov_mat), dtype=np.float64)

        with np.errstate(divide="ignore", invalid="ignore"):
            inv_std = 1.0 / np.sqrt(diag)

        inv_std[np.isinf(inv_std)] = 0
        inv_std[np.isnan(inv_std)] = 0

        D_inv = np.diag(inv_std)
        corr = D_inv @ cov_mat @ D_inv
        np.fill_diagonal(corr, 1.0)
        return np.clip(corr, -0.9999, 0.9999)
    
    @staticmethod
    def make_psd(cov_mat: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
        cov_mat = (cov_mat + cov_mat.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(cov_mat)
        eigenvalues = np.maximum(eigenvalues, epsilon)
        psd_cov = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        return psd_cov
        
class DataProcessor:
    """[TRANSFORMER] Handles pandas logic: pivoting, resampling, and HY correlation math."""
    
    def __init__(self, bar_size: str = "1s", window_size: int = 100, stride: int = 10, fill_method: str = "ffill", target_horizon: int = 60):
        self.bar_size = bar_size
        self.window_size = window_size
        self.stride = stride
        self.fill_method = fill_method
        self.target_horizon = target_horizon

    def _raw_to_bars_and_ticks(self, df: pd.DataFrame, available_assets: list) -> Tuple[pd.DataFrame, pd.DataFrame]:
        mask = df["symbol"].isin(SYMBOL_MAP)
        if not mask.any():
            return pd.DataFrame(), pd.DataFrame()

        valid_data = df[mask].copy()
        
        # 丢弃脏数据
        valid_data = valid_data[(valid_data["bestBid"] > 0) & (valid_data["bestOffer"] > 0)].copy()
        if valid_data.empty: return pd.DataFrame(), pd.DataFrame()

        # 快速构建列
        valid_data["asset_name"] = [SYMBOL_MAP[s] + "_" + str(c) for s, c in zip(valid_data["symbol"], valid_data["contract"])]
        valid_data = valid_data[valid_data["asset_name"].isin(set(available_assets))].copy()
        if valid_data.empty: return pd.DataFrame(), pd.DataFrame()

        valid_data["mid_price"] = (valid_data["bestBid"] + valid_data["bestOffer"]) / 2.0

        features = ["mid_price", "bestBidSize", "bestOfferSize"]
        mi = pd.MultiIndex.from_product([features, available_assets])
        
        # 提取 Tick (set_index 默认不排序，完美利用有序性)
        tick_df = valid_data[["time", "asset_name", "mid_price"]].set_index("time")

        # 降频 -> C层去重(无排序O(N)) -> 纯二维重塑
        valid_data["bar_time"] = valid_data["time"].dt.floor(self.bar_size)
        last_ticks = valid_data.drop_duplicates(subset=["bar_time", "asset_name"], keep="last")
        
        # 注意：pivot 方法在 Pandas 源码中会有一个轻量级的 index 重组
        # 但因为此时 last_ticks 已经被极度压缩（例如1秒只有几行），这个开销已近乎为0
        price_df = last_ticks.pivot(index="bar_time", columns="asset_name", values=features)
        
        price_df = price_df.reindex(columns=mi)
        price_df.index.name = "time"
        
        return price_df, tick_df

    def clean_data(self, price_df: pd.DataFrame, asset_cols: List[str]) -> pd.DataFrame:
        if isinstance(price_df.columns, pd.MultiIndex):
            features = price_df.columns.get_level_values(0).unique()
            mi = pd.MultiIndex.from_product([features, asset_cols])
            data = price_df.reindex(columns=mi).copy()
        else:
            data = price_df.reindex(columns=asset_cols).copy()
            
        for col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        if isinstance(data.columns, pd.MultiIndex):
            if "mid_price" in data.columns.levels[0]:
                mid = data["mid_price"].copy()
                mid[mid <= 0.0] = np.nan
                data["mid_price"] = mid
        else:
            data[data <= 0.0] = np.nan

        return data.ffill() if self.fill_method == "ffill" else data.dropna()

    def compute_log_returns(self, price_df: pd.DataFrame) -> pd.DataFrame:
        if isinstance(price_df.columns, pd.MultiIndex):
            returns = pd.DataFrame(index=price_df.index, columns=price_df.columns)
            features = price_df.columns.levels[0]
            if "mid_price" in features: 
                # 【修复3】安全计算对数收益率，彻底杜绝除以0导致的 inf 溢出
                ret = np.log(price_df["mid_price"] / price_df["mid_price"].shift(1))
                returns["mid_price"] = ret.replace([np.inf, -np.inf], 0).fillna(0)
            if "bestBidSize" in features: 
                returns["bestBidSize"] = np.log(price_df["bestBidSize"].fillna(0) + 1)
            if "bestOfferSize" in features: 
                returns["bestOfferSize"] = np.log(price_df["bestOfferSize"].fillna(0) + 1)
            return returns
        else:
            returns = np.log(price_df / price_df.shift(1))
            return returns.replace([np.inf, -np.inf], 0).fillna(0)

    def process_data(self, filled_prices: pd.DataFrame, raw_tick_df: pd.DataFrame, asset_cols: List[str]) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
        clean_returns = self.compute_log_returns(filled_prices)
        X_data, Y_data, timestamps = [], [], []
        total_sampled = len(filled_prices)

        # ==========================================
        # 1. 循环前：将所有 Pandas 数据彻底降级为 NumPy 数组
        # ==========================================
        
        # 提取特征数组 (X)
        is_multi = isinstance(clean_returns.columns, pd.MultiIndex)
        if is_multi:
            # 提前取好 numpy 的 values，杜绝循环内的 iloc
            def get_arr(feat):
                if feat in clean_returns.columns.levels[0]:
                    return clean_returns[feat][asset_cols].values
                return np.zeros((total_sampled, len(asset_cols)), dtype=np.float32)
                
            arr_mid = get_arr("mid_price")
            arr_bid = get_arr("bestBidSize")
            arr_off = get_arr("bestOfferSize")
        else:
            arr_single = clean_returns[asset_cols].values

        # 提取目标数组 (Y)
        tick_times = raw_tick_df.index.values.astype(np.int64)
        tick_assets = raw_tick_df["asset_name"].values
        tick_prices = raw_tick_df["mid_price"].values
        
        # 提取时间轴用于边界判断
        bar_times_int = filled_prices.index.values.astype(np.int64)
        bar_times_pd = filled_prices.index # 用于最后的 timestamp 记录

        # ==========================================
        # 2. 极速循环：内部 100% 纯 Numpy 内存切片
        # ==========================================
        for t in range(self.window_size, total_sampled, self.stride):
            if t + self.target_horizon - 1 >= total_sampled: 
                break
                
            # --- 构建 X 窗口 (彻底抛弃 .iloc) ---
            start_x = t - self.window_size
            if is_multi:
                x_window = np.zeros((self.window_size, len(asset_cols), 3), dtype=np.float32)
                # 纯粹的连续内存拷贝，纳秒级！
                x_window[:, :, 0] = arr_mid[start_x:t]
                x_window[:, :, 1] = arr_bid[start_x:t]
                x_window[:, :, 2] = arr_off[start_x:t]
            else:
                x_window = arr_single[start_x:t]

            # --- 构建 Y 窗口 ---
            target_start_time_int = bar_times_int[t]
            target_end_time_int = bar_times_int[t + self.target_horizon - 1]
            
            start_idx = np.searchsorted(tick_times, target_start_time_int, side='left')
            end_idx = np.searchsorted(tick_times, target_end_time_int, side='right')

            if start_idx >= end_idx: 
                continue

            window_times = tick_times[start_idx:end_idx]
            window_assets = tick_assets[start_idx:end_idx]
            window_prices = tick_prices[start_idx:end_idx]

            # 计算 HY 矩阵
            hy_corr = HayashiYoshidaEstimator.compute_correlation(window_times, window_assets, window_prices, assets=asset_cols)

            X_data.append(x_window)
            Y_data.append(hy_corr)
            timestamps.append(bar_times_pd[t + self.target_horizon - 1])

        if not X_data: raise ValueError("No samples generated.")

        return np.array(X_data, dtype=np.float32), np.array(Y_data, dtype=np.float32), timestamps

    def iter_process(self, raw_stream: Iterator[pd.DataFrame], available_assets: list):
        price_buffer = []
        tick_buffer = []
        accumulated_price_len = 0
        
        for raw_chunk in raw_stream:
            # 1. 转换当前小块
            price_df, tick_df = self._raw_to_bars_and_ticks(raw_chunk, available_assets)
            
            if price_df.empty:
                continue
                
            # 2. 追加到纯 Python 列表，避免 Pandas 内存拷贝
            price_buffer.append(price_df)
            tick_buffer.append(tick_df)
            accumulated_price_len += len(price_df)
            
            required_len = self.window_size + self.target_horizon
            
            # 3. 只有当积累的数据长度达标时，才进行一次 pd.concat
            if accumulated_price_len >= required_len:
                combined_price = pd.concat(price_buffer)
                combined_price = combined_price[~combined_price.index.duplicated(keep="last")].sort_index()
                combined_tick = pd.concat(tick_buffer)
                filled_prices = self.clean_data(combined_price, available_assets)
                
                try:
                    X_chunk, Y_chunk, T_chunk = self.process_data(filled_prices, combined_tick, available_assets)
                    yield X_chunk, Y_chunk, T_chunk
                except ValueError:
                    pass 
                
                L = len(combined_price)
                t_last_processed = self.window_size
                
                while t_last_processed + self.target_horizon - 1 < L:
                    t_last_processed += self.stride
                    
                t_last_processed -= self.stride 
                t_next_start = t_last_processed + self.stride
                keep_start_idx = t_next_start - self.window_size
                
                remainder_price = combined_price.iloc[keep_start_idx:].copy()
                cutoff_time = remainder_price.index[0]
                
                remainder_tick = combined_tick[combined_tick.index >= cutoff_time].copy()
                price_buffer = [remainder_price]
                tick_buffer = [remainder_tick]
                
                accumulated_price_len = len(remainder_price)


class CorrelationMatrix:
    @staticmethod
    def compute_rolling(
        prices: pd.DataFrame, window: int, asset_col: str, other_cols: List[str]
    ) -> pd.DataFrame:
        returns = np.log(prices / prices.shift(1)).fillna(0)

        ref_returns = returns[asset_col]
        rolling_corrs = pd.DataFrame(index=returns.index)

        for col in other_cols:
            rolling_corrs[col] = ref_returns.rolling(window).corr(returns[col])

        return rolling_corrs

    @staticmethod
    def get_off_diagonal_mask(n: int, device: str = "cpu") -> np.ndarray:
        mask = np.tril(np.ones((n, n)), k=-1).astype(bool)
        return mask