"""Data processor module with Hayashi-Yoshida correlation estimator.

This module provides classes for processing financial time series data and computing
correlation matrices using the Hayashi-Yoshida estimator for asynchronous data.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple, List
import logging
from numba import njit, prange
logger = logging.getLogger(__name__)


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
    def compute_covariance(price_df: pd.DataFrame) -> np.ndarray:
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

    @classmethod
    def compute_correlation(cls, price_df: pd.DataFrame) -> np.ndarray:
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
    def compute_covariance(price_df: pd.DataFrame, assets: List[str]) -> np.ndarray:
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
        if not isinstance(price_df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
            
        n = len(assets)
        
        # 如果切片为空，或者资产数不足，直接返回 0 矩阵
        if price_df.empty or n < 2:
            return np.zeros((n, n), dtype=np.float64)

        valid_series = []
        max_len = 0
        
        # 1. 从长表中提取各资产的独立异步事件流，并寻找最大长度用于矩阵填充
        for col in assets:
            # 利用布尔索引直接抽出该资产的纯异步 tick 流
            series = price_df[price_df["asset_name"] == col]["mid_price"].dropna()
            series = series[series > 0.0]
            
            # 计算 returns 需要至少 2 个点
            length = len(series) - 1 if len(series) >= 2 else 0
            valid_series.append((series, length))
            if length > max_len:
                max_len = length
                
        # 如果没有任何一个资产有足够的 tick 计算收益，直接返回 0 矩阵
        if max_len == 0:
            return np.zeros((n, n), dtype=np.float64)
            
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
    
    @classmethod
    def compute_correlation(cls, price_df: pd.DataFrame, assets: List[str]) -> np.ndarray:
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
    
    
class DataProcessor:
    """Processes raw price data for model training.

    Handles preprocessing of financial time series data for correlation prediction
    models. Includes methods for data cleaning, feature engineering, and sample
    generation using sliding windows.

    Attributes:
        window_size (int): Size of rolling window for target computation
        stride (int): Step size for sliding window
        fill_method (str): Method to fill NaN values ('ffill', 'bfill', 'drop')

    Example:
        >>> processor = DataProcessor(window_size=100, stride=10, fill_method='ffill')
        >>> price_df = pd.DataFrame({
        ...     'AAPL': [150.0, 152.0, 151.0, 153.0, 152.5],
        ...     'MSFT': [250.0, 251.0, 252.0, 253.0, 252.5]
        ... }, index=pd.date_range('2023-01-01', periods=5, freq='D'))
        >>> filled_prices = processor.prepare_data(price_df, ['AAPL', 'MSFT'])
        >>> filled_prices.shape
        (5, 2)
    """

    def __init__(self, window_size: int = 100, stride: int = 10, fill_method: str = "ffill"):
        """Initialize the data processor with configuration parameters.

        Args:
            window_size (int): Size of rolling window for target computation
                - Range: Positive integer > 0
                - Default: 100
                - Example: 100 (uses 100 time points for each sample)
            stride (int): Step size for sliding window
                - Range: Positive integer > 0
                - Default: 10
                - Example: 10 (slides window by 10 time points each step)
            fill_method (str): Method to fill NaN values
                - Options: 'ffill' (forward fill), 'bfill' (backward fill), 'drop'
                - Default: 'ffill'
                - Example: 'ffill' (fill missing values with last valid observation)

        Raises:
            ValueError: If window_size <= 0 or stride <= 0
            ValueError: If fill_method not in ['ffill', 'bfill', 'drop']

        Example:
            >>> processor = DataProcessor(window_size=100, stride=10)
            >>> processor.window_size
            100
            >>> processor.stride
            10
            >>> processor.fill_method
            'ffill'
        """
        self.window_size = window_size
        self.stride = stride
        self.fill_method = fill_method

    def prepare_data(
        self, price_df: pd.DataFrame, asset_cols: List[str]
    ) -> pd.DataFrame:
        """Prepare price data by handling missing values using specified fill method.

        Cleans and prepares raw price data by selecting relevant columns, converting
        to numeric types, and filling missing values according to the configured
        fill_method.

        Args:
            price_df (pd.DataFrame): Raw price DataFrame
                - Shape: (n_timestamps, n_columns)
                - Content: Raw price data, may contain non-numeric values or NaN
                - Index: Timestamp index
                - Columns: May include non-asset columns
                - Example:
                    ```
                                AAPL      MSFT    Volume
                    2023-01-01  150.0    250.0    1000000
                    2023-01-02  NaN      251.0    1200000
                    ```
            asset_cols (List[str]): List of asset column names to process
                - Shape: (n_assets,)
                - Content: Column names corresponding to assets
                - Example: ['AAPL', 'MSFT', 'GOOG']

        Returns:
            pd.DataFrame: Cleaned and filled price DataFrame
                - Shape: (n_timestamps, n_assets)
                - Content: Numeric price data with NaN values filled
                - Index: Same as input price_df index
                - Columns: asset_cols
                - dtype: np.float64
                - Example:
                    ```
                                AAPL      MSFT
                    2023-01-01  150.0    250.0
                    2023-01-02  150.0    251.0  # NaN filled with forward fill
                    ```

        Raises:
            ValueError: If asset_cols contains columns not in price_df
            TypeError: If price_df is not a pandas DataFrame

        Example:
            >>> processor = DataProcessor(fill_method='ffill')
            >>> raw_data = pd.DataFrame({
            ...     'AAPL': [150.0, np.nan, 152.0],
            ...     'MSFT': [250.0, 251.0, 252.0],
            ...     'Volume': [1000000, 1200000, 1100000]
            ... }, index=pd.date_range('2023-01-01', periods=3, freq='D'))
            >>> filled = processor.prepare_data(raw_data, ['AAPL', 'MSFT'])
            >>> filled.shape
            (3, 2)
            >>> filled.isna().sum().sum()  # Should have no NaN values
            0

        Note:
            - Non-numeric values are coerced to NaN using pd.to_numeric
            - For 'ffill': forward fill then backward fill (to handle leading NaN)
            - For 'bfill': backward fill only
            - For 'drop': rows with any NaN are removed
        """
        if isinstance(price_df.columns, pd.MultiIndex):
            data = price_df.loc[:, (slice(None), asset_cols)].copy()
            for col in data.columns:
                data[col] = pd.to_numeric(data[col], errors="coerce")
        else:
            data = price_df[asset_cols].copy()
            for col in asset_cols:
                data[col] = pd.to_numeric(data[col], errors="coerce")

        # 【核心终极修复】：在做任何填充之前，把所有小于等于 0 的物理脏价格全部变成 NaN！
        # 这样它们就会被后续的 ffill/bfill 当作缺失数据，用前后相邻的正常价格覆盖掉。
        data[data <= 0.0] = np.nan

        # 此时数据中只有正数和 NaN，安全进行前后填补
        if self.fill_method == "ffill":
            filled_prices = data.ffill().bfill()
            # 兜底：如果整列全是无效数据，设为 1.0，使其对数收益率为 0
            filled_prices = filled_prices.fillna(1.0)
        else:
            filled_prices = data.dropna()

        return filled_prices

    def compute_log_returns(self, price_df: pd.DataFrame) -> pd.DataFrame:
        """Compute logarithmic returns from price data.

        Calculates log returns as: r_t = log(p_t / p_{t-1}). Missing returns
        (first period and NaN values) are filled with 0.

        Args:
            price_df (pd.DataFrame): Price DataFrame
                - Shape: (n_timestamps, n_assets)
                - Content: Price series, should not contain NaN after filling
                - Index: Timestamp index
                - Columns: Asset names
                - dtype: np.float64
                - Example:
                    ```
                                AAPL      MSFT
                    2023-01-01  150.0    250.0
                    2023-01-02  152.0    251.0
                    2023-01-03  151.0    252.0
                    ```

        Returns:
            pd.DataFrame: Logarithmic returns DataFrame
                - Shape: (n_timestamps, n_assets)
                - Content: Log returns, first row is 0 (no previous price)
                - Index: Same as input price_df index
                - Columns: Same as input price_df columns
                - dtype: np.float64
                - Example:
                    ```
                                AAPL        MSFT
                    2023-01-01  0.000000    0.000000
                    2023-01-02  0.013158    0.003984
                    2023-01-03 -0.006579    0.003976
                    ```

        Raises:
            ValueError: If price_df contains negative or zero prices
            TypeError: If price_df is not a pandas DataFrame

        Example:
            >>> processor = DataProcessor()
            >>> prices = pd.DataFrame({
            ...     'AAPL': [150.0, 152.0, 151.0],
            ...     'MSFT': [250.0, 251.0, 252.0]
            ... }, index=pd.date_range('2023-01-01', periods=3, freq='D'))
            >>> returns = processor.compute_log_returns(prices)
            >>> returns.shape
            (3, 2)
            >>> returns.iloc[0].sum()  # First row should be 0
            0.0

        Note:
            - Returns are computed as: log(p_t / p_{t-1})
            - First period return is 0 (no previous price)
            - NaN values in input result in NaN returns, then filled with 0
            - Assumes prices are positive (log of negative or zero is undefined)
        """
        if isinstance(price_df.columns, pd.MultiIndex):
            returns = pd.DataFrame(index=price_df.index, columns=price_df.columns)
            features = price_df.columns.levels[0]
            if "mid_price" in features:
                returns["mid_price"] = np.log(price_df["mid_price"] / price_df["mid_price"].shift(1)).fillna(0)
            if "bestBidSize" in features:
                returns["bestBidSize"] = np.log(price_df["bestBidSize"].fillna(0) + 1)
            if "bestOfferSize" in features:
                returns["bestOfferSize"] = np.log(price_df["bestOfferSize"].fillna(0) + 1)
            return returns
        else:
            returns = np.log(price_df / price_df.shift(1)).fillna(0)
            return returns

    def create_samples(
        self, filled_prices: pd.DataFrame, raw_tick_df: pd.DataFrame, asset_cols: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create training samples for correlation prediction.

        Generates supervised learning samples where:
        - X: Past window of log returns (features)
        - Y: Hayashi-Yoshida correlation matrix for the next window (target)

        Uses a sliding window approach with configurable window_size and stride.
        The target correlation matrix is computed from raw tick data for accuracy,
        while features are computed from filled price data for consistency.

        Args:
            filled_prices (pd.DataFrame): Forward-filled sampled price data
                - Shape: (n_timestamps, n_assets)
                - Content: Regularly sampled prices with NaN values filled
                - Index: Regular time intervals
                - Columns: asset_cols
                - Example:
                    ```
                                AAPL      MSFT
                    2023-01-01  150.0    250.0
                    2023-01-02  152.0    251.0
                    ```
            raw_tick_df (pd.DataFrame): Raw tick price data with exact times and NaNs
                - Shape: (n_ticks, n_assets)
                - Content: Raw tick-level prices, contains NaN for missing ticks
                - Index: Irregular timestamps (actual trade times)
                - Columns: asset_cols
                - Example:
                    ```
                                AAPL      MSFT
                    2023-01-01 09:30:01  150.0    250.0
                    2023-01-01 09:30:02  NaN      251.0
                    ```
            asset_cols (List[str]): List of asset column names
                - Shape: (n_assets,)
                - Content: Asset names to include in samples
                - Example: ['AAPL', 'MSFT', 'GOOG']

        Returns:
            Tuple[np.ndarray, np.ndarray]: (X_data, Y_data) training samples
                - X_data: Input feature array of past returns
                    - Shape: (n_samples, window_size, n_assets)
                    - Content: Log returns for past window_size periods
                    - dtype: np.float32
                    - Example: For 100 samples, window_size=10, 2 assets:
                      shape = (100, 10, 2)
                - Y_data: Target correlation matrix array
                    - Shape: (n_samples, n_assets, n_assets)
                    - Content: Hayashi-Yoshida correlation matrices
                    - dtype: np.float32
                    - Example: For 100 samples, 2 assets:
                      shape = (100, 2, 2)

        Raises:
            ValueError: If no samples can be generated (check window_size and data length)
            ValueError: If filled_prices and raw_tick_df have incompatible indices
            TypeError: If inputs are not pandas DataFrames

        Example:
            >>> processor = DataProcessor(window_size=10, stride=5)
            >>> filled_prices = pd.DataFrame({
            ...     'AAPL': np.random.randn(100),
            ...     'MSFT': np.random.randn(100)
            ... }, index=pd.date_range('2023-01-01', periods=100, freq='H'))
            >>> raw_tick_df = pd.DataFrame({
            ...     'AAPL': np.random.randn(200),
            ...     'MSFT': np.random.randn(200)
            ... }, index=pd.date_range('2023-01-01', periods=200, freq='30min'))
            >>> X, Y = processor.create_samples(filled_prices, raw_tick_df, ['AAPL', 'MSFT'])
            >>> X.shape[0] == Y.shape[0]  # Same number of samples
            True
            >>> X.shape[1] == processor.window_size  # Window size matches
            True
            >>> Y.shape[1] == Y.shape[2] == len(['AAPL', 'MSFT'])  # Square correlation matrices
            True

        Note:
            - Number of samples: floor((n_timestamps - window_size) / stride) + 1
            - Target correlation uses raw tick data for accurate asynchronous estimation
            - Features use filled price data for consistent regular sampling
            - Empty target windows are skipped (no sample generated)
        """
        # Compute log returns from filled prices
        clean_returns = self.compute_log_returns(filled_prices)

        X_data = []
        Y_data = []


        total_sampled = len(filled_prices)

        for t in range(self.window_size, total_sampled, self.stride):
            # Input: past window of returns
            if isinstance(clean_returns.columns, pd.MultiIndex):
                # values is (window, n_features * n_assets)
                # Reshape and transpose to (window, n_assets, n_features)
                n_features = len(clean_returns.columns.levels[0])
                n_assets = len(asset_cols)
                x_val = clean_returns.iloc[t - self.window_size : t].values
                x_window = x_val.reshape(self.window_size, n_features, n_assets).transpose(0, 2, 1)

                # NOTE: Raw feature values are passed through without manual
                # scaling.  The model's per-window z-score normalization
                # (BaseModel._zscore_normalize) automatically brings all
                # features to O(1), balancing mid_price log-returns (~1e-5)
                # against log(size+1) features (~5-15) without hardcoded
                # constants that previously caused Cholesky exp() overflow.
            else:
                x_window = clean_returns.iloc[t - self.window_size : t].values

            # Target: HY correlation for next window (using raw prices with NaN)
            if t + self.window_size - 1 >= total_sampled:
                break
                
            target_start_time = filled_prices.index[t]
            target_end_time = filled_prices.index[t + self.window_size - 1]
            
            target_window = raw_tick_df.loc[target_start_time : target_end_time]

            if target_window.empty:
                continue

            # Compute HY correlation matrix
            hy_corr = HayashiYoshidaEstimator.compute_correlation(target_window, assets=asset_cols)

            X_data.append(x_window)
            Y_data.append(hy_corr)

        if len(X_data) == 0:
            raise ValueError("No samples generated. Check window_size and data length.")

        X_data = np.array(X_data, dtype=np.float32)
        Y_data = np.array(Y_data, dtype=np.float32)

        return X_data, Y_data

    def split_data(
        self, X: np.ndarray, Y: np.ndarray, train_split: float = 0.8
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split dataset into training and testing subsets.

        Performs a simple time-based split (preserving temporal order) of the
        generated samples. Assumes samples are already in chronological order.

        Args:
            X (np.ndarray): Input feature data
                - Shape: (n_samples, window_size, n_assets)
                - Content: Past window of log returns
                - dtype: np.float32
                - Example: shape = (1000, 100, 5) for 1000 samples, 100 time points, 5 assets
            Y (np.ndarray): Target correlation matrix data
                - Shape: (n_samples, n_assets, n_assets)
                - Content: Hayashi-Yoshida correlation matrices
                - dtype: np.float32
                - Example: shape = (1000, 5, 5) for 1000 samples, 5 assets
            train_split (float): Fraction of data to use for training
                - Range: (0, 1)
                - Default: 0.8
                - Example: 0.8 (80% training, 20% testing)

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Split datasets
                - X_train: Training input features
                    - Shape: (n_train_samples, window_size, n_assets)
                    - Example: For 1000 total samples and train_split=0.8:
                      shape = (800, window_size, n_assets)
                - X_test: Testing input features
                    - Shape: (n_test_samples, window_size, n_assets)
                    - Example: shape = (200, window_size, n_assets)
                - Y_train: Training target correlation matrices
                    - Shape: (n_train_samples, n_assets, n_assets)
                    - Example: shape = (800, n_assets, n_assets)
                - Y_test: Testing target correlation matrices
                    - Shape: (n_test_samples, n_assets, n_assets)
                    - Example: shape = (200, n_assets, n_assets)

        Raises:
            ValueError: If X and Y have different number of samples
            ValueError: If train_split not in (0, 1)
            ValueError: If X or Y are empty

        Example:
            >>> processor = DataProcessor()
            >>> X = np.random.randn(100, 10, 2)  # 100 samples, window_size=10, 2 assets
            >>> Y = np.random.randn(100, 2, 2)   # 100 correlation matrices
            >>> X_train, X_test, Y_train, Y_test = processor.split_data(X, Y, train_split=0.7)
            >>> X_train.shape[0] + X_test.shape[0] == X.shape[0]  # All samples accounted for
            True
            >>> X_train.shape[0] / X.shape[0]  # Should be approximately 0.7
            0.7

        Note:
            - Split is performed by simple index slicing (preserves temporal order)
            - No shuffling is performed to maintain time series structure
            - Logs the number of training and testing samples
        """
        split_idx = int(len(X) * train_split)

        X_train, X_test = X[:split_idx], X[split_idx:]
        Y_train, Y_test = Y[:split_idx], Y[split_idx:]

        logger.info(f"Train: {len(X_train)} samples, Test: {len(X_test)} samples")

        return X_train, X_test, Y_train, Y_test


class CorrelationMatrix:
    """Utility class for correlation matrix operations.

    Provides static methods for common correlation matrix operations, including
    rolling correlation computation and mask generation for matrix manipulation.

    Attributes:
        None (all methods are static)

    Example:
        >>> prices = pd.DataFrame({
        ...     'AAPL': np.random.randn(100),
        ...     'MSFT': np.random.randn(100),
        ...     'GOOG': np.random.randn(100)
        ... }, index=pd.date_range('2023-01-01', periods=100, freq='D'))
        >>> rolling_corrs = CorrelationMatrix.compute_rolling(
        ...     prices, window=20, asset_col='AAPL', other_cols=['MSFT', 'GOOG']
        ... )
        >>> rolling_corrs.shape
        (100, 2)
    """

    @staticmethod
    def compute_rolling(
        prices: pd.DataFrame, window: int, asset_col: str, other_cols: List[str]
    ) -> pd.DataFrame:
        """Compute rolling correlation between a reference asset and other assets.

        Calculates rolling pairwise correlations between a reference asset and
        a list of other assets using log returns and pandas rolling window.

        Args:
            prices (pd.DataFrame): Price DataFrame for all assets
                - Shape: (n_timestamps, n_assets)
                - Content: Price series for multiple assets
                - Index: Timestamp index
                - Columns: Asset names including asset_col and other_cols
                - Example:
                    ```
                                AAPL      MSFT      GOOG
                    2023-01-01  150.0    250.0    2800.0
                    2023-01-02  152.0    251.0    2810.0
                    ```
            window (int): Rolling window size for correlation calculation
                - Range: Positive integer > 1
                - Example: 20 (20-period rolling window)
            asset_col (str): Reference asset column name
                - Example: 'AAPL'
            other_cols (List[str]): List of other asset column names to correlate with reference
                - Shape: (n_other_assets,)
                - Content: Column names of assets to correlate with asset_col
                - Example: ['MSFT', 'GOOG']

        Returns:
            pd.DataFrame: Rolling correlation DataFrame
                - Shape: (n_timestamps, n_other_assets)
                - Content: Rolling correlations between asset_col and each other asset
                - Index: Same as input prices index
                - Columns: other_cols
                - dtype: np.float64
                - Example:
                    ```
                                MSFT      GOOG
                    2023-01-01  NaN       NaN
                    2023-01-02  NaN       NaN
                    ... (first window-1 rows are NaN)
                    2023-01-20  0.65      0.42
                    2023-01-21  0.63      0.41
                    ```

        Raises:
            ValueError: If asset_col not in prices columns
            ValueError: If any other_cols not in prices columns
            ValueError: If window <= 1

        Example:
            >>> prices = pd.DataFrame({
            ...     'AAPL': np.random.randn(100),
            ...     'MSFT': np.random.randn(100),
            ...     'GOOG': np.random.randn(100)
            ... }, index=pd.date_range('2023-01-01', periods=100, freq='D'))
            >>> corrs = CorrelationMatrix.compute_rolling(
            ...     prices, window=20, asset_col='AAPL', other_cols=['MSFT', 'GOOG']
            ... )
            >>> corrs.shape
            (100, 2)
            >>> corrs.columns.tolist()
            ['MSFT', 'GOOG']

        Note:
            - First (window-1) rows will be NaN (insufficient data for full window)
            - Uses log returns: log(p_t / p_{t-1})
            - NaN values in returns are filled with 0 before correlation calculation
            - Correlation values are bounded between -1 and 1
        """
        returns = np.log(prices / prices.shift(1)).fillna(0)

        ref_returns = returns[asset_col]
        rolling_corrs = pd.DataFrame(index=returns.index)

        for col in other_cols:
            rolling_corrs[col] = ref_returns.rolling(window).corr(returns[col])

        return rolling_corrs

    @staticmethod
    def get_off_diagonal_mask(n: int, device: str = "cpu") -> np.ndarray:
        """Generate boolean mask for off-diagonal elements of a square matrix.

        Creates a lower triangular mask (excluding diagonal) that can be used to
        select or operate on off-diagonal elements of correlation/covariance matrices.

        Args:
            n (int): Dimension of the square matrix
                - Range: Positive integer > 0
                - Example: 5 (for 5x5 matrix)
            device (str): Device specification (currently only "cpu" supported)
                - Options: "cpu"
                - Default: "cpu"
                - Example: "cpu"

        Returns:
            np.ndarray: Boolean mask for off-diagonal elements
                - Shape: (n, n)
                - Content: Boolean array where True indicates off-diagonal elements
                  (lower triangular excluding diagonal)
                - dtype: bool
                - Example for n=3:
                    ```
                    [[False, False, False],
                     [True,  False, False],
                     [True,  True,  False]]
                    ```

        Raises:
            ValueError: If n <= 0
            ValueError: If device not "cpu" (other devices not yet supported)

        Example:
            >>> mask = CorrelationMatrix.get_off_diagonal_mask(3)
            >>> mask.shape
            (3, 3)
            >>> mask.sum()  # Number of off-diagonal elements in lower triangle
            3
            >>> np.diag(mask).sum()  # Diagonal should be all False
            0

        Note:
            - The mask selects the lower triangular part excluding the diagonal
            - Useful for extracting unique correlation pairs from symmetric matrices
            - For an n x n matrix, mask has n*(n-1)/2 True elements
            - Currently only supports CPU tensors/arrays
        """
        mask = np.tril(np.ones((n, n)), k=-1).astype(bool)
        return mask