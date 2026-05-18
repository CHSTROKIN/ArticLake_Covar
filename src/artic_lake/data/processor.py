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

from artic_lake.data.constants import SYMBOL_MAP, FEATURE_RETURN_SCALE, FEATURE_SIZE_SCALE

logger = logging.getLogger(__name__)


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
    @staticmethod
    def compute_covariance_pandas(price_df: pd.DataFrame, assets: List[str]) -> np.ndarray:
        if not isinstance(price_df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
            
        n = len(assets)
        if price_df.empty or n < 2:
            return np.zeros((n, n), dtype=np.float64)

        valid_series = []
        max_len = 0
        
        # 1. Extract per-asset asynchronous event series from the long table and find the max length for matrix padding
        # Optimized: pre-compute asset_name as numpy array for fast comparison
        asset_names = price_df["asset_name"].values
        mid_prices = price_df["mid_price"].values
        times = price_df.index.values.astype(np.int64)
        
        for col in assets:
            # Use numpy boolean mask instead of pandas filter (much faster)
            mask = asset_names == col
            prices = mid_prices[mask]
            times_masked = times[mask]

            is_spread = "-" in col
            if is_spread:
                valid_mask = ~np.isnan(prices)
            else:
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
            valid_series.append((series, length, is_spread))
            if length > max_len:
                max_len = length
            
        # 2. Pre-allocate contiguous numpy buffers for efficient Numba computation
        starts = np.zeros((n, max_len), dtype=np.int64)
        ends = np.zeros((n, max_len), dtype=np.int64)
        returns = np.zeros((n, max_len), dtype=np.float64)
        lengths = np.zeros(n, dtype=np.int64)
        
        # 3. Populate the Numba-friendly arrays
        for i, (series, length, is_spread) in enumerate(valid_series):
            if length > 0:
                times = series.index.values.astype(np.int64)
                if is_spread:
                    rets = (series.values[1:] - series.values[:-1]) / (np.abs(series.values[:-1]) + 1e-8)
                else:
                    rets = np.log(series.values[1:] / series.values[:-1])
                
                starts[i, :length] = times[:-1]
                ends[i, :length] = times[1:]
                returns[i, :length] = rets
                lengths[i] = length
                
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

            # Spread prices can be negative or zero (they are differentials);
            # outright prices must be positive for log-return validity.
            is_spread = "-" in col
            if is_spread:
                valid_mask = ~np.isnan(prices)
            else:
                valid_mask = (prices > 0.0) & ~np.isnan(prices)
            clean_prices = prices[valid_mask]
            clean_times = times_masked[valid_mask]

            # Operate directly on numpy arrays; avoid pd.Series instantiation entirely
            length = len(clean_prices) - 1 if len(clean_prices) >= 2 else 0
            valid_series.append((clean_times, clean_prices, length, is_spread))
            
            if length > max_len:
                max_len = length
            
        starts = np.zeros((n, max_len), dtype=np.int64)
        ends = np.zeros((n, max_len), dtype=np.int64)
        returns = np.zeros((n, max_len), dtype=np.float64)
        lengths = np.zeros(n, dtype=np.int64)
        
        for i, (clean_times, clean_prices, length, is_spread) in enumerate(valid_series):
            if length > 0:
                if is_spread:
                    rets = (clean_prices[1:] - clean_prices[:-1]) / (np.abs(clean_prices[:-1]) + 1e-8)
                else:
                    rets = np.log(clean_prices[1:] / clean_prices[:-1])
                starts[i, :length] = clean_times[:-1]
                ends[i, :length] = clean_times[1:]
                returns[i, :length] = rets
                lengths[i] = length
                
        # Numba multi-core computation: the real performance hot path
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
        cov_mat = cls.compute_covariance_pandas(price_df, assets)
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
        # Clip off-diagonals first, then force the diagonal to exactly 1.0.
        # Previously the order was reversed, which compressed the diagonal to 0.9999
        # and violated the correlation-matrix definition.
        corr = np.clip(corr, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        return corr
    
    @staticmethod
    def make_psd(cov_mat: np.ndarray, rel_epsilon: float = 1e-8) -> np.ndarray:
        cov_mat = (cov_mat + cov_mat.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(cov_mat)
        # Use a scale-aware floor so near-singular matrices are not uniformly
        # lifted to the same absolute value (which previously collapsed many
        # matrices toward identity after normalization).
        max_eig = max(float(eigenvalues.max()), 1e-16)
        abs_epsilon = max_eig * rel_epsilon
        eigenvalues = np.maximum(eigenvalues, abs_epsilon)
        psd_cov = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        return psd_cov
        
class DataProcessor:
    """[TRANSFORMER] Handles pandas logic: pivoting, resampling, and HY correlation math."""
    
    def __init__(self, bar_size: str = "1s", window_size: int = 100, stride: int = 10, fill_method: str = "ffill", target_horizon: int = 60, n_levels: int = 1):
        self.bar_size = bar_size
        self.window_size = window_size
        self.stride = stride
        self.fill_method = fill_method
        self.target_horizon = target_horizon
        self.n_levels = n_levels

    def _raw_to_bars_and_ticks(self, df: pd.DataFrame, available_assets: list, min_total_size: float = 1.0) -> Tuple[pd.DataFrame, pd.DataFrame]:
        mask = df["symbol"].isin(SYMBOL_MAP)
        if not mask.any():
            return pd.DataFrame(), pd.DataFrame()

        valid_data = df[mask].copy()

        # Drop ticks with non-positive prices or zero total size (no liquidity)
        valid_data = valid_data[
            (valid_data["bestBid"] > 0) &
            (valid_data["bestOffer"] > 0) &
            (valid_data["bestBidSize"] + valid_data["bestOfferSize"] >= min_total_size)
        ].copy()
        if valid_data.empty: return pd.DataFrame(), pd.DataFrame()

        # Fast column construction
        valid_data["asset_name"] = [SYMBOL_MAP[s] + "_" + str(c) for s, c in zip(valid_data["symbol"], valid_data["contract"])]
        valid_data = valid_data[valid_data["asset_name"].isin(set(available_assets))].copy()
        if valid_data.empty: return pd.DataFrame(), pd.DataFrame()

        bid = valid_data["bestBid"].values
        ask = valid_data["bestOffer"].values
        valid_data["mid_price"] = (bid + ask) / 2

        features = ["mid_price", "bestBidSize", "bestOfferSize"]

        if self.n_levels > 1:
            is_spread_tick = valid_data["asset_name"].str.contains("-")
            best_b = valid_data["bestBid"]
            best_o = valid_data["bestOffer"]
            for k in range(2, self.n_levels + 1):
                bid_col   = f"bidPrc_level_{k}"
                offer_col = f"offerPrc_level_{k}"
                bsz_col   = f"bidSize_level_{k}"
                osz_col   = f"offerSize_level_{k}"
                if bid_col not in valid_data.columns:
                    break
                bid_k  = valid_data[bid_col].astype(float)
                off_k  = valid_data[offer_col].astype(float)
                # Bid depth: how far level k is below best bid
                bd = pd.Series(0.0, index=valid_data.index)
                om = ~is_spread_tick & (bid_k > 0) & (best_b > 0)
                bd[om] = np.log(best_b[om] / bid_k[om]).clip(lower=0)
                sm = is_spread_tick
                bd[sm] = (best_b[sm] - bid_k[sm]) / (best_b[sm].abs() + 1e-8)
                # Offer depth: how far level k is above best offer
                od = pd.Series(0.0, index=valid_data.index)
                om2 = ~is_spread_tick & (off_k > 0) & (best_o > 0)
                od[om2] = np.log(off_k[om2] / best_o[om2]).clip(lower=0)
                od[sm]  = (off_k[sm] - best_o[sm]) / (best_o[sm].abs() + 1e-8)
                valid_data[f"bid_depth_{k}"]   = bd.fillna(0)
                valid_data[f"offer_depth_{k}"] = od.fillna(0)
                valid_data[f"bid_size_{k}"]    = np.log(valid_data[bsz_col].astype(float) + 1)
                valid_data[f"offer_size_{k}"]  = np.log(valid_data[osz_col].astype(float) + 1)
                features.extend([f"bid_depth_{k}", f"offer_depth_{k}",
                                  f"bid_size_{k}", f"offer_size_{k}"])
        mi = pd.MultiIndex.from_product([features, available_assets])
        
        # Extract ticks (set_index does not sort by default, leveraging existing ordering)
        tick_df = valid_data[["time", "asset_name", "mid_price"]].set_index("time")

        # Downsample -> C-level dedup (sort-free O(N)) -> 2D reshape
        valid_data["bar_time"] = valid_data["time"].dt.floor(self.bar_size)
        last_ticks = valid_data.drop_duplicates(subset=["bar_time", "asset_name"], keep="last")
        
        # Note: pivot performs a lightweight index reshuffle internally in Pandas,
        # but since last_ticks is already heavily compressed (e.g. only a few rows per second), the cost is negligible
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
                # Only nullify non-positive prices for outrights;
                # spread prices can be negative or zero.
                spread_cols = [c for c in mid.columns if "-" in c]
                outright_cols = [c for c in mid.columns if "-" not in c]
                if outright_cols:
                    mid_sub = mid[outright_cols].copy()
                    mid_sub[mid_sub <= 0.0] = np.nan
                    mid[outright_cols] = mid_sub
                data["mid_price"] = mid
        else:
            data[data <= 0.0] = np.nan

        return data.ffill() if self.fill_method == "ffill" else data.dropna()

    def compute_log_returns(self, price_df: pd.DataFrame) -> pd.DataFrame:
        if isinstance(price_df.columns, pd.MultiIndex):
            returns = pd.DataFrame(index=price_df.index, columns=price_df.columns)
            features = price_df.columns.levels[0]
            if "mid_price" in features:
                mid = price_df["mid_price"]
                spread_cols = [c for c in mid.columns if "-" in c]
                outright_cols = [c for c in mid.columns if "-" not in c]
                ret = pd.DataFrame(index=mid.index, columns=mid.columns, dtype=np.float64)
                if outright_cols:
                    ret[outright_cols] = np.log(mid[outright_cols] / mid[outright_cols].shift(1))
                if spread_cols:
                    ret[spread_cols] = (mid[spread_cols] - mid[spread_cols].shift(1)) / (mid[spread_cols].shift(1).abs() + 1e-8)
                returns["mid_price"] = ret.replace([np.inf, -np.inf], 0).fillna(0)
            if "bestBidSize" in features:
                returns["bestBidSize"] = np.log(price_df["bestBidSize"].fillna(0) + 1)
            if "bestOfferSize" in features:
                returns["bestOfferSize"] = np.log(price_df["bestOfferSize"].fillna(0) + 1)
            # Level features are pre-computed in _raw_to_bars_and_ticks; copy as-is
            known = {"mid_price", "bestBidSize", "bestOfferSize"}
            for feat in features:
                if feat not in known:
                    returns[feat] = price_df[feat].fillna(0)
            return returns
        else:
            returns = np.log(price_df / price_df.shift(1))
            return returns.replace([np.inf, -np.inf], 0).fillna(0)

    def process_data(self, filled_prices: pd.DataFrame, raw_tick_df: pd.DataFrame, asset_cols: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[pd.Timestamp]]:
        clean_returns = self.compute_log_returns(filled_prices)
        X_data, Y_data, V_data, P_start_data, P_end_data, timestamps = [], [], [], [], [], []
        total_sampled = len(filled_prices)

        # ==========================================
        # 1. Pre-loop: downgrade all Pandas data to NumPy arrays
        # ==========================================

        # Extract feature arrays (X)
        is_multi = isinstance(clean_returns.columns, pd.MultiIndex)
        if is_multi:
            # Pre-fetch numpy .values to eliminate any .iloc inside the loop
            def get_arr(feat):
                if feat in clean_returns.columns.levels[0]:
                    return clean_returns[feat][asset_cols].values
                return np.zeros((total_sampled, len(asset_cols)), dtype=np.float32)

            arr_mid = get_arr("mid_price")
            arr_bid = get_arr("bestBidSize")
            arr_off = get_arr("bestOfferSize")
            # Pre-fetch arrays for each additional order book level
            level_arrs = []
            for k in range(2, self.n_levels + 1):
                level_arrs.append((
                    get_arr(f"bid_depth_{k}"),
                    get_arr(f"offer_depth_{k}"),
                    get_arr(f"bid_size_{k}"),
                    get_arr(f"offer_size_{k}"),
                ))
        else:
            arr_single = clean_returns[asset_cols].values
            level_arrs = []

        # Extract target arrays (Y)
        tick_times = raw_tick_df.index.values.astype(np.int64)
        tick_assets = raw_tick_df["asset_name"].values
        tick_prices = raw_tick_df["mid_price"].values
        
        # Extract the time axis for boundary checks
        bar_times_int = filled_prices.index.values.astype(np.int64)
        bar_times_pd = filled_prices.index # Used for the final timestamp record

        # Extract mid-price array for target-period price access
        mid_prices_arr = filled_prices["mid_price"][asset_cols].values  # (N_bars, n_assets)

        # ==========================================
        # 2. Hot loop: 100% pure NumPy memory slicing inside
        # ==========================================
        for t in range(self.window_size, total_sampled, self.stride):
            if t + self.target_horizon - 1 >= total_sampled: 
                break
                
            # --- Build the X window (no .iloc at all) ---
            start_x = t - self.window_size
            if is_multi:
                n_feat = 3 + 4 * len(level_arrs)
                x_window = np.zeros((self.window_size, len(asset_cols), n_feat), dtype=np.float32)
                x_window[:, :, 0] = arr_mid[start_x:t] * FEATURE_RETURN_SCALE
                x_window[:, :, 1] = arr_bid[start_x:t] / FEATURE_SIZE_SCALE
                x_window[:, :, 2] = arr_off[start_x:t] / FEATURE_SIZE_SCALE
                for j, (arr_bd, arr_od, arr_bs, arr_os) in enumerate(level_arrs):
                    base = 3 + 4 * j
                    x_window[:, :, base + 0] = arr_bd[start_x:t] * FEATURE_RETURN_SCALE
                    x_window[:, :, base + 1] = arr_od[start_x:t] * FEATURE_RETURN_SCALE
                    x_window[:, :, base + 2] = arr_bs[start_x:t] / FEATURE_SIZE_SCALE
                    x_window[:, :, base + 3] = arr_os[start_x:t] / FEATURE_SIZE_SCALE
            else:
                x_window = arr_single[start_x:t] * FEATURE_RETURN_SCALE

            # --- Build the Y window ---
            target_start_time_int = bar_times_int[t]
            target_end_time_int = bar_times_int[t + self.target_horizon - 1]
            
            start_idx = np.searchsorted(tick_times, target_start_time_int, side='left')
            end_idx = np.searchsorted(tick_times, target_end_time_int, side='right')

            if start_idx >= end_idx: 
                continue

            window_times = tick_times[start_idx:end_idx]
            window_assets = tick_assets[start_idx:end_idx]
            window_prices = tick_prices[start_idx:end_idx]

            # Compute the HY matrix and the target-period standard deviation
            hy_cov = HayashiYoshidaEstimator.compute_covariance(window_times, window_assets, window_prices, assets=asset_cols)

            # Extract target period's volatility BEFORE make_psd (since make_psd reshapes the matrix)
            target_vol = np.sqrt(np.maximum(np.diag(hy_cov), 1e-12))

            # Apply PSD correction and convert to correlation
            hy_cov = HayashiYoshidaEstimator.make_psd(hy_cov)
            hy_corr = HayashiYoshidaEstimator.covariance_to_correlation(hy_cov)

            X_data.append(x_window)
            Y_data.append(hy_corr)
            V_data.append(target_vol)
            P_start_data.append(mid_prices_arr[t])
            P_end_data.append(mid_prices_arr[t + self.target_horizon - 1])
            timestamps.append(bar_times_pd[t + self.target_horizon - 1])

        return (np.array(X_data, dtype=np.float32), np.array(Y_data, dtype=np.float32),
                np.array(V_data, dtype=np.float32), np.array(P_start_data, dtype=np.float32),
                np.array(P_end_data, dtype=np.float32), timestamps)

    def iter_process(self, raw_stream: Iterator[pd.DataFrame], available_assets: list):
        price_buffer = []
        tick_buffer = []
        accumulated_price_len = 0
        
        for raw_chunk in raw_stream:
            # 1. Convert the current chunk
            price_df, tick_df = self._raw_to_bars_and_ticks(raw_chunk, available_assets)
            
            if price_df.empty:
                continue
                
            # 2. Append to a plain Python list to avoid Pandas memory copies
            price_buffer.append(price_df)
            tick_buffer.append(tick_df)
            accumulated_price_len += len(price_df)
            
            required_len = self.window_size + self.target_horizon
            
            # 3. Only run pd.concat once enough data has accumulated
            if accumulated_price_len >= required_len:
                combined_price = pd.concat(price_buffer)
                combined_price = combined_price[~combined_price.index.duplicated(keep="last")].sort_index()
                combined_tick = pd.concat(tick_buffer)
                filled_prices = self.clean_data(combined_price, available_assets)
                
                X_chunk, Y_chunk, V_chunk, P_start_chunk, P_end_chunk, T_chunk = self.process_data(filled_prices, combined_tick, available_assets)
                if len(T_chunk) > 0:
                    yield X_chunk, Y_chunk, V_chunk, P_start_chunk, P_end_chunk, T_chunk
                
                L = len(combined_price)

                # Match the iteration in process_data: t starts at window_size,
                # steps by stride, and must satisfy t + target_horizon - 1 < L.
                last_t = None
                for t in range(self.window_size, L, self.stride):
                    if t + self.target_horizon - 1 >= L:
                        break
                    last_t = t

                if last_t is None:
                    # Nothing was actually yielded; keep the entire buffer intact.
                    price_buffer = [filled_prices]
                    tick_buffer = [combined_tick]
                    accumulated_price_len = len(filled_prices)
                    continue

                t_next_start = last_t + self.stride
                # Guard against negative index when window_size exceeds t_next_start.
                keep_start_idx = max(0, t_next_start - self.window_size)

                # Use filled_prices (ffill'd) so illiquid assets carry their last
                # known price into the next chunk, preventing NaN in p_start/p_end.
                remainder_price = filled_prices.iloc[keep_start_idx:].copy()
                if remainder_price.empty:
                    price_buffer = []
                    tick_buffer = []
                    accumulated_price_len = 0
                    continue

                cutoff_time = remainder_price.index[0]
                remainder_tick = combined_tick[combined_tick.index >= cutoff_time].copy()
                price_buffer = [remainder_price]
                tick_buffer = [remainder_tick]
                accumulated_price_len = len(remainder_price)

        if price_buffer and accumulated_price_len > 0:
            logger.warning(
                "iter_process: %d bar rows remain in the buffer at end of stream "
                "(need %d = window_size + target_horizon). These samples are discarded.",
                accumulated_price_len,
                self.window_size + self.target_horizon,
            )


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