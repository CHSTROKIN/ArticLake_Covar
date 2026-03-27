"""Data processor module with Hayashi-Yoshida correlation estimator."""

import pandas as pd
import numpy as np
from typing import Optional, Tuple, List
import logging

logger = logging.getLogger(__name__)


class HayashiYoshidaEstimator:
    """Hayashi-Yoshida estimator for asynchronous correlation estimation."""
    
    @staticmethod
    def compute_covariance(price_df: pd.DataFrame) -> np.ndarray:
        """Compute Hayashi-Yoshida covariance matrix.
        
        Args:
            price_df: DataFrame with price data (can contain NaN for async data)
            
        Returns:
            Covariance matrix (n_assets x n_assets)
        """
        assets = price_df.columns
        n = len(assets)
        cov_mat = np.zeros((n, n))
        
        # Compute log returns, fill NaN with 0 for HY calculation
        log_ret = np.log(price_df / price_df.shift(1)).fillna(0)
        
        for i in range(n):
            for j in range(n):
                if i == j:
                    # Variance: sum of squared returns
                    cov_mat[i, j] = (log_ret.iloc[:, i] ** 2).sum()
                else:
                    # Covariance: sum of product of returns
                    # For HY, we sum only when both have non-zero returns
                    # (i.e., overlapping intervals)
                    cov_mat[i, j] = (log_ret.iloc[:, i] * log_ret.iloc[:, j]).sum()
        
        return cov_mat
    
    @staticmethod
    def covariance_to_correlation(cov_mat: np.ndarray) -> np.ndarray:
        """Convert covariance matrix to correlation matrix.
        
        Args:
            cov_mat: Covariance matrix
            
        Returns:
            Correlation matrix
        """
        diag = np.diag(cov_mat)
        with np.errstate(divide='ignore', invalid='ignore'):
            inv_std = 1.0 / np.sqrt(diag)
        
        inv_std[np.isinf(inv_std)] = 0
        inv_std[np.isnan(inv_std)] = 0
        
        D_inv = np.diag(inv_std)
        return D_inv @ cov_mat @ D_inv
    
    @classmethod
    def compute_correlation(cls, price_df: pd.DataFrame) -> np.ndarray:
        """Compute Hayashi-Yoshida correlation matrix.
        
        Args:
            price_df: DataFrame with price data
            
        Returns:
            Correlation matrix
        """
        cov_mat = cls.compute_covariance(price_df)
        
        # Add small regularization for numerical stability
        cov_mat += np.eye(len(cov_mat)) * 1e-6
        
        return cls.covariance_to_correlation(cov_mat)


class DataProcessor:
    """Processes raw price data for model training."""
    
    def __init__(
        self, 
        window_size: int = 100, 
        stride: int = 10,
        fill_method: str = "ffill"
    ):
        """Initialize the data processor.
        
        Args:
            window_size: Size of rolling window for target computation
            stride: Step size for sliding window
            fill_method: Method to fill NaN values ('ffill', 'bfill', 'drop')
        """
        self.window_size = window_size
        self.stride = stride
        self.fill_method = fill_method
    
    def prepare_data(
        self, 
        price_df: pd.DataFrame, 
        asset_cols: List[str]
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare data with forward/backward filling.
        
        Args:
            price_df: Raw price DataFrame
            asset_cols: List of asset columns to use
            
        Returns:
            Tuple of (filled_prices, raw_prices)
        """
        # Select relevant columns
        data = price_df[asset_cols].copy()
        
        # Convert to numeric
        for col in asset_cols:
            data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Keep raw prices for target computation (HY needs NaN structure)
        raw_prices = data.copy()
        
        # Fill prices for input features
        if self.fill_method == "ffill":
            filled_prices = data.ffill().bfill()
        elif self.fill_method == "bfill":
            filled_prices = data.bfill()
        else:
            filled_prices = data.dropna()
        
        return filled_prices, raw_prices
    
    def compute_log_returns(self, price_df: pd.DataFrame) -> pd.DataFrame:
        """Compute log returns.
        
        Args:
            price_df: Price DataFrame
            
        Returns:
            DataFrame of log returns
        """
        returns = np.log(price_df / price_df.shift(1)).fillna(0)
        return returns
    
    def create_samples(
        self,
        filled_prices: pd.DataFrame,
        raw_prices: pd.DataFrame,
        asset_cols: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create training samples (X: past returns, Y: next period HY correlation).
        
        Args:
            filled_prices: Forward-filled price data
            raw_prices: Raw price data with NaN
            asset_cols: List of asset columns
            
        Returns:
            Tuple of (X_data, Y_data) as numpy arrays
        """
        # Compute log returns from filled prices
        clean_returns = self.compute_log_returns(filled_prices)
        
        X_data = []
        Y_data = []
        
        # logger.info(
        #     f"Creating samples (window={self.window_size}, stride={self.stride})..."
        # )
        
        for t in range(self.window_size, len(raw_prices), self.stride):
            # Input: past window of returns
            x_window = clean_returns.iloc[t - self.window_size:t].values
            
            # Target: HY correlation for next window (using raw prices with NaN)
            target_window = raw_prices.iloc[t:t + self.window_size]
            
            if len(target_window) < self.window_size:
                break
            
            # Compute HY correlation matrix
            hy_corr = HayashiYoshidaEstimator.compute_correlation(target_window)
            
            X_data.append(x_window)
            Y_data.append(hy_corr)
        
        if len(X_data) == 0:
            raise ValueError(
                "No samples generated. Check window_size and data length."
            )
        
        X_data = np.array(X_data, dtype=np.float32)
        Y_data = np.array(Y_data, dtype=np.float32)
        
        # logger.info(f"Generated {len(X_data)} samples")
        # logger.info(f"X shape: {X_data.shape}, Y shape: {Y_data.shape}")
        
        return X_data, Y_data
    
    def split_data(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        train_split: float = 0.8
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train and test sets.
        
        Args:
            X: Input data
            Y: Target data
            train_split: Fraction for training
            
        Returns:
            Tuple of (X_train, X_test, Y_train, Y_test)
        """
        split_idx = int(len(X) * train_split)
        
        X_train, X_test = X[:split_idx], X[split_idx:]
        Y_train, Y_test = Y[:split_idx], Y[split_idx:]
        
        logger.info(
            f"Train: {len(X_train)} samples, Test: {len(X_test)} samples"
        )
        
        return X_train, X_test, Y_train, Y_test


class CorrelationMatrix:
    """Utility class for correlation matrix operations."""
    
    @staticmethod
    def compute_rolling(
        prices: pd.DataFrame,
        window: int,
        asset_col: str,
        other_cols: List[str]
    ) -> pd.DataFrame:
        """Compute rolling correlation with a reference asset.
        
        Args:
            prices: Price DataFrame
            window: Rolling window size
            asset_col: Reference asset column
            other_cols: Other assets to correlate
            
        Returns:
            DataFrame with rolling correlations
        """
        returns = np.log(prices / prices.shift(1)).fillna(0)
        
        ref_returns = returns[asset_col]
        rolling_corrs = pd.DataFrame(index=returns.index)
        
        for col in other_cols:
            rolling_corrs[col] = ref_returns.rolling(window).corr(returns[col])
        
        return rolling_corrs
    
    @staticmethod
    def get_off_diagonal_mask(n: int, device: str = "cpu") -> np.ndarray:
        """Get mask for off-diagonal elements.
        
        Args:
            n: Matrix dimension
            device: Device for tensor
            
        Returns:
            Boolean mask
        """
        mask = np.tril(np.ones((n, n)), k=-1).astype(bool)
        return mask
