"""Data fetcher module for downloading metal price data from Yahoo Finance."""

import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
import logging
import os

from config.settings import DataFetcherConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetalDataFetcher:
    """Fetches metal price data from Yahoo Finance."""
    
    def __init__(self, config: Optional[DataFetcherConfig] = None):
        """Initialize the data fetcher.
        
        Args:
            config: DataFetcherConfig instance. If None, uses default config.
        """
        self.config = config or DataFetcherConfig()
        self._ensure_output_dir()
    
    def _ensure_output_dir(self) -> None:
        """Create output directory if it doesn't exist."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {self.config.output_dir}")
    
    def download_single(self, name: str, ticker: str) -> Optional[pd.DataFrame]:
        """Download data for a single metal.
        
        Args:
            name: Display name for the metal
            ticker: Yahoo Finance ticker symbol
            
        Returns:
            DataFrame with OHLCV data or None if download fails
        """
        logger.info(f"Downloading {name} [{ticker}]...")
        try:
            df = yf.download(
                ticker,
                period=self.config.period,
                interval=self.config.interval,
                progress=False
            )
            
            # Handle MultiIndex columns (Yahoo Finance format change)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            
            if df.empty:
                logger.warning(f"No data for {name}")
                return None
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to download {name}: {e}")
            return None
    
    def download_all(self) -> Dict[str, pd.DataFrame]:
        """Download data for all configured metals.
        
        Returns:
            Dictionary mapping metal name to DataFrame
        """
        data_frames = {}
        
        for name, ticker in self.config.tickers.items():
            df = self.download_single(name, ticker)
            if df is not None:
                data_frames[name] = df
                self._save_raw_data(name, df)
        
        logger.info(f"Successfully downloaded {len(data_frames)} metals")
        return data_frames
    
    def _save_raw_data(self, name: str, df: pd.DataFrame) -> Path:
        """Save raw data to CSV.
        
        Args:
            name: Metal name
            df: DataFrame to save
            
        Returns:
            Path to saved file
        """
        filename = f"{name}_{self.config.interval}_raw.csv"
        filepath = self.config.output_dir / filename
        df.to_csv(filepath)
        logger.info(f"Saved raw data: {filepath}")
        return filepath
    
    def load_merged_prices(self) -> Optional[pd.DataFrame]:
        """Load previously merged price data.
        
        Returns:
            DataFrame with merged close prices or None if not found
        """
        filepath = os.path.join(self.config.output_dir, "all_metals_prices_merged.csv")
        if os.path.exists(filepath):
            df = pd.read_csv(filepath, index_col=0, parse_dates=True)
            logger.info(f"Loaded merged prices: {len(df)} rows, {len(df.columns)} assets")
            return df
        return None
    
    def get_merged_prices(self) -> pd.DataFrame:
        """Get merged price data, downloading if necessary.
        
        Returns:
            DataFrame with merged close prices
        """
        # Try to load existing data
        df = self.load_merged_prices()
        if df is not None and not df.empty:
            return df
        
        # Download fresh data
        data_frames = self.download_all()
        
        if not data_frames:
            raise ValueError("No data could be downloaded")
        
        # Merge close prices
        price_df = pd.DataFrame({
            name: df['Close'] 
            for name, df in data_frames.items()
        })
        
        # Drop all-NaN rows
        price_df.dropna(how='all', inplace=True)
        
        # Save merged data
        filepath = self.config.output_dir / "all_metals_prices_merged.csv"
        price_df.to_csv(filepath)
        logger.info(f"Saved merged prices: {filepath}")
        
        return price_df
    
    @staticmethod
    def get_available_tickers() -> Dict[str, str]:
        """Get list of available metal tickers.
        
        Returns:
            Dictionary of metal names to ticker symbols
        """
        return {
            'Copper (Cu)': 'HG=F',
            'Aluminum (Al)': 'ALI=F',
            'Zinc (Zn)': 'ZNC=F',
            'Nickel (Ni)': 'NIC=F',
            'Lead (Pb)': 'LED=F',
            'Tin (Sn)': 'TIN=F',
            'Iron Ore (Fe)': 'TIO=F',
            'Gold': 'GC=F',
            'Silver': 'SI=F',
            'Palladium (Pa)': 'PA=F',
            'Platinum (Pt)': 'PL=F',
        }


if __name__ == "__main__":
    fetcher = MetalDataFetcher()
    prices = fetcher.get_merged_prices()
    print(f"Loaded prices shape: {prices.shape}")
    print(prices.head())
