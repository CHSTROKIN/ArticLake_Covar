"""Data fetcher module for streaming and processing `.arrow` market data."""

import pyarrow.dataset as ds
import pandas as pd
import glob
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Mapping from Arrow symbol labels to the generic metal names expected by the model
SYMBOL_MAP = {
    'AH': 'Aluminum (Al)',
    'CA': 'Copper (Cu)',
    'NI': 'Nickel (Ni)',
    'PB': 'Lead (Pb)',
    'ZS': 'Zinc (Zn)'
}

class ArrowDataFetcher:
    """Fetches high-frequency top-of-book data from `.arrow` files and processes 
    it into OHLC bars compatible with the generic DataProcessor."""
    
    def __init__(self, data_path: str = 'dataset/*.arrow', bar_size: str = '1s', max_tenors: int = 3):
        """Initialize the Arrow data fetcher.
        
        Args:
            data_path: Glob string or specific path to .arrow files.
            bar_size: pandas resample string defining the frequency of the bars 
                      (e.g., '1min', '5min', '10s').
            max_tenors: Maximum number of contracts (tenors) to include per metal.
        """
        self.data_path = data_path
        self.bar_size = bar_size
        self.max_tenors = max_tenors
        
    def get_merged_prices(self) -> pd.DataFrame:
        """Parse the arrow file, filter validity, resample by time, and return 
        a merged close price dataframe just like MetalDataFetcher."""
        
        file_paths = glob.glob(self.data_path)
        if not file_paths:
            if Path(self.data_path).exists():
                file_paths = [self.data_path]
            else:
                raise ValueError(f"No '.arrow' files found matching: {self.data_path}")
                
        logger.info(f"Loading '{self.bar_size}' bars from {len(file_paths)} .arrow files matching {self.data_path}")
        
        dataset = ds.dataset(file_paths, format="ipc")
        
        # Read table to pandas. We only need specific columns to optimize memory.
        columns_to_read = ['time', 'symbol', 'contract', 'bestBid', 'bestBidSize', 'bestOffer', 'bestOfferSize']
        
        df = dataset.to_table(columns=[c for c in columns_to_read if c in dataset.schema.names]).to_pandas()
        
        if 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'])
            df = df.sort_values('time').reset_index(drop=True)
        else:
            raise ValueError("Arrow dataset is missing the 'time' column.")
            
        # Filter valid market data
        valid_market_data = df[(df['bestBidSize'] > 0) & (df['bestOfferSize'] > 0)].copy()
        valid_market_data = valid_market_data.dropna(subset=['bestBid', 'bestOffer'])
        
        logger.info(f"Filtered down to {len(valid_market_data)} valid Orderbook tick rows.")
        
        # Compute mid price
        valid_market_data['mid_price'] = (valid_market_data['bestBid'] + valid_market_data['bestOffer']) / 2.0
        
        # Ensure positive prices for log returns (filters out negative spread contracts)
        valid_market_data = valid_market_data[valid_market_data['mid_price'] > 0]
        
        # Set time as index for resampling
        df_time_indexed = valid_market_data.set_index('time')
        
        # Resample each symbol and contract into its own dataframe
        data_frames = {}
        for original_sym in df_time_indexed['symbol'].unique():
            if original_sym not in SYMBOL_MAP:
                continue
                
            mapped_name = SYMBOL_MAP[original_sym]
            sym_df = df_time_indexed[df_time_indexed['symbol'] == original_sym]
            
            # Find the top `max_tenors` contracts by tick count to ensure we get the most liquid ones
            contract_counts = sym_df['contract'].value_counts()
            top_contracts = contract_counts.nlargest(self.max_tenors).index.tolist()
            top_contracts.sort() # Sort alphabetically to ensure consistent feature ordering
            
            for contract in top_contracts:
                contract_df = sym_df[sym_df['contract'] == contract]
                
                # Resample taking the last mid_price as the "close" for this bar
                bars = pd.DataFrame()
                bars['Close'] = contract_df['mid_price'].resample(self.bar_size).last()
                bars = bars.dropna()
                
                if not bars.empty:
                    col_name = f"{mapped_name}_{contract}"
                    data_frames[col_name] = bars
        
        if not data_frames:
            raise ValueError("No valid resampled data could be produced from the arrow dataset.")
            
        logger.info(f"Resampled {len(data_frames)} active contracts at {self.bar_size} resolution.")
        
        # Merge close prices exactly like the original fetcher
        price_df = pd.DataFrame({
            name: df['Close'] 
            for name, df in data_frames.items()
        })
        
        # Drop all-NaN rows
        price_df.dropna(how='all', inplace=True)
        
        return price_df
