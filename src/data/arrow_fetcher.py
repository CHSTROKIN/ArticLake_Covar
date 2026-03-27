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
        
    def iter_merged_prices(self, chunk_rows: int = 5_000_000):
        """Yields resampled OHLC bars chunk by chunk to avoid OOM on huge .arrow files.
        
        Args:
            chunk_rows: Approximate number of arrow rows to process at a time.
        
        Yields:
            pd.DataFrame containing merged close prices for this chunk's time window.
        """
        file_paths = glob.glob(self.data_path)
        if not file_paths:
            if Path(self.data_path).exists():
                file_paths = [self.data_path]
            else:
                raise ValueError(f"No '.arrow' files found matching: {self.data_path}")
                
        file_paths.sort()
        logger.info(f"Streaming '{self.bar_size}' bars from {len(file_paths)} .arrow files matching {self.data_path}")
        
        dataset = ds.dataset(file_paths, format="ipc")
        columns_to_read = ['time', 'symbol', 'contract', 'bestBid', 'bestBidSize', 'bestOffer', 'bestOfferSize']
        columns = [c for c in columns_to_read if c in dataset.schema.names]
        
        remainder = pd.DataFrame()
        
        # Scanner reads in batches lazily out-of-core
        for batch in dataset.to_batches(columns=columns, batch_size=chunk_rows):
            df = batch.to_pandas()
            if df.empty:
                continue
            
            # Combine current batch with the carry-over from the previous batch
            if not remainder.empty:
                df = pd.concat([remainder, df], ignore_index=True)
                
            if 'time' in df.columns:
                df['time'] = pd.to_datetime(df['time'])
            else:
                raise ValueError("Arrow dataset is missing the 'time' column.")
            
            # Since arrow batches are generally ordered, sorting just the combined chunk is sufficient.
            df = df.sort_values('time').reset_index(drop=True)
            
            # Boundary handling: keep the timestamps equal to the maximum time in this chunk for the next iteration
            # to prevent cutting a 1-second bar midway across chunk barriers.
            max_time_raw = df['time'].max()
            
            # Only keep rows strictly BEFORE the max time for current processing
            chunk_to_process = df[df['time'] < max_time_raw].copy()
            # Everything AT max time becomes the remainder for next iteration
            remainder = df[df['time'] >= max_time_raw].copy()
            
            if chunk_to_process.empty:
                continue
                
            # Filter valid market data
            valid_market_data = chunk_to_process[(chunk_to_process['bestBidSize'] > 0) & (chunk_to_process['bestOfferSize'] > 0)].copy()
            valid_market_data = valid_market_data.dropna(subset=['bestBid', 'bestOffer'])
            
            if valid_market_data.empty:
                continue
                
            # Compute mid price
            valid_market_data.loc[:, 'mid_price'] = (valid_market_data['bestBid'] + valid_market_data['bestOffer']) / 2.0
            
            # Filter negative spreads
            valid_market_data = valid_market_data[valid_market_data['mid_price'] > 0]
            if valid_market_data.empty:
                continue
                
            df_time_indexed = valid_market_data.set_index('time')
            
            data_frames = {}
            for original_sym in df_time_indexed['symbol'].unique():
                if original_sym not in SYMBOL_MAP:
                    continue
                    
                mapped_name = SYMBOL_MAP[original_sym]
                sym_df = df_time_indexed[df_time_indexed['symbol'] == original_sym]
                
                # Dynamically choose most liquid contracts in this specific chunk
                contract_counts = sym_df['contract'].value_counts()
                top_contracts = contract_counts.nlargest(self.max_tenors).index.tolist()
                top_contracts.sort()
                
                for contract in top_contracts:
                    contract_df = sym_df[sym_df['contract'] == contract]
                    
                    # Resample taking the last mid_price as the "close" for this bar
                    bars = pd.DataFrame()
                    bars['Close'] = contract_df['mid_price'].resample(self.bar_size).last()
                    bars = bars.dropna()
                    
                    if not bars.empty:
                        col_name = f"{mapped_name}_{contract}"
                        data_frames[col_name] = bars
            
            if data_frames:
                price_df = pd.DataFrame({
                    name: df['Close'] 
                    for name, df in data_frames.items()
                })
                price_df.dropna(how='all', inplace=True)
                
                if not price_df.empty:
                    yield price_df
                    
        # Process the final remainder if required at the absolute end of the stream
        if not remainder.empty:
            valid_market_data = remainder[(remainder['bestBidSize'] > 0) & (remainder['bestOfferSize'] > 0)].copy()
            valid_market_data = valid_market_data.dropna(subset=['bestBid', 'bestOffer'])
            if not valid_market_data.empty:
                valid_market_data.loc[:, 'mid_price'] = (valid_market_data['bestBid'] + valid_market_data['bestOffer']) / 2.0
                valid_market_data = valid_market_data[valid_market_data['mid_price'] > 0]
                if not valid_market_data.empty:
                    df_time_indexed = valid_market_data.set_index('time')
                    data_frames = {}
                    for original_sym in df_time_indexed['symbol'].unique():
                        if original_sym not in SYMBOL_MAP:
                            continue
                        mapped_name = SYMBOL_MAP[original_sym]
                        sym_df = df_time_indexed[df_time_indexed['symbol'] == original_sym]
                        contract_counts = sym_df['contract'].value_counts()
                        top_contracts = contract_counts.nlargest(self.max_tenors).index.tolist()
                        top_contracts.sort()
                        for contract in top_contracts:
                            contract_df = sym_df[sym_df['contract'] == contract]
                            bars = pd.DataFrame()
                            bars['Close'] = contract_df['mid_price'].resample(self.bar_size).last()
                            bars = bars.dropna()
                            if not bars.empty:
                                col_name = f"{mapped_name}_{contract}"
                                data_frames[col_name] = bars
                    if data_frames:
                        price_df = pd.DataFrame({name: df['Close'] for name, df in data_frames.items()})
                        price_df.dropna(how='all', inplace=True)
                        if not price_df.empty:
                            yield price_df
