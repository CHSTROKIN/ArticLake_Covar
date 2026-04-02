import pyarrow.dataset as ds
import pandas as pd
import glob
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Mapping from Arrow symbol labels to the generic metal names expected by the model
SYMBOL_MAP = {
    "AH": "Aluminum (Al)",
    "CA": "Copper (Cu)",
    "NI": "Nickel (Ni)",
    "PB": "Lead (Pb)",
    "ZS": "Zinc (Zn)",
}


class ArrowDataFetcher:
    """Fetches high-frequency top-of-book data from `.arrow` files and processes
    it into OHLC bars compatible with the generic DataProcessor."""

    def __init__(
        self, data_path: str = "dataset/*.arrow", bar_size: str = "1s", max_tenors: int = 3
    ):
        """Initialize the Arrow data fetcher.

        Args:
            data_path: Glob string or specific path to .arrow files.
            bar_size: pandas resample string defining the frequency of the bars.
            max_tenors: Maximum number of contracts (tenors) to include per metal.
        """
        self.data_path = data_path
        self.bar_size = bar_size
        self.max_tenors = max_tenors
        self._discovered_assets = None  # Cached list of global Asset_Tenor strings

    def peek_available_assets(self, force_refresh: bool = False) -> list:
        """Pre-scans the dataset to discover all available Metal_Tenor combinations.

        Uses a lazy scanner to identify the most frequent tenors for each symbol
        defined in SYMBOL_MAP, ensuring a consistent column schema for the model.
        The result is cached to a local file to avoid expensive rescans.

        Args:
            force_refresh: If True, ignores the cache and rescans the dataset.

        Returns:
            List of discovered asset strings (e.g., ['Copper (Cu)_1', 'Zinc (Zn)_1']).
        """
        import json
        import hashlib
        import os
        
        # Generate a distinct cache filename based on data_path and max_tenors
        cache_key = f"{self.data_path}_{self.max_tenors}".encode('utf-8')
        cache_hash = hashlib.md5(cache_key).hexdigest()
        
        # Determine cache directory and file
        # If data_path is a directory or glob, try to place cache nearby, else in /tmp
        try:
            base_dir = Path(self.data_path).parent
            if not base_dir.exists() and '*' in self.data_path:
                base_dir = Path(self.data_path.split('*')[0]).parent
                if not base_dir.exists():
                    base_dir = Path('.cache')
        except Exception:
            base_dir = Path('.cache')
            
        base_dir.mkdir(parents=True, exist_ok=True)
        cache_file = base_dir / f"arrow_assets_cache_{cache_hash}.json"

        if not force_refresh and cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    cached_data = json.load(f)
                self._discovered_assets = cached_data.get("assets", [])
                logger.info(f"Loaded {len(self._discovered_assets)} assets from cache: {cache_file}")
                return self._discovered_assets
            except Exception as e:
                logger.warning(f"Failed to read cache {cache_file}: {e}. Rescanning...")

        logger.info("Scanning dataset to discover assets...")
        file_paths = glob.glob(self.data_path)
        if not file_paths:
            if Path(self.data_path).exists():
                file_paths = [self.data_path]
            else:
                return []

        dataset = ds.dataset(file_paths, format="ipc")
        # Scan only identifier columns to minimize I/O overhead
        scanner = dataset.scanner(columns=["symbol", "contract"])

        global_counts = {}
        for batch in scanner.to_batches():
            df_batch = batch.to_pandas()
            for (sym, cont), count in df_batch.groupby(["symbol", "contract"]).size().items():
                if sym not in SYMBOL_MAP:
                    continue
                if sym not in global_counts:
                    global_counts[sym] = {}
                global_counts[sym][cont] = global_counts[sym].get(cont, 0) + count

        all_assets = []
        for sym, contracts in global_counts.items():
            mapped_name = SYMBOL_MAP[sym]
            # Select top-N most liquid contracts (tenors) based on row counts
            sorted_contracts = sorted(contracts.items(), key=lambda x: x[1], reverse=True)
            top_contracts = [c[0] for c in sorted_contracts[: self.max_tenors]]
            top_contracts.sort()

            for cont in top_contracts:
                all_assets.append(f"{mapped_name}_{cont}")

        all_assets.sort()
        self._discovered_assets = all_assets
        logger.info(f"Discovered {len(all_assets)} global assets across dataset.")
        
        # Write to cache
        try:
            with open(cache_file, 'w') as f:
                json.dump({"assets": self._discovered_assets}, f)
            logger.info(f"Saved asset discovery cache to {cache_file}")
        except Exception as e:
            logger.warning(f"Failed to write cache {cache_file}: {e}")
            
        return all_assets

    def _process_chunk(self, df: pd.DataFrame) -> pd.DataFrame:
        """Processes a raw data chunk into aligned OHLC bars.

        Filters data, calculates mid-prices, and resamples. Crucially, it reindexes
        the output to the global asset list, filling missing assets with NaN.

        Args:
            df: Raw pandas DataFrame from Arrow batches.

        Returns:
            Resampled DataFrame aligned to self._discovered_assets.
        """
        if df.empty:
            return pd.DataFrame()

        # Filter valid market data and compute mid price
        valid_data = df[(df["bestBidSize"] > 0) & (df["bestOfferSize"] > 0)].copy()
        valid_data = valid_data.dropna(subset=["bestBid", "bestOffer"])
        if valid_data.empty:
            return pd.DataFrame()

        valid_data.loc[:, "mid_price"] = (valid_data["bestBid"] + valid_data["bestOffer"]) / 2.0
        valid_data = valid_data[valid_data["mid_price"] > 0]

        df_indexed = valid_data.set_index("time")
        data_frames = {}

        # Iterate through the global asset list discovered during peek
        for asset_name in self._discovered_assets:
            # Reverse-map asset_name back to original symbol and contract
            target_sym = None
            target_mapped = None
            for sym, mapped in SYMBOL_MAP.items():
                if asset_name.startswith(mapped):
                    target_sym = sym
                    target_mapped = mapped
                    break

            if not target_sym:
                continue

            contract = asset_name.replace(f"{target_mapped}_", "")

            # Extract and resample specific contract data
            mask = (df_indexed["symbol"] == target_sym) & (df_indexed["contract"] == contract)
            asset_chunk = df_indexed[mask]

            if not asset_chunk.empty:
                resampled = asset_chunk["mid_price"].resample(self.bar_size).last()
                data_frames[asset_name] = resampled

        if not data_frames:
            return pd.DataFrame()

        # Combine into a single DF and force alignment to the global schema
        # Missing assets for this specific time window are filled with NaN
        price_df = pd.DataFrame(data_frames)
        price_df = price_df.reindex(columns=self._discovered_assets)
        price_df.dropna(how="all", inplace=True)

        return price_df

    def iter_merged_prices(
        self,
        chunk_rows: int = 5_000_000,
        start_date: str = None,
        end_date: str = None,
    ):
        """Yields resampled OHLC bars chunk by chunk to avoid OOM.

        Uses Arrow predicate pushdown to filter by date range at the file-read
        layer, so only the requested time window is ever brought into memory.

        Args:
            chunk_rows: Approximate number of arrow rows to process at a time.
            start_date: Optional ISO date string (e.g. "2020-01-01"). Inclusive.
            end_date:   Optional ISO date string (e.g. "2023-12-31"). Exclusive.

        Yields:
            pd.DataFrame containing merged close prices for this chunk's time window.
        """
        if self._discovered_assets is None:
            logger.info("Auto-discovering assets before streaming...")
            self.peek_available_assets()

        file_paths = glob.glob(self.data_path)
        if not file_paths:
            file_paths = [self.data_path] if Path(self.data_path).exists() else []
        file_paths.sort()

        logger.info(
            f"Streaming '{self.bar_size}' bars from {len(file_paths)} .arrow files"
            + (f" | start={start_date}" if start_date else "")
            + (f" | end={end_date}" if end_date else "")
        )

        dataset = ds.dataset(file_paths, format="ipc")
        columns_to_read = [
            "time",
            "symbol",
            "contract",
            "bestBid",
            "bestBidSize",
            "bestOffer",
            "bestOfferSize",
        ]
        columns = [c for c in columns_to_read if c in dataset.schema.names]

        # Build Arrow predicate pushdown filter — rows are filtered at file-read
        # level, so only matching rows ever enter memory.
        import pyarrow.compute as pc

        filter_expr = None
        if start_date is not None:
            ts_start = pd.Timestamp(start_date).to_datetime64()
            f = pc.field("time") >= ts_start
            filter_expr = f if filter_expr is None else (filter_expr & f)
        if end_date is not None:
            ts_end = pd.Timestamp(end_date).to_datetime64()
            f = pc.field("time") < ts_end
            filter_expr = f if filter_expr is None else (filter_expr & f)

        batch_kwargs = dict(columns=columns, batch_size=chunk_rows)
        if filter_expr is not None:
            batch_kwargs["filter"] = filter_expr

        remainder = pd.DataFrame()

        for batch in dataset.to_batches(**batch_kwargs):
            df = batch.to_pandas()
            if df.empty:
                continue

            # Combine current batch with the carry-over from the previous batch
            if not remainder.empty:
                df = pd.concat([remainder, df], ignore_index=True)

            df["time"] = pd.to_datetime(df["time"])
            # Sorting ensures chronological processing for resampling
            df = df.sort_values("time").reset_index(drop=True)

            # Boundary handling: keep data at the max timestamp for the next
            # iteration to prevent cutting a bar midway across chunk barriers.
            max_time = df["time"].max()
            chunk_to_process = df[df["time"] < max_time].copy()
            remainder = df[df["time"] >= max_time].copy()

            processed_df = self._process_chunk(chunk_to_process)
            if not processed_df.empty:
                yield processed_df

        # Final pass for any remaining data points at the end of the stream
        if not remainder.empty:
            final_df = self._process_chunk(remainder)
            if not final_df.empty:
                yield final_df
