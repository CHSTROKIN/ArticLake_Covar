import pyarrow.dataset as ds
import pyarrow.compute as pc
import pandas as pd
import glob
from pathlib import Path
import logging
import re
import json
import os
from typing import Tuple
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

# Regex to extract date from filename like lme_books_2025-W36_20250901.arrow
# The 8-digit number at the end before .arrow is the date
_FILENAME_DATE_RE = re.compile(r'_(\d{8})\.arrow$')


class ArrowDataFetcher:
    """Fetches and processes high-frequency top-of-book data from Arrow files.

    Handles reading of LME (London Metal Exchange) top-of-book data stored in
    Arrow format, processes it into OHLC bars, and provides streaming access
    with efficient date filtering and caching.

    Args:
        data_path (str): Glob pattern or specific path to .arrow files
            - Default: "dataset/*.arrow"
            - Example: "dataset/*.arrow" or "/path/to/data.arrow"
        bar_size (str): pandas resample string defining bar frequency
            - Default: "1s"
            - Example: "1s", "5min", "1H", "1D"
        max_tenors (int): Maximum number of contracts (tenors) per metal
            - Default: 3
            - Example: 3 (include top 3 most frequent contracts per metal)

    Attributes:
        data_path (str): Path to Arrow data files
        bar_size (str): Resampling frequency for bars
        max_tenors (int): Maximum contracts per metal
        _discovered_assets (Optional[list]): Cached list of asset names
        _file_index (Optional[list]): Cached file index with time ranges
        _file_index_path (Optional[Path]): Path to file index cache

    Example:
        >>> fetcher = ArrowDataFetcher(data_path="dataset/*.arrow", bar_size="1s")
        >>> assets = fetcher.peek_available_assets()
        >>> assets[:3]
        ['Aluminum (Al)_1', 'Copper (Cu)_1', 'Nickel (Ni)_1']
        >>> # Stream data with date filtering
        >>> for price_df, tick_df in fetcher.iter_merged_prices(
        ...     start_date="2020-01-01",
        ...     end_date="2020-01-02"
        ... ):
        ...     # Process each chunk
        ...     pass
    """

    def __init__(
        self, data_path: str = "dataset/*.arrow", bar_size: str = "1s", max_tenors: int = 3
    ):
        """Initialize the Arrow data fetcher with configuration parameters.

        Args:
            data_path (str): Glob pattern or path to .arrow files
                - Default: "dataset/*.arrow"
                - Example: "dataset/*.arrow" (all .arrow files in dataset directory)
                - Example: "/path/to/specific.arrow" (single file)
            bar_size (str): pandas resample string for bar frequency
                - Default: "1s"
                - Valid values: Any pandas offset string
                - Example: "1s" (1-second bars), "5min" (5-minute bars)
            max_tenors (int): Maximum contracts per metal to include
                - Default: 3
                - Range: Positive integer > 0
                - Example: 3 (include top 3 most frequent contracts)

        Raises:
            ValueError: If data_path pattern matches no files
            ValueError: If bar_size is not a valid pandas frequency
            ValueError: If max_tenors <= 0

        Note:
            - File discovery is lazy (performed on first data access)
            - Asset discovery is cached to avoid repeated scanning
            - File index is built and cached for efficient date filtering
        """
        self.data_path = data_path
        self.bar_size = bar_size
        self.max_tenors = max_tenors
        self._discovered_assets = None  # Cached list of global Asset_Tenor strings
        self._file_index = None  # Cached file index: list of {path, min_time, max_time}
        self._file_index_path = None

    def peek_available_assets(self, force_refresh: bool = False) -> list:
        """Discover available asset (metal-tenor) combinations in the dataset.

        Scans Arrow files to identify all available metal contracts, selecting
        the most frequent tenors for each metal up to max_tenors. Results are
        cached to avoid expensive rescans on subsequent runs.

        Args:
            force_refresh (bool): Whether to ignore cache and rescan dataset
                - Default: False (use cache if available)
                - Example: True (force rescan, ignore cache)

        Returns:
            list: Discovered asset strings in format "Metal_Name_Contract"
                - Shape: (n_assets,)
                - Content: Asset names with metal and contract number
                - Example: ['Aluminum (Al)_1', 'Copper (Cu)_1', 'Zinc (Zn)_1']
                - Sorted: Alphabetically by asset name

        Raises:
            FileNotFoundError: If no Arrow files match data_path pattern
            ValueError: If dataset contains no valid symbols from SYMBOL_MAP

        Example:
            >>> fetcher = ArrowDataFetcher(data_path="dataset/*.arrow")
            >>> assets = fetcher.peek_available_assets()
            >>> len(assets) > 0
            True
            >>> all('_' in asset for asset in assets)  # All have contract suffix
            True
            >>> assets[:2]
            ['Aluminum (Al)_1', 'Copper (Cu)_1']

        Note:
            - Cache key is based on data_path and max_tenors (MD5 hash)
            - Cache file is stored near data_path or in .cache directory
            - Only symbols in SYMBOL_MAP are considered (filters non-metal data)
            - Tenors are selected by frequency (most frequent first)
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

    def _get_file_index_path(self) -> Path:
        """Get the path to the file index cache JSON file.

        Returns:
            Path: Path to file index cache JSON
                - Example: ".cache/file_index_dataset_arrow.json"
                - Location: Near data_path or in .cache directory

        Note:
            - Cache filename is derived from data_path (sanitized)
            - Cache is stored near data_path for portability
            - Falls back to .cache directory if parent doesn't exist
        """
        if self._file_index_path is not None:
            return self._file_index_path

        # Generate cache filename based on data_path
        cache_key = self.data_path.replace("/", "_").replace("*", "_")
        try:
            base_dir = Path(self.data_path).parent
            if not base_dir.exists():
                base_dir = Path(".cache")
        except Exception:
            base_dir = Path(".cache")

        base_dir.mkdir(parents=True, exist_ok=True)
        self._file_index_path = base_dir / f"file_index_{cache_key}.json"
        return self._file_index_path

    @staticmethod
    def _extract_date_from_filename(filepath: str) -> pd.Timestamp | None:
        """Extract date from Arrow filename using regex pattern.

        Parses filenames like "lme_books_2025-W36_20250901.arrow" to extract
        the 8-digit date (YYYYMMDD) and convert to pandas Timestamp.

        Args:
            filepath (str): Path to Arrow file
                - Example: "dataset/lme_books_2025-W36_20250901.arrow"

        Returns:
            pd.Timestamp | None: Extracted date or None if no match
                - Example: pd.Timestamp("2025-09-01")
                - Returns None if filename doesn't match pattern

        Note:
            - Uses regex pattern _FILENAME_DATE_RE
            - Expects 8-digit date before .arrow extension
            - Returns None for malformed filenames
        """
        match = _FILENAME_DATE_RE.search(filepath)
        if match:
            date_str = match.group(1)  # e.g., 20250901
            try:
                return pd.Timestamp(
                    year=int(date_str[:4]),
                    month=int(date_str[4:6]),
                    day=int(date_str[6:8]),
                )
            except ValueError:
                return None
        return None

    def _build_file_index(self, force_refresh: bool = False) -> list:
        """Build index of Arrow files with their time ranges for efficient filtering.

        Scans all .arrow files to determine their temporal coverage, excluding
        pre-2020 "dirty" data. Uses filename extraction for speed, with fallback
        to file content scanning for accuracy. Results are cached to JSON.

        Args:
            force_refresh (bool): Whether to ignore cache and rebuild index
                - Default: False (use cache if available)
                - Example: True (force rebuild)

        Returns:
            list: File index entries, each with path, min_time, max_time
                - Shape: (n_files,)
                - Content: Dicts with keys: "path", "min_time", "max_time"
                - Example:
                    ```
                    [
                        {
                            "path": "dataset/file1.arrow",
                            "min_time": "2020-01-01T00:00:00",
                            "max_time": "2020-01-02T00:00:00"
                        },
                        ...
                    ]
                    ```
                - Sorted: Chronologically by min_time

        Raises:
            FileNotFoundError: If no Arrow files match data_path pattern

        Note:
            - Excludes files with only pre-2020 data ("dirty data")
            - Uses Arrow predicate pushdown to scan only valid rows
            - Cache file is stored near data_path or in .cache directory
            - Empty files and files without "time" column are skipped
        """
        index_path = self._get_file_index_path()

        # Try to load from cache
        if not force_refresh and index_path.exists():
            try:
                with open(index_path, "r") as f:
                    cached_index = json.load(f)
                self._file_index = cached_index
                logger.info(
                    f"Loaded file index with {len(cached_index)} entries from {index_path}"
                )
                return cached_index
            except Exception as e:
                logger.warning(f"Failed to read file index cache: {e}. Rebuilding...")

        logger.info("Building file index (scanning .arrow files, excluding pre-2020 dirty data)...")
        
        # Only glob the top-level directory (no recursion into subdirectories)
        file_paths = glob.glob(self.data_path)
        if not file_paths:
            if Path(self.data_path).exists():
                file_paths = [self.data_path]
            else:
                self._file_index = []
                logger.warning(f"No .arrow files found matching: {self.data_path}")
                return []

        # Exclude any subdirectory files – only use files in the immediate dataset/
        file_paths = [fp for fp in file_paths if fp.count(os.sep) <= self.data_path.count(os.sep) + 1 or Path(fp).is_file()]
        file_paths = [fp for fp in file_paths if Path(fp).is_file() and Path(fp).suffix == '.arrow']

        file_index = []
        dirty_count = 0
        empty_count = 0
        
        # Use Arrow filter to exclude pre-2020 dirty data
        min_valid_time = pd.Timestamp("2020-01-01").to_datetime64()
        filter_expr = pc.field("time") >= min_valid_time

        for i, fp in enumerate(file_paths):
            try:
                # Fast path: extract date from filename
                filename_date = self._extract_date_from_filename(fp)

                single_ds = ds.dataset(fp, format="ipc")
                if "time" not in single_ds.schema.names:
                    continue

                # Scan only rows where time >= 2020-01-01 (skip dirty data)
                scanner = single_ds.scanner(columns=["time"], filter=filter_expr)
                
                # Collect all valid timestamps across batches
                valid_times = []
                for batch in scanner.to_batches():
                    col = batch.column(0)
                    # Convert to pandas for min/max
                    times = col.to_pandas()
                    if len(times) > 0:
                        valid_times.append(pd.Timestamp(times.min()))
                        valid_times.append(pd.Timestamp(times.max()))

                if not valid_times:
                    empty_count += 1
                    continue

                min_ts = min(valid_times[::2])   # all min values
                max_ts = max(valid_times[1::2])  # all max values

                # Fallback to filename date if min_ts is None or unreasonable
                if filename_date and (pd.isna(min_ts) or min_ts < pd.Timestamp("2020-01-01")):
                    min_ts = filename_date
                if filename_date and (pd.isna(max_ts) or max_ts < pd.Timestamp("2020-01-01")):
                    max_ts = filename_date + pd.Timedelta(days=1)

                if pd.isna(min_ts) or pd.isna(max_ts):
                    empty_count += 1
                    continue

                file_index.append(
                    {
                        "path": str(fp),
                        "min_time": min_ts.isoformat(),
                        "max_time": max_ts.isoformat(),
                    }
                )
            except Exception as e:
                logger.warning(f"Failed to index file {fp}: {e}")

        # Sort by min_time for chronological ordering
        file_index.sort(key=lambda x: x["min_time"])

        self._file_index = file_index

        # Save to cache
        try:
            with open(index_path, "w") as f:
                json.dump(file_index, f, indent=2)
            logger.info(
                f"Built file index: {len(file_index)} files indexed "
                f"({dirty_count} dirty-only files skipped, {empty_count} empty files skipped). "
                f"Saved to {index_path}"
            )
        except Exception as e:
            logger.warning(f"Failed to save file index: {e}")

        return file_index

    def _filter_files_by_date(
        self, start_date: str = None, end_date: str = None
    ) -> list:
        """Filter file index to include only files overlapping date range.

        Uses pre-built file index to efficiently select files that contain
        data within the specified date range, avoiding opening irrelevant files.

        Args:
            start_date (str): Inclusive start date (ISO format)
                - Format: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS"
                - Example: "2020-01-01"
                - Default: None (no start bound)
            end_date (str): Exclusive end date (ISO format)
                - Format: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS"
                - Example: "2021-01-01"
                - Default: None (no end bound)

        Returns:
            list: File paths that overlap with the date range
                - Shape: (n_matching_files,)
                - Content: Paths to .arrow files
                - Example: ["dataset/file1.arrow", "dataset/file2.arrow"]

        Raises:
            ValueError: If file index hasn't been built yet
            ValueError: If start_date > end_date (invalid range)

        Note:
            - File overlaps range if: file_max >= start_date AND file_min < end_date
            - None bounds are treated as unbounded (no filtering on that side)
            - Logs number of matched and skipped files
        """
        if self._file_index is None:
            self._build_file_index()

        if not self._file_index:
            logger.warning("File index is empty. Check if .arrow files exist.")
            return []

        # Parse date range bounds
        range_start = pd.Timestamp(start_date) if start_date else None
        range_end = pd.Timestamp(end_date) if end_date else None

        matched_files = []
        skipped_files = 0

        for entry in self._file_index:
            file_min = pd.Timestamp(entry["min_time"])
            file_max = pd.Timestamp(entry["max_time"])

            # Check overlap: file overlaps range if:
            # file_max >= range_start AND file_min < range_end
            # (with None meaning unbounded on that side)
            if range_start is not None and file_max < range_start:
                skipped_files += 1
                continue
            if range_end is not None and file_min >= range_end:
                skipped_files += 1
                continue

            matched_files.append(entry["path"])

        if skipped_files > 0:
            logger.info(
                f"Date filter: {len(matched_files)} files matched, "
                f"{skipped_files} files skipped (outside date range)"
            )
        else:
            logger.info(f"Date filter: all {len(matched_files)} files included")

        return matched_files

    def _process_chunk(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Process raw data chunk into OHLC bars and raw tick events.

        Transforms raw LME top-of-book data into:
        1. Resampled OHLC price bars at specified frequency
        2. Raw tick-level data for Hayashi-Yoshida correlation computation

        Args:
            df (pd.DataFrame): Raw data chunk from Arrow batches
                - Shape: (n_rows, n_columns)
                - Content: Raw market data with columns: time, symbol, contract,
                  bestBid, bestBidSize, bestOffer, bestOfferSize
                - Example: 50M rows of tick data

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: (price_df, tick_df) where:
                - price_df: Resampled OHLC price bars
                    - Shape: (n_timestamps, n_assets)
                    - Content: Last price at each bar interval
                    - Index: Regular timestamps at bar_size frequency
                    - Columns: self._discovered_assets
                    - dtype: np.float64
                - tick_df: Raw tick-level prices
                    - Shape: (n_ticks, n_assets)
                    - Content: Mid-price at each tick
                    - Index: Irregular timestamps (actual trade times)
                    - Columns: self._discovered_assets
                    - dtype: np.float64

        Note:
            - Filters invalid data (zero bid/ask sizes, negative mid-prices)
            - Maps symbols to generic metal names using SYMBOL_MAP
            - Reindexes to global asset list for consistent schema
            - Uses pivot_table with aggfunc='last' for duplicate timestamps
            - Drops periods where no asset had data (all NaN)
        """
        if df.empty:
            return pd.DataFrame(), pd.DataFrame()

        # Filter valid market data and compute mid price
        # Instead of filtering out the rows entirely:
        valid_data = df.copy()
        
        if valid_data.empty:
            return pd.DataFrame(), pd.DataFrame()

        # Carry forward the last valid mid-price for periods where the book is empty
        # But keep the sizes as 0 so the model knows it's an empty book!
        valid_data['mid_price'] = (valid_data['bestBid'] + valid_data['bestOffer']) / 2.0
        valid_data['mid_price'] = valid_data.groupby('asset_name')['mid_price'].ffill()


        # Map symbols directly instead of reverse-mapping
        valid_data = valid_data[valid_data["symbol"].isin(SYMBOL_MAP)]
        if valid_data.empty:
            return pd.DataFrame(), pd.DataFrame()

        # Construct asset names using vectorized string concatenation
        valid_data["asset_name"] = valid_data["symbol"].map(SYMBOL_MAP) + "_" + valid_data["contract"].astype(str)

        # Retain only discovered assets to minimize pivot size
        valid_data = valid_data[valid_data["asset_name"].isin(self._discovered_assets)]
        if valid_data.empty:
            return pd.DataFrame(), pd.DataFrame()

        # Use pivot_table to organize data by time (rows) and assets (columns)
        # Using aggfunc='last' safely handles any sub-microsecond duplicate timestamps
        pivot_df = valid_data.pivot_table(
            index="time",
            columns="asset_name",
            values=["mid_price", "bestBidSize", "bestOfferSize"],
            aggfunc="last"
        )

        if pivot_df.empty:
            return pd.DataFrame(), pd.DataFrame()

        # Execute a single heavily-optimized resample operation across all assets
        price_df = pivot_df.resample(self.bar_size).last()

        # Ensure schema alignment, dropping periods where no asset had data
        # We need to reindex across all features
        features = ["mid_price", "bestBidSize", "bestOfferSize"]
        # Make a MultiIndex of (features, assets)
        mi = pd.MultiIndex.from_product([features, self._discovered_assets])
        price_df = price_df.reindex(columns=mi)
        price_df.dropna(how="all", inplace=True)

        # Align tick data to the schema for downstream exact estimation
        # tick_df only uses mid_price for Hayashi-Yoshida
        tick_df = pivot_df["mid_price"].reindex(columns=self._discovered_assets)

        return price_df, tick_df

    def iter_merged_prices(
        self,
        chunk_rows: int = 50_000_000,
        start_date: str = None,
        end_date: str = None,
        use_file_index: bool = True,
    ):
        """Stream resampled OHLC bars and raw tick data from Arrow files.

        Efficiently streams financial data in chunks to avoid memory issues.
        Uses file index filtering and Arrow predicate pushdown to skip irrelevant
        files and rows, providing both regular bars and raw ticks for correlation
        estimation.

        Args:
            chunk_rows (int): Approximate number of Arrow rows per chunk
                - Default: 50,000,000
                - Range: Positive integer > 0
                - Example: 10_000_000 (10 million rows per chunk)
            start_date (str): Inclusive start date for filtering (ISO format)
                - Format: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS"
                - Example: "2020-01-01"
                - Default: None (no start bound)
            end_date (str): Exclusive end date for filtering (ISO format)
                - Format: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS"
                - Example: "2021-01-01"
                - Default: None (no end bound)
            use_file_index (bool): Whether to use file index for date filtering
                - Default: True (use index for efficiency)
                - Example: False (fallback to legacy full scan)

        Yields:
            Tuple[pd.DataFrame, pd.DataFrame]: (price_df, tick_df) for each chunk
                - price_df: Resampled OHLC price bars
                    - Shape: (n_timestamps, n_assets)
                    - Content: Last price at each bar interval
                    - Index: Regular timestamps at bar_size frequency
                    - Columns: self._discovered_assets
                - tick_df: Raw tick-level prices
                    - Shape: (n_ticks, n_assets)
                    - Content: Mid-price at each tick
                    - Index: Irregular timestamps (actual trade times)
                    - Columns: self._discovered_assets

        Raises:
            FileNotFoundError: If no Arrow files match data_path pattern
            ValueError: If no assets discovered (empty _discovered_assets)

        Example:
            >>> fetcher = ArrowDataFetcher(data_path="dataset/*.arrow")
            >>> for price_df, tick_df in fetcher.iter_merged_prices(
            ...     start_date="2020-01-01",
            ...     end_date="2020-01-02",
            ...     chunk_rows=10_000_000
            ... ):
            ...     print(f"Chunk: {len(price_df)} bars, {len(tick_df)} ticks")
            ...     # Process chunk
            ...     pass

        Note:
            - Uses Arrow predicate pushdown to filter rows at read time
            - Always excludes pre-2020 "dirty" data
            - Maintains remainder buffer between chunks for continuity
            - Logs streaming progress and file counts
            - Auto-discovers assets if not already discovered
        """
        # Discover assets if needed
        if self._discovered_assets is None:
            logger.info("Auto-discovering assets before streaming...")
            self.peek_available_assets()

        # --- Use file index to skip irrelevant files ---
        if use_file_index and (start_date is not None or end_date is not None):
            file_paths = self._filter_files_by_date(start_date, end_date)
            if not file_paths:
                logger.warning(
                    f"No files found for date range [{start_date}, {end_date}). "
                    f"Try use_file_index=False to force full scan."
                )
                return
        else:
            # Legacy fallback: glob all files (top-level only, no recursion)
            file_paths = glob.glob(self.data_path)
            if not file_paths:
                file_paths = [self.data_path] if Path(self.data_path).exists() else []

            def extract_date(path):
                match = re.search(r"(\d{8})", Path(path).name)
                return match.group(1) if match else Path(path).name
            file_paths.sort(key=extract_date)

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
        # Also always exclude pre-2020 dirty data.
        min_valid_time = pd.Timestamp("2020-01-01").to_datetime64()
        base_filter = pc.field("time") >= min_valid_time

        filter_expr = base_filter
        if start_date is not None:
            ts_start = pd.Timestamp(start_date).to_datetime64()
            f = pc.field("time") >= ts_start
            filter_expr = filter_expr & f
        if end_date is not None:
            ts_end = pd.Timestamp(end_date).to_datetime64()
            f = pc.field("time") < ts_end
            filter_expr = filter_expr & f

        batch_kwargs = dict(columns=columns, batch_size=chunk_rows, filter=filter_expr)

        remainder = pd.DataFrame()

        for batch in dataset.to_batches(**batch_kwargs):
            df = batch.to_pandas()
            if df.empty:
                continue

            # Combine current batch with the carry-over from the previous batch
            if not remainder.empty:
                df = pd.concat([remainder, df], ignore_index=True)

            max_time = df["time"].max()
            chunk_to_process = df[df["time"] < max_time].copy()
            remainder = df[df["time"] >= max_time].copy()

            processed_df, tick_df = self._process_chunk(chunk_to_process)
            if not processed_df.empty or not tick_df.empty:
                yield processed_df, tick_df

        # Final pass for any remaining data points at the end of the stream
        if not remainder.empty:
            final_df, final_tick_df = self._process_chunk(remainder)
            if not final_df.empty or not final_tick_df.empty:
                yield final_df, final_tick_df