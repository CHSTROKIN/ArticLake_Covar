import os
import re
import json
import glob
import hashlib
import logging
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.compute as pc
from pathlib import Path
from typing import Tuple, Optional, List, Iterator, Dict, Any
from numba import njit, prange
from torch.utils.data import Dataset, DataLoader, IterableDataset

from artic_lake.data.constants import SYMBOL_MAP, MIN_VALID_TIME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_FILENAME_DATE_RE = re.compile(r'_(\d{8})\.arrow$')

class ArrowDataFetcher:
    """[SOURCE] Streams raw data chunks from Arrow files without transforming them."""
    
    def __init__(self, data_path: str = "dataset/*.arrow", chunk_rows: int = 10_000_000, max_tenors: int = 3, n_levels: int = 1):
        self.data_path = data_path
        self.chunk_rows = chunk_rows
        self.max_tenors = max_tenors
        self.n_levels = n_levels
        self._file_index = None
        self._file_index_path = None
        self._discovered_assets = None

    @staticmethod
    def _extract_date_from_filename(filepath: str) -> pd.Timestamp | None:
        match = _FILENAME_DATE_RE.search(filepath)
        if match:
            date_str = match.group(1)
            try:
                return pd.Timestamp(year=int(date_str[:4]), month=int(date_str[4:6]), day=int(date_str[6:8]))
            except ValueError:
                return None
        return None

    def _get_file_index_path(self) -> Path:
        if self._file_index_path is not None:
            return self._file_index_path
        cache_key = self.data_path.replace("/", "_").replace("*", "_")
        base_dir = Path(".cache")

        base_dir.mkdir(parents=True, exist_ok=True)
        self._file_index_path = base_dir / f"file_index_{cache_key}.json"
        return self._file_index_path

    def _build_file_index(self, force_refresh: bool = False) -> list:
        index_path = self._get_file_index_path()

        if not force_refresh and index_path.exists():
            try:
                with open(index_path, "r") as f:
                    self._file_index = json.load(f)
                return self._file_index
            except Exception:
                pass

        file_paths = glob.glob(self.data_path)
        if not file_paths:
            if Path(self.data_path).exists():
                file_paths = [self.data_path]
            else:
                return []

        file_paths = [fp for fp in file_paths if Path(fp).is_file() and Path(fp).suffix == '.arrow']
        file_index = []
        min_valid_ts = pd.Timestamp(MIN_VALID_TIME)
        min_valid_time = min_valid_ts.to_datetime64()
        filter_expr = pc.field("time") >= min_valid_time

        for fp in file_paths:
            try:
                filename_date = self._extract_date_from_filename(fp)
                single_ds = ds.dataset(fp, format="ipc")
                if "time" not in single_ds.schema.names:
                    continue

                scanner = single_ds.scanner(columns=["time"], filter=filter_expr)
                valid_times = []
                for batch in scanner.to_batches():
                    times = batch.column(0).to_pandas()
                    if len(times) > 0:
                        valid_times.extend([pd.Timestamp(times.min()), pd.Timestamp(times.max())])

                if not valid_times:
                    continue

                min_ts, max_ts = min(valid_times[::2]), max(valid_times[1::2])

                if filename_date and (pd.isna(min_ts) or min_ts < min_valid_ts):
                    min_ts = filename_date
                if filename_date and (pd.isna(max_ts) or max_ts < min_valid_ts):
                    max_ts = filename_date + pd.Timedelta(days=1)

                if pd.isna(min_ts) or pd.isna(max_ts):
                    continue

                file_index.append({"path": str(fp), "min_time": min_ts.isoformat(), "max_time": max_ts.isoformat()})
            except Exception:
                pass

        file_index.sort(key=lambda x: x["min_time"])
        self._file_index = file_index

        try:
            with open(index_path, "w") as f:
                json.dump(file_index, f, indent=2)
        except Exception:
            pass

        return file_index

    def _filter_files_by_date(self, start_date: str = None, end_date: str = None) -> list:
        if self._file_index is None:
            self._build_file_index()
        if not self._file_index:
            return []

        range_start = pd.Timestamp(start_date) if start_date else None
        range_end = pd.Timestamp(end_date) if end_date else None
        matched_files = []

        for entry in self._file_index:
            file_min = pd.Timestamp(entry["min_time"])
            file_max = pd.Timestamp(entry["max_time"])
            if range_start is not None and file_max < range_start:
                continue
            if range_end is not None and file_min >= range_end:
                continue
            matched_files.append(entry["path"])
        
        logger.info(f"There are {len(self._file_index)} arrow file, {len(matched_files)} match the range between {range_start}, {range_end}")
        return matched_files
        
    def peek_available_assets(self, force_refresh: bool = False, min_total_size: float = 1.0) -> list:
        # Include the sum of file mtimes AND min_total_size in the cache key.
        # This ensures the cache invalidates if you change your liquidity threshold.
        logger.info(f"Peeking available data and filtering for liquidity (min_size={min_total_size})...")
        file_paths = [fp for fp in glob.glob(self.data_path) if Path(fp).suffix == '.arrow']
        file_paths.sort()
        
        mtime_signature = 0.0
        for fp in file_paths:
            try:
                mtime_signature += Path(fp).stat().st_mtime
            except OSError:
                pass
        
        cache_key = f"{self.data_path}_{self.max_tenors}_{mtime_signature:.0f}_liq{min_total_size}_v3".encode('utf-8')
        cache_hash = hashlib.md5(cache_key).hexdigest()

        base_dir = Path('.cache')
        base_dir.mkdir(parents=True, exist_ok=True)
        cache_file = base_dir / f"arrow_assets_cache_{cache_hash}.json"
        print(f'cache file is:{cache_file}, does it exist:{cache_file.exists()}')
        if not force_refresh and cache_file.exists():
            logger.info("Using the cache file to read the discovered assets")
            with open(cache_file, 'r') as f:
                self._discovered_assets = json.load(f).get("assets", [])
                return self._discovered_assets

        if not file_paths: 
            logger.warning("No arrow files found.")
            return []
            
        logger.info(f"Scanning {len(file_paths)} arrow files to build liquidity-weighted index, reading from scratch.")
        dataset = ds.dataset(file_paths, format="ipc")
        
        # 1. Filter bid/ask presence in PyArrow; size check is deferred to pandas
        # because bestBidSize/bestOfferSize are stored as int24 and their sum overflows
        # the type during PyArrow expression evaluation.
        liquidity_filter = (
            (pc.field("bestBid") > 0) &
            (pc.field("bestOffer") > 0)
        )

        scanner = dataset.scanner(
            columns=["symbol", "contract", "bestBidSize", "bestOfferSize"],
            filter=liquidity_filter
        )

        global_counts = {}
        for batch in scanner.to_batches():
            df = batch.to_pandas()
            df = df[(df["bestBidSize"].astype("int64") + df["bestOfferSize"].astype("int64")) >= min_total_size]
            for (sym, cont), count in df.groupby(["symbol", "contract"]).size().items():
                if sym not in SYMBOL_MAP: continue
                if sym not in global_counts: global_counts[sym] = {}
                # This count is now "number of highly liquid ticks", not just raw rows
                global_counts[sym][cont] = global_counts[sym].get(cont, 0) + count

        all_assets = []
        for sym, contracts in global_counts.items():
            mapped_name = SYMBOL_MAP[sym]
            # 3. Select top contracts based on liquid tick counts
            top_contracts = [c[0] for c in sorted(contracts.items(), key=lambda x: x[1], reverse=True)[: self.max_tenors]]
            top_contracts.sort()
            for cont in top_contracts:
                all_assets.append(f"{mapped_name}_{cont}")

        all_assets.sort()
        self._discovered_assets = all_assets
        with open(cache_file, 'w') as f: json.dump({"assets": all_assets}, f)
        logging.info(f'Saving cache to {cache_file}')
        logger.info(f"Discovered {len(all_assets)} liquid assets.")
        return all_assets

    def iter_raw_data(self, start_date: str = None, end_date: str = None, use_file_index: bool = True) -> Iterator[pd.DataFrame]:
        """Yields raw dataframes, ensuring timestamps are not split across chunks."""
        if use_file_index and (start_date is not None or end_date is not None):
            file_paths = self._filter_files_by_date(start_date, end_date)
            if not file_paths: return
        else:
            file_paths = glob.glob(self.data_path)
            if not file_paths: file_paths = [self.data_path] if Path(self.data_path).exists() else []

        dataset = ds.dataset(file_paths, format="ipc")
        level_cols = []
        for k in range(2, self.n_levels + 1):
            level_cols += [f"bidPrc_level_{k}", f"bidSize_level_{k}",
                           f"offerPrc_level_{k}", f"offerSize_level_{k}"]
        all_cols = ["time", "symbol", "contract", "bestBid", "bestBidSize", "bestOffer", "bestOfferSize"] + level_cols
        columns = [c for c in all_cols if c in dataset.schema.names]

        min_valid_time = pd.Timestamp(MIN_VALID_TIME).to_datetime64()
        filter_expr = pc.field("time") >= min_valid_time

        if start_date: filter_expr &= pc.field("time") >= pd.Timestamp(start_date).to_datetime64()
        if end_date: filter_expr &= pc.field("time") < pd.Timestamp(end_date).to_datetime64()

        remainder = pd.DataFrame()
        # Cap remainder size so that pathological inputs (e.g. all rows share the
        # same timestamp) cannot accumulate unboundedly and OOM the worker.
        max_remainder_rows = self.chunk_rows * 2

        for batch in dataset.to_batches(columns=columns, batch_size=self.chunk_rows, filter=filter_expr):
            df = batch.to_pandas()
            if df.empty: continue

            if not remainder.empty:
                df = pd.concat([remainder, df], ignore_index=True)

            max_time = df["time"].max()
            chunk_to_process = df[df["time"] < max_time].copy()
            remainder = df[df["time"] >= max_time].copy()

            if chunk_to_process.empty and len(remainder) > max_remainder_rows:
                logger.warning(
                    "Remainder exceeded %d rows with identical timestamps; "
                    "yielding the full remainder to avoid OOM.",
                    max_remainder_rows,
                )
                yield remainder
                remainder = pd.DataFrame()
                continue

            if not chunk_to_process.empty:
                yield chunk_to_process

        if not remainder.empty:
            yield remainder