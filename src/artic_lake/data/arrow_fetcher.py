import os
import re
import json
import glob
import logging
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.compute as pc
from pathlib import Path
from typing import Tuple, Optional, List, Iterator, Dict, Any

from artic_lake.data.constants import SYMBOL_MAP, MIN_VALID_TIME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_FILENAME_DATE_RE = re.compile(r'_(\d{8})\.arrow$')

class ArrowDataFetcher:
    """[SOURCE] Streams raw data chunks from Arrow files without transforming them."""
    
    def __init__(self, data_path: str = "dataset/*.arrow", chunk_rows: int = 10_000_000, max_tenors: int = 3, n_levels: int = 10):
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
        # CACHE RENAME: Added _v2 to force refresh
        self._file_index_path = base_dir / f"file_index_{cache_key}_v2.json"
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

                if filename_date is not None:
                    min_ts = filename_date
                    max_ts = filename_date + pd.Timedelta(days=1)
                else:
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
        
    def peek_curated_assets(self, reference_date=None) -> list:
        """Return the curated outright asset list (model-facing target).

        20 stable logical names — {Cash, 3M, MAR, DEC} per metal.  The MAR/DEC
        slots carry no year suffix; per-chunk rollover resolution happens
        inside iter_process via resolve_asset_map.  This is the asset universe
        that downstream model outputs, plots, and backtests are indexed on.
        """
        from artic_lake.data.curated_assets import OUTRIGHT_ASSETS
        return list(OUTRIGHT_ASSETS)

    def peek_mixed_assets(self, reference_date=None) -> list:
        """Return the HY-input asset list (3M outrights + MAR-3M/DEC-3M spreads).

        20 logical names — {Cash, 3M, MAR-3M, DEC-3M} per metal.  These are the
        contracts actually ingested for ticks and features; the outright
        covariance is reconstructed from this universe by the data processor.
        """
        from artic_lake.data.curated_assets import MIXED_ASSETS
        return list(MIXED_ASSETS)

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