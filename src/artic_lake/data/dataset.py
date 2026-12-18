"""PyTorch dataset classes for correlation prediction."""

import os
import hashlib
import logging
import warnings
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Tuple, Optional, Callable, Iterator
from torch.utils.data import Dataset, DataLoader, IterableDataset

logger = logging.getLogger(__name__)


class CorrelationDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

        assert len(self.X) == len(self.Y), f"X and Y must have same length: {len(self.X)} vs {len(self.Y)}"

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.Y[idx]

    @property
    def n_assets(self) -> int:
        return self.X.shape[2]

    @property
    def window_size(self) -> int:
        return self.X.shape[1]


class StreamingCorrelationDataset(IterableDataset):
    """[SINK] Pure PyTorch adapter for a stream of X, Y, T numpy chunks."""
    
    def __init__(self, data_stream_factory: Callable[[], Iterator[Tuple[np.ndarray, np.ndarray, list]]]):
        super().__init__()
        self.data_stream_factory = data_stream_factory

    def __iter__(self):
        last_yielded_time = None
        skipped_count = 0
        yielded_count = 0
        for X_chunk, Y_chunk, V_chunk, PS_chunk, PE_chunk, T_chunk in self.data_stream_factory():
            for x, y, v, ps, pe, t in zip(X_chunk, Y_chunk, V_chunk, PS_chunk, PE_chunk, T_chunk):
                t_ts = pd.Timestamp(str(t))
                if last_yielded_time is None or t_ts > last_yielded_time:
                    yield (torch.tensor(x, dtype=torch.float32),
                           torch.tensor(y, dtype=torch.float32),
                           torch.tensor(v, dtype=torch.float32),
                           torch.tensor(ps, dtype=torch.float32),
                           torch.tensor(pe, dtype=torch.float32))
                    last_yielded_time = t_ts
                    yielded_count += 1
                else:
                    skipped_count += 1

        if skipped_count > 0:
            total = skipped_count + yielded_count
            logger.warning(
                "StreamingCorrelationDataset: skipped %d/%d samples "
                "(yielded %d) due to non-monotonic timestamps.",
                skipped_count, total, yielded_count,
            )
                    

def split_ranges(train_start, train_end, test_start, test_end, n_splits, fold_idx):
    """Half-open isolated intervals shared by streaming and offline preprocessing."""
    t0, t1 = pd.Timestamp(train_start), pd.Timestamp(train_end)
    if not t0 < t1 <= pd.Timestamp(test_start) < pd.Timestamp(test_end):
        raise ValueError("Expected train_start < train_end <= test_start < test_end")
    if n_splits == 1 and fold_idx == -1:
        val_start = t0 + (t1 - t0) * 0.9
        val_end = t1
    else:
        if fold_idx == -1:
            fold_idx = n_splits - 1
        if not 1 <= fold_idx < n_splits:
            raise ValueError("Use 1 <= fold_idx < n_splits or -1 for the last fold")
        boundaries = pd.date_range(t0, t1, periods=n_splits + 1)
        val_start, val_end = boundaries[fold_idx:fold_idx + 2]

    logger.info("Training [%s, %s), validation [%s, %s)", t0, val_start, val_start, val_end)

    return {
        "train": (train_start, val_start.isoformat()),
        "val": (val_start.isoformat(), val_end.isoformat()),
        "test": (test_start, test_end),
    }


def create_time_split_dataloaders(
    fetcher, # ArrowDataFetcher
    processor, # DataProcessor
    cache_manager, # CacheManager
    mixed_assets: list,
    outright_assets: list,
    train_start: str, train_end: str,
    test_start: str, test_end: str,
    n_splits: int = 5, fold_idx: int = -1,
    batch_size: int = 32, num_workers: int = 0, prepared_cache=None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:

    ranges = split_ranges(train_start, train_end, test_start, test_end, n_splits, fold_idx)
    if prepared_cache is not None:
        return prepared_cache.loaders(processor, mixed_assets, outright_assets, ranges, batch_size)
    if num_workers:
        logger.warning("Streaming data requires sequential access. Using num_workers=0.")
        num_workers = 0

    def build_pipeline(start: str, end: str):
        if start == end:
            return StreamingCorrelationDataset(lambda: iter([]))

        def stream_factory():
            from artic_lake.data.curated_assets import resolve_asset_map

            # Cached tensor axes follow the caller's exact asset order.
            stream_key = cache_manager.make_stream_key(
                data=fetcher.data_path, start=start, end=end,
                mixed=",".join(mixed_assets),
                outright=",".join(outright_assets),
                bar=processor.bar_size,
                win=processor.window_size, horiz=processor.target_horizon, stride=processor.stride,
                n_levels=processor.n_levels, fill=processor.fill_method,
                max_tenors=fetcher.max_tenors, version="v9_close_to_close",
            )
            
            # Fast-forward the source iterator to the last cached day so a
            # crashed/resumed run skips arrow files and HY recomputation it
            # has already persisted. iter_cached still de-dupes any overlap.
            if cache_manager.is_complete(stream_key):
                return cache_manager.iter_cached(iter([]), stream_key)

            effective_start = start
            resume_time = cache_manager.peek_resume_time(stream_key)
            if resume_time is not None:
                resume_day = resume_time.normalize().isoformat()
                if resume_day > start:
                    effective_start = resume_day
                    logger.info(
                        "Resuming cached stream %s: arrow start %s -> %s (last cached T=%s)",
                        stream_key, start, effective_start, resume_time,
                    )

            raw_stream = fetcher.iter_raw_data(start_date=effective_start, end_date=end)
            processed_stream = processor.iter_process(
                raw_stream, mixed_assets, outright_assets,
                get_asset_map=resolve_asset_map,
            )
            return cache_manager.iter_cached(processed_stream, stream_key)

        return StreamingCorrelationDataset(stream_factory)

    train_ds, val_ds, test_ds = (build_pipeline(*interval) for interval in ranges.values())

    kw = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return DataLoader(train_ds, **kw), DataLoader(val_ds, **kw), DataLoader(test_ds, **kw)