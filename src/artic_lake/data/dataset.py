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
                           torch.tensor(pe, dtype=torch.float32),
                           torch.tensor(t_ts.value, dtype=torch.int64))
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
                    

def create_time_split_dataloaders(
    fetcher, # ArrowDataFetcher
    processor, # DataProcessor
    cache_manager, # CacheManager
    mixed_assets: list,
    outright_assets: list,
    train_start: str, train_end: str,
    test_start: str, test_end: str,
    n_splits: int = 5, fold_idx: int = -1,
    batch_size: int = 32, num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    
    t0, t1 = pd.Timestamp(train_start), pd.Timestamp(train_end)
    total_duration = t1 - t0
    if num_workers > 0:
        logger.warning("Streaming correlation datasets MUST use num_workers=0 to prevent cache corruption and ensure sequential time order. Forcing num_workers=0.")
        num_workers = 0

    if n_splits <= 1:
        val_start = t0 + total_duration * 0.9
        actual_train_end = val_start.isoformat()
        actual_val_start = val_start.isoformat()
        actual_val_end = t1.isoformat()
        logger.info("n_splits<=1: using last 10%% of train window as validation.")
    else:
        if fold_idx % n_splits == 0:
            raise ValueError(
                f"fold_idx={fold_idx} resolves to fold 0 after modulo, which produces "
                "an empty training set in walk-forward validation. "
                "Use fold_idx>=1, or fold_idx=-1 to select the last fold."
            )
        fold_idx = fold_idx % n_splits
        val_start = t0 + (total_duration / n_splits) * fold_idx
        val_end = t0 + (total_duration / n_splits) * (fold_idx + 1)
        actual_train_end = val_start.isoformat()
        actual_val_start = val_start.isoformat()
        actual_val_end = val_end.isoformat()

    if pd.Timestamp(test_start) < pd.Timestamp(actual_val_end):
        logger.warning(
            "test_start (%s) precedes actual_val_end (%s): possible data leakage.",
            test_start, actual_val_end,
        )

    def build_pipeline(start: str, end: str):
        if start == end:
            return StreamingCorrelationDataset(lambda: iter([]))

        def stream_factory():
            from artic_lake.data.curated_assets import resolve_asset_map

            # v5_spread_recon
            # v6_psd_aligned_vol: target_vol is now computed AFTER make_psd so
            # that V and Y are both derived from the same PSD-adjusted cov_out
            # (D_ret @ Y @ D_ret == cov_out exactly). Old v5 caches stored V
            # from the pre-PSD diagonal — they must be recomputed.
            # v6_microstructure: X feature set extended with dimensionless
            # microstructure channels (OFI, relative spread, micro-price
            # deviation, multi-level log-depth replacing the old absolute-diff
            # depth). n_features changes from 3+4*(L-1) to 6+4*(L-1), so old
            # caches are incompatible and must be regenerated.
            # v7_psd_clip_lw: make_psd now applies clip + analytic Ledoit-Wolf
            # shrinkage toward μI (was bare eigenvalue clipping). Both Y and V
            # targets change, so prior caches must be regenerated.
            # v8_psd_clip
            stream_key = cache_manager.make_stream_key(
                data=fetcher.data_path, start=start, end=end,
                mixed=",".join(sorted(mixed_assets)),
                outright=",".join(sorted(outright_assets)),
                bar=processor.bar_size,
                win=processor.window_size, horiz=processor.target_horizon, stride=processor.stride,
                n_levels=processor.n_levels, version="v8_psd_clip"
            )
            
            # v6_psd_aligned_vol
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

    train_ds = build_pipeline(train_start, actual_train_end)
    val_ds = build_pipeline(actual_val_start, actual_val_end)
    test_ds = build_pipeline(test_start, test_end)

    kw = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return DataLoader(train_ds, **kw), DataLoader(val_ds, **kw), DataLoader(test_ds, **kw)