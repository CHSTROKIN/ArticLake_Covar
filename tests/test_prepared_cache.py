"""Exercise real IPC reads, the shared HY implementation and offline loaders."""

import argparse

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from artic_lake.data import DataProcessor, resolve_asset_map
from artic_lake.data.dataset import create_time_split_dataloaders
from artic_lake.data import prepare
from artic_lake.data.prepare import MAP, MIXED, OUTRIGHT, prepare_cache
from artic_lake.data.prepared import PreparedCache, parse_cache_args

OPTIONS = dict(
    train_start="2025-03-03", train_end="2025-03-05", test_start="2025-03-05",
    test_end="2025-03-06", n_splits=2, fold_idx=-1, bar_size="1min", n_levels=1,
    window_size=6, stride=2, target_size=3,
)


def quotes(date):
    rows = []
    for i in range(17):
        for j, name in enumerate(resolve_asset_map(date)):
            _, contract = name.split("_")
            mid = 1e9 * (1000 + j + (i * (j + 3)) % 13)
            rows.append((date + pd.Timedelta(minutes=i, seconds=j), contract[:2], contract,
                         mid - 1, 12, mid + 1, 13))
    return pd.DataFrame(rows, columns=[
        "time", "symbol", "contract", "bestBid", "bestBidSize", "bestOffer", "bestOfferSize"
    ])


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "ticks"
    folder.mkdir()
    for date in pd.date_range("2025-03-03", periods=3):
        frame = quotes(date)
        # Deliberately split a minute between files and record batches.
        for i, part in enumerate([frame.iloc[:145], frame.iloc[145:]]):
            table = pa.Table.from_pandas(part, preserve_index=False)
            path = folder / f"book_{i}_{date:%Y%m%d}.arrow"
            with pa.ipc.new_file(str(path), table.schema) as writer:
                writer.write_table(table, max_chunksize=53)
    return folder


def loaders(cache, window=6, stride=2):
    processor = DataProcessor("1min", window, stride, target_horizon=3)
    return create_time_split_dataloaders(
        None, processor, None, MIXED, OUTRIGHT, "2025-03-03", "2025-03-05",
        "2025-03-05", "2025-03-06", n_splits=2, batch_size=2, prepared_cache=cache,
    )


def test_offline_matches_full_stream(raw, tmp_path):
    root = tmp_path / "prepared"
    stage = tmp_path / "stage"
    prepare_cache(root, raw, OPTIONS, shard_bars=4, chunk_rows=37, stage_dir=stage)
    assert not list(stage.iterdir())
    raw.rename(tmp_path / "offline")
    cache = PreparedCache(root)
    cache.verify()
    parser = argparse.ArgumentParser()
    parser.add_argument("--window_size", type=int, default=2040)
    args = parse_cache_args(parser, ["--prepared_cache", str(root), "--window_size", "4"])
    assert args.window_size == 4 and args.target_size == 3 and args.fold_idx == -1
    for loader, day in zip(loaders(cache), pd.date_range("2025-03-03", periods=3)):
        proc = DataProcessor("1min", 6, 2, target_horizon=3)
        prices, ticks = proc._raw_to_bars_and_ticks(quotes(day), MIXED, asset_map=resolve_asset_map(day))
        expected = proc.process_data(proc.clean_data(prices, MIXED), ticks, MIXED, OUTRIGHT, MAP)
        batches = list(loader)
        for actual, target in zip(zip(*batches), expected[:5]):
            np.testing.assert_allclose(np.concatenate(actual), target, rtol=1e-6)
    assert cache.series("train", "returns").shape == (17, len(OUTRIGHT))
    assert cache.series("test", "prices").index[0] == pd.Timestamp("2025-03-05")
    first = next(iter(loaders(cache, window=4, stride=4)[0]))
    assert first[0].shape == (2, 4, len(MIXED), 6)
    with pytest.raises(ValueError, match="target grid"):
        loaders(cache, window=5)


def test_restart_and_repair(raw, tmp_path, monkeypatch):
    root = tmp_path / "prepared"
    original = prepare._save_part

    def interrupt(root, split, offset, *args):
        if offset == 8:
            raise OSError("out of storage")
        return original(root, split, offset, *args)

    with monkeypatch.context() as patch:
        patch.setattr(prepare, "_save_part", interrupt)
        with pytest.raises(OSError, match="storage"):
            prepare_cache(root, raw, OPTIONS, shard_bars=4)
    with pytest.raises(ValueError, match="Incomplete"):
        PreparedCache(root)
    first = root / "train-0000000000.npz"
    mtime = first.stat().st_mtime_ns
    resumed = prepare_cache(root, raw, OPTIONS, shard_bars=4)
    assert first.stat().st_mtime_ns == mtime
    assert sum(p["samples"] for p in resumed["parts"]["train"]) == 5
    expected = prepare_cache(tmp_path / "ref", raw, OPTIONS, shard_bars=4)
    assert resumed == expected
    bad = root / resumed["parts"]["test"][1]["file"]
    bad.write_bytes(b"partial")
    with pytest.raises(ValueError, match="Corrupt"):
        PreparedCache(root).verify()
    with pytest.raises(ValueError, match="Corrupt"):
        list(loaders(PreparedCache(root))[2])
    assert prepare_cache(root, raw, OPTIONS, shard_bars=4) == expected
    with pytest.raises(ValueError, match="source changed"):
        prepare_cache(root, raw, dict(OPTIONS, target_size=5))


def test_full_book_across_incomplete_bars():
    date = pd.Timestamp("2025-03-03")
    data = quotes(date)
    for k in range(2, 11):
        data[f"bidPrc_level_{k}"] = data.bestBid - k
        data[f"offerPrc_level_{k}"] = data.bestOffer + k
        data[f"bidSize_level_{k}"] = 10 + k
        data[f"offerSize_level_{k}"] = 20 + k
    proc = DataProcessor("1min", 6, 2, target_horizon=3, n_levels=10)
    mapping = resolve_asset_map(date)
    frames = [(data.iloc[i:i + 73], mapping) for i in range(0, len(data), 73)]
    parts = [block for block, _ in prepare._blocks(proc, frames, 5, 0, None)]
    features = np.concatenate([p["features"] for p in parts])
    assert features.shape == (17, 20, 42)
    prices, ticks = proc._raw_to_bars_and_ticks(data, MIXED, asset_map=mapping)
    full = proc.clean_data(prices, MIXED)
    np.testing.assert_allclose(features, proc.bar_features(full, MIXED))
    expected = proc.process_data(full, ticks, MIXED, OUTRIGHT, MAP)
    times = np.concatenate([p["target_end_ns"] for p in parts])
    assert list(pd.to_datetime(times[-len(expected[-1]):])) == expected[-1]
