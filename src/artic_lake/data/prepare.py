"""Build restartable feature shards with sparse forward HY targets."""

import glob
import hashlib
import json
import logging
import shutil
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .arrow_fetcher import ArrowDataFetcher
from .constants import build_anchor_map
from .curated_assets import MIXED_ASSETS, OUTRIGHT_ASSETS, resolve_asset_map
from .dataset import split_ranges
from .prepared import FORMAT, read_shard
from .processor import DataProcessor
from .reconstruction import build_reconstruction_matrix, reconstruct_outright_prices

logger = logging.getLogger(__name__)
MIXED, OUTRIGHT = list(MIXED_ASSETS), list(OUTRIGHT_ASSETS)
MAP = build_reconstruction_matrix(MIXED, OUTRIGHT)


def _publish(root, manifest):
    temp = root / "manifest.tmp"
    temp.write_text(json.dumps(manifest, indent=2))
    temp.replace(root / "manifest.json")


def _save_part(root, split, offset, arrays, final, window):
    path = root / f"{split}-{offset:010d}.npz"
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    digest = hashlib.sha256(temp.read_bytes()).hexdigest()
    temp.replace(path)
    return dict(file=path.name, sha256=digest, offset=offset, bars=len(arrays["features"]),
                samples=int((arrays["starts"] >= window).sum()), final=final)


def _read_ticks(fetcher, start, end, stage_dir):
    """Files must be chronological. Split batches again at daily contract rolls."""
    previous = None
    paths = fetcher._filter_files_by_date(start, end)
    for path in paths:
        file_day = fetcher._extract_date_from_filename(path)
        if file_day is not None and file_day + pd.Timedelta(days=1) <= pd.Timestamp(start):
            continue
        logger.info("Reading %s", path)
        scratch = TemporaryDirectory(dir=stage_dir) if stage_dir else nullcontext()
        with scratch as staging:
            source = shutil.copyfile(path, Path(staging) / "input.arrow") if staging else path
            for frame in fetcher.iter_raw_data(start, end, file_paths=[str(source)]):
                if not frame.time.is_monotonic_increasing:
                    frame = frame.sort_values("time", kind="stable")
                if previous is not None and frame.time.iloc[0] < previous:
                    raise ValueError(f"Overlapping or unordered Arrow batches near {path}")
                previous = frame.time.iloc[-1]
                for date, day in frame.groupby(frame.time.dt.normalize(), sort=False):
                    yield day, resolve_asset_map(date)


def _encode(processor, prices, ticks, offset, prefix, count):
    """Only the first count bars belong to this shard. Look ahead for their targets."""
    features = processor.bar_features(prices.iloc[:prefix + count], MIXED)
    outright = reconstruct_outright_prices(prices["mid_price"][MIXED].to_numpy(), MIXED, OUTRIGHT)
    frame = pd.DataFrame(outright[:prefix + count], columns=OUTRIGHT)
    returns = processor.compute_price_diffs(
        pd.concat({"mid_price": frame}, axis=1), anchor_map=build_anchor_map(OUTRIGHT)
    )["mid_price"].to_numpy()
    stride, horizon = processor.stride, processor.target_horizon
    # Anchor targets on the requested grid, including warm-up points. This lets
    # a later run shorten its history without rebuilding ticks or features.
    start = prefix + (processor.window_size - offset) % stride
    if start == 0:
        start += stride
    stop = min(prefix + count, len(prices) - horizon + 1)
    starts, corr, vol = [], [], []
    for t, y, v in processor.iter_targets(prices, ticks, MIXED, MAP, range(start, stop, stride)):
        starts.append(t)
        corr.append(y)
        vol.append(v)
    indices = np.asarray(starts, dtype=np.int64)
    rows = slice(prefix, prefix + count)
    end_times = prices.index[indices + horizon - 1] + pd.Timedelta(processor.bar_size)
    return dict(
        target_end_ns=end_times.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        time_ns=prices.index[rows].to_numpy(dtype="datetime64[ns]").astype(np.int64),
        features=features[prefix:], prices=outright[rows], returns=returns[prefix:],
        starts=indices + offset - prefix, corr=np.asarray(corr, dtype=np.float32),
        vol=np.asarray(vol, dtype=np.float32), entry=outright[indices - 1].astype(np.float32),
        exit=outright[indices + horizon - 1].astype(np.float32),
        last_quote=prices.iloc[prefix + count - 1].to_numpy(dtype=np.float64),
    )


def _blocks(processor, source, size, offset, previous):
    """Keep one block of bars plus enough ticks to finish its final target."""
    step = pd.Timedelta(processor.bar_size)
    bars, ticks = [], []
    first = None
    for day, mapping in source:
        price, tick = processor._raw_to_bars_and_ticks(day, MIXED, asset_map=mapping)
        if price.empty:
            continue
        if first is None:
            if previous is not None:
                time, quote = previous
                bars.append(pd.DataFrame([quote], columns=price.columns, index=[time]))
                first = time + step
            else:
                first = price.index[0]
        bars.append(price)
        ticks.append(tick)
        # Never finalize a bar until a later bar has started.
        needed = size + processor.target_horizon - 1
        while price.index[-1] >= first + needed * step:
            prices, trades = _merge(processor, bars, ticks)
            prefix = int(offset > 0)
            yield _encode(processor, prices, trades, offset, prefix, size), False
            offset += size
            first += size * step
            bars = [prices.iloc[prefix + size - 1:].copy()]
            ticks = [trades.loc[first:].copy()]
    if bars:
        prices, trades = _merge(processor, bars, ticks)
        prefix = int(offset > 0)
        count = len(prices) - prefix
        while count > size:
            yield _encode(processor, prices, trades, offset, prefix, size), False
            offset += size
            prices = prices.iloc[prefix + size - 1:]
            prefix = 1
            count -= size
        yield _encode(processor, prices, trades, offset, prefix, count), True


def _merge(processor, bars, ticks):
    frame = pd.concat(bars)
    # An Arrow batch can split a bar. Combine the last quote separately per asset.
    if frame.index.has_duplicates:
        frame = frame.groupby(level=0, sort=True).last()
    return processor.clean_data(frame, MIXED), pd.concat(ticks)


def _resume(root, parts):
    """Validate the entire committed prefix before trusting its last quote."""
    offset = 0
    previous = None
    for i, part in enumerate(parts):
        try:
            with read_shard(root, part) as shard:
                previous = (pd.Timestamp(int(shard["time_ns"][-1])), shard["last_quote"])
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("%s. Rebuilding from bar %d", exc, offset)
            del parts[i:]
            break
        offset += part["bars"]
    return offset, previous


def prepare_cache(root, arrow_path, options, *, shard_bars=288, chunk_rows=250_000,
                  stage_dir=None):
    """Build or resume one immutable raw-data snapshot and split configuration."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if stage_dir:
        Path(stage_dir).mkdir(parents=True, exist_ok=True)
    if min(shard_bars, chunk_rows, options["window_size"], options["stride"],
           options["n_levels"]) < 1:
        raise ValueError("Window, stride, levels, chunk rows and shard size must be positive")
    if Path(arrow_path).is_dir():
        arrow_path = str(Path(arrow_path) / "*.arrow")
    paths = sorted(Path(p).resolve() for p in glob.glob(str(arrow_path)) if p.endswith(".arrow"))
    if not paths:
        raise FileNotFoundError(f"No Arrow files matching {arrow_path}")
    signature = []
    for path in paths:
        stat = path.stat()
        signature.append((str(path), stat.st_size, stat.st_mtime_ns))
    source_id = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    ranges = split_ranges(**{k: options[k] for k in (
        "train_start", "train_end", "test_start", "test_end", "n_splits", "fold_idx"
    )})
    spec = dict(format=FORMAT, source_id=source_id, options=options, mixed=MIXED,
                outright=OUTRIGHT, ranges={k: list(v) for k, v in ranges.items()})
    manifest_path = root / "manifest.json"
    fetcher = ArrowDataFetcher(str(Path(arrow_path).absolute()), chunk_rows=chunk_rows,
                               n_levels=options["n_levels"])
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if any(manifest[k] != v for k, v in spec.items()):
            raise ValueError("Cache configuration or source changed. Choose a new --output directory.")
    else:
        index = fetcher._build_file_index(force_refresh=True, strict=True)
        manifest = dict(**spec, index=index, parts={k: [] for k in ranges}, complete=False)
        _publish(root, manifest)
    fetcher._file_index = manifest["index"]
    processor = DataProcessor(
        bar_size=options["bar_size"], window_size=options["window_size"],
        stride=options["stride"], target_horizon=options["target_size"],
        n_levels=options["n_levels"],
    )
    for split, (start, end) in ranges.items():
        parts = manifest["parts"][split]
        offset, previous = _resume(root, parts)
        if parts and parts[-1]["final"]:
            logger.info("%s already verified (%d bars)", split, offset)
            continue
        manifest["complete"] = False
        _publish(root, manifest)
        if previous is not None:
            start = (previous[0] + pd.Timedelta(processor.bar_size)).isoformat()
        source = _read_ticks(fetcher, start, end, stage_dir)
        for arrays, final in _blocks(processor, source, shard_bars, offset, previous):
            part = _save_part(root, split, offset, arrays, final, processor.window_size)
            parts.append(part)
            offset += part["bars"]
            _publish(root, manifest)
            logger.info("%s: %d bars committed, %d targets in %s",
                        split, offset, part["samples"], part["file"])
        if not parts or not parts[-1]["final"]:
            raise ValueError(f"No eligible {split} bars in [{start}, {end})")
    for split, parts in manifest["parts"].items():
        if not sum(part["samples"] for part in parts):
            raise ValueError(f"No usable {split} samples. Increase the date range or shorten the window.")
    manifest["complete"] = True
    _publish(root, manifest)
    return manifest
