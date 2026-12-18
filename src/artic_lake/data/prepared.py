"""Read compact, split-isolated feature and HY target shards without Arrow."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset


FORMAT = "artic-bars-v1"


def read_shard(root, part):
    path = root / part["file"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != part["sha256"]:
        raise ValueError(f"Corrupt cache shard {path}. Rerun prepare_cache.py.")
    return np.load(io.BytesIO(data), allow_pickle=False)


class WindowStream(IterableDataset):
    """Hold one shard plus the lookback needed by the following shard."""

    def __init__(self, root, parts, window, stride):
        self.root = root
        self.parts = parts
        self.window = window
        self.stride = stride

    def __iter__(self):
        tail = None
        for part in self.parts:
            with read_shard(self.root, part) as shard:
                x = shard["features"]
                if tail is not None:
                    x = np.concatenate((tail, x))
                first = part["offset"] + part["bars"] - len(x)
                targets = [shard[k] for k in ("corr", "vol", "entry", "exit")]
                for i, start in enumerate(shard["starts"]):
                    if start < self.window or (start - self.window) % self.stride:
                        continue
                    stop = start - first
                    yield (
                        torch.from_numpy(x[stop - self.window:stop]),
                        *(torch.from_numpy(a[i]) for a in targets),
                    )
                tail = x[-self.window:].copy()


class PreparedCache:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest["format"] != FORMAT or not self.manifest["complete"]:
            raise ValueError("Incomplete or incompatible cache. Rerun prepare_cache.py.")
        self.options = self.manifest["options"]

    def loaders(self, processor, mixed, outright, ranges, batch_size):
        info = self.manifest
        opts = self.options
        if (info["mixed"] != list(mixed) or info["outright"] != list(outright)
                or {k: list(v) for k, v in ranges.items()} != info["ranges"]):
            raise ValueError("Cache asset order or split dates differ from the requested data")
        if (processor.bar_size != opts["bar_size"] or processor.n_levels != opts["n_levels"]
                or processor.target_horizon != opts["target_size"] or processor.fill_method != "ffill"):
            raise ValueError("Bar size, levels, fill or horizon mismatch. Rebuild the cache.")
        window, stride = processor.window_size, processor.stride
        spacing = opts["stride"]
        if (min(window, stride) < 1 or stride % spacing
                or (window - opts["window_size"]) % spacing):
            raise ValueError("Window and stride must select points on the cached target grid")
        return tuple(
            DataLoader(WindowStream(self.root, info["parts"][split], window, stride),
                       batch_size=batch_size)
            for split in ("train", "val", "test")
        )

    def verify(self):
        """Check shard integrity and index continuity without accessing the raw files."""
        for split, parts in self.manifest["parts"].items():
            offset = 0
            for part in parts:
                if part["offset"] != offset:
                    raise ValueError(f"Non-contiguous {split} cache at bar {offset}")
                with read_shard(self.root, part) as shard:
                    offset += len(shard["time_ns"])
            if not parts or not parts[-1]["final"]:
                raise ValueError(f"Missing final shard for {split}")

    def series(self, split, key):
        """Return a continuous bar series for statistical fits or price charts."""
        frames = []
        for part in self.manifest["parts"][split]:
            with read_shard(self.root, part) as shard:
                frames.append(pd.DataFrame(
                    shard[key], index=pd.to_datetime(shard["time_ns"], unit="ns"),
                    columns=self.manifest["outright"],
                ))
        return pd.concat(frames)


def parse_cache_args(parser, argv=None):
    """Use the saved experiment settings as CLI defaults, keeping explicit overrides."""
    parser.add_argument("--prepared_cache", type=PreparedCache, metavar="DIR",
                        help="Read a verified prepare_cache.py dataset without raw Arrow access")
    args = parser.parse_args(argv)
    if args.prepared_cache:
        parser.set_defaults(**args.prepared_cache.options)
        return parser.parse_args(argv)
    return args
