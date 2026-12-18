"""Convert raw LME ``*.arrow.gz`` order-book dumps into clean ``*.arrow`` files.

Script version of ``convert_and_replace`` / ``update_arrow_schema`` from
``notebook/market_arrow_data.ipynb``:

* decompresses real gzip input (falls back to reading plain Arrow IPC that
  merely carries a ``.gz`` name),
* renames level-1 book columns to the names ``ArrowDataFetcher`` expects
  (``bidPrc_level_1 -> bestBid`` ...),
* optionally drops invalid rows (``--filter_rows``),
* writes atomically through a temp file and verifies the result.

Originals are kept unless ``--delete_source`` is given. Existing outputs are
skipped so an interrupted run can be resumed.

Examples::

    python scripts/clean_arrow_gz.py /path/to/raw --output dataset
    python scripts/clean_arrow_gz.py "/path/to/raw/*.arrow.gz" --output dataset --filter_rows
    python scripts/clean_arrow_gz.py "dataset_2/**/*.arrow"      # rename columns in place
"""

import argparse
import glob
import gzip
import logging
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.ipc as ipc

from artic_lake.data.constants import MIN_VALID_TIME

logger = logging.getLogger("clean_arrow_gz")

RENAME_MAP = {
    "bidPrc_level_1": "bestBid",
    "bidSize_level_1": "bestBidSize",
    "offerPrc_level_1": "bestOffer",
    "offerSize_level_1": "bestOfferSize",
}
REQUIRED_COLUMNS = ["time", "contract", "bestBid", "bestBidSize", "bestOffer", "bestOfferSize"]
GZIP_MAGIC = b"\x1f\x8b"


def find_inputs(pattern: str) -> list[Path]:
    path = Path(pattern)
    if path.is_dir():
        files = list(path.glob("*.arrow.gz")) + list(path.glob("*.arrow"))
    else:
        files = [Path(p) for p in glob.glob(pattern, recursive=True)]
    files = [f for f in files if f.is_file() and ".temp." not in f.name]
    return sorted(set(files))


def output_path_for(src: Path, output_dir: Path | None) -> Path:
    name = src.name[:-3] if src.name.endswith(".gz") else src.name
    return (output_dir or src.parent) / name


def is_gzip(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(2) == GZIP_MAGIC


def needs_rename(schema: pa.Schema) -> bool:
    return any(col in schema.names for col in RENAME_MAP)


def filter_rows(table: pa.Table) -> pa.Table:
    """Same rules as the notebook: positive top-of-book sizes, non-null prices, sane timestamps."""
    mask = pc.and_(pc.greater(table["bestBidSize"], 0), pc.greater(table["bestOfferSize"], 0))
    mask = pc.and_(mask, pc.is_valid(table["bestBid"]))
    mask = pc.and_(mask, pc.is_valid(table["bestOffer"]))
    min_time = pa.scalar(pd.Timestamp(MIN_VALID_TIME), type=table.schema.field("time").type)
    mask = pc.and_(mask, pc.greater_equal(table["time"], min_time))
    return table.filter(pc.fill_null(mask, False))


def rewrite(ipc_path: Path, temp_out: Path, chunk_rows: int, do_filter: bool) -> tuple[int, int]:
    """Stream ``ipc_path`` into ``temp_out`` with renamed columns. Returns (rows_in, rows_out)."""
    dataset = ds.dataset(str(ipc_path), format="ipc")
    new_names = [RENAME_MAP.get(c, c) for c in dataset.schema.names]
    missing = [c for c in REQUIRED_COLUMNS if c not in new_names]
    if missing:
        raise ValueError(f"missing columns after rename: {missing}")

    rows_in = rows_out = 0
    writer = None
    try:
        for batch in dataset.to_batches(batch_size=chunk_rows):
            table = pa.Table.from_batches([batch]).rename_columns(new_names)
            rows_in += table.num_rows
            if do_filter:
                table = filter_rows(table)
            if writer is None:
                writer = ipc.new_file(str(temp_out), table.schema)
            writer.write_table(table)
            rows_out += table.num_rows
        if writer is None:  # empty file: still write a valid schema-only file
            schema = pa.schema([f.with_name(n) for f, n in zip(dataset.schema, new_names)])
            writer = ipc.new_file(str(temp_out), schema)
    finally:
        if writer is not None:
            writer.close()
    return rows_in, rows_out


def verify(path: Path, expected_rows: int) -> None:
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_file(source)
        names = reader.schema.names
        rows = sum(reader.get_batch(i).num_rows for i in range(reader.num_record_batches))
    missing = [c for c in REQUIRED_COLUMNS if c not in names]
    leftover = [c for c in RENAME_MAP if c in names]
    if missing or leftover or rows != expected_rows:
        raise ValueError(f"verification failed: missing={missing} leftover={leftover} "
                         f"rows={rows} expected={expected_rows}")


def process(src: Path, args) -> str:
    dst = output_path_for(src, args.output)
    in_place = dst.resolve() == src.resolve()

    if not in_place and dst.exists() and not args.overwrite:
        return "skipped (output exists)"

    gz = is_gzip(src)
    size_in = src.stat().st_size
    tmp_dir = args.tmp_dir or dst.parent
    decompressed = None
    try:
        if gz:
            fd, decompressed = tempfile.mkstemp(suffix=".decompressed.arrow", dir=tmp_dir)
            with os.fdopen(fd, "wb") as out, gzip.open(src, "rb") as inp:
                shutil.copyfileobj(inp, out, length=16 * 2**20)
            ipc_path = Path(decompressed)
        else:
            ipc_path = src

        if in_place and not args.filter_rows:
            schema = ds.dataset(str(ipc_path), format="ipc").schema
            if not needs_rename(schema):
                return "skipped (already clean)"

        if args.dry_run:
            return f"would write {dst} (gzip={gz})"

        temp_out = dst.with_name(dst.name[: -len(".arrow")] + ".temp.arrow")
        try:
            rows_in, rows_out = rewrite(ipc_path, temp_out, args.chunk_rows, args.filter_rows)
            verify(temp_out, rows_out)
        except Exception:
            temp_out.unlink(missing_ok=True)
            raise
        os.replace(temp_out, dst)  # atomic; also covers the in-place case
    finally:
        if decompressed:
            Path(decompressed).unlink(missing_ok=True)

    if args.delete_source and not in_place:
        src.unlink()

    dropped = f", dropped {rows_in - rows_out:,}" if args.filter_rows else ""
    return f"ok: {rows_out:,} rows{dropped}, {size_in / 2**20:.1f} MiB -> {dst.stat().st_size / 2**20:.1f} MiB"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="Directory, file or glob (use quotes; ** is recursive)")
    parser.add_argument("--output", type=Path, help="Output directory (default: next to each input)")
    parser.add_argument("--filter_rows", action="store_true",
                        help="Drop rows with non-positive top-of-book size, null prices "
                             f"or time < {MIN_VALID_TIME}")
    parser.add_argument("--delete_source", action="store_true",
                        help="Delete each input after its output is written and verified")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite outputs that already exist")
    parser.add_argument("--tmp_dir", type=Path, help="Where to decompress gzip input (default: output dir)")
    parser.add_argument("--chunk_rows", type=int, default=1_000_000, help="Rows per streamed batch")
    parser.add_argument("--dry_run", action="store_true", help="Only report what would happen")
    args = parser.parse_args()

    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    files = find_inputs(args.input)
    logger.info("Found %d input file(s)", len(files))

    failures = []
    for idx, src in enumerate(files, 1):
        try:
            status = process(src, args)
        except Exception as exc:  # keep going; report at the end
            status = f"FAILED: {exc}"
            failures.append(src)
        logger.info("[%d/%d] %s: %s", idx, len(files), src.name, status)

    if failures:
        logger.error("%d file(s) failed:\n  %s", len(failures), "\n  ".join(map(str, failures)))
        raise SystemExit(1)
    logger.info("Done.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
