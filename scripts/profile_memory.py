import sys
import time
import logging
from pathlib import Path
import gc
import os

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import ArrowDataFetcher, DataProcessor, create_time_split_dataloaders

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Fallback memory profiler if psutil not installed
try:
    import psutil

    def get_memory_mb():
        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)

except ImportError:
    import resource

    def get_memory_mb():
        # resource.getrusage returns kb on linux
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    logger.info("Initializing fetcher...")
    fetcher = ArrowDataFetcher(data_path="dataset/*.arrow", bar_size="1s", max_tenors=3)

    discovered_assets = fetcher.peek_available_assets()
    processor = DataProcessor(window_size=1024, stride=10)

    # Use a small test window for the stream
    train_start = "2025-01-01"
    train_end = "2025-01-05"

    logger.info(f"Using assets: {discovered_assets}")
    logger.info(f"Initial Memory: {get_memory_mb():.2f} MB")

    t0 = time.time()

    # Disable cache to force Arrow parsing and processing from scratch
    # so we can measure pipeline speed and memory leaks.
    logger.info("Creating loaders...")
    train_loader, val_loader, test_loader = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        available_assets=discovered_assets,
        train_start=train_start,
        train_end=train_end,
        test_start="2025-01-05",
        test_end="2025-01-06",
        n_splits=2,
        fold_idx=-1,
        batch_size=128,  # Smaller batch size to see prints more often
        cache_enabled=False,
    )

    t_loader = time.time()
    logger.info(f"Loaders created in {t_loader - t0:.2f}s | Memory: {get_memory_mb():.2f} MB")

    logger.info("Starting iteration through train_loader...")
    logger.info("-" * 80)

    total_samples = 0
    t_start_iter = time.time()

    try:
        for i, (X, Y) in enumerate(train_loader):
            total_samples += X.size(0)

            # Print stats every few batches
            if i % 5 == 0:
                gc.collect()
                mem = get_memory_mb()
                elapsed = time.time() - t_start_iter
                rate = total_samples / elapsed if elapsed > 0 else 0
                logger.info(
                    f"Batch {i:04d} | Samples seen: {total_samples:05d} | "
                    f"Memory: {mem:6.2f} MB | Elapsed: {elapsed_time(elapsed)} | "
                    f"Rate: {rate:6.2f} samples/s"
                )

            # Stop after somewhat reasonable amount to avoid long test cases
            if i >= 50:
                logger.info("Stopping iteration early for test completeness.")
                break
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")

    logger.info("-" * 80)
    logger.info(f"Final Memory: {get_memory_mb():.2f} MB")
    logger.info("Done profiling data pipeline.")


def elapsed_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    sec = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{sec:05.2f}"


if __name__ == "__main__":
    main()
