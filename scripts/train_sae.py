"""Offline SAE training on Z activations from a frozen GraphTransformer."""

import argparse
import logging
import sys
import os
import numpy as np
import torch
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from artic_lake.models import GraphTransformer
from artic_lake.data import ArrowDataFetcher, DataProcessor, create_time_split_dataloaders
from artic_lake.data.cache_manager import CacheManager
from artic_lake.interpretability.sparse_autoencoder import SparseAutoencoder, ZCollector
from artic_lake.config.constants import (
    DEFAULT_ASSETS,
    DEFAULT_ARROW_PATH,
    DEFAULT_ARROW_PATH_2,
    DEFAULT_BAR_SIZE_BACKTEST,
    BACKTEST_TRAIN_START,
    BACKTEST_TRAIN_END,
    BACKTEST_TEST_START,
    BACKTEST_TEST_END,
    DEFAULT_N_METALS,
    DEFAULT_N_TENORS,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_BATCH_SIZE_BACKTEST,
    DEFAULT_SEED,
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER,
    DEFAULT_SAE_CHECKPOINT_DIR,
)
from utils import set_seed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_graph_transformer(checkpoint_path: str, n_metals: int, n_tenors: int,
                            window_size: int, device: str) -> GraphTransformer:
    logger.info(f"Loading GraphTransformer from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    n_features = 3
    if "time_encoder.weight_ih_l0" in state_dict:
        n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]

    model = GraphTransformer(
        n_metals=n_metals,
        n_tenors=n_tenors,
        window_size=window_size,
        d_model=32,
        n_head=4,
        n_features=n_features,
        device=device,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def collect_z_activations(model, loader, n_assets: int, d_model: int,
                           max_batches: int, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        logger.info(f"Loading cached Z activations from {cache_path}")
        return np.load(str(cache_path))

    logger.info("Collecting Z activations via row_transformer hook...")
    collector = ZCollector(model, n_assets=n_assets, d_model=d_model)
    device = next(model.parameters()).device

    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc="Collecting Z")):
            if i >= max_batches:
                break
            x = batch[0].to(device)
            model(x)

    collector.remove()
    z_data = collector.get_data()  # [M, N, N, D]
    logger.info(f"Collected Z activations: {z_data.shape}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(cache_path), z_data)
    logger.info(f"Cached Z activations to {cache_path}")
    return z_data


def train_sae(z_data: np.ndarray, args, device: str) -> SparseAutoencoder:
    m, n1, n2, d = z_data.shape
    z_flat = torch.tensor(z_data.reshape(-1, d), dtype=torch.float32)
    n_tokens = z_flat.shape[0]

    logger.info(f"Training SAE: d_in={d}, expansion={args.sae_expansion}, "
                f"l1_coef={args.l1_coef}, tokens={n_tokens}, epochs={args.sae_epochs}")

    sae = SparseAutoencoder(d_in=d, expansion=args.sae_expansion, l1_coef=args.l1_coef)
    sae.to(device)
    optimizer = optim.Adam(sae.parameters(), lr=args.sae_lr)

    dataset = torch.utils.data.TensorDataset(z_flat)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.sae_batch_size, shuffle=True, drop_last=True
    )

    best_loss = float("inf")
    for epoch in range(args.sae_epochs):
        sae.train()
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_sparsity = 0.0
        n_batches = 0

        for (z_batch,) in loader:
            z_batch = z_batch.to(device)
            optimizer.zero_grad()
            x_hat, f, loss = sae(z_batch)
            loss.backward()
            optimizer.step()
            sae.normalize_decoder()

            recon = torch.nn.functional.mse_loss(x_hat, z_batch).item()
            l1 = f.abs().mean().item()
            epoch_loss += loss.item()
            epoch_recon += recon
            epoch_sparsity += l1
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        avg_recon = epoch_recon / n_batches
        avg_l1 = epoch_sparsity / n_batches
        logger.info(f"Epoch {epoch+1}/{args.sae_epochs} | loss={avg_loss:.4f} "
                    f"recon={avg_recon:.4f} l1={avg_l1:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss

    return sae


def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # --- Data loading (mirrors backtest_portfolio.py) ---
    train_arrow_path = args.arrow_path
    if Path(train_arrow_path).is_dir():
        train_arrow_path = str(Path(train_arrow_path) / "*.arrow")

    fetcher = ArrowDataFetcher(data_path=train_arrow_path, max_tenors=args.n_tenors, n_levels=args.n_levels)
    processor = DataProcessor(
        bar_size=args.bar_size,
        window_size=args.window_size,
        stride=args.stride,
        target_horizon=args.target_size,
        n_levels=args.n_levels,
    )
    cache_manager = CacheManager(cache_enabled=True)

    discovered_assets = fetcher.peek_available_assets(force_refresh=False)
    available_assets = [c for c in args.assets if c in discovered_assets]
    if not available_assets:
        available_assets = list(discovered_assets)
    n_assets = len(available_assets)
    logger.info(f"Using {n_assets} assets")

    train_loader, _, _ = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        cache_manager=cache_manager,
        available_assets=available_assets,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
        n_splits=1,
        fold_idx=-1,
        batch_size=args.batch_size,
    )

    # --- Load frozen GraphTransformer ---
    model = load_graph_transformer(
        args.checkpoint_graph_transformer,
        n_metals=args.n_metals,
        n_tenors=args.n_tenors,
        window_size=args.window_size,
        device=device,
    )
    d_model = model.d_model

    # --- Collect Z activations ---
    cache_path = Path(args.sae_checkpoint_dir) / "z_activations.npy"
    z_data = collect_z_activations(
        model, train_loader, n_assets=n_assets, d_model=d_model,
        max_batches=args.max_collect_batches, cache_path=cache_path,
    )

    # --- Train SAE ---
    sae = train_sae(z_data, args, device)

    # --- Save SAE checkpoint ---
    out_dir = Path(args.sae_checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sae_path = out_dir / f"sae_expansion{args.sae_expansion}_l1{args.l1_coef}.pt"
    torch.save({
        "model_state_dict": sae.state_dict(),
        "d_in": d_model,
        "expansion": args.sae_expansion,
        "l1_coef": args.l1_coef,
        "n_assets": n_assets,
        "asset_names": available_assets,
    }, sae_path)
    logger.info(f"SAE checkpoint saved to {sae_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SAE on GraphTransformer Z activations")

    # Data args (mirror backtest_portfolio.py)
    parser.add_argument("--assets", type=str, nargs="+", default=DEFAULT_ASSETS)
    parser.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_BACKTEST)
    parser.add_argument("--train_start", type=str, default=BACKTEST_TRAIN_START)
    parser.add_argument("--train_end", type=str, default=BACKTEST_TRAIN_END)
    parser.add_argument("--test_start", type=str, default=BACKTEST_TEST_START)
    parser.add_argument("--test_end", type=str, default=BACKTEST_TEST_END)
    parser.add_argument("--n_metals", type=int, default=DEFAULT_N_METALS)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--target_size", type=int, default=102)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE_BACKTEST)
    parser.add_argument(
        "--n_levels",
        type=int,
        default=10,
        help="Order book depth levels (must match checkpoint). n_features = 3 + 4*(n_levels-1).",
    )
    parser.add_argument("--seed", type=int, default=42)

    # GraphTransformer checkpoint
    parser.add_argument(
        "--checkpoint_graph_transformer",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER,
    )

    # SAE hyperparameters
    parser.add_argument("--sae_expansion", type=int, default=32)
    parser.add_argument("--l1_coef", type=float, default=1e-3)
    parser.add_argument("--sae_epochs", type=int, default=64)
    parser.add_argument("--sae_lr", type=float, default=1e-3)
    parser.add_argument("--sae_batch_size", type=int, default=2048)
    parser.add_argument("--max_collect_batches", type=int, default=2000,
                        help="Max batches to stream for Z collection")
    parser.add_argument(
        "--sae_checkpoint_dir",
        type=str,
        default=DEFAULT_SAE_CHECKPOINT_DIR,
    )

    args = parser.parse_args()
    main(args)
