"""Unified CLI runner for mechanistic interpretability modules."""

import argparse
import logging
import sys
import os
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from artic_lake.models import GraphTransformerJoint
from artic_lake.data import ArrowDataFetcher, DataProcessor, create_time_split_dataloaders, OUTRIGHT_ASSETS, MIXED_ASSETS
from artic_lake.data.cache_manager import CacheManager
from artic_lake.interpretability import (
    AttentionAnalyzer,
    AblationRunner,
    GradientAttributor,
    SparseAutoencoder,
    SAEInterpreter,
    ZCollector,
)
from artic_lake.config.constants import (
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
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT,
    DEFAULT_SAE_CHECKPOINT_DIR,
)
from utils import set_seed, get_min_variance_weights

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_graph_transformer(checkpoint_path: str, n_metals: int, n_tenors: int,
                           window_size: int, device: str, d_model: int = 8,
                           n_head: int = 4, target_size: int = 1) -> GraphTransformerJoint:
    logger.info(f"Loading GraphTransformerJoint from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    # Infer architecture dims straight from the checkpoint so they always match.
    #   time_encoder.weight_ih_l0: [4*d_model, n_features]
    #   time_encoder.weight_hh_l0: [4*d_model, d_model]
    #   lag_pe:                    [1, 1, l_max, d_model]
    n_features = 3
    if "time_encoder.weight_ih_l0" in state_dict:
        n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]
    if "time_encoder.weight_hh_l0" in state_dict:
        d_model = state_dict["time_encoder.weight_hh_l0"].shape[1]
    l_max = 32
    if "lag_pe" in state_dict:
        l_max = state_dict["lag_pe"].shape[2]

    model = GraphTransformerJoint(
        n_metals=n_metals,
        n_tenors=n_tenors,
        window_size=window_size,
        target_size=target_size,
        d_model=d_model,
        n_head=n_head,
        l_max=l_max,
        n_features=n_features,
        device=device,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    modules = set(args.modules)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Data loading ---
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

    outright_assets = list(OUTRIGHT_ASSETS)
    mixed_assets = list(MIXED_ASSETS)
    available_assets = outright_assets
    n_assets = len(available_assets)
    logger.info(f"Outright assets ({n_assets}): {available_assets}")
    logger.info(f"Mixed HY inputs ({len(mixed_assets)}): {mixed_assets}")

    # Interpretability analysis always uses the training period (same distribution the
    # model was trained on). The test period in constants.py is the historical 2020
    # backtest which uses dataset_2 with old contract naming — that loader is empty
    # when discovered assets come from the 2025 dataset.
    interp_loader, _, _ = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        cache_manager=cache_manager,
        mixed_assets=mixed_assets,
        outright_assets=outright_assets,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.train_end,  # dummy — we only need train split
        test_end=args.train_end,
        n_splits=1,
        fold_idx=-1,
        batch_size=args.batch_size,
    )
    # --- Load model ---
    model = load_graph_transformer(
        args.checkpoint,
        n_metals=args.n_metals,
        n_tenors=args.n_tenors,
        window_size=args.window_size,
        device=device,
    )

    # =========================================================================
    # Module 1: Attention Analysis
    # =========================================================================
    if "attention" in modules:
        logger.info("=== Running Module 1: Attention Lag Analyzer ===")
        AttentionAnalyzer().run_and_save(
            model=model,
            loader=interp_loader,
            asset_names=available_assets,
            out_dir=out_dir,
            n_samples=args.n_samples,
        )

    # =========================================================================
    # Module 2: Spike Ablation
    # =========================================================================
    if "ablation" in modules:
        logger.info("=== Running Module 2: Spike Ablation ===")
        AblationRunner().run_and_save(
            model=model,
            loader=interp_loader,
            asset_names=available_assets,
            out_dir=out_dir,
            n_samples=args.n_samples,
        )

    # =========================================================================
    # Module 3: SAE Feature Interpretation
    # =========================================================================
    if "sae" in modules:
        logger.info("=== Running Module 3: SAE Feature Interpretation ===")
        if not args.sae_checkpoint:
            logger.error("--sae_checkpoint is required when 'sae' is in --modules")
        else:
            sae_ckpt = torch.load(args.sae_checkpoint, map_location=device)
            sae = SparseAutoencoder(
                d_in=sae_ckpt["d_in"],
                expansion=sae_ckpt["expansion"],
                l1_coef=sae_ckpt["l1_coef"],
            )
            sae.load_state_dict(sae_ckpt["model_state_dict"])
            sae.to(device)
            sae.eval()

            # Collect Z, market observables, and target Y in a single pass
            collector = ZCollector(model, n_assets=n_assets, d_model=model.d_model)
            model.eval()
            obs_vols, obs_spreads, obs_corrs = [], [], []
            _eye = torch.eye(n_assets, dtype=torch.bool)
            y_accum = None
            with torch.no_grad():
                count = 0
                for batch in interp_loader:
                    if count >= args.n_samples:
                        break
                    x = batch[0].to(device)
                    y = batch[1]  # [B, N, N] target correlations

                    model(x)

                    obs_vols.extend(x[:, :, :, 0].std(dim=1).mean(dim=-1).tolist())
                    if x.shape[-1] >= 3:
                        obs_spreads.extend(
                            (x[:, :, :, 2] - x[:, :, :, 1]).abs().mean(dim=(1, 2)).tolist()
                        )
                    else:
                        obs_spreads.extend([0.0] * x.shape[0])
                    obs_corrs.extend(y[:, ~_eye].mean(dim=-1).tolist())

                    y_np = y.numpy()
                    y_accum = y_np.mean(axis=0) if y_accum is None else y_accum + y_np.mean(axis=0)
                    count += 1

            collector.remove()
            z_data = collector.get_data()  # [M, N, N, D]
            mean_y = y_accum / count if count > 0 else None
            observables = {
                "realized_vol_mean": np.array(obs_vols),
                "bid_ask_imbalance": np.array(obs_spreads),
                "cross_asset_corr_mean": np.array(obs_corrs),
            }

            sae_dir = out_dir / "sae"
            sae_dir.mkdir(parents=True, exist_ok=True)
            np.save(sae_dir / "z_test_activations.npy", z_data)

            interp = SAEInterpreter()
            freq = interp.activation_frequency(sae, z_data)
            interp.activation_frequency_plot(freq, sae_dir)

            # Plot top-20 most-active feature heatmaps
            top_features = np.argsort(freq)[-20:][::-1]
            for feat_idx in top_features[:10]:
                interp.feature_asset_heatmap(sae, z_data, int(feat_idx), available_assets, sae_dir)

            logger.info(f"SAE: {(freq > 0.05).sum()} / {len(freq)} features active > 5%")

            # Observable correlation — what market conditions activate each neuron?
            logger.info("SAE: computing market observable correlations...")
            corr_matrix, f_per_sample = interp.correlate_with_observables(
                sae, z_data, observables, sae_dir
            )

            # Time-series line plots for high-correlation neurons
            logger.info("SAE: plotting neuron activation vs observable time series...")
            interp.plot_neuron_observable_timeseries(
                f_per_sample, observables, corr_matrix, sae_dir, top_k=5
            )

            # Causal ablation — which neurons causally shift C when silenced?
            logger.info("SAE: running causal neuron ablation for top-20 neurons...")
            top20 = [int(i) for i in np.argsort(freq)[-20:][::-1]]
            impacts, mean_c_base = interp.neuron_causal_impact(
                sae, model, z_data, neuron_indices=top20,
                batch_size=args.batch_size, device=device,
            )
            interp.plot_neuron_causal_impact(
                impacts, top20, available_assets, sae_dir,
                mean_y=mean_y, mean_c_base=mean_c_base,
            )
            best_ki = int(np.argmax(impacts.sum(axis=(1, 2))))
            logger.info(f"SAE: most causally impactful neuron = #{top20[best_ki]} "
                        f"(total |ΔC|={impacts[best_ki].sum():.4f})")

    # =========================================================================
    # Module 4: Gradient Attribution
    # =========================================================================
    if "grad" in modules:
        logger.info("=== Running Module 4: Gradient Attribution ===")
        # Use equal weights as baseline (can be overridden)
        w = np.ones(n_assets) / n_assets

        # Optionally compute GMV weights from first batch
        try:
            first_batch = next(iter(interp_loader))
            x0 = first_batch[0].to(device)
            with torch.no_grad():
                C0 = model(x0)[0].cpu().numpy()
            w_gmv = get_min_variance_weights(C0)
            if w_gmv is not None and len(w_gmv) == n_assets:
                w = w_gmv
                logger.info("Using GMV weights for gradient attribution.")
        except Exception as e:
            logger.warning(f"Could not compute GMV weights: {e}. Using equal weights.")

        GradientAttributor().run_full_attribution(
            model=model,
            loader=interp_loader,
            w=w,
            asset_names=available_assets,
            out_dir=out_dir,
            n_samples=args.n_samples,
        )

    logger.info(f"All requested modules complete. Outputs in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run mechanistic interpretability modules on a GraphTransformer checkpoint"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT,
        help="Path to GraphTransformerJoint checkpoint",
    )
    parser.add_argument(
        "--modules",
        type=str,
        nargs="+",
        default=["sae"],
        choices=["attention", "ablation", "sae", "grad"],
        help="Modules to run (space-separated)",
    )
    parser.add_argument(
        "--sae_checkpoint",
        type=str,
        default="/rds/general/user/hq122/home/ArticLake_Covar/model_weights/sae/sae_expansion32_l10.001.pt/sae_expansion32_l10.001.pt",
        help="Path to trained SAE checkpoint (required when 'sae' in --modules)",
    )
    parser.add_argument("--n_samples", type=int, default=500,
                        help="Number of batches to process per module")
    parser.add_argument("--out_dir", type=str, default="data_metals/interpretability")

    # Data args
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
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    args = parser.parse_args()
    main(args)
