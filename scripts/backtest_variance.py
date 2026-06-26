"""Backtest script for variance/volatility prediction evaluation only.

Compares all vol modes side-by-side in a single run:
  - historical              : std of input-window returns (no model)
  - oracle                  : true realized vol (upper bound)
  - variance_predictor      : standalone VariancePredictor checkpoint
  - joint_variance_predictor: GraphTransformerJoint vol head
"""

import argparse
import logging
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from artic_lake.data.reconstruction import build_reconstruction_matrix
from utils import set_seed, plot_variance_diagnostics, plot_variance_diagnostics_all_modes

from artic_lake.data.cache_manager import CacheManager
from artic_lake.data import ArrowDataFetcher, DataProcessor, create_time_split_dataloaders, OUTRIGHT_ASSETS, MIXED_ASSETS
from artic_lake.models.variance_predictor import VariancePredictor
from artic_lake.models.graph_transformer_joint import GraphTransformerJoint
from artic_lake.data.constants import FEATURE_RETURN_SCALE
from artic_lake.config.constants import (
    DEFAULT_ARROW_PATH,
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
    DEFAULT_TARGET_HORIZON,
    DEFAULT_USE_VARIANCE_PREDICTOR,
    DEFAULT_CHECKPOINT_VARIANCE_PREDICTOR,
    DEFAULT_USE_JOINT_VARIANCE_PREDICTOR,
    DEFAULT_CHECKPOINT_JOINT_VARIANCE_PREDICTOR,
)
from artic_lake.data.constants import (
    CH0_INPUT_SCALE
)
from artic_lake.data import (
    ArrowDataFetcher,
    DataProcessor,
    create_time_split_dataloaders,
    resolve_asset_map,
    OUTRIGHT_ASSETS,
    MIXED_ASSETS,
)
outright_assets = list(OUTRIGHT_ASSETS)
mixed_assets = list(MIXED_ASSETS)
M = build_reconstruction_matrix(mixed_assets, outright_assets)  

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ALL_MODES = ["historical", "oracle", "variance_predictor", "joint_variance_predictor"]
# With bps-scaled returns, dead-water spreads have per-bar std ~0.01-0.1 bps.
# 1e-4 bps is extremely conservative; adjust if false positives appear.
DEAD_THRESHOLD = 1e-4


def _compute_pred_vol(
    mode: str,
    x_i: torch.Tensor,
    true_vol: np.ndarray,
    target_size: int,
    variance_predictor,
    joint_variance_predictor,
) -> np.ndarray:
    """Return predicted vol array (n_assets,) for the given mode."""
    if mode == "oracle":
        return np.clip(true_vol.copy(), 1e-8, None)

    if mode == "historical":
        # process_data 里 x[...,0] 除过 CH0_INPUT_SCALE，先乘回去还原成 bps 收益
        rw = x_i[0, :, :, 0].cpu().numpy() * CH0_INPUT_SCALE        # (window, n_mixed), bps
        cov_mixed = np.cov(rw, rowvar=False)                        # per-bar 样本协方差 (mixed 空间)
        cov_out   = M @ cov_mixed @ M.T                            # lift 到 outright 腿
        hist_vol  = np.sqrt(np.clip(np.diag(cov_out), 1e-16, None)) # per-bar bps vol —— 已与 target V 同尺度
        # 不要 * sqrt(target_size)：target V 已经是 per-bar（process_data 除过 target_horizon）
        return np.clip(hist_vol, 1e-8, None)

    if mode == "variance_predictor":
        with torch.no_grad():
            pred_vol = variance_predictor.predict(x_i).numpy()[0]
        if x_i.dim() == 4:
            returns_window = x_i[0, :, :, 0].cpu().numpy() / FEATURE_RETURN_SCALE
        else:
            returns_window = x_i[0].cpu().numpy() / FEATURE_RETURN_SCALE
        hist_vol = np.nanstd(returns_window, axis=0)
        is_dead = hist_vol < DEAD_THRESHOLD
        pred_vol = np.where(is_dead, np.maximum(hist_vol, 1e-8), pred_vol)
        return np.clip(pred_vol, 1e-8, None)

    if mode == "joint_variance_predictor":
        with torch.no_grad():
            joint_variance_predictor.predict(x_i)
            pred_vol = joint_variance_predictor.last_pred_var.cpu().numpy()[0]
        return np.clip(pred_vol, 1e-8, None)

    raise ValueError(f"Unknown vol mode: {mode}")


def _print_per_asset_table(mode: str, vp: np.ndarray, vt: np.ndarray, asset_names: list):
    per_rmse = np.sqrt(np.mean((vp - vt) ** 2, axis=0))
    per_mae  = np.mean(np.abs(vp - vt), axis=0)
    per_pred = vp.mean(axis=0)
    per_true = vt.mean(axis=0)

    print(f"\n{'=' * 80}")
    print(f"Vol Mode: {mode}  |  N samples: {len(vp)}")
    print(f"{'=' * 80}")
    print(f"{'Asset':<22} | {'RMSE':<12} | {'MAE':<12} | {'Mean pred':<12} | {'Mean true':<12}")
    print(f"{'-' * 80}")
    for j, name in enumerate(asset_names):
        print(
            f"{name:<22} | {per_rmse[j]:<12.4e} | {per_mae[j]:<12.4e} "
            f"| {per_pred[j]:<12.4e} | {per_true[j]:<12.4e}"
        )
    overall_rmse = np.sqrt(np.mean((vp - vt) ** 2))
    overall_mae  = np.mean(np.abs(vp - vt))
    print(f"{'-' * 80}")
    print(
        f"{'ALL ASSETS':<22} | {overall_rmse:<12.4e} | {overall_mae:<12.4e} "
        f"| {vp.mean():<12.4e} | {vt.mean():<12.4e}"
    )
    print(f"{'=' * 80}")


def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # ── Data setup (mirrors backtest_portfolio.py) ────────────────────────────
    train_arrow_path = args.arrow_path
    if Path(train_arrow_path).is_dir():
        train_arrow_path = str(Path(train_arrow_path) / "*.arrow")

    test_year = int(args.test_start.split("-")[0])
    if test_year < 2023:
        test_arrow_path = "dataset_2/*.arrow"
        logger.info(f"test_start={args.test_start} is before 2023 — using dataset_2 for test set")
    else:
        test_arrow_path = train_arrow_path

    fetcher = ArrowDataFetcher(
        data_path=train_arrow_path, max_tenors=args.n_tenors, n_levels=args.n_levels
    )
    test_fetcher = (
        ArrowDataFetcher(data_path=test_arrow_path, max_tenors=args.n_tenors, n_levels=args.n_levels)
        if test_arrow_path != train_arrow_path
        else fetcher
    )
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

    n_metals = args.n_metals
    n_tenors = args.n_tenors
    if n_metals * n_tenors != n_assets:
        n_metals = n_assets
        n_tenors = 1

    _, _, test_loader = create_time_split_dataloaders(
        fetcher=test_fetcher,
        processor=processor,
        cache_manager=cache_manager,
        mixed_assets=mixed_assets,
        outright_assets=outright_assets,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
        n_splits=1,
        fold_idx=-1,
        batch_size=args.batch_size,
    )

    # ── Load variance models ──────────────────────────────────────────────────
    variance_predictor = None
    if "variance_predictor" in args.vol_modes and args.use_variance_predictor:
        vp_path = args.checkpoint_variance_predictor
        if vp_path and Path(vp_path).exists():
            logger.info(f"Loading VariancePredictor from {vp_path}...")
            ckpt = torch.load(vp_path, map_location=device)
            state = ckpt["model_state_dict"]
            params = ckpt.get("model_params", {})
            n_features = state["time_encoder.weight_ih_l0"].shape[1]
            variance_predictor = VariancePredictor(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=args.window_size,
                target_size=args.target_size,  # <--- 加上这一行
                d_model=params.get("d_model", 64),
                n_features=n_features,
                device=device,
            )
            variance_predictor.load_state_dict(state)
            variance_predictor.to(device).eval()
            logger.info("VariancePredictor loaded.")
        else:
            logger.warning(f"VariancePredictor checkpoint not found at '{vp_path}', skipping mode.")

    joint_variance_predictor = None
    if "joint_variance_predictor" in args.vol_modes and args.use_joint_variance_predictor:
        jvp_path = args.checkpoint_joint_variance_predictor
        if jvp_path and Path(jvp_path).exists():
            logger.info(f"Loading GraphTransformerJoint (joint vol) from {jvp_path}...")
            ckpt = torch.load(jvp_path, map_location=device)
            state = ckpt["model_state_dict"]
            n_features = state["time_encoder.weight_ih_l0"].shape[1]
            joint_variance_predictor = GraphTransformerJoint(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=args.window_size,
                d_model=64,
                n_head=4,
                l_max=60,
                n_features=n_features,
                device=device,
            )
            joint_variance_predictor.load_state_dict(state)
            joint_variance_predictor.to(device).eval()
            logger.info("Joint variance predictor loaded.")
        else:
            logger.warning(f"Joint VP checkpoint not found at '{jvp_path}', skipping mode.")

    # Determine which modes are actually runnable
    active_modes = []
    for mode in args.vol_modes:
        if mode == "variance_predictor" and variance_predictor is None:
            logger.warning("Skipping variance_predictor mode — model not loaded.")
            continue
        if mode == "joint_variance_predictor" and joint_variance_predictor is None:
            logger.warning("Skipping joint_variance_predictor mode — model not loaded.")
            continue
        active_modes.append(mode)

    if not active_modes:
        raise ValueError("No vol modes could be activated. Check --vol_modes and checkpoint paths.")
    logger.info(f"Active vol modes: {active_modes}")

    # ── Inference loop ────────────────────────────────────────────────────────
    predictions = {m: [] for m in active_modes}
    truths      = {m: [] for m in active_modes}

    logger.info("Running variance backtest over test set...")
    for batch_x, batch_y, batch_v, batch_ps, batch_pe, batch_t in tqdm(test_loader):
        for i in range(batch_x.shape[0]):
            x_i     = batch_x[i].unsqueeze(0).to(device)
            true_vol = batch_v[i].cpu().numpy()
            true_vol = np.clip(true_vol, 1e-8, None)

            for mode in active_modes:
                pred_vol = _compute_pred_vol(
                    mode, x_i, true_vol, args.target_size,
                    variance_predictor, joint_variance_predictor,
                )
                predictions[mode].append(pred_vol)
                truths[mode].append(true_vol)

    # ── Per-mode metrics tables ───────────────────────────────────────────────
    summary_rows = []
    for mode in active_modes:
        vp = np.stack(predictions[mode])   # (N, n_assets)
        vt = np.stack(truths[mode])        # (N, n_assets)
        _print_per_asset_table(mode, vp, vt, available_assets)
        summary_rows.append((
            mode,
            np.sqrt(np.mean((vp - vt) ** 2)),
            np.mean(np.abs(vp - vt)),
            vp.mean(),
            vt.mean(),
        ))

    # ── Summary comparison table ──────────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print("SUMMARY — All Vol Modes")
    print(f"{'=' * 80}")
    print(f"{'Mode':<32} | {'Overall RMSE':<14} | {'Overall MAE':<13} | {'Mean pred':<12} | {'Mean true':<12}")
    print(f"{'-' * 80}")
    for mode, rmse, mae, mp, mt in summary_rows:
        print(f"{mode:<32} | {rmse:<14.4e} | {mae:<13.4e} | {mp:<12.4e} | {mt:<12.4e}")
    print(f"{'=' * 80}")

    # ── Diagnostic plots ──────────────────────────────────────────────────────
    if args.plot_variance_diagnostics:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Collect all mode predictions; use any mode's truth array (they're identical)
        all_preds = {mode: np.stack(predictions[mode]) for mode in active_modes}
        vt_ref = np.stack(truths[active_modes[0]])

        # Combined multi-mode plots (one file per figure, all modes overlaid)
        plot_variance_diagnostics_all_modes(all_preds, vt_ref, available_assets, out_dir, args)

        # Individual per-mode plots (keeps the existing three-file format per mode)
        for mode in active_modes:
            mode_dir = out_dir / mode
            mode_dir.mkdir(parents=True, exist_ok=True)
            plot_variance_diagnostics(all_preds[mode], vt_ref, available_assets, mode_dir, args)
            logger.info(f"Per-mode variance diagnostics saved to {mode_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Variance-only backtest: compare historical / oracle / predictor / joint vol modes."
    )

    # ── Data ──────────────────────────────────────────────────────────────────
    parser.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_BACKTEST)
    parser.add_argument("--n_levels", type=int, default=10)
    parser.add_argument("--train_start", type=str, default=BACKTEST_TRAIN_START)
    parser.add_argument("--train_end", type=str, default=BACKTEST_TRAIN_END)
    parser.add_argument("--test_start", type=str, default=BACKTEST_TEST_START)
    parser.add_argument("--test_end", type=str, default=BACKTEST_TEST_END)
    parser.add_argument("--n_metals", type=int, default=DEFAULT_N_METALS)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--target_size", type=int, default=DEFAULT_TARGET_HORIZON)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE_BACKTEST)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    # ── Vol modes ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "--vol_modes",
        type=str,
        nargs="+",
        default=ALL_MODES,
        choices=ALL_MODES,
        help="Which vol modes to evaluate (space-separated). Default: all four.",
    )

    # ── VariancePredictor ─────────────────────────────────────────────────────
    parser.add_argument(
        "--use_variance_predictor",
        action="store_true",
        default=DEFAULT_USE_VARIANCE_PREDICTOR,
    )
    parser.add_argument(
        "--checkpoint_variance_predictor",
        type=str,
        default=DEFAULT_CHECKPOINT_VARIANCE_PREDICTOR,
    )

    # ── Joint VariancePredictor (GraphTransformerJoint vol head) ──────────────
    parser.add_argument(
        "--use_joint_variance_predictor",
        action="store_true",
        default=DEFAULT_USE_JOINT_VARIANCE_PREDICTOR,
    )
    parser.add_argument(
        "--checkpoint_joint_variance_predictor",
        type=str,
        default=DEFAULT_CHECKPOINT_JOINT_VARIANCE_PREDICTOR,
    )

    # ── Output ────────────────────────────────────────────────────────────────
    parser.add_argument("--out_dir", type=str, default="data_metals/variance_backtest")
    parser.add_argument(
        "--plot_variance_diagnostics",
        action="store_true",
        default=True,
        help="Save variance diagnostic plots per mode under --out_dir/<mode>/",
    )

    args = parser.parse_args()
    main(args)
