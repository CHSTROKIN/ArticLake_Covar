"""Backtest script for Markowitz Minimum Variance Portfolio evaluation."""

import argparse
import logging
import random
import numpy as np
import pandas as pd
import torch
import sys
import os
import matplotlib.dates as mdates
from pathlib import Path
from utils import * 
from tqdm import tqdm
# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


from src.visualization.plotter import CorrelationPlotter
from src.data.cache_manager import * 


from src.data import (
    ArrowDataFetcher,
    DataProcessor,
    create_time_split_dataloaders,
)
from src.data.processor import HayashiYoshidaEstimator
from src.models import (
    SimpleNN,
    TimeSeriesTransformer,
    GraphTransformer,
    EWMABaseline,
    DCCGARCHBaseline,
)
from config.constants import (
    DEFAULT_ASSETS,
    DEFAULT_ARROW_PATH,
    DEFAULT_BAR_SIZE_BACKTEST,
    BACKTEST_TRAIN_START,
    BACKTEST_TRAIN_END,
    BACKTEST_TEST_START,
    BACKTEST_TEST_END,
    DEFAULT_MODEL,
    DEFAULT_N_METALS,
    DEFAULT_N_TENORS,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_BATCH_SIZE_BACKTEST,
    DEFAULT_SEED,
    DEFAULT_N_SPLITS,
    DEFAULT_K_MINUTES,
    DEFAULT_TARGET_HORIZON,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

plotter = CorrelationPlotter()  

def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    fetcher = ArrowDataFetcher(
        data_path=args.arrow_path, max_tenors=args.n_tenors  # bar_size removed
    )
    processor = DataProcessor(
        bar_size=args.bar_size,  # bar_size moved here
        window_size=args.window_size, 
        stride=args.stride, 
        target_horizon=args.target_size
    )
    cache_manager = CacheManager(cache_enabled=False) # Instantiate CacheManager
    

    discovered_assets = fetcher.peek_available_assets()
    available_assets = [col for col in args.assets if col in discovered_assets]
    if not available_assets:
        for asset in args.assets:
            matched_cols = [c for c in discovered_assets if c.startswith(f"{asset}_")]
            available_assets.extend(matched_cols)
    if not available_assets:
        available_assets = list(discovered_assets)

    n_assets = len(available_assets)
    logger.info(f"Using {n_assets} assets: {available_assets}")

    _, _, test_loader = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        cache_manager=cache_manager,  # Pass the new CacheManager
        available_assets=available_assets,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
        n_splits=1,
        fold_idx=-1,
        batch_size=args.batch_size,
    )

    if not args.checkpoint_path or not Path(args.checkpoint_path).exists():
        raise FileNotFoundError(
            f"Checkpoint '{args.checkpoint_path}' not found. A pretrained model is required."
        )

    logger.info(f"Loading {args.model} weights from {args.checkpoint_path}...")
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    state_dict = (
        checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    )

    n_metals = args.n_metals
    n_tenors = args.n_tenors
    if n_metals * n_tenors != n_assets:
        n_metals = n_assets
        n_tenors = 1

    if args.model == "GraphTransformer":
        n_features = 3
        if "time_encoder.weight_ih_l0" in state_dict:
            n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]
        model = GraphTransformer(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=32,
            n_head=4,
            n_features=n_features,
            device=device,
        )
    elif args.model == "Transformer":
        model = TimeSeriesTransformer(
            n_assets=n_assets,
            window_size=args.window_size,
            d_model=32,
            n_head=4,
            device=device,
        )
    else:
        model = SimpleNN(
            n_assets=n_assets,
            window_size=args.window_size,
            hidden_dim=128,
            encoder_dim=64,
            device=device,
        )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    logger.info("Model weights loaded successfully.")

    ewma_baseline = EWMABaseline()
    sample_idx = 0
    ground_truth_corrs_list = [] # Add this here
    logger.info("Starting backtest loop over test_loader...")
    metrics = {
        "ground_truth": {"vars": [], "rets": [], "weights": []},
        "model": {
            "vars": [], "rets": [], "weights": [],
            "frob_err": [], "rmse_err": [],
            "predicted_covs": [], "predicted_corrs": [],
        },
        "ewma": {
            "vars": [], "rets": [], "weights": [],
            "frob_err": [], "rmse_err": [],
            "predicted_covs": [], "predicted_corrs": [],
        },
        "equal_weight": {"vars": [], "rets": [], "weights": []},
    }

    def get_frob_err(pred_c, true_c):
        return np.linalg.norm(pred_c - true_c, ord="fro")

    def get_rmse_err(pred_c, true_c):
        mask = ~np.eye(pred_c.shape[0], dtype=bool)
        return np.sqrt(np.mean((pred_c[mask] - true_c[mask]) ** 2))

    sample_idx = 0

    for batch_x, batch_y in tqdm(test_loader):
        # batch_x: (B, window, n_assets) 或 (B, window, n_assets, n_features)
        # batch_y: (B, n_assets, n_assets)

        for i in range(batch_x.shape[0]):
            x_i = batch_x[i].unsqueeze(0).to(device)   # (1, window, ...)
            y_i = batch_y[i]                             # (n_assets, n_assets)

            if x_i.dim() == 4:
                price_returns_i = x_i[0, :, :, 0]       # (window, n_assets)
            else:
                price_returns_i = x_i[0]                 # (window, n_assets)

            price_returns_np = price_returns_i.cpu().numpy()  # (window, n_assets)

            hist_vol = np.std(price_returns_np, axis=0, ddof=0)           # (n_assets,)
            hist_vol = np.clip(hist_vol, a_min=1e-8, a_max=None)

            true_corr_mat = y_i.cpu().numpy()
            if args.plot_paired_heatmaps:    
                ground_truth_corrs_list.append(true_corr_mat)                     

            with torch.no_grad():
                pred_corr = model(x_i).cpu().numpy()[0]                    # (n_assets, n_assets)
            if sample_idx == 0 and args.model == "GraphTransformer" and hasattr(model, 'last_attention'):
                try:
                    out_dir = Path("data_metals")
                    out_dir.mkdir(parents=True, exist_ok=True)
                    plotter.plot_learned_graph_transformer(
                        attention_matrix=model.last_attention, 
                        asset_names=available_assets,
                        save_path=out_dir / "learned_lead_lag_graph.png",
                    )
                    logger.info("Learned graph visualized based on the first test sample.")
                except Exception as e:
                    logger.error(f"Failed to visualize learned graph: {e}")
            ewma_corr = ewma_baseline.predict(
                x_i[..., 0] if x_i.dim() == 4 else x_i
            ).cpu().numpy()[0]

            D = np.diag(hist_vol)
            true_cov  = D @ true_corr_mat @ D
            pred_cov  = D @ pred_corr    @ D
            ewma_cov  = D @ ewma_corr    @ D

            true_mean_ret = price_returns_np.mean(axis=0)                  # (n_assets,)

            metrics["model"]["frob_err"].append(get_frob_err(pred_corr,  true_corr_mat))
            metrics["model"]["rmse_err"].append(get_rmse_err(pred_corr,  true_corr_mat))
            metrics["ewma"]["frob_err"].append(get_frob_err(ewma_corr,  true_corr_mat))
            metrics["ewma"]["rmse_err"].append(get_rmse_err(ewma_corr,  true_corr_mat))

            if args.plot_paired_heatmaps:
                metrics["model"]["predicted_covs"].append(pred_cov)
                metrics["model"]["predicted_corrs"].append(pred_corr)
                metrics["ewma"]["predicted_covs"].append(ewma_cov)
                metrics["ewma"]["predicted_corrs"].append(ewma_corr)

            w_true  = get_min_variance_weights(true_cov)
            w_model = get_min_variance_weights(pred_cov)
            w_ewma  = get_min_variance_weights(ewma_cov)
            w_eq    = get_equal_weights(n_assets)

            vars_res = {
                "ground_truth": compute_portfolio_variance(w_true,  true_cov),
                "model":        compute_portfolio_variance(w_model, true_cov),
                "ewma":         compute_portfolio_variance(w_ewma,  true_cov),
                "equal_weight": compute_portfolio_variance(w_eq,    true_cov),
            }
            rets_res = {
                "ground_truth": compute_portfolio_return(w_true,  true_mean_ret),
                "model":        compute_portfolio_return(w_model, true_mean_ret),
                "ewma":         compute_portfolio_return(w_ewma,  true_mean_ret),
                "equal_weight": compute_portfolio_return(w_eq,    true_mean_ret),
            }

            strategies = ["ground_truth", "model", "ewma", "equal_weight"]
            for k in strategies:
                metrics[k]["vars"].append(vars_res[k])
                metrics[k]["rets"].append(rets_res[k])

            metrics["ground_truth"]["weights"].append(w_true)
            metrics["model"]["weights"].append(w_model)
            metrics["ewma"]["weights"].append(w_ewma)
            metrics["equal_weight"]["weights"].append(w_eq)

            sample_idx += 1

    n_test_samples = sample_idx
    logger.info(f"Processed {n_test_samples} test samples.")

    print("\n" + "=" * 80)
    print("BACKTEST RESULTS (Test Set Average Metrics)")
    print("=" * 80)
    print(
        f"{'Strategy':<15} | {'Mean Var (Risk)':<20} | {'Mean Return':<20} "
        f"| {'Avg Frob Err(corr)':<12} | {'Avg RMSE Err(corr)':<12}"
    )
    print("-" * 88)
    for strategy in ["ground_truth", "model", "ewma", "equal_weight"]:
        mean_var = np.mean(metrics[strategy]["vars"])
        mean_ret = np.mean(metrics[strategy]["rets"])
        frob_str = (
            f"{np.mean(metrics[strategy]['frob_err']):.6f}"
            if "frob_err" in metrics[strategy] else "N/A"
        )
        rmse_str = (
            f"{np.mean(metrics[strategy]['rmse_err']):.6f}"
            if "rmse_err" in metrics[strategy] else "N/A"
        )
        print(
            f"{strategy:<15} | {mean_var:<20.6e} | {mean_ret:<20.6e} "
            f"| {frob_str:<12} | {rmse_str:<12}"
        )
    print("=" * 80)

    out_dir = Path("data_metals")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_error_metrics(metrics, out_dir, args)
    plot_returns_and_variance(metrics, out_dir, args, n_test_samples)
    plot_portfolio_weights(metrics, out_dir, args, n_test_samples, available_assets, n_assets)
    plot_extra_analytics(metrics, out_dir, args, n_test_samples)

    if args.plot_paired_heatmaps and n_test_samples > 0:
        paired_heatmap_dir = out_dir / "paired_heatmaps"
        
        predicted_corrs = metrics["model"]["predicted_corrs"]
        hy_matrices = ground_truth_corrs_list
        
        fake_timestamps = [f"Step_{i}" for i in range(len(predicted_corrs))]
        
        diagnose_prediction_dynamics(predicted_corrs)
        
        if len(hy_matrices) == len(predicted_corrs):
            logger.info("Generating Paired Heatmaps from DataLoader ground truth...")
            generate_paired_heatmaps(
                hy_matrices=hy_matrices,
                cov_matrices=predicted_corrs,
                timestamps=fake_timestamps,
                asset_names=available_assets,
                output_dir=str(paired_heatmap_dir),
                args=args
            )
        else:
            logger.error(f"Length mismatch: HY matrices ({len(hy_matrices)}) vs Predictions ({len(predicted_corrs)})")
    if args.plot_bar_charts:
        logger.info(f"Fetching raw price data to generate {args.k_minutes}m Bar Charts for Test Set...")
        try:
            test_price_chunks = []
            for raw_chunk in fetcher.iter_raw_data(
                start_date=args.test_start, 
                end_date=args.test_end
            ):
                price_df, _ = processor._raw_to_bars_and_ticks(raw_chunk, available_assets)
                if not price_df.empty:
                    clean_df = processor.clean_data(price_df, available_assets)
                    if isinstance(clean_df.columns, pd.MultiIndex):
                        mid_prices = clean_df["mid_price"]
                    else:
                        mid_prices = clean_df
                        
                    test_price_chunks.append(mid_prices)
            
            if test_price_chunks:
                full_test_prices = pd.concat(test_price_chunks)
                full_test_prices = full_test_prices[~full_test_prices.index.duplicated()].sort_index()
                logger.info(f"Full test prices shape: {full_test_prices.shape}, columns: {list(full_test_prices.columns)}")
                generate_k_min_bar_charts(
                    df=full_test_prices, 
                    targets=list(full_test_prices.columns),
                    k_min=args.k_minutes, 
                    output_dir=str(out_dir / "asset_picture")
                )
            else:
                logger.warning("No price data found in test period for bar charts.")
        except Exception as e:
            logger.error(f"Failed to generate bar charts: {e}", exc_info=True)
    try:
        analyze_matrix_activity(
            hy_matrices=ground_truth_corrs_list, 
            out_dir=str(out_dir), 
            threshold=0.15 
        )
    except Exception as e:
        logger.error(f"Failed to generate matrix activity analysis: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--assets",
        type=str,
        nargs="+",
        default=DEFAULT_ASSETS,
    )
    parser.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_BACKTEST)
    parser.add_argument("--train_start", type=str, default=BACKTEST_TRAIN_START)
    parser.add_argument("--train_end", type=str, default=BACKTEST_TRAIN_END)
    parser.add_argument("--test_start", type=str, default=BACKTEST_TEST_START)
    parser.add_argument("--test_end", type=str, default=BACKTEST_TEST_END)
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        choices=["Transformer", "GraphTransformer", "SimpleNN"],
    )
    parser.add_argument("--n_metals", type=int, default=DEFAULT_N_METALS)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--target_size", type=int, default=DEFAULT_TARGET_HORIZON)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE_BACKTEST)
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformer_20260420_205816_best_model.pt",
        help="Required path to the pre-trained model checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--n_splits", type=int, default=DEFAULT_N_SPLITS, help="Number of K-fold splits within the train window"
    )
    parser.add_argument(
        "--fold_idx",
        type=int,
        default=-1,
        help="Which fold to use as validation (-1 = last / most recent)",
    )
    parser.add_argument("--k_minutes", type=int, default=DEFAULT_K_MINUTES)
    parser.add_argument(
        "--heatmap_stride_minutes",
        type=int,
        default=1,
        help="Stride in minutes for HY correlation heatmap sliding window",
    )
    # Plot control arguments
    parser.add_argument(
        "--plot_bar_charts",
        action="store_true",
        default=True,
        help="Generate K-minute bar charts for assets",
    )
    parser.add_argument(
        "--plot_errors",
        action="store_true",
        default=True,
        help="Generate error plots for covariance predictions",
    )
    parser.add_argument(
        "--plot_returns",
        action="store_true",
        default=True,
        help="Generate returns and portfolio plots",
    )
    parser.add_argument(
        "--plot_weights",
        action="store_true",
        default=True,
        help="Generate portfolio weights plots",
    )
    parser.add_argument(
        "--plot_analytics",
        action="store_true",
        default=True,
        help="Generate extra analytics plots (risk-return, drawdowns, Sharpe)",
    )

    parser.add_argument(
        "--plot_paired_heatmaps",
        action="store_true",
        default=True,
        help="Generate paired heatmaps (HY correlation vs predicted covariance)",
    )
    parser.add_argument(
        "--heatmap_mode",
        type=str,
        default="active_window",
        choices=["all", "active_window"],
        help="Mode for paired heatmaps: 'all' or 'active_window'",
    )
    parser.add_argument(
        "--active_window_k",
        type=int,
        default=25,
        help="Number of steps before and after most active window to show",
    )
    parser.add_argument(
        "--heatmap_font_scale",
        type=float,
        default=1.0,
        help="Font scale factor for heatmap text (adjusts based on number of assets)",
    )
    args = parser.parse_args()
    main(args)
